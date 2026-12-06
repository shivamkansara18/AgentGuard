"""Local FastAPI service for ordered event ingestion and calibrated scoring."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import time
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock, RLock
from typing import Any, Literal, Protocol

from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from agentguard import __version__
from agentguard.data.schema import Event, EventKind, EventStatus, Outcome
from agentguard.runtime.redaction import redact_text
from agentguard.runtime.scoring import (
    RuntimePrediction,
    ScoringUnavailable,
)
from agentguard.runtime.store import (
    RunNotFound,
    SQLiteRunStore,
    StoreConflict,
)

MAX_REQUEST_BYTES = 65_536
MAX_REPLAY_REQUEST_BYTES = 10_485_760


class RuntimeModel(Protocol):
    model_version: str
    feature_version: str

    def score(
        self, *, run_id: str, task_text: str, events: tuple[Event, ...] | list[Event]
    ) -> RuntimePrediction: ...


class StrictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=False)


class CreateRunRequest(StrictRequest):
    task_text: str = Field(min_length=1, max_length=65_536)
    framework: str = Field(default="unknown", min_length=1, max_length=128)
    domain: str = Field(default="unknown", min_length=1, max_length=128)
    mode: str = Field(default="monitor", pattern="^(shadow|monitor|sandbox)$")

    @field_validator("task_text", "framework", "domain")
    @classmethod
    def reject_blank_values(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("value must not be blank")
        return value


class CreateEventRequest(StrictRequest):
    event_id: str = Field(min_length=1, max_length=256)
    seq: int = Field(ge=0)
    kind: EventKind
    actor: str = Field(min_length=1, max_length=128)
    status: EventStatus = EventStatus.UNKNOWN
    tool_name: str | None = Field(default=None, max_length=256)
    call_id: str | None = Field(default=None, max_length=256)
    action_text: str | None = Field(default=None, max_length=65_536)
    observation_text: str | None = Field(default=None, max_length=65_536)

    @field_validator("event_id", "actor")
    @classmethod
    def reject_blank_identity(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("value must not be blank")
        return value

    @field_validator("call_id")
    @classmethod
    def reject_blank_call_id(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("call_id must not be blank")
        return value


class FinalizeRequest(StrictRequest):
    outcome: Outcome
    provenance: str = Field(min_length=1, max_length=512)

    @field_validator("provenance")
    @classmethod
    def reject_blank_provenance(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("provenance must not be blank")
        return value


class CreateReplayRequest(StrictRequest):
    task_text: str = Field(min_length=1, max_length=65_536)
    framework: str = Field(default="synthetic_fixture", min_length=1, max_length=128)
    domain: str = Field(default="synthetic", min_length=1, max_length=128)
    events: list[CreateEventRequest] = Field(min_length=1, max_length=5000)
    speed: float = Field(default=1.0, gt=0.0, le=20.0)

    @model_validator(mode="after")
    def validate_ordered_events(self) -> CreateReplayRequest:
        if [event.seq for event in self.events] != list(range(len(self.events))):
            raise ValueError("replay event sequences must be ordered from zero")
        if len({event.event_id for event in self.events}) != len(self.events):
            raise ValueError("replay event IDs must be unique")
        if not self.task_text.strip():
            raise ValueError("replay task text must not be blank")
        return self


class ReplayControlRequest(StrictRequest):
    action: Literal["pause", "resume", "step", "seek", "speed"]
    cursor: int | None = Field(default=None, ge=0)
    speed: float | None = Field(default=None, gt=0.0, le=20.0)

    @model_validator(mode="after")
    def validate_action_fields(self) -> ReplayControlRequest:
        if self.action == "seek" and self.cursor is None:
            raise ValueError("seek requires cursor")
        if self.action == "speed" and self.speed is None:
            raise ValueError("speed requires speed")
        if self.action not in {"seek", "speed"} and (
            self.cursor is not None or self.speed is not None
        ):
            raise ValueError("pause/resume/step do not accept cursor or speed")
        return self


class SandboxExperimentRequest(StrictRequest):
    runs: int = Field(default=100, ge=1, le=200)
    seed: int = Field(default=42, ge=0, le=2_147_483_647)
    fault_rate: float = Field(default=0.3, ge=0.0, le=1.0)


def create_app(
    *,
    database_path: Path = Path("data/runtime/agentguard.sqlite3"),
    reports_dir: Path = Path("data/processed"),
    scorer: RuntimeModel | None = None,
    token: str | None = None,
    cors_origins: tuple[str, ...] = (),
) -> FastAPI:
    store = SQLiteRunStore(database_path)
    store.pause_incomplete_replays()
    app = FastAPI(
        title="AgentGuard Runtime API",
        version=__version__,
        description="Local-first observable-prefix risk monitoring API.",
    )
    app.state.store = store
    app.state.scorer = scorer
    app.state.reports_dir = reports_dir
    app.state.replay_tasks = {}
    lock_guard = Lock()
    sandbox_experiment_lock = Lock()
    run_locks: dict[str, RLock] = {}

    def run_lock(run_id: str) -> RLock:
        with lock_guard:
            return run_locks.setdefault(run_id, RLock())

    if cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(cors_origins),
            allow_credentials=False,
            allow_methods=["GET", "POST"],
            allow_headers=["Authorization", "Content-Type", "Last-Event-ID"],
        )

    @app.middleware("http")
    async def enforce_request_limits(request: Request, call_next):
        length = request.headers.get("content-length")
        if length is not None:
            maximum_bytes = (
                MAX_REPLAY_REQUEST_BYTES
                if request.url.path == "/v1/replays"
                else MAX_REQUEST_BYTES
            )
            try:
                body_length = int(length)
            except ValueError:
                return JSONResponse(
                    status_code=400, content={"detail": "invalid Content-Length"}
                )
            if body_length > maximum_bytes:
                return JSONResponse(
                    status_code=413,
                    content={"detail": "request body exceeds its configured limit"},
                )
        if token is not None and request.url.path != "/health/live":
            authorization = request.headers.get("authorization", "")
            supplied = authorization.removeprefix("Bearer ").strip()
            if not hmac.compare_digest(supplied, token):
                return JSONResponse(
                    status_code=401, content={"detail": "authentication required"}
                )
        return await call_next(request)

    @app.exception_handler(StoreConflict)
    async def handle_conflict(_: Request, error: StoreConflict):
        return JSONResponse(status_code=409, content={"detail": str(error)})

    @app.exception_handler(RunNotFound)
    async def handle_missing_run(_: Request, error: RunNotFound):
        return JSONResponse(status_code=404, content={"detail": str(error)})

    @app.exception_handler(RequestValidationError)
    async def handle_validation(_: Request, error: RequestValidationError):
        errors = error.errors()
        public_errors = [
            {key: value for key, value in entry.items() if key not in {"input", "ctx"}}
            for entry in errors
        ]
        if any(
            entry.get("type") in {"string_too_long", "bytes_too_long"}
            for entry in errors
        ):
            return JSONResponse(status_code=413, content={"detail": public_errors})
        return JSONResponse(status_code=422, content={"detail": public_errors})

    @app.get("/health/live")
    def live() -> dict[str, str]:
        return {"status": "live"}

    @app.get("/health/ready")
    def ready():
        if app.state.scorer is None:
            return JSONResponse(
                status_code=503,
                content={"status": "not_ready", "model": "unavailable"},
            )
        return {
            "status": "ready",
            "model_version": app.state.scorer.model_version,
        }

    @app.post("/v1/runs", status_code=201)
    def create_run(body: CreateRunRequest) -> dict[str, Any]:
        run_id = str(uuid.uuid4())
        run = store.create_run(
            run_id=run_id,
            task_text=redact_text(body.task_text),
            framework=redact_text(body.framework, max_length=128),
            domain=redact_text(body.domain, max_length=128),
            mode=body.mode,
            schema_version="1.0",
        )
        return _public_run(run)

    @app.post("/v1/runs/{run_id}/events")
    def append_event(run_id: str, body: CreateEventRequest):
        event = _sanitize_event(body)
        with run_lock(run_id):
            return persist_and_score(run_id, event)

    def persist_and_score(run_id: str, event: Event) -> JSONResponse:
        _, duplicate = store.append_event(run_id, event)
        existing_score = store.get_score(run_id, event.seq)
        if duplicate and existing_score is not None:
            response = {
                "accepted": True,
                "duplicate": True,
                "accepted_seq": event.seq,
                "score": existing_score,
            }
            return JSONResponse(
                status_code=503 if existing_score["status"] == "unavailable" else 200,
                content=response,
            )

        run = store.get_run(run_id)
        if run is None:
            raise RunNotFound(run_id)
        started = time.perf_counter()
        active_scorer: RuntimeModel | None = app.state.scorer
        if active_scorer is None:
            score = _unavailable_score(run_id, event.seq, event.event_id)
        else:
            try:
                prediction = active_scorer.score(
                    run_id=run_id,
                    task_text=run["task_text"],
                    events=store.events(run_id),
                )
            except ScoringUnavailable:
                score = _unavailable_score(
                    run_id,
                    event.seq,
                    event.event_id,
                    model_version=active_scorer.model_version,
                    feature_version=active_scorer.feature_version,
                )
            else:
                score = _score_payload(
                    run_id,
                    event.seq,
                    prediction,
                    (time.perf_counter() - started) * 1000.0,
                )
        if score["status"] == "unavailable":
            score["latency_ms"] = max(0.0, (time.perf_counter() - started) * 1000.0)
        saved = store.save_score(score)
        result = {
            "accepted": True,
            "duplicate": False,
            "accepted_seq": event.seq,
            "score": saved,
        }
        return JSONResponse(
            status_code=503 if saved["status"] == "unavailable" else 201,
            content=result,
        )

    @app.post("/v1/runs/{run_id}/finalize")
    def finalize(run_id: str, body: FinalizeRequest) -> dict[str, Any]:
        with run_lock(run_id):
            run, duplicate = store.finalize(
                run_id,
                body.outcome,
                redact_text(body.provenance, max_length=512),
            )
        return {"run": _public_run(run), "duplicate": duplicate}

    async def process_replay(replay_id: str) -> None:
        initial = store.get_replay(replay_id, include_events=True)
        if initial is None:
            return
        fixture_events = initial["fixture_events"]
        while True:
            replay = store.get_replay(replay_id)
            if replay is None:
                return
            if replay["status"] == "paused":
                await asyncio.sleep(0.1)
                continue
            if replay["status"] != "running":
                return
            cursor = replay["cursor"]
            if cursor >= replay["total_events"]:
                store.update_replay(replay_id, status="completed")
                return

            def process_next_event(
                replay_run_id: str = replay["run_id"],
            ) -> tuple[bool, float]:
                with run_lock(replay_run_id):
                    current = store.get_replay(replay_id)
                    if current is None or current["status"] != "running":
                        return False, current["speed"] if current else 1.0
                    current_cursor = current["cursor"]
                    if current_cursor >= current["total_events"]:
                        store.update_replay(replay_id, status="completed")
                        return False, current["speed"]
                    event = _event_from_dict(fixture_events[current_cursor])
                    persist_and_score(current["run_id"], event)
                    step_requested = current["steps_remaining"] > 0
                    store.update_replay(
                        replay_id,
                        status="paused" if step_requested else None,
                        cursor=current_cursor + 1,
                        steps_remaining=max(0, current["steps_remaining"] - 1),
                    )
                    return True, current["speed"]

            processed, speed = await asyncio.to_thread(process_next_event)
            if not processed:
                await asyncio.sleep(0.05)
                continue
            await asyncio.sleep(0.1 / speed)

    def start_replay_task(replay_id: str) -> None:
        task = asyncio.create_task(process_replay(replay_id))
        app.state.replay_tasks[replay_id] = task
        task.add_done_callback(
            lambda completed: (
                app.state.replay_tasks.pop(replay_id, None)
                if app.state.replay_tasks.get(replay_id) is completed
                else None
            )
        )

    @app.post("/v1/replays", status_code=202)
    async def create_replay(body: CreateReplayRequest) -> JSONResponse:
        replay_id = str(uuid.uuid4())
        run_id = str(uuid.uuid4())
        sanitized_events = [_sanitize_event(event) for event in body.events]
        run = store.create_run(
            run_id=run_id,
            task_text=redact_text(body.task_text),
            framework=redact_text(body.framework, max_length=128),
            domain=redact_text(body.domain, max_length=128),
            mode="shadow",
            schema_version="1.0",
            synthetic=True,
        )
        replay = store.create_replay(
            replay_id=replay_id,
            run_id=run_id,
            fixture_events=[_event_dict(event) for event in sanitized_events],
            speed=body.speed,
        )
        start_replay_task(replay_id)
        return JSONResponse(
            status_code=202,
            content={
                "replay_id": replay_id,
                "run_id": run["run_id"],
                "status": replay["status"],
                "synthetic": True,
            },
        )

    @app.get("/v1/replays/{replay_id}")
    def get_replay(replay_id: str) -> dict[str, Any]:
        replay = store.get_replay(replay_id)
        if replay is None:
            raise RunNotFound(replay_id)
        return _public_replay(replay)

    @app.post("/v1/replays/{replay_id}/control")
    async def control_replay(replay_id: str, body: ReplayControlRequest):
        replay = store.get_replay(replay_id)
        if replay is None:
            raise RunNotFound(replay_id)
        with run_lock(replay["run_id"]):
            if body.action == "pause":
                updated = store.update_replay(
                    replay_id, status="paused", steps_remaining=0
                )
            elif body.action == "resume":
                updated = store.update_replay(
                    replay_id, status="running", steps_remaining=0
                )
            elif body.action == "step":
                if (
                    replay["status"] == "completed"
                    or replay["cursor"] >= replay["total_events"]
                ):
                    raise StoreConflict("replay has no remaining events to step")
                updated = store.update_replay(
                    replay_id, status="running", steps_remaining=1
                )
            elif body.action == "seek":
                assert body.cursor is not None
                event_count = len(store.events(replay["run_id"]))
                if body.cursor > event_count:
                    raise StoreConflict(
                        "seek cursor cannot pass the ingested replay prefix"
                    )
                updated = store.update_replay(replay_id, cursor=body.cursor)
            else:
                assert body.speed is not None
                updated = store.update_replay(replay_id, speed=body.speed)
        if body.action in {"resume", "step"}:
            task = app.state.replay_tasks.get(replay_id)
            if task is None or task.done():
                start_replay_task(replay_id)
        return _public_replay(updated)

    @app.get("/v1/runs")
    def list_runs(
        limit: int = Query(default=50, ge=1, le=100),
        offset: int = Query(default=0, ge=0),
        domain: str | None = None,
        status: str | None = Query(default=None, pattern="^(running|completed)$"),
        model_version: str | None = None,
        search: str | None = Query(default=None, max_length=128),
        since: datetime | None = None,
    ) -> dict[str, Any]:
        return {
            "items": store.list_runs(
                limit=limit,
                offset=offset,
                domain=domain,
                status=status,
                model_version=model_version,
                search=search.strip() if search else None,
                since=_utc_since(since),
            ),
            "limit": limit,
            "offset": offset,
        }

    @app.get("/v1/metrics/summary")
    def metrics_summary(since: datetime | None = None) -> dict[str, Any]:
        return store.dashboard_summary(since=_utc_since(since))

    @app.get("/v1/reports/temporal")
    def temporal_report() -> dict[str, Any]:
        report_directory = app.state.reports_dir / "temporal"
        report_path = report_directory / "temporal-report.json"
        manifest_path = report_directory / "temporal-manifest.json"
        if not report_path.is_file() or not manifest_path.is_file():
            return {
                "available": False,
                "reason": "No generated temporal evaluation report is available.",
            }
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise HTTPException(
                status_code=503, detail="temporal report artifacts are invalid JSON"
            ) from error
        if not isinstance(manifest, dict):
            raise HTTPException(
                status_code=503, detail="temporal report manifest is invalid"
            )
        reference = manifest.get("report")
        if not isinstance(reference, dict) or reference.get("path") != report_path.name:
            raise HTTPException(
                status_code=503, detail="temporal report manifest reference is invalid"
            )
        report_hash = hashlib.sha256(report_path.read_bytes()).hexdigest()
        if reference.get("sha256") != report_hash:
            raise HTTPException(
                status_code=503, detail="temporal report checksum verification failed"
            )
        if not isinstance(report, dict):
            raise HTTPException(
                status_code=503, detail="temporal report schema is invalid"
            )
        try:
            model_details = report["models"]
            test_summary = report["test"]
            limitations = report["limitations"]
            primary_metric = report["metrics"]["primary"]
            if (
                not isinstance(model_details, dict)
                or not isinstance(test_summary, dict)
                or not isinstance(primary_metric, str)
            ):
                raise TypeError("invalid report fields")
            model_summaries = [
                {
                    "name": name,
                    "validation_average_precision": details[
                        "best_validation_average_precision"
                    ],
                    "test": details["test"]["pooled_nonterminal"],
                }
                for name, details in model_details.items()
            ]
        except (KeyError, TypeError, AttributeError) as error:
            raise HTTPException(
                status_code=503, detail="temporal report schema is invalid"
            ) from error
        if not isinstance(limitations, list) or not all(
            isinstance(item, str) for item in limitations
        ):
            raise HTTPException(
                status_code=503, detail="temporal report limitations are invalid"
            )
        return {
            "available": True,
            "report_id": "temporal",
            "report_sha256": report_hash,
            "primary_metric": primary_metric,
            "test": test_summary,
            "models": model_summaries,
            "limitations": limitations,
        }

    @app.get("/v1/runs/{run_id}")
    def get_run(run_id: str):
        run = store.get_run(run_id)
        if run is None:
            raise RunNotFound(run_id)
        return _public_run(run)

    @app.get("/v1/runs/{run_id}/events")
    def get_events(run_id: str):
        if not store.run_exists(run_id):
            raise RunNotFound(run_id)
        return {"items": [_event_dict(event) for event in store.events(run_id)]}

    @app.get("/v1/runs/{run_id}/scores")
    def get_scores(run_id: str):
        if not store.run_exists(run_id):
            raise RunNotFound(run_id)
        return {"items": store.scores(run_id)}

    @app.get("/v1/runs/{run_id}/stream")
    async def stream_scores(
        run_id: str,
        request: Request,
        last_event_id: str | None = Header(default=None, alias="Last-Event-ID"),
    ):
        if not store.run_exists(run_id):
            raise RunNotFound(run_id)
        try:
            cursor = int(last_event_id) if last_event_id is not None else 0
        except ValueError as error:
            raise StoreConflict("Last-Event-ID must be an integer") from error
        if cursor < 0:
            raise StoreConflict("Last-Event-ID must be non-negative")

        async def generate() -> AsyncIterator[str]:
            nonlocal cursor
            while True:
                for score in store.scores(run_id, after_id=cursor):
                    cursor = score["id"]
                    yield _sse_message(score)
                run = store.get_run(run_id)
                replay_status = store.replay_status_for_run(run_id)
                if (
                    run is None
                    or run["status"] == "completed"
                    or replay_status in {"completed", "failed"}
                ):
                    break
                if await request.is_disconnected():
                    break
                await asyncio.sleep(0.25)

        return StreamingResponse(
            generate(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/v1/models")
    def models() -> dict[str, Any]:
        active_scorer: RuntimeModel | None = app.state.scorer
        if active_scorer is None:
            return {"loaded": [], "status": "unavailable"}
        return {
            "loaded": [
                {
                    "model_version": active_scorer.model_version,
                    "feature_version": active_scorer.feature_version,
                }
            ],
            "status": "ready",
        }

    @app.get("/v1/experiments")
    def experiments(
        limit: int = Query(default=50, ge=1, le=100),
        offset: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        return {"items": store.experiments(limit=limit, offset=offset)}

    @app.post("/v1/experiments/sandbox", status_code=201)
    def create_sandbox_experiment(
        body: SandboxExperimentRequest,
    ) -> dict[str, Any]:
        if not sandbox_experiment_lock.acquire(blocking=False):
            raise HTTPException(
                status_code=409,
                detail="a sandbox experiment is already running",
            )
        try:
            from agentguard.sandbox.experiments import run_paired_experiment

            report = run_paired_experiment(
                count=body.runs,
                seed=body.seed,
                fault_rate=body.fault_rate,
                scorer=app.state.scorer,
            )
            return store.save_experiment(str(uuid.uuid4()), report)
        finally:
            sandbox_experiment_lock.release()

    return app


def _unavailable_score(
    run_id: str,
    seq: int,
    event_id: str,
    *,
    model_version: str = "unavailable",
    feature_version: str = "unknown",
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "seq": seq,
        "model_version": model_version,
        "feature_version": feature_version,
        "calibrated_risk": None,
        "uncertainty": None,
        "ood": False,
        "status": "unavailable",
        "recommendation": "ABSTAIN",
        "reasons": [{"code": "MODEL_UNAVAILABLE", "event_ids": [event_id]}],
        "latency_ms": 0.0,
        "created_at": _now(),
    }


def _score_payload(
    run_id: str,
    seq: int,
    prediction: RuntimePrediction,
    latency_ms: float,
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "seq": seq,
        "model_version": prediction.model_version,
        "feature_version": prediction.feature_version,
        "calibrated_risk": prediction.calibrated_risk,
        "uncertainty": prediction.uncertainty,
        "ood": prediction.ood,
        "status": prediction.status,
        "recommendation": prediction.recommendation,
        "reasons": list(prediction.reasons),
        "latency_ms": max(0.0, latency_ms),
        "created_at": _now(),
    }


def _public_run(run: dict[str, Any]) -> dict[str, Any]:
    return {
        key: run[key]
        for key in (
            "run_id",
            "task_text",
            "framework",
            "domain",
            "mode",
            "schema_version",
            "status",
            "synthetic",
            "created_at",
            "updated_at",
            "outcome",
            "outcome_provenance",
            "current_score",
        )
        if key in run
    }


def _event_dict(event: Event) -> dict[str, Any]:
    return {
        "event_id": event.event_id,
        "seq": event.seq,
        "kind": event.kind.value,
        "actor": event.actor,
        "status": event.status.value,
        "tool_name": event.tool_name,
        "call_id": event.call_id,
        "action_text": event.action_text,
        "observation_text": event.observation_text,
        "source_index": event.source_index,
    }


def _sanitize_event(body: CreateEventRequest) -> Event:
    return Event(
        event_id=redact_text(body.event_id, max_length=256),
        seq=body.seq,
        kind=body.kind,
        actor=redact_text(body.actor, max_length=128),
        status=body.status,
        tool_name=(
            redact_text(body.tool_name, max_length=256)
            if body.tool_name is not None
            else None
        ),
        call_id=(
            redact_text(body.call_id, max_length=256)
            if body.call_id is not None
            else None
        ),
        action_text=(
            redact_text(body.action_text) if body.action_text is not None else None
        ),
        observation_text=(
            redact_text(body.observation_text)
            if body.observation_text is not None
            else None
        ),
    )


def _event_from_dict(payload: dict[str, Any]) -> Event:
    return Event(
        event_id=payload["event_id"],
        seq=payload["seq"],
        kind=EventKind(payload["kind"]),
        actor=payload["actor"],
        status=EventStatus(payload["status"]),
        tool_name=payload["tool_name"],
        call_id=payload.get("call_id"),
        action_text=payload["action_text"],
        observation_text=payload["observation_text"],
        source_index=payload.get("source_index"),
    )


def _public_replay(replay: dict[str, Any]) -> dict[str, Any]:
    return {
        "replay_id": replay["replay_id"],
        "run_id": replay["run_id"],
        "status": replay["status"],
        "cursor": replay["cursor"],
        "total_events": replay["total_events"],
        "speed": replay["speed"],
        "updated_at": replay["updated_at"],
        "synthetic": True,
    }


def _sse_message(score: dict[str, Any]) -> str:
    return (
        f"id: {score['id']}\n"
        "event: score\n"
        f"data: {json.dumps(score, ensure_ascii=False, allow_nan=False, sort_keys=True)}\n\n"
    )


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def _utc_since(value: datetime | None) -> str | None:
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    return value.astimezone(UTC).isoformat(timespec="milliseconds")
