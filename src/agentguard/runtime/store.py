"""SQLite WAL storage for ordered runs, events, scores, and final outcomes."""

from __future__ import annotations

import json
import math
import sqlite3
from collections.abc import Generator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from statistics import median
from typing import Any

from agentguard.data.schema import Event, EventKind, EventStatus, Outcome


class StoreConflict(ValueError):
    """Raised when an append conflicts with already persisted run state."""


class RunNotFound(LookupError):
    """Raised when an API operation references an unknown run."""


class SQLiteRunStore:
    """Small local-first store; each mutation is committed transactionally."""

    def __init__(self, path: Path) -> None:
        self.path = path
        if str(path) != ":memory:":
            path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    task_text TEXT NOT NULL,
                    framework TEXT NOT NULL,
                    domain TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    schema_version TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (status IN ('running', 'completed')),
                    synthetic INTEGER NOT NULL CHECK (synthetic IN (0, 1)),
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
                    event_id TEXT NOT NULL,
                    seq INTEGER NOT NULL CHECK (seq >= 0),
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE(run_id, seq),
                    UNIQUE(run_id, event_id)
                );
                CREATE TABLE IF NOT EXISTS scores (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
                    seq INTEGER NOT NULL CHECK (seq >= 0),
                    model_version TEXT NOT NULL,
                    feature_version TEXT NOT NULL,
                    calibrated_risk REAL,
                    uncertainty REAL,
                    ood INTEGER NOT NULL CHECK (ood IN (0, 1)),
                    status TEXT NOT NULL CHECK (
                        status IN ('ok', 'abstain', 'unavailable')
                    ),
                    recommendation TEXT NOT NULL,
                    reasons_json TEXT NOT NULL,
                    latency_ms REAL NOT NULL CHECK (latency_ms >= 0),
                    created_at TEXT NOT NULL,
                    UNIQUE(run_id, seq)
                );
                CREATE TABLE IF NOT EXISTS outcomes (
                    run_id TEXT PRIMARY KEY REFERENCES runs(run_id) ON DELETE CASCADE,
                    outcome TEXT NOT NULL,
                    provenance TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS model_registry (
                    model_version TEXT PRIMARY KEY,
                    feature_version TEXT NOT NULL,
                    loaded_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS interventions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS replay_sessions (
                    replay_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL UNIQUE REFERENCES runs(run_id) ON DELETE CASCADE,
                    status TEXT NOT NULL CHECK (
                        status IN ('running', 'paused', 'completed', 'failed')
                    ),
                    cursor INTEGER NOT NULL DEFAULT 0,
                    speed REAL NOT NULL DEFAULT 1.0,
                    total_events INTEGER NOT NULL DEFAULT 0,
                    steps_remaining INTEGER NOT NULL DEFAULT 0,
                    fixture_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS experiments (
                    experiment_id TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_runs_created_at
                    ON runs(created_at);
                CREATE INDEX IF NOT EXISTS idx_runs_status_domain
                    ON runs(status, domain);
                CREATE INDEX IF NOT EXISTS idx_events_run_seq
                    ON events(run_id, seq);
                CREATE INDEX IF NOT EXISTS idx_scores_run_seq
                    ON scores(run_id, seq);
                """
            )
            replay_columns = {
                row["name"]
                for row in connection.execute("PRAGMA table_info(replay_sessions)")
            }
            if "fixture_json" not in replay_columns:
                connection.execute(
                    "ALTER TABLE replay_sessions ADD COLUMN fixture_json "
                    "TEXT NOT NULL DEFAULT '[]'"
                )
            if "total_events" not in replay_columns:
                connection.execute(
                    "ALTER TABLE replay_sessions ADD COLUMN total_events "
                    "INTEGER NOT NULL DEFAULT 0"
                )
                rows = connection.execute(
                    "SELECT replay_id, fixture_json FROM replay_sessions"
                ).fetchall()
                for row in rows:
                    fixture_events = json.loads(row["fixture_json"])
                    connection.execute(
                        "UPDATE replay_sessions SET total_events = ? "
                        "WHERE replay_id = ?",
                        (len(fixture_events), row["replay_id"]),
                    )
            if "steps_remaining" not in replay_columns:
                connection.execute(
                    "ALTER TABLE replay_sessions ADD COLUMN steps_remaining "
                    "INTEGER NOT NULL DEFAULT 0"
                )
            connection.commit()

    @contextmanager
    def _connection(self) -> Generator[sqlite3.Connection, None, None]:
        connection = sqlite3.connect(self.path, timeout=30.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        try:
            yield connection
        finally:
            connection.close()

    def create_run(
        self,
        *,
        run_id: str,
        task_text: str,
        framework: str,
        domain: str,
        mode: str,
        schema_version: str,
        synthetic: bool = False,
    ) -> dict[str, Any]:
        now = _now()
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                """
                INSERT INTO runs (
                    run_id, task_text, framework, domain, mode, schema_version,
                    status, synthetic, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, 'running', ?, ?, ?)
                """,
                (
                    run_id,
                    task_text,
                    framework,
                    domain,
                    mode,
                    schema_version,
                    int(synthetic),
                    now,
                    now,
                ),
            )
            connection.commit()
        result = self.get_run(run_id)
        if result is None:
            raise RuntimeError("created run could not be read back")
        return result

    def append_event(self, run_id: str, event: Event) -> tuple[Event, bool]:
        payload = _event_payload(event)
        serialized = _json(payload)
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            run = connection.execute(
                "SELECT status FROM runs WHERE run_id = ?", (run_id,)
            ).fetchone()
            if run is None:
                connection.rollback()
                raise RunNotFound(run_id)
            existing = connection.execute(
                """
                SELECT seq, payload_json FROM events
                WHERE run_id = ? AND event_id = ?
                """,
                (run_id, event.event_id),
            ).fetchone()
            if existing is not None:
                connection.rollback()
                if (
                    existing["seq"] != event.seq
                    or existing["payload_json"] != serialized
                ):
                    raise StoreConflict(
                        "event_id already exists with different content"
                    )
                return event, True
            if run["status"] == "completed":
                connection.rollback()
                raise StoreConflict("events cannot be appended after run finalization")
            expected_seq = connection.execute(
                "SELECT COUNT(*) AS count FROM events WHERE run_id = ?", (run_id,)
            ).fetchone()["count"]
            if event.seq != expected_seq:
                connection.rollback()
                raise StoreConflict(
                    f"expected event seq {expected_seq}, received {event.seq}"
                )
            now = _now()
            connection.execute(
                """
                INSERT INTO events (run_id, event_id, seq, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (run_id, event.event_id, event.seq, serialized, now),
            )
            connection.execute(
                "UPDATE runs SET updated_at = ? WHERE run_id = ?", (now, run_id)
            )
            connection.commit()
        return event, False

    def events(self, run_id: str) -> list[Event]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT payload_json FROM events WHERE run_id = ? ORDER BY seq",
                (run_id,),
            ).fetchall()
        return [_event_from_payload(json.loads(row["payload_json"])) for row in rows]

    def save_score(self, score: dict[str, Any]) -> dict[str, Any]:
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            existing = connection.execute(
                "SELECT * FROM scores WHERE run_id = ? AND seq = ?",
                (score["run_id"], score["seq"]),
            ).fetchone()
            if existing is not None:
                connection.rollback()
                return _score_dict(existing)
            if (
                connection.execute(
                    "SELECT 1 FROM runs WHERE run_id = ?", (score["run_id"],)
                ).fetchone()
                is None
            ):
                connection.rollback()
                raise RunNotFound(score["run_id"])
            connection.execute(
                """
                INSERT INTO scores (
                    run_id, seq, model_version, feature_version, calibrated_risk,
                    uncertainty, ood, status, recommendation, reasons_json,
                    latency_ms, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    score["run_id"],
                    score["seq"],
                    score["model_version"],
                    score["feature_version"],
                    score["calibrated_risk"],
                    score["uncertainty"],
                    int(score["ood"]),
                    score["status"],
                    score["recommendation"],
                    _json(score["reasons"]),
                    score["latency_ms"],
                    score["created_at"],
                ),
            )
            row = connection.execute(
                "SELECT * FROM scores WHERE run_id = ? AND seq = ?",
                (score["run_id"], score["seq"]),
            ).fetchone()
            connection.commit()
        if row is None:
            raise RuntimeError("persisted score could not be read back")
        return _score_dict(row)

    def get_score(self, run_id: str, seq: int) -> dict[str, Any] | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM scores WHERE run_id = ? AND seq = ?", (run_id, seq)
            ).fetchone()
        return None if row is None else _score_dict(row)

    def scores(self, run_id: str, *, after_id: int = 0) -> list[dict[str, Any]]:
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT * FROM scores
                WHERE run_id = ? AND id > ?
                ORDER BY id
                """,
                (run_id, after_id),
            ).fetchall()
        return [_score_dict(row) for row in rows]

    def finalize(
        self, run_id: str, outcome: Outcome, provenance: str
    ) -> tuple[dict[str, Any], bool]:
        now = _now()
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            if (
                connection.execute(
                    "SELECT 1 FROM runs WHERE run_id = ?", (run_id,)
                ).fetchone()
                is None
            ):
                connection.rollback()
                raise RunNotFound(run_id)
            existing = connection.execute(
                "SELECT outcome, provenance FROM outcomes WHERE run_id = ?",
                (run_id,),
            ).fetchone()
            if existing is not None:
                connection.rollback()
                if (
                    existing["outcome"] != outcome.value
                    or existing["provenance"] != provenance
                ):
                    raise StoreConflict("finalized outcome is immutable")
                result = self.get_run(run_id)
                if result is None:
                    raise RuntimeError("finalized run could not be read back")
                return result, True
            connection.execute(
                """
                INSERT INTO outcomes (run_id, outcome, provenance, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (run_id, outcome.value, provenance, now),
            )
            connection.execute(
                "UPDATE runs SET status = 'completed', updated_at = ? WHERE run_id = ?",
                (now, run_id),
            )
            connection.commit()
        result = self.get_run(run_id)
        if result is None:
            raise RuntimeError("finalized run could not be read back")
        return result, False

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT r.*, o.outcome, o.provenance AS outcome_provenance
                FROM runs AS r LEFT JOIN outcomes AS o USING (run_id)
                WHERE r.run_id = ?
                """,
                (run_id,),
            ).fetchone()
            if row is None:
                return None
            latest_score = connection.execute(
                "SELECT * FROM scores WHERE run_id = ? ORDER BY seq DESC LIMIT 1",
                (run_id,),
            ).fetchone()
        result = dict(row)
        result["synthetic"] = bool(result["synthetic"])
        if latest_score is not None:
            result["current_score"] = _score_dict(latest_score)
        else:
            result["current_score"] = None
        return result

    def list_runs(
        self,
        *,
        limit: int,
        offset: int,
        domain: str | None = None,
        status: str | None = None,
        model_version: str | None = None,
        search: str | None = None,
        since: str | None = None,
    ) -> list[dict[str, Any]]:
        predicates: list[str] = []
        parameters: list[Any] = []
        if domain is not None:
            predicates.append("r.domain = ?")
            parameters.append(domain)
        if status is not None:
            predicates.append("r.status = ?")
            parameters.append(status)
        if model_version is not None:
            predicates.append(
                "EXISTS (SELECT 1 FROM scores s WHERE s.run_id = r.run_id "
                "AND s.model_version = ?)"
            )
            parameters.append(model_version)
        if search:
            predicates.append(
                "(instr(lower(r.task_text), lower(?)) > 0 "
                "OR instr(lower(r.framework), lower(?)) > 0 "
                "OR instr(lower(r.domain), lower(?)) > 0)"
            )
            parameters.extend((search, search, search))
        if since is not None:
            predicates.append("r.created_at >= ?")
            parameters.append(since)
        where = f"WHERE {' AND '.join(predicates)}" if predicates else ""
        parameters.extend((limit, offset))
        with self._connection() as connection:
            rows = connection.execute(
                f"""
                SELECT r.run_id, r.framework, r.domain, r.mode, r.schema_version,
                       r.status, r.synthetic, r.created_at, r.updated_at, o.outcome
                FROM runs r LEFT JOIN outcomes o USING (run_id)
                {where}
                ORDER BY r.created_at DESC, r.run_id
                LIMIT ? OFFSET ?
                """,
                parameters,
            ).fetchall()
        return [dict(row) for row in rows]

    def dashboard_summary(self, *, since: str | None = None) -> dict[str, Any]:
        run_filter = "WHERE r.created_at >= ?" if since is not None else ""
        score_filter = "WHERE r.created_at >= ?" if since is not None else ""
        parameters = (since,) if since is not None else ()
        with self._connection() as connection:
            run_counts = connection.execute(
                f"""
                SELECT COUNT(*) AS total_runs,
                       SUM(CASE WHEN o.outcome IN ('success', 'failure')
                           THEN 1 ELSE 0 END) AS labeled_runs,
                       SUM(CASE WHEN o.outcome = 'success' THEN 1 ELSE 0 END)
                           AS successful_runs,
                       SUM(CASE WHEN o.outcome = 'failure' THEN 1 ELSE 0 END)
                           AS failed_runs
                FROM runs r
                LEFT JOIN outcomes o USING (run_id)
                {run_filter}
                """,
                parameters,
            ).fetchone()
            score_rows = connection.execute(
                f"""
                SELECT s.run_id, s.model_version, s.status, s.recommendation,
                       s.latency_ms
                FROM scores s JOIN runs r USING (run_id)
                {score_filter}
                """,
                parameters,
            ).fetchall()
            domain_rows = connection.execute(
                f"SELECT DISTINCT r.domain FROM runs r {run_filter} ORDER BY r.domain",
                parameters,
            ).fetchall()

        latencies = sorted(float(row["latency_ms"]) for row in score_rows)
        scored_runs = {
            row["run_id"] for row in score_rows if row["status"] != "unavailable"
        }
        alert_runs = {
            row["run_id"]
            for row in score_rows
            if row["status"] != "unavailable"
            and row["recommendation"] in {"WARN", "REQUEST_REVIEW"}
        }
        model_runs: dict[str, set[str]] = {}
        for row in score_rows:
            if row["status"] != "unavailable":
                model_runs.setdefault(row["model_version"], set()).add(row["run_id"])
        labeled_runs = int(run_counts["labeled_runs"] or 0)
        successful_runs = int(run_counts["successful_runs"] or 0)
        p95_index = max(0, math.ceil(len(latencies) * 0.95) - 1)
        return {
            "total_runs": int(run_counts["total_runs"] or 0),
            "labeled_runs": labeled_runs,
            "successful_runs": successful_runs,
            "failed_runs": int(run_counts["failed_runs"] or 0),
            "success_rate": successful_runs / labeled_runs if labeled_runs else None,
            "scored_runs": len(scored_runs),
            "alerting_runs": len(alert_runs),
            "alert_rate": len(alert_runs) / len(scored_runs) if scored_runs else None,
            "score_count": len(score_rows),
            "unavailable_scores": sum(
                row["status"] == "unavailable" for row in score_rows
            ),
            "domains": [row["domain"] for row in domain_rows],
            "median_latency_ms": median(latencies) if latencies else None,
            "p95_latency_ms": latencies[p95_index] if latencies else None,
            "model_versions": [
                {"model_version": version, "run_count": len(run_ids)}
                for version, run_ids in sorted(
                    model_runs.items(), key=lambda item: (-len(item[1]), item[0])
                )
            ],
        }

    def run_exists(self, run_id: str) -> bool:
        with self._connection() as connection:
            return (
                connection.execute(
                    "SELECT 1 FROM runs WHERE run_id = ?", (run_id,)
                ).fetchone()
                is not None
            )

    def create_replay(
        self,
        *,
        replay_id: str,
        run_id: str,
        fixture_events: list[dict[str, Any]],
        speed: float,
    ) -> dict[str, Any]:
        now = _now()
        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO replay_sessions (
                    replay_id, run_id, status, cursor, speed, total_events,
                    fixture_json,
                    created_at, updated_at
                ) VALUES (?, ?, 'running', 0, ?, ?, ?, ?, ?)
                """,
                (
                    replay_id,
                    run_id,
                    speed,
                    len(fixture_events),
                    _json(fixture_events),
                    now,
                    now,
                ),
            )
            connection.commit()
        result = self.get_replay(replay_id)
        if result is None:
            raise RuntimeError("created replay could not be read back")
        return result

    def get_replay(
        self, replay_id: str, *, include_events: bool = False
    ) -> dict[str, Any] | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM replay_sessions WHERE replay_id = ?", (replay_id,)
            ).fetchone()
        if row is None:
            return None
        result = dict(row)
        fixture_json = result.pop("fixture_json")
        if include_events:
            result["fixture_events"] = json.loads(fixture_json)
        return result

    def replay_for_run(self, run_id: str) -> dict[str, Any] | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT replay_id FROM replay_sessions WHERE run_id = ?", (run_id,)
            ).fetchone()
        return None if row is None else self.get_replay(row["replay_id"])

    def replay_status_for_run(self, run_id: str) -> str | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT status FROM replay_sessions WHERE run_id = ?", (run_id,)
            ).fetchone()
        return None if row is None else str(row["status"])

    def update_replay(
        self,
        replay_id: str,
        *,
        status: str | None = None,
        cursor: int | None = None,
        speed: float | None = None,
        steps_remaining: int | None = None,
    ) -> dict[str, Any]:
        if (
            status is None
            and cursor is None
            and speed is None
            and steps_remaining is None
        ):
            raise ValueError("at least one replay field must be updated")
        assignments: list[str] = []
        values: list[Any] = []
        for column, value in (
            ("status", status),
            ("cursor", cursor),
            ("speed", speed),
            ("steps_remaining", steps_remaining),
        ):
            if value is not None:
                assignments.append(f"{column} = ?")
                values.append(value)
        assignments.append("updated_at = ?")
        values.append(_now())
        values.append(replay_id)
        with self._connection() as connection:
            cursor_result = connection.execute(
                f"UPDATE replay_sessions SET {', '.join(assignments)} "
                "WHERE replay_id = ?",
                values,
            )
            if cursor_result.rowcount == 0:
                raise RunNotFound(replay_id)
            connection.commit()
        result = self.get_replay(replay_id)
        if result is None:
            raise RuntimeError("updated replay could not be read back")
        return result

    def pause_incomplete_replays(self) -> None:
        with self._connection() as connection:
            connection.execute(
                """
                UPDATE replay_sessions
                SET status = 'paused', updated_at = ?
                WHERE status = 'running'
                """,
                (_now(),),
            )
            connection.commit()

    def experiments(self, *, limit: int, offset: int) -> list[dict[str, Any]]:
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT experiment_id, payload_json, created_at
                FROM experiments ORDER BY created_at DESC, experiment_id
                LIMIT ? OFFSET ?
                """,
                (limit, offset),
            ).fetchall()
        return [
            {
                "experiment_id": row["experiment_id"],
                "result": json.loads(row["payload_json"]),
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    def save_experiment(
        self, experiment_id: str, payload: dict[str, Any]
    ) -> dict[str, Any]:
        if not experiment_id.strip():
            raise ValueError("experiment_id must not be blank")
        if payload.get("synthetic") is not True:
            raise ValueError("sandbox experiment payload must be labeled synthetic")
        created_at = _now()
        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO experiments (experiment_id, payload_json, created_at)
                VALUES (?, ?, ?)
                """,
                (experiment_id, _json(payload), created_at),
            )
            connection.commit()
        return {
            "experiment_id": experiment_id,
            "result": payload,
            "created_at": created_at,
        }


def _event_payload(event: Event) -> dict[str, Any]:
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


def _event_from_payload(payload: dict[str, Any]) -> Event:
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
        source_index=payload["source_index"],
    )


def _score_dict(row: sqlite3.Row) -> dict[str, Any]:
    result = dict(row)
    result["ood"] = bool(result["ood"])
    result["reasons"] = json.loads(result.pop("reasons_json"))
    return result


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")
