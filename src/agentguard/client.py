"""Synchronous and asyncio-friendly SDK clients for the AgentGuard API."""

from __future__ import annotations

import asyncio
import json
import time
import urllib.error
import urllib.request
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Self

from agentguard.data.schema import EventKind, EventStatus, Outcome
from agentguard.runtime.redaction import redact_text


class AgentGuardHTTPError(RuntimeError):
    def __init__(self, status: int, payload: Any) -> None:
        super().__init__(f"AgentGuard API returned HTTP {status}")
        self.status = status
        self.payload = payload


class AgentGuardClient:
    """Small dependency-free client; transport retries preserve event identity."""

    def __init__(
        self,
        base_url: str,
        *,
        timeout: float = 5.0,
        token: str | None = None,
        max_retries: int = 3,
        backoff_seconds: float = 0.1,
        fail_open: bool = False,
        offline_log: Path | None = None,
    ) -> None:
        if not base_url.startswith(("http://", "https://")):
            raise ValueError("base_url must use http or https")
        if timeout <= 0 or max_retries < 0 or backoff_seconds < 0:
            raise ValueError("timeout/retry settings are invalid")
        if fail_open and offline_log is None:
            raise ValueError("fail_open requires an offline_log path")
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.token = token
        self.max_retries = max_retries
        self.backoff_seconds = backoff_seconds
        self.fail_open = fail_open
        self.offline_log = offline_log
        self._run_id: str | None = None
        self._next_seq = 0
        self._closed = False
        self._offline = False
        self._pending_event: dict[str, Any] | None = None

    def start_run(
        self,
        task_text: str,
        *,
        framework: str = "unknown",
        domain: str = "unknown",
        mode: str = "monitor",
    ) -> dict[str, Any]:
        self._ensure_open()
        result = self._request(
            "POST",
            "/v1/runs",
            {
                "task_text": task_text,
                "framework": framework,
                "domain": domain,
                "mode": mode,
            },
            retry=False,
        )
        self._run_id = result["run_id"]
        self._next_seq = 0
        return result

    def record_action(
        self,
        action_text: str,
        *,
        tool_name: str | None = None,
        call_id: str | None = None,
        event_id: str | None = None,
    ) -> dict[str, Any]:
        return self.record_event(
            EventKind.TOOL_CALL,
            actor="agent",
            action_text=action_text,
            tool_name=tool_name,
            call_id=call_id,
            event_id=event_id,
        )

    def record_observation(
        self,
        observation_text: str,
        *,
        tool_name: str | None = None,
        call_id: str | None = None,
        status: EventStatus = EventStatus.UNKNOWN,
        event_id: str | None = None,
    ) -> dict[str, Any]:
        return self.record_event(
            EventKind.TOOL_RESULT,
            actor="environment",
            observation_text=observation_text,
            tool_name=tool_name,
            call_id=call_id,
            status=status,
            event_id=event_id,
        )

    def record_message(
        self,
        text: str,
        *,
        actor: str = "assistant",
        kind: EventKind = EventKind.ASSISTANT_MESSAGE,
        event_id: str | None = None,
    ) -> dict[str, Any]:
        if kind not in {EventKind.USER_MESSAGE, EventKind.ASSISTANT_MESSAGE}:
            raise ValueError("record_message requires a user or assistant message kind")
        return self.record_event(
            kind,
            actor=actor,
            action_text=text,
            event_id=event_id,
        )

    def record_event(
        self,
        kind: EventKind,
        *,
        actor: str,
        event_id: str | None = None,
        status: EventStatus = EventStatus.UNKNOWN,
        tool_name: str | None = None,
        call_id: str | None = None,
        action_text: str | None = None,
        observation_text: str | None = None,
    ) -> dict[str, Any]:
        run_id = self._require_run()
        payload = {
            "event_id": event_id or str(uuid.uuid4()),
            "seq": self._next_seq,
            "kind": kind.value,
            "actor": actor,
            "status": status.value,
            "tool_name": tool_name,
            "call_id": call_id,
            "action_text": action_text,
            "observation_text": observation_text,
        }
        if self._pending_event is not None:
            if event_id is None:
                payload["event_id"] = self._pending_event["event_id"]
            if payload != self._pending_event:
                raise RuntimeError(
                    "retry the unacknowledged event before recording another event"
                )
            payload = self._pending_event
        else:
            self._pending_event = payload
        if self._offline:
            return self._record_offline(run_id, payload)
        try:
            result = self._request(
                "POST",
                f"/v1/runs/{run_id}/events",
                payload,
                retry=True,
            )
        except AgentGuardHTTPError as error:
            accepted = (
                isinstance(error.payload, dict)
                and error.payload.get("accepted") is True
            )
            if accepted:
                self._next_seq += 1
                self._pending_event = None
            raise
        except (urllib.error.URLError, TimeoutError):
            if not self.fail_open or self.offline_log is None:
                raise
            self._offline = True
            return self._record_offline(run_id, payload)
        if result.get("accepted") is True:
            self._next_seq += 1
            self._pending_event = None
        return result

    def finalize(self, outcome: Outcome, *, provenance: str) -> dict[str, Any]:
        if self._offline:
            raise RuntimeError("offline events must be replayed before finalization")
        run_id = self._require_run()
        return self._request(
            "POST",
            f"/v1/runs/{run_id}/finalize",
            {"outcome": outcome.value, "provenance": provenance},
            retry=False,
        )

    def get_recommendation(self) -> dict[str, Any] | None:
        run_id = self._require_run()
        run = self._request("GET", f"/v1/runs/{run_id}")
        return run.get("current_score")

    def close(self) -> None:
        self._closed = True

    def __enter__(self) -> Self:
        self._ensure_open()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        *,
        retry: bool,
    ) -> dict[str, Any]:
        self._ensure_open()
        data = (
            json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
            if payload is not None
            else None
        )
        headers = {"Accept": "application/json"}
        if data is not None:
            headers["Content-Type"] = "application/json"
        if self.token is not None:
            headers["Authorization"] = f"Bearer {self.token}"
        request = urllib.request.Request(
            self.base_url + path,
            data=data,
            headers=headers,
            method=method,
        )
        attempts = self.max_retries + 1 if retry else 1
        for attempt in range(attempts):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    value = json.loads(response.read().decode("utf-8"))
                if not isinstance(value, dict):
                    raise TypeError("AgentGuard API response must be a JSON object")
                return value
            except urllib.error.HTTPError as error:
                body = error.read().decode("utf-8", errors="replace")
                try:
                    details: Any = json.loads(body)
                except json.JSONDecodeError:
                    details = {"detail": body}
                raise AgentGuardHTTPError(error.code, details) from error
            except (urllib.error.URLError, TimeoutError):
                if attempt + 1 >= attempts:
                    raise
                time.sleep(min(self.backoff_seconds * (2**attempt), 2.0))
        raise RuntimeError("request retry loop ended unexpectedly")

    def _require_run(self) -> str:
        self._ensure_open()
        if self._run_id is None:
            raise RuntimeError("start_run must be called before run operations")
        return self._run_id

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("AgentGuardClient is closed")

    def _write_offline_event(self, run_id: str, payload: dict[str, Any]) -> None:
        if self.offline_log is None:
            raise RuntimeError("offline log is not configured")
        self.offline_log.parent.mkdir(parents=True, exist_ok=True)
        sanitized = {
            key: redact_text(value, max_length=65_536)
            if isinstance(value, str)
            else value
            for key, value in payload.items()
        }
        record = {
            "run_id": run_id,
            "event": sanitized,
            "created_at": datetime.now(UTC).isoformat(timespec="milliseconds"),
        }
        with self.offline_log.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")

    def _record_offline(self, run_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        self._write_offline_event(run_id, payload)
        self._next_seq += 1
        self._pending_event = None
        return {
            "accepted": False,
            "offline": True,
            "event_id": payload["event_id"],
            "accepted_seq": payload["seq"],
            "score": {
                "calibrated_risk": None,
                "status": "unavailable",
                "recommendation": "ABSTAIN",
                "policy_reason": "MONITOR_OFFLINE",
            },
        }


class AsyncAgentGuardClient:
    """Async wrapper suitable for event loops without a second HTTP dependency."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._client = AgentGuardClient(*args, **kwargs)

    async def start_run(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return await asyncio.to_thread(self._client.start_run, *args, **kwargs)

    async def record_action(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return await asyncio.to_thread(self._client.record_action, *args, **kwargs)

    async def record_observation(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return await asyncio.to_thread(self._client.record_observation, *args, **kwargs)

    async def record_message(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return await asyncio.to_thread(self._client.record_message, *args, **kwargs)

    async def record_event(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return await asyncio.to_thread(self._client.record_event, *args, **kwargs)

    async def finalize(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return await asyncio.to_thread(self._client.finalize, *args, **kwargs)

    async def get_recommendation(self) -> dict[str, Any] | None:
        return await asyncio.to_thread(self._client.get_recommendation)

    async def close(self) -> None:
        self._client.close()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()
