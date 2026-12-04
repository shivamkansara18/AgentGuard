"""Minimal canonical trace types used by the initial offline smoke check."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class EventKind(StrEnum):
    USER_MESSAGE = "user_message"
    ASSISTANT_MESSAGE = "assistant_message"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    ENVIRONMENT = "environment"


class EventStatus(StrEnum):
    OK = "ok"
    ERROR = "error"
    TIMEOUT = "timeout"
    UNKNOWN = "unknown"


class Outcome(StrEnum):
    SUCCESS = "success"
    FAILURE = "failure"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class Event:
    event_id: str
    seq: int
    kind: EventKind
    actor: str
    status: EventStatus = EventStatus.UNKNOWN
    tool_name: str | None = None
    call_id: str | None = None
    action_text: str | None = None
    observation_text: str | None = None
    source_index: int | None = None

    def __post_init__(self) -> None:
        if not self.event_id.strip():
            raise ValueError("event_id must not be empty")
        if self.seq < 0:
            raise ValueError("seq must be non-negative")
        if self.source_index is not None and self.source_index < 0:
            raise ValueError("source_index must be non-negative")
        if not self.actor.strip():
            raise ValueError("actor must not be empty")
        if self.call_id is not None and (
            not self.call_id.strip() or len(self.call_id) > 256
        ):
            raise ValueError("call_id must contain 1 to 256 non-whitespace characters")
        for field_name in ("tool_name", "action_text", "observation_text"):
            value = getattr(self, field_name)
            if value is not None and len(value) > 65_536:
                raise ValueError(f"{field_name} exceeds the 64 KiB limit")


@dataclass(frozen=True, slots=True)
class Trace:
    run_id: str
    task_id: str
    task_text: str
    events: tuple[Event, ...]
    outcome: Outcome
    synthetic: bool
    schema_version: str = "1.0"
    source: str = "local"
    source_revision: str | None = None
    repository_id: str | None = None
    domain: str = "software_engineering"
    agent_framework: str = "unknown"
    repository_license: str | None = None
    agent_model: str | None = None
    source_index: int | None = None

    def __post_init__(self) -> None:
        for field_name in ("run_id", "task_id", "task_text", "schema_version"):
            if not getattr(self, field_name).strip():
                raise ValueError(f"{field_name} must not be empty")
        if len(self.task_text) > 65_536:
            raise ValueError("task_text exceeds the 64 KiB limit")
        if self.source_index is not None and self.source_index < 0:
            raise ValueError("source_index must be non-negative")
        event_ids = [event.event_id for event in self.events]
        if len(event_ids) != len(set(event_ids)):
            raise ValueError("event_id values must be unique within a run")
        if [event.seq for event in self.events] != list(range(len(self.events))):
            raise ValueError("event seq values must be contiguous and start at zero")
