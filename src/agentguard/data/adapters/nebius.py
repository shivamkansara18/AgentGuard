"""Normalizer for the pinned Nebius SWE-agent trajectory release."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from agentguard.data.schema import Event, EventKind, EventStatus, Outcome, Trace
from agentguard.data.sources import (
    ALLOWED_REPOSITORY_LICENSES,
    NEBIUS_TRAJECTORIES,
    canonical_license_id,
)
from agentguard.runtime.redaction import redact_text


@dataclass(frozen=True, slots=True)
class RepositoryMetadata:
    repository_id: str
    license_id: str


class RecordRejected(ValueError):
    """A public source record failed an explicit import gate."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def _trajectory_items(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as error:
            raise RecordRejected("INVALID_TRAJECTORY_JSON") from error
    if not isinstance(value, list):
        raise RecordRejected("TRAJECTORY_NOT_LIST")
    if any(not isinstance(item, dict) for item in value):
        raise RecordRejected("INVALID_TRAJECTORY_ITEM")
    return value


def _run_id(source_index: int, task_id: str, model_name: str) -> str:
    identity = (
        f"{NEBIUS_TRAJECTORIES['revision']}:{source_index}:{task_id}:{model_name}"
    )
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()[:32]


def normalize_nebius_record(
    record: Mapping[str, Any],
    *,
    source_index: int,
    task_metadata: Mapping[str, RepositoryMetadata],
) -> Trace:
    """Convert one labeled source row, excluding all model-authored text."""
    if source_index < 0:
        raise RecordRejected("INVALID_SOURCE_INDEX")

    instance_id = record.get("instance_id")
    if not isinstance(instance_id, str) or not instance_id.strip():
        raise RecordRejected("MISSING_INSTANCE_ID")

    target = record.get("target")
    if type(target) is not bool:
        raise RecordRejected("INVALID_TARGET")

    metadata = task_metadata.get(instance_id)
    if metadata is None:
        raise RecordRejected("MISSING_LICENSE_METADATA")
    if metadata.license_id not in ALLOWED_REPOSITORY_LICENSES:
        raise RecordRejected("REPOSITORY_LICENSE_NOT_ALLOWLISTED")

    trajectory = _trajectory_items(record.get("trajectory"))
    allowed_roles = {"system", "user", "ai"}
    for item in trajectory:
        role = item.get("role")
        if not isinstance(role, str) or role not in allowed_roles:
            raise RecordRejected("UNKNOWN_TRAJECTORY_ROLE")

    task_index: int | None = None
    task_text: str | None = None
    for index, item in enumerate(trajectory):
        if item.get("role") == "user":
            text = item.get("text")
            if isinstance(text, str) and text.strip():
                task_index = index
                task_text = text
                break
    if task_index is None or task_text is None:
        raise RecordRejected("MISSING_TASK_TEXT")

    events: list[Event] = []
    for source_event_index, item in enumerate(
        trajectory[task_index + 1 :], start=task_index + 1
    ):
        if item["role"] != "user":
            continue
        text = item.get("text")
        if not isinstance(text, str) or not text.strip():
            continue
        events.append(
            Event(
                event_id=f"e{len(events)}",
                seq=len(events),
                kind=EventKind.ENVIRONMENT,
                actor="environment",
                status=EventStatus.UNKNOWN,
                observation_text=redact_text(text),
                source_index=source_event_index,
            )
        )
    if not events:
        raise RecordRejected("NO_OBSERVATIONS")

    model_name = record.get("model_name")
    if not isinstance(model_name, str):
        model_name = "unknown"
    return Trace(
        run_id=_run_id(source_index, instance_id, model_name),
        task_id=instance_id,
        task_text=redact_text(task_text),
        events=tuple(events),
        outcome=Outcome.SUCCESS if target else Outcome.FAILURE,
        synthetic=False,
        source=NEBIUS_TRAJECTORIES["dataset"],
        source_revision=NEBIUS_TRAJECTORIES["revision"],
        repository_id=metadata.repository_id,
        repository_license=metadata.license_id,
        agent_model=model_name,
        agent_framework="swe-agent",
        source_index=source_index,
    )


def build_task_metadata(
    records: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, RepositoryMetadata], set[str]]:
    """Index task licenses, returning IDs with contradictory metadata separately."""
    metadata: dict[str, RepositoryMetadata] = {}
    conflicts: set[str] = set()
    for record in records:
        instance_id = record.get("instance_id")
        repository_id = record.get("repo")
        license_id = record.get("license")
        if not all(
            isinstance(value, str) and value.strip()
            for value in (instance_id, repository_id, license_id)
        ):
            continue
        current = RepositoryMetadata(
            repository_id.strip(), canonical_license_id(license_id)
        )
        previous = metadata.setdefault(instance_id, current)
        if previous != current:
            conflicts.add(instance_id)
    for instance_id in conflicts:
        metadata.pop(instance_id, None)
    return metadata, conflicts
