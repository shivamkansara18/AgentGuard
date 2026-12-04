"""Canonical JSONL serialization and checksummed dataset manifests."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from agentguard.data.schema import Event, EventKind, EventStatus, Outcome, Trace


def trace_to_dict(trace: Trace) -> dict[str, Any]:
    result = asdict(trace)
    result["outcome"] = trace.outcome.value
    result["events"] = [
        {
            **asdict(event),
            "kind": event.kind.value,
            "status": event.status.value,
        }
        for event in trace.events
    ]
    return result


def trace_from_dict(value: dict[str, Any]) -> Trace:
    events = tuple(
        Event(
            **{
                **event,
                "kind": EventKind(event["kind"]),
                "status": EventStatus(event["status"]),
            }
        )
        for event in value["events"]
    )
    return Trace(
        **{
            **{key: item for key, item in value.items() if key != "events"},
            "events": events,
            "outcome": Outcome(value["outcome"]),
        }
    )


def trace_fingerprint(trace: Trace) -> str:
    """Hash normalized trace content without row/event identity fields."""
    payload = trace_to_dict(trace)
    payload.pop("run_id")
    payload.pop("source_index")
    for event in payload["events"]:
        event.pop("event_id")
        event.pop("seq")
        event.pop("source_index")
    serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def write_jsonl(path: Path, traces: Iterable[Trace]) -> tuple[int, str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as output:
        for trace in traces:
            line = json.dumps(trace_to_dict(trace), ensure_ascii=False, sort_keys=True)
            output.write(line)
            output.write("\n")
            digest.update((line + "\n").encode("utf-8"))
            count += 1
    return count, digest.hexdigest()


def read_jsonl(path: Path) -> Iterator[Trace]:
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
                yield trace_from_dict(value)
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
                raise ValueError(
                    f"invalid canonical trace at line {line_number}"
                ) from error


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_rejection_report(
    path: Path,
    rejected: Counter[str],
    details: Sequence[dict[str, int | str]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "rejected_records": sum(rejected.values()),
        "reasons": dict(sorted(rejected.items())),
        "records": list(details),
    }
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
