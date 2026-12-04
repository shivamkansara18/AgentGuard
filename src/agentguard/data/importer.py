"""Opt-in streaming import for the pinned, licensed Nebius dataset rows."""

from __future__ import annotations

import json
import math
import random
from collections import Counter
from collections.abc import Callable, Iterator
from pathlib import Path
from statistics import median
from typing import Any

from agentguard.data.adapters.nebius import (
    RecordRejected,
    build_task_metadata,
    normalize_nebius_record,
)
from agentguard.data.normalize import (
    sha256_file,
    trace_fingerprint,
    write_jsonl,
    write_rejection_report,
)
from agentguard.data.schema import Outcome, Trace
from agentguard.data.sources import (
    ALLOWED_REPOSITORY_LICENSES,
    NEBIUS_TASK_METADATA,
    NEBIUS_TRAJECTORIES,
)


def _stream_dataset(
    dataset: str, revision: str, split: str
) -> Iterator[dict[str, Any]]:
    try:
        from datasets import load_dataset
    except ModuleNotFoundError as error:
        if error.name != "datasets":
            raise
        raise RuntimeError(
            "Dataset import requires the optional extra: uv sync --extra data"
        ) from error

    stream = load_dataset(
        dataset,
        split=split,
        revision=revision,
        streaming=True,
    )
    yield from stream


def import_nebius_sample(
    *,
    limit: int,
    output: Path,
    seed: int = 42,
    progress: Callable[[int, int, int], None] | None = None,
) -> dict[str, Any]:
    """Uniformly reservoir-sample eligible rows; persist normalized observations only."""
    if limit < 1:
        raise ValueError("limit must be a positive number of normalized traces")

    metadata_rows = list(
        _stream_dataset(
            NEBIUS_TASK_METADATA["dataset"],
            NEBIUS_TASK_METADATA["revision"],
            NEBIUS_TASK_METADATA["split"],
        )
    )
    task_metadata, conflicting_tasks = build_task_metadata(metadata_rows)

    rejected: Counter[str] = Counter()
    rejection_details: list[dict[str, int | str]] = []
    reservoir: list[Trace] = []
    eligible_count = 0
    eligible_outcomes: Counter[str] = Counter()
    rng = random.Random(seed)
    seen_fingerprints: set[str] = set()
    seen = 0
    for source_index, record in enumerate(
        _stream_dataset(
            NEBIUS_TRAJECTORIES["dataset"],
            NEBIUS_TRAJECTORIES["revision"],
            NEBIUS_TRAJECTORIES["split"],
        )
    ):
        seen += 1
        try:
            trace = normalize_nebius_record(
                record, source_index=source_index, task_metadata=task_metadata
            )
            fingerprint = trace_fingerprint(trace)
            if fingerprint in seen_fingerprints:
                rejected["DUPLICATE_EXACT_TRACE"] += 1
                rejection_details.append(
                    {"source_index": source_index, "reason": "DUPLICATE_EXACT_TRACE"}
                )
                continue
            seen_fingerprints.add(fingerprint)
            eligible_count += 1
            eligible_outcomes[trace.outcome.value] += 1
            if len(reservoir) < limit:
                reservoir.append(trace)
            else:
                replacement_index = rng.randrange(eligible_count)
                if replacement_index < limit:
                    reservoir[replacement_index] = trace
        except RecordRejected as error:
            rejected[error.code] += 1
            rejection_details.append(
                {"source_index": source_index, "reason": error.code}
            )
        if progress is not None and seen % 1_000 == 0:
            progress(seen, eligible_count, len(reservoir))

    if seen == 0:
        raise RuntimeError("The pinned source returned no records")

    reservoir.sort(
        key=lambda trace: trace.source_index if trace.source_index is not None else -1
    )
    count, output_digest = write_jsonl(output, reservoir)
    rejection_path = output.with_suffix(output.suffix + ".rejections.json")
    write_rejection_report(rejection_path, rejected, rejection_details)
    manifest_path = output.with_suffix(output.suffix + ".manifest.json")
    lengths = sorted(len(trace.events) for trace in reservoir)
    manifest = {
        "format_version": "1",
        "source": NEBIUS_TRAJECTORIES["dataset"],
        "source_revision": NEBIUS_TRAJECTORIES["revision"],
        "source_license": NEBIUS_TRAJECTORIES["license"],
        "source_card": NEBIUS_TRAJECTORIES["card_url"],
        "source_split": NEBIUS_TRAJECTORIES["split"],
        "license_metadata_source": NEBIUS_TASK_METADATA["dataset"],
        "license_metadata_revision": NEBIUS_TASK_METADATA["revision"],
        "license_metadata_license": NEBIUS_TASK_METADATA["license"],
        "license_metadata_card": NEBIUS_TASK_METADATA["card_url"],
        "license_allowlist": sorted(ALLOWED_REPOSITORY_LICENSES),
        "synthetic": False,
        "sample_method": "uniform_reservoir_over_eligible_rows",
        "sample_seed": seed,
        "sample_limit": limit,
        "source_rows_seen": seen,
        "eligible_source_rows": eligible_count,
        "conflicting_license_tasks": len(conflicting_tasks),
        "eligible_outcomes": dict(sorted(eligible_outcomes.items())),
        "normalized_traces": count,
        "statistics": {
            "task_count": len({trace.task_id for trace in reservoir}),
            "repository_count": len(
                {trace.repository_id for trace in reservoir if trace.repository_id}
            ),
            "agent_model_counts": dict(
                sorted(
                    Counter(
                        trace.agent_model or "unknown" for trace in reservoir
                    ).items()
                )
            ),
            "repository_license_counts": dict(
                sorted(
                    Counter(
                        trace.repository_license or "unknown" for trace in reservoir
                    ).items()
                )
            ),
            "event_count": sum(lengths),
            "events_per_trace": {
                "min": lengths[0] if lengths else None,
                "median": median(lengths) if lengths else None,
                "p95": lengths[max(0, math.ceil(len(lengths) * 0.95) - 1)]
                if lengths
                else None,
                "max": lengths[-1] if lengths else None,
            },
        },
        "outcomes": {
            outcome.value: sum(trace.outcome is outcome for trace in reservoir)
            for outcome in (Outcome.SUCCESS, Outcome.FAILURE)
        },
        "normalized_jsonl": str(output),
        "normalized_sha256": output_digest,
        "rejection_report": str(rejection_path),
        "rejection_report_sha256": sha256_file(rejection_path),
        "records_rejected": sum(rejected.values()),
        "rejection_reasons": dict(sorted(rejected.items())),
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest
