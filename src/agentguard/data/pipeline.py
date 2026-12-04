"""Materialize reproducible grouped data splits and their audit manifest."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from agentguard.data.normalize import read_jsonl, sha256_file, write_jsonl
from agentguard.data.schema import Outcome, Trace
from agentguard.data.split import DEFAULT_SPLIT_RATIOS, split_traces


def materialize_splits(
    *,
    input_path: Path,
    output_dir: Path,
    seed: int,
    group_by: str,
) -> dict[str, Any]:
    traces = list(read_jsonl(input_path))
    splits = split_traces(traces, seed=seed, group_by=group_by)
    output_dir.mkdir(parents=True, exist_ok=True)

    split_details: dict[str, dict[str, Any]] = {}
    for split_name, split_traces_for_name in splits.items():
        path = output_dir / f"{split_name}.jsonl"
        count, digest = write_jsonl(path, split_traces_for_name)
        split_details[split_name] = {
            "path": str(path),
            "count": count,
            "sha256": digest,
            "task_count": len({trace.task_id for trace in split_traces_for_name}),
            "repository_count": len(
                {
                    trace.repository_id
                    for trace in split_traces_for_name
                    if trace.repository_id
                }
            ),
            "outcomes": {
                outcome.value: sum(
                    trace.outcome is outcome for trace in split_traces_for_name
                )
                for outcome in (Outcome.SUCCESS, Outcome.FAILURE)
            },
        }

    manifest = {
        "format_version": "1",
        "input_path": str(input_path),
        "input_sha256": sha256_file(input_path),
        "seed": seed,
        "group_by": group_by,
        "ratios": dict(DEFAULT_SPLIT_RATIOS),
        "source_outcomes": dict(Counter(trace.outcome.value for trace in traces)),
        "splits": split_details,
    }
    manifest_path = output_dir / "split-manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def verify_split_files(paths: list[Path], *, group_by: str = "repository") -> None:
    """Re-load materialized splits and check group/task disjointness."""
    from agentguard.data.split import verify_split_integrity

    split_traces_by_name: dict[str, list[Trace]] = {
        path.stem: list(read_jsonl(path)) for path in paths
    }
    verify_split_integrity(split_traces_by_name, group_by=group_by)
