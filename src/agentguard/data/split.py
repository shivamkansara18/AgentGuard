"""Deterministic group-disjoint train/validation/calibration/test assignment."""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence

from agentguard.data.schema import Outcome, Trace

DEFAULT_SPLIT_RATIOS = {
    "train": 0.70,
    "validation": 0.10,
    "calibration": 0.10,
    "test": 0.10,
}


def _group_key(trace: Trace, group_by: str) -> str:
    if group_by == "repository":
        return trace.repository_id or trace.task_id
    if group_by == "task":
        return trace.task_id
    raise ValueError("group_by must be 'repository' or 'task'")


def split_traces(
    traces: Sequence[Trace],
    *,
    seed: int = 42,
    group_by: str = "repository",
    ratios: Mapping[str, float] = DEFAULT_SPLIT_RATIOS,
) -> dict[str, list[Trace]]:
    """Assign all traces from a task/repository group to exactly one split."""
    if len(ratios) < 2 or any(value <= 0 for value in ratios.values()):
        raise ValueError("split ratios must contain at least two positive values")
    if abs(sum(ratios.values()) - 1.0) > 1e-9:
        raise ValueError("split ratios must sum to 1")
    if len({trace.run_id for trace in traces}) != len(traces):
        raise ValueError("run_id values must be unique before splitting")

    groups: dict[str, list[Trace]] = defaultdict(list)
    for trace in traces:
        groups[_group_key(trace, group_by)].append(trace)
    if len(groups) < len(ratios):
        raise ValueError(
            f"need at least {len(ratios)} independent {group_by} groups; found {len(groups)}"
        )

    split_names = list(ratios)
    totals = Counter(
        {
            "all": len(traces),
            "success": sum(trace.outcome is Outcome.SUCCESS for trace in traces),
            "failure": sum(trace.outcome is Outcome.FAILURE for trace in traces),
        }
    )
    targets = {
        name: {key: value * ratio for key, value in totals.items()}
        for name, ratio in ratios.items()
    }
    current = {name: Counter() for name in split_names}
    ordered_groups = list(groups.items())
    random.Random(seed).shuffle(ordered_groups)
    ordered_groups.sort(key=lambda item: (-len(item[1]), item[0]))

    result = {name: [] for name in split_names}
    for group_id, items in ordered_groups:
        group_counts = Counter(
            {
                "all": len(items),
                "success": sum(trace.outcome is Outcome.SUCCESS for trace in items),
                "failure": sum(trace.outcome is Outcome.FAILURE for trace in items),
            }
        )
        best_split = min(
            split_names,
            key=lambda name: (
                _objective(current, targets, name, group_counts, split_names),
                name,
            ),
        )
        result[best_split].extend(items)
        current[best_split].update(group_counts)

    verify_split_integrity(result, group_by=group_by)
    return result


def _objective(
    current: Mapping[str, Counter[str]],
    targets: Mapping[str, Mapping[str, float]],
    candidate: str,
    group_counts: Counter[str],
    split_names: Sequence[str],
) -> float:
    score = 0.0
    for split_name in split_names:
        for label in ("all", "success", "failure"):
            count = current[split_name][label]
            if split_name == candidate:
                count += group_counts[label]
            target = targets[split_name][label]
            if target:
                score += ((count - target) / target) ** 2
    return score


def verify_split_integrity(
    splits: Mapping[str, Sequence[Trace]], *, group_by: str = "repository"
) -> None:
    group_assignments: dict[str, str] = {}
    task_assignments: dict[str, str] = {}
    run_ids: set[str] = set()
    for split_name, traces in splits.items():
        for trace in traces:
            group_id = _group_key(trace, group_by)
            previous_split = group_assignments.setdefault(group_id, split_name)
            if previous_split != split_name:
                raise ValueError(f"group overlap detected for {group_by} {group_id}")
            previous_task_split = task_assignments.setdefault(trace.task_id, split_name)
            if previous_task_split != split_name:
                raise ValueError(f"task overlap detected for task {trace.task_id}")
            if trace.run_id in run_ids:
                raise ValueError(
                    f"duplicate run_id found across splits: {trace.run_id}"
                )
            run_ids.add(trace.run_id)
