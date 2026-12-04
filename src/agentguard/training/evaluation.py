"""Nonterminal run-weighted evaluation at pooled and relative checkpoints."""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
from numpy.typing import NDArray

from agentguard.training.dataset import FeatureDataset, equal_run_weights
from agentguard.training.metrics import (
    binary_metrics,
    repository_bootstrap_intervals,
)

CHECKPOINT_FRACTIONS = (0.25, 0.50, 0.75)


def evaluate_split(
    dataset: FeatureDataset,
    scores: NDArray[np.float64],
    *,
    threshold: float,
    bootstrap_resamples: int = 0,
    seed: int = 42,
) -> dict[str, object]:
    if len(scores) != len(dataset.labels):
        raise ValueError("prediction count does not match the dataset")
    eligible = dataset.nonterminal_mask
    if not eligible.any():
        raise ValueError("split has no labeled nonterminal prefixes")
    labels = dataset.labels[eligible]
    selected_scores = scores[eligible]
    weights = equal_run_weights(dataset, eligible)
    selected_runs = tuple(
        run_id
        for run_id, include in zip(dataset.run_ids, eligible, strict=True)
        if include
    )
    selected_groups = tuple(
        group_id
        for group_id, include in zip(dataset.group_ids, eligible, strict=True)
        if include
    )
    pooled = binary_metrics(labels, selected_scores, weights, threshold=threshold)
    pooled["trace_count"] = len(set(selected_runs))
    pooled["group_count"] = len(set(selected_groups))
    pooled["aggregation"] = "run_weighted_nonterminal_prefixes"
    if bootstrap_resamples:
        pooled["repository_bootstrap_95_ci"] = repository_bootstrap_intervals(
            labels,
            selected_scores,
            weights,
            selected_groups,
            resamples=bootstrap_resamples,
            seed=seed,
        )

    return {
        "pooled_nonterminal": pooled,
        "relative_checkpoints": _evaluate_checkpoints(
            dataset, scores, threshold=threshold
        ),
    }


def _evaluate_checkpoints(
    dataset: FeatureDataset,
    scores: NDArray[np.float64],
    *,
    threshold: float,
) -> dict[str, dict[str, object]]:
    eligible_rows_by_run: dict[str, list[int]] = defaultdict(list)
    for row_index, (run_id, eligible) in enumerate(
        zip(dataset.run_ids, dataset.nonterminal_mask, strict=True)
    ):
        if eligible:
            eligible_rows_by_run[run_id].append(row_index)

    checkpoint_metrics: dict[str, dict[str, object]] = {}
    for fraction in CHECKPOINT_FRACTIONS:
        selected: list[int] = []
        for indices in eligible_rows_by_run.values():
            trace_length = int(dataset.trace_lengths[indices[0]])
            checkpoint = max(
                1,
                min(trace_length - 1, math.ceil((trace_length - 1) * fraction)),
            )
            match = next(
                (
                    index
                    for index in indices
                    if dataset.prefix_indices[index] == checkpoint
                ),
                None,
            )
            if match is None:
                raise RuntimeError("relative checkpoint prefix is missing")
            selected.append(match)
        selected_indices = np.asarray(selected, dtype=np.int64)
        labels = dataset.labels[selected_indices]
        weights = np.ones(len(selected_indices), dtype=np.float64)
        metrics = binary_metrics(
            labels, scores[selected_indices], weights, threshold=threshold
        )
        metrics["aggregation"] = "one_prefix_per_run"
        metrics["checkpoint_fraction_of_nonterminal_trace"] = fraction
        metrics["trace_count"] = len(selected_indices)
        checkpoint_metrics[f"{fraction:.0%}"] = metrics
    return checkpoint_metrics
