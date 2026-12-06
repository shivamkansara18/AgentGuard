"""Causal windows over persisted, prefix-aligned feature rows."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from agentguard.training.dataset import FeatureDataset


@dataclass(frozen=True, slots=True)
class SequenceWindow:
    """One bounded sequence window; loss applies only to its target positions."""

    run_id: str
    features: NDArray[np.float32]
    labels: NDArray[np.int8]
    target_mask: NDArray[np.bool_]
    sample_weights: NDArray[np.float32]
    row_indices: NDArray[np.int64]


def make_sequence_windows(
    dataset: FeatureDataset,
    *,
    max_context: int = 128,
    stride: int = 64,
    history_shuffle_seed: int | None = None,
) -> tuple[SequenceWindow, ...]:
    """Cover every nonterminal prefix once with bounded causal context."""
    if max_context < 1:
        raise ValueError("max_context must be positive")
    if stride < 1 or stride > max_context:
        raise ValueError("stride must be between 1 and max_context")

    rows_by_run: dict[str, list[int]] = defaultdict(list)
    for row_index, (run_id, eligible) in enumerate(
        zip(dataset.run_ids, dataset.nonterminal_mask, strict=True)
    ):
        if eligible:
            rows_by_run[run_id].append(row_index)

    rng = (
        np.random.default_rng(history_shuffle_seed)
        if history_shuffle_seed is not None
        else None
    )
    windows: list[SequenceWindow] = []
    for run_id, indices in rows_by_run.items():
        row_indices = np.asarray(indices, dtype=np.int64)
        run_labels = dataset.labels[row_indices]
        if len(set(run_labels.tolist())) != 1:
            raise ValueError(f"run {run_id} has inconsistent prefix labels")
        prefix_count = len(row_indices)
        for target_start in range(0, prefix_count, stride):
            target_end = min(target_start + stride, prefix_count)
            context_start = max(0, target_end - max_context)
            context_rows = row_indices[context_start:target_end]
            local_target_start = target_start - context_start
            local_target_end = target_end - context_start
            if rng is not None and local_target_start > 1:
                # All shuffled rows precede every target in this window.
                history = rng.permutation(context_rows[:local_target_start])
                context_rows = np.concatenate(
                    (history, context_rows[local_target_start:])
                )
            target_mask = np.zeros(len(context_rows), dtype=np.bool_)
            target_mask[local_target_start:local_target_end] = True
            sample_weights = np.zeros(len(context_rows), dtype=np.float32)
            sample_weights[target_mask] = 1.0 / prefix_count
            windows.append(
                SequenceWindow(
                    run_id=run_id,
                    features=dataset.features[context_rows],
                    labels=np.full(
                        len(context_rows), int(run_labels[0]), dtype=np.int8
                    ),
                    target_mask=target_mask,
                    sample_weights=sample_weights,
                    row_indices=context_rows,
                )
            )
    return tuple(windows)
