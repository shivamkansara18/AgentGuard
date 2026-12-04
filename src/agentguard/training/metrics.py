"""Run-weighted metrics and repository-cluster bootstrap intervals."""

from __future__ import annotations

import random
from collections import Counter

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def binary_metrics(
    labels: NDArray[np.int8],
    scores: NDArray[np.float64],
    sample_weight: NDArray[np.float64],
    *,
    threshold: float,
) -> dict[str, object]:
    if not (len(labels) == len(scores) == len(sample_weight)) or not len(labels):
        raise ValueError("metric inputs must have equal, non-zero lengths")
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError("binary evaluation requires both success and failure labels")
    if not np.isfinite(scores).all() or not np.isfinite(sample_weight).all():
        raise ValueError("metric scores and weights must be finite")
    if (scores < 0).any() or (scores > 1).any() or (sample_weight <= 0).any():
        raise ValueError("probabilities must be in [0, 1] and weights positive")

    predictions = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=(0, 1)).ravel()
    return {
        "threshold": threshold,
        "average_precision": float(
            average_precision_score(labels, scores, sample_weight=sample_weight)
        ),
        "roc_auc": float(roc_auc_score(labels, scores, sample_weight=sample_weight)),
        "brier_score": float(
            brier_score_loss(labels, scores, sample_weight=sample_weight)
        ),
        "failure_prevalence": float(np.average(labels, weights=sample_weight)),
        "precision": float(
            precision_score(
                labels,
                predictions,
                sample_weight=sample_weight,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                labels,
                predictions,
                sample_weight=sample_weight,
                zero_division=0,
            )
        ),
        "f1": float(
            f1_score(
                labels,
                predictions,
                sample_weight=sample_weight,
                zero_division=0,
            )
        ),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
        "prefix_count": len(labels),
        "failure_prefix_count": int(labels.sum()),
    }


def select_f1_threshold(
    labels: NDArray[np.int8],
    scores: NDArray[np.float64],
    sample_weight: NDArray[np.float64],
) -> float:
    """Choose the highest validation threshold among maximum run-weighted F1 ties."""
    precision, recall, thresholds = precision_recall_curve(
        labels, scores, sample_weight=sample_weight
    )
    if not len(thresholds):
        raise ValueError("validation scores do not provide a threshold")
    denominator = precision[:-1] + recall[:-1]
    f1 = np.divide(
        2 * precision[:-1] * recall[:-1],
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )
    best_f1 = f1.max()
    return float(thresholds[np.flatnonzero(f1 == best_f1)].max())


def repository_bootstrap_intervals(
    labels: NDArray[np.int8],
    scores: NDArray[np.float64],
    sample_weight: NDArray[np.float64],
    group_ids: tuple[str, ...],
    *,
    resamples: int,
    seed: int,
) -> dict[str, object]:
    """Bootstrap metric intervals by resampling repositories as clusters."""
    if not resamples >= 1:
        raise ValueError("resamples must be positive")
    if len(group_ids) != len(labels):
        raise ValueError("group IDs must align with the evaluation rows")
    groups = tuple(sorted(set(group_ids)))
    if len(groups) < 2:
        raise ValueError("repository bootstrap requires at least two groups")
    row_indices_by_group = {
        group: np.asarray(
            [index for index, value in enumerate(group_ids) if value == group],
            dtype=np.int64,
        )
        for group in groups
    }
    rng = random.Random(seed)
    samples: dict[str, list[float]] = {
        "average_precision": [],
        "roc_auc": [],
        "brier_score": [],
    }
    skipped = 0
    for _ in range(resamples):
        multiplicities = Counter(rng.choices(groups, k=len(groups)))
        indices = np.concatenate(
            [
                row_indices_by_group[group]
                for group, count in multiplicities.items()
                if count
            ]
        )
        weights = sample_weight[indices] * np.asarray(
            [multiplicities[group_ids[index]] for index in indices],
            dtype=np.float64,
        )
        if set(np.unique(labels[indices])) != {0, 1}:
            skipped += 1
            continue
        samples["average_precision"].append(
            float(
                average_precision_score(
                    labels[indices], scores[indices], sample_weight=weights
                )
            )
        )
        samples["roc_auc"].append(
            float(
                roc_auc_score(labels[indices], scores[indices], sample_weight=weights)
            )
        )
        samples["brier_score"].append(
            float(
                brier_score_loss(
                    labels[indices], scores[indices], sample_weight=weights
                )
            )
        )
    intervals: dict[str, list[float] | None] = {
        name: (
            [
                float(np.quantile(values, 0.025)),
                float(np.quantile(values, 0.975)),
            ]
            if values
            else None
        )
        for name, values in samples.items()
    }
    return {
        "method": "repository_cluster_percentile",
        "confidence_level": 0.95,
        "requested_resamples": resamples,
        "valid_resamples": resamples - skipped,
        "skipped_single_class_resamples": skipped,
        "repository_groups": len(groups),
        "seed": seed,
        "intervals": intervals,
    }
