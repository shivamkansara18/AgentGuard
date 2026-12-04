"""Post-fit probability calibration, decision thresholds, and OOD reporting."""

from __future__ import annotations

import gzip
import html
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from agentguard.data.normalize import sha256_file
from agentguard.runtime.policy import decide_alert
from agentguard.training.dataset import FeatureDataset, equal_run_weights
from agentguard.training.evaluation import evaluate_split

RELIABILITY_BINS = 10
WARNING_FALSE_ALARM_TARGET = 0.10
REVIEW_FALSE_ALARM_TARGET = 0.05
OOD_VALIDATION_QUANTILE = 0.95


@dataclass(frozen=True, slots=True)
class OODDetector:
    embedding_columns: tuple[int, ...]
    observed_columns: tuple[int, ...]
    embedding_center: NDArray[np.float64]
    embedding_scale: NDArray[np.float64]
    distance_threshold: float
    missing_rate_threshold: float


def calibrate_and_evaluate_models(
    *,
    train: FeatureDataset,
    validation: FeatureDataset,
    calibration: FeatureDataset,
    test: FeatureDataset,
    feature_schema: dict[str, Any],
    scores_by_model: dict[str, dict[str, NDArray[np.float64]]],
    output_dir: Path,
    seed: int,
    bootstrap_resamples: int = 1000,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fit temperatures/policies on calibration and measure on held-out test."""
    required_splits = {"calibration", "test"}
    if not scores_by_model:
        raise ValueError("at least one model is required for calibration")
    for model_name, scores in scores_by_model.items():
        if not required_splits.issubset(scores):
            raise ValueError(f"{model_name} is missing calibration or test scores")
        for split_name, dataset in (
            ("calibration", calibration),
            ("test", test),
        ):
            if len(scores[split_name]) != len(dataset.labels):
                raise ValueError(
                    f"{model_name} {split_name} score count does not match rows"
                )

    detector = _fit_ood_detector(train, validation)
    ood_scores = {
        "validation": _score_ood(detector, validation),
        "calibration": _score_ood(detector, calibration),
        "test": _score_ood(detector, test),
    }
    reason_evidence = {
        "calibration": _observable_reason_evidence(calibration, feature_schema),
        "test": _observable_reason_evidence(test, feature_schema),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    detector_path = output_dir / "ood-detector.json"
    _write_json(detector_path, _ood_detector_record(detector))
    model_reports: dict[str, dict[str, Any]] = {}
    calibrated_scores: dict[str, dict[str, NDArray[np.float64]]] = {}
    reliability_paths: dict[str, dict[str, str]] = {}

    calibration_mask = calibration.nonterminal_mask
    if not calibration_mask.any():
        raise ValueError("calibration split has no labeled nonterminal prefixes")
    calibration_labels = calibration.labels[calibration_mask]
    if set(np.unique(calibration_labels)) != {0, 1}:
        raise ValueError("calibration split must contain both outcome classes")
    calibration_weights = equal_run_weights(calibration, calibration_mask)
    class_run_counts = _class_run_counts(calibration, calibration_mask)
    class_group_counts = _class_group_counts(calibration, calibration_mask)

    for model_name, split_scores in scores_by_model.items():
        temperature = fit_temperature(
            calibration_labels,
            split_scores["calibration"][calibration_mask],
            calibration_weights,
        )
        calibrated = {
            split_name: apply_temperature(scores, temperature)
            for split_name, scores in split_scores.items()
        }
        calibrated_scores[model_name] = calibrated
        calibration_probabilities = calibrated["calibration"][calibration_mask]
        warning_threshold = select_threshold_at_false_alarm_rate(
            calibration_labels,
            calibration_probabilities,
            calibration_weights,
            maximum_false_alarm_rate=WARNING_FALSE_ALARM_TARGET,
        )
        review_threshold = select_threshold_at_false_alarm_rate(
            calibration_labels,
            calibration_probabilities,
            calibration_weights,
            maximum_false_alarm_rate=REVIEW_FALSE_ALARM_TARGET,
            minimum_threshold=warning_threshold.threshold,
        )

        test_mask = test.nonterminal_mask
        test_calibrated = calibrated["test"]
        test_metrics = evaluate_split(
            test,
            test_calibrated,
            threshold=warning_threshold.threshold,
            bootstrap_resamples=bootstrap_resamples,
            seed=seed,
        )
        review_metrics = evaluate_split(
            test,
            test_calibrated,
            threshold=review_threshold.threshold,
            seed=seed,
        )
        raw_reliability = reliability_summary(
            test.labels[test_mask],
            split_scores["test"][test_mask],
            equal_run_weights(test, test_mask),
            test.run_ids,
            test_mask,
        )
        calibrated_reliability = reliability_summary(
            test.labels[test_mask],
            test_calibrated[test_mask],
            equal_run_weights(test, test_mask),
            test.run_ids,
            test_mask,
        )
        risk_coverage = _risk_coverage(
            test,
            test_calibrated,
            ood_scores["test"]["is_ood"],
            threshold=warning_threshold.threshold,
        )
        model_ood_summary = {
            split_name: _ood_split_summary(dataset, ood_scores[split_name], detector)
            for split_name, dataset in (
                ("validation", validation),
                ("calibration", calibration),
                ("test", test),
            )
        }
        model_reports[model_name] = {
            "method": "scalar_temperature_scaling",
            "temperature": temperature,
            "fit_split": "calibration",
            "calibration_fit_rows": int(calibration_mask.sum()),
            "calibration_fit_traces": len(
                {
                    run_id
                    for run_id, included in zip(
                        calibration.run_ids, calibration_mask, strict=True
                    )
                    if included
                }
            ),
            "calibration_fit_groups": len(
                {
                    group_id
                    for group_id, included in zip(
                        calibration.group_ids, calibration_mask, strict=True
                    )
                    if included
                }
            ),
            "calibration_runs_by_class": class_run_counts,
            "calibration_groups_by_class": class_group_counts,
            "isotonic_comparison": {
                "evaluated": False,
                "minimum_independent_groups_per_class": 20,
                "observed_independent_groups_per_class": class_group_counts,
                "reason": (
                    "calibration data do not meet the predeclared independent-group minimum"
                    if min(class_group_counts.values()) < 20
                    else "isotonic comparison is not implemented for this training protocol"
                ),
            },
            "thresholds": {
                "warning": _threshold_record(
                    warning_threshold, WARNING_FALSE_ALARM_TARGET
                ),
                "review": _threshold_record(
                    review_threshold, REVIEW_FALSE_ALARM_TARGET
                ),
                "selection": "maximum calibration recall under class-conditional, run-weighted false-alarm constraint; highest threshold on ties",
            },
            "held_out_test": {
                "warning_policy": test_metrics,
                "review_policy": review_metrics,
                "reliability": {
                    "raw": raw_reliability,
                    "temperature_scaled": calibrated_reliability,
                },
                "risk_coverage": risk_coverage,
                "ood": model_ood_summary,
            },
            "reliability_plot": f"reliability-{model_name}.svg",
        }
        reliability_path = output_dir / f"reliability-{model_name}.svg"
        _write_reliability_svg(
            reliability_path,
            model_name,
            raw_reliability["bins"],
            calibrated_reliability["bins"],
        )
        reliability_paths[model_name] = {
            "path": reliability_path.name,
            "sha256": sha256_file(reliability_path),
            "format": "svg",
        }

    prediction_artifacts = {
        "calibration": _write_policy_predictions(
            output_dir / "calibrated-predictions-calibration.jsonl.gz",
            calibration,
            scores_by_model,
            calibrated_scores,
            ood_scores["calibration"],
            model_reports,
            reason_evidence["calibration"],
            split_name="calibration",
        ),
        "test": _write_policy_predictions(
            output_dir / "calibrated-predictions-test.jsonl.gz",
            test,
            scores_by_model,
            calibrated_scores,
            ood_scores["test"],
            model_reports,
            reason_evidence["test"],
            split_name="test",
        ),
    }
    report = {
        "method": "scalar temperature scaling on calibration logits",
        "calibration_split_used": True,
        "test_labels_used_for_fit_or_policy_selection": False,
        "threshold_targets": {
            "warning_maximum_false_alarm_rate": WARNING_FALSE_ALARM_TARGET,
            "review_maximum_false_alarm_rate": REVIEW_FALSE_ALARM_TARGET,
            "weighting": "equal total weight per successful run",
        },
        "ood_detector": {
            "fit_split": "train",
            "threshold_split": "validation",
            "distance": "RMS standardized Euclidean distance over embedding features to train mean",
            "missingness": "fraction of explicitly masked feature groups",
            "validation_quantile": OOD_VALIDATION_QUANTILE,
            "combination": "OOD if either validation-calibrated threshold is exceeded",
            "artifact": {
                "path": detector_path.name,
                "sha256": sha256_file(detector_path),
                "format": "json",
            },
        },
        "reliability": {
            "fixed_bins": RELIABILITY_BINS,
            "ece": "run-weighted expected calibration error",
            "plot_data": "held-out test only; empty fixed bins retained",
        },
        "abstention": {
            "rule": "OOD rows return unknown/abstain; high-risk OOD rows may be routed to human review",
            "low_risk_interpretation": "no alert is not evidence of safety",
        },
        "uncertainty": {
            "ensemble_disagreement_available": False,
            "reason": "only single-seed models were trained; OOD status is a separate distribution-shift signal, not a confidence interval",
        },
        "observable_evidence": {
            "thresholds": {
                "REPEATED_TOOL_ERROR": "consecutive_error_count >= 2",
                "ACTION_LOOP": "recent_action_repeat_rate >= 0.5",
                "LOW_TASK_ALIGNMENT": "task_observation_cosine <= 0.0",
                "MISSING_CONTEXT": "task, action, or observation embedding is unobserved",
            },
            "unsupported_reason_codes": {
                "INVALID_ARGUMENT": "the observation-only source/schema does not provide a reliable structured signal"
            },
            "event_id_policy": "evidence links only to the current observable prefix event",
        },
        "models": model_reports,
        "predictions": prediction_artifacts,
        "reliability_plots": reliability_paths,
        "limitations": [
            "Calibration and threshold fits use a small calibration sample with few independent repository groups.",
            "Temperature scaling and false-alarm constraints are exploratory and do not establish probability reliability.",
            "The OOD detector is a simple feature-distribution screen, not a guarantee of detecting all distribution shift.",
        ],
    }
    return report, {
        "predictions": prediction_artifacts,
        "reliability_plots": reliability_paths,
        "ood_detector": {
            "path": detector_path.name,
            "sha256": sha256_file(detector_path),
            "format": "json",
        },
    }


@dataclass(frozen=True, slots=True)
class SelectedThreshold:
    threshold: float
    false_alarm_rate: float
    failure_recall: float


def fit_temperature(
    labels: NDArray[np.int8],
    probabilities: NDArray[np.float64],
    sample_weights: NDArray[np.float64],
) -> float:
    """Fit one positive scalar temperature by weighted calibration NLL."""
    _validate_binary_inputs(labels, probabilities, sample_weights)
    clipped = np.clip(probabilities, 1e-7, 1.0 - 1e-7)
    logits = np.log(clipped) - np.log1p(-clipped)
    if np.allclose(logits, 0.0):
        return 1.0
    lower, upper = math.log(0.05), math.log(20.0)
    ratio = (math.sqrt(5.0) - 1.0) / 2.0
    left = upper - ratio * (upper - lower)
    right = lower + ratio * (upper - lower)

    def objective(log_temperature: float) -> float:
        scaled_logits = logits / math.exp(log_temperature)
        losses = np.logaddexp(0.0, scaled_logits) - labels * scaled_logits
        return float(np.average(losses, weights=sample_weights))

    left_loss = objective(left)
    right_loss = objective(right)
    for _ in range(100):
        if left_loss <= right_loss:
            upper, right, right_loss = right, left, left_loss
            left = upper - ratio * (upper - lower)
            left_loss = objective(left)
        else:
            lower, left, left_loss = left, right, right_loss
            right = lower + ratio * (upper - lower)
            right_loss = objective(right)
    candidates = (0.0, lower, upper, left, right)
    best_log_temperature = min(candidates, key=objective)
    return float(math.exp(best_log_temperature))


def apply_temperature(
    probabilities: NDArray[np.float64], temperature: float
) -> NDArray[np.float64]:
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    if (
        not np.isfinite(probabilities).all()
        or (probabilities < 0).any()
        or (probabilities > 1).any()
    ):
        raise ValueError("probabilities must be finite and within [0, 1]")
    clipped = np.clip(probabilities, 1e-7, 1.0 - 1e-7)
    logits = np.log(clipped) - np.log1p(-clipped)
    scaled = np.clip(logits / temperature, -50.0, 50.0)
    transformed = 1.0 / (1.0 + np.exp(-scaled))
    return np.clip(transformed, 1e-15, 1.0 - 1e-15).astype(np.float64)


def select_threshold_at_false_alarm_rate(
    labels: NDArray[np.int8],
    scores: NDArray[np.float64],
    sample_weights: NDArray[np.float64],
    *,
    maximum_false_alarm_rate: float,
    minimum_threshold: float = 0.0,
) -> SelectedThreshold:
    """Maximize failure recall subject to run-weighted successful-run FPR."""
    _validate_binary_inputs(labels, scores, sample_weights)
    if not 0 <= maximum_false_alarm_rate <= 1:
        raise ValueError("maximum_false_alarm_rate must be in [0, 1]")
    if not math.isfinite(minimum_threshold) or not 0 <= minimum_threshold <= 1:
        raise ValueError("minimum_threshold must be in [0, 1]")
    negative = labels == 0
    positive = labels == 1
    negative_weight = float(sample_weights[negative].sum())
    positive_weight = float(sample_weights[positive].sum())
    thresholds = np.unique(np.concatenate((scores, np.asarray([1.0]))))
    feasible: list[SelectedThreshold] = []
    for threshold in thresholds:
        if threshold < minimum_threshold:
            continue
        predicted = scores >= threshold
        false_alarm_rate = float(
            sample_weights[negative & predicted].sum() / negative_weight
        )
        if false_alarm_rate <= maximum_false_alarm_rate + 1e-12:
            failure_recall = float(
                sample_weights[positive & predicted].sum() / positive_weight
            )
            feasible.append(
                SelectedThreshold(
                    threshold=float(threshold),
                    false_alarm_rate=false_alarm_rate,
                    failure_recall=failure_recall,
                )
            )
    if not feasible:
        raise RuntimeError("no threshold satisfies the false-alarm constraint")
    return max(feasible, key=lambda item: (item.failure_recall, item.threshold))


def reliability_summary(
    labels: NDArray[np.int8],
    probabilities: NDArray[np.float64],
    sample_weights: NDArray[np.float64],
    run_ids: tuple[str, ...],
    mask: NDArray[np.bool_],
) -> dict[str, Any]:
    _validate_binary_inputs(labels, probabilities, sample_weights)
    if int(mask.sum()) != len(labels) or len(run_ids) != len(mask):
        raise ValueError("reliability provenance does not align with selected rows")
    edges = np.linspace(0.0, 1.0, RELIABILITY_BINS + 1)
    bins: list[dict[str, Any]] = []
    ece = 0.0
    total_weight = float(sample_weights.sum())
    for bin_index in range(RELIABILITY_BINS):
        lower, upper = float(edges[bin_index]), float(edges[bin_index + 1])
        in_bin = (probabilities >= lower) & (
            probabilities <= upper
            if bin_index == RELIABILITY_BINS - 1
            else probabilities < upper
        )
        count = int(in_bin.sum())
        weight = float(sample_weights[in_bin].sum())
        if count:
            mean_probability = float(
                np.average(probabilities[in_bin], weights=sample_weights[in_bin])
            )
            empirical_failure_rate = float(
                np.average(labels[in_bin], weights=sample_weights[in_bin])
            )
            ece += (
                weight / total_weight * abs(mean_probability - empirical_failure_rate)
            )
            selected_indices = np.flatnonzero(mask)[in_bin]
            run_count = len({run_ids[index] for index in selected_indices})
        else:
            mean_probability = None
            empirical_failure_rate = None
            run_count = 0
        bins.append(
            {
                "lower": lower,
                "upper": upper,
                "prefix_count": count,
                "run_count": run_count,
                "weight": weight,
                "mean_probability": mean_probability,
                "empirical_failure_rate": empirical_failure_rate,
            }
        )
    brier = float(np.average((probabilities - labels) ** 2, weights=sample_weights))
    return {
        "expected_calibration_error": float(ece),
        "brier_score": brier,
        "bin_count": RELIABILITY_BINS,
        "bins": bins,
    }


def _validate_binary_inputs(
    labels: NDArray[np.int8],
    scores: NDArray[np.float64],
    sample_weights: NDArray[np.float64],
) -> None:
    if not (len(labels) == len(scores) == len(sample_weights)) or not len(labels):
        raise ValueError("calibration inputs must have equal, non-zero lengths")
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError("calibration requires both success and failure labels")
    if (
        not np.isfinite(scores).all()
        or (scores < 0).any()
        or (scores > 1).any()
        or not np.isfinite(sample_weights).all()
        or (sample_weights <= 0).any()
    ):
        raise ValueError("calibration probabilities/weights are invalid")


def _class_run_counts(
    dataset: FeatureDataset, mask: NDArray[np.bool_]
) -> dict[str, int]:
    labels_by_run: dict[str, int] = {}
    for run_id, label, included in zip(
        dataset.run_ids, dataset.labels, mask, strict=True
    ):
        if included:
            previous = labels_by_run.setdefault(run_id, int(label))
            if previous != int(label):
                raise ValueError(f"run {run_id} has inconsistent prefix labels")
    return {
        "success": sum(label == 0 for label in labels_by_run.values()),
        "failure": sum(label == 1 for label in labels_by_run.values()),
    }


def _class_group_counts(
    dataset: FeatureDataset, mask: NDArray[np.bool_]
) -> dict[str, int]:
    groups_by_label: dict[int, set[str]] = {0: set(), 1: set()}
    for group_id, label, included in zip(
        dataset.group_ids, dataset.labels, mask, strict=True
    ):
        if included:
            groups_by_label[int(label)].add(group_id)
    return {
        "success": len(groups_by_label[0]),
        "failure": len(groups_by_label[1]),
    }


def _fit_ood_detector(train: FeatureDataset, validation: FeatureDataset) -> OODDetector:
    embedding_columns = tuple(
        index
        for index, name in enumerate(train.feature_names)
        if name.startswith("embedding:")
    )
    observed_columns = tuple(
        index
        for index, name in enumerate(train.feature_names)
        if name.startswith("observed:")
    )
    if not embedding_columns or not observed_columns:
        raise ValueError("OOD detection requires embedding and observed-mask features")
    train_mask = train.nonterminal_mask
    validation_mask = validation.nonterminal_mask
    if not train_mask.any() or not validation_mask.any():
        raise ValueError("OOD fitting requires train and validation prefixes")
    embedding_values = train.features[np.ix_(train_mask, embedding_columns)].astype(
        np.float64
    )
    center = embedding_values.mean(axis=0)
    scale = embedding_values.std(axis=0)
    scale[scale < 1e-8] = 1.0
    detector = OODDetector(
        embedding_columns=embedding_columns,
        observed_columns=observed_columns,
        embedding_center=center,
        embedding_scale=scale,
        distance_threshold=0.0,
        missing_rate_threshold=0.0,
    )
    validation_scores = _score_ood(detector, validation)
    validation_distance = validation_scores["embedding_distance"][validation_mask]
    validation_missing = validation_scores["missing_feature_rate"][validation_mask]
    return OODDetector(
        embedding_columns=embedding_columns,
        observed_columns=observed_columns,
        embedding_center=center,
        embedding_scale=scale,
        distance_threshold=float(
            np.quantile(validation_distance, OOD_VALIDATION_QUANTILE, method="higher")
        ),
        missing_rate_threshold=float(
            np.quantile(validation_missing, OOD_VALIDATION_QUANTILE, method="higher")
        ),
    )


def _score_ood(
    detector: OODDetector, dataset: FeatureDataset
) -> dict[str, NDArray[Any]]:
    embedding_values = dataset.features[:, detector.embedding_columns].astype(
        np.float64
    )
    standardized = (
        embedding_values - detector.embedding_center
    ) / detector.embedding_scale
    distances = np.sqrt(np.mean(standardized**2, axis=1))
    observed = dataset.features[:, detector.observed_columns]
    missing_rates = 1.0 - observed.mean(axis=1)
    is_ood = (distances > detector.distance_threshold) | (
        missing_rates > detector.missing_rate_threshold
    )
    return {
        "embedding_distance": distances,
        "missing_feature_rate": missing_rates,
        "is_ood": is_ood,
    }


def _ood_detector_record(detector: OODDetector) -> dict[str, Any]:
    return {
        "method": "train-standardized embedding distance and observed-mask missing rate",
        "fit_split": "train",
        "threshold_split": "validation",
        "validation_quantile": OOD_VALIDATION_QUANTILE,
        "embedding_columns": list(detector.embedding_columns),
        "observed_columns": list(detector.observed_columns),
        "embedding_center": detector.embedding_center.tolist(),
        "embedding_scale": detector.embedding_scale.tolist(),
        "embedding_distance_threshold": detector.distance_threshold,
        "missing_feature_rate_threshold": detector.missing_rate_threshold,
    }


def _observable_reason_evidence(
    dataset: FeatureDataset, schema: dict[str, Any]
) -> tuple[tuple[str, ...], ...]:
    numeric_schema = schema.get("numeric")
    if not isinstance(numeric_schema, dict):
        raise TypeError("numeric feature schema must be an object")
    names = numeric_schema.get("features")
    medians = numeric_schema.get("medians")
    scales = numeric_schema.get("scales")
    transforms = numeric_schema.get("transforms")
    if not all(
        isinstance(section, list) for section in (names, medians, scales, transforms)
    ):
        raise TypeError("numeric feature schema arrays are invalid")
    numeric_columns = {
        name: dataset.feature_names.index(f"numeric:{name}") for name in names
    }
    observed_columns = {
        name: dataset.feature_names.index(f"observed:{name}") for name in names
    }
    values_by_name: dict[str, NDArray[np.float64]] = {}
    masks_by_name: dict[str, NDArray[np.bool_]] = {}
    for index, name in enumerate(names):
        scaled = dataset.features[:, numeric_columns[name]].astype(np.float64)
        values = scaled * float(scales[index]) + float(medians[index])
        if transforms[index] == "log1p":
            values = np.expm1(values)
        values_by_name[name] = values
        masks_by_name[name] = dataset.features[:, observed_columns[name]] > 0.5

    required_features = (
        "consecutive_error_count",
        "recent_action_repeat_rate",
        "task_observation_cosine",
    )
    if any(name not in values_by_name for name in required_features):
        raise ValueError("observable evidence features are missing from the schema")
    embedding_masks = {
        name: dataset.features[:, dataset.feature_names.index(f"observed:{name}")] > 0.5
        for name in ("task_embedding", "action_embedding", "observation_embedding")
    }
    evidence: list[tuple[str, ...]] = []
    for row_index in range(len(dataset.labels)):
        reasons: list[str] = []
        if (
            masks_by_name["consecutive_error_count"][row_index]
            and values_by_name["consecutive_error_count"][row_index] >= 2.0
        ):
            reasons.append("REPEATED_TOOL_ERROR")
        if (
            masks_by_name["recent_action_repeat_rate"][row_index]
            and values_by_name["recent_action_repeat_rate"][row_index] >= 0.5
        ):
            reasons.append("ACTION_LOOP")
        if (
            masks_by_name["task_observation_cosine"][row_index]
            and values_by_name["task_observation_cosine"][row_index] <= 0.0
        ):
            reasons.append("LOW_TASK_ALIGNMENT")
        if any(not mask[row_index] for mask in embedding_masks.values()):
            reasons.append("MISSING_CONTEXT")
        evidence.append(tuple(reasons))
    return tuple(evidence)


def _ood_split_summary(
    dataset: FeatureDataset,
    scores: dict[str, NDArray[Any]],
    detector: OODDetector,
) -> dict[str, Any]:
    mask = dataset.nonterminal_mask
    if not mask.any():
        raise ValueError("OOD summary requires nonterminal prefixes")
    weights = equal_run_weights(dataset, mask)
    selected_ood = scores["is_ood"][mask]
    selected_labels = dataset.labels[mask]
    selected_weights = weights
    ood_weight = float(selected_weights[selected_ood].sum())
    total_weight = float(selected_weights.sum())

    def prevalence_for(ood_flag: bool) -> float | None:
        selected = selected_ood == ood_flag
        if not selected.any():
            return None
        return float(
            np.average(selected_labels[selected], weights=selected_weights[selected])
        )

    return {
        "prefix_count": int(mask.sum()),
        "run_count": len(
            {
                run_id
                for run_id, included in zip(dataset.run_ids, mask, strict=True)
                if included
            }
        ),
        "ood_prefix_count": int(selected_ood.sum()),
        "ood_weighted_rate": ood_weight / total_weight,
        "failure_prevalence_ood": prevalence_for(True),
        "failure_prevalence_in_distribution": prevalence_for(False),
        "embedding_distance_threshold": detector.distance_threshold,
        "missing_feature_rate_threshold": detector.missing_rate_threshold,
    }


def _threshold_record(
    threshold: SelectedThreshold, target_false_alarm_rate: float
) -> dict[str, float]:
    return {
        "probability": threshold.threshold,
        "target_maximum_false_alarm_rate": target_false_alarm_rate,
        "achieved_calibration_false_alarm_rate": threshold.false_alarm_rate,
        "achieved_calibration_failure_recall": threshold.failure_recall,
    }


def _risk_coverage(
    dataset: FeatureDataset,
    probabilities: NDArray[np.float64],
    is_ood: NDArray[np.bool_],
    *,
    threshold: float,
) -> dict[str, Any]:
    eligible = dataset.nonterminal_mask
    weights = equal_run_weights(dataset, eligible)
    row_indices = np.flatnonzero(eligible)
    accepted_positions = np.flatnonzero(~is_ood[row_indices])
    total_weight = float(weights.sum())
    accepted_weight = float(weights[accepted_positions].sum())
    if accepted_positions.size == 0 or accepted_weight <= 0:
        return {
            "ood_abstention_weighted_rate": 1.0,
            "curve": [],
        }
    confidence = np.abs(probabilities[row_indices[accepted_positions]] - 0.5)
    order = np.argsort(-confidence, kind="stable")
    sorted_positions = accepted_positions[order]
    cumulative_weights = np.cumsum(weights[sorted_positions])
    curve: list[dict[str, float | int]] = []
    for requested_coverage in np.linspace(0.1, 1.0, 10):
        target_weight = accepted_weight * float(requested_coverage)
        selected_count = int(np.searchsorted(cumulative_weights, target_weight) + 1)
        selected_positions = sorted_positions[:selected_count]
        selected_rows = row_indices[selected_positions]
        selected_weight = weights[selected_positions]
        predictions = probabilities[selected_rows] >= threshold
        errors = predictions != dataset.labels[selected_rows]
        curve.append(
            {
                "requested_in_distribution_coverage": float(requested_coverage),
                "overall_run_weighted_coverage": float(
                    selected_weight.sum() / total_weight
                ),
                "selective_error": float(np.average(errors, weights=selected_weight)),
                "accepted_prefix_count": len(selected_rows),
            }
        )
    return {
        "ood_abstention_weighted_rate": float(
            (total_weight - accepted_weight) / total_weight
        ),
        "confidence": "2 * abs(calibrated_probability - 0.5)",
        "curve": curve,
    }


def _write_policy_predictions(
    path: Path,
    dataset: FeatureDataset,
    raw_scores: dict[str, dict[str, NDArray[np.float64]]],
    calibrated_scores: dict[str, dict[str, NDArray[np.float64]]],
    ood_scores: dict[str, NDArray[Any]],
    model_reports: dict[str, dict[str, Any]],
    reason_evidence: tuple[tuple[str, ...], ...],
    *,
    split_name: str,
) -> dict[str, Any]:
    eligible = dataset.nonterminal_mask
    weights = equal_run_weights(dataset, eligible)
    row_indices = np.flatnonzero(eligible)
    path.parent.mkdir(parents=True, exist_ok=True)
    with (
        path.open("wb") as raw_file,
        gzip.GzipFile(
            filename="",
            mode="wb",
            fileobj=raw_file,
            compresslevel=6,
            mtime=0,
        ) as compressed,
    ):
        for output_index, row_index in enumerate(row_indices):
            model_records: dict[str, Any] = {}
            for model_name in raw_scores:
                details = model_reports[model_name]
                thresholds = details["thresholds"]
                calibrated_probability = float(
                    calibrated_scores[model_name][split_name][row_index]
                )
                is_ood = bool(ood_scores["is_ood"][row_index])
                warning_threshold = float(thresholds["warning"]["probability"])
                review_threshold = float(thresholds["review"]["probability"])
                policy = decide_alert(
                    calibrated_probability,
                    warning_threshold=warning_threshold,
                    review_threshold=review_threshold,
                    ood=is_ood,
                )
                model_records[model_name] = {
                    "raw_failure_probability": float(
                        raw_scores[model_name][split_name][row_index]
                    ),
                    "calibrated_failure_probability": calibrated_probability,
                    "decision": (
                        "abstain_ood"
                        if policy["reason"] == "OOD"
                        else policy["decision"]
                    ),
                    "predicted_failure": policy["predicted_failure"],
                    "policy_reason": policy["reason"],
                    "ood": is_ood,
                    "embedding_distance": float(
                        ood_scores["embedding_distance"][row_index]
                    ),
                    "missing_feature_rate": float(
                        ood_scores["missing_feature_rate"][row_index]
                    ),
                    "reason_evidence": [
                        {
                            "code": reason_code,
                            "event_id": dataset.event_ids[row_index],
                        }
                        for reason_code in reason_evidence[row_index]
                    ],
                    "human_review_recommended": policy["human_review_recommended"],
                }
            record = {
                "run_id": dataset.run_ids[row_index],
                "group_id": dataset.group_ids[row_index],
                "prefix_index": int(dataset.prefix_indices[row_index]),
                "failure": int(dataset.labels[row_index]),
                "sample_weight": float(weights[output_index]),
                "models": model_records,
            }
            compressed.write(
                (
                    json.dumps(
                        record,
                        ensure_ascii=False,
                        allow_nan=False,
                        separators=(",", ":"),
                        sort_keys=True,
                    )
                    + "\n"
                ).encode("utf-8")
            )
    return {
        "path": path.name,
        "sha256": sha256_file(path),
        "nonterminal_prefixes": len(row_indices),
        "split": split_name,
    }


def _write_reliability_svg(
    path: Path,
    model_name: str,
    raw_bins: object,
    calibrated_bins: object,
) -> None:
    if not isinstance(raw_bins, list) or not isinstance(calibrated_bins, list):
        raise TypeError("reliability bins must be lists")
    width, height = 560, 500
    left, top, plot_size = 70, 40, 400

    def coordinate(probability: float, *, invert: bool = False) -> float:
        value = 1.0 - probability if invert else probability
        return left + plot_size * value if not invert else top + plot_size * value

    def points(bins: list[dict[str, Any]]) -> str:
        output: list[str] = []
        for item in bins:
            mean_probability = item["mean_probability"]
            empirical_rate = item["empirical_failure_rate"]
            if mean_probability is None or empirical_rate is None:
                continue
            x = coordinate(float(mean_probability))
            y = coordinate(float(empirical_rate), invert=True)
            output.append(f"{x:.2f},{y:.2f}")
        return " ".join(output)

    diagonal_start = f"{left},{top + plot_size}"
    diagonal_end = f"{left + plot_size},{top}"
    raw_points = points(raw_bins)
    calibrated_points = points(calibrated_bins)
    title = html.escape(f"Reliability: {model_name}")
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
<rect width="100%" height="100%" fill="white"/>
<text x="{width / 2}" y="24" text-anchor="middle" font-family="sans-serif" font-size="16">{title}</text>
<line x1="{diagonal_start.split(",")[0]}" y1="{diagonal_start.split(",")[1]}" x2="{diagonal_end.split(",")[0]}" y2="{diagonal_end.split(",")[1]}" stroke="#999" stroke-dasharray="5 5"/>
<line x1="{left}" y1="{top + plot_size}" x2="{left + plot_size}" y2="{top + plot_size}" stroke="#333"/>
<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_size}" stroke="#333"/>
<text x="{left + plot_size / 2}" y="{height - 18}" text-anchor="middle" font-family="sans-serif" font-size="13">Mean predicted failure probability</text>
<text x="18" y="{top + plot_size / 2}" transform="rotate(-90 18 {top + plot_size / 2})" text-anchor="middle" font-family="sans-serif" font-size="13">Observed failure rate</text>
<polyline points="{raw_points}" fill="none" stroke="#d95f02" stroke-width="2"/>
<polyline points="{calibrated_points}" fill="none" stroke="#1b9e77" stroke-width="2"/>
<text x="{left + 10}" y="{top + 20}" font-family="sans-serif" font-size="12" fill="#d95f02">Raw</text>
<text x="{left + 55}" y="{top + 20}" font-family="sans-serif" font-size="12" fill="#1b9e77">Temperature-scaled</text>
</svg>
"""
    path.write_text(svg, encoding="utf-8")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(
            payload, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True
        )
        + "\n",
        encoding="utf-8",
    )
