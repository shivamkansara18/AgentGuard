"""Fit, evaluate, and persist the Phase 3 baseline suite."""

from __future__ import annotations

import gzip
import json
from collections.abc import Mapping
from importlib.metadata import version
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from numpy.typing import NDArray
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from agentguard.data.normalize import sha256_file
from agentguard.training.calibration import calibrate_and_evaluate_models
from agentguard.training.dataset import (
    FeatureDataset,
    equal_run_weights,
    load_feature_artifacts,
)
from agentguard.training.evaluation import evaluate_split
from agentguard.training.metrics import select_f1_threshold

_HEURISTIC_SIGNAL_NAMES = (
    "error_timeout_rate",
    "consecutive_error_count",
    "recent_action_repeat_rate",
    "task_observation_cosine",
)


def train_and_evaluate_baselines(
    *,
    splits_dir: Path,
    features_dir: Path,
    output_dir: Path,
    seed: int = 42,
    bootstrap_resamples: int = 1000,
) -> dict[str, Any]:
    """Train fixed baselines on train; report validation and final test metrics."""
    if bootstrap_resamples < 1:
        raise ValueError("bootstrap_resamples must be positive")
    artifacts = load_feature_artifacts(
        splits_dir=splits_dir,
        features_dir=features_dir,
    )
    train = artifacts.splits["train"]
    validation = artifacts.splits["validation"]
    test = artifacts.splits["test"]
    train_mask = train.nonterminal_mask
    train_weights = equal_run_weights(train, train_mask)
    train_labels = train.labels[train_mask]
    train_features = train.features[train_mask]
    if set(np.unique(train_labels)) != {0, 1}:
        raise ValueError("train split must contain both success and failure labels")

    validation_mask = validation.nonterminal_mask
    validation_weights = equal_run_weights(validation, validation_mask)
    validation_labels = validation.labels[validation_mask]
    if set(np.unique(validation_labels)) != {0, 1}:
        raise ValueError(
            "validation split must contain both success and failure labels"
        )

    train_prior = float(np.average(train_labels, weights=train_weights))
    heuristic_validation_scores = _heuristic_scores(validation, artifacts.schema)
    heuristic_threshold = select_f1_threshold(
        validation_labels,
        heuristic_validation_scores[validation_mask],
        validation_weights,
    )

    logistic_config = {
        "class": "sklearn.linear_model.LogisticRegression",
        "C": 1.0,
        "max_iter": 1000,
        "solver": "lbfgs",
        "tol": 0.0001,
        "random_state": seed,
        "class_weight": None,
    }
    logistic = LogisticRegression(
        C=logistic_config["C"],
        max_iter=logistic_config["max_iter"],
        solver=logistic_config["solver"],
        tol=logistic_config["tol"],
        random_state=seed,
        class_weight=None,
    )
    logistic.fit(train_features, train_labels, sample_weight=train_weights)

    length_feature_name = "numeric:prefix_event_count"
    length_feature_index = train.feature_names.index(length_feature_name)
    length_only_config = {
        "class": "sklearn.linear_model.LogisticRegression",
        "feature": length_feature_name,
        "C": 1.0,
        "max_iter": 1000,
        "solver": "lbfgs",
        "tol": 0.0001,
        "random_state": seed,
        "class_weight": None,
        "threshold": 0.5,
        "fit_split": "train",
        "sample_weighting": "equal total weight per run over nonterminal prefixes",
    }
    length_only = LogisticRegression(
        C=length_only_config["C"],
        max_iter=length_only_config["max_iter"],
        solver=length_only_config["solver"],
        tol=length_only_config["tol"],
        random_state=seed,
        class_weight=None,
    )
    length_only.fit(
        train_features[:, [length_feature_index]],
        train_labels,
        sample_weight=train_weights,
    )

    tree_config = {
        "class": "sklearn.ensemble.HistGradientBoostingClassifier",
        "learning_rate": 0.1,
        "max_iter": 100,
        "max_leaf_nodes": 15,
        "min_samples_leaf": 20,
        "l2_regularization": 1.0,
        "early_stopping": False,
        "random_state": seed,
    }
    tree = HistGradientBoostingClassifier(
        learning_rate=tree_config["learning_rate"],
        max_iter=tree_config["max_iter"],
        max_leaf_nodes=tree_config["max_leaf_nodes"],
        min_samples_leaf=tree_config["min_samples_leaf"],
        l2_regularization=tree_config["l2_regularization"],
        early_stopping=tree_config["early_stopping"],
        random_state=seed,
    )
    tree.fit(train_features, train_labels, sample_weight=train_weights)

    shuffled_labels = _shuffle_labels_by_run(train, train_mask, seed=seed)
    shuffled_model = LogisticRegression(
        C=logistic_config["C"],
        max_iter=logistic_config["max_iter"],
        solver=logistic_config["solver"],
        tol=logistic_config["tol"],
        random_state=seed + 1,
        class_weight=None,
    )
    shuffled_model.fit(
        train_features,
        shuffled_labels,
        sample_weight=train_weights,
    )
    shuffled_test_scores = shuffled_model.predict_proba(test.features)[:, 1]

    score_by_model: dict[str, dict[str, NDArray[np.float64]]] = {
        "empirical_train_prior": {
            split_name: np.full(len(dataset.labels), train_prior, dtype=np.float64)
            for split_name, dataset in artifacts.splits.items()
        },
        "fixed_heuristic": {
            "train": _heuristic_scores(train, artifacts.schema),
            "validation": heuristic_validation_scores,
            "calibration": _heuristic_scores(
                artifacts.splits["calibration"], artifacts.schema
            ),
            "test": _heuristic_scores(test, artifacts.schema),
        },
        "logistic_regression": {
            split_name: model.predict_proba(dataset.features)[:, 1]
            for split_name, dataset in artifacts.splits.items()
            for model in (logistic,)
        },
        "prefix_length_only": {
            split_name: model.predict_proba(
                dataset.features[:, [length_feature_index]]
            )[:, 1]
            for split_name, dataset in artifacts.splits.items()
            for model in (length_only,)
        },
        "hist_gradient_boosting": {
            split_name: model.predict_proba(dataset.features)[:, 1]
            for split_name, dataset in artifacts.splits.items()
            for model in (tree,)
        },
    }
    thresholds = {
        "empirical_train_prior": 0.5,
        "fixed_heuristic": heuristic_threshold,
        "logistic_regression": 0.5,
        "prefix_length_only": 0.5,
        "hist_gradient_boosting": 0.5,
    }
    model_configs: dict[str, dict[str, Any]] = {
        "empirical_train_prior": {
            "kind": "constant_probability",
            "failure_probability": train_prior,
            "threshold": 0.5,
            "fit_split": "train",
        },
        "fixed_heuristic": {
            "kind": "fixed_observable_rule",
            "signals": list(_HEURISTIC_SIGNAL_NAMES),
            "combination": "mean of available bounded signals; 0.5 if none observed",
            "threshold": heuristic_threshold,
            "threshold_selection": "maximum run-weighted validation F1; highest threshold on ties",
            "fit_split": "none",
        },
        "logistic_regression": {
            **logistic_config,
            "threshold": 0.5,
            "fit_split": "train",
            "sample_weighting": "equal total weight per run over nonterminal prefixes",
        },
        "prefix_length_only": length_only_config,
        "hist_gradient_boosting": {
            **tree_config,
            "threshold": 0.5,
            "fit_split": "train",
            "sample_weighting": "equal total weight per run over nonterminal prefixes",
        },
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir = output_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    model_artifacts = {
        "empirical_train_prior": _write_json_artifact(
            model_dir / "empirical-train-prior.json",
            model_configs["empirical_train_prior"],
            relative_to=output_dir,
        ),
        "fixed_heuristic": _write_json_artifact(
            model_dir / "fixed-heuristic.json",
            model_configs["fixed_heuristic"],
            relative_to=output_dir,
        ),
        "logistic_regression": _write_joblib_artifact(
            model_dir / "logistic-regression.joblib",
            logistic,
            relative_to=output_dir,
        ),
        "prefix_length_only": _write_joblib_artifact(
            model_dir / "prefix-length-only.joblib",
            length_only,
            relative_to=output_dir,
        ),
        "hist_gradient_boosting": _write_joblib_artifact(
            model_dir / "hist-gradient-boosting.joblib",
            tree,
            relative_to=output_dir,
        ),
    }
    runtime_model_artifact = _write_json_artifact(
        model_dir / "logistic-regression-runtime.json",
        {
            "format_version": "1",
            "model": "logistic_regression",
            "classes": logistic.classes_.astype(int).tolist(),
            "coefficients": logistic.coef_.tolist(),
            "intercept": logistic.intercept_.tolist(),
            "input_dimension": int(train.features.shape[1]),
        },
        relative_to=output_dir,
    )

    model_reports: dict[str, dict[str, Any]] = {}
    for model_name, scores in score_by_model.items():
        validation_report = evaluate_split(
            validation,
            scores["validation"],
            threshold=thresholds[model_name],
            seed=seed,
        )
        test_report = evaluate_split(
            test,
            scores["test"],
            threshold=thresholds[model_name],
            bootstrap_resamples=bootstrap_resamples,
            seed=seed,
        )
        model_reports[model_name] = {
            "config": model_configs[model_name],
            "artifact": model_artifacts[model_name],
            "validation": validation_report,
            "test": test_report,
        }

    calibration_report, calibration_artifacts = calibrate_and_evaluate_models(
        train=train,
        validation=validation,
        calibration=artifacts.splits["calibration"],
        test=test,
        feature_schema=artifacts.schema,
        scores_by_model=score_by_model,
        output_dir=output_dir,
        seed=seed,
        bootstrap_resamples=bootstrap_resamples,
    )
    for model_name, results in model_reports.items():
        results["calibration"] = calibration_report["models"][model_name]

    prediction_artifacts = {
        "validation": _write_predictions(
            output_dir / "predictions-validation.jsonl.gz",
            validation,
            {name: scores["validation"] for name, scores in score_by_model.items()},
        ),
        "test": _write_predictions(
            output_dir / "predictions-test.jsonl.gz",
            test,
            {name: scores["test"] for name, scores in score_by_model.items()},
        ),
    }
    report = {
        "format_version": "1",
        "seed": seed,
        "positive_class": "eventual_failure",
        "calibration_split_used": True,
        "test_set_policy": "fixed configs; no test-set threshold or hyperparameter selection",
        "training": _split_summary(train),
        "validation": _split_summary(validation),
        "test": _split_summary(test),
        "metrics": {
            "primary": "run-weighted average precision on labeled nonterminal prefixes",
            "additional": [
                "run-weighted ROC AUC",
                "run-weighted Brier score",
                "precision/recall/F1 at recorded threshold",
                "25%/50%/75% relative nonterminal checkpoints",
                "repository-cluster bootstrap 95% intervals on test pooled metrics",
            ],
        },
        "models": model_reports,
        "calibration": calibration_report,
        "label_shuffle_sanity": {
            "method": "permute training labels between runs; preserve within-run labels and class balance",
            "seed": seed,
            "test": evaluate_split(
                test,
                shuffled_test_scores,
                threshold=0.5,
                seed=seed,
            ),
            "interpretation": "Treat deviations from chance cautiously given only seven test repository groups.",
        },
        "predictions": prediction_artifacts,
        "limitations": [
            "The 500-trace observation-only sample is a pipeline-validation fixture, not a representative benchmark.",
            "Repository clusters are sparse in validation and test; test confidence intervals are correspondingly uncertain.",
            "The fixed heuristic is uncalibrated; its threshold was selected on validation only.",
            "Temperature scaling and warning/review thresholds use only the held-out calibration split; their estimates are unstable with few independent calibration groups.",
        ],
    }
    report_path = output_dir / "baseline-report.json"
    report_path.write_text(
        json.dumps(
            report, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True
        )
        + "\n",
        encoding="utf-8",
    )
    manifest = {
        "format_version": "1",
        "seed": seed,
        "bootstrap_resamples": bootstrap_resamples,
        "source_feature_manifest_sha256": artifacts.feature_manifest_sha256,
        "source_feature_schema_sha256": artifacts.schema_sha256,
        "source_split_manifest_sha256": artifacts.feature_manifest[
            "source_split_manifest_sha256"
        ],
        "dependency_versions": {
            "scikit_learn": version("scikit-learn"),
            "joblib": version("joblib"),
            "numpy": np.__version__,
        },
        "serialization": {
            "model_format": "joblib",
            "trust_warning": "Joblib uses pickle; load only locally generated artifacts whose manifest hashes have been verified.",
        },
        "models": model_artifacts,
        "runtime_model": runtime_model_artifact,
        "predictions": prediction_artifacts,
        "calibration_artifacts": calibration_artifacts,
        "report": {
            "path": report_path.name,
            "sha256": sha256_file(report_path),
        },
    }
    manifest_path = output_dir / "baseline-manifest.json"
    manifest_path.write_text(
        json.dumps(
            manifest, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True
        )
        + "\n",
        encoding="utf-8",
    )
    return report


def _heuristic_scores(
    dataset: FeatureDataset, schema: dict[str, Any]
) -> NDArray[np.float64]:
    """Combine fixed failure/repetition/alignment signals without label fitting."""
    numeric_schema = schema["numeric"]
    numeric_names = numeric_schema["features"]
    observed_column = {
        name: dataset.feature_names.index(f"observed:{name}") for name in numeric_names
    }
    value_column = {
        name: dataset.feature_names.index(f"numeric:{name}") for name in numeric_names
    }
    transforms = dict(zip(numeric_names, numeric_schema["transforms"], strict=True))
    medians = dict(zip(numeric_names, numeric_schema["medians"], strict=True))
    scales = dict(zip(numeric_names, numeric_schema["scales"], strict=True))
    signal_values: list[NDArray[np.float64]] = []
    signal_masks: list[NDArray[np.bool_]] = []
    for name in _HEURISTIC_SIGNAL_NAMES:
        observed = dataset.features[:, observed_column[name]] > 0.5
        scaled = dataset.features[:, value_column[name]].astype(np.float64)
        raw = scaled * scales[name] + medians[name]
        if transforms[name] == "log1p":
            raw = np.expm1(raw)
        if name == "consecutive_error_count":
            bounded = np.clip(raw / 3.0, 0.0, 1.0)
        elif name == "task_observation_cosine":
            bounded = np.clip((1.0 - raw) / 2.0, 0.0, 1.0)
        else:
            bounded = np.clip(raw, 0.0, 1.0)
        signal_values.append(bounded)
        signal_masks.append(observed)

    stacked_masks = np.stack(signal_masks, axis=1)
    stacked_values = np.stack(signal_values, axis=1)
    observed_count = stacked_masks.sum(axis=1)
    result = np.divide(
        (stacked_values * stacked_masks).sum(axis=1),
        observed_count,
        out=np.full(len(dataset.labels), 0.5, dtype=np.float64),
        where=observed_count > 0,
    )
    return result


def _shuffle_labels_by_run(
    dataset: FeatureDataset,
    mask: NDArray[np.bool_],
    *,
    seed: int,
) -> NDArray[np.int8]:
    run_labels: dict[str, int] = {}
    selected_run_ids = [
        run_id
        for run_id, included in zip(dataset.run_ids, mask, strict=True)
        if included
    ]
    for run_id, label, included in zip(
        dataset.run_ids, dataset.labels, mask, strict=True
    ):
        if included:
            previous = run_labels.setdefault(run_id, int(label))
            if previous != int(label):
                raise ValueError(f"run {run_id} has inconsistent prefix labels")
    runs = tuple(run_labels)
    if len(runs) < 2:
        raise ValueError("label-shuffle sanity check requires at least two runs")
    shuffled_run_labels = np.random.default_rng(seed).permutation(
        [run_labels[run_id] for run_id in runs]
    )
    label_by_run = dict(zip(runs, shuffled_run_labels, strict=True))
    return np.asarray(
        [label_by_run[run_id] for run_id in selected_run_ids],
        dtype=np.int8,
    )


def _write_json_artifact(
    path: Path,
    payload: Mapping[str, Any],
    *,
    relative_to: Path,
) -> dict[str, str]:
    path.write_text(
        json.dumps(
            payload, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True
        )
        + "\n",
        encoding="utf-8",
    )
    return {
        "path": path.relative_to(relative_to).as_posix(),
        "sha256": sha256_file(path),
        "format": "json",
    }


def _write_joblib_artifact(
    path: Path,
    estimator: object,
    *,
    relative_to: Path,
) -> dict[str, str]:
    joblib.dump(estimator, path, compress=3)
    return {
        "path": path.relative_to(relative_to).as_posix(),
        "sha256": sha256_file(path),
        "format": "joblib",
    }


def _write_predictions(
    path: Path,
    dataset: FeatureDataset,
    scores_by_model: dict[str, NDArray[np.float64]],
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
            prediction = {
                "run_id": dataset.run_ids[row_index],
                "group_id": dataset.group_ids[row_index],
                "prefix_index": int(dataset.prefix_indices[row_index]),
                "failure": int(dataset.labels[row_index]),
                "sample_weight": float(weights[output_index]),
                "scores": {
                    name: float(scores[row_index])
                    for name, scores in scores_by_model.items()
                },
            }
            compressed.write(
                (
                    json.dumps(
                        prediction,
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
    }


def _split_summary(dataset: FeatureDataset) -> dict[str, Any]:
    eligible = dataset.nonterminal_mask
    trace_lengths: dict[str, int] = {}
    for run_id, trace_length in zip(
        dataset.run_ids, dataset.trace_lengths, strict=True
    ):
        trace_lengths.setdefault(run_id, int(trace_length))
    return {
        "trace_count": len(set(dataset.run_ids)),
        "group_count": len(set(dataset.group_ids)),
        "all_prefixes": len(dataset.labels),
        "nonterminal_labeled_prefixes": int(eligible.sum()),
        "terminal_prefixes_excluded": int(
            (
                dataset.label_observed
                & ~(dataset.prefix_indices < dataset.trace_lengths)
            ).sum()
        ),
        "single_event_traces_without_nonterminal_prefix": sum(
            trace_length == 1 for trace_length in trace_lengths.values()
        ),
        "failure_prevalence_by_trace": _trace_failure_prevalence(dataset),
    }


def _trace_failure_prevalence(dataset: FeatureDataset) -> float:
    labels_by_run: dict[str, int] = {}
    for run_id, label, observed in zip(
        dataset.run_ids, dataset.labels, dataset.label_observed, strict=True
    ):
        if observed:
            labels_by_run[run_id] = int(label)
    if not labels_by_run:
        raise ValueError("split has no labeled traces")
    return float(sum(labels_by_run.values()) / len(labels_by_run))
