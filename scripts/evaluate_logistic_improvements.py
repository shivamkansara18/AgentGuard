"""Test regularization, class weighting, and operating cutoffs offline."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve

from agentguard.training.dataset import equal_run_weights, load_feature_artifacts
from agentguard.training.evaluation import evaluate_split


def balanced_cutoff(labels, scores, weights):
    """Maximize validation balanced accuracy and prefer higher failure recall on ties."""
    false_alarm, recall, thresholds = roc_curve(
        labels, scores, sample_weight=weights, drop_intermediate=False
    )
    finite = np.flatnonzero(np.isfinite(thresholds))
    best = max(
        finite,
        key=lambda i: (round((recall[i] + 1 - false_alarm[i]) / 2, 12), recall[i]),
    )
    return float(thresholds[best]), float((recall[best] + 1 - false_alarm[best]) / 2)


def summarize(dataset, scores, threshold, *, bootstrap_resamples=0):
    report = evaluate_split(
        dataset, scores, threshold=threshold, bootstrap_resamples=bootstrap_resamples
    )
    mask = dataset.nonterminal_mask
    weights = equal_run_weights(dataset, mask)
    labels = dataset.labels[mask]
    predicted_failure = scores[mask] >= threshold
    success = labels == 0
    failure = labels == 1
    specificity = float(
        np.average(~predicted_failure[success], weights=weights[success])
    )
    recall = float(np.average(predicted_failure[failure], weights=weights[failure]))
    report["pooled_nonterminal"].update(
        accuracy=float(np.average(predicted_failure == labels, weights=weights)),
        balanced_accuracy=(specificity + recall) / 2,
        specificity=specificity,
    )
    return report


def evaluate(root: Path) -> dict:
    artifacts = load_feature_artifacts(
        splits_dir=root / "splits", features_dir=root / "features"
    )
    train, validation, test = (
        artifacts.splits[name] for name in ("train", "validation", "test")
    )
    train_mask = train.nonterminal_mask
    val_mask = validation.nonterminal_mask
    train_weights = equal_run_weights(train, train_mask)
    train_labels = train.labels[train_mask]
    val_weights = equal_run_weights(validation, val_mask)
    val_labels = validation.labels[val_mask]
    balanced_weights = train_weights.copy()
    for label in (0, 1):
        in_class = train_labels == label
        balanced_weights[in_class] *= train_weights.sum() / (
            2 * train_weights[in_class].sum()
        )

    candidates = []
    train_features = train.features[train_mask]
    for regularization in (1.0, 0.01, 0.1, 10.0):
        for weighting, weights in (
            ("equal_run", train_weights),
            ("class_balanced_run", balanced_weights),
        ):
            model = LogisticRegression(
                C=regularization, max_iter=1000, solver="lbfgs", random_state=42
            )
            model.fit(train_features, train_labels, sample_weight=weights)
            val_scores = model.predict_proba(validation.features)[:, 1]
            cutoff, objective = balanced_cutoff(
                val_labels, val_scores[val_mask], val_weights
            )
            record = {
                "C": regularization,
                "weighting": weighting,
                "validation_cutoff": cutoff,
                "validation_balanced_accuracy": objective,
                "validation": summarize(validation, val_scores, cutoff),
            }
            candidates.append((record, model))

    baseline, baseline_model = candidates[0]
    chosen, chosen_model = max(
        candidates, key=lambda item: item[0]["validation_balanced_accuracy"]
    )
    baseline_scores = baseline_model.predict_proba(test.features)[:, 1]
    chosen_scores = chosen_model.predict_proba(test.features)[:, 1]
    return {
        "format_version": 1,
        "scope": "exploratory comparison on the previously inspected internal split",
        "feature_manifest_sha256": artifacts.feature_manifest_sha256,
        "source_split_manifest_sha256": artifacts.feature_manifest[
            "source_split_manifest_sha256"
        ],
        "selection": "highest validation balanced accuracy; candidate order breaks ties",
        "validation_candidates": [record for record, _ in candidates],
        "chosen": {"C": chosen["C"], "weighting": chosen["weighting"]},
        "test": {
            "baseline_fixed_cutoff": summarize(
                test, baseline_scores, 0.5, bootstrap_resamples=1000
            ),
            "baseline_validation_cutoff": summarize(
                test,
                baseline_scores,
                baseline["validation_cutoff"],
                bootstrap_resamples=1000,
            ),
            "chosen_validation_cutoff": summarize(
                test,
                chosen_scores,
                chosen["validation_cutoff"],
                bootstrap_resamples=1000,
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact_root", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.artifact_root), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
