"""Evaluate validation-selected cutoffs for frozen temporal model predictions."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from evaluate_logistic_improvements import balanced_cutoff, summarize
from sklearn.metrics import roc_curve

from agentguard.data.normalize import sha256_file
from agentguard.training.dataset import equal_run_weights, load_feature_artifacts

MODELS = ("gru", "causal_transformer")


def load_scores(root, reference, dataset):
    path = root / reference["path"]
    if sha256_file(path) != reference["sha256"]:
        raise ValueError(f"Prediction checksum mismatch: {path}")
    mask = dataset.nonterminal_mask
    weights = equal_run_weights(dataset, mask)
    scores = {model: np.zeros(len(mask), dtype=np.float64) for model in MODELS}
    with gzip.open(path, "rt", encoding="utf-8") as source:
        for index, weight, row in zip(
            np.flatnonzero(mask), weights, map(json.loads, source), strict=True
        ):
            if (
                row["run_id"],
                row["prefix_index"],
                row["failure"],
                row["group_id"],
            ) != (
                dataset.run_ids[index],
                dataset.prefix_indices[index],
                dataset.labels[index],
                dataset.group_ids[index],
            ) or not np.isclose(row["sample_weight"], weight, rtol=0, atol=1e-12):
                raise ValueError("Prediction keys, labels, or weights differ")
            for name in MODELS:
                scores[name][index] = row["scores"][name]
    return scores


def accuracy_cutoff(labels, scores, weights):
    """Maximize validation accuracy, breaking ties in favor of failure recall."""
    false_alarm, recall, cutoffs = roc_curve(
        labels, scores, sample_weight=weights, drop_intermediate=False
    )
    prevalence = np.average(labels, weights=weights)
    accuracy = recall * prevalence + (1 - false_alarm) * (1 - prevalence)
    best = max(
        np.flatnonzero(np.isfinite(cutoffs)),
        key=lambda i: (round(accuracy[i], 12), recall[i]),
    )
    return float(cutoffs[best])


def evaluate(root: Path) -> dict:
    artifacts = load_feature_artifacts(
        splits_dir=root / "splits", features_dir=root / "features"
    )
    temporal = root / "temporal"
    manifest_path = temporal / "temporal-manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest["source_feature_manifest_sha256"] != artifacts.feature_manifest_sha256:
        raise ValueError("Temporal predictions do not match the feature manifest")
    validation = artifacts.splits["validation"]
    test = artifacts.splits["test"]
    val_scores = load_scores(
        temporal, manifest["predictions"]["validation"], validation
    )
    test_scores = load_scores(temporal, manifest["predictions"]["test"], test)
    mask = validation.nonterminal_mask
    weights = equal_run_weights(validation, mask)
    models = {}
    for model in MODELS:
        validation_inputs = (validation.labels[mask], val_scores[model][mask], weights)
        cutoffs = {
            "fixed": 0.5,
            "validation_accuracy": accuracy_cutoff(*validation_inputs),
            "validation_balanced_accuracy": balanced_cutoff(*validation_inputs)[0],
        }
        models[model] = {
            name: {
                "validation": summarize(validation, val_scores[model], cutoff),
                "test": summarize(test, test_scores[model], cutoff),
            }
            for name, cutoff in cutoffs.items()
        }
    return {
        "format_version": 1,
        "scope": "exploratory operating-point comparison on the previously inspected internal split",
        "selection_split": "validation",
        "temporal_manifest_sha256": sha256_file(manifest_path),
        "models": models,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact_root", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.artifact_root), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
