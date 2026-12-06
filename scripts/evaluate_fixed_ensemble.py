"""Compare a fixed equal-weight ensemble to its individual components."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from agentguard.data.normalize import sha256_file
from agentguard.training.calibration import apply_temperature, fit_temperature
from agentguard.training.metrics import binary_metrics, repository_bootstrap_intervals

COMPONENTS = {
    "baselines": ("logistic_regression",),
    "temporal": ("gru", "causal_transformer"),
}
IDENTITY_FIELDS = ("run_id", "prefix_index", "group_id", "failure", "sample_weight")


def read_predictions(root: Path, manifest: dict, split: str) -> list[dict]:
    reference = manifest["calibration_artifacts"]["predictions"][split]
    path = root / reference["path"]
    if sha256_file(path) != reference["sha256"]:
        raise ValueError(f"Prediction checksum mismatch: {path}")
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def evaluate(root: Path) -> dict:
    manifests = {
        family: json.loads(
            (root / family / f"{manifest_name}-manifest.json").read_text()
        )
        for family, manifest_name in (
            ("baselines", "baseline"),
            ("temporal", "temporal"),
        )
    }
    source = {
        key: value
        for key, value in manifests["baselines"].items()
        if key.startswith("source_")
    }
    if not all(
        manifests["temporal"].get(key) == value for key, value in source.items()
    ):
        raise ValueError("Models must use the same verified feature and split inputs")

    scored = {}
    for split in ("calibration", "test"):
        samples = {
            family: read_predictions(root / family, manifest, split)
            for family, manifest in manifests.items()
        }
        identities = {
            family: [tuple(row[key] for key in IDENTITY_FIELDS) for row in rows]
            for family, rows in samples.items()
        }
        if identities["baselines"] != identities["temporal"]:
            raise ValueError(
                f"Model predictions disagree on {split} target identity or weight"
            )
        probabilities = {
            model: np.asarray(
                [
                    row["models"][model]["raw_failure_probability"]
                    for row in samples[family]
                ],
                dtype=np.float64,
            )
            for family, names in COMPONENTS.items()
            for model in names
        }
        probabilities["equal_probability_mean"] = np.mean(
            list(probabilities.values()), axis=0
        )
        rows = samples["baselines"]
        scored[split] = (
            probabilities,
            np.asarray([row["failure"] for row in rows], dtype=np.int8),
            np.asarray([row["sample_weight"] for row in rows], dtype=np.float64),
            tuple(row["group_id"] for row in rows),
        )

    cal_scores, cal_labels, cal_weights, _ = scored["calibration"]
    test_scores, test_labels, test_weights, groups = scored["test"]
    results = {}
    for model, scores in test_scores.items():
        temperature = fit_temperature(cal_labels, cal_scores[model], cal_weights)
        scaled = apply_temperature(scores, temperature)
        results[model] = {
            "temperature": temperature,
            "raw": binary_metrics(test_labels, scores, test_weights, threshold=0.5),
            "temperature_scaled": binary_metrics(
                test_labels, scaled, test_weights, threshold=0.5
            ),
            "repository_bootstrap_95_ci": repository_bootstrap_intervals(
                test_labels, scores, test_weights, groups, resamples=1000, seed=42
            ),
        }
    return {
        "format_version": 1,
        "scope": "exploratory assessment on the same previously inspected split",
        "components": [model for names in COMPONENTS.values() for model in names],
        "calibration_fit_split": "calibration",
        "test_group_count": len(set(groups)),
        "provenance": source,
        "prediction_manifests": {
            family: manifest["calibration_artifacts"]["predictions"]
            for family, manifest in manifests.items()
        },
        "models": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact_root", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.artifact_root), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
