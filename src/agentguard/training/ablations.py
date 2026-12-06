"""Fixed feature-family comparisons on the existing exploratory splits."""

from __future__ import annotations

import json
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression

from agentguard.data.normalize import sha256_file
from agentguard.training.dataset import equal_run_weights, load_feature_artifacts
from agentguard.training.evaluation import evaluate_split


def evaluate_feature_ablations(
    *,
    splits_dir: Path,
    features_dir: Path,
    output_dir: Path,
    seed: int = 42,
    bootstrap_resamples: int = 1000,
) -> dict[str, Any]:
    """Fit each variant on train and report the unchanged validation/test splits."""
    if bootstrap_resamples < 1:
        raise ValueError("bootstrap_resamples must be positive")
    artifacts = load_feature_artifacts(splits_dir=splits_dir, features_dir=features_dir)
    train = artifacts.splits["train"]
    eligible = train.nonterminal_mask
    labels = train.labels[eligible]
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError("train split must contain both success and failure labels")
    weights = equal_run_weights(train, eligible)
    names = train.feature_names
    embedding_names = set(artifacts.schema["embeddings"]["features"])
    category_masks = {
        f"observed:{name}" for name in artifacts.schema["categorical"]["features"]
    }
    families = {
        "embeddings": tuple(
            name.startswith("embedding:")
            or (
                name.startswith("observed:")
                and name.split(":", 1)[1] in embedding_names
            )
            for name in names
        ),
        "similarities": tuple(name.endswith("_cosine") for name in names),
        "truncation": tuple(name.endswith("_truncated") for name in names),
        "categories": tuple(
            name.startswith("category:") or name in category_masks for name in names
        ),
    }
    masks = {family: np.asarray(mask) for family, mask in families.items()}
    semantic = masks["embeddings"] | masks["similarities"] | masks["truncation"]
    masks["behavioral_numeric"] = ~(semantic | masks["categories"])
    variants = {
        "fused": np.ones(len(names), dtype=bool),
        "semantic_only": semantic,
        "behavioral_only": ~semantic,
        **{f"without_{family}": ~mask for family, mask in masks.items()},
    }
    config = {
        "C": 1.0,
        "max_iter": 1000,
        "solver": "lbfgs",
        "tol": 0.0001,
        "random_state": seed,
    }
    train_features = train.features[eligible]
    results = {}
    for variant, columns in variants.items():
        if not columns.any():
            raise ValueError(f"{variant} has no feature columns")
        model = LogisticRegression(**config)
        model.fit(train_features[:, columns], labels, sample_weight=weights)
        results[variant] = {
            "feature_names": [
                name for name, included in zip(names, columns, strict=True) if included
            ],
            "evaluation": {
                split: evaluate_split(
                    artifacts.splits[split],
                    model.predict_proba(artifacts.splits[split].features[:, columns])[
                        :, 1
                    ],
                    threshold=0.5,
                    bootstrap_resamples=bootstrap_resamples if split == "test" else 0,
                    seed=seed,
                )
                for split in ("validation", "test")
            },
        }

    provenance = {
        "split_manifest_sha256": artifacts.feature_manifest[
            "source_split_manifest_sha256"
        ],
        "feature_manifest_sha256": artifacts.feature_manifest_sha256,
        "feature_schema_sha256": artifacts.schema_sha256,
        "group_by": artifacts.split_manifest["group_by"],
        "encoder": artifacts.feature_manifest.get("encoder"),
    }
    report = {
        "format_version": "1",
        "scope": "exploratory comparison on existing splits; no external evaluation",
        "provenance": provenance,
        "fit_split": "train",
        "sample_weighting": "equal total weight per run over labeled nonterminal prefixes",
        "model_config": config,
        "scikit_learn_version": version("scikit-learn"),
        "threshold": 0.5,
        "bootstrap_resamples": bootstrap_resamples,
        "variants": results,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "ablation-report.json"
    report_path.write_text(
        json.dumps(report, allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    manifest = {
        "format_version": "1",
        "provenance": provenance,
        "report": {"path": report_path.name, "sha256": sha256_file(report_path)},
    }
    (output_dir / "ablation-manifest.json").write_text(
        json.dumps(manifest, allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report
