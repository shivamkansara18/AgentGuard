"""Summarize the fixed three-seed temporal history comparison."""

import argparse
import gzip
import hashlib
import json
import statistics
from pathlib import Path

SEEDS = (42, 43, 44)
ARMS = ("ordered", "shuffled")
METRICS = ("average_precision", "roc_auc")


def verify_artifacts(folder: Path, entries: dict) -> None:
    if "path" in entries and "sha256" in entries:
        path = folder / entries["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != entries["sha256"]:
            raise ValueError(f"Artifact checksum mismatch: {path}")
        return
    for value in entries.values():
        if isinstance(value, dict):
            verify_artifacts(folder, value)


def summarize(root: Path) -> dict:
    runs = []
    source_hashes = None
    test_targets = None
    shared_settings = None
    for seed in SEEDS:
        pair = {}
        configs = {}
        for arm in ARMS:
            folder = root / f"seed-{seed}" / arm
            manifest = json.loads((folder / "temporal-manifest.json").read_text())
            verify_artifacts(folder, manifest)
            report = json.loads((folder / manifest["report"]["path"]).read_text())
            policy = report["context_policy"]
            expected_shuffle_seed = seed if arm == "shuffled" else None
            if (
                report["seed"] != seed
                or manifest["seed"] != seed
                or policy["max_context_prefixes"] != 64
                or policy["target_stride"] != 16
                or policy["history_shuffle_seed"] != expected_shuffle_seed
            ):
                raise ValueError(f"Unexpected ablation settings: {folder}")
            hashes = {
                key: value
                for key, value in manifest.items()
                if key.startswith("source_")
            }
            if source_hashes is None:
                source_hashes = hashes
            if hashes != source_hashes:
                raise ValueError(f"Source hashes differ: {folder}")
            with gzip.open(
                folder / manifest["predictions"]["test"]["path"], "rt"
            ) as stream:
                targets = [
                    (row["run_id"], row["prefix_index"], row["sample_weight"])
                    for row in map(json.loads, stream)
                ]
            if test_targets is None:
                test_targets = targets
            if targets != test_targets:
                raise ValueError(f"Test targets or weights differ: {folder}")
            pair[arm] = {
                "report_sha256": manifest["report"]["sha256"],
                "models": {
                    model: {
                        metric: results["test"]["pooled_nonterminal"][metric]
                        for metric in METRICS
                    }
                    for model, results in report["models"].items()
                },
            }
            configs[arm] = {
                model: {
                    key: value
                    for key, value in results["config"].items()
                    if key not in {"selected_epoch", "history_shuffle_seed"}
                }
                for model, results in report["models"].items()
            }
        if configs["ordered"] != configs["shuffled"]:
            raise ValueError(f"Training settings differ for seed {seed}")
        settings = {
            model: {key: value for key, value in config.items() if key != "seed"}
            for model, config in configs["ordered"].items()
        }
        if shared_settings is None:
            shared_settings = settings
        if settings != shared_settings:
            raise ValueError(f"Training settings changed across seeds at seed {seed}")
        runs.append({"seed": seed, **pair})

    summary = {}
    for model in runs[0]["ordered"]["models"]:
        summary[model] = {}
        for metric in METRICS:
            ordered = [run["ordered"]["models"][model][metric] for run in runs]
            shuffled = [run["shuffled"]["models"][model][metric] for run in runs]
            differences = [
                control - treatment
                for control, treatment in zip(ordered, shuffled, strict=True)
            ]
            summary[model][metric] = {
                "ordered_mean": statistics.mean(ordered),
                "shuffled_mean": statistics.mean(shuffled),
                "ordered_minus_shuffled": differences,
                "mean_difference": statistics.mean(differences),
                "sample_sd_difference": statistics.stdev(differences),
            }

    return {
        "format_version": 1,
        "scope": "training-seed replication on one fixed exploratory test split",
        "source_hashes": source_hashes,
        "test_prefix_count": len(test_targets),
        "runs": runs,
        "summary": summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(summarize(args.run_dir), allow_nan=False, indent=2, sort_keys=True)
    )


if __name__ == "__main__":
    main()
