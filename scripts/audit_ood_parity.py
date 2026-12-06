"""Compare offline and deployed OOD decisions for the same observation prefixes."""

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

from profile_observation_sample import load_test_traces

from agentguard.data.normalize import sha256_file


def audit(data_dir: Path, runtime_path: Path) -> dict:
    traces, provenance = load_test_traces(data_dir)
    runtime = json.loads(runtime_path.read_text())
    if runtime["provenance"] != provenance or runtime["runs"] != len(traces):
        raise ValueError("Runtime workload does not match the verified test split")

    model_dir = data_dir / "baselines"
    baseline_path = model_dir / "baseline-manifest.json"
    baseline = json.loads(baseline_path.read_text())
    if baseline["source_split_manifest_sha256"] != provenance["split_manifest_sha256"]:
        raise ValueError("Offline predictions do not use the verified test split")
    reference = baseline["calibration_artifacts"]["predictions"]["test"]
    offline_path = model_dir / reference["path"]
    if sha256_file(offline_path) != reference["sha256"]:
        raise ValueError("Offline prediction checksum mismatch")
    with gzip.open(offline_path, "rt", encoding="utf-8") as stream:
        offline = {
            (row["run_id"], row["prefix_index"]): row["models"]["logistic_regression"][
                "ood"
            ]
            for row in map(json.loads, stream)
        }

    comparisons = Counter()
    event_cap = runtime["nonterminal_event_cap"]
    for trace, sample in zip(traces, runtime["samples"], strict=True):
        expected_count = min(event_cap, len(trace.events) - 1)
        if [row["seq"] for row in sample] != list(range(expected_count)):
            raise ValueError("Runtime observations are missing or out of sequence")
        for row in sample:
            if row["status"] not in {"ok", "abstain"}:
                raise ValueError("Unexpected runtime score status")
            offline_ood = offline[trace.run_id, row["seq"] + 1]
            runtime_ood = row["status"] == "abstain"
            comparisons[
                f"offline_{'ood' if offline_ood else 'ok'}_runtime_{'ood' if runtime_ood else 'ok'}"
            ] += 1
    if comparisons.total() != runtime["verified_events"]:
        raise ValueError("Prefix comparison count differs from the runtime report")
    return {
        "format_version": 1,
        "synthetic": False,
        "model_version": runtime["model_version"],
        "test_split_sha256": provenance["test_split_sha256"],
        "runtime_profile_sha256": sha256_file(runtime_path),
        "offline_predictions_sha256": reference["sha256"],
        "baseline_manifest_sha256": sha256_file(baseline_path),
        "counts": dict(sorted(comparisons.items())),
        "matched_prefixes": comparisons.total(),
        "disagreements": comparisons["offline_ok_runtime_ood"]
        + comparisons["offline_ood_runtime_ok"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime_profile", type=Path)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    args = parser.parse_args()
    print(
        json.dumps(
            audit(args.data_dir, args.runtime_profile), allow_nan=False, indent=2
        )
    )


if __name__ == "__main__":
    main()
