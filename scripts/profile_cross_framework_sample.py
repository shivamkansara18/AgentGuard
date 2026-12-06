"""Score a bounded, synthetic observation-only NVIDIA cohort with a frozen detector."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq
from profile_observation_sample import SPLITS, load_test_traces
from sklearn.metrics import average_precision_score

from agentguard.data.normalize import read_jsonl, sha256_file
from agentguard.data.schema import Event, EventKind
from agentguard.data.sources import ALLOWED_REPOSITORY_LICENSES
from agentguard.features.embeddings import MODEL_ID, MODEL_REVISION, MiniLMTextEncoder
from agentguard.runtime.redaction import redact_text
from agentguard.runtime.scoring import RuntimeScorer

REVISION = "4fa4c2ae9afc6b397bc50391d43450c79993c138"
SHARDS = {
    "openhands": (
        "data/openhands/qwen38_27b/scale-swe/train-00005-of-00006.parquet",
        "856523b426318512ca87a490a2142a73f4862b37694bf0360a2f7d62bb9d3789",
    ),
    "claudecode": (
        "data/claudecode/qwen38_27b/scale-swe/train-00006-of-00007.parquet",
        "6c60e4340385ec843f3388f2eed17f24666c593bea9412eb29704f52eea8c106",
    ),
    "minisweagent": (
        "data/minisweagent/qwen38_flash_next/swe-rebench-v2/thinking-low/train-00008-of-00009.parquet",
        "4a51c80e60d6ca214e8057cb63b231537937f71636bdc6efc41191a9766aea4d",
    ),
    "opencode": (
        "data/opencode/qwen38_flash_next/swe-rebench-v2/thinking-medium/train-00007-of-00008.parquet",
        "f753936e176c9c68be158dc23b3e194f3eb8e95a07ca4b159e6bf5eace3e7d12",
    ),
}
EVENT_CAP = 8
RUN_CAP = 16


def collect(data_dir: Path, shards_dir: Path) -> tuple[dict, dict]:
    _, internal = load_test_traces(data_dir)
    historical = [
        trace
        for split in SPLITS
        for trace in read_jsonl(data_dir / "splits" / f"{split}.jsonl")
    ]
    internal_repos = {trace.repository_id.casefold() for trace in historical}
    internal_tasks = {trace.task_id.casefold() for trace in historical}
    raw = {}
    licenses = defaultdict(set)
    columns = (
        "instance_id",
        "repo",
        "license",
        "trajectory_id",
        "messages",
        "resolved",
    )
    for framework, (_, checksum) in SHARDS.items():
        file = shards_dir / f"{framework}.parquet"
        if sha256_file(file) != checksum:
            raise ValueError(f"Unexpected shard checksum: {framework}")
        raw[framework] = pq.read_table(file, columns=list(columns)).to_pylist()
        for row in raw[framework]:
            licenses[row["repo"].casefold()].add(row["license"])

    selected = {}
    cohort = {
        "format_version": 1,
        "synthetic": True,
        "scope": "convenience sample of generated trajectories",
        "dataset": "nvidia/Open-SWE-Traces",
        "revision": REVISION,
        "dataset_license": "CC-BY-4.0",
        "internal_split_manifest_sha256": internal["split_manifest_sha256"],
        "prefix_index": EVENT_CAP,
        "frameworks": {},
    }
    used_repos = set()
    seen_trajectories = set()
    for framework, rows in raw.items():
        candidates = []
        rejects = Counter()
        for offset, row in enumerate(rows):
            repo = row["repo"].casefold()
            task = row["instance_id"].casefold()
            trajectory = row["trajectory_id"]
            if repo in internal_repos or task in internal_tasks:
                rejects["internal_overlap"] += 1
                continue
            if (
                len(licenses[repo]) != 1
                or row["license"] not in ALLOWED_REPOSITORY_LICENSES
            ):
                rejects["license"] += 1
                continue
            if row["resolved"] not in (0, 1):
                rejects["unknown_outcome"] += 1
                continue
            messages = row["messages"]
            initial_user = next((m for m in messages if m["role"] != "system"), None)
            if (
                initial_user is None
                or initial_user["role"] != "user"
                or not initial_user["content"].strip()
            ):
                rejects["missing_initial_task"] += 1
                continue
            tool_messages = [
                m["content"]
                for m in messages
                if m["role"] == "tool"
                and isinstance(m["content"], str)
                and m["content"].strip()
            ]
            if len(tool_messages) <= EVENT_CAP:
                rejects["insufficient_nonterminal_observations"] += 1
                continue
            rank = hashlib.sha256(f"agentguard-v1:{trajectory}".encode()).hexdigest()
            candidates.append(
                (rank, offset, row, initial_user["content"], tool_messages)
            )
        eligible = []
        for _, offset, row, task_text, tool_messages in sorted(candidates):
            repo = row["repo"].casefold()
            if repo in used_repos or row["trajectory_id"] in seen_trajectories:
                continue
            used_repos.add(repo)
            seen_trajectories.add(row["trajectory_id"])
            eligible.append((offset, row, task_text, tool_messages))
            if len(eligible) == RUN_CAP:
                break
        if len(eligible) != RUN_CAP:
            raise ValueError(f"Insufficient independent eligible rows: {framework}")
        selected[framework] = eligible
        shard, checksum = SHARDS[framework]
        cohort["frameworks"][framework] = {
            "shard": shard,
            "sha256": checksum,
            "scanned_rows": len(rows),
            "rejections": dict(rejects),
            "selected": [
                {
                    "row": offset,
                    "trajectory_id": row["trajectory_id"],
                    "repository": row["repo"],
                    "license": row["license"],
                }
                for offset, row, _, _ in eligible
            ],
        }
    return cohort, selected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    cohort, selected = collect(args.data_dir, args.shards_dir)
    features_dir = args.data_dir / "features"
    feature_manifest = json.loads((features_dir / "feature-manifest.json").read_text())
    if (
        feature_manifest["source_split_manifest_sha256"]
        != cohort["internal_split_manifest_sha256"]
    ):
        raise ValueError(
            "Cohort disjointness must be checked against the model's splits"
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cohort_path = args.output_dir / "cohort.json"
    cohort_path.write_text(json.dumps(cohort, indent=2) + "\n")
    scorer = RuntimeScorer.from_artifacts(
        model_dir=args.data_dir / "baselines",
        features_dir=features_dir,
        encoder=MiniLMTextEncoder(device="cpu"),
    )
    results = {}
    for framework, rows in selected.items():
        labels, risks, usable_labels = [], [], []
        for _, row, task_text, tool_messages in rows:
            events = [
                Event(
                    f"e{seq}",
                    seq,
                    EventKind.ENVIRONMENT,
                    "environment",
                    observation_text=redact_text(content),
                )
                for seq, content in enumerate(tool_messages[:EVENT_CAP])
            ]
            prediction = scorer.score(
                run_id=row["trajectory_id"],
                task_text=redact_text(task_text),
                events=events,
            )
            failure = 1 - row["resolved"]
            labels.append(failure)
            if prediction.status == "ok":
                usable_labels.append(failure)
                risks.append(prediction.calibrated_risk)
        results[framework] = {
            "runs": len(labels),
            "failures": sum(labels),
            "usable_scores": len(risks),
            "abstentions": len(labels) - len(risks),
            "usable_average_precision": (
                float(average_precision_score(usable_labels, risks))
                if len(set(usable_labels)) == 2
                else None
            ),
        }
    report = {
        "format_version": 1,
        "synthetic": True,
        "scope": "exploratory compatibility check on generated observations",
        "cohort_sha256": sha256_file(cohort_path),
        "model_version": scorer.model_version,
        "encoder": {"id": MODEL_ID, "revision": MODEL_REVISION},
        "frameworks": results,
    }
    (args.output_dir / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
