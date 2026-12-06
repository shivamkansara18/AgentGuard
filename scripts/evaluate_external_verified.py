"""Evaluate a frozen, license-audited mini-SWE-agent benchmark pilot."""

import argparse
import json
from collections import Counter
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

TASK_REVISION = "c104f840cc67f8b6eec6f759ebc8b2693d585d4a"
TASK_SHA256 = "a45b1fe4e2f0c8390b2b2938ac83e92ed5979000856808f3679c07812e9e6dcd"
TRACE_REVISION = "773748a7c1222e8a642a7059821498e14293562a"
PREFIX = 4


def prepare(
    data_dir: Path, inputs: Path
) -> tuple[dict, list[tuple[dict, str, list[str], bool]]]:
    _, internal = load_test_traces(data_dir)
    historical = [
        trace
        for split in SPLITS
        for trace in read_jsonl(data_dir / "splits" / f"{split}.jsonl")
    ]
    internal_repos = {trace.repository_id.casefold() for trace in historical}
    internal_tasks = {trace.task_id.casefold() for trace in historical}
    task_path = inputs / "tasks.parquet"
    if sha256_file(task_path) != TASK_SHA256:
        raise ValueError("Task table checksum mismatch")
    tasks = {
        row["instance_id"]: row
        for row in pq.read_table(
            task_path,
            columns=["instance_id", "repo", "base_commit", "problem_statement"],
        ).to_pylist()
    }
    evidence_path = inputs / "candidate-evidence.json"
    evidence = json.loads(evidence_path.read_text())
    candidates = [row["task"] for row in evidence]
    if len(set(candidates)) != len(candidates) or any(
        task not in tasks for task in candidates
    ):
        raise ValueError("Invalid candidate task inventory")

    selected = []
    tally = Counter()
    for row in evidence:
        if row["state"] != "verified":
            tally[row["state"]] += 1
            continue
        task_id = row["task"]
        task = tasks[task_id]
        commit = task["base_commit"]
        repo = task["repo"]
        expected_license_url = f"https://github.com/{repo}/blob/{commit}/"
        if (
            row["license"] not in ALLOWED_REPOSITORY_LICENSES
            or row["base_commit"] != commit
            or row["repository"] != repo
            or not row["license_url"]
            .casefold()
            .startswith(expected_license_url.casefold())
            or repo.casefold() in internal_repos
            or task_id.casefold() in internal_tasks
        ):
            raise ValueError(
                f"Repository license or independence evidence mismatch: {task_id}"
            )
        trace_path = inputs / f"{task_id}.traj.json"
        if sha256_file(trace_path) != row["trace_sha256"]:
            raise ValueError(f"Trace checksum mismatch: {task_id}")
        trace = json.loads(trace_path.read_text())
        if trace["instance_id"] != task_id:
            raise ValueError(f"Trace identity mismatch: {task_id}")
        resolved = trace["info"].get("resolved")
        if not isinstance(resolved, bool):
            tally["missing_harness_outcome"] += 1
            continue
        observations = [
            message["content"]
            for message in trace["messages"]
            if message["role"] == "tool"
            and isinstance(message["content"], str)
            and message["content"].strip()
        ]
        if len(observations) <= PREFIX:
            tally["insufficient_nonterminal_observations"] += 1
            continue
        selected.append(
            (row, task["problem_statement"], observations[:PREFIX], not resolved)
        )

    cohort = {
        "format_version": 1,
        "scope": "bounded external pilot of benchmark-generated execution trajectories",
        "synthetic": True,
        "task_dataset": "princeton-nlp/SWE-bench_Verified",
        "task_revision": TASK_REVISION,
        "task_table_sha256": TASK_SHA256,
        "trace_dataset": "tarsur385/swebench-verified-trajectories",
        "trace_revision": TRACE_REVISION,
        "trace_dataset_license": "MIT",
        "framework": "mini-swe-agent",
        "agent_model": "gpt-5-mini",
        "internal_split_manifest_sha256": internal["split_manifest_sha256"],
        "prefix": PREFIX,
        "preselection": "three per repository maximum, ranked by SHA-256 of task ID with fixed namespace; no replacements",
        "candidate_evidence_sha256": sha256_file(evidence_path),
        "exclusions": dict(tally),
        "selected": [row for row, *_ in selected],
    }
    if not selected:
        raise ValueError("No eligible external traces")
    return cohort, selected


def evaluate(
    cohort_path: Path, selected: list[tuple[dict, str, list[str], bool]], data_dir: Path
) -> dict:
    scorer = RuntimeScorer.from_artifacts(
        model_dir=data_dir / "baselines",
        features_dir=data_dir / "features",
        encoder=MiniLMTextEncoder(device="cpu"),
    )
    rows = []
    for source, task_text, observations, failure in selected:
        events = [
            Event(
                f"e{seq}",
                seq,
                EventKind.ENVIRONMENT,
                "environment",
                observation_text=redact_text(text),
            )
            for seq, text in enumerate(observations)
        ]
        prediction = scorer.score(
            run_id=source["task"], task_text=redact_text(task_text), events=events
        )
        rows.append(
            {
                "task": source["task"],
                "repository": source["repository"],
                "failure": failure,
                "status": prediction.status,
                "ood_causes": prediction.ood_causes,
                "risk": prediction.calibrated_risk
                if prediction.status == "ok"
                else None,
            }
        )
    labels = [r["failure"] for r in rows if r["status"] == "ok"]
    risks = [r["risk"] for r in rows if r["status"] == "ok"]
    return {
        "format_version": 1,
        "synthetic": True,
        "scope": "external execution-benchmark pilot, selected convenience cohort",
        "cohort_sha256": sha256_file(cohort_path),
        "model_version": scorer.model_version,
        "encoder": {"id": MODEL_ID, "revision": MODEL_REVISION},
        "tasks": len(rows),
        "repository_count": len({row["repository"] for row in rows}),
        "failures": sum(row["failure"] for row in rows),
        "usable_scores": len(risks),
        "abstentions": len(rows) - len(risks),
        "ood_cause_counts": dict(
            Counter(cause for row in rows for cause in row["ood_causes"])
        ),
        "usable_average_precision": (
            float(average_precision_score(labels, risks))
            if len(set(labels)) == 2
            else None
        ),
        "predictions": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    cohort, selected = prepare(args.data_dir, args.inputs)
    features = json.loads(
        (args.data_dir / "features/feature-manifest.json").read_text()
    )
    if (
        features["source_split_manifest_sha256"]
        != cohort["internal_split_manifest_sha256"]
    ):
        raise ValueError("External overlap checks must use the model's original split")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cohort_path = args.output_dir / "cohort.json"
    frozen_cohort = json.dumps(cohort, indent=2) + "\n"
    if cohort_path.exists():
        if cohort_path.read_text() != frozen_cohort:
            raise ValueError("Existing frozen cohort differs from the current inputs")
    else:
        cohort_path.write_text(frozen_cohort)
    report = evaluate(cohort_path, selected, args.data_dir)
    (args.output_dir / "report.json").write_text(
        json.dumps(report, allow_nan=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
