"""Replay verified held-out observation prefixes through the local Compose stack."""

import argparse
import json
import platform
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from profile_compose import latency_summary, request

from agentguard.data.normalize import read_jsonl, sha256_file
from agentguard.data.pipeline import verify_split_files
from agentguard.data.schema import EventKind, Trace
from agentguard.data.sources import (
    ALLOWED_REPOSITORY_LICENSES,
    NEBIUS_TASK_METADATA,
    NEBIUS_TRAJECTORIES,
)

SPLITS = ("train", "validation", "calibration", "test")


def load_test_traces(root: Path) -> tuple[list[Trace], dict]:
    original = root / "nebius-sample.jsonl"
    import_path = root / "nebius-sample.jsonl.manifest.json"
    split_path = root / "splits/split-manifest.json"
    imported = json.loads(import_path.read_text())
    split = json.loads(split_path.read_text())
    if (
        imported["synthetic"] is not False
        or imported["source"] != NEBIUS_TRAJECTORIES["dataset"]
        or imported["source_revision"] != NEBIUS_TRAJECTORIES["revision"]
        or imported["source_license"] != NEBIUS_TRAJECTORIES["license"]
        or imported["license_metadata_source"] != NEBIUS_TASK_METADATA["dataset"]
        or imported["license_metadata_revision"] != NEBIUS_TASK_METADATA["revision"]
        or imported["license_metadata_license"] != NEBIUS_TASK_METADATA["license"]
        or split["group_by"] != "repository"
    ):
        raise ValueError("Expected the audited repository-grouped Nebius sample")
    if not (
        sha256_file(original) == imported["normalized_sha256"] == split["input_sha256"]
    ):
        raise ValueError("Normalized sample hash mismatch")
    paths = [root / "splits" / f"{name}.jsonl" for name in SPLITS]
    for path in paths:
        if sha256_file(path) != split["splits"][path.stem]["sha256"]:
            raise ValueError(f"Split checksum mismatch: {path.stem}")
    verify_split_files(paths, group_by="repository")
    original_runs = {trace.run_id: trace for trace in read_jsonl(original)}
    test_traces = list(read_jsonl(paths[-1]))
    if not test_traces or len(test_traces) != split["splits"]["test"]["count"]:
        raise ValueError("Unexpected test run count")
    for trace in test_traces:
        if (
            trace != original_runs.get(trace.run_id)
            or trace.synthetic
            or trace.source != NEBIUS_TRAJECTORIES["dataset"]
            or trace.source_revision != NEBIUS_TRAJECTORIES["revision"]
            or trace.repository_license not in ALLOWED_REPOSITORY_LICENSES
            or len(trace.events) < 2
            or any(
                event.kind != EventKind.ENVIRONMENT
                or event.actor != "environment"
                or event.action_text is not None
                or event.call_id is not None
                or event.tool_name is not None
                for event in trace.events
            )
        ):
            raise ValueError(
                "Test record failed provenance or observation-only validation"
            )
    return test_traces, {
        "source": NEBIUS_TRAJECTORIES,
        "license_metadata": NEBIUS_TASK_METADATA,
        "import_manifest_sha256": sha256_file(import_path),
        "split_manifest_sha256": sha256_file(split_path),
        "test_split_sha256": sha256_file(paths[-1]),
        "repository_groups": len({trace.repository_id for trace in test_traces}),
    }


def replay(trace: Trace, model_version: str, event_cap: int) -> dict:
    started = time.perf_counter()
    run = request(
        "/v1/runs",
        {
            "task_text": trace.task_text,
            "framework": trace.agent_framework,
            "domain": trace.domain,
        },
    )
    root = f"/v1/runs/{run['run_id']}"
    observations = trace.events[: min(event_cap, len(trace.events) - 1)]
    rows = []
    for event in observations:
        submitted = time.perf_counter()
        reply = request(
            f"{root}/events",
            {
                "event_id": event.event_id,
                "seq": event.seq,
                "kind": event.kind.value,
                "actor": event.actor,
                "status": event.status.value,
                "observation_text": event.observation_text,
            },
        )
        elapsed_ms = (time.perf_counter() - submitted) * 1000
        score = reply["score"]
        if (
            not reply["accepted"]
            or reply["duplicate"]
            or reply["accepted_seq"] != event.seq
            or score["model_version"] != model_version
            or score["status"] not in {"ok", "abstain"}
        ):
            raise ValueError("Unexpected event acknowledgement or model response")
        rows.append(
            {
                "seq": event.seq,
                "http_ms": elapsed_ms,
                "server_score_ms": score["latency_ms"],
                "status": score["status"],
            }
        )
    return {
        "run_id": run["run_id"],
        "run_ms": (time.perf_counter() - started) * 1000,
        "events": rows,
    }


def profile(root: Path, concurrency: int, event_cap: int) -> dict:
    traces, provenance = load_test_traces(root)
    ready = request("/health/ready")
    if ready["status"] != "ready":
        raise ValueError("Expected a ready Compose scorer")
    model_version = ready["model_version"]
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [
            pool.submit(replay, trace, model_version, event_cap) for trace in traces
        ]
        runs = [future.result() for future in futures]
    elapsed = time.perf_counter() - started
    events = []
    for run in runs:
        root_url = f"/v1/runs/{run['run_id']}"
        persisted = request(f"{root_url}/events")["items"]
        scores = request(f"{root_url}/scores")["items"]
        if [row["seq"] for row in persisted] != [row["seq"] for row in run["events"]]:
            raise ValueError(
                "Persisted event sequence differs from acknowledged sequence"
            )
        if [(row["seq"], row["status"]) for row in scores] != [
            (row["seq"], row["status"]) for row in run["events"]
        ]:
            raise ValueError(
                "Persisted score sequence differs from acknowledged scores"
            )
        events.extend(run["events"])
    return {
        "format_version": 1,
        "synthetic": False,
        "scope": "local serving profile of the pinned observation-only test sample",
        "provenance": provenance,
        "host_platform": platform.platform(),
        "model_version": model_version,
        "concurrency": concurrency,
        "nonterminal_event_cap": event_cap,
        "runs": len(runs),
        "verified_events": len(events),
        "statuses": dict(Counter(event["status"] for event in events)),
        "events_per_second": len(events) / elapsed,
        "event_http_ms": latency_summary([event["http_ms"] for event in events]),
        "server_score_ms": latency_summary(
            [event["server_score_ms"] for event in events]
        ),
        "samples": [run["events"] for run in runs],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--concurrency", type=int, choices=(1, 4, 16), required=True)
    parser.add_argument(
        "--event-cap", type=int, default=16, choices=range(1, 33), metavar="1..32"
    )
    args = parser.parse_args()
    print(
        json.dumps(
            profile(args.data_dir, args.concurrency, args.event_cap),
            allow_nan=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
