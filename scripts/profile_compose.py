"""Measure synthetic event ingestion through a model-backed Compose dashboard."""

import argparse
import json
import platform
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from statistics import median

BASE_URL = "http://127.0.0.1:8080"


def request(path: str, payload: dict | None = None) -> dict:
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    message = urllib.request.Request(
        BASE_URL + path,
        data=body,
        headers={"Content-Type": "application/json"} if body is not None else {},
    )
    with urllib.request.urlopen(message, timeout=10) as response:
        return json.load(response)


def run_fixture(model_version: str, text_id: int | None = None) -> dict:
    started = time.perf_counter()
    suffix = "" if text_id is None else f" Reference {text_id:06d}."
    order_id = "fictional-001" if text_id is None else f"fictional-{text_id:06d}"
    run = request(
        "/v1/runs",
        {
            "task_text": "Look up the fictional order." + suffix,
            "framework": "synthetic_fixture",
        },
    )
    run_path = f"/v1/runs/{run['run_id']}/events"
    call = {
        "event_id": "call",
        "seq": 0,
        "kind": "tool_call",
        "actor": "assistant",
        "tool_name": "lookup_order",
        "call_id": "call-1",
        "action_text": json.dumps({"order_id": order_id}, separators=(",", ":")),
    }
    result = {
        "event_id": "result",
        "seq": 1,
        "kind": "tool_result",
        "actor": "simulator",
        "tool_name": "lookup_order",
        "call_id": "call-1",
        "status": "ok",
        "observation_text": (
            '{"status":"pending"}'
            if text_id is None
            else json.dumps({"status": "pending", "reference": order_id})
        ),
    }
    replies = []
    latencies = []
    for event in (call, result):
        submitted = time.perf_counter()
        replies.append(request(run_path, event))
        latencies.append((time.perf_counter() - submitted) * 1000)
    elapsed_ms = (time.perf_counter() - started) * 1000
    scores = []
    for seq, reply in enumerate(replies):
        if not reply["accepted"] or reply["duplicate"] or reply["accepted_seq"] != seq:
            raise ValueError("Unexpected event acknowledgment")
        score = reply["score"]
        if score["model_version"] != model_version or score["status"] not in {
            "ok",
            "abstain",
        }:
            raise ValueError("Expected a response from the configured learned model")
        scores.append(score)
    return {
        "run_id": run["run_id"],
        "run_ms": elapsed_ms,
        "event_http_ms": latencies,
        "server_score_ms": [score["latency_ms"] for score in scores],
        "score_statuses": [score["status"] for score in scores],
    }


def latency_summary(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    return {
        "p50": median(ordered),
        "p95": ordered[round((len(ordered) - 1) * 0.95)],
        "p99": ordered[round((len(ordered) - 1) * 0.99)],
    }


def profile_batch(
    model_version: str,
    text_ids: list[int | None],
    concurrency: int,
    mode: str,
    *,
    require_usable: bool,
) -> dict:
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [
            pool.submit(run_fixture, model_version, text_id) for text_id in text_ids
        ]
        rows = [future.result() for future in futures]
    elapsed = time.perf_counter() - started

    for row in rows:
        run_path = f"/v1/runs/{row['run_id']}"
        events = request(f"{run_path}/events")["items"]
        scores = request(f"{run_path}/scores")["items"]
        if [event["event_id"] for event in events] != ["call", "result"]:
            raise ValueError("Missing or misordered persisted events")
        if [score["status"] for score in scores] != row["score_statuses"]:
            raise ValueError("Persisted scores differ from event acknowledgments")
    statuses = Counter(status for row in rows for status in row["score_statuses"])
    if require_usable and not statuses["ok"]:
        raise ValueError(f"No usable scores at concurrency {concurrency}")
    return {
        "concurrency": concurrency,
        "text_mode": mode,
        "runs": len(rows),
        "verified_events": 2 * len(rows),
        "score_statuses": dict(statuses),
        "events_per_second": 2 * len(rows) / elapsed,
        "run_ms": latency_summary([row["run_ms"] for row in rows]),
        "event_http_ms": latency_summary(
            [value for row in rows for value in row["event_http_ms"]]
        ),
        "server_score_ms": latency_summary(
            [value for row in rows for value in row["server_score_ms"]]
        ),
        "samples": rows,
    }


def profile(
    iterations: int, warmup: int, *, include_unique_text: bool, require_usable: bool
) -> dict:
    ready = request("/health/ready")
    if ready["status"] != "ready":
        raise ValueError("The Compose API must have a loaded scorer")
    model_version = ready["model_version"]
    cold = run_fixture(model_version)
    for _ in range(warmup):
        run_fixture(model_version)
    batches = []
    modes = ("repeated", "unique") if include_unique_text else ("repeated",)
    for mode in modes:
        for batch_index, concurrency in enumerate((1, 4, 16)):
            first_id = batch_index * iterations + 2
            text_ids = [
                first_id + index if mode == "unique" else None
                for index in range(iterations)
            ]
            batches.append(
                profile_batch(
                    model_version,
                    text_ids,
                    concurrency,
                    mode,
                    require_usable=require_usable,
                )
            )
    return {
        "format_version": 1,
        "synthetic": True,
        "model_version": model_version,
        "host_platform": platform.platform(),
        "client_python": platform.python_version(),
        "warmup_runs": warmup,
        "first_fixture_after_readiness": cold,
        "batches": batches,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--iterations", type=int, default=100, help="runs per concurrency"
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--include-unique-text", action="store_true")
    parser.add_argument("--allow-all-abstain", action="store_true")
    args = parser.parse_args()
    if args.iterations < 16 or args.warmup < 0:
        parser.error("iterations must be at least 16 and warmup must be nonnegative")
    report = profile(
        args.iterations,
        args.warmup,
        include_unique_text=args.include_unique_text,
        require_usable=not args.allow_all_abstain,
    )
    print(json.dumps(report, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
