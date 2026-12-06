"""Run the AgentGuard walkthrough against a local API."""

import argparse
import json
import os
import time
from urllib.request import Request, urlopen


def demo(port: int) -> dict:
    def request(path: str, payload: dict | None = None) -> dict:
        headers = {"Accept": "application/json"}
        token = os.environ.get("AGENTGUARD_API_TOKEN")
        if token:
            headers["Authorization"] = f"Bearer {token}"
        body = None
        if payload is not None:
            headers["Content-Type"] = "application/json"
            body = json.dumps(payload).encode("utf-8")
        with urlopen(
            Request(f"http://127.0.0.1:{port}{path}", data=body, headers=headers),
            timeout=30,
        ) as response:
            return json.load(response)

    runs = []
    for outcome, status in (("success", "ok"), ("failure", "error")):
        replay = request(
            "/v1/replays",
            {
                "task_text": "Synthetic demo: check a fictional inventory",
                "speed": 20,
                "events": [
                    {
                        "event_id": "request",
                        "seq": 0,
                        "kind": "user_message",
                        "actor": "user",
                    },
                    {
                        "event_id": "observation",
                        "seq": 1,
                        "kind": "environment",
                        "actor": "environment",
                        "status": status,
                        "observation_text": "Fictional inventory lookup result",
                    },
                ],
            },
        )
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            progress = request(f"/v1/replays/{replay['replay_id']}")
            if progress["status"] == "completed":
                break
            time.sleep(0.05)
        else:
            raise RuntimeError("Demo replay did not complete")
        run_path = f"/v1/runs/{replay['run_id']}"
        request(
            f"{run_path}/finalize",
            {"outcome": outcome, "provenance": "independent synthetic fixture label"},
        )
        run = request(run_path)
        if run["outcome"] != outcome or not run["synthetic"]:
            raise ValueError("Demo run did not persist the expected synthetic outcome")
        scores = request(f"{run_path}/scores")["items"]
        if [score["seq"] for score in scores] != [0, 1]:
            raise ValueError("Demo replay did not persist both scores")
        runs.append(
            {
                "run_id": run["run_id"],
                "outcome": outcome,
                "score_statuses": [score["status"] for score in scores],
                "latest_evidence": scores[-1]["reasons"],
            }
        )

    experiment = request("/v1/experiments/sandbox", {"runs": 12, "seed": 42})
    report = request("/v1/reports/temporal")
    return {
        "synthetic_replays": runs,
        "synthetic_sandbox_experiment": experiment["experiment_id"],
        "temporal_report": (
            {
                "available": True,
                "sha256": report["report_sha256"],
                "test": report["test"],
            }
            if report["available"]
            else report
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    print(json.dumps(demo(args.port), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
