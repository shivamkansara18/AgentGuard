import hashlib
import json
import sqlite3
import tempfile
import time
import unittest
from contextlib import closing
from pathlib import Path

from fastapi.testclient import TestClient

from agentguard.api import create_app
from agentguard.runtime.scoring import RuntimePrediction
from agentguard.runtime.store import SQLiteRunStore


class FixtureScorer:
    model_version = "fixture@v1"
    feature_version = "1.0"

    def score(self, *, run_id, task_text, events):
        return RuntimePrediction(
            calibrated_risk=0.75,
            ood=False,
            status="ok",
            recommendation="WARN",
            reasons=({"code": "ACTION_LOOP", "event_ids": [events[-1].event_id]},),
            model_version=self.model_version,
            feature_version=self.feature_version,
        )


class RuntimeAPITests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temporary_directory.name) / "runtime.sqlite3"
        self.client_context = TestClient(
            create_app(database_path=self.database_path, scorer=FixtureScorer())
        )
        self.client = self.client_context.__enter__()

    def tearDown(self):
        self.client_context.__exit__(None, None, None)
        self.temporary_directory.cleanup()

    def create_run(self):
        response = self.client.post(
            "/v1/runs",
            json={
                "task_text": "Fix the synthetic issue for dev@example.test",
                "framework": "fixture",
                "domain": "software_engineering",
                "mode": "monitor",
            },
        )
        self.assertEqual(response.status_code, 201)
        return response.json()["run_id"]

    @staticmethod
    def event(event_id="evt-0", seq=0):
        return {
            "event_id": event_id,
            "seq": seq,
            "kind": "tool_call",
            "actor": "assistant",
            "status": "unknown",
            "tool_name": "read_file",
            "call_id": "call-001",
            "action_text": "Read the requested source file",
        }

    def test_event_ingestion_is_idempotent_ordered_and_sanitized(self):
        run_id = self.create_run()
        payload = self.event()

        created = self.client.post(f"/v1/runs/{run_id}/events", json=payload)
        duplicate = self.client.post(f"/v1/runs/{run_id}/events", json=payload)
        self.assertEqual(created.status_code, 201)
        self.assertEqual(duplicate.status_code, 200)
        self.assertTrue(duplicate.json()["duplicate"])
        self.assertEqual(created.json()["score"]["calibrated_risk"], 0.75)
        self.assertEqual(
            self.client.get(f"/v1/runs/{run_id}/events").json()["items"][0]["event_id"],
            "evt-0",
        )
        self.assertEqual(
            self.client.get(f"/v1/runs/{run_id}/events").json()["items"][0]["call_id"],
            "call-001",
        )

        gap = self.client.post(
            f"/v1/runs/{run_id}/events", json=self.event("evt-2", seq=2)
        )
        conflict = self.client.post(
            f"/v1/runs/{run_id}/events",
            json={**payload, "action_text": "Different content"},
        )
        self.assertEqual(gap.status_code, 409)
        self.assertEqual(conflict.status_code, 409)
        self.assertNotIn("dev@example.test", self.client.get(f"/v1/runs/{run_id}").text)

    def test_score_unavailable_is_persisted_without_a_fallback(self):
        app = create_app(database_path=self.database_path)
        with TestClient(app) as client:
            run_id = client.post(
                "/v1/runs",
                json={"task_text": "synthetic task"},
            ).json()["run_id"]
            response = client.post(f"/v1/runs/{run_id}/events", json=self.event())
            duplicate = client.post(f"/v1/runs/{run_id}/events", json=self.event())

        self.assertEqual(response.status_code, 503)
        self.assertTrue(response.json()["accepted"])
        self.assertIsNone(response.json()["score"]["calibrated_risk"])
        self.assertEqual(response.json()["score"]["status"], "unavailable")
        self.assertEqual(duplicate.status_code, 503)

    def test_runs_events_and_scores_survive_store_restart(self):
        run_id = self.create_run()
        self.client.post(f"/v1/runs/{run_id}/events", json=self.event())

        restarted = TestClient(
            create_app(
                database_path=self.database_path,
                scorer=FixtureScorer(),
            )
        )
        run = restarted.get(f"/v1/runs/{run_id}").json()
        events = restarted.get(f"/v1/runs/{run_id}/events").json()["items"]
        scores = restarted.get(f"/v1/runs/{run_id}/scores").json()["items"]
        restarted.close()

        self.assertEqual(run["run_id"], run_id)
        self.assertEqual(len(events), 1)
        self.assertEqual(len(scores), 1)
        self.assertEqual(scores[0]["model_version"], "fixture@v1")

    def test_existing_replay_database_migrates_total_event_count(self):
        with tempfile.TemporaryDirectory() as directory:
            database_path = Path(directory) / "legacy.sqlite3"
            with closing(sqlite3.connect(database_path)) as connection, connection:
                connection.execute(
                    """
                    CREATE TABLE replay_sessions (
                        replay_id TEXT PRIMARY KEY,
                        run_id TEXT NOT NULL UNIQUE,
                        status TEXT NOT NULL,
                        cursor INTEGER NOT NULL DEFAULT 0,
                        speed REAL NOT NULL DEFAULT 1.0,
                        fixture_json TEXT NOT NULL DEFAULT '[]',
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    )
                    """
                )
                connection.execute(
                    """
                    INSERT INTO replay_sessions (
                        replay_id, run_id, status, fixture_json, created_at,
                        updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        "legacy-replay",
                        "legacy-run",
                        "paused",
                        json.dumps([{"event_id": "fixture-0"}]),
                        "created",
                        "updated",
                    ),
                )

            store = SQLiteRunStore(database_path)
            replay = store.get_replay("legacy-replay", include_events=True)

        if replay is None:
            self.fail("legacy replay was not migrated")
        self.assertEqual(replay["total_events"], 1)
        self.assertEqual(replay["steps_remaining"], 0)
        self.assertEqual(replay["fixture_events"], [{"event_id": "fixture-0"}])

    def test_dashboard_metrics_search_and_time_filter_use_stored_runs(self):
        completed_run = self.create_run()
        running_run = self.create_run()
        unknown_run = self.create_run()
        for run_id in (completed_run, running_run, unknown_run):
            self.client.post(f"/v1/runs/{run_id}/events", json=self.event())
        finalized = self.client.post(
            f"/v1/runs/{completed_run}/finalize",
            json={"outcome": "success", "provenance": "independent evaluator"},
        )
        self.assertEqual(finalized.status_code, 200)
        unknown = self.client.post(
            f"/v1/runs/{unknown_run}/finalize",
            json={"outcome": "unknown", "provenance": "independent evaluator"},
        )
        self.assertEqual(unknown.status_code, 200)

        summary = self.client.get("/v1/metrics/summary").json()
        filtered = self.client.get(
            "/v1/metrics/summary?since=2100-01-01T00%3A00%3A00Z"
        ).json()
        runs = self.client.get("/v1/runs?search=synthetic&limit=10").json()["items"]

        self.assertEqual(summary["total_runs"], 3)
        self.assertEqual(summary["labeled_runs"], 1)
        self.assertEqual(summary["successful_runs"], 1)
        self.assertEqual(summary["success_rate"], 1.0)
        self.assertEqual(summary["scored_runs"], 3)
        self.assertEqual(summary["alerting_runs"], 3)
        self.assertEqual(summary["alert_rate"], 1.0)
        self.assertEqual(summary["unavailable_scores"], 0)
        self.assertEqual(filtered["total_runs"], 0)
        self.assertIsNone(filtered["success_rate"])
        self.assertEqual(len(runs), 3)

    def test_temporal_report_endpoint_verifies_manifest_and_returns_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            reports_dir = Path(directory)
            temporal_dir = reports_dir / "temporal"
            temporal_dir.mkdir()
            report_path = temporal_dir / "temporal-report.json"
            report = {
                "metrics": {"primary": "run-weighted average precision"},
                "test": {
                    "trace_count": 50,
                    "group_count": 7,
                    "nonterminal_labeled_prefixes": 1452,
                },
                "models": {
                    "gru": {
                        "best_validation_average_precision": 0.81,
                        "test": {"pooled_nonterminal": {"average_precision": 0.92}},
                    }
                },
                "limitations": ["Small exploratory sample."],
            }
            report_bytes = json.dumps(report).encode("utf-8")
            report_path.write_bytes(report_bytes)
            (temporal_dir / "temporal-manifest.json").write_text(
                json.dumps(
                    {
                        "report": {
                            "path": report_path.name,
                            "sha256": hashlib.sha256(report_bytes).hexdigest(),
                        }
                    }
                ),
                encoding="utf-8",
            )
            client = TestClient(
                create_app(
                    database_path=reports_dir / "runtime.sqlite3",
                    reports_dir=reports_dir,
                )
            )

            response = client.get("/v1/reports/temporal")
            self.assertEqual(response.status_code, 200)
            self.assertTrue(response.json()["available"])
            self.assertEqual(response.json()["test"]["group_count"], 7)
            self.assertEqual(response.json()["models"][0]["name"], "gru")
            report_path.write_text(
                json.dumps({**report, "extra": True}), encoding="utf-8"
            )
            tampered = client.get("/v1/reports/temporal")
            client.close()

        self.assertEqual(tampered.status_code, 503)

    def test_finalize_is_immutable_and_sse_resumes_after_last_event_id(self):
        run_id = self.create_run()
        self.client.post(f"/v1/runs/{run_id}/events", json=self.event())
        finalized = self.client.post(
            f"/v1/runs/{run_id}/finalize",
            json={"outcome": "failure", "provenance": "independent evaluator"},
        )
        stream = self.client.get(f"/v1/runs/{run_id}/stream")

        self.assertEqual(finalized.status_code, 200)
        self.assertEqual(finalized.json()["run"]["outcome"], "failure")
        self.assertIn("event: score", stream.text)
        score_id = stream.text.splitlines()[0].removeprefix("id: ")
        resumed = self.client.get(
            f"/v1/runs/{run_id}/stream",
            headers={"Last-Event-ID": score_id},
        )
        self.assertEqual(resumed.text, "")
        self.assertEqual(
            self.client.post(
                f"/v1/runs/{run_id}/finalize",
                json={"outcome": "success", "provenance": "different evaluator"},
            ).status_code,
            409,
        )
        self.assertEqual(
            self.client.post(
                f"/v1/runs/{run_id}/events",
                json=self.event("evt-1", seq=1),
            ).status_code,
            409,
        )

    def test_request_schema_and_auth_fail_closed(self):
        invalid = self.client.post(
            "/v1/runs",
            json={"task_text": "task", "unknown": "must not be ignored"},
        )
        self.assertEqual(invalid.status_code, 422)

        with tempfile.TemporaryDirectory() as directory:
            protected = TestClient(
                create_app(
                    database_path=Path(directory) / "auth.sqlite3",
                    token="local-secret",
                )
            )
            self.assertEqual(protected.get("/health/live").status_code, 200)
            self.assertEqual(protected.get("/v1/models").status_code, 401)
            self.assertEqual(
                protected.post(
                    "/v1/experiments/sandbox",
                    json={"runs": 1},
                ).status_code,
                401,
            )
            self.assertEqual(
                protected.get(
                    "/v1/models",
                    headers={"Authorization": "Bearer local-secret"},
                ).status_code,
                200,
            )
            protected.close()

    def test_sandbox_experiments_are_bounded_synthetic_and_persisted(self):
        created = self.client.post(
            "/v1/experiments/sandbox",
            json={"runs": 5, "seed": 11, "fault_rate": 1.0},
        )
        self.assertEqual(created.status_code, 201)
        payload = created.json()
        self.assertTrue(payload["result"]["synthetic"])
        self.assertEqual(payload["result"]["task_count"], 5)
        learned = payload["result"]["arm_summaries"]["learned"]
        self.assertEqual(learned["status"], "evaluated")
        self.assertIn("fixture@v1", learned["model_versions"])
        self.assertGreater(learned["model_score_steps"], 0)

        stored = self.client.get("/v1/experiments?limit=1").json()["items"][0]
        self.assertEqual(stored["experiment_id"], payload["experiment_id"])
        self.assertEqual(stored["result"], payload["result"])

        too_many = self.client.post(
            "/v1/experiments/sandbox",
            json={"runs": 201},
        )
        unknown_field = self.client.post(
            "/v1/experiments/sandbox",
            json={"runs": 1, "execute": "not accepted"},
        )
        self.assertEqual(too_many.status_code, 422)
        self.assertEqual(unknown_field.status_code, 422)

    def test_sandbox_experiment_marks_learned_arm_unavailable_without_model(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            TestClient(
                create_app(database_path=Path(directory) / "runtime.sqlite3")
            ) as client,
        ):
            response = client.post(
                "/v1/experiments/sandbox",
                json={"runs": 1, "fault_rate": 0.0},
            )

        self.assertEqual(response.status_code, 201)
        learned = response.json()["result"]["arm_summaries"]["learned"]
        self.assertEqual(learned["status"], "unavailable")
        self.assertEqual(learned["model_score_steps"], 0)

    def test_synthetic_replay_can_pause_resume_and_persist_scores(self):
        response = self.client.post(
            "/v1/replays",
            json={
                "task_text": "synthetic replay",
                "speed": 0.1,
                "events": [
                    self.event("replay-0", 0),
                    {
                        **self.event("replay-1", 1),
                        "kind": "tool_result",
                        "observation_text": "synthetic result",
                    },
                ],
            },
        )
        self.assertEqual(response.status_code, 202)
        replay_id = response.json()["replay_id"]

        paused = self.client.post(
            f"/v1/replays/{replay_id}/control",
            json={"action": "pause"},
        )
        self.assertEqual(paused.status_code, 200)
        self.assertEqual(paused.json()["status"], "paused")
        resumed = self.client.post(
            f"/v1/replays/{replay_id}/control",
            json={"action": "resume"},
        )
        self.assertEqual(resumed.status_code, 200)

        deadline = time.monotonic() + 4.0
        replay = self.client.get(f"/v1/replays/{replay_id}").json()
        while replay["status"] != "completed" and time.monotonic() < deadline:
            time.sleep(0.02)
            replay = self.client.get(f"/v1/replays/{replay_id}").json()
        self.assertEqual(replay["status"], "completed")
        self.assertTrue(replay["synthetic"])
        self.assertEqual(replay["cursor"], 2)
        scores = self.client.get(f"/v1/runs/{response.json()['run_id']}/scores").json()[
            "items"
        ]
        self.assertEqual(len(scores), 2)

    def test_synthetic_replay_steps_one_event_at_a_time(self):
        response = self.client.post(
            "/v1/replays",
            json={
                "task_text": "synthetic step fixture",
                "speed": 0.05,
                "events": [
                    self.event("step-0", 0),
                    {**self.event("step-1", 1), "kind": "tool_result"},
                ],
            },
        )
        self.assertEqual(response.status_code, 202)
        replay_id = response.json()["replay_id"]
        self.client.post(f"/v1/replays/{replay_id}/control", json={"action": "pause"})
        replay = self.client.get(f"/v1/replays/{replay_id}").json()
        starting_cursor = replay["cursor"]
        expected_cursor = starting_cursor + 1

        stepped = self.client.post(
            f"/v1/replays/{replay_id}/control", json={"action": "step"}
        )
        self.assertEqual(stepped.status_code, 200)
        deadline = time.monotonic() + 5.0
        replay = self.client.get(f"/v1/replays/{replay_id}").json()
        while (
            replay["status"] != "paused" or replay["cursor"] < expected_cursor
        ) and time.monotonic() < deadline:
            time.sleep(0.01)
            replay = self.client.get(f"/v1/replays/{replay_id}").json()
        self.assertEqual(replay["status"], "paused")
        self.assertEqual(replay["cursor"], expected_cursor)
