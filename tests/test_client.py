import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

from agentguard.client import AgentGuardClient
from agentguard.data.schema import Outcome


class FixtureResponse:
    def __init__(self, value):
        self.payload = json.dumps(value).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return None

    def read(self):
        return self.payload


class AgentGuardClientTests(unittest.TestCase):
    @patch("agentguard.client.urllib.request.urlopen")
    def test_transport_retry_reuses_event_id_and_sequence(self, urlopen):
        urlopen.side_effect = [
            FixtureResponse({"run_id": "run-1"}),
            urllib.error.URLError("temporary transport failure"),
            FixtureResponse(
                {"accepted": True, "accepted_seq": 0, "score": {"status": "ok"}}
            ),
        ]
        client = AgentGuardClient(
            "http://127.0.0.1:8000",
            max_retries=1,
            backoff_seconds=0,
        )

        client.start_run("visible task")
        result = client.record_action(
            "read file",
            tool_name="read_file",
            event_id="stable-event",
        )

        first_event_request = urlopen.call_args_list[1].args[0]
        retried_event_request = urlopen.call_args_list[2].args[0]
        self.assertEqual(result["accepted_seq"], 0)
        self.assertEqual(first_event_request.data, retried_event_request.data)
        self.assertEqual(
            json.loads(retried_event_request.data)["event_id"],
            "stable-event",
        )
        self.assertEqual(json.loads(retried_event_request.data)["seq"], 0)
        self.assertEqual(client._next_seq, 1)

    @patch("agentguard.client.urllib.request.urlopen")
    def test_retry_after_exhausted_transport_failure_keeps_event_identity(
        self, urlopen
    ):
        urlopen.side_effect = [
            FixtureResponse({"run_id": "run-1"}),
            urllib.error.URLError("temporary transport failure"),
            FixtureResponse(
                {"accepted": True, "accepted_seq": 0, "score": {"status": "ok"}}
            ),
        ]
        client = AgentGuardClient(
            "http://127.0.0.1:8000",
            max_retries=0,
            backoff_seconds=0,
        )
        client.start_run("visible task")

        with self.assertRaises(urllib.error.URLError):
            client.record_action("read file", tool_name="read_file")
        result = client.record_action("read file", tool_name="read_file")

        first_event_request = urlopen.call_args_list[1].args[0]
        retried_event_request = urlopen.call_args_list[2].args[0]
        self.assertEqual(result["accepted_seq"], 0)
        self.assertEqual(first_event_request.data, retried_event_request.data)
        self.assertEqual(client._next_seq, 1)

    def test_context_manager_close_does_not_finalize_run(self):
        client = AgentGuardClient("http://127.0.0.1:8000")
        with client:
            self.assertIsNotNone(client)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            client.start_run("task")

    @patch("agentguard.client.urllib.request.urlopen")
    def test_fail_open_logs_redacted_events_and_stops_remote_sequence(self, urlopen):
        urlopen.side_effect = [
            FixtureResponse({"run_id": "run-1"}),
            urllib.error.URLError("offline"),
        ]
        with tempfile.TemporaryDirectory() as directory:
            log_path = Path(directory) / "offline" / "events.jsonl"
            client = AgentGuardClient(
                "http://127.0.0.1:8000",
                max_retries=0,
                fail_open=True,
                offline_log=log_path,
            )
            client.start_run("visible task")
            first = client.record_action(
                "read file for dev@example.test",
                tool_name="read_file",
                event_id="offline-0",
            )
            second = client.record_observation(
                "token=abc123456789012345",
                event_id="offline-1",
            )
            with self.assertRaisesRegex(RuntimeError, "must be replayed"):
                client.finalize(Outcome.SUCCESS, provenance="external evaluator")
            logged = log_path.read_text(encoding="utf-8")

        self.assertFalse(first["accepted"])
        self.assertIsNone(first["score"]["calibrated_risk"])
        self.assertEqual(second["accepted_seq"], 1)
        self.assertEqual(urlopen.call_count, 2)
        self.assertNotIn("dev@example.test", logged)
        self.assertNotIn("abc123456789012345", logged)
