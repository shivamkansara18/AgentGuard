import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from agentguard.data.normalize import (
    read_jsonl,
    trace_fingerprint,
    write_jsonl,
    write_rejection_report,
)
from agentguard.data.pipeline import materialize_splits, verify_split_files
from agentguard.data.schema import Event, EventKind, Outcome, Trace
from agentguard.data.split import split_traces, verify_split_integrity


def trace(repo_index: int, task_index: int, attempt: int, outcome: Outcome) -> Trace:
    repository_id = f"owner/repo-{repo_index}"
    task_id = f"{repository_id}-issue-{task_index}"
    return Trace(
        run_id=f"run-{repo_index}-{task_index}-{attempt}",
        task_id=task_id,
        task_text="Visible synthetic task",
        events=(
            Event(
                event_id="e0",
                seq=0,
                kind=EventKind.TOOL_RESULT,
                actor="environment",
                observation_text="Visible synthetic observation",
                source_index=1,
            ),
        ),
        outcome=outcome,
        synthetic=True,
        repository_id=repository_id,
    )


class DataPipelineTests(unittest.TestCase):
    def test_jsonl_round_trip_preserves_provenance(self) -> None:
        expected = trace(0, 0, 0, Outcome.FAILURE)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "traces.jsonl"
            count, digest = write_jsonl(path, [expected])
            actual = list(read_jsonl(path))
        self.assertEqual(count, 1)
        self.assertEqual(len(digest), 64)
        self.assertEqual(actual, [expected])

    def test_exact_fingerprint_ignores_row_and_event_indices(self) -> None:
        first = trace(0, 0, 0, Outcome.FAILURE)
        second = trace(0, 0, 1, Outcome.FAILURE)
        self.assertEqual(trace_fingerprint(first), trace_fingerprint(second))

    def test_rejection_report_tracks_source_indices_without_raw_text(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rejections.json"
            write_rejection_report(
                path,
                Counter({"MISSING_LICENSE_METADATA": 1}),
                [{"source_index": 12, "reason": "MISSING_LICENSE_METADATA"}],
            )
            report = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(report["rejected_records"], 1)
        self.assertEqual(report["records"][0]["source_index"], 12)
        self.assertNotIn("trace", report)

    def test_splits_are_deterministic_and_repository_disjoint(self) -> None:
        traces = [
            trace(repo, task, attempt, outcome)
            for repo in range(8)
            for task in range(2)
            for attempt, outcome in (
                (0, Outcome.SUCCESS),
                (1, Outcome.FAILURE),
            )
        ]
        first = split_traces(traces, seed=17, group_by="repository")
        second = split_traces(traces, seed=17, group_by="repository")
        self.assertEqual(
            {name: [item.run_id for item in items] for name, items in first.items()},
            {name: [item.run_id for item in items] for name, items in second.items()},
        )
        verify_split_integrity(first, group_by="repository")
        assignments = {
            trace.repository_id: split_name
            for split_name, items in first.items()
            for trace in items
        }
        self.assertEqual(len(assignments), 8)

    def test_split_rejects_too_few_independent_groups(self) -> None:
        traces = [trace(0, task, 0, Outcome.FAILURE) for task in range(3)]
        with self.assertRaisesRegex(ValueError, "at least 4"):
            split_traces(traces, group_by="repository")

    def test_materializes_checksumming_split_manifest_and_disjoint_files(self) -> None:
        traces = [
            trace(repo, task, attempt, outcome)
            for repo in range(8)
            for task in range(2)
            for attempt, outcome in ((0, Outcome.SUCCESS), (1, Outcome.FAILURE))
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_path = root / "input.jsonl"
            split_dir = root / "splits"
            write_jsonl(input_path, traces)
            manifest = materialize_splits(
                input_path=input_path,
                output_dir=split_dir,
                seed=42,
                group_by="repository",
            )
            split_paths = [split_dir / f"{name}.jsonl" for name in manifest["splits"]]
            verify_split_files(split_paths, group_by="repository")
            saved_manifest = (split_dir / "split-manifest.json").read_text(
                encoding="utf-8"
            )
        self.assertEqual(
            sum(split["count"] for split in manifest["splits"].values()), 32
        )
        self.assertEqual(len(manifest["input_sha256"]), 64)
        self.assertIn('"group_by": "repository"', saved_manifest)

    def test_integrity_check_rejects_task_crossing_splits(self) -> None:
        first = trace(0, 0, 0, Outcome.SUCCESS)
        second = trace(0, 0, 1, Outcome.FAILURE)
        with self.assertRaisesRegex(ValueError, "group overlap"):
            verify_split_integrity({"train": [first], "test": [second]})
