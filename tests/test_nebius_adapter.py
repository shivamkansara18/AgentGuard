import unittest

from agentguard.data.adapters.nebius import (
    RecordRejected,
    RepositoryMetadata,
    build_task_metadata,
    normalize_nebius_record,
)
from agentguard.data.schema import EventKind, Outcome
from agentguard.data.sources import NEBIUS_TRAJECTORIES


def source_record(*, target: bool = False) -> dict:
    return {
        "instance_id": "owner__repository-123",
        "model_name": "sample-model",
        "target": target,
        "trajectory": [
            {"role": "system", "text": "system instructions must not become features"},
            {"role": "user", "text": "Please fix the sample issue."},
            {"role": "ai", "text": "PRIVATE_REASONING_SENTINEL and an action"},
            {"role": "user", "text": "Tool output: tests still fail."},
            {"role": "ai", "text": "FINAL_PATCH_SENTINEL"},
        ],
        "generated_patch": "PATCH_SENTINEL",
        "eval_logs": "EVAL_SENTINEL",
    }


class NebiusAdapterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.metadata = {
            "owner__repository-123": RepositoryMetadata("owner/repository", "MIT")
        }

    def test_normalizes_observations_and_excludes_model_text_and_terminal_fields(
        self,
    ) -> None:
        trace = normalize_nebius_record(
            source_record(), source_index=4, task_metadata=self.metadata
        )
        serialized = repr(trace)
        self.assertEqual(trace.outcome, Outcome.FAILURE)
        self.assertFalse(trace.synthetic)
        self.assertEqual(trace.repository_id, "owner/repository")
        self.assertEqual(trace.repository_license, "MIT")
        self.assertEqual(trace.source_revision, NEBIUS_TRAJECTORIES["revision"])
        self.assertEqual(len(trace.events), 1)
        self.assertEqual(trace.events[0].kind, EventKind.ENVIRONMENT)
        self.assertEqual(trace.events[0].source_index, 3)
        self.assertNotIn("PRIVATE_REASONING_SENTINEL", serialized)
        self.assertNotIn("FINAL_PATCH_SENTINEL", serialized)
        self.assertNotIn("PATCH_SENTINEL", serialized)
        self.assertNotIn("EVAL_SENTINEL", serialized)

    def test_maps_target_true_to_success(self) -> None:
        trace = normalize_nebius_record(
            source_record(target=True), source_index=5, task_metadata=self.metadata
        )
        self.assertEqual(trace.outcome, Outcome.SUCCESS)

    def test_normalizes_repository_license_case(self) -> None:
        records = [
            {
                "instance_id": "owner__repository-123",
                "repo": "owner/repository",
                "license": "mit",
            }
        ]
        metadata, conflicts = build_task_metadata(records)
        self.assertFalse(conflicts)
        self.assertEqual(metadata["owner__repository-123"].license_id, "MIT")

    def test_rejects_missing_or_unapproved_repository_license(self) -> None:
        with self.assertRaisesRegex(RecordRejected, "MISSING_LICENSE_METADATA"):
            normalize_nebius_record(source_record(), source_index=0, task_metadata={})

        rejected_license = {
            "owner__repository-123": RepositoryMetadata(
                "owner/repository", "LicenseRef-Unknown"
            )
        }
        with self.assertRaisesRegex(
            RecordRejected, "REPOSITORY_LICENSE_NOT_ALLOWLISTED"
        ):
            normalize_nebius_record(
                source_record(), source_index=0, task_metadata=rejected_license
            )

    def test_rejects_unknown_role_instead_of_relabeling_it(self) -> None:
        record = source_record()
        record["trajectory"].append({"role": "tool", "text": "unknown role"})
        with self.assertRaisesRegex(RecordRejected, "UNKNOWN_TRAJECTORY_ROLE"):
            normalize_nebius_record(record, source_index=0, task_metadata=self.metadata)

    def test_rejects_malformed_role_type(self) -> None:
        record = source_record()
        record["trajectory"].append({"role": ["tool"], "text": "unknown role"})
        with self.assertRaisesRegex(RecordRejected, "UNKNOWN_TRAJECTORY_ROLE"):
            normalize_nebius_record(record, source_index=0, task_metadata=self.metadata)

    def test_task_metadata_conflicts_are_quarantined(self) -> None:
        records = [
            {
                "instance_id": "task-1",
                "repo": "owner/repository",
                "license": "MIT",
            },
            {
                "instance_id": "task-1",
                "repo": "owner/other",
                "license": "Apache-2.0",
            },
            {
                "instance_id": "task-2",
                "repo": "owner/repository",
                "license": "MIT",
            },
        ]
        metadata, conflicts = build_task_metadata(records)
        self.assertEqual(conflicts, {"task-1"})
        self.assertNotIn("task-1", metadata)
        self.assertEqual(metadata["task-2"].license_id, "MIT")
