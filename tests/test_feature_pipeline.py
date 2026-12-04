import gzip
import json
import tempfile
import unittest
from pathlib import Path

from agentguard.data.normalize import write_jsonl
from agentguard.data.pipeline import materialize_splits
from agentguard.data.schema import Event, EventKind, Outcome, Trace
from agentguard.features.embeddings import EMBEDDING_DIMENSION, TextEmbedding
from agentguard.features.pipeline import materialize_feature_artifacts


class DeterministicEncoder:
    cache_namespace = "test-feature-pipeline-v1"

    def encode(self, text: str) -> TextEmbedding:
        return TextEmbedding(
            (float(len(text) + 1),) + (0.0,) * (EMBEDDING_DIMENSION - 1),
            False,
        )

    def encode_many(self, texts: tuple[str, ...]) -> tuple[TextEmbedding, ...]:
        return tuple(self.encode(text) for text in texts)


def make_trace(repo_index: int) -> Trace:
    return Trace(
        run_id=f"run-{repo_index}",
        task_id=f"task-{repo_index}",
        task_text=f"Visible synthetic task {repo_index}",
        events=(
            Event(
                "event-0",
                0,
                EventKind.TOOL_CALL,
                "assistant",
                tool_name="search",
                action_text=f"query {repo_index}",
            ),
            Event(
                "event-1",
                1,
                EventKind.ENVIRONMENT,
                "environment",
                observation_text=f"result {repo_index}",
            ),
        ),
        outcome=Outcome.SUCCESS if repo_index % 2 == 0 else Outcome.FAILURE,
        repository_id=f"owner/repo-{repo_index}",
        synthetic=True,
    )


class FeaturePipelineTests(unittest.TestCase):
    def _materialize_splits(self, root: Path) -> Path:
        source = root / "traces.jsonl"
        splits = root / "splits"
        write_jsonl(source, [make_trace(index) for index in range(12)])
        materialize_splits(
            input_path=source,
            output_dir=splits,
            seed=42,
            group_by="repository",
        )
        return splits

    def test_materializes_train_only_schema_and_separate_labels(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            splits = self._materialize_splits(root)
            output = root / "features"
            manifest = materialize_feature_artifacts(
                splits_dir=splits,
                output_dir=output,
                encoder=DeterministicEncoder(),
                cache_entries=32,
            )
            replay_manifest = materialize_feature_artifacts(
                splits_dir=splits,
                output_dir=root / "features-replay",
                encoder=DeterministicEncoder(),
                cache_entries=32,
            )

            schema = json.loads((output / "feature-schema.json").read_text())
            train_details = manifest["splits"]["train"]
            with gzip.open(
                output / train_details["path"], "rt", encoding="utf-8"
            ) as rows:
                first_row = json.loads(next(rows))

        self.assertEqual(manifest["preprocessor_fit_split"], "train")
        self.assertEqual(manifest, replay_manifest)
        self.assertEqual(manifest["embedding_cache"]["max_entries"], 32)
        self.assertEqual(len(manifest["source_split_manifest_sha256"]), 64)
        self.assertEqual(len(train_details["sha256"]), 64)
        self.assertEqual(
            train_details["prefix_count"],
            train_details["targets"]["0"] + train_details["targets"]["1"],
        )
        self.assertEqual(
            len(first_row["inputs"]["embeddings"]["task"]), EMBEDDING_DIMENSION
        )
        self.assertEqual(set(first_row), {"provenance", "inputs", "target"})
        self.assertIn("training_observed_counts", schema["numeric"])
        self.assertEqual(schema["categorical"]["unknown_index"], 0)

    def test_rejects_split_modified_after_manifest_creation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            splits = self._materialize_splits(root)
            with (splits / "train.jsonl").open("a", encoding="utf-8") as changed:
                changed.write("\n")

            with self.assertRaisesRegex(ValueError, "hash does not match"):
                materialize_feature_artifacts(
                    splits_dir=splits,
                    output_dir=root / "features",
                    encoder=DeterministicEncoder(),
                )
