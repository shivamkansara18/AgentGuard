import gzip
import json
import tempfile
import unittest
from pathlib import Path

from agentguard.data.normalize import write_jsonl
from agentguard.data.pipeline import materialize_splits
from agentguard.data.schema import Event, EventKind, EventStatus, Outcome, Trace
from agentguard.features.embeddings import EMBEDDING_DIMENSION, TextEmbedding
from agentguard.features.pipeline import materialize_feature_artifacts
from agentguard.runtime.scoring import RuntimeScorer
from agentguard.training.baselines import train_and_evaluate_baselines


class TestEncoder:
    cache_namespace = "test-baselines-v1"

    def encode(self, text: str) -> TextEmbedding:
        return TextEmbedding(
            (float(len(text) + 1),) + (0.0,) * (EMBEDDING_DIMENSION - 1),
            False,
        )

    def encode_many(self, texts: tuple[str, ...]) -> tuple[TextEmbedding, ...]:
        return tuple(self.encode(text) for text in texts)


def make_trace(repository_index: int, outcome: Outcome) -> Trace:
    task_id = f"task-{repository_index}-{outcome.value}"
    return Trace(
        run_id=f"run-{repository_index}-{outcome.value}",
        task_id=task_id,
        task_text="Visible synthetic task",
        events=(
            Event(
                "event-0",
                0,
                EventKind.TOOL_CALL,
                "assistant",
                tool_name="search",
                action_text="look up item",
            ),
            Event(
                "event-1",
                1,
                EventKind.TOOL_RESULT,
                "tool",
                EventStatus.ERROR if outcome is Outcome.FAILURE else EventStatus.OK,
                tool_name="search",
                observation_text=(
                    "failed lookup" if outcome is Outcome.FAILURE else "found item"
                ),
            ),
            Event(
                "event-2",
                2,
                EventKind.ENVIRONMENT,
                "environment",
                observation_text="Visible final observation",
            ),
        ),
        outcome=outcome,
        repository_id=f"owner/repo-{repository_index}",
        synthetic=True,
    )


class BaselineTrainingTests(unittest.TestCase):
    def test_trains_persists_and_evaluates_baselines_without_calibration_leakage(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            traces = [
                make_trace(repository_index, outcome)
                for repository_index in range(24)
                for outcome in (Outcome.SUCCESS, Outcome.FAILURE)
            ]
            source = root / "traces.jsonl"
            splits_dir = root / "splits"
            features_dir = root / "features"
            output_dir = root / "baselines"
            write_jsonl(source, traces)
            materialize_splits(
                input_path=source,
                output_dir=splits_dir,
                seed=42,
                group_by="repository",
            )
            materialize_feature_artifacts(
                splits_dir=splits_dir,
                output_dir=features_dir,
                encoder=TestEncoder(),
                cache_entries=128,
            )

            report = train_and_evaluate_baselines(
                splits_dir=splits_dir,
                features_dir=features_dir,
                output_dir=output_dir,
                seed=42,
                bootstrap_resamples=20,
            )
            scorer = RuntimeScorer.from_artifacts(
                model_dir=output_dir,
                features_dir=features_dir,
            )
            runtime_prediction = scorer.score(
                run_id="fixture-runtime-run",
                task_text="Visible synthetic task",
                events=(
                    Event(
                        event_id="fixture-runtime-event",
                        seq=0,
                        kind=EventKind.TOOL_CALL,
                        actor="assistant",
                        status=EventStatus.UNKNOWN,
                        tool_name="read_file",
                        action_text="Read the visible source",
                    ),
                ),
            )
            runtime_model_exists = (
                output_dir / "models/logistic-regression-runtime.json"
            ).is_file()

            manifest = json.loads(
                (output_dir / "baseline-manifest.json").read_text(encoding="utf-8")
            )
            model_paths_exist = all(
                (output_dir / details["path"]).is_file()
                for details in manifest["models"].values()
            )
            test_predictions = output_dir / "predictions-test.jsonl.gz"
            with gzip.open(test_predictions, "rt", encoding="utf-8") as predictions:
                prediction_rows = [json.loads(line) for line in predictions]

        model_names = {
            "empirical_train_prior",
            "fixed_heuristic",
            "logistic_regression",
            "prefix_length_only",
            "hist_gradient_boosting",
        }
        self.assertEqual(set(report["models"]), model_names)
        self.assertTrue(report["calibration_split_used"])
        self.assertFalse(
            report["calibration"]["test_labels_used_for_fit_or_policy_selection"]
        )
        self.assertIn("calibration", report["models"]["logistic_regression"])
        self.assertIn("test", report["label_shuffle_sanity"])
        self.assertEqual(
            len(prediction_rows),
            report["models"]["logistic_regression"]["test"]["pooled_nonterminal"][
                "prefix_count"
            ],
        )
        self.assertEqual(set(prediction_rows[0]["scores"]), model_names)
        self.assertEqual(manifest["bootstrap_resamples"], 20)
        self.assertTrue(model_paths_exist)
        self.assertTrue(runtime_model_exists)
        self.assertEqual(
            manifest["runtime_model"]["format"],
            "json",
        )
        self.assertTrue(0.0 <= runtime_prediction.calibrated_risk <= 1.0)
        self.assertIn(runtime_prediction.status, {"ok", "abstain"})
        self.assertEqual(
            manifest["serialization"]["model_format"],
            "joblib",
        )
        for model in report["models"].values():
            test_metrics = model["test"]["pooled_nonterminal"]
            self.assertEqual(
                test_metrics["repository_bootstrap_95_ci"]["requested_resamples"],
                20,
            )
            self.assertIn("50%", model["test"]["relative_checkpoints"])
