import gzip
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from agentguard.training.calibration import (
    apply_temperature,
    calibrate_and_evaluate_models,
    decide_alert,
    fit_temperature,
    select_threshold_at_false_alarm_rate,
)
from agentguard.training.dataset import FeatureDataset

FEATURE_NAMES = (
    "embedding:task_embedding:0",
    "embedding:task_embedding:1",
    "numeric:consecutive_error_count",
    "numeric:recent_action_repeat_rate",
    "numeric:task_observation_cosine",
    "observed:consecutive_error_count",
    "observed:recent_action_repeat_rate",
    "observed:task_observation_cosine",
    "observed:task_embedding",
    "observed:action_embedding",
    "observed:observation_embedding",
)
FEATURE_SCHEMA = {
    "numeric": {
        "features": [
            "consecutive_error_count",
            "recent_action_repeat_rate",
            "task_observation_cosine",
        ],
        "medians": [0.0, 0.0, 0.0],
        "scales": [1.0, 1.0, 1.0],
        "transforms": ["identity", "identity", "identity"],
    }
}


def make_dataset(
    outcomes: tuple[int, ...],
    *,
    offset: int = 0,
    outlier_index: int | None = None,
) -> FeatureDataset:
    rows_per_run = 3
    row_count = len(outcomes) * rows_per_run
    features = np.zeros((row_count, len(FEATURE_NAMES)), dtype=np.float32)
    labels = np.zeros(row_count, dtype=np.int8)
    run_ids: list[str] = []
    group_ids: list[str] = []
    event_ids: list[str] = []
    prefix_indices = np.tile(np.asarray([1, 2, 3], dtype=np.int64), len(outcomes))

    for run_index, outcome in enumerate(outcomes):
        run_id = f"run-{offset + run_index}"
        embedding = np.asarray(
            [float((run_index + offset) % 7), float((run_index + offset) % 5)],
            dtype=np.float32,
        )
        if outlier_index == run_index:
            embedding = np.asarray([100.0, -100.0], dtype=np.float32)
        row_start = run_index * rows_per_run
        for prefix_offset in range(rows_per_run):
            row = row_start + prefix_offset
            features[row, :2] = embedding
            if run_index == 0:
                features[row, 2:5] = (2.0, 0.5, -0.5)
            features[row, 5:] = 1.0
            labels[row] = outcome
            run_ids.append(run_id)
            group_ids.append(f"repo-{offset + run_index}")
            event_ids.append(f"{run_id}-event-{prefix_offset}")

    return FeatureDataset(
        features=features,
        labels=labels,
        label_observed=np.ones(row_count, dtype=np.bool_),
        run_ids=tuple(run_ids),
        group_ids=tuple(group_ids),
        event_ids=tuple(event_ids),
        prefix_indices=prefix_indices,
        trace_lengths=np.full(row_count, rows_per_run, dtype=np.int64),
        feature_names=FEATURE_NAMES,
    )


class CalibrationTests(unittest.TestCase):
    def test_temperature_scaling_preserves_order_and_returns_valid_probabilities(
        self,
    ):
        labels = np.asarray([0, 0, 1, 1], dtype=np.int8)
        probabilities = np.asarray([0.1, 0.2, 0.8, 0.9], dtype=np.float64)
        weights = np.ones(4, dtype=np.float64)

        temperature = fit_temperature(labels, probabilities, weights)
        scaled = apply_temperature(probabilities, temperature)

        self.assertGreater(temperature, 0.0)
        self.assertTrue(np.all(np.diff(scaled) > 0))
        self.assertTrue(np.all((scaled > 0.0) & (scaled < 1.0)))

    def test_threshold_obeys_run_weighted_false_alarm_constraint(self):
        labels = np.asarray([0, 0, 0, 1, 1, 1], dtype=np.int8)
        scores = np.asarray([0.2, 0.4, 0.7, 0.4, 0.6, 0.9], dtype=np.float64)
        weights = np.ones(6, dtype=np.float64)

        selected = select_threshold_at_false_alarm_rate(
            labels,
            scores,
            weights,
            maximum_false_alarm_rate=0.25,
        )

        self.assertGreaterEqual(selected.false_alarm_rate, 0.0)
        self.assertLessEqual(selected.false_alarm_rate, 0.25)
        self.assertEqual(selected.threshold, 0.9)

    def test_calibration_writes_reliability_ood_and_abstention_artifacts(self):
        outcomes = (0, 1) * 12
        train = make_dataset(outcomes, offset=0)
        validation = make_dataset(outcomes, offset=24)
        calibration = make_dataset(outcomes, offset=48)
        test = make_dataset(outcomes, offset=72, outlier_index=0)

        def scores(dataset: FeatureDataset) -> np.ndarray:
            result = np.full(len(dataset.labels), 0.5, dtype=np.float64)
            eligible = dataset.nonterminal_mask
            result[eligible] = np.where(dataset.labels[eligible] == 1, 0.8, 0.2)
            result[~eligible] = 0.5
            return result

        score_by_model = {
            "fixture": {
                split_name: scores(dataset)
                for split_name, dataset in (
                    ("calibration", calibration),
                    ("test", test),
                )
            }
        }
        score_by_model["fixture"]["validation"] = scores(validation)

        with tempfile.TemporaryDirectory() as directory:
            report, artifacts = calibrate_and_evaluate_models(
                train=train,
                validation=validation,
                calibration=calibration,
                test=test,
                feature_schema=FEATURE_SCHEMA,
                scores_by_model=score_by_model,
                output_dir=Path(directory),
                seed=42,
                bootstrap_resamples=20,
            )
            test_predictions = Path(directory) / "calibrated-predictions-test.jsonl.gz"
            with gzip.open(test_predictions, "rt", encoding="utf-8") as handle:
                prediction_rows = [json.loads(line) for line in handle]
        with tempfile.TemporaryDirectory() as directory:
            opposite_test = replace(test, labels=1 - test.labels)
            opposite_report, _ = calibrate_and_evaluate_models(
                train=train,
                validation=validation,
                calibration=calibration,
                test=opposite_test,
                feature_schema=FEATURE_SCHEMA,
                scores_by_model=score_by_model,
                output_dir=Path(directory),
                seed=42,
                bootstrap_resamples=20,
            )

        model_report = report["models"]["fixture"]
        self.assertTrue(report["calibration_split_used"])
        self.assertFalse(report["test_labels_used_for_fit_or_policy_selection"])
        self.assertEqual(
            model_report["held_out_test"]["reliability"]["temperature_scaled"][
                "bin_count"
            ],
            10,
        )
        self.assertEqual(
            len(model_report["held_out_test"]["risk_coverage"]["curve"]), 10
        )
        self.assertTrue(
            any(
                result["ood"]
                and result["predicted_failure"] is None
                and result["decision"] == "abstain_ood"
                for result in prediction_rows[0]["models"].values()
            )
        )
        self.assertEqual(
            prediction_rows[0]["models"]["fixture"]["reason_evidence"][0]["event_id"],
            "run-72-event-0",
        )
        self.assertIn(
            "REPEATED_TOOL_ERROR",
            {
                evidence["code"]
                for evidence in prediction_rows[0]["models"]["fixture"][
                    "reason_evidence"
                ]
            },
        )
        self.assertTrue(artifacts["reliability_plots"]["fixture"]["sha256"])
        self.assertEqual(
            model_report["temperature"],
            opposite_report["models"]["fixture"]["temperature"],
        )
        self.assertEqual(
            model_report["thresholds"],
            opposite_report["models"]["fixture"]["thresholds"],
        )

    def test_temperature_fit_rejects_single_class_calibration(self):
        with self.assertRaises(ValueError):
            fit_temperature(
                np.asarray([1, 1], dtype=np.int8),
                np.asarray([0.7, 0.8], dtype=np.float64),
                np.ones(2, dtype=np.float64),
            )

    def test_unavailable_or_ood_policy_returns_unknown_without_a_fallback(self):
        unavailable = decide_alert(
            0.9,
            warning_threshold=0.55,
            review_threshold=0.8,
            model_available=False,
        )
        out_of_distribution = decide_alert(
            0.9,
            warning_threshold=0.55,
            review_threshold=0.8,
            ood=True,
        )
        review_requested = decide_alert(
            0.9,
            warning_threshold=0.55,
            review_threshold=0.8,
        )
        warning_only = decide_alert(
            0.6,
            warning_threshold=0.55,
            review_threshold=0.8,
        )

        self.assertEqual(unavailable["decision"], "unknown")
        self.assertIsNone(unavailable["predicted_failure"])
        self.assertEqual(unavailable["reason"], "MODEL_UNAVAILABLE")
        self.assertFalse(unavailable["human_review_recommended"])
        self.assertEqual(out_of_distribution["decision"], "unknown")
        self.assertIsNone(out_of_distribution["predicted_failure"])
        self.assertTrue(out_of_distribution["human_review_recommended"])
        self.assertTrue(review_requested["human_review_recommended"])
        self.assertFalse(warning_only["human_review_recommended"])
