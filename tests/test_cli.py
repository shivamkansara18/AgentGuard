import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from agentguard.cli import main


class CliTests(unittest.TestCase):
    def test_smoke_is_clearly_labeled_and_does_not_claim_model_metrics(self) -> None:
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            result = main(["smoke"])
        self.assertEqual(result, 0)
        self.assertIn("synthetic fixture only", output.getvalue())
        self.assertIn("no model was loaded or evaluated", output.getvalue())

    def test_sandbox_experiment_writes_checksummed_synthetic_report(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            report_path = Path(temporary_directory) / "experiment.json"
            csv_path = Path(temporary_directory) / "experiment.csv"
            result = main(
                [
                    "sandbox",
                    "experiment",
                    "--runs",
                    "5",
                    "--seed",
                    "9",
                    "--bootstrap-resamples",
                    "10",
                    "--output",
                    str(report_path),
                    "--csv-output",
                    str(csv_path),
                ]
            )
            report = json.loads(report_path.read_text(encoding="utf-8"))
            manifest_path = report_path.with_suffix(".json.manifest.json")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            report_digest = hashlib.sha256(report_path.read_bytes()).hexdigest()
            csv_text = csv_path.read_text(encoding="utf-8")

        self.assertEqual(result, 0)
        self.assertTrue(report["synthetic"])
        self.assertEqual(report["task_count"], 5)
        self.assertEqual(report_digest, manifest["report_sha256"])
        self.assertIn("task_id,family,seed,arm,success", csv_text)
        self.assertIn("synthetic", csv_text)

    def test_runtime_profile_requires_positive_iterations(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            result = main(
                [
                    "profile",
                    "runtime",
                    "--model-dir",
                    temporary_directory,
                    "--features-dir",
                    temporary_directory,
                    "--iterations",
                    "0",
                ]
            )
        self.assertEqual(result, 2)

    def test_api_profile_requires_matching_model_artifacts(self) -> None:
        result = main(
            [
                "profile",
                "api",
                "--model-dir",
                ".",
                "--iterations",
                "1",
            ]
        )
        self.assertEqual(result, 2)

    def test_repeat_profile_requires_positive_run_count(self) -> None:
        result = main(
            [
                "profile",
                "repeat",
                "--model-dir",
                ".",
                "--features-dir",
                ".",
                "--runs",
                "0",
            ]
        )
        self.assertEqual(result, 2)

    def test_preprocessing_profile_requires_positive_iterations(self) -> None:
        result = main(
            [
                "profile",
                "preprocessing",
                "--features-dir",
                ".",
                "--iterations",
                "0",
            ]
        )
        self.assertEqual(result, 2)
