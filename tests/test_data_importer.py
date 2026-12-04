import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agentguard.data.importer import import_nebius_sample
from agentguard.data.sources import NEBIUS_TASK_METADATA


def source_record(target: bool) -> dict:
    return {
        "instance_id": "owner__repository-1",
        "model_name": "fixture-model",
        "target": target,
        "trajectory": [
            {"role": "system", "text": "not included"},
            {"role": "user", "text": "Synthetic licensed task"},
            {"role": "ai", "text": "hidden reasoning"},
            {"role": "user", "text": "Synthetic observation"},
        ],
    }


class DataImporterTests(unittest.TestCase):
    def test_exact_duplicates_appear_in_rejection_counts_and_details(self) -> None:
        rows = [source_record(False), source_record(False), source_record(True)]

        def fake_stream(dataset: str, revision: str, split: str):
            if dataset == NEBIUS_TASK_METADATA["dataset"]:
                yield {
                    "instance_id": "owner__repository-1",
                    "repo": "owner/repository",
                    "license": "MIT",
                }
                return
            yield from rows

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "sample.jsonl"
            with patch("agentguard.data.importer._stream_dataset", fake_stream):
                manifest = import_nebius_sample(limit=10, output=output, seed=7)
            rejection_report = json.loads(
                Path(str(output) + ".rejections.json").read_text(encoding="utf-8")
            )

        self.assertEqual(manifest["normalized_traces"], 2)
        self.assertEqual(manifest["rejection_reasons"]["DUPLICATE_EXACT_TRACE"], 1)
        self.assertEqual(
            rejection_report["rejected_records"], len(rejection_report["records"])
        )
        self.assertEqual(
            rejection_report["records"][0],
            {"source_index": 1, "reason": "DUPLICATE_EXACT_TRACE"},
        )
