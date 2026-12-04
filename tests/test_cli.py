import contextlib
import io
import unittest

from agentguard.cli import main


class CliTests(unittest.TestCase):
    def test_smoke_is_clearly_labeled_and_does_not_claim_model_metrics(self) -> None:
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            result = main(["smoke"])
        self.assertEqual(result, 0)
        self.assertIn("synthetic fixture only", output.getvalue())
        self.assertIn("no model was loaded or evaluated", output.getvalue())
