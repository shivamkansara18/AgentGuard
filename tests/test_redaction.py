import unittest

from agentguard.runtime.redaction import redact_text


class RedactionTests(unittest.TestCase):
    def test_redacts_email_bearer_and_common_tokens(self) -> None:
        text = (
            "mail user@example.com Bearer abc123 ghp_1234567890abcdef "
            "sk-proj-123456789012345678901234 api_key=private-value "
            "token=private-token"
        )
        result = redact_text(text)
        self.assertNotIn("user@example.com", result)
        self.assertNotIn("Bearer abc123", result)
        self.assertNotIn("ghp_1234567890abcdef", result)
        self.assertNotIn("sk-proj-123456789012345678901234", result)
        self.assertNotIn("api_key=private-value", result)
        self.assertNotIn("token=private-token", result)

    def test_enforces_maximum_length(self) -> None:
        self.assertEqual(redact_text("abcdef", max_length=3), "abc")

    def test_rejects_non_positive_maximum_length(self) -> None:
        with self.assertRaisesRegex(ValueError, "positive"):
            redact_text("text", max_length=0)
