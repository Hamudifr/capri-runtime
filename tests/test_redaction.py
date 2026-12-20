"""Tests for sensitive-data redaction."""
from __future__ import annotations

import unittest

from capri_runtime.redaction import (
    RedactionError,
    RedactionRule,
    RedactionReport,
    Redactor,
    assert_no_secret,
    default_redactor,
    redact,
)


AWS_KEY = "AKIAIOSFODNN7EXAMPLE"
GCP_KEY = "AIza" + "A" * 35
JWT = "eyJ" + "a" * 8 + "." + "b" * 8 + "." + "c" * 8
PRIVATE_KEY = (
    "-----BEGIN RSA PRIVATE KEY-----\n"
    "MIIEpAIBAAKCAQEA1\n"
    "more base64 here\n"
    "-----END RSA PRIVATE KEY-----"
)


class RuleValidationTests(unittest.TestCase):
    def test_invalid_regex_rejected(self) -> None:
        with self.assertRaises(RedactionError):
            RedactionRule("bad", "(unclosed", "[X]")

    def test_empty_fields_rejected(self) -> None:
        with self.assertRaises(RedactionError):
            RedactionRule("", "x", "[X]")
        with self.assertRaises(RedactionError):
            RedactionRule("n", "x", "")


class RedactionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.r = default_redactor()

    def test_aws_key_redacted(self) -> None:
        text, report = self.r.redact(f"key is {AWS_KEY} here")
        self.assertNotIn(AWS_KEY, text)
        self.assertIn("[REDACTED:aws_key]", text)
        self.assertTrue(report.changed)
        self.assertEqual(report.redactions["aws_key"], 1)

    def test_gcp_key_redacted(self) -> None:
        text, _ = self.r.redact(f"gcp {GCP_KEY}")
        self.assertNotIn(GCP_KEY, text)
        self.assertIn("[REDACTED:gcp_key]", text)

    def test_assigned_secret_redacted(self) -> None:
        text, report = self.r.redact("config api_key=supersecretvalue123 done")
        self.assertIn("api_key=[REDACTED:secret]", text)
        self.assertNotIn("supersecretvalue123", text)
        self.assertEqual(report.redactions["assigned_secret"], 1)

    def test_bearer_token_redacted(self) -> None:
        text, _ = self.r.redact("Authorization: Bearer abcdef1234567890")
        self.assertNotIn("abcdef1234567890", text)
        self.assertIn("[REDACTED:bearer]", text)

    def test_jwt_redacted(self) -> None:
        text, _ = self.r.redact(f"token {JWT} end")
        self.assertNotIn(JWT, text)
        self.assertIn("[REDACTED:jwt]", text)

    def test_private_key_block_redacted(self) -> None:
        text, _ = self.r.redact(f"start\n{PRIVATE_KEY}\nend")
        self.assertNotIn("MIIEpAIBAAKCAQEA1", text)
        self.assertIn("[REDACTED:private_key]", text)

    def test_ssn_redacted(self) -> None:
        text, report = self.r.redact("ssn 123-45-6789 here")
        self.assertNotIn("123-45-6789", text)
        self.assertIn("[REDACTED:ssn]", text)
        self.assertTrue(report.has("pii"))

    def test_credit_card_redacted(self) -> None:
        text, _ = self.r.redact("card 4111 1111 1111 1111 ok")
        self.assertNotIn("4111 1111 1111 1111", text)
        self.assertIn("[REDACTED:card]", text)

    def test_email_and_ip_redacted(self) -> None:
        text, report = self.r.redact("contact user@example.com from 10.0.0.5")
        self.assertNotIn("user@example.com", text)
        self.assertNotIn("10.0.0.5", text)
        self.assertTrue(report.has("identity"))

    def test_clean_text_unchanged(self) -> None:
        text = "the quick brown fox jumps over the lazy dog"
        out, report = self.r.redact(text)
        self.assertEqual(out, text)
        self.assertFalse(report.changed)
        self.assertEqual(report.total, 0)

    def test_multiple_redactions_counted(self) -> None:
        text, report = self.r.redact(f"{AWS_KEY} and {AWS_KEY} and 123-45-6789")
        self.assertEqual(report.redactions["aws_key"], 2)
        self.assertEqual(report.redactions["ssn"], 1)
        self.assertEqual(report.total, 3)

    def test_non_string_text_rejected(self) -> None:
        with self.assertRaises(RedactionError):
            self.r.redact(123)  # type: ignore[arg-type]

    def test_invalid_rules_type(self) -> None:
        with self.assertRaises(RedactionError):
            Redactor(rules="nope")  # type: ignore[arg-type]


class CustomRuleTests(unittest.TestCase):
    def test_custom_rule_applied(self) -> None:
        rule = RedactionRule("my_token", r"\bTOK-\d{4}\b", "[REDACTED:mine]", "custom")
        out, report = Redactor(rules=(rule,)).redact("code TOK-1234 here")
        self.assertIn("[REDACTED:mine]", out)
        self.assertEqual(report.redactions["my_token"], 1)

    def test_convenience_redact(self) -> None:
        out, report = redact(f"aws {AWS_KEY}")
        self.assertNotIn(AWS_KEY, out)
        self.assertTrue(report.changed)


class GuardTests(unittest.TestCase):
    def test_assert_no_secret_passes_when_clean(self) -> None:
        assert_no_secret("nothing sensitive here", ["supersecret"])

    def test_assert_no_secret_raises_when_present(self) -> None:
        with self.assertRaises(RedactionError):
            assert_no_secret("the token is supersecret", ["supersecret"])

    def test_assert_no_secret_empty_entry_rejected(self) -> None:
        with self.assertRaises(RedactionError):
            assert_no_secret("x", [""])


class ReportValidationTests(unittest.TestCase):
    def test_bad_count_rejected(self) -> None:
        with self.assertRaises(RedactionError):
            RedactionReport(redactions={"a": -1}, categories={}, changed=True)


if __name__ == "__main__":
    unittest.main()
