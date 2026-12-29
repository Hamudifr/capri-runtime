"""Tests for capri_runtime.tokenization (S112)."""

import unittest

from capri_runtime.tokenization import (
    FormatSpec,
    MaskPolicy,
    ReidentificationRisk,
    Token,
    TokenizationEngine,
    TokenizationError,
    TokenVault,
    evaluate_reidentification,
    format_preserving_token,
    mask_value,
)


class TestVault(unittest.TestCase):

    def test_vault_requires_key(self):
        with self.assertRaises(TokenizationError):
            TokenVault(master_key="")

    def test_resolve_and_revoke(self):
        vault = TokenVault(master_key="k")
        vault.store("tok1", "hash1")
        self.assertTrue(vault.resolve("tok1", "hash1"))
        self.assertFalse(vault.resolve("tok1", "hash2"))
        vault.revoke("tok1")
        self.assertFalse(vault.resolve("tok1", "hash1"))

    def test_rotate(self):
        vault = TokenVault(master_key="k")
        vault.store("tok1", "hash1")
        vault.rotate("tok1", "tok2")
        self.assertFalse(vault.resolve("tok1", "hash1"))
        self.assertTrue(vault.resolve("tok2", "hash1"))
        with self.assertRaises(TokenizationError):
            vault.rotate("nope", "tok3")


class TestEngine(unittest.TestCase):

    def test_tokenize_and_detokenize(self):
        vault = TokenVault(master_key="k")
        engine = TokenizationEngine(vault)
        token: Token = engine.tokenize("4000-0000-0000-0000")
        self.assertTrue(engine.detokenize(
            token.token, "4000-0000-0000-0000"))
        self.assertFalse(engine.detokenize(
            token.token, "4000-0000-0000-1111"))


class TestFormatPreserving(unittest.TestCase):

    def test_preserves_length_and_digits(self):
        spec = FormatSpec(16, "D")
        token = format_preserving_token("card-1", spec)
        self.assertEqual(len(token), 16)
        self.assertTrue(token.isdigit())

    def test_letters(self):
        spec = FormatSpec(4, "L")
        token = format_preserving_token("card-1", spec)
        self.assertEqual(len(token), 4)
        self.assertTrue(token.isalpha())

    def test_deterministic(self):
        spec = FormatSpec(8, "D")
        first = format_preserving_token("value", spec)
        second = format_preserving_token("value", spec)
        self.assertEqual(first, second)
        self.assertNotEqual(first, format_preserving_token("other", spec))


class TestMasking(unittest.TestCase):

    def test_mask_card(self):
        policy = MaskPolicy("card", keep_prefix=4, keep_suffix=0)
        self.assertEqual(mask_value("4111111111111111", policy),
                         "4111************")

    def test_mask_keeps_suffix(self):
        policy = MaskPolicy("ssn", keep_suffix=4)
        self.assertEqual(mask_value("123-45-6789", policy),
                         "*******6789")

    def test_short_value_unmasked(self):
        policy = MaskPolicy("x", keep_prefix=4)
        self.assertEqual(mask_value("12", policy), "12")


class TestReidentification(unittest.TestCase):

    def test_unique_small_dataset_risky(self):
        risk: ReidentificationRisk = evaluate_reidentification(
            unique_values=99, dataset_size=99, quasi_identifiers=3)
        self.assertGreaterEqual(risk.risk, 40.0)
        self.assertIn("high-uniqueness-ratio", risk.factors)
        self.assertIn("small-dataset", risk.factors)

    def test_anonymized_low_risk(self):
        risk = evaluate_reidentification(
            unique_values=5, dataset_size=10000, quasi_identifiers=0)
        self.assertEqual(risk.level, "low")


if __name__ == "__main__":
    unittest.main()
