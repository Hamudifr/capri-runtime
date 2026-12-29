"""Trust boundary optional-dependency behavior (distill slice, #332)."""
import unittest

from capri_runtime import trust_boundary as tb


class OptionalProvenanceTests(unittest.TestCase):
    def test_module_imports_without_hard_dependency(self):
        self.assertTrue(hasattr(tb, "TrustBoundaryError"))
        self.assertTrue(hasattr(tb, "ProvenanceIssuer"))
        self.assertTrue(hasattr(tb, "ProvenanceVerifier"))

    def test_signing_fail_closed_without_pynacl(self):
        if tb._NACL_AVAILABLE:
            self.skipTest("PyNaCl installed; signing path exercised elsewhere")
        with self.assertRaises(tb.TrustBoundaryError):
            tb.ProvenanceIssuer(b"\x00" * 32)
        with self.assertRaises(tb.TrustBoundaryError):
            tb.ProvenanceVerifier(b"\x00" * 32)


if __name__ == "__main__":
    unittest.main()
