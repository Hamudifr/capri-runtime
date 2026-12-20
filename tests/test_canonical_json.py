import unittest
from capri_core.action_capsule import _content_digest, content_digest
from capri_core.canonical_json import CanonicalJsonError, canonical_json, content_digest as shared

class CanonicalJsonTests(unittest.TestCase):
    def test_bool_serializes_canonically(self):
        self.assertEqual(canonical_json({"b": True, "a": None}), '{"a":null,"b":true}')
    def test_digest_stable_and_reexported(self):
        self.assertIs(content_digest, shared); self.assertIs(_content_digest, shared)
        self.assertEqual(content_digest({"x": 1}), content_digest({"x": 1}))
        self.assertNotEqual(content_digest({"x": True}), content_digest({"x": "True"}))
    def test_nan_rejected(self):
        with self.assertRaises(CanonicalJsonError): canonical_json(float("nan"))
