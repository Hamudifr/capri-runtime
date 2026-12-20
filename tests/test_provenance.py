"""Tests for the provenance ledger (capri_runtime/provenance.py)."""
from __future__ import annotations

import unittest

from capri_runtime.provenance import (
    ProvenanceChain,
    ProvenanceError,
    ProvenanceStep,
    build_chain,
    step_digest,
    tamper_check,
    verify_chain,
)


def _steps():
    return (
        {"step_type": "source", "actor": "edgar-adapter", "payload": {"entity": "Apple"}},
        {"step_type": "extract", "actor": "fact-extraction", "payload": {"facts": 2}},
        {"step_type": "consolidate", "actor": "consolidation", "payload": {"neurons": 2}},
        {"step_type": "verify", "actor": "proof", "payload": {"status": "verified"}},
        {"step_type": "dispatch", "actor": "swarm", "payload": {"outcome": "verified"}},
    )


class DigestTests(unittest.TestCase):
    def test_digest_deterministic(self) -> None:
        self.assertEqual(step_digest("abc", "x"), step_digest("abc", "x"))

    def test_digest_links_prev(self) -> None:
        # Different prev -> different digest.
        self.assertNotEqual(step_digest("a", "x"), step_digest("b", "x"))


class BuildChainTests(unittest.TestCase):
    def setUp(self) -> None:
        self.chain = build_chain(_steps())

    def test_builds_all_steps(self) -> None:
        self.assertEqual(self.chain.length, 5)

    def test_genesis_on_first_only(self) -> None:
        self.assertTrue(self.chain.steps[0].genesis)
        for step in self.chain.steps[1:]:
            self.assertFalse(step.genesis)

    def test_prev_digest_links(self) -> None:
        for prev, step in zip(self.chain.steps, self.chain.steps[1:]):
            self.assertEqual(step.prev_digest, prev.digest)

    def test_anchor_is_head(self) -> None:
        self.assertEqual(self.chain.anchor_digest, self.chain.head_digest())

    def test_verifies(self) -> None:
        self.assertTrue(verify_chain(self.chain))

    def test_requires_steps(self) -> None:
        with self.assertRaises(ProvenanceError):
            build_chain(())

    def test_rejects_non_mapping(self) -> None:
        with self.assertRaises(ProvenanceError):
            build_chain(("not-a-mapping",))

    def test_rejects_missing_type(self) -> None:
        with self.assertRaises(ProvenanceError):
            build_chain(({"actor": "x", "payload": 1},))

    def test_rejects_missing_actor(self) -> None:
        with self.assertRaises(ProvenanceError):
            build_chain(({"step_type": "x", "payload": 1},))

    def test_rejects_oversized_payload(self) -> None:
        with self.assertRaises(ProvenanceError):
            build_chain(({"step_type": "x", "actor": "a", "payload": "y" * 5000},))

    def test_rejects_surrogate_payload(self) -> None:
        with self.assertRaises(ProvenanceError):
            build_chain(({"step_type": "x", "actor": "a", "payload": "bad\ud800"},))

    def test_rejects_too_many_steps(self) -> None:
        many = tuple(
            {"step_type": "s", "actor": "a", "payload": i} for i in range(257)
        )
        with self.assertRaises(ProvenanceError):
            build_chain(many)


class TamperTests(unittest.TestCase):
    def setUp(self) -> None:
        self.chain = build_chain(_steps())

    def test_changed_payload_breaks_chain(self) -> None:
        # Rebuild with a tampered payload at step 2, keep original digests.
        tampered_steps = list(_steps())
        tampered_steps[2] = {**tampered_steps[2], "payload": {"neurons": 999}}
        for i, step in enumerate(tampered_steps):
            tampered_steps[i] = {**step, "digest": self.chain.steps[i].digest,
                                 "prev_digest": self.chain.steps[i].prev_digest,
                                 "genesis": self.chain.steps[i].genesis}
        tampered = ProvenanceChain(tuple(ProvenanceStep(**s) for s in tampered_steps),
                                   self.chain.anchor_digest)
        self.assertFalse(verify_chain(tampered))

    def test_reordered_steps_break_chain(self) -> None:
        steps = list(self.chain.steps)
        steps[0], steps[1] = steps[1], steps[0]
        reordered = ProvenanceChain(tuple(steps), self.chain.anchor_digest)
        self.assertFalse(verify_chain(reordered))

    def test_dropped_step_breaks_chain(self) -> None:
        dropped = ProvenanceChain(tuple(self.chain.steps[:-1]), self.chain.anchor_digest)
        self.assertFalse(verify_chain(dropped))

    def test_wrong_anchor_breaks_chain(self) -> None:
        wrong = ProvenanceChain(self.chain.steps, "deadbeef" * 8)
        self.assertFalse(verify_chain(wrong))

    def test_wrong_genesis_flag_breaks_chain(self) -> None:
        steps = list(self.chain.steps)
        steps[0] = ProvenanceStep(
            steps[0].step_type, steps[0].actor, steps[0].payload,
            steps[0].digest, steps[0].prev_digest, False, steps[0].notes,
        )
        bad = ProvenanceChain(tuple(steps), self.chain.anchor_digest)
        self.assertFalse(verify_chain(bad))

    def test_tamper_check_detects_change(self) -> None:
        # Replacing step 2's payload with a different value should not match.
        self.assertFalse(tamper_check(self.chain, index=2, payload={"neurons": 999}))

    def test_tamper_check_confirms_same_payload(self) -> None:
        self.assertTrue(tamper_check(self.chain, index=2, payload=_steps()[2]["payload"]))

    def test_tamper_check_index_bounds(self) -> None:
        with self.assertRaises(ProvenanceError):
            tamper_check(self.chain, index=99, payload=1)


class ChainValidationTests(unittest.TestCase):
    def test_empty_chain_invalid(self) -> None:
        with self.assertRaises(ProvenanceError):
            ProvenanceChain((), "abc")

    def test_non_chain_rejected(self) -> None:
        with self.assertRaises(ProvenanceError):
            verify_chain("not-a-chain")

    def test_step_invalid_digest(self) -> None:
        with self.assertRaises(ProvenanceError):
            ProvenanceStep("x", "a", 1, "", "", True)


class EndToEndTests(unittest.TestCase):
    def test_full_trace_verifies_and_is_tamper_evident(self) -> None:
        chain = build_chain(_steps())
        self.assertTrue(verify_chain(chain))
        # Simulate a mid-chain payload mutation and confirm rejection.
        import dataclasses
        steps = list(chain.steps)
        mutated = dataclasses.replace(
            steps[3], payload={"status": "refuted"},
        )
        steps[3] = mutated
        tampered = ProvenanceChain(tuple(steps), chain.anchor_digest)
        self.assertFalse(verify_chain(tampered))


if __name__ == "__main__":
    unittest.main()
