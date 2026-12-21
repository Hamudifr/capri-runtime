"""Persistent run contract: declared budget/stop/evidence, honest stops."""
import tempfile
import unittest
from pathlib import Path

from capri_runtime.run_contract import (
    RunContract, RunContractError, RunState, effort_for,
)


def contract(**kw):
    base = dict(goal="ship the thing", budget_tokens=1000,
                stop_rules=("blocker", "verdict-needed"),
                evidence_required=("tests-pass", "pr-merged"))
    base.update(kw)
    return RunContract(**base)


class DeclareTest(unittest.TestCase):
    def test_validation_fails_closed(self):
        for kw in (dict(goal=" "), dict(budget_tokens=0), dict(budget_tokens=-5),
                   dict(stop_rules=()), dict(evidence_required=()),
                   dict(effort="turbo"), dict(max_steps=0)):
            with self.assertRaises(RunContractError, msg=str(kw)):
                contract(**kw)

    def test_effort_routing_declared(self):
        self.assertEqual(effort_for("audit"), "low")
        self.assertEqual(effort_for("pr-landing"), "high")
        with self.assertRaises(RunContractError):
            effort_for("whatever")

    def test_declare_uses_effort_defaults_and_overrides(self):
        c = RunContract.declare("g", "audit", ("blocker",), ("report",))
        self.assertEqual((c.effort, c.budget_tokens), ("low", 200_000))
        c2 = RunContract.declare("g", "audit", ("blocker",), ("report",),
                                 budget_tokens=500)
        self.assertEqual(c2.budget_tokens, 500)

    def test_fingerprint_stable_and_sensitive(self):
        self.assertEqual(contract().fingerprint(), contract().fingerprint())
        self.assertNotEqual(contract().fingerprint(),
                            contract(budget_tokens=1001).fingerprint())


class RunTest(unittest.TestCase):
    def test_budget_stop_is_honest(self):
        s = RunState(contract())
        self.assertEqual(s.record_step(600), "continue")
        self.assertEqual(s.record_step(400), "stop:budget")
        self.assertEqual(s.status, "stopped")
        with self.assertRaises(RunContractError):
            s.record_step(1)

    def test_max_steps_stop(self):
        s = RunState(contract(max_steps=2, budget_tokens=10**9))
        self.assertEqual(s.record_step(1), "continue")
        self.assertEqual(s.record_step(1), "stop:max_steps")

    def test_negative_tokens_refused(self):
        with self.assertRaises(RunContractError):
            RunState(contract()).record_step(-1)

    def test_completion_requires_all_evidence(self):
        s = RunState(contract())
        s.record_step(10, evidence=("tests-pass",))
        with self.assertRaises(RunContractError):
            s.complete()  # pr-merged missing: no fake closure
        s.record_step(10, evidence=("pr-merged", "tests-pass"))
        self.assertEqual(s.complete(), "completed")
        self.assertEqual(s.evidence, ["tests-pass", "pr-merged"])  # deduped

    def test_undeclared_stop_rule_refused(self):
        s = RunState(contract())
        with self.assertRaises(RunContractError):
            s.stop("bored")
        self.assertEqual(s.stop("verdict-needed"), "stop:verdict-needed")

    def test_critique_warns_near_budget_without_evidence(self):
        s = RunState(contract())
        s.record_step(850)
        self.assertIn("budget>=80% with evidence still missing", s.critique())


class CheckpointTest(unittest.TestCase):
    def test_checkpoint_resume_roundtrip(self):
        c = contract()
        s = RunState(c)
        s.record_step(123, evidence=("tests-pass",))
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "run.json"
            s.checkpoint(path)
            self.assertFalse(path.with_suffix(".json.tmp").exists())
            resumed = RunState.resume(path, c)
        self.assertEqual((resumed.steps, resumed.tokens_spent), (1, 123))
        self.assertEqual(resumed.missing_evidence(), ("pr-merged",))

    def test_resume_refuses_different_contract(self):
        s = RunState(contract())
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "run.json"
            s.checkpoint(path)
            with self.assertRaises(RunContractError):
                RunState.resume(path, contract(goal="other goal"))


class BoundaryMutationTest(unittest.TestCase):
    """Killing tests for mutation survivors (boundary/logic blind spots)."""

    def test_exact_budget_stops(self):
        s = RunState(contract(budget_tokens=1000))
        self.assertEqual(s.record_step(1000), "stop:budget")

    def test_critique_at_exactly_80_percent(self):
        s = RunState(contract(budget_tokens=1000))
        s.record_step(800)
        self.assertIn("budget>=80% with evidence still missing", s.critique())

    def test_critique_at_step_ceiling(self):
        s = RunState(contract(max_steps=1))
        s.record_step(1)
        self.assertIn("step ceiling reached with evidence still missing",
                      s.critique())

    def test_undeclared_stop_rule_refused(self):
        s = RunState(contract())
        with self.assertRaises(RunContractError):
            s.stop("made-up-reason")

    def test_builtin_stop_reasons_allowed(self):
        s = RunState(contract())
        self.assertEqual(s.stop("budget"), "stop:budget")

    def test_critique_quiet_when_evidence_complete(self):
        s = RunState(contract(budget_tokens=1000, max_steps=1))
        s.record_step(800, evidence=("tests-pass", "pr-merged"))
        self.assertEqual(s.critique(), ())

    def test_contract_is_frozen(self):
        c = contract()
        with self.assertRaises(Exception):
            c.budget_tokens = 5


if __name__ == "__main__":
    unittest.main()
