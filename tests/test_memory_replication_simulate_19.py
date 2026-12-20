"""Replication simulator convergence tests (#19)."""
import unittest

from capri_runtime.memory_replication_plan import (
    ReplicationRecord, plan_fingerprint, plan_replication,
)
from capri_runtime.memory_replication_simulate import (
    ReplicationSimulationError, apply_plan_to_model,
)


def rec(rid, ts, digest="a", status="active", supersedes=None):
    return ReplicationRecord(rid, ts, digest * 64, status, supersedes)


class SimulateTests(unittest.TestCase):
    def test_converges_and_idempotent(self):
        source = [rec("r1", 10), rec("r2", 5), rec("r3", 7, "c", "deleted")]
        target = [rec("r1", 9, "b"), rec("r4", 3, "d")]
        plan = plan_replication(source, target)
        self.assertTrue(plan.executable)
        result = apply_plan_to_model(
            source, target, plan,
            approved_fingerprint=plan_fingerprint(plan))
        self.assertTrue(result.converged)
        self.assertEqual(result.replan_counts,
                         {"in_sync": len(result.source)})
        self.assertEqual(result.source, result.target)
        # Idempotence: converged plan applies zero actions.
        plan2 = plan_replication(result.source, result.target)
        again = apply_plan_to_model(
            result.source, result.target, plan2,
            approved_fingerprint=plan_fingerprint(plan2))
        self.assertEqual(again.applied, 0)
        self.assertTrue(again.converged)
        # Inputs unmutated.
        self.assertEqual(len(source), 3)
        self.assertEqual(len(target), 2)

    def test_tombstone_and_supersession(self):
        source = [rec("old", 11, "a", "archived"),
                  rec("new", 11, "b", "active", supersedes="old"),
                  rec("gone", 12, "c", "deleted")]
        target = [rec("old", 10, "a", "active"), rec("gone", 1, "d")]
        plan = plan_replication(source, target)
        result = apply_plan_to_model(
            source, target, plan,
            approved_fingerprint=plan_fingerprint(plan))
        self.assertTrue(result.converged)
        by_id = {r.record_id: r for r in result.target}
        self.assertEqual(by_id["gone"].status, "deleted")
        self.assertEqual(by_id["new"].supersedes_id, "old")

    def test_conflicted_plan_refused(self):
        source, target = [rec("r1", 10, "a")], [rec("r1", 10, "b")]
        plan = plan_replication(source, target)
        self.assertFalse(plan.executable)
        with self.assertRaises(ReplicationSimulationError):
            apply_plan_to_model(source, target, plan,
                                approved_fingerprint=plan_fingerprint(plan))

    def test_fingerprint_mismatch_and_stale_plan_refused(self):
        source, target = [rec("r1", 10)], []
        plan = plan_replication(source, target)
        with self.assertRaises(ReplicationSimulationError):
            apply_plan_to_model(source, target, plan,
                                approved_fingerprint="0" * 64)
        # Approved plan, but state moved since approval: refuse.
        with self.assertRaises(ReplicationSimulationError):
            apply_plan_to_model(source, [rec("r1", 10)], plan,
                                approved_fingerprint=plan_fingerprint(plan))


if __name__ == "__main__":
    unittest.main()
