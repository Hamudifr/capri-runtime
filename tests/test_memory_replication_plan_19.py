from __future__ import annotations

import unittest

from capri_runtime.memory_replication_plan import (
    ReplicationRecord,
    plan_fingerprint,
    plan_replication,
    verify_plan_approval,
)

D1, D2 = "a" * 64, "b" * 64


def rec(rid, ts=10, digest=D1, status="active", supersedes=None):
    return ReplicationRecord(rid, ts, digest, status, supersedes)


class MemoryReplicationPlanTests(unittest.TestCase):
    def kinds(self, plan):
        return {a.record_id: a.kind for a in plan.actions}

    def test_in_sync_and_one_sided_copies(self):
        plan = plan_replication([rec("a"), rec("b")], [rec("a"), rec("c")])
        self.assertEqual(self.kinds(plan),
                         {"a": "in_sync", "b": "copy_to_target", "c": "copy_to_source"})
        self.assertTrue(plan.executable)

    def test_strictly_newer_wins_both_directions(self):
        plan = plan_replication([rec("a", ts=20), rec("b", ts=5)],
                                [rec("a", ts=10, digest=D2), rec("b", ts=9, digest=D2)])
        self.assertEqual(self.kinds(plan), {"a": "copy_to_target", "b": "copy_to_source"})

    def test_equal_timestamp_disagreement_conflicts(self):
        plan = plan_replication([rec("a")], [rec("a", digest=D2)])
        self.assertEqual(self.kinds(plan), {"a": "conflict"})
        self.assertFalse(plan.executable)

    def test_deleted_newer_plans_tombstone_not_copy(self):
        plan = plan_replication([rec("a", ts=20, status="deleted")], [rec("a")])
        self.assertEqual(self.kinds(plan), {"a": "tombstone_to_target"})
        plan = plan_replication([], [rec("x", status="deleted")])
        self.assertEqual(self.kinds(plan), {"x": "tombstone_to_source"})

    def test_duplicate_and_malformed_fail_closed(self):
        plan = plan_replication([rec("a"), rec("a")], [])
        self.assertEqual(self.kinds(plan), {"a": "conflict"})
        plan = plan_replication([rec("a", digest="not-a-digest")], [])
        self.assertEqual(self.kinds(plan), {"a": "conflict"})
        plan = plan_replication([rec("a", status="weird")], [])
        self.assertEqual(self.kinds(plan), {"a": "conflict"})

    def test_divergent_successors_conflict(self):
        plan = plan_replication(
            [rec("old", status="archived"), rec("n1", supersedes="old"),
             rec("n2", supersedes="old")], [])
        kinds = self.kinds(plan)
        self.assertEqual(kinds["n1"], "conflict")
        self.assertEqual(kinds["n2"], "conflict")
        self.assertFalse(plan.executable)

    def test_supersession_cycle_and_self_supersession_conflict(self):
        plan = plan_replication(
            [rec("a", supersedes="b"), rec("b", supersedes="a")], [])
        kinds = self.kinds(plan)
        self.assertEqual(kinds, {"a": "conflict", "b": "conflict"})
        self.assertFalse(plan.executable)
        plan = plan_replication([rec("a", supersedes="a")], [])
        self.assertEqual(self.kinds(plan), {"a": "conflict"})

    def test_deterministic_order_and_counts(self):
        plan = plan_replication([rec("z"), rec("a")], [rec("m")])
        self.assertEqual([a.record_id for a in plan.actions], ["a", "m", "z"])
        self.assertEqual(plan.counts(), {"copy_to_source": 1, "copy_to_target": 2})

    def test_fingerprint_deterministic_and_order_independent(self):
        a = plan_replication([rec("b"), rec("a")], [rec("c")])
        b = plan_replication([rec("a"), rec("b")], [rec("c")])
        self.assertEqual(plan_fingerprint(a), plan_fingerprint(b))
        self.assertRegex(plan_fingerprint(a), r"^[0-9a-f]{64}$")

    def test_fingerprint_changes_when_plan_changes(self):
        a = plan_replication([rec("a")], [])
        b = plan_replication([rec("a", ts=20)], [rec("a")])
        self.assertNotEqual(plan_fingerprint(a), plan_fingerprint(b))

    def test_approval_binding_fail_closed(self):
        plan = plan_replication([rec("a")], [])
        self.assertTrue(verify_plan_approval(plan, plan_fingerprint(plan)))
        self.assertFalse(verify_plan_approval(plan, "0" * 64))
        self.assertFalse(verify_plan_approval(plan, "not-a-digest"))
        self.assertFalse(verify_plan_approval(plan, None))
        # Provider changed after approval: old fingerprint no longer binds.
        changed = plan_replication([rec("a"), rec("b")], [])
        self.assertFalse(
            verify_plan_approval(changed, plan_fingerprint(plan)))

    def test_conflict_plan_never_approvable(self):
        plan = plan_replication([rec("a")], [rec("a", digest=D2)])
        self.assertFalse(plan.executable)
        self.assertFalse(verify_plan_approval(plan, plan_fingerprint(plan)))


if __name__ == "__main__":
    unittest.main()
