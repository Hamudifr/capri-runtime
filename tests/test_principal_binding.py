"""CAP-222/CAP-230 binding + live authorization tests (#324 findings 5-7)."""
import threading
import unittest

from capri_runtime.principal_binding import (
    BindingError, InvocationAuthorizer, PendingOperationBindings,
    PrincipalBindingRegistry, assert_model_allowlist,
)

NOW = 1_000.0


def make():
    reg = PrincipalBindingRegistry()
    reg.bind("principal-1", "agent-1", {"propose", "vote"},
             ttl_seconds=600, now=NOW)
    return reg, InvocationAuthorizer(reg)


class BindingTests(unittest.TestCase):
    def test_authorize_happy_path(self):
        _, auth = make()
        b = auth.authorize(principal_id="principal-1", agent_id="agent-1",
                           operation="vote", now=NOW + 1)
        self.assertEqual(b.principal_id, "principal-1")

    def test_unbound_agent_rejected(self):
        _, auth = make()
        with self.assertRaises(BindingError):
            auth.authorize(principal_id="principal-1", agent_id="ghost",
                           operation="vote", now=NOW)

    def test_wrong_principal_and_scope_rejected(self):
        _, auth = make()
        with self.assertRaises(BindingError):
            auth.authorize(principal_id="other", agent_id="agent-1",
                           operation="vote", now=NOW)
        with self.assertRaises(BindingError):
            auth.authorize(principal_id="principal-1", agent_id="agent-1",
                           operation="delete", now=NOW)

    def test_revocation_and_suspension_are_live(self):
        reg, auth = make()
        reg.suspend("agent-1")
        with self.assertRaises(BindingError):
            auth.authorize(principal_id="principal-1", agent_id="agent-1",
                           operation="vote", now=NOW)
        reg2, auth2 = make()
        reg2.revoke("agent-1")
        with self.assertRaises(BindingError):
            auth2.authorize(principal_id="principal-1", agent_id="agent-1",
                            operation="vote", now=NOW)

    def test_expiry_rejected(self):
        _, auth = make()
        with self.assertRaises(BindingError):
            auth.authorize(principal_id="principal-1", agent_id="agent-1",
                           operation="vote", now=NOW + 601)

    def test_rebind_to_other_principal_rejected(self):
        reg, _ = make()
        with self.assertRaises(BindingError):
            reg.bind("principal-2", "agent-1", {"vote"},
                     ttl_seconds=600, now=NOW)

    def test_host_only_operations_never_model_invocable(self):
        _, auth = make()
        for op in ("resolve_consensus", "ratify_decision", "register_agent"):
            with self.assertRaises(BindingError):
                auth.authorize(principal_id="principal-1", agent_id="agent-1",
                               operation=op, now=NOW)
        assert_model_allowlist({"propose", "vote"})
        with self.assertRaises(BindingError):
            assert_model_allowlist({"vote", "ratify_decision"})


class PendingBindingTests(unittest.TestCase):
    def test_one_shot_consume(self):
        p = PendingOperationBindings()
        p.reserve("op-1", "agent-1", now=NOW)
        p.consume("op-1", "agent-1", now=NOW)
        self.assertEqual(len(p), 0)
        with self.assertRaises(BindingError):
            p.consume("op-1", "agent-1", now=NOW)

    def test_collision_and_wrong_agent_rejected(self):
        p = PendingOperationBindings()
        p.reserve("op-1", "agent-1", now=NOW)
        with self.assertRaises(BindingError):
            p.reserve("op-1", "agent-2", now=NOW)
        with self.assertRaises(BindingError):
            p.consume("op-1", "agent-2", now=NOW)

    def test_ttl_and_capacity_bounds(self):
        p = PendingOperationBindings(max_entries=1, ttl_seconds=10)
        p.reserve("op-1", "agent-1", now=NOW)
        with self.assertRaises(BindingError):
            p.reserve("op-2", "agent-1", now=NOW)
        p.reserve("op-2", "agent-1", now=NOW + 11)  # op-1 expired, purged
        self.assertEqual(len(p), 1)

    def test_concurrent_same_operation_id_one_winner(self):
        p = PendingOperationBindings()
        wins = []

        def attempt(agent):
            try:
                p.reserve("op-x", agent, now=NOW)
                wins.append(agent)
            except BindingError:
                pass

        threads = [threading.Thread(target=attempt, args=(f"a{i}",))
                   for i in range(16)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(len(wins), 1)


if __name__ == "__main__":
    unittest.main()
