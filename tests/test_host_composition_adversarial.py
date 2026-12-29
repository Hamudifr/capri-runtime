"""Adversarial end-to-end evidence for #324 host composition.

Attacks run through the real connect()/invoke()/host_only() paths:
revoked-after-connect, suspended/revoked/expired binding after connect,
replay (same session, op-id reuse, concurrent), forged session/binding,
batch poisoning, and host-only bypass variants. Every attack must fail
closed with zero gateway executions and zero host-only writes.
"""
import threading
import unittest

from capri_runtime.host_composition import HostComposition, HostSession
from capri_runtime.principal_binding import (
    HOST_ONLY_OPERATIONS, BindingError, InvocationAuthorizer,
    PrincipalBindingRegistry,
)
from capri_runtime.tool_bridge import ToolCallRequest

NOW = 2_000.0


class Gateway:
    def __init__(self):
        self.executed = []

    def execute_batch(self, credential, requests, *, operation_id=None):
        self.executed.append(tuple(r.name for r in requests))
        return ("ok",)

    def available_tools(self, credential, *, operation_id=None):
        return ("vote",)


def make():
    reg = PrincipalBindingRegistry()
    reg.bind("principal-1", "agent-1", {"vote", "propose"},
             ttl_seconds=600, now=NOW)
    reg.bind("principal-1", "agent-2", {"vote"}, ttl_seconds=600, now=NOW)
    gw = Gateway()
    state = {"revoked": False}
    comp = HostComposition(
        gw, InvocationAuthorizer(reg),
        authenticate=lambda c: {"cred-1": "principal-1",
                                "host-cred": "host-1"}.get(c),
        host_principals={"host-1"},
        token_revoked=lambda c: state["revoked"])
    return reg, gw, comp, state


def req(name, cid="c1"):
    return ToolCallRequest(cid, name, {})


class AdversarialTests(unittest.TestCase):
    def connect(self, comp, op="op-1", agent="agent-1"):
        return comp.connect("cred-1", agent_id=agent,
                            operation_id=op, now=NOW)

    def test_token_revoked_after_connect_blocks_invoke_and_tools(self):
        _, gw, comp, state = make()
        s = self.connect(comp)
        state["revoked"] = True
        with self.assertRaises(BindingError):
            comp.invoke(s, "cred-1", [req("vote")], now=NOW + 1)
        with self.assertRaises(BindingError):
            comp.available_tools(s, "cred-1")
        self.assertEqual(gw.executed, [])

    def test_revocation_check_failure_fails_closed_at_invoke(self):
        reg, gw, _, _ = make()
        comp = HostComposition(
            gw, InvocationAuthorizer(reg),
            authenticate=lambda c: "principal-1",
            token_revoked=lambda c: (_ for _ in ()).throw(RuntimeError()))
        with self.assertRaises(BindingError):
            comp.connect("cred-1", agent_id="agent-1",
                         operation_id="op-1", now=NOW)
        self.assertEqual(gw.executed, [])

    def test_binding_revoked_or_expired_after_connect_blocks_invoke(self):
        reg, gw, comp, _ = make()
        s = self.connect(comp)
        reg.revoke("agent-1")
        with self.assertRaises(BindingError):
            comp.invoke(s, "cred-1", [req("vote")], now=NOW + 1)
        reg2, gw2, comp2, _ = make()
        s2 = self.connect(comp2)
        with self.assertRaises(BindingError):  # expiry boundary inclusive
            comp2.invoke(s2, "cred-1", [req("vote")], now=NOW + 600)
        self.assertEqual(gw.executed + gw2.executed, [])

    def test_replay_same_session_and_op_id_reuse_rejected(self):
        _, gw, comp, _ = make()
        s = self.connect(comp)
        comp.invoke(s, "cred-1", [req("vote")], now=NOW + 1)
        with self.assertRaises(BindingError):
            comp.invoke(s, "cred-1", [req("vote", "c2")], now=NOW + 2)
        with self.assertRaises(BindingError):  # consumed op id not reusable
            self.connect(comp, op="op-1")
        self.assertEqual(gw.executed, [("vote",)])

    def test_concurrent_replay_exactly_one_wins(self):
        _, gw, comp, _ = make()
        s = self.connect(comp)
        results = []

        def attempt():
            try:
                comp.invoke(s, "cred-1", [req("vote")], now=NOW + 1)
                results.append("ok")
            except BindingError:
                results.append("blocked")

        threads = [threading.Thread(target=attempt) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(results.count("ok"), 1)
        self.assertEqual(len(gw.executed), 1)

    def test_forged_session_cannot_steal_or_burn_pending_op(self):
        _, gw, comp, _ = make()
        s = self.connect(comp)
        forged = HostSession("principal-1", "agent-2", "op-1")
        with self.assertRaises(BindingError):
            comp.invoke(forged, "cred-1", [req("vote")], now=NOW + 1)
        # legitimate session still works: forged attempt did not burn op
        comp.invoke(s, "cred-1", [req("vote")], now=NOW + 2)
        self.assertEqual(gw.executed, [("vote",)])

    def test_forged_session_wrong_principal_and_credential_confusion(self):
        _, gw, comp, _ = make()
        self.connect(comp)
        for forged, cred in [
                (HostSession("host-1", "agent-1", "op-1"), "host-cred"),
                (HostSession("principal-1", "agent-1", "op-1"), "host-cred"),
                (HostSession("principal-1", "ghost", "op-1"), "cred-1")]:
            with self.assertRaises(BindingError):
                comp.invoke(forged, cred, [req("vote")], now=NOW + 1)
        self.assertEqual(gw.executed, [])

    def test_batch_poisoning_executes_nothing_and_preserves_op(self):
        _, gw, comp, _ = make()
        s = self.connect(comp)
        with self.assertRaises(BindingError):
            comp.invoke(s, "cred-1",
                        [req("vote"), req("ratify_decision", "c2")],
                        now=NOW + 1)
        self.assertEqual(gw.executed, [])
        # op not burned by the poisoned batch; clean retry succeeds once
        comp.invoke(s, "cred-1", [req("vote")], now=NOW + 2)
        self.assertEqual(gw.executed, [("vote",)])

    def test_host_only_bypass_variants_blocked(self):
        _, gw, comp, _ = make()
        writes = []
        for op in sorted(HOST_ONLY_OPERATIONS):
            for variant in (op, op.upper(), f" {op} ", f"{op}\n"):
                s = None
                try:
                    s = self.connect(comp, op=f"op-{variant!r}")
                except BindingError:
                    pass
                if s is not None:
                    with self.assertRaises(BindingError):
                        comp.invoke(s, "cred-1", [req(variant)], now=NOW)
                with self.assertRaises(BindingError):
                    comp.host_only(variant, "cred-1",
                                   lambda p: writes.append(variant))
        self.assertEqual(gw.executed, [])
        self.assertEqual(writes, [])

    def test_scope_escalation_via_rebind_by_other_principal_blocked(self):
        reg, gw, comp, _ = make()
        with self.assertRaises(BindingError):
            reg.bind("attacker", "agent-1", {"vote", "delete"},
                     ttl_seconds=600, now=NOW)
        s = self.connect(comp)
        with self.assertRaises(BindingError):
            comp.invoke(s, "cred-1", [req("delete")], now=NOW + 1)
        self.assertEqual(gw.executed, [])


if __name__ == "__main__":
    unittest.main()
