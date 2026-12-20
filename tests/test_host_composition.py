"""Host composition wiring tests (#324 findings 1-6, main-line equivalent)."""
import unittest

from capri_runtime.host_composition import HostComposition
from capri_runtime.principal_binding import (
    BindingError, InvocationAuthorizer, PrincipalBindingRegistry,
)
from capri_runtime.tool_bridge import ToolCallRequest

NOW = 2_000.0


class FakeGateway:
    def __init__(self):
        self.executed = []
    def execute_batch(self, credential, requests, *, operation_id=None):
        self.executed.append((credential, tuple(r.name for r in requests),
                              operation_id))
        return ("ok",)
    def available_tools(self, credential, *, operation_id=None):
        return ("tool-a",)


def make(revoked=False):
    reg = PrincipalBindingRegistry()
    reg.bind("principal-1", "agent-1", {"vote", "propose"},
             ttl_seconds=600, now=NOW)
    gw = FakeGateway()
    comp = HostComposition(
        gw, InvocationAuthorizer(reg),
        authenticate=lambda c: {"cred-1": "principal-1",
                                "host-cred": "host-1"}.get(c),
        host_principals={"host-1"},
        token_revoked=lambda c: revoked)
    return reg, gw, comp


class CompositionTests(unittest.TestCase):
    def test_connect_then_invoke_consumes_operation_once(self):
        _, gw, comp = make()
        s = comp.connect("cred-1", agent_id="agent-1",
                         operation_id="op-1", now=NOW)
        out = comp.invoke(s, "cred-1",
                          [ToolCallRequest("c1", "vote", {})], now=NOW + 1)
        self.assertEqual(out, ("ok",))
        self.assertEqual(gw.executed[0][1], ("vote",))
        with self.assertRaises(BindingError):  # replay: op consumed
            comp.invoke(s, "cred-1",
                        [ToolCallRequest("c2", "vote", {})], now=NOW + 2)

    def test_bad_credential_no_side_effect(self):
        _, gw, comp = make()
        with self.assertRaises(BindingError):
            comp.connect("bad", agent_id="agent-1",
                         operation_id="op-1", now=NOW)
        self.assertEqual(gw.executed, [])
        # pending op was not reserved: a good connect reuses the id
        comp.connect("cred-1", agent_id="agent-1",
                     operation_id="op-1", now=NOW)

    def test_revoked_token_cannot_connect(self):
        _, _, comp = make(revoked=True)
        with self.assertRaises(BindingError):
            comp.connect("cred-1", agent_id="agent-1",
                         operation_id="op-1", now=NOW)

    def test_unbound_or_wrong_principal_cannot_connect(self):
        _, _, comp = make()
        with self.assertRaises(BindingError):
            comp.connect("cred-1", agent_id="ghost",
                         operation_id="op-1", now=NOW)
        with self.assertRaises(BindingError):
            comp.connect("host-cred", agent_id="agent-1",
                         operation_id="op-2", now=NOW)

    def test_suspension_after_connect_blocks_invoke_live(self):
        reg, gw, comp = make()
        s = comp.connect("cred-1", agent_id="agent-1",
                         operation_id="op-1", now=NOW)
        reg.suspend("agent-1")
        with self.assertRaises(BindingError):
            comp.invoke(s, "cred-1",
                        [ToolCallRequest("c1", "vote", {})], now=NOW + 1)
        self.assertEqual(gw.executed, [])

    def test_out_of_scope_and_host_only_operations_blocked(self):
        _, gw, comp = make()
        s = comp.connect("cred-1", agent_id="agent-1",
                         operation_id="op-1", now=NOW)
        with self.assertRaises(BindingError):
            comp.invoke(s, "cred-1",
                        [ToolCallRequest("c1", "delete", {})], now=NOW)
        s2 = comp.connect("cred-1", agent_id="agent-1",
                          operation_id="op-2", now=NOW)
        with self.assertRaises(BindingError):
            comp.invoke(s2, "cred-1",
                        [ToolCallRequest("c2", "ratify_decision", {})],
                        now=NOW)
        self.assertEqual(gw.executed, [])

    def test_host_only_requires_verified_host_before_write(self):
        _, _, comp = make()
        writes = []
        for op in ("register_agent", "issue_token", "ratify_decision"):
            with self.assertRaises(BindingError):
                comp.host_only(op, "cred-1",
                               lambda p: writes.append(op))
            with self.assertRaises(BindingError):
                comp.host_only(op, "bad", lambda p: writes.append(op))
        self.assertEqual(writes, [])
        result = comp.host_only("ratify_decision", "host-cred",
                                lambda p: f"ratified-by-{p}")
        self.assertEqual(result, "ratified-by-host-1")

    def test_operation_collision_rejected(self):
        _, _, comp = make()
        comp.connect("cred-1", agent_id="agent-1",
                     operation_id="op-1", now=NOW)
        with self.assertRaises(BindingError):
            comp.connect("cred-1", agent_id="agent-1",
                         operation_id="op-1", now=NOW)


if __name__ == "__main__":
    unittest.main()


class AvailableToolsTests(unittest.TestCase):
    """available_tools: owner check, scope/host-only filter, injectable now."""

    def _comp(self, tools, scopes=("vote", "propose")):
        reg = PrincipalBindingRegistry()
        reg.bind("principal-1", "agent-1", set(scopes),
                 ttl_seconds=600, now=NOW)
        gw = FakeGateway()
        gw.available_tools = lambda credential, *, operation_id=None: tools
        comp = HostComposition(
            gw, InvocationAuthorizer(reg),
            authenticate=lambda c: {"cred-1": "principal-1",
                                    "cred-2": "principal-2"}.get(c),
            token_revoked=lambda c: False)
        session = comp.connect("cred-1", agent_id="agent-1",
                               operation_id="op-tools", now=NOW)
        return reg, comp, session

    def test_rebound_agent_old_session_cannot_list_tools(self):
        reg, comp, session = self._comp(("vote",))
        reg.revoke("agent-1")
        reg.bind("principal-2", "agent-1", {"vote"},
                 ttl_seconds=600, now=NOW + 1)
        with self.assertRaises(BindingError):
            comp.available_tools(session, "cred-1", now=NOW + 2)

    def test_scope_and_host_only_filtered_even_if_scoped(self):
        _, comp, session = self._comp(
            ("vote", "delete", "ratify_decision"),
            scopes=("vote", "ratify_decision"))
        self.assertEqual(
            comp.available_tools(session, "cred-1", now=NOW + 1),
            ("vote",))

    def test_injectable_now_expiry_boundary(self):
        _, comp, session = self._comp(("vote",))
        self.assertEqual(
            comp.available_tools(session, "cred-1", now=NOW + 599),
            ("vote",))
        with self.assertRaises(BindingError):
            comp.available_tools(session, "cred-1", now=NOW + 600)

    def test_canonical_host_only_and_malformed_entries_dropped(self):
        class Tool:
            def __init__(self, name):
                self.name = name
        vote = Tool("vote")
        _, comp, session = self._comp(
            (vote, Tool(" Ratify_Decision "), Tool(None), 42, ""))
        self.assertEqual(
            comp.available_tools(session, "cred-1", now=NOW + 1),
            (vote,))
