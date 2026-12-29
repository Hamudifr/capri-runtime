"""Tests for the unified Agent Network host.

Covers registration, transport, participation enforcement, the full
propose-challenge-review-revise-ratify workflow, and the adversarial
harness.
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from capri_runtime.agent_network_host import (
    AgentNetworkHost,
    AgentNetworkHostError,
    AgentNetworkHostValidationError,
    AgentTransportError,
    AdversarialHarness,
)
from capri_runtime.tools import HmacApprovalKeyRing, HostAuthorityResolver


class HostBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls._db = Path(cls._tmp.name) / "test_network.db"
        cls.key_ring = HmacApprovalKeyRing(
            {"k1": b"k" * 32}, active_key_id="k1",
        )
        cls._permissions = {
            "host-admin": (
                "forum:read:shared",
                "forum:read:self",
                "forum:admin:register",
                "forum:proposals:write",
                "forum:proposals:vote",
                "forum:proposals:supersede",
                "forum:moderate",
                "forum:system:consensus",
                "forum:work:write",
                "forum:skills:write",
                "host:agents:register",
                "host:decisions:ratify",
            ),
            # A principal that authenticates but lacks host action grants
            "guest": ("forum:read:shared",),
        }
        cls.authority = HostAuthorityResolver(
            lambda credential: {
                "host": "host-admin",
                "guest-cred": "guest",
            }.get(credential)
            if isinstance(credential, str)
            else ("host-admin" if hasattr(credential, "token") else None),
            lambda principal: cls._permissions.get(principal, ()),
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def setUp(self) -> None:
        self.db = Path(self._tmp.name) / f"test_{type(self).__name__}_{id(self)}.db"
        self.host = AgentNetworkHost(
            str(self.db),
            authority=self.authority,
            key_ring=self.key_ring,
        )

    def tearDown(self) -> None:
        if self.db.exists():
            self.db.unlink()


class RegistrationTests(HostBase):
    def _register(self, agent_id: str, **kwargs):
        kwargs.setdefault("host_credential", "host")
        return self.host.register_agent(agent_id, agent_id, **kwargs)

    def _register_bound(self, agent_id: str, **kwargs):
        """Register and bind the agent to the host principal."""
        self._register(agent_id, **kwargs)
        self.host.bind_principal(
            agent_id, "host-admin", "proposer", host_credential="host",
        )

    def test_register_agent_returns_caps_and_token(self) -> None:
        caps, token = self._register(
            "alice", capabilities=["proposal", "review"],
        )
        self.assertEqual(caps, ("proposal", "review"))
        self.assertEqual(token.agent_id, "alice")

    def test_registered_agent_is_active(self) -> None:
        self._register("alice")
        self.assertEqual(self.host.get_agent_state("alice"), "active")
        self.assertIn("alice", self.host.active_agents())

    def test_register_sets_initial_state(self) -> None:
        self._register("alice", initial_state="registered")
        self.assertEqual(self.host.get_agent_state("alice"), "registered")
        self.assertNotIn("alice", self.host.active_agents())

    def test_register_invalid_initial_state(self) -> None:
        with self.assertRaises(AgentNetworkHostValidationError):
            self._register("alice", initial_state="suspended")

    def test_register_rejects_invalid_host_credential(self) -> None:
        # Authentication must happen BEFORE the forum write — a failed
        # auth must not leave a partially registered agent.
        with self.assertRaises(AgentNetworkHostError):
            self.host.register_agent(
                "alice", "Alice", host_credential="bad-credential",
            )
        # No partial registration: alice should not exist in the forum
        from capri_runtime.agent_forum import ForumNotFoundError
        with self.assertRaises(ForumNotFoundError):
            self.host.forum.get_agent("alice")

    def test_ratify_rejects_invalid_host_credential(self) -> None:
        # Register, propose, and try to ratify with a bad credential
        caps, token = self.host.register_agent(
            "alice", "Alice", host_credential="host",
        )
        self.host.bind_principal(
            "alice", "host-admin", "proposer", host_credential="host",
        )
        inv = self.host.connect_agent(token, operation_id="op-alice-0")
        proposal = self.host.propose(inv, "Idea", {"x": 1})
        with self.assertRaises(AgentNetworkHostError):
            self.host.ratify(
                proposal.proposal_id, host_credential="bad-credential",
            )


class TransportTests(HostBase):
    def _register(self, agent_id: str, **kwargs):
        kwargs.setdefault("host_credential", "host")
        caps, token = self.host.register_agent(agent_id, agent_id, **kwargs)
        self.host.bind_principal(
            agent_id, "host-admin", "proposer", host_credential="host",
        )
        return caps, token

    def _connect(self, agent_id: str = "alice"):
        caps, token = self._register(agent_id)
        return self.host.connect_agent(token, operation_id=f"op-{agent_id}-0")

    def test_connect_returns_bound_invocation(self) -> None:
        invocation = self._connect()
        self.assertEqual(invocation.agent_id, "alice")

    def test_connect_blocks_suspended_agent(self) -> None:
        self._register("alice")
        # suspend alice
        self.host.registry.set_state("alice", "suspended", credential="host")
        # a fresh token should fail because alice is suspended
        new_token = self.host.verifier.issue("alice")
        with self.assertRaises(AgentTransportError):
            self.host.connect_agent(new_token, operation_id="op-alice-1")

    def test_connect_blocks_deactivated_agent(self) -> None:
        self._register("alice")
        self.host.registry.set_state("alice", "deactivated", credential="host")
        token = self.host.verifier.issue("alice")
        with self.assertRaises(AgentTransportError):
            self.host.connect_agent(token, operation_id="op-alice-0")

    def test_connect_requires_principal_binding(self) -> None:
        # Register without binding — connection must be rejected
        caps, token = self.host.register_agent(
            "alice", "Alice", host_credential="host",
        )
        with self.assertRaises(AgentTransportError) as cm:
            self.host.connect_agent(token, operation_id="op-alice-0")
        self.assertIn("no active principal binding", str(cm.exception))

    def test_connect_blocks_revoked_token(self) -> None:
        # A revoked token must not establish a connection even though
        # its signature is still valid.
        caps, token = self._register("alice")
        self.host.network.revoke_verification(token)
        with self.assertRaises(AgentTransportError) as cm:
            self.host.connect_agent(token, operation_id="op-alice-revoked")
        self.assertIn("revoked", str(cm.exception))

    def test_failed_connection_permanently_consumes_operation_id(self) -> None:
        # A failed connection attempt must permanently consume its
        # operation ID so it cannot be replayed.
        caps, token = self._register("alice")
        # Suspend alice so connect_agent fails after the operation ID
        # is reserved.
        self.host.registry.set_state("alice", "suspended", credential="host")
        with self.assertRaises(AgentTransportError):
            self.host.connect_agent(token, operation_id="op-alice-fail")
        # Re-activate and retry with the SAME operation ID — must be
        # rejected as already consumed.
        self.host.registry.set_state("alice", "active", credential="host")
        with self.assertRaises(AgentTransportError) as cm:
            self.host.connect_agent(token, operation_id="op-alice-fail")
        self.assertIn("consumed", str(cm.exception))

    def test_connect_blocks_unbound_after_unbind(self) -> None:
        self._register("alice")
        self.host.registry.unbind_principal(
            "alice", "host-admin", credential="host",
        )
        token = self.host.verifier.issue("alice")
        with self.assertRaises(AgentTransportError):
            self.host.connect_agent(token, operation_id="op-alice-0")

    def test_operation_id_is_one_shot(self) -> None:
        caps, token = self._register("alice")
        self.host.connect_agent(token, operation_id="op-one-shot")
        # Reuse the same operation ID — must be rejected
        with self.assertRaises(AgentTransportError) as cm:
            self.host.connect_agent(token, operation_id="op-one-shot")
        self.assertIn("consumed", str(cm.exception))

    def test_connect_invalid_token(self) -> None:
        with self.assertRaises(AgentTransportError):
            self.host.connect_agent("not-a-token", operation_id="op-x")

    def test_consumed_operations_are_bounded(self) -> None:
        # The consumed-operation set must not grow unbounded: oldest
        # entries are evicted once the cap is reached.
        self.host._max_tracked_operations = 5
        for i in range(10):
            self.host._consume_operation_id(f"op-{i}")
        self.assertLessEqual(
            len(self.host._consumed_operations), 5,
        )
        # The oldest entries (op-0..op-4) are evicted; the newest remain
        self.assertNotIn("op-0", self.host._consumed_operations)
        self.assertIn("op-9", self.host._consumed_operations)


class ParticipationTests(HostBase):
    def _invocation(self, agent_id: str = "alice"):
        caps, token = self.host.register_agent(
            agent_id, agent_id, host_credential="host",
        )
        self.host.bind_principal(
            agent_id, "host-admin", "proposer", host_credential="host",
        )
        inv = self.host.connect_agent(token, operation_id=f"op-{agent_id}-0")
        return inv

    def test_propose_requires_active(self) -> None:
        inv = self._invocation()
        self.host.registry.set_state("alice", "suspended", credential="host")
        with self.assertRaises(Exception):
            self.host.propose(inv, "Idea", {"x": 1})

    def test_vote_requires_active(self) -> None:
        inv = self._invocation()
        p = self.host.propose(inv, "Idea", {"x": 1})
        self.host.registry.set_state("alice", "suspended", credential="host")
        with self.assertRaises(Exception):
            self.host.vote(inv, p.proposal_id, "agree")

    def test_challenge_requires_active(self) -> None:
        inv = self._invocation()
        p = self.host.propose(inv, "Idea", {"x": 1})
        self.host.registry.set_state("alice", "suspended", credential="host")
        with self.assertRaises(Exception):
            self.host.challenge(inv, p.proposal_id, objections={"issue": "x"})


class AuthorizationTests(HostBase):
    """Action-level authorization for host-only operations.

    A principal that authenticates but lacks the action-level grant must
    be rejected — authentication alone is not sufficient for register
    or ratify.
    """

    def test_register_requires_register_permission(self) -> None:
        # guest-cred authenticates (maps to "guest") but lacks
        # host:agents:register — registration must be rejected and no
        # partial agent left behind.
        from capri_runtime.agent_forum import ForumNotFoundError
        with self.assertRaises(AgentNetworkHostError):
            self.host.register_agent(
                "alice", "Alice", host_credential="guest-cred",
            )
        with self.assertRaises(ForumNotFoundError):
            self.host.forum.get_agent("alice")

    def test_ratify_requires_ratify_permission(self) -> None:
        # Register and propose with the admin credential, then attempt
        # ratification with guest-cred (authenticated, no ratify grant).
        caps, token = self.host.register_agent(
            "alice", "Alice", host_credential="host",
        )
        self.host.bind_principal(
            "alice", "host-admin", "proposer", host_credential="host",
        )
        inv = self.host.connect_agent(token, operation_id="op-alice-0")
        proposal = self.host.propose(inv, "Idea", {"x": 1})
        with self.assertRaises(AgentNetworkHostError):
            self.host.ratify(
                proposal.proposal_id, host_credential="guest-cred",
            )

    def test_network_validates_credential_directly(self) -> None:
        # The underlying network method validates the credential itself,
        # not only the host wrapper. A call with a bad credential must
        # raise from the network layer.
        self.host.register_agent("alice", "Alice", host_credential="host")
        from capri_runtime.agent_network import HostAuthorityError
        with self.assertRaises(HostAuthorityError):
            self.host.network.issue_verification(
                "alice", host_credential="bad-credential",
            )


class WorkflowTests(HostBase):
    def test_full_lifecycle(self) -> None:
        # Register two agents
        caps1, token1 = self.host.register_agent(
            "alice", "Alice", capabilities=["proposal", "review"],
            host_credential="host",
        )
        caps2, token2 = self.host.register_agent(
            "bob", "Bob", capabilities=["proposal", "review"],
            host_credential="host",
        )
        # Bind principals so both agents can connect
        self.host.bind_principal(
            "alice", "host-admin", "proposer", host_credential="host",
        )
        self.host.bind_principal(
            "bob", "host-admin", "reviewer", host_credential="host",
        )
        inv1 = self.host.connect_agent(token1, operation_id="op-alice-0")
        inv2 = self.host.connect_agent(token2, operation_id="op-bob-0")

        # Alice proposes
        proposal = self.host.propose(inv1, "A Shared Idea", {"plan": "value"})

        # Bob challenges
        challenge = self.host.challenge(
            inv2, proposal.proposal_id,
            objections={"issue": "too vague"},
        )
        self.assertIn("issue", challenge.objections)

        # Alice records work
        work = self.host.record_work(inv1, "Elaborated on the idea")

        # Bob reviews
        review = self.host.review(
            inv2, work.entry_id,
            verdict="approve", findings={"quality": "good"},
        )
        self.assertEqual(review.verdict, "approve")

        # Alice revises
        revised, changes = self.host.revise(
            inv1, proposal.proposal_id,
            change_summary="addressed the challenge",
            body={"plan": "detailed value"},
        )
        self.assertEqual(changes.version, 2)
        self.assertEqual(revised.version, 2)

        # Alice votes
        proposal, vote = self.host.vote(
            inv1, proposal.proposal_id, "agree", rationale="solid",
        )
        self.assertEqual(vote.decision, "agree")

        # Resolve consensus and ratify
        proposal = self.host.resolve_consensus(inv1, proposal.proposal_id)
        decision = self.host.ratify(
            proposal.proposal_id,
            host_credential="host",
            evidence_references=("ref-1", "ref-2"),
        )
        self.assertTrue(self.host.network.verify_decision_signature(decision))
        self.assertEqual(decision.evidence_references, ("ref-1", "ref-2"))

    def test_bind_principal_through_host(self) -> None:
        self.host.register_agent("alice", "Alice", host_credential="host")
        binding = self.host.bind_principal(
            "alice", "host-admin", "proposer", host_credential="host",
        )
        self.assertEqual(binding.role, "proposer")

    def test_integrity_check(self) -> None:
        self.host.register_agent("alice", "Alice", host_credential="host")
        self.assertEqual(self.host.integrity_check(), "ok")


class AdversarialTests(HostBase):
    def test_adversarial_round(self) -> None:
        harness = AdversarialHarness(self.host)
        result = harness.run_round()
        self.assertTrue(result.all_guarantees_held)
        self.assertEqual(result.proposal_count, 3)
        self.assertEqual(result.decision_count, 3)
        self.assertGreater(result.challenge_count, 0)
        self.assertGreater(result.revision_count, 0)

    def test_adversarial_suspended_agent_blocked(self) -> None:
        harness = AdversarialHarness(self.host)
        result = harness.run_round()
        # the harness itself tests this; verify it's in notes
        self.assertTrue(
            any("blocked" in n for n in result.notes),
        )


if __name__ == "__main__":
    unittest.main()
