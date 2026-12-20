"""#342 hunk: per-call host operation-context factory (provenance).

Provenance-enabled execution requires a host-only factory issuing a
fresh, operation-bound context per call; all contexts are preflighted
before the first handler runs.
"""
import unittest

from capri_runtime.tool_bridge import (
    ToolBridgeValidationError, ToolCallRequest, ToolExecutionBridge,
)
from capri_runtime.tools import (
    ExecutionContext, InMemoryAuditSink, ToolExecutor, ToolRegistry,
    ToolSpec,
)

SCHEMA = {"type": "object", "properties": {"q": {"type": "string"}},
          "required": ["q"], "additionalProperties": False}


def make(verifier=False):
    calls = []
    reg = ToolRegistry()
    reg.register(ToolSpec("search", "tools:search", SCHEMA),
                 lambda a: calls.append(a) or {"ok": 1})
    executor = ToolExecutor(reg, InMemoryAuditSink())
    if verifier:
        executor._provenance_verifier = object()  # presence gate only
    return calls, ToolExecutionBridge(executor)


CTX = ExecutionContext("host-user", frozenset({"tools:search"}))
REQS = [ToolCallRequest("c1", "search", {"q": "a"}),
        ToolCallRequest("c2", "search", {"q": "b"})]


class OperationContextTests(unittest.TestCase):
    def test_provenance_without_factory_rejected_before_handler(self):
        calls, bridge = make(verifier=True)
        with self.assertRaises(ToolBridgeValidationError):
            bridge.execute_batch(REQS, CTX)
        self.assertEqual(calls, [])

    def test_factory_gets_fresh_unique_operation_ids(self):
        calls, bridge = make()
        seen = []

        def factory(op_id):
            seen.append(op_id)
            return ExecutionContext("host-user",
                                    frozenset({"tools:search"}),
                                    operation_id=op_id)

        out = bridge.execute_batch(REQS, CTX,
                                   operation_context_factory=factory)
        self.assertEqual([o.status for o in out],
                         ["succeeded", "succeeded"])
        self.assertEqual(len(set(seen)), 2)
        self.assertEqual(len(calls), 2)

    def test_factory_authority_escalation_preflighted(self):
        bad_factories = [
            lambda op: ExecutionContext("attacker",
                                        frozenset({"tools:search"}),
                                        operation_id=op),
            lambda op: ExecutionContext(
                "host-user", frozenset({"tools:search", "tools:delete"}),
                operation_id=op),
            lambda op: ExecutionContext("host-user",
                                        frozenset({"tools:search"}),
                                        operation_id="wrong"),
            lambda op: (_ for _ in ()).throw(RuntimeError("host down")),
        ]
        for factory in bad_factories:
            calls, bridge = make()
            with self.assertRaises(ToolBridgeValidationError):
                bridge.execute_batch(REQS, CTX,
                                     operation_context_factory=factory)
            self.assertEqual(calls, [])

    def test_provenance_factory_must_supply_seal(self):
        calls, bridge = make(verifier=True)
        with self.assertRaises(ToolBridgeValidationError):
            bridge.execute_batch(
                REQS, CTX,
                operation_context_factory=lambda op: ExecutionContext(
                    "host-user", frozenset({"tools:search"}),
                    operation_id=op))
        self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main()
