import os
import tempfile
import unittest

from capri_runtime import (
    AssistantTurn, HostAuthorityResolver, InMemoryAuditSink, SQLiteSessionStore,
    ToolExecutionBridge, ToolExecutor, ToolOrchestrator, ToolRegistry,
)
from capri_runtime.host_runtime import CapriHostRuntime, HostRuntimeError


class Adapter:
    def complete_with_tools(self, session_id, history, tools):
        return AssistantTurn(content="ok")


class HostSecurityModeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        if os.name == "posix":
            os.chmod(self.temp.name, 0o700)
        self.store = SQLiteSessionStore(
            os.path.join(self.temp.name, "sessions.sqlite3"), max_output_chars=131_072)
        bridge = ToolExecutionBridge(ToolExecutor(ToolRegistry(), InMemoryAuditSink()))
        self.orchestrator = ToolOrchestrator(Adapter(), bridge)
        self.authority = HostAuthorityResolver(
            authenticate=lambda credential: {"alice-token": "alice"}.get(credential),
            permissions_for=lambda principal_id: ())

    def tearDown(self):
        self.temp.cleanup()

    def test_required_is_default_and_fails_closed_without_provenance(self):
        with self.assertRaisesRegex(HostRuntimeError, "secure host runtime requires"):
            CapriHostRuntime(self.authority, self.store, self.orchestrator)

    def test_compatibility_is_explicit_opt_out(self):
        host = CapriHostRuntime(self.authority, self.store, self.orchestrator,
                                security_mode="compatibility")
        self.assertEqual(host.security_mode, "compatibility")

    def test_invalid_security_mode_rejected(self):
        for bad in ("off", "", None, 1, True):
            with self.assertRaises(HostRuntimeError):
                CapriHostRuntime(self.authority, self.store, self.orchestrator,
                                 security_mode=bad)


if __name__ == "__main__":
    unittest.main()
