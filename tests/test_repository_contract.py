from pathlib import Path
import unittest

import os
ROOT = Path(__file__).resolve().parents[1]
KNOWLEDGE = Path(os.environ["CAPRI_KNOWLEDGE_ROOT"]) if os.environ.get("CAPRI_KNOWLEDGE_ROOT") else None


class RepositoryContractTests(unittest.TestCase):
    def _runtime(self):
        if KNOWLEDGE is None:
            self.skipTest("knowledge root not provided; proof runs in Capri knowledge.yml")
        return KNOWLEDGE / "docs/RUNTIME.md"

    def test_required_recovery_documents_exist(self):
        for relative in (
            "README.md",
            "docs/README.md",
            "capri_core/ledger.py",
            "capri_runtime/runtime.py",
        ):
            with self.subTest(path=relative):
                self.assertTrue((ROOT / relative).is_file())

    def test_continuity_evaluation_is_ordinary_project_work(self):
        text = self._runtime().read_text(encoding="utf-8")
        self.assertIn("Continuity and capability evaluation", text)
        self.assertIn("ordinary project materials", text)
        self.assertIn("optional and never a general prerequisite", text)

    def test_independence_is_not_self_scoring(self):
        text = self._runtime().read_text(encoding="utf-8")
        self.assertIn("Independent requires a genuinely separate reviewer", text)
        self.assertIn("Self-Scored does not equal Independently Reviewed", text)

    def test_recovery_plan_does_not_claim_completion(self):
        text = self._runtime().read_text(encoding="utf-8")
        self.assertIn("release gate not met", text.lower())
        self.assertIn("not a claim of AGI or public/multi-tenant production readiness", text)

    def test_runtime_tool_boundary_is_documented_without_provider_claims(self):
        text = self._runtime().read_text(encoding="utf-8")
        self.assertIn("concrete model provider", text)
        self.assertIn("not connected to a model provider", text)
        self.assertIn("not a sandbox", text)
        self.assertIn("process-local", text)

    def test_local_secrets_and_runtime_data_are_ignored(self):
        text = (ROOT / ".gitignore").read_text(encoding="utf-8")
        for pattern in (".env", ".venv/", "data/", "*.jsonl", "*.sqlite3", "__pycache__/"):
            with self.subTest(pattern=pattern):
                self.assertIn(pattern, text)

    def test_runtime_documents_use_current_names(self):
        self.assertTrue(self._runtime().is_file())
        self.assertTrue((KNOWLEDGE / "skills" / "SPEC.md").is_file())


if __name__ == "__main__":
    unittest.main()
