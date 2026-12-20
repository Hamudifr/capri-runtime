from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from capri_runtime.repo_atlas import ROUTES, build_atlas, context_packet, main, render_markdown, verify_atlas


def make_repo(root: Path) -> None:
    (root / "capri_runtime").mkdir(parents=True)
    (root / "tests").mkdir()
    (root / "docs").mkdir()
    (root / "capri_runtime" / "trust_boundary.py").write_text("x = 1\n" * 100)
    (root / "capri_runtime" / "tools.py").write_text("y = 2\n" * 100)
    (root / "capri_runtime" / "instruction_override_guard.py").write_text("z = 3\n" * 50)
    (root / "capri_runtime" / "eval_harness.py").write_text("e = 4\n" * 100)
    (root / "tests" / "test_instruction_override_guard.py").write_text("t = 5\n" * 20)
    (root / "tests" / "test_provenance_lifecycle.py").write_text("t = 6\n" * 20)
    (root / "AGENTS.md").write_text("# rules\n" * 50)
    for i in range(30):
        (root / "docs" / f"DOC{i}.md").write_text("filler " * 500)
    for route in ROUTES.values():
        for rel in route["files"]:
            target = root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                target.write_text("route filler\n" * 20)


class RepoAtlasTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        make_repo(self.root)
        self.atlas = build_atlas(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def test_deterministic(self):
        again = build_atlas(self.root)
        self.assertEqual(json.dumps(self.atlas, sort_keys=True),
                         json.dumps(again, sort_keys=True))

    def test_subsystems_gates_routes(self):
        self.assertIn("trust", self.atlas["subsystems"])
        self.assertTrue(any("#324" in g for g in self.atlas["subsystems"]["trust"]["gates"]))
        self.assertIn("capri_runtime/trust_boundary.py",
                      self.atlas["routes"]["trust-security"]["files"])

    def test_packet_ranks_and_saves(self):
        packet = context_packet(self.atlas, "trust provenance guard 324", budget=2000)
        paths = [f["path"] for f in packet["files"]]
        self.assertIn("capri_runtime/trust_boundary.py", paths)
        self.assertLessEqual(packet["packet_tokens_est"], 2000)
        self.assertGreater(packet["savings_ratio"], 0.8)
        self.assertTrue(all(f["why"] for f in packet["files"]))

    def test_build_artifacts_never_scanned(self):
        # CI pip-installs before tests: build/lib copies must not duplicate
        # source modules in the atlas or packet routing.
        dup = self.root / "build" / "lib" / "capri_runtime"
        dup.mkdir(parents=True)
        (dup / "trust_boundary.py").write_text("x = 1\n" * 100)
        egg = self.root / "capri.egg-info"
        egg.mkdir()
        (egg / "SOURCES.txt").write_text("capri_runtime/trust_boundary.py\n")
        atlas = build_atlas(self.root)
        paths = [f["path"] for f in atlas["files"]]
        self.assertFalse(any(p.startswith("build/") or ".egg-info" in p for p in paths))
        packet = context_packet(atlas, "trust boundary", budget=2000)
        self.assertIn("capri_runtime/trust_boundary.py",
                      [f["path"] for f in packet["files"]])

    def test_packet_includes_lessons(self):
        packet = context_packet(self.atlas, "waiver honesty eval", budget=4000)
        self.assertTrue(any("waiver" in l["id"] for l in packet["lessons"]))

    def test_markdown_and_cli_verify(self):
        md = render_markdown(self.atlas)
        self.assertIn("60-second AI start", md)
        self.assertIn("Lessons -> eval loop", md)
        out_md = self.root / "AI_ATLAS.md"
        self.assertEqual(main(["generate", "--root", str(self.root),
                               "--out-md", str(out_md)]), 0)
        verify_args = ["verify", "--root", str(self.root), "--md", str(out_md)]
        self.assertEqual(main(verify_args), 0)
        (self.root / "capri_runtime" / "tools.py").write_text("changed\n" * 200)
        self.assertEqual(main(verify_args), 1)

    def test_oversized_file_truncated_charged_within_budget(self):
        packet = context_packet(self.atlas, "trust provenance guard 324", budget=10)
        self.assertLessEqual(packet["packet_tokens_est"], 10)
        self.assertTrue(packet["files"])
        self.assertTrue(all(f["truncated"] for f in packet["files"]))
        self.assertTrue(all(f["tokens_est"] <= 10 for f in packet["files"]))

    def test_budget_fair_share_no_single_file_eats_packet(self):
        # One oversized route file must not hide the other route files.
        packet = context_packet(self.atlas, "memory notion ledger snapshot",
                                budget=300)
        paths = [f["path"] for f in packet["files"]]
        self.assertLessEqual(packet["packet_tokens_est"], 300)
        self.assertGreaterEqual(len(paths), 2)
        self.assertIn("capri_runtime/notion_memory.py", paths)

    def test_route_synonyms_and_short_keywords(self):
        for query, expected in [
                ("recall retrieval claim heartbeat", "capri_runtime/memory.py"),
                ("execution chronology ledger registry",
                 "capri_runtime/notion_memory.py"),
                ("superposition interference decoherence",
                 "capri_runtime/quantum_control.py"),
                ("abstention amplitude entanglement dependency",
                 "capri_runtime/quantum_control.py"),
                ("worker lease claim heartbeat expiry",
                 "capri_runtime/worker_registry.py"),
                ("idempotent task lease fencing token",
                 "capri_runtime/worker_registry.py"),
                ("actions checks codeql squash pull", "AGENTS.md"),
                ("ci pr", "AGENTS.md")]:
            packet = context_packet(self.atlas, query, budget=4000)
            self.assertIn(expected, [f["path"] for f in packet["files"]], query)
        # Short keywords must not substring-hit unrelated routes.
        packet = context_packet(self.atlas, "ci pr", budget=4000)
        trust = [f for f in packet["files"]
                 if f["path"] == "capri_runtime/trust_boundary.py"]
        self.assertTrue(all(f["score"] < 10 for f in trust))

    def test_overlapping_routes_credit_keyword_once_per_file(self):
        # memory-notion and notion-ledger share registry/heartbeat/claim;
        # double-counting inflated shared files to 60 and hid exact
        # filename matches under the relevance cutoff (held-out audit
        # 2026-12-20, worker-lease query).
        packet = context_packet(self.atlas, "registry heartbeat claim", budget=8000)
        memory = [f for f in packet["files"]
                  if f["path"] == "capri_runtime/memory.py"]
        self.assertTrue(memory)
        self.assertEqual(memory[0]["score"], 30)

    def test_paraphrase_and_german_synonym_expansion(self):
        # Routes fired only on their own vocabulary: fresh German/
        # paraphrase held-out recall was 0.091 before SYNONYMS expansion.
        for query, expected in [
                ("kosten sparen beim modell lauf", "capri_runtime/budgets.py"),
                ("gedaechtnis wiederfinden entschieden",
                 "capri_runtime/memory.py"),
                ("sicherheit einschleusung abwehren",
                 "capri_runtime/instruction_override_guard.py"),
                ("how much did that run cost", "capri_runtime/budgets.py"),
                ("stop prompt attacks hijacking",
                 "capri_runtime/instruction_override_guard.py"),
                ("zweig zusammenfuehren pruefung", "AGENTS.md")]:
            packet = context_packet(self.atlas, query, budget=8000)
            self.assertIn(expected, [f["path"] for f in packet["files"]], query)
        # Unmapped queries still abstain; expansion invents no match.
        packet = context_packet(self.atlas, "wetter morgen regen", budget=8000)
        self.assertEqual(packet["status"], "no_match")
        self.assertEqual(packet["files"], [])

    def test_no_match_savings_is_null(self):
        packet = context_packet(self.atlas, "zzqqxxyy nonexistentwidget", budget=8000)
        self.assertEqual(packet["status"], "no_match")
        self.assertEqual(packet["files"], [])
        self.assertIsNone(packet["savings_ratio"])

    def test_verify_fails_on_missing_route_file_and_md_drift(self):
        out_md = self.root / "AI_ATLAS.md"
        self.assertEqual(main(["generate", "--root", str(self.root),
                               "--out-md", str(out_md)]), 0)
        self.assertEqual(verify_atlas(self.root, out_md), [])
        out_md.write_text(out_md.read_text() + "\ndrift\n")
        self.assertTrue(any("AI_ATLAS.md" in e
                            for e in verify_atlas(self.root, out_md)))
        (self.root / "capri_runtime" / "trust_boundary.py").unlink()
        errors = verify_atlas(self.root, out_md)
        self.assertTrue(any("missing route file" in e for e in errors), errors)


if __name__ == "__main__":
    unittest.main()
