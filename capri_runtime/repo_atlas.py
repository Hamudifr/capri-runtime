"""Repo Atlas: deterministic map + budget-capped context packets for AI agents.

Problem: an AI dropped into this repo reads whole trees/pages to find the
few files a task needs, burning tokens and still missing gates.
Invention: a generated, machine-readable atlas (subsystems, entry points,
tests, docs, gates, per-file token cost, task->files routes, lessons with
eval links) plus a context-packet CLI that, given a task, returns the
minimal ranked file list with reasons under a token budget.

Deterministic: same tree -> same atlas bytes (sorted, no timestamps).
Stdlib only. Token costs are chars/4 estimates, never provider actuals.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

# Build artifacts are copies of source (CI runs pip install before tests);
# scanning them duplicates every module and poisons packet routing.
SKIP_DIRS = {".git", "__pycache__", "node_modules", ".venv", "build", "dist"}
BINARY_EXT = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".pdf",
              ".zip", ".gz", ".woff", ".woff2", ".mp3", ".mp4", ".blend",
              ".pyc", ".so", ".dll", ".dylib", ".bin", ".db", ".sqlite"}
MAX_FILE_BYTES = 2_000_000

# path prefix -> (subsystem, gate note)
SUBSYSTEMS: list[tuple[str, str, str]] = [
    ("capri_runtime/trust_boundary", "trust", "issue #324 gate; PyNaCl optional, fail-closed"),
    ("capri_runtime/instruction_override_guard", "trust", "fail-closed pattern layer"),
    ("capri_runtime/tools", "trust", "host composition explicit; guard+verifier before handler"),
    ("capri_runtime/eval_", "eval", "unavailable actuals stay unavailable"),
    ("capri_runtime/memory", "memory", "preservation-first; invalidate, never delete"),
    ("capri_runtime/notion", "memory", "additive dated updates only"),
    ("capri_runtime/knowledge", "memory", "provenance required"),
    ("capri_runtime/research", "research", "primary sources; evidence vs inference"),
    ("capri_runtime/agent_forum", "coordination", "claims coordinate, never authorize"),
    ("capri_runtime/worker", "coordination", "leases/idempotency"),
    ("capri_runtime/dispatch", "coordination", "bounded orchestration"),
    ("capri_runtime/budgets", "token-economy", "fail-closed when set"),
    ("capri_runtime/token_estimate", "token-economy", "estimator, not tokenizer"),
    ("capri_runtime/provider_usage", "token-economy", "actuals from provider telemetry"),
    ("capri_runtime/host", "host", "host owns identity/secrets/budgets"),
    ("capri_runtime/", "runtime", ""),
    ("capri_core/", "core-cli", "entry: capri = capri_core.__main__:main"),
    ("skills/", "skills", "per-skill provenance; never bulk import"),
    ("tests/", "tests", "tests only for landed subsystems"),
    ("docs/", "docs", "subordinate to AGENTS.md + Protocol v1"),
    ("evals/", "eval", ""),
    ("research/", "research", "curated; subordinate to AGENTS.md"),
    (".github/", "ci", "workflows permission: App cannot edit; record fix, never weaken CI"),
]

ROUTES: dict[str, dict[str, Any]] = {
    "trust-security": {"keywords": ["trust", "provenance", "guard", "injection", "security", "324"],
                       "files": ["capri_runtime/trust_boundary.py", "capri_runtime/instruction_override_guard.py",
                                 "capri_runtime/tools.py", "tests/test_instruction_override_guard.py",
                                 "tests/test_provenance_lifecycle.py"]},
    "eval-token": {"keywords": ["eval", "token", "journal", "usage", "budget", "measure"],
                   "files": ["capri_runtime/eval_harness.py", "capri_runtime/eval_journal.py",
                             "capri_runtime/eval_recording.py", "capri_runtime/token_estimate.py",
                             "capri_runtime/budgets.py", "docs/EVAL_HARNESS.md"]},
    "memory-notion": {"keywords": ["memory", "notion", "ledger", "snapshot", "registry",
                                   "recall", "retrieval", "remember", "claim", "heartbeat"],
                      "files": ["capri_runtime/memory.py", "capri_runtime/memory_bridge.py",
                                "capri_runtime/notion_memory.py", "AGENTS.md"]},
    "notion-ledger": {"keywords": ["ledger", "chronology", "execution", "claim", "registry",
                                   "heartbeat", "snapshot", "notion"],
                      "files": ["capri_runtime/notion_memory.py", "capri_runtime/memory.py",
                                "AGENTS.md"]},
    "skills": {"keywords": ["skill", "adoption", "evolution", "swarm", "solver", "sat", "knapsack", "tsp", "coloring"],
               "files": ["docs/principles/search-optimization.md", "docs/principles/orchestration.md",
                         "capri_core/skill_validation.py"]},
    "quantum-control": {"keywords": ["quantum", "superposition", "interference",
                                      "decoherence", "entanglement", "abstention",
                                      "amplitude", "adaptive", "dependency"],
                        "files": ["capri_runtime/quantum_control.py",
                                  "docs/QUANTUM_CONTROL.md",
                                  "tests/test_quantum_control.py"]},
    "coordination-lease": {"keywords": ["worker", "lease", "idempotent",
                                      "idempotency", "fencing"],
                        "files": ["capri_runtime/worker_registry.py",
                                  "capri_runtime/sqlite_worker_registry.py",
                                  "tests/test_worker_registry.py"]},
    "ci-pr": {"keywords": ["ci", "workflow", "pr", "merge", "branch", "actions", "check",
                           "codeql", "contract", "squash", "pull", "rate", "429"],
              "files": ["AGENTS.md", ".github/workflows/quality.yml"]},
}

# Query-side synonym expansion: paraphrase/German task wording mapped to
# canonical route/filename tokens before scoring. Measured need: fresh
# paraphrase held-out recall 0.625 and German/colloquial 0.091 vs 0.9495
# on keyword-style queries -- routes only fired on their own vocabulary.
# Expansion adds canonical tokens only; it never removes query words, and
# unmapped queries (weather/recipes) still abstain.
SYNONYMS: dict[str, tuple[str, ...]] = {
    # cost / token economy
    "kosten": ("budget", "usage", "token"), "teuer": ("budget", "usage"),
    "preis": ("budget", "usage"), "sparen": ("budget", "token"),
    "guenstig": ("budget", "token"), "lauf": ("usage", "journal"),
    "cost": ("budget", "usage", "token"), "expensive": ("budget", "usage"),
    "price": ("budget", "usage"), "spend": ("budget", "usage"),
    "spent": ("budget", "usage"), "save": ("budget", "token"),
    "saving": ("budget", "token"), "cheaper": ("budget", "token"),
    # memory / decisions / chronology
    "gedaechtnis": ("memory", "recall"), "erinnerung": ("memory", "recall"),
    "entschieden": ("memory", "recall"), "entscheidung": ("memory", "recall"),
    "wiederfinden": ("recall", "retrieval"),
    "notizen": ("notion", "ledger"), "chronik": ("ledger", "chronology"),
    "verlauf": ("ledger", "chronology"), "eintragen": ("ledger", "notion"),
    "decided": ("memory", "recall"), "decide": ("memory", "recall"),
    "decision": ("memory", "recall"), "notes": ("notion", "ledger"),
    "chronicle": ("ledger", "chronology"), "history": ("ledger", "chronology"),
    # trust / injection / provenance
    "sicherheit": ("security", "guard"), "einschleusung": ("injection", "guard"),
    "abwehren": ("guard", "injection"), "herkunft": ("provenance", "trust"),
    "nachweisen": ("provenance",), "woher": ("provenance",),
    "stammt": ("provenance",), "attack": ("injection", "guard"),
    "attacks": ("injection", "guard"), "hijack": ("injection", "guard"),
    "hijacking": ("injection", "guard"), "prove": ("provenance",),
    "origin": ("provenance",), "came": ("provenance",),
    # skills / self-improvement
    "faehigkeiten": ("skill", "evolution"), "verbessern": ("skill", "evolution"),
    "lernen": ("skill", "evolution"), "improve": ("skill", "evolution"),
    "better": ("skill", "evolution"), "learn": ("skill", "evolution"),
    "learning": ("skill", "evolution"),
    # swarm / solvers
    "agenten": ("swarm",), "agents": ("swarm",), "schwarm": ("swarm",),
    "subtasks": ("swarm",), "verteilen": ("swarm",),
    "rucksack": ("knapsack", "solver"), "loesen": ("solver",),
    "subset": ("knapsack", "solver"), "weight": ("knapsack",),
    "optimal": ("solver",), "optimize": ("solver",), "solve": ("solver",),
    # quantum
    "quanten": ("quantum", "superposition"),
    "ueberlagerung": ("superposition", "quantum"),
    # coordination / leases
    "arbeiter": ("worker", "lease"), "sperre": ("lease", "worker"),
    "doppelt": ("idempotent", "worker"), "verhindern": ("idempotent",),
    "duplicate": ("idempotent", "worker"), "crash": ("worker", "lease"),
    "prevent": ("idempotent",),
    # ci / merge / distill
    "zweig": ("branch", "merge"), "zusammenfuehren": ("merge", "branch"),
    "pruefung": ("check", "ci"), "bestehen": ("check",),
    "land": ("merge", "check"), "gates": ("check", "contract"),
    "green": ("check", "ci"), "safely": ("merge", "check"),
    "zerlegen": ("distill", "slice"), "stuecke": ("slice", "distill"),
    "split": ("distill", "slice"), "pieces": ("slice", "distill"),
}

# Lesson -> eval loop: every lesson names the eval/test that would catch
# its regression. Packet includes lessons matching the task.
LESSONS: list[dict[str, str]] = [
    {"id": "L1-sequential-github", "lesson": "Parallel GitHub reviewers burn rate budget into 429; one sequential executor, ~3 calls/PR.",
     "eval": "tests/test_eval_harness.py quality gates; tokens/successful-task"},
    {"id": "L2-429-substring", "lesson": "'429' substring in comment IDs/SHAs is not a rate limit; check response status.",
     "eval": "eval_harness quality gate: evidence required"},
    {"id": "L3-workflows-403", "lesson": "GitHub App lacks workflows permission; record exact fix, never weaken CI.",
     "eval": "atlas gate note on .github/"},
    {"id": "L4-waiver-honesty", "lesson": "Not-run trials/smokes and unverified migrations recorded as waived/unverified, never verified.",
     "eval": "capri_runtime/eval_harness.py waiver-honesty gate"},
    {"id": "L5-network-opt-in", "lesson": "Network off by default; env-selected HTTP backend fails host opt-in gate; NullLLM default.",
     "eval": "host opt-in gate tests: env never enables HTTP"},
    {"id": "L6-optional-dep", "lesson": "Heavy deps optional: guarded import, fail closed, optional extra (PyNaCl pattern).",
     "eval": "tests/test_provenance_lifecycle.py skip-honest"},
    {"id": "L7-distill-closure", "lesson": "One subsystem per main-based PR; closure + blob SHAs; decouple unlanded imports host-injected.",
     "eval": "tracker inventory; one subsystem per PR"},
    {"id": "L8-evidence-record", "lesson": "Evidence images in PR comment/ledger, not unsolicited in chat.",
     "eval": "eval_harness evidence-link gate"},
    {"id": "L9-atlas-first", "lesson": "Read atlas + context packet before tree; smallest high-signal context; search before fetch.",
     "eval": "tests/test_repo_atlas.py packet savings vs naive read"},
]


def estimate_tokens(text_len: int) -> int:
    return -(-text_len // 4) if text_len else 0


def classify(rel: str) -> tuple[str, str]:
    for prefix, subsystem, gate in SUBSYSTEMS:
        if rel.startswith(prefix):
            return subsystem, gate
    return "root", ""


def scan(root: Path) -> list[dict[str, Any]]:
    files = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        if any(part in SKIP_DIRS or part.endswith(".egg-info")
               for part in path.relative_to(root).parts):
            continue
        if path.name in {"atlas.json", "AI_ATLAS.md"}:  # generated; self-reference
            continue
        if path.suffix.lower() in BINARY_EXT or path.stat().st_size > MAX_FILE_BYTES:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="strict")
        except (UnicodeDecodeError, OSError):
            continue
        subsystem, gate = classify(rel)
        entry = {"path": rel, "subsystem": subsystem, "bytes": len(text.encode()),
                 "tokens_est": estimate_tokens(len(text))}
        if gate:
            entry["gate"] = gate
        if rel.startswith("tests/test_"):
            entry["tests_for"] = rel[len("tests/test_"):-3]
        files.append(entry)
    return files


def build_atlas(root: Path) -> dict[str, Any]:
    files = scan(root)
    by_path = {f["path"]: f for f in files}
    subsystems: dict[str, dict[str, Any]] = {}
    for f in files:
        s = subsystems.setdefault(f["subsystem"], {"files": 0, "tokens_est": 0, "gates": []})
        s["files"] += 1
        s["tokens_est"] += f["tokens_est"]
        if f.get("gate") and f["gate"] not in s["gates"]:
            s["gates"].append(f["gate"])
    routes = {}
    missing_route_files = []
    for name, route in ROUTES.items():
        present = [p for p in route["files"] if p in by_path]
        missing_route_files += [f"{name}:{p}" for p in route["files"] if p not in by_path]
        routes[name] = {"keywords": route["keywords"], "files": present,
                        "tokens_est": sum(by_path[p]["tokens_est"] for p in present)}
    return {
        "schema": "capri-repo-atlas/v1",
        "total_files": len(files),
        "total_tokens_est": sum(f["tokens_est"] for f in files),
        "entry_points": ["capri = capri_core.__main__:main", "AGENTS.md (60-second AI start)",
                         "docs/AI_ATLAS.md", "python -m capri_runtime.repo_atlas packet '<task>'"],
        "subsystems": dict(sorted(subsystems.items())),
        "routes": routes,
        "missing_route_files": sorted(missing_route_files),
        "lessons": LESSONS,
        "files": files,
    }


def context_packet(atlas: dict[str, Any], query: str, budget: int = 8000) -> dict[str, Any]:
    # Short route keywords ("ci", "pr", "19") must survive tokenisation;
    # other short words are noise and stay dropped.
    route_words = {k for route in atlas["routes"].values() for k in route["keywords"]}
    words = [w for w in re.split(r"[^a-z0-9]+", query.lower())
             if len(w) > 2 or w in route_words]
    # Synonym expansion (see SYNONYMS): canonical tokens appended once,
    # original words untouched so keyword queries score as before.
    seen = set(words)
    for w in list(words):
        for canon in SYNONYMS.get(w, ()):
            if canon not in seen:
                seen.add(canon)
                words.append(canon)
    scored: dict[str, dict[str, Any]] = {}
    route_credited: dict[str, set[str]] = {}
    for name, route in atlas["routes"].items():
        # Exact or stem-prefix match only: bare substring made short
        # keywords ("pr", "ci") hit unrelated routes ("provenance").
        hits = [w for w in words if any(
            w == k or (len(k) >= 4 and len(w) >= 4
                       and (w.startswith(k) or k.startswith(w)))
            for k in route["keywords"])]
        if hits:
            for p in route["files"]:
                e = scored.setdefault(p, {"path": p, "score": 0, "why": []})
                # Overlapping routes share keywords (memory-notion /
                # notion-ledger): credit each keyword once per file, or
                # duplicated routes double-count and hide exact filename
                # matches (worker_registry) under the relevance cutoff.
                fresh = [h for h in hits if h not in route_credited.setdefault(p, set())]
                route_credited[p].update(fresh)
                e["score"] += 10 * len(fresh)
                e["why"].append(f"route {name} ({','.join(hits)})")
    for f in atlas["files"]:
        hits = [w for w in words if w in f["path"].lower() or w in f["subsystem"]]
        if hits:
            e = scored.setdefault(f["path"], {"path": f["path"], "score": 0, "why": []})
            e["score"] += 3 * len(hits)
            e["why"].append(f"path/subsystem match ({','.join(hits)})")
        # Exact filename-token match is the strongest task signal for
        # subsystems with no curated route (host/checkpoint/provider/...):
        # without it those files are weak secondary matches and a generic
        # route word ("gate", "skill", "usage") hides them entirely.
        # Test files are excluded: test_<module> would double-count the
        # module name and pad the packet instead of routing to source.
        if not f["path"].startswith("tests/"):
            stem_tokens = set(re.split(r"[^a-z0-9]+", Path(f["path"]).stem.lower()))
            name_hits = [w for w in words if w in stem_tokens]
            if name_hits:
                e = scored.setdefault(f["path"], {"path": f["path"], "score": 0, "why": []})
                e["score"] += 10 * len(name_hits)
                e["why"].append(f"filename match ({','.join(name_hits)})")
    by_path = {f["path"]: f for f in atlas["files"]}
    ranked = sorted(scored.values(), key=lambda e: (-e["score"], e["path"]))
    budget = max(0, budget)
    # Budget-aware truncation: route-matched (primary) files share the
    # budget fairly instead of the first oversized file eating it whole
    # and hiding every other route file. Each primary file is charged at
    # most ceil(budget/3) (fewer primaries -> larger share), marked
    # truncated when partial: packet_tokens_est never exceeds the budget
    # and a partial read is never reported as a whole-file read.
    # Secondary path/subsystem matches only fill leftover budget when no
    # primary file was truncated, so they cannot dilute a route packet.
    primary = [e for e in ranked if e["score"] >= 10]
    secondary = [e for e in ranked if e["score"] < 10]
    pool = primary or secondary
    # Relevance cutoff: files scoring under 60% of the top score are
    # route-mates of a weaker route, not this task's start set; keeping
    # them dilutes precision and steals fair-share budget from the files
    # the task actually named.
    if pool:
        pool = [e for e in pool if e["score"] >= 0.6 * pool[0]["score"]]
    cap = -(-budget // min(4, len(pool))) if pool and budget else 0
    chosen, spent = [], 0

    def take(e: dict[str, Any], limit: int) -> None:
        nonlocal spent
        cost = by_path[e["path"]]["tokens_est"]
        charged = min(cost, limit, budget - spent)
        truncated = charged < cost
        chosen.append({**e, "tokens_est": charged, "full_tokens_est": cost,
                       "truncated": truncated,
                       "subsystem": by_path[e["path"]]["subsystem"],
                       "gate": by_path[e["path"]].get("gate", "")})
        spent += charged

    for e in pool:
        if spent >= budget:
            break
        take(e, cap)
    # Top up truncated pool files with any leftover (small files under
    # their share) in rank order, before considering secondary matches.
    for entry in chosen:
        if spent >= budget:
            break
        if entry["truncated"]:
            extra = min(entry["full_tokens_est"] - entry["tokens_est"],
                        budget - spent)
            entry["tokens_est"] += extra
            spent += extra
            entry["truncated"] = entry["tokens_est"] < entry["full_tokens_est"]
    # Secondary path-only matches never pad a primary packet: they are
    # weak signals (often the test file of a routed module) and measured
    # precision drops when leftover budget is spent on them. They remain
    # the fallback pool above when nothing primary matches.
    lessons = [l for l in atlas["lessons"]
               if any(w in (l["id"] + l["lesson"]).lower() for w in words)] or atlas["lessons"][:3]
    naive = atlas["total_tokens_est"]
    # No match means no packet: savings is null, never ~1.0. Reporting a
    # near-total saving for returning nothing would be fake economy.
    savings = round(1 - spent / naive, 4) if (naive and chosen) else None
    return {"query": query, "budget": budget, "packet_tokens_est": spent,
            "naive_repo_tokens_est": naive,
            "status": "ok" if chosen else "no_match",
            "savings_ratio": savings,
            "files": chosen, "lessons": lessons}


def render_markdown(atlas: dict[str, Any]) -> str:
    lines = ["# AI Atlas — read this before the tree", "",
             "Generated deterministically by `capri_runtime/repo_atlas.py`.",
             "Token costs are chars/4 estimates.", "",
             f"Repo: **{atlas['total_files']} files, ~{atlas['total_tokens_est']:,} tokens** naive full read.", "",
             "## 60-second AI start", "",
             "1. `AGENTS.md` Golden Rules + mandatory cross-AI gate (claim before work).",
             "2. This atlas: find your subsystem + gate below.",
             "3. Context packet: `python -m capri_runtime.repo_atlas packet '<task>' --budget 8000`",
             "   returns minimal ranked files + why + lessons. Read only those, then JIT-expand.",
             "4. Merge gates: scan, exact-head CodeQL + Repository contract, clean, squash + head guard.",
             "5. Finish: ledger entry, claim release, lesson -> eval link if you learned something.", "",
             "## Entry points", ""]
    lines += [f"- `{e}`" for e in atlas["entry_points"]]
    lines += ["", "## Subsystems", "", "| subsystem | files | tokens~ | gates |", "|---|---|---|---|"]
    for name, s in atlas["subsystems"].items():
        lines.append(f"| {name} | {s['files']} | {s['tokens_est']:,} | {'; '.join(s['gates'])} |")
    lines += ["", "## Task routes", "", "| task | start files | tokens~ |", "|---|---|---|"]
    for name, r in atlas["routes"].items():
        lines.append(f"| {name} | {', '.join('`'+p+'`' for p in r['files'])} | {r['tokens_est']:,} |")
    lines += ["", "## Lessons -> eval loop", "",
              "Every lesson names the eval/test that catches its regression. Packet includes matching lessons.", ""]
    for l in atlas["lessons"]:
        lines.append(f"- **{l['id']}**: {l['lesson']} Eval: {l['eval']}")
    lines += ["", "## Branch hygiene", "",
              "Projects are separate repos; main holds sections/groups; branches are",
              "short-lived PR branches deleted after merge. Keep main + open-PR heads only.", ""]
    return "\n".join(lines)


def verify_atlas(root: Path, md_path: Path) -> list[str]:
    """Return drift errors; empty means AI_ATLAS.md is current."""
    atlas = build_atlas(root)
    errors = [f"missing route file: {m}" for m in atlas["missing_route_files"]]
    try:
        current_md = md_path.read_text(encoding="utf-8")
    except OSError as exc:
        errors.append(f"AI_ATLAS.md unreadable: {exc}")
    else:
        if current_md != render_markdown(atlas):
            errors.append("AI_ATLAS.md stale: regenerate")
    return errors


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="repo_atlas")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate"); g.add_argument("--root", default=".")
    g.add_argument("--out-md", default="docs/AI_ATLAS.md")
    v = sub.add_parser("verify"); v.add_argument("--root", default=".")
    v.add_argument("--md", default="docs/AI_ATLAS.md")
    p = sub.add_parser("packet"); p.add_argument("query"); p.add_argument("--root", default=".")
    p.add_argument("--budget", type=int, default=8000)
    args = ap.parse_args(argv)
    root = Path(args.root)
    atlas = build_atlas(root)
    if args.cmd == "generate":
        Path(args.out_md).write_text(render_markdown(atlas), encoding="utf-8")
        print(f"atlas: {atlas['total_files']} files ~{atlas['total_tokens_est']} tokens")
    elif args.cmd == "verify":
        errors = verify_atlas(root, Path(args.md))
        if errors:
            for error in errors:
                print(error, file=sys.stderr)
            return 1
        print("atlas current")
    else:
        print(json.dumps(context_packet(atlas, args.query, args.budget), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
