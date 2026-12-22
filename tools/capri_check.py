#!/usr/bin/env python3
"""One-command Capri health gate (environment over prose, SPEC §11).

Runs every deterministic checker that guards a repeatable correction and
reports one line per check: PASS + counted evidence, or FAIL + root cause
+ fix. Knowledge stays plain Markdown explaining why; this file only
measures.

Anti-false-pass contract (2026-12-22, lane 4):
- Workspace is anchored to this file's location, never $HOME, and child
  checkers get HOME forced to the real home dir (PYTHONPATH stripped):
  a fake HOME cannot point the gate at stub checkers/surfaces.
- Exit 0 + non-empty output is NOT a pass. Each checker must emit its
  explicit success evidence with a count, and that count is cross-checked
  against live surfaces counted independently here (skill dirs, MEMORY.md
  chars, outcomes rows). A stub printing "hello", "PASS", or "PASS 999"
  fails. Checkers whose success token is a zero-error count ("0 issues",
  "0 errors", "phantom=[] missing=[]", "all integrated") must emit that
  exact form with the live count; the rest must emit a PASS token + count.
- Negation-aware: "not PASS", "PASS not verified", a FAIL/ERROR/WARNING token
  anywhere (even with exit 0), or waived/unverified/skipped wording fails.
  Negated failure does not, but only when the negator is adjacent
  ("no FAIL", "0 FAIL", "not a FAIL"): a distant negator on the same
  line ("0 errors, FAIL broken", "no issues, FAIL broken") negates the
  word it belongs to, not the FAIL, and still fails the gate.
- Missing/empty canonical surfaces fail the gate; they are never skipped.
- Budgets are pinned HERE, never trusted from the checker: a checker that
  raises its own budget constant (memory 22000, kernel 11500, hot 36000)
  fails even before usage grows, and usage is enforced against the pin
  directly. Kernel total also has a shrink floor: it must cover the live
  core files alone (core chars/4), so an under-reported total fails.
  Raising a pin is a deliberate edit to PINNED_BUDGETS + checker together.
- Counts are bounded/shrink-guarded, not just present: quality-live
  skills_with_fitness <= live skills, verdict_backed <= used, kernel
  listing_skills >= live skills, retrieval cases >= 12 (a checker that
  shrinks to 1/1 or inflates past live fails, like eval/doc-ledger).
- Genesis is checked LIVE (conformance + quality on real data), not only
  via selftests: L-1 skills, count drift, or invalid/duplicate fitness
  records excluded by quality fail the gate even though those tools
  themselves exit 0.
- Checker files must exist inside this workspace tree, be non-trivial,
  and reference the surface they claim to check (stub tripwire). Residual
  limit, stated honestly: whoever can rewrite a checker in the real tree
  to print the exact contract can still forge; this gate stops accidental,
  stub, and fake-HOME false passes, not a hostile rewrite of trusted code.

Log-only checks (2026-12-22, lane 15): WARN_CHECKS run the self-tests of
the newer evidence tools (evidence_gate, revert_log, gate_check) so health
sees them, but a failure there prints WARN and never changes the exit code
or the blocking count -- they are observed, not yet trusted as gates.
Promotion to CHECKS is a separate, deliberate edit. Warn validators keep
the same contract as blocking self-tests (explicit success line + count +
shrink floor; no live surface exists to cross-count, like eval/doc-ledger).
One deliberate difference: the warn path skips the generic FAIL/WARNING
token scan, because gate_check's self-test prints [FAIL] lines for its
intentionally-bad fixtures on a passing run. Each warn validator instead
forbids its own tool's failure form explicitly (a '^FAIL ' case line, or
'SELF-TEST FAIL'), so a real regression still warns instead of passing.

Usage: python3 ~/workspace/tools/capri_check.py [--quick] [--self-test]
Exit: 0 = full pass, 1 = any check failed, 2 = usage error,
      3 = --quick pass (INCOMPLETE: retrieval+duplicates skipped;
          deliberately distinct from a full pass so callers cannot
          mistake quick for healthy).
Never claim healthy without running it (full, exit 0).
"""
import concurrent.futures, os, pathlib, re, subprocess, sys

WS = pathlib.Path(__file__).resolve().parents[1]      # tools/ -> workspace/
HOME_DIR = WS.parent                                  # real home, not $HOME

# Canonical surfaces: missing/empty = FAIL, never skip.
SURFACES = [
    HOME_DIR / "MEMORY.md",
    WS / "CAPRI.md",
    WS / "FETCH-CORE.md",
    WS / "custom-skills" / "CATALOG.md",
    WS / "tools/skill-data/capri-quantum-control/registry.json",
    WS / "tools/skill-data/capri-evolution/fitness.json",
    WS / "tools/skill-data/capri-evolution/outcomes.jsonl",
]

# (name, argv, fix, validator, source-marker the real checker must contain)
CHECKS = [
    ("skills validator", ["tools/skill-checks/capri-skill-creator/validate_skills.py"],
     "fix the named skill frontmatter/body; validator output names the file",
     "skills", "CATALOG.md"),
    ("memory budget", ["tools/skill-checks/capri-learning/memory_budget.py"],
     "replace incident chronology in MEMORY.md with short general rules + pointers",
     "memory", "MEMORY.md"),
    ("registry drift", ["tools/skill-checks/capri-quantum-control/registry_check.py"],
     "regenerate/repair registry in tools/skill-data; no phantom or missing skills",
     "registry", "registry.json"),
    ("registry frontmatter", ["tools/skill-data/build_registry.py", "--check"],
     "frontmatter is identity/description truth: run build_registry.py to regen registry",
     "frontmatter", "registry.json"),
    ("start-packet drift", ["tools/skill-checks/capri-fetch-core/drift_check.py"],
     "update CAPRI.md/FETCH-CORE.md stale counts/state in place; routing table must cover every skill dir, no phantoms",
     "drift", "FETCH-CORE.md"),
    ("stale surfaces", ["tools/skill-checks/capri-fetch-core/stale_surface_check.py"],
     "canonical surface count/status drifted from reality: update in place or mark historical/superseded with pointer",
     "stale", "FETCH-CORE.md"),
    ("fitness data", ["tools/skill-checks/capri-evolution/fitness_check.py"],
     "fitness.json lives in tools/skill-data; log only real verdict-backed use",
     "fitness", "fitness.json"),
    ("outcomes ledger", ["tools/skill-data/capri-evolution/validate_outcomes.py"],
     "outcomes.jsonl invalid/empty: fix rows in place, never truncate to pass",
     "outcomes", "outcomes.jsonl"),
    ("skill integration", ["tools/skill-checks/capri-skill-creator/check_skill_integration.py", "--all"],
     "skill invisible on a surface: add yaml/catalog/registry/routing/provenance per named omission; "
     "checker mutation fixture: check_skill_integration.py --self-test",
     "integration", "CATALOG.md"),
    ("genesis conformance selftest", ["tools/genesis/conformance.py", "--selftest"],
     "conformance checker regressed (negation/future/rejected arena must not earn L3/L4): fix checker, never the fixture",
     "conf_selftest", "SKILL.md"),
    ("genesis quality selftest", ["tools/genesis/quality.py", "--selftest"],
     "quality dashboard regressed (reliability needs positive verdict + no unresolved cause): fix checker",
     "quality_selftest", "fitness.json"),
    ("genesis conformance live", ["tools/genesis/conformance.py"],
     "live skills below L0 (L-1) or count drift vs skill dirs: fix the named skill's frontmatter/format; "
     "selftest passing does not excuse live failure",
     "conf_live", "SKILL.md"),
    ("genesis quality live", ["tools/genesis/quality.py"],
     "live fitness data invalid/duplicate/empty (records excluded by quality): fix fitness.json rows in place, never delete history to pass",
     "quality_live", "fitness.json"),
    ("eval claim selftest", ["tools/eval_claim_check.py", "--self-test"],
     "eval-claim checker regressed (inflated pass^k must be rejected): fix checker, never the fixture; live tier awaits canonical results file",
     "eval_claim_selftest", "tokens_per_success"),
    ("memory compression live", ["tools/memory_compression_check.py"],
     "hot tier over hard caps / duplicate lines / dangling pointed path: demote in place, never delete history to pass",
     "memory_compression", "MEMORY.md"),
    ("doc ledger selftest", ["tools/doc_ledger.py", "--self-test"],
     "doc-ledger checker regressed (drifted numbers must be caught): fix checker, never the fixture",
     "doc_ledger_selftest", "ledger.jsonl"),
    ("kernel tokens live", ["tools/kernel_tokens.py", "--check"],
     "resident core+listing over pinned 11500 tok budget or core file missing: shrink MEMORY/skill listing in place; never raise the checker constant alone",
     "kernel_tokens", "MEMORY.md"),
    ("retrieval+duplicates", ["capri-coordination/memory_retrieval_test.py"],
     "duplicates>15 usually = staging/mirror copy left in corpus: trash it, "
     "keep staging out of retrieval surface; recall fail = fix canonical surface, not the test",
     "retrieval", "MEMORY.md"),
]

# Pinned budgets: the validator's copy is authoritative. Checker-reported
# budget/cap values above these fail (silent self-raise); values below are
# a tightening and allowed, since usage must still fit under them.
PINNED_BUDGETS = {"memory_chars": 22000, "kernel_tokens": 11500,
                  "hot_chars": 36000}
CORE_FILES = ["MEMORY.md", "SOUL.md", "IDENTITY.md", "USER.md", "AGENTS.md"]

# Log-only (lane 15): same 5-tuple contract as CHECKS, but run() reports
# failures as WARN and never counts them toward failures/exit code.
WARN_CHECKS = [
    ("evidence gate selftest (log-only)", ["tools/evidence_gate.py", "--self-test"],
     "evidence_gate self-test regressed (stale/missing/tampered proof must block): fix checker, never the fixture; log-only, health exit unaffected",
     "evidence_gate_selftest", "tree_digest"),
    ("revert log selftest (log-only)", ["tools/revert_log.py", "--self-test"],
     "revert_log self-test regressed (reverted-claim repeat must flag, hash chain must verify): fix checker, never the fixture; log-only, health exit unaffected",
     "revert_log_selftest", "prev_hash"),
    ("gate check selftest (log-only)", ["tools/gate_check.py", "--self-test"],
     "gate_check self-test regressed (bad/malformed skills must hold, good must promote): fix checker, never the fixture; log-only, health exit unaffected",
     "gate_check_selftest", "evidence.json"),
]

NEGATORS = {"not", "no", "never", "without", "n't", "zero", "0"}
# (?<![\w-]) so hyphenated ids like 'medium-not-checked' are not hedges.
HEDGES = re.compile(r"(?<![\w-])(unverified|waived|skipped|not[ -]run|not[ -]checked|not[ -]verified)(?![\w-])", re.I)
FAIL_TOKEN = re.compile(r"(?<![\w-])(FAIL|FAILED|FAILURE|ERROR)(?![\w-])", re.I)


def live_context():
    """Counts measured here, independently of any checker output."""
    skills_dir = WS / "custom-skills"
    live = 0
    if skills_dir.is_dir():
        live = sum(1 for d in skills_dir.iterdir()
                   if d.is_dir() and not d.name.startswith(("_", "."))
                   and (d / "SKILL.md").is_file())
    mem = HOME_DIR / "MEMORY.md"
    outcomes = WS / "tools/skill-data/capri-evolution/outcomes.jsonl"
    core_chars = sum(len((HOME_DIR / n).read_text(encoding="utf-8", errors="ignore"))
                     for n in CORE_FILES if (HOME_DIR / n).is_file())
    return {
        "core_chars": core_chars,
        "live": live,
        "memory_chars": len(mem.read_text(encoding="utf-8", errors="ignore")) if mem.is_file() else -1,
        "outcomes_rows": (sum(1 for l in outcomes.read_text(errors="ignore").splitlines() if l.strip())
                          if outcomes.is_file() else -1),
    }


def missing_surfaces(surfaces=SURFACES):
    return [str(p) for p in surfaces if not (p.is_file() and p.stat().st_size > 0)]


def _words_before(text, pos, n=3):
    # Same line only: a negator on a previous line must not negate this one.
    seg = text[text.rfind("\n", 0, pos) + 1:pos]
    return re.findall(r"[A-Za-z']+|\d+", seg.lower())[-n:]


def _words_after(text, pos, n=3):
    seg = text[pos:].split("\n", 1)[0]
    return re.findall(r"[A-Za-z']+|\d+", seg.lower())[:n]


def has_nonnegated_pass(out):
    """True iff some PASS token is not negated ('not PASS', 'PASS not ...')."""
    for m in re.finditer(r"\bPASS\b", out):
        if any(w in NEGATORS for w in _words_before(out, m.start())):
            continue
        if any(w in ("not", "never", "n't") for w in _words_after(out, m.end(), 2)):
            continue
        return True
    return False


def _fail_negated(out, pos):
    """True iff a negator sits immediately before the FAIL/ERROR token.

    Adjacent only ("no FAIL", "0 FAIL", "not a FAIL", "doesn't FAIL").
    A wider window false-passes real failures: in "0 errors, FAIL broken"
    the 0 belongs to "errors", and in "no issues, FAIL broken" the "no"
    belongs to "issues" -- neither negates the FAIL.
    """
    prefix = out[out.rfind("\n", 0, pos) + 1:pos]
    return bool(re.search(
        r"(?:(?<![\w-])(?:not|no|never|without|zero|0)|n't)\s+(?:a\s+|an\s+)?$",
        prefix, re.I))


def bad_tokens(out):
    """Non-negated FAIL/ERROR tokens and hedge wording, as reason strings."""
    reasons = []
    for m in FAIL_TOKEN.finditer(out):
        if _fail_negated(out, m.start()):
            continue  # "no FAIL" / "0 FAIL" is success phrasing
        if re.match(r"\s*[:=]?\s*0\b", out[m.end():m.end() + 8]):
            continue  # "FAIL: 0"
        line = out[out.rfind("\n", 0, m.start()) + 1:out.find("\n", m.start()) if "\n" in out[m.start():] else len(out)]
        reasons.append(f"{m.group(0)} token: {line.strip()[:120]}")
        break
    if re.search(r"(?<![\w-])WARNING(?![\w-])", out):
        reasons.append("WARNING token (degraded/missing surface is not a pass)")
    h = HEDGES.search(out)
    if h:
        reasons.append(f"hedge wording '{h.group(0)}' (waived/unverified/skipped is not a pass)")
    return reasons


def _m(pattern, out):
    return re.search(pattern, out, re.M)


# Each validator: (out, ctx) -> (ok, evidence, reason). Evidence carries the count.
def v_skills(out, ctx):
    m = _m(r"^(\d+) skills, 0 issues$", out)
    if not m: return False, "", "no explicit '<n> skills, 0 issues' success line"
    n = int(m.group(1))
    return (n == ctx["live"] > 0, f"{n} skills, 0 issues",
            f"count {n} != live skill dirs {ctx['live']}")


def v_memory(out, ctx):
    m = _m(r"MEMORY\.md chars=(\d+) budget=(\d+) PASS\b", out)
    if not m or not has_nonnegated_pass(out):
        return False, "", "no explicit 'MEMORY.md chars=<n> budget=<b> PASS' line"
    chars, budget = int(m.group(1)), int(m.group(2))
    if chars != ctx["memory_chars"]:
        return False, "", f"chars={chars} != actual MEMORY.md chars {ctx['memory_chars']} (stale/fake output)"
    pin = PINNED_BUDGETS["memory_chars"]
    if budget > pin:
        return False, "", f"reported budget={budget} exceeds pinned {pin} (checker raised its own budget; raise PINNED_BUDGETS deliberately or shrink MEMORY.md)"
    return (0 < chars < budget and chars < pin, f"chars={chars}/{budget} PASS (pin {pin})",
            f"chars={chars} not in (0,{budget}) or not under pinned {pin}")


def v_registry(out, ctx):
    m = _m(r"registry=(\d+) dirs=(\d+) phantom=\[\] missing=\[\]", out)
    if not m: return False, "", "no explicit 'registry=<n> dirs=<n> phantom=[] missing=[]' line"
    reg, dirs = int(m.group(1)), int(m.group(2))
    return (reg == dirs == ctx["live"] > 0, f"registry={reg} dirs={dirs} phantom=[] missing=[]",
            f"registry={reg} dirs={dirs} live={ctx['live']} (must all match, >0)")


def v_frontmatter(out, ctx):
    m = _m(r"PASS registry frontmatter: (\d+) skills in sync", out)
    if not m or not has_nonnegated_pass(out):
        return False, "", "no explicit non-negated 'PASS registry frontmatter: <n> skills in sync' line"
    n = int(m.group(1))
    return (n == ctx["live"] > 0, f"PASS {n} skills in sync",
            f"count {n} != live skill dirs {ctx['live']}")


def v_drift(out, ctx):
    m = _m(r"^(\d+) skills in start packet PASS$", out)
    r = _m(r"^routing coverage (\d+)/(\d+) PASS$", out)
    passes = len(re.findall(r"\bPASS\b", out))
    if not m or not r or not has_nonnegated_pass(out):
        return False, "", "missing explicit PASS+count lines (start packet / routing coverage)"
    if passes < 4:
        return False, "", f"only {passes} PASS sub-checks, expected >=4 (a sub-check vanished)"
    n, routed, total = int(m.group(1)), int(r.group(1)), int(r.group(2))
    ok = n == routed == total == ctx["live"] > 0
    return (ok, f"{n} skills, routing {routed}/{total}, {passes} PASS sub-checks",
            f"start={n} routing={routed}/{total} live={ctx['live']} (must all match, >0)")


def v_stale(out, ctx):
    m = _m(r"stale-surface PASS live=(\d+) failures=0\b", out)
    if not m or not has_nonnegated_pass(out):
        return False, "", "no explicit 'stale-surface PASS live=<n> failures=0' line"
    n = int(m.group(1))
    return (n == ctx["live"] > 0, f"PASS live={n} failures=0",
            f"live={n} != live skill dirs {ctx['live']}")


def v_fitness(out, ctx):
    m = _m(r"fitness used=(\d+)/(\d+) .*verdict_backed=(\d+)/(\d+)", out)
    if not m or not _m(r"^PASS$", out) or not has_nonnegated_pass(out):
        return False, "", "no explicit fitness counts + standalone PASS line"
    used, denom, backed, denom2 = (int(x) for x in m.groups())
    ok = denom == denom2 == ctx["live"] > 0 and 0 < used <= denom and backed <= used
    return (ok, f"used={used}/{denom} verdict_backed={backed}/{denom2} PASS",
            f"used={used}/{denom} backed={backed}/{denom2} live={ctx['live']}")


def v_outcomes(out, ctx):
    m = _m(r"(\d+) rows, 0 errors", out)
    if not m: return False, "", "no explicit '<n> rows, 0 errors' success line"
    n = int(m.group(1))
    return (n > 0 and n == ctx["outcomes_rows"], f"{n} rows, 0 errors",
            f"rows={n} != actual outcomes.jsonl rows {ctx['outcomes_rows']} (or zero)")


def v_integration(out, ctx):
    m = _m(r"skill integration: (\d+) skills, all integrated", out)
    if not m: return False, "", "no explicit 'skill integration: <n> skills, all integrated' line"
    n = int(m.group(1))
    return (n == ctx["live"] > 0, f"{n} skills, all integrated",
            f"count {n} != live skill dirs {ctx['live']}")


def v_conf_selftest(out, ctx):
    ok = ("conformance selftest PASS" in out and "L0-L2" in out
          and "provenance L4" in out and "stuffing/negation rejected" in out
          and has_nonnegated_pass(out))
    return (ok, "conformance selftest PASS (L0-L2 + provenance cases)",
            "no explicit non-negated 'conformance selftest PASS' with L0-L2 cases")


def v_quality_selftest(out, ctx):
    ok = ("quality selftest PASS" in out and "skills_with_fitness=" in out
          and "reliability_candidates" in out and has_nonnegated_pass(out))
    return (ok, "quality selftest PASS",
            "no explicit non-negated 'quality selftest PASS'")


def v_conf_live(out, ctx):
    if "WARNING" in out:
        return False, "", "WARNING in live conformance (missing fitness/outcomes surface)"
    m = _m(r"^skills=(\d+) distribution=(.*)$", out)
    if not m: return False, "", "no explicit 'skills=<n> distribution=...' live line"
    n = int(m.group(1))
    dist = {int(k): int(v) for k, v in re.findall(r"L(-?\d+)=(\d+)", m.group(2))}
    if not dist or sum(dist.values()) != n:
        return False, "", f"distribution {dist} does not sum to skills={n}"
    if dist.get(-1, 0) > 0:
        return False, "", f"L-1={dist[-1]} live skill(s) below L0 (invalid format/frontmatter)"
    return (n == ctx["live"] > 0, f"skills={n} distribution={m.group(2).strip()}",
            f"skills={n} != live skill dirs {ctx['live']} (or zero)")


def v_quality_live(out, ctx):
    for bad in ("invalid_records_excluded", "duplicate_records_excluded"):
        if bad in out:
            line = next((l.strip() for l in out.splitlines() if bad in l), bad)
            return False, "", f"live quality excluded records: {line[:140]}"
    m = _m(r"skills_with_fitness=(\d+) uses=(\d+) successes=(\d+) failures=(\d+)", out)
    if not m: return False, "", "no explicit 'skills_with_fitness=<n> uses=<n> successes=<n> failures=<n>' live line"
    skills, uses, succ, fail = (int(x) for x in m.groups())
    if skills == 0 or skills > ctx["live"] or uses == 0 or succ + fail != uses:
        return False, "", f"skills_with_fitness={skills} (live={ctx['live']}) uses={uses} successes+failures={succ + fail} (empty, inflated, or inconsistent)"
    return (True, f"skills_with_fitness={skills} uses={uses} successes={succ} failures={fail}",
            "")


def v_retrieval(out, ctx):
    m = _m(r"Recall@3 (\d+)/(\d+)=", out)
    c = _m(r"corpus: (\d+) files", out)
    if not m or not c or not _m(r"^OVERALL PASS$", out) or not has_nonnegated_pass(out):
        return False, "", "no explicit 'OVERALL PASS' + Recall@3 <n>/<n> + corpus count"
    hits, total, corpus = int(m.group(1)), int(m.group(2)), int(c.group(1))
    pass_lines = len(re.findall(r"^PASS ", out, re.M))
    ok = total >= 12 and hits == total and corpus > 0 and pass_lines >= total
    return (ok, f"Recall@3 {hits}/{total}, corpus={corpus} files, {pass_lines} PASS cases",
            f"Recall@3 {hits}/{total} corpus={corpus} PASS-lines={pass_lines} (need >=12 cases, all hit)")


def v_eval_claim_selftest(out, ctx):
    m = _m(r"PASS eval_claim_check self-test (\d+)/(\d+)", out)
    if not m or not has_nonnegated_pass(out):
        return False, "", "no explicit 'PASS eval_claim_check self-test <n>/<n>' line"
    n, total = int(m.group(1)), int(m.group(2))
    return (n == total >= 9, f"eval_claim_check self-test {n}/{total}",
            f"self-test {n}/{total}, need all passing and >=9 cases (deleted cases must fail)")


def v_memory_compression(out, ctx):
    m = _m(r"MEMORY\.md\s+([\d,]+) chars", out)
    h = _m(r"Hard gates: (.+)", out)
    if not m or not h or not _m(r"^RESULT: PASS$", out) or not has_nonnegated_pass(out):
        return False, "", "no explicit MEMORY chars + Hard gates + 'RESULT: PASS' lines"
    if h.group(1).count("=PASS") < 4:
        return False, "", f"only {h.group(1).count('=PASS')} hard gates PASS, expected >=4"
    chars = int(m.group(1).replace(",", ""))
    if chars != ctx["memory_chars"] or chars == 0:
        return False, "", f"chars={chars} != actual MEMORY.md chars {ctx['memory_chars']} (stale/fake output)"
    t = _m(r"TOTAL\s+([\d,]+) chars\s+\(cap ([\d,]+)\)", out)
    c = _m(r"MEMORY\.md cap ([\d,]+);", out)
    if not t or not c:
        return False, "", "no explicit 'TOTAL <n> chars (cap <c>)' + 'MEMORY.md cap <c>' lines (caps unreported = unpinned)"
    hot, hot_cap = (int(x.replace(",", "")) for x in t.groups())
    mem_cap = int(c.group(1).replace(",", ""))
    if hot_cap > PINNED_BUDGETS["hot_chars"] or mem_cap > PINNED_BUDGETS["memory_chars"]:
        return False, "", (f"reported caps hot={hot_cap} memory={mem_cap} exceed pinned "
                           f"{PINNED_BUDGETS['hot_chars']}/{PINNED_BUDGETS['memory_chars']} (checker raised its own caps)")
    if hot > PINNED_BUDGETS["hot_chars"] or chars > PINNED_BUDGETS["memory_chars"]:
        return False, "", (f"hot={hot} MEMORY chars={chars} over pinned caps "
                           f"{PINNED_BUDGETS['hot_chars']}/{PINNED_BUDGETS['memory_chars']}")
    return (True, f"MEMORY chars={chars}, hot={hot}/{hot_cap}, {h.group(1).count('=PASS')} hard gates PASS", "")


def v_doc_ledger_selftest(out, ctx):
    m = _m(r"self-test PASS doc_ledger (\d+)/(\d+)", out)
    if not m or not has_nonnegated_pass(out):
        return False, "", "no explicit 'self-test PASS doc_ledger <n>/<n>' line"
    n, total = int(m.group(1)), int(m.group(2))
    return (n == total >= 7, f"doc_ledger self-test {n}/{total}",
            f"self-test {n}/{total}, need all passing and >=7 cases")


def v_kernel_tokens(out, ctx):
    m = _m(r"PASS kernel tokens: total=(\d+) budget=(\d+) MEMORY\.md chars=(\d+) listing_skills=(\d+)", out)
    if not m or not has_nonnegated_pass(out):
        return False, "", "no explicit 'PASS kernel tokens: total=<n> budget=<b> MEMORY.md chars=<c> listing_skills=<s>' line"
    total, budget, chars, skills = (int(x) for x in m.groups())
    if chars != ctx["memory_chars"]:
        return False, "", f"MEMORY chars={chars} != actual {ctx['memory_chars']} (stale/fake output)"
    pin = PINNED_BUDGETS["kernel_tokens"]
    if budget > pin:
        return False, "", f"reported budget={budget} exceeds pinned {pin} (checker raised its own budget; raise PINNED_BUDGETS deliberately or shrink core/listing)"
    floor = ctx.get("core_chars", 0) // 4  # core files alone, listing adds more
    if total < floor:
        return False, "", f"total={total} below shrink floor {floor} (live core {ctx.get('core_chars', 0)} chars/4; total under-reported)"
    return (0 < total <= budget and total <= pin and skills >= ctx["live"] > 0,
            f"kernel total={total}/{budget} tok (pin {pin}, floor {floor}), MEMORY chars={chars}, listing_skills={skills}",
            f"total={total} budget={budget} pin={pin} listing_skills={skills} live={ctx['live']} (listing must cover live skills)")


def _counted_selftest(out, tool, floor):
    """Shared warn-validator shape for '<tool> SELF-TEST n/n pass' tools.

    Requires the explicit counted success line, every case's own PASS line
    (count must equal n, so printing only the summary cannot pass), no
    '^FAIL ' case line, and n at/above the shrink floor (deleted cases
    warn, exactly as shrunk blocking self-tests fail).
    """
    m = _m(r"^SELF-TEST (\d+)/(\d+) pass$", out)
    if not m or not has_nonnegated_pass(out):
        return False, "", f"no explicit 'SELF-TEST <n>/<n> pass' line from {tool}"
    if _m(r"^FAIL ", out):
        return False, "", f"{tool} self-test has a FAIL case line"
    n, total = int(m.group(1)), int(m.group(2))
    pass_lines = len(re.findall(r"^PASS ", out, re.M))
    ok = n == total >= floor and pass_lines == n
    return (ok, f"{tool} self-test {n}/{total}",
            f"{tool} self-test {n}/{total} PASS-lines={pass_lines}, "
            f"need all passing, PASS-lines == n, and >={floor} cases")


def v_evidence_gate_selftest(out, ctx):
    return _counted_selftest(out, "evidence_gate", 18)


def v_revert_log_selftest(out, ctx):
    return _counted_selftest(out, "revert_log", 11)


def v_gate_check_selftest(out, ctx):
    # gate_check prints [FAIL] lines for its bad fixtures even when healthy,
    # so only its own failure form is forbidden here. Counts cross-check:
    # sweep total = 3 named skills + malformed variants, hold = total - 2
    # (only good + BOM promote), malformed at/above the shrink floor.
    if "SELF-TEST FAIL" in out:
        return False, "", "gate_check self-test reported SELF-TEST FAIL"
    m = _m(r"SELF-TEST PASS: bad held on all (\d+) gates, good\+BOM promoted, "
           r"(\d+) malformed variants held", out)
    s = _m(r"gate sweep \(enforcing\) over skills: promote (\d+)/(\d+), hold (\d+)/(\d+)", out)
    if not m or not s or not has_nonnegated_pass(out):
        return False, "", "no explicit gate_check 'SELF-TEST PASS: bad held on all <g> gates...' + enforcing sweep lines"
    gates, malformed = int(m.group(1)), int(m.group(2))
    promote, total, hold, total2 = (int(x) for x in s.groups())
    ok = (gates == 5 and malformed >= 11 and promote == 2
          and total == total2 == malformed + 3 and hold == total - 2)
    return (ok, f"gate_check self-test PASS ({gates} gates, {malformed} malformed held, sweep promote {promote}/{total})",
            f"gates={gates} malformed={malformed} sweep promote={promote}/{total} hold={hold}/{total2} "
            f"(need 5 gates, >=11 malformed, promote=2, total=malformed+3, hold=total-2)")


VALIDATORS = {name[2:]: fn for name, fn in list(globals().items())
              if name.startswith("v_") and callable(fn)}


def evaluate(rc, out, validator, ctx):
    """(ok, evidence, reason). Exit 0 alone never passes."""
    if rc != 0:
        tail = out.strip().splitlines()[-1][:140] if out.strip() else "(no output)"
        return False, "", f"exit {rc}: {tail}"
    if not out.strip():
        return False, "", "empty output (stub/silent checker)"
    bad = bad_tokens(out)
    if bad:
        return False, "", "; ".join(bad)
    return VALIDATORS[validator](out, ctx)


def evaluate_warn(rc, out, validator, ctx):
    """Log-only variant of evaluate(): same exit/empty/validator contract,
    but no generic bad_tokens scan -- gate_check's healthy self-test prints
    [FAIL] fixture lines, so that scan would warn forever and teach readers
    to ignore WARN. Each warn validator forbids its tool's own failure
    form instead. Result feeds WARN reporting only, never the exit code.
    """
    if rc != 0:
        tail = out.strip().splitlines()[-1][:140] if out.strip() else "(no output)"
        return False, "", f"exit {rc}: {tail}"
    if not out.strip():
        return False, "", "empty output (stub/silent checker)"
    return VALIDATORS[validator](out, ctx)


def child_env():
    env = dict(os.environ)
    env["HOME"] = str(HOME_DIR)            # fake HOME cannot redirect checkers
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONSTARTUP", None)
    env.pop("PYTHONHOME", None)
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"  # parallel checkers: no __pycache__ races/writes
    return env


def run_one(name, argv, validator, marker, ctx, warn=False):
    """(ok, evidence, reason) for one checker, with stub tripwires."""
    path = WS / argv[0]
    try:
        resolved = path.resolve()
    except Exception as e:
        return False, "", f"checker path unresolvable: {e}"
    if not resolved.is_relative_to(WS):
        return False, "", f"checker escapes workspace tree: {resolved}"
    if not resolved.is_file():
        return False, "", f"checker missing: {argv[0]}"
    if resolved.stat().st_size < 200:
        return False, "", f"checker suspiciously small ({resolved.stat().st_size}B, stub?): {argv[0]}"
    if marker not in resolved.read_text(errors="ignore"):
        return False, "", f"checker does not reference its surface '{marker}' (stub?): {argv[0]}"
    try:
        r = subprocess.run([sys.executable, str(resolved)] + argv[1:],
                           capture_output=True, text=True, timeout=120,
                           cwd=str(WS), env=child_env())
    except Exception as e:  # checker itself broken = failure, never silent
        return False, "", f"checker crashed: {e}"
    ev = evaluate_warn if warn else evaluate
    return ev(r.returncode, r.stdout + r.stderr, validator, ctx)


def overall_code(failures, quick):
    if failures:
        return 1
    return 3 if quick else 0   # quick pass is incomplete, never a full pass


def run(checks, label="OVERALL", quick=False, warn_checks=WARN_CHECKS):
    ctx = live_context()
    failures = 0
    missing = missing_surfaces()
    surf_ok = not missing and ctx["live"] > 0
    print(f"{'PASS' if surf_ok else 'FAIL'} surfaces present: "
          f"{len(SURFACES) - len(missing)}/{len(SURFACES)} surfaces, live skills={ctx['live']}"
          + (f"; missing/empty: {missing}" if missing else "")
          + ("; no live skill dirs" if ctx["live"] == 0 else ""))
    if not surf_ok:
        failures += 1
        print("     fix: restore the named canonical surface(s); missing surfaces fail, never skip")
    # Checkers are independent subprocesses (read-only; self-test writes go
    # to unique tempdirs), so run them concurrently -- sequential sum was
    # the bottleneck. Results are consumed in declared order below, so
    # output, counts, and exit code are identical to the sequential gate.
    jobs = [(c, False) for c in checks] + [(c, True) for c in warn_checks]
    # Longest-first scheduling: retrieval+duplicates alone is ~60% of the
    # sequential sum, so start it first and let the rest overlap it;
    # results are restored to declared order before printing.
    order = sorted(range(len(jobs)),
                   key=lambda i: jobs[i][0][0] != "retrieval+duplicates")
    workers = max(1, min(8, len(jobs), os.cpu_count() or 2))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        done = list(pool.map(
            lambda i: run_one(jobs[i][0][0], jobs[i][0][1], jobs[i][0][3],
                              jobs[i][0][4], ctx, warn=jobs[i][1]), order))
    results = [None] * len(jobs)
    for i, r in zip(order, done):
        results[i] = r
    for (name, argv, fix, validator, marker), (ok, evidence, reason) in \
            zip(checks, results):
        print(f"{'PASS' if ok else 'FAIL'} {name}: {evidence if ok else reason}"[:220])
        if not ok:
            failures += 1
            print(f"     fix: {fix}")
    # Log-only: reported, never counted. warnings must not reach
    # overall_code -- a warn regression is visible, not blocking.
    warnings = 0
    for (name, argv, fix, validator, marker), (ok, evidence, reason) in \
            zip(warn_checks, results[len(checks):]):
        print(f"{'PASS' if ok else 'WARN'} {name}: "
              f"{evidence if ok else reason + ' (log-only, not blocking)'}"[:220])
        if not ok:
            warnings += 1
            print(f"     fix: {fix}")
    total = len(checks) + 1  # + surfaces line; warn checks excluded by design
    log_only = (f"; log-only {len(warn_checks) - warnings}/{len(warn_checks)} "
                f"pass, {warnings} warn")
    if failures:
        print(f"{label} FAIL ({failures} of {total} checks failed{log_only})")
    elif quick:
        print(f"{label} PASS-INCOMPLETE ({total}/{total} run checks; retrieval+duplicates skipped, exit 3{log_only})")
    else:
        print(f"{label} PASS ({total}/{total} checks{log_only})")
    return overall_code(failures, quick)


def self_test():
    """Prove the gate can fail: stubs, fake counts, negation, live genesis."""
    ctx = {"live": 56, "memory_chars": 100, "outcomes_rows": 36, "core_chars": 27779}
    cases = []  # (label, got_ok, want_ok)

    def ev(label, rc, out, validator, want):
        cases.append((label, evaluate(rc, out, validator, ctx)[0], want))

    ev("stub hello", 0, "hello\n", "skills", False)
    ev("stub bare PASS", 0, "PASS\n", "frontmatter", False)
    ev("stub PASS wrong count", 0, "PASS registry frontmatter: 999 skills in sync\n", "frontmatter", False)
    ev("real PASS+count", 0, "PASS registry frontmatter: 56 skills in sync\n", "frontmatter", True)
    ev("negated PASS", 0, "not PASS registry frontmatter: 56 skills in sync\n", "frontmatter", False)
    ev("PASS not verified", 0, "PASS registry frontmatter: 56 skills in sync not verified\n", "frontmatter", False)
    ev("waived PASS", 0, "PASS registry frontmatter: 56 skills in sync (waived)\n", "frontmatter", False)
    ev("PASS plus FAIL line, exit 0", 0,
       "PASS registry frontmatter: 56 skills in sync\nFAIL something\n", "frontmatter", False)
    ev("negated FAIL ok", 0,
       "no FAIL\nPASS registry frontmatter: 56 skills in sync\n", "frontmatter", True)
    ev("not a FAIL ok", 0,
       "not a FAIL\nPASS registry frontmatter: 56 skills in sync\n", "frontmatter", True)
    ev("FAIL after '0 errors,' not negated", 0,
       "PASS registry frontmatter: 56 skills in sync\n0 errors, FAIL broken skill\n",
       "frontmatter", False)
    ev("FAIL after 'no issues,' not negated", 0,
       "PASS registry frontmatter: 56 skills in sync\nno issues, FAIL broken skill\n",
       "frontmatter", False)
    ev("empty output", 0, "", "skills", False)
    ev("exit 1 with PASS", 1, "PASS registry frontmatter: 56 skills in sync\n", "frontmatter", False)
    ev("zero skills", 0, "0 skills, 0 issues\n", "skills", False)
    ev("memory fake chars", 0, "MEMORY.md chars=999 budget=22000 PASS\n", "memory", False)
    ev("memory real chars", 0, "MEMORY.md chars=100 budget=22000 PASS\n", "memory", True)
    ev("outcomes fake rows", 0, "999 rows, 0 errors, 0 warnings\n", "outcomes", False)
    ev("genesis live L-1 fails", 0, "skills=56 distribution=L-1=1 L0=41 L1=14\n", "conf_live", False)
    ev("genesis live clean", 0, "skills=56 distribution=L0=42 L1=14\n", "conf_live", True)
    ev("genesis live sum mismatch", 0, "skills=56 distribution=L0=10\n", "conf_live", False)
    ev("genesis live zero", 0, "skills=0 distribution=\n", "conf_live", False)
    ev("genesis quality invalid excluded", 0,
       "invalid_records_excluded=['x']\nskills_with_fitness=4 uses=10 successes=9 failures=1\n",
       "quality_live", False)
    ev("genesis quality clean", 0,
       "skills_with_fitness=4 uses=10 successes=9 failures=1\n", "quality_live", True)
    ev("hyphenated cause id not a hedge", 0,
       "unresolved={'x': ['medium-not-checked']}\n"
       "skills_with_fitness=4 uses=10 successes=9 failures=1\n", "quality_live", True)
    ev("eval claim selftest real", 0, "PASS eval_claim_check self-test 9/9\n", "eval_claim_selftest", True)
    ev("eval claim selftest shrunk", 0, "PASS eval_claim_check self-test 1/1\n", "eval_claim_selftest", False)
    ev("eval claim selftest partial", 0, "PASS eval_claim_check self-test 8/9\n", "eval_claim_selftest", False)
    ev("memory compression real", 0,
       "  MEMORY.md       100 chars\n  TOTAL 27,779 chars  (cap 36,000)\n"
       "  MEMORY.md cap 22,000; demotion target 14,000\n"
       "Hard gates: a=PASS; b=PASS; c=PASS; d=PASS\nRESULT: PASS\n",
       "memory_compression", True)
    ev("memory compression fake chars", 0,
       "  MEMORY.md       999 chars\nHard gates: a=PASS; b=PASS; c=PASS; d=PASS\nRESULT: PASS\n",
       "memory_compression", False)
    ev("memory compression gate vanished", 0,
       "  MEMORY.md       100 chars\n  TOTAL 27,779 chars  (cap 36,000)\n"
       "  MEMORY.md cap 22,000; demotion target 14,000\n"
       "Hard gates: a=PASS\nRESULT: PASS\n",
       "memory_compression", False)
    ev("doc ledger selftest real", 0, "self-test PASS doc_ledger 7/7: x\n", "doc_ledger_selftest", True)
    ev("doc ledger selftest shrunk", 0, "self-test PASS doc_ledger 2/2: x\n", "doc_ledger_selftest", False)
    ev("kernel tokens real", 0,
       "PASS kernel tokens: total=11053 budget=11500 MEMORY.md chars=100 listing_skills=116\n",
       "kernel_tokens", True)
    ev("kernel tokens over budget", 0,
       "PASS kernel tokens: total=99999 budget=11500 MEMORY.md chars=100 listing_skills=116\n",
       "kernel_tokens", False)
    ev("kernel tokens fake chars", 0,
       "PASS kernel tokens: total=100 budget=11500 MEMORY.md chars=999 listing_skills=116\n",
       "kernel_tokens", False)
    ev("kernel tokens stub", 0, "PASS\n", "kernel_tokens", False)
    ev("memory budget self-raised", 0,
       "MEMORY.md chars=100 budget=999999 PASS\n", "memory", False)
    ev("memory budget tightened ok", 0,
       "MEMORY.md chars=100 budget=15000 PASS\n", "memory", True)
    ev("kernel budget self-raised", 0,
       "PASS kernel tokens: total=11053 budget=999999 MEMORY.md chars=100 listing_skills=116\n",
       "kernel_tokens", False)
    ev("kernel total shrunk below core floor", 0,
       "PASS kernel tokens: total=100 budget=11500 MEMORY.md chars=100 listing_skills=116\n",
       "kernel_tokens", False)
    ev("compression caps self-raised", 0,
       "  MEMORY.md       100 chars\n  TOTAL 27,779 chars  (cap 999,999)\n"
       "  MEMORY.md cap 999,999; demotion target 14,000\n"
       "Hard gates: a=PASS; b=PASS; c=PASS; d=PASS\nRESULT: PASS\n",
       "memory_compression", False)
    ev("compression hot over pin, caps honest", 0,
       "  MEMORY.md       100 chars\n  TOTAL 50,000 chars  (cap 36,000)\n"
       "  MEMORY.md cap 22,000; demotion target 14,000\n"
       "Hard gates: a=PASS; b=PASS; c=PASS; d=PASS\nRESULT: PASS\n",
       "memory_compression", False)
    ev("compression caps unreported", 0,
       "  MEMORY.md       100 chars\n"
       "Hard gates: a=PASS; b=PASS; c=PASS; d=PASS\nRESULT: PASS\n",
       "memory_compression", False)
    ev("WARNING plus valid line", 0,
       "WARNING surface missing\n56 skills, 0 issues\n", "skills", False)
    ev("quality live inflated skills", 0,
       "skills_with_fitness=999 uses=10 successes=9 failures=1\n", "quality_live", False)
    ev("fitness backed exceeds used", 0,
       "fitness used=2/56 x verdict_backed=50/56\nPASS\n", "fitness", False)
    ev("retrieval shrunk 1/1", 0,
       "Recall@3 1/1=1.0\ncorpus: 5 files\nPASS x\nOVERALL PASS\n", "retrieval", False)
    ev("retrieval real 12/12", 0,
       "Recall@3 12/12=1.0\ncorpus: 87 files\n" + "PASS case\n" * 12 + "OVERALL PASS\n",
       "retrieval", True)
    ev("kernel listing below live", 0,
       "PASS kernel tokens: total=11053 budget=11500 MEMORY.md chars=100 listing_skills=1\n",
       "kernel_tokens", False)
    ev("conf selftest bare string", 0,
       "conformance selftest PASS L0-L2\n", "conf_selftest", False)
    ev("conf selftest real", 0,
       "conformance selftest PASS (L0-L2 + provenance L4 + stuffing/negation rejected)\n",
       "conf_selftest", True)
    ev("quality selftest bare string", 0, "quality selftest PASS\n", "quality_selftest", False)
    ev("quality selftest real", 0,
       "skills_with_fitness=4 uses=23 successes=10 failures=13\n"
       "reliability_candidates(>=5 uses)=[]\nquality selftest PASS\n",
       "quality_selftest", True)
    ev("genesis quality empty", 0,
       "skills_with_fitness=0 uses=0 successes=0 failures=0\n", "quality_live", False)

    def evw(label, rc, out, validator, want):
        cases.append((label, evaluate_warn(rc, out, validator, ctx)[0], want))

    evw("evidence gate selftest real", 0,
        "PASS case\n" * 18 + "SELF-TEST 18/18 pass\n",
        "evidence_gate_selftest", True)
    evw("evidence gate selftest shrunk", 0,
        "PASS case\nSELF-TEST 1/1 pass\n", "evidence_gate_selftest", False)
    evw("evidence gate selftest summary-only stub", 0,
        "SELF-TEST 18/18 pass\n", "evidence_gate_selftest", False)
    evw("evidence gate selftest FAIL case", 0,
        "PASS case\n" * 17 + "FAIL stale blocks\nSELF-TEST 17/18 pass\n",
        "evidence_gate_selftest", False)
    evw("revert log selftest real", 0,
        "PASS case\n" * 11 + "SELF-TEST 11/11 pass\n",
        "revert_log_selftest", True)
    evw("revert log selftest partial", 0,
        "PASS case\n" * 10 + "SELF-TEST 10/11 pass\n",
        "revert_log_selftest", False)
    evw("gate check selftest real (fixture FAIL lines ok)", 0,
        "  [FAIL] skill_md: trivial\n"
        "gate sweep (enforcing) over skills: promote 2/14, hold 12/14\n"
        "SELF-TEST PASS: bad held on all 5 gates, good+BOM promoted, "
        "11 malformed variants held without crashing\n",
        "gate_check_selftest", True)
    evw("gate check selftest SELF-TEST FAIL", 0,
        "SELF-TEST FAIL: sweep counts wrong\n", "gate_check_selftest", False)
    evw("gate check selftest shrunk malformed", 0,
        "gate sweep (enforcing) over skills: promote 2/5, hold 3/5\n"
        "SELF-TEST PASS: bad held on all 5 gates, good+BOM promoted, "
        "2 malformed variants held without crashing\n",
        "gate_check_selftest", False)
    evw("gate check selftest sweep inconsistent", 0,
        "gate sweep (enforcing) over skills: promote 2/99, hold 97/99\n"
        "SELF-TEST PASS: bad held on all 5 gates, good+BOM promoted, "
        "11 malformed variants held without crashing\n",
        "gate_check_selftest", False)
    evw("warn exit nonzero", 1, "SELF-TEST 18/18 pass\n",
        "evidence_gate_selftest", False)
    cases.append(("warn checks wired log-only",
                  len(WARN_CHECKS) == 3
                  and all(c[3] in VALIDATORS for c in WARN_CHECKS)
                  and not any(c[0] in [b[0] for b in CHECKS]
                              for c in WARN_CHECKS), True))
    cases.append(("warnings never block exit code",
                  overall_code(0, False) == 0 and overall_code(0, True) == 3,
                  True))

    ok, _, _ = run_one("missing", ["tools/does-not-exist.py"], "skills", "x", ctx)
    cases.append(("missing checker file", ok, False))
    cases.append(("fake HOME ignored in child env",
                  child_env()["HOME"] == str(HOME_DIR) and WS == pathlib.Path(__file__).resolve().parents[1], True))
    cases.append(("missing surface detected",
                  len(missing_surfaces([WS / "tools/does-not-exist-surface.md"])) == 1, True))
    cases.append(("quick pass code distinct", overall_code(0, True) == 3, True))
    cases.append(("full pass code", overall_code(0, False) == 0, True))
    cases.append(("quick fail code", overall_code(2, True) == 1, True))

    bad = [label for label, got, want in cases if got != want]
    for label in bad:
        print(f"FAIL self-test case: {label}")
    print(f"SELF-TEST {'PASS' if not bad else 'FAIL'} n={len(cases)} cases, {len(bad)} wrong")
    return 0 if not bad else 1


def main(argv):
    flags = argv[1:]
    unknown = [a for a in flags if a not in ("--quick", "--self-test")]
    if unknown:
        print(f"FAIL unknown flags: {unknown}")
        return 2
    if "--quick" in flags and "--self-test" in flags:
        print("FAIL --quick and --self-test are mutually exclusive")
        return 2
    if "--self-test" in flags:
        return self_test()
    if "--quick" in flags:
        checks = [c for c in CHECKS if c[0] != "retrieval+duplicates"]
        return run(checks, f"OVERALL QUICK ({len(checks)}/{len(CHECKS)} checkers)", quick=True)
    return run(CHECKS)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
