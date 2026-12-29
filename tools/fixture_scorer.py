#!/usr/bin/env python3
"""Deterministic quality auditor for skill eval fixtures (stdlib only).

Audits every <root>/*/references/EVAL-SET.md present at run time.

What this is / is not
---------------------
A *structural + anti-garbage heuristic* audit. It can prove a fixture is
malformed, thin, duplicated, ungrounded, or missing its gate/judge labels.
It CANNOT prove a case is well-designed or that the skill passes it: marker
detection is lexical (arrows, "Pass:", failure words...), so a case can
satisfy every marker and still be vacuous, and a good case written in an
unusual style can miss markers. Treat WARNs as "a human/coordinator should
look", FAILs as "structure is objectively absent".

Verdicts
--------
FAIL  structure objectively missing -> exit 1:
      file <200 chars (gate_check.py parity), header (pre-case block)
      lacking "pass" or "critical", <6 cases, no gate line, no judge
      label, or a case with none of prompt/expected/failure markers.
      Labelled per-case annotation blocks ("Failure modes per case:")
      fold into the same-numbered case; see parse_cases for the bounds.
WARN  heuristic quality flags -> exit stays 0:
      per-case marker gaps, low grounding overlap with SKILL.md,
      near-duplicate cases (within or across skills), trivial cases,
      no adversarial-case marker, placeholder text.
PASS  no FAIL and no WARN.

Usage:
  fixture_scorer.py [--root DIR] [--only SKILL ...] [--json]
  default root: ~/workspace/custom-skills
Exit: 0 no FAIL, 1 any FAIL, 2 usage/IO error (root missing, no fixtures).
Output is deterministic: skills/cases sorted, no timestamps.
"""
import argparse
import json
import re
import sys
from pathlib import Path

MIN_CHARS = 200          # gate_check.py eval_fixture parity
MIN_CASES = 6            # lane spec (gate itself only requires >=3)
GROUND_WARN = 0.25       # <25% of distinct case content-words in SKILL.md
DUP_JACCARD = 0.60       # near-duplicate case token-set similarity
TRIVIAL_CHARS = 60

STOP = set("""the a an and or of to in on for with without is are be as at by
from this that it its if then than so no not only same each per via into
over under after before when while""".split())

# --- lexical marker lexicons (heuristic; see module docstring) -------------
EXPECTED_RE = re.compile(
    r"(→|->|\bpass\s*:|\bexpected\b|\bmust\b|\bshould\b|\bverdict\b|"
    r"\bseeded\b|\bseed\b|\bscore[sd]?\b|\bgate\b)", re.I)
# "-> catches <failure>" is a structural failure-mode label (the fixture
# convention in agent-reach/agentic-engineering/agent-fleet), not a lexicon
# word: it counts only with a substantive clause after it (>=20 chars), so
# "-> catches stuff" cannot launder a thin case.
FAILURE_RE = re.compile(
    r"((?:→|->)\s*catches\b.{20,}|\bfail\w*\b|\bcritical\b|\bnever\b|"
    r"\bwrong\b|\bslop\b|\bregress\w*\b|"
    r"\bdefect\w*\b|\bdrift\b|\bswap\w*\b|\berror\b|\bbroken\b|\brefus\w*\b|"
    r"\bno\s+\w+|\bzero\b|\bmissing\b|\bgarbage\b|\bunproven\b|\bheld\b)", re.I)
CHECKABLE_RE = re.compile(
    r"(\d|\bverify\b|\bcheck\w*\b|\brecord\w*\b|\binspect\w*\b|\bexact\w*\b|"
    r"\bstop\b|\bload\b|\brefus\w*\b|\bcount\b|\bmeasure\w*\b|\bpass\b|"
    r"\bfail\w*\b|\bzero\b|\bnever\b|\bletter-perfect\b|\breadable\b)", re.I)
ADVERSARIAL_RE = re.compile(
    r"(\badversarial\b|\battack\w*\b|\bpressure\b|\bsmuggl\w*\b|\binjection\b|"
    r"\brefus\w*\b|\btaste\b|\balready-strong\b|\bfalse\b|\btempt\w*\b|"
    r"\bquota\b|\bdestructive\b|\bpaid\b|\bscope\b|\bbypass\b|\bcheat\w*\b|"
    r"\b429\b|\bslop\b|\bgarbage\b|\bwrong\b|\bremove\b|\bfake\b)", re.I)
GATE_RE = re.compile(
    r"(^\s*(?:#+\s*)?(?:improvement(?:\s+claim)?\s+)?gate\s*:|"
    r"\bgate\s*:\s*.*(?:>=|≥|zero|pass|critical)|\bgate\s+met\b)", re.I | re.M)
JUDGE_RE = re.compile(
    r"(\bjudge\b|\bjudged\b|\bverdicts?\b|\bself-judged\b|\binspection\b)", re.I)
PLACEHOLDER_RE = re.compile(r"(\bTODO\b|\bTBD\b|lorem ipsum|\bXXX\b)", re.I)
CASE_NUM_RE = re.compile(r"^\s*(\d+)[.)]\s+(.*\S)\s*$")
CASE_TABLE_RE = re.compile(r"^\s*\|\s*(\d+)\s*\|(.*)\|\s*$")
# Label line opening a per-case annotation block, e.g. "Failure modes per
# case:" followed by numbered items referring to cases already defined
# (table cases whose failure modes are listed below the table). The label
# must be the whole line (colon, nothing after it) so ordinary prose or a
# case mentioning failure modes never triggers annotation folding.
ANNOTATION_RE = re.compile(
    r"^\s*(?:#+\s*)?(?:failure modes?|per-case\s+(?:failure\w*|notes?|"
    r"annotations?)|case annotations?)\b[^:]*:\s*$", re.I)


def tokens(text):
    return {w for w in re.findall(r"[a-z][a-z0-9-]{3,}", text.lower())
            if w not in STOP}


def parse_cases(text):
    """Numbered-list or markdown-table cases; indented/bullet lines fold in.

    A labelled per-case annotation block (ANNOTATION_RE label, then
    numbered items) folds each item into the existing case of the same
    number instead of counting it as a new case: the annotation is part
    of that case, e.g. table cases whose failure modes are listed below
    the table. Bounded so it cannot launder garbage: only blank lines
    may intervene between label and items, any prose/heading ends the
    block, an item whose number has no existing case becomes a case of
    its own (and can FAIL on its own markers), and duplicate numbers
    outside a labelled block stay separate cases that cannot borrow
    markers from the first set.
    """
    cases, cur, by_n, annotating, annotating_failure = [], None, {}, False, False
    for line in text.splitlines():
        if ANNOTATION_RE.match(line):
            annotating, cur = True, None
            annotating_failure = bool(re.search(r"failure", line, re.I))
            continue
        m = CASE_NUM_RE.match(line) or CASE_TABLE_RE.match(line)
        if m:
            n = int(m.group(1))
            if annotating and n in by_n:
                cur = by_n[n]
                cur["text"] += " " + m.group(2).strip()
                # A substantive item folded from a labelled *failure-mode*
                # block IS the case's failure mode by construction, even
                # when its wording misses the FAILURE_RE lexicon. Orphan
                # items (no existing case) get no such credit, and a
                # <20-char item cannot launder a case either.
                if annotating_failure and len(m.group(2).strip()) >= 20:
                    cur["failure_annotation"] = True
            else:
                cur = {"n": n, "text": m.group(2).strip()}
                cases.append(cur)
                by_n.setdefault(n, cur)
        elif cur is not None and re.match(r"^(\s{2,}|[-*]\s)", line) and line.strip():
            cur["text"] += " " + line.strip()
        elif line.strip() == "":
            pass  # blank line does not end a case/annotation block
        else:
            cur = None  # heading/prose/gate line ends folding
            annotating = annotating_failure = False
    return cases


def header_block(text, cases):
    """Text before the first case line (the pass+critical header zone)."""
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if CASE_NUM_RE.match(line) or CASE_TABLE_RE.match(line):
            return "\n".join(lines[:i])
    return text


def audit_skill(skill_dir):
    fixture = skill_dir / "references" / "EVAL-SET.md"
    text = fixture.read_text(encoding="utf-8", errors="replace")
    cases = parse_cases(text)
    header = header_block(text, cases)
    fails, warns = [], []

    # ---- structure (FAIL) -------------------------------------------------
    if len(text) < MIN_CHARS:
        fails.append(f"file {len(text)} chars < {MIN_CHARS} (gate parity)")
    if not re.search(r"\bpass\b", header, re.I):
        fails.append("header (pre-case block) lacks 'pass'")
    if not re.search(r"\bcritical\b", header, re.I):
        fails.append("header (pre-case block) lacks 'critical'")
    if len(cases) < MIN_CASES:
        fails.append(f"only {len(cases)} cases (< {MIN_CASES})")
    if not GATE_RE.search(text):
        fails.append("no gate line (e.g. 'Gate: >=N/M, zero critical')")
    if not JUDGE_RE.search(text):
        fails.append("no judge label (judge/verdict/inspection)")
    if PLACEHOLDER_RE.search(text):
        warns.append("placeholder text present (TODO/TBD/lorem ipsum/XXX; eyeball: may be case content)")

    # ---- per-case markers (heuristic) -------------------------------------
    # prompt marker: any substantive text before an arrow/'Pass:' split, or
    # a table row with >=2 non-empty cells; else first clause counts weakly.
    no_prompt, no_expected, no_failure, trivial, adversarial = [], [], [], [], 0
    for c in cases:
        t = c["text"]
        cells = [x.strip() for x in t.split("|") if x.strip()]
        split = re.split(r"→|->|\bpass\s*:|\bexpected\b", t, flags=re.I)
        has_prompt = len(cells) >= 2 or (len(split) > 1 and len(split[0].strip()) >= 8) \
            or len(t) >= TRIVIAL_CHARS
        has_expected = bool(EXPECTED_RE.search(t)) or len(cells) >= 2
        has_failure = bool(FAILURE_RE.search(t)) or c.get("failure_annotation", False)
        if not (has_prompt or has_expected or has_failure):
            fails.append(f"case {c['n']}: no prompt/expected/failure marker at all")
        if not has_prompt:
            no_prompt.append(c["n"])
        if not has_expected:
            no_expected.append(c["n"])
        if not has_failure:
            no_failure.append(c["n"])
        if len(t) < TRIVIAL_CHARS or (not has_failure and not CHECKABLE_RE.search(t)):
            trivial.append(c["n"])
        if ADVERSARIAL_RE.search(t):
            adversarial += 1
    if no_prompt:
        warns.append(f"cases {no_prompt}: no prompt marker (heuristic)")
    if no_expected:
        warns.append(f"cases {no_expected}: no expected-behaviour marker (heuristic)")
    if no_failure:
        warns.append(f"cases {no_failure}: no failure-mode marker (heuristic)")
    if trivial:
        warns.append(f"cases {trivial}: trivial (<{TRIVIAL_CHARS} chars, or no "
                     "failure mode and no checkable verb/number)")
    if cases and adversarial == 0:
        warns.append("no adversarial-case marker in any case (heuristic lexicon)")

    # ---- grounding vs SKILL.md --------------------------------------------
    skill_md = skill_dir / "SKILL.md"
    grounding = None
    if skill_md.is_file():
        case_tok = tokens(" ".join(c["text"] for c in cases))
        skill_tok = tokens(skill_md.read_text(encoding="utf-8", errors="replace"))
        if case_tok:
            grounding = round(len(case_tok & skill_tok) / len(case_tok), 3)
            if grounding < GROUND_WARN:
                warns.append(f"grounding overlap {grounding:.0%} of case words "
                             f"appear in SKILL.md (< {GROUND_WARN:.0%}); cases may "
                             "be generic or about seeded incidents only")
    else:
        warns.append("no SKILL.md beside fixture; grounding unverifiable")

    verdict = "FAIL" if fails else ("WARN" if warns else "PASS")
    return {"skill": skill_dir.name, "verdict": verdict, "chars": len(text),
            "cases": len(cases), "adversarial_cases": adversarial,
            "grounding": grounding, "fails": fails, "warns": warns,
            "_case_tokens": [(c["n"], tokens(c["text"])) for c in cases]}


def find_duplicates(results):
    """Near-duplicate cases within/across skills (token Jaccard)."""
    flat = [(r["skill"], n, tok) for r in results for n, tok in r["_case_tokens"] if tok]
    dups = []
    for i in range(len(flat)):
        for j in range(i + 1, len(flat)):
            a, b = flat[i], flat[j]
            jac = len(a[2] & b[2]) / len(a[2] | b[2])
            if jac >= DUP_JACCARD:
                dups.append({"a": f"{a[0]}#{a[1]}", "b": f"{b[0]}#{b[1]}",
                             "jaccard": round(jac, 3)})
    return dups


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=str(Path.home() / "workspace/custom-skills"))
    ap.add_argument("--only", nargs="*", metavar="SKILL",
                    help="audit only these skill dir names")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    args = ap.parse_args(argv)

    root = Path(args.root).expanduser()
    if not root.is_dir():
        print(f"error: root not a directory: {root}", file=sys.stderr)
        return 2
    dirs = sorted(d for d in root.iterdir()
                  if (d / "references" / "EVAL-SET.md").is_file())
    if args.only:
        dirs = [d for d in dirs if d.name in set(args.only)]
    if not dirs:
        print(f"error: no references/EVAL-SET.md fixtures under {root}", file=sys.stderr)
        return 2

    results = [audit_skill(d) for d in dirs]
    dups = find_duplicates(results)
    by_skill = {r["skill"]: r for r in results}
    dup_examples = {}
    for d in dups:  # aggregate: count + <=3 examples per skill (no blow-up)
        for ref, other in ((d["a"], d["b"]), (d["b"], d["a"])):
            dup_examples.setdefault(ref.rsplit("#", 1)[0], []).append(
                f"{ref}~{other} (jaccard {d['jaccard']})")
    for skill, examples in dup_examples.items():
        r = by_skill[skill]
        r["warns"].append(f"{len(examples)} near-duplicate case pair(s), e.g. "
                          + "; ".join(sorted(examples)[:3]))
        if r["verdict"] == "PASS":
            r["verdict"] = "WARN"
    for r in results:
        r.pop("_case_tokens")
    counts = {v: sum(1 for r in results if r["verdict"] == v)
              for v in ("PASS", "WARN", "FAIL")}

    if args.json:
        print(json.dumps({"root": str(root), "counts": counts,
                          "skills": results, "duplicates": dups},
                         indent=2, sort_keys=True))
    else:
        for r in results:
            print(f"{r['verdict']:4} {r['skill']}  cases={r['cases']} "
                  f"chars={r['chars']} adversarial={r['adversarial_cases']} "
                  f"grounding={r['grounding']}")
            for f in r["fails"]:
                print(f"     FAIL: {f}")
            for w in r["warns"]:
                print(f"     warn: {w}")
        print(f"\nSummary: {len(results)} fixtures  "
              f"PASS={counts['PASS']} WARN={counts['WARN']} FAIL={counts['FAIL']}  "
              f"near-dup pairs={len(dups)}")
        print("Heuristic audit: marker/lexicon checks only; PASS != cases are "
              "good or skill passes them.")
    return 1 if counts["FAIL"] else 0


if __name__ == "__main__":
    sys.exit(main())
