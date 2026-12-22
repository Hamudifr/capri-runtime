#!/usr/bin/env python3
"""Measure resident context size (deterministic, chars/4 token approx).

Gated total = core injected files + an approximation of the skill listing
(name + description + path per skill, as shown in the prompt); --check
blocks when that exceeds --max-tokens (default 11500).

Known undercount, reported separately as ungated INFO (2026-12-22):
other files are also injected every turn (TOOLS.md, people/groups
INDEX.md, dreams alignment synthesis -- the last alone ~20k chars) and
system skills under /opt/muse/skills carry no frontmatter description,
so their listing rows use the title only while the prompt shows a long
registry description. True resident size is therefore well above the
gated total; redefining the budget to cover it is a deliberate decision,
not something this tool does silently.
Does not edit anything. Token estimate is chars/4 only -- a rough
yardstick for comparing sizes, not a real tokenizer count.
"""
import argparse, os, re, sys
from pathlib import Path

HOME = Path(__file__).resolve().parents[2]  # anchored, never $HOME
CORE = ["MEMORY.md", "SOUL.md", "IDENTITY.md", "USER.md", "AGENTS.md"]
# Also injected per turn but outside the gated budget definition.
UNGATED = ["TOOLS.md", "memory/people/INDEX.md", "memory/groups/INDEX.md",
           "dreams/alignment/derived/ALIGNMENT_SYNTHESIS.md"]
SKILL_DIRS = [HOME / "workspace/custom-skills", Path("/opt/muse/skills")]


def measure(text: str) -> dict:
    return {
        "chars": len(text),
        "bytes": len(text.encode("utf-8")),
        "words": len(text.split()),
        "lines": text.count("\n") + (1 if text and not text.endswith("\n") else 0),
        "tokens_est": round(len(text) / 4),
    }


def skill_description(skill_md) -> str:
    """First description-ish line: frontmatter description:, else first heading/line.

    Reads only the first 4000 chars (was: read_text() of the whole file,
    then slice -- ~1MB read across 114 skills to use ~15% of it)."""
    try:
        with open(skill_md, encoding="utf-8", errors="replace") as fh:
            head = fh.read(4000)
    except OSError:
        return ""
    m = re.search(r"^description:\s*(.+)$", head, re.MULTILINE)
    if m:
        return m.group(1).strip().strip('"').strip("'")
    for line in head.splitlines():
        line = line.strip().lstrip("#").strip()
        if line and line != "---" and not line.startswith(("name:", "description:", "<!--")):
            return line
    return ""


def skill_listing() -> tuple[str, int]:
    """Approximate prompt listing: '- name: description\\n  `path`' per skill."""
    rows = []
    for base in SKILL_DIRS:
        if not base.is_dir():
            continue
        # scandir+lexists, not Path.glob: glob's per-entry Path machinery
        # was ~1/4 of listing time. sorted(names) preserves sorted(glob)
        # order: Path ordering compares components, so the skill-dir name
        # is the deciding component. lexists keeps broken-symlink and
        # directory SKILL.md rows, whose description read then fails to "".
        try:
            names = [e.name for e in os.scandir(base)]
        except OSError:
            continue
        for name in sorted(names):
            skill_md = f"{base}/{name}/SKILL.md"
            if os.path.lexists(skill_md):
                rows.append(f"- {name}: {skill_description(skill_md)}\n  `{skill_md}`")
    return "\n".join(rows), len(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="kernel token measure/gate")
    ap.add_argument("--check", action="store_true", help="blocking gate: missing core or over budget exits 1")
    ap.add_argument("--max-tokens", type=int, default=11500)
    args = ap.parse_args(argv)
    rows, missing = [], []
    for name in CORE:
        p = HOME / name
        if not p.is_file() or p.stat().st_size == 0:
            missing.append(name)
        text = p.read_text(encoding="utf-8", errors="replace") if p.is_file() else ""
        rows.append((f"~/{name}", measure(text)))
    listing, n_skills = skill_listing()
    rows.append((f"skill listing ({n_skills} skills)", measure(listing)))
    total_chars = sum(r["chars"] for _, r in rows)
    total_tok = round(total_chars / 4)
    mem_chars = rows[0][1]["chars"]
    ungated = [(f"~/{n}", measure((HOME / n).read_text(encoding="utf-8", errors="replace")))
               for n in UNGATED if (HOME / n).is_file()]
    ungated_chars = sum(r["chars"] for _, r in ungated)
    true_tok = round((total_chars + ungated_chars) / 4)
    info = (f"INFO ungated injected: {ungated_chars} chars (~{round(ungated_chars/4)} tok) "
            f"in {len(ungated)} files; true resident >= ~{true_tok} tok "
            f"(listing is a lower bound: system-skill descriptions are title-only here)")
    if args.check:
        if missing:
            print(f"FAIL kernel tokens: missing/empty core files {missing}"); return 1
        if not (0 < total_tok <= args.max_tokens):
            print(f"FAIL kernel tokens: total={total_tok} budget={args.max_tokens}"); return 1
        print(f"PASS kernel tokens: total={total_tok} budget={args.max_tokens} "
              f"MEMORY.md chars={mem_chars} listing_skills={n_skills}")
        print(info)
        return 0
    print(f"{'item':<28} {'chars':>8} {'bytes':>8} {'words':>7} {'lines':>6} {'tok~c/4':>8} {'share':>6}")
    for label, r in rows:
        share = (100 * r["chars"] / total_chars) if total_chars else 0
        print(f"{label:<28} {r['chars']:>8} {r['bytes']:>8} {r['words']:>7} "
              f"{r['lines']:>6} {r['tokens_est']:>8} {share:>5.1f}%")
    print(f"{'TOTAL (core+listing)':<28} {total_chars:>8} {'':>8} {'':>7} {'':>6} "
          f"{total_tok:>8} {'100%':>6}")
    core_chars = sum(r["chars"] for _, r in rows[:-1])
    print(f"\nCore files only: {core_chars} chars, ~{round(core_chars/4)} tokens (chars/4)")
    print(f"Skill listing only: {rows[-1][1]['chars']} chars, "
          f"~{rows[-1][1]['tokens_est']} tokens (chars/4), {n_skills} skills")
    biggest = max(rows, key=lambda x: x[1]["chars"])
    print(f"Biggest single item: {biggest[0]} "
          f"({biggest[1]['chars']} chars, ~{biggest[1]['tokens_est']} tokens)")
    print("\nUngated but injected every turn (not in budget above):")
    for label, r in ungated:
        print(f"{label:<28} {r['chars']:>8} {r['bytes']:>8} {r['words']:>7} "
              f"{r['lines']:>6} {r['tokens_est']:>8}")
    print(info)
    if missing:
        print(f"missing/empty core files: {missing}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
