#!/usr/bin/env python3
"""Deterministic hot-memory compression checker (read-only).

Measures, never edits:
- Hot tier size (MEMORY.md + AGENTS/SOUL/IDENTITY/USER.md) vs the caps in
  ~/workspace/capri-coordination/MEMORY-ARCHITECTURE.md
  (hot <=36k chars, MEMORY.md <=22k chars, demotion target MEMORY <=14k).
- MEMORY.md structure: per-section chars/bullets, bullet-length spread.
- Duplicate lines: exact normalized long lines (>=40 chars) inside
  MEMORY.md and across the hot tier (architecture gate: <=15), plus
  near-duplicate bullet pairs (token-set Jaccard >= 0.65) inside
  MEMORY.md and MEMORY bullets vs lines in the other hot files.
- Safe-demotion check: long bullets (>300 chars) preserved verbatim
  in a warm file (capri-coordination/**/WARM*.md or memory/topics/*.md)
  are the only ones demotable without first copying them to warm;
  all other long bullets are report-only excess.
- Stale/review flags (heuristics, not verdicts): volatile markers,
  superseded/closed wording, pinned volatile values (SHAs, #numbers,
  scores), dated vs undated bullets, oldest/newest bullet dates.
- Retrieval keywords: hit counts for a fixed stable-probe term list,
  top content words, bullets with no retrieval anchor (no date, no
  path/backtick pointer, no capitalized proper noun), and existence of
  every ~/... path MEMORY.md points at.
- Warm inventory: file count/size under workspace/capri-coordination/
  (metadata only; contents are not read).

Deterministic: sorted output, no randomness. The only time input is
--as-of (default: today, Europe/Berlin); pin it to reproduce a run.

Usage:
  python3 ~/workspace/tools/memory_compression_check.py [--json]
      [--as-of YYYY-MM-DD] [--home DIR] [--self-test]
  (--home defaults to the home containing this script's workspace/)
Exit: 0 = hard gates pass, 1 = a hard gate failed
      (hot/MEMORY cap, exact duplicates >15, missing pointed-to path),
      2 = usage/setup error. Warnings never fail the run.
"""
import argparse
import collections
import datetime
import json
import os
import pathlib
import re
import statistics
import sys
import tempfile

HOT_FILES = ["MEMORY.md", "AGENTS.md", "SOUL.md", "IDENTITY.md", "USER.md"]
HOT_CAP = 36_000
MEMORY_CAP = 22_000
MEMORY_TARGET = 14_000
DUP_GATE = 15
DUP_MIN_CHARS = 40
NEAR_DUP_JACCARD = 0.65
LONG_BULLET = 300
VERY_LONG_BULLET = 500

# Fixed stable-probe terms: topics a future session must be able to find
# in hot memory by keyword. Volatile values (SHAs, counts) are banned
# as probes by the architecture doc, so none appear here.
PROBES = [
    "Hamudi", "Capri", "Notion", "GitHub", "Genesis", "chess", "CTF",
    "XAUUSD", "Discord", "TikTok", "Vercel", "plain language", "token",
    "license", "fair-play", "Europe/Berlin", "warm", "ledger",
    "challenge", "evidence",
]

# (category, regex) stale/review heuristics. A hit means "a human should
# re-check this line someday", not "this line is wrong".
STALE_PATTERNS = [
    ("volatile/re-verify", r"volatile|re-verify|verify live|snapshot|as of"),
    ("open/owed/pending", r"\bopen\b|\bowed\b|pending|awaiting|not yet|remaining"),
    ("hedge-wording", r"unverified|waived|not run|author-reported"),
    ("closed/superseded", r"closed|superseded|do not resurface|thrown out|retired"),
    ("pinned SHA-like", r"\b[0-9a-f]{7,40}\b"),
    ("pinned #number", r"#\d+"),
    ("pinned score/count", r"score[^.\n]{0,20}\d|\b\d+/\d+\b"),
]

STOPWORDS = set(
    "the and for with that this from are was were has have had not but "
    "all any can her his its one our out who why how when what which "
    "into over under than then them they their there these those been "
    "being only also more most other some such than too very will "
    "would should could about after before between through during "
    "each per via use used using".split()
)

DATE_RE = re.compile(r"\b(20\d{2})-(\d{2})-(\d{2})\b")
PATH_RE = re.compile(r"~/[A-Za-z0-9_.\-/]+")
WORD_RE = re.compile(r"[A-Za-z][A-Za-z\-]{3,}")


def normalize(line):
    return re.sub(r"\s+", " ", line.strip().lstrip("-* ").lower())


def tokens(text):
    return set(WORD_RE.findall(text.lower()))


def bullet_lines(lines):
    """(lineno, text) for top-level '- ' bullets."""
    return [(i + 1, ln) for i, ln in enumerate(lines) if ln.startswith("- ")]


def parse_dates(text):
    """Valid YYYY-MM-DD dates in text; impossible dates are ignored,
    not a crash (a typo'd date in memory must not kill the check)."""
    out = []
    for y, m, d in DATE_RE.findall(text):
        try:
            out.append(datetime.date(int(y), int(m), int(d)))
        except ValueError:
            continue
    return out


def measure(home, as_of):
    hot = {}
    texts = {}
    for name in HOT_FILES:
        p = home / name
        if not p.is_file():
            return None, f"missing hot file: {p}"
        texts[name] = p.read_text(encoding="utf-8", errors="replace")
        t = texts[name]
        hot[name] = {
            "chars": len(t),
            "bytes": len(t.encode("utf-8")),
            "lines": t.count("\n") + (0 if t.endswith("\n") or not t else 1),
            "words": len(t.split()),
            "est_tokens_chars_div_4": round(len(t) / 4),
        }
    hot_total = sum(v["chars"] for v in hot.values())
    mem = texts["MEMORY.md"]
    lines = mem.splitlines()
    bullets = bullet_lines(lines)

    # Per-section structure.
    sections = []
    current = {"title": "(preamble)", "chars": 0, "lines": 0, "bullets": 0}
    for ln in lines:
        if ln.startswith("## "):
            sections.append(current)
            current = {"title": ln[3:].strip(), "chars": 0, "lines": 0, "bullets": 0}
        current["chars"] += len(ln) + 1
        current["lines"] += 1
        if ln.startswith("- "):
            current["bullets"] += 1
    sections.append(current)
    sections = [s for s in sections if s["lines"]]

    lengths = sorted(len(t) for _, t in bullets)
    def pct(p):
        if not lengths:
            return 0
        return lengths[min(len(lengths) - 1, int(p * len(lengths)))]
    bullet_stats = {
        "count": len(bullets),
        "median_chars": int(statistics.median(lengths)) if lengths else 0,
        "p90_chars": pct(0.90),
        "max_chars": lengths[-1] if lengths else 0,
        "over_300": sum(1 for n in lengths if n > LONG_BULLET),
        "over_500": sum(1 for n in lengths if n > VERY_LONG_BULLET),
        "excess_chars_over_300": sum(n - LONG_BULLET for n in lengths if n > LONG_BULLET),
        "longest": [
            {"line": no, "chars": len(t), "head": t[:90]}
            for no, t in sorted(bullets, key=lambda b: -len(b[1]))[:3]
        ],
    }

    # Exact duplicates (normalized, long lines only).
    def dup_scan(named_texts):
        seen = collections.defaultdict(list)
        for name, text in named_texts:
            for i, ln in enumerate(text.splitlines()):
                norm = normalize(ln)
                if len(norm) >= DUP_MIN_CHARS:
                    seen[norm].append(f"{name}:{i + 1}")
        groups = [
            {"locations": locs, "chars_each": len(norm), "head": norm[:90]}
            for norm, locs in seen.items() if len(locs) > 1
        ]
        groups.sort(key=lambda g: (-len(g["locations"]), g["head"]))
        extra = sum(len(g["locations"]) - 1 for g in groups)
        return {"groups": groups, "extra_copies": extra,
                "removable_chars": sum(g["chars_each"] * (len(g["locations"]) - 1)
                                       for g in groups)}

    dup_memory = dup_scan([("MEMORY.md", mem)])
    dup_hot = dup_scan([(n, texts[n]) for n in HOT_FILES])

    # Near-duplicate bullet pairs inside MEMORY.md.
    btoks = [(no, tokens(t), t) for no, t in bullets]
    near = []
    for i in range(len(btoks)):
        for j in range(i + 1, len(btoks)):
            a, b = btoks[i][1], btoks[j][1]
            if not a or not b:
                continue
            jac = len(a & b) / len(a | b)
            if jac >= NEAR_DUP_JACCARD:
                near.append({"lines": [btoks[i][0], btoks[j][0]],
                             "jaccard": round(jac, 3),
                             "head": btoks[i][2][:90]})
    near.sort(key=lambda x: (-x["jaccard"], x["lines"]))
    near_total = len(near)

    # Near-duplicates across the hot tier: MEMORY bullet vs any line in
    # AGENTS/SOUL/IDENTITY/USER.md (exact-dup scan alone misses these).
    cross_near = []
    for name in HOT_FILES[1:]:
        for i, ln in enumerate(texts[name].splitlines()):
            lt = tokens(ln)
            if not lt:
                continue
            for no, bt, _ in btoks:
                if not bt:
                    continue
                jac = len(bt & lt) / len(bt | lt)
                if jac >= NEAR_DUP_JACCARD:
                    cross_near.append({"memory_line": no,
                                       "other": f"{name}:{i + 1}",
                                       "jaccard": round(jac, 3)})
    cross_near.sort(key=lambda x: (-x["jaccard"], x["memory_line"], x["other"]))

    # Stale/review flags.
    stale = {}
    for cat, pat in STALE_PATTERNS:
        rx = re.compile(pat, re.IGNORECASE)
        hits = [no for no, t in bullets if rx.search(t)]
        stale[cat] = {"bullets": len(hits), "lines": hits[:12]}

    # Bullet dates.
    dated, undated, all_dates, latest = 0, [], [], []
    for no, t in bullets:
        ds = parse_dates(t)  # once per bullet (was up to 4x via dates_info)
        if ds:
            dated += 1
            all_dates.extend(ds)
            latest.append(max(ds))
        else:
            undated.append(no)
    dates_info = {
        "dated_bullets": dated,
        "undated_bullets": len(undated),
        "undated_lines": undated[:12],
        "oldest_date": min(all_dates).isoformat() if all_dates else None,
        "newest_date": max(all_dates).isoformat() if all_dates else None,
        "bullets_latest_date_over_30d_old": sum(
            1 for d in latest if (as_of - d).days > 30),
    }

    # Retrieval keywords.
    low = mem.lower()
    low_lines = [ln.lower() for ln in lines]  # was: lower() per term x line
    probes = {}
    for term in PROBES:
        t = term.lower()
        probes[term] = {
            "occurrences": low.count(t),
            "lines": sum(1 for ln in low_lines if t in ln),
        }
    missing_probes = [t for t, v in probes.items() if v["occurrences"] == 0]

    word_counts = collections.Counter(
        w for w in WORD_RE.findall(low) if w not in STOPWORDS)
    top_words = word_counts.most_common(15)

    def has_anchor(text):
        if DATE_RE.search(text) or "`" in text or "~/" in text:
            return True
        # Capitalized proper noun beyond the bullet's first word.
        body = text[2:]
        words = body.split()
        return any(w[:1].isupper() for w in words[1:])

    unanchored = [no for no, t in bullets if not has_anchor(t)]

    # Pointed-to paths must exist (trailing punctuation trimmed).
    pointed = sorted({m.rstrip(".,;:)`") for m in PATH_RE.findall(mem)})
    missing_paths = [p for p in pointed
                     if not (home / p[2:]).exists()]

    # Warm inventory (metadata only) + safe-demotion candidates, in ONE
    # scandir walk. Was: rglob("*") + rglob("WARM*.md") + a Path
    # relative_to() per file (~1.1k files) -- ~65% of measure() time,
    # growing with every coordination file ever written. Semantics kept:
    # symlinked dirs not descended, inventory excludes __pycache__ files
    # (demotion candidates do NOT -- WARM*.md under __pycache__ counted
    # before and still does), unreadable dirs skipped, largest ties break
    # by path descending, candidates sorted by full path string.
    warm_dir = home / "workspace" / "capri-coordination"
    warm = {"dir": str(warm_dir), "exists": warm_dir.is_dir()}
    warm_candidates = []  # full path strings, sorted below
    if warm["exists"]:
        sizes = []  # (bytes, relpath) inventory, __pycache__ excluded
        # Original filter was "__pycache__" not in p.parts, which also
        # excludes everything if an ancestor component matches.
        pycache_ancestor = "__pycache__" in warm_dir.parts
        stack = [(str(warm_dir), "", pycache_ancestor)]
        while stack:
            dirpath, rel, in_pycache = stack.pop()
            try:
                entries = list(os.scandir(dirpath))
            except OSError:
                continue
            for e in entries:
                erel = f"{rel}{e.name}"
                if e.name.startswith("WARM") and e.name.endswith(".md"):
                    warm_candidates.append(e.path)
                try:
                    if e.is_dir(follow_symlinks=False):
                        stack.append((e.path, erel + "/",
                                      in_pycache or e.name == "__pycache__"))
                    elif not in_pycache and e.is_file():
                        sizes.append((e.stat().st_size, erel))
                except OSError:
                    continue
        sizes.sort(reverse=True)
        warm.update({
            "files": len(sizes),
            # Path.suffix == ".md" (so ".md" itself does not count).
            "md_files": sum(1 for _, rel in sizes
                            if rel.rsplit("/", 1)[-1].rfind(".") > 0
                            and rel.endswith(".md")),
            "total_bytes": sum(s for s, _ in sizes),
            "largest": [{"path": rel, "bytes": s} for s, rel in sizes[:5]],
        })
        # Path ordering compares components, not the joined string
        # (WARM-x/ sorts before WARM-x.md); split-key preserves it.
        warm_candidates.sort(key=lambda p: tuple(p.split("/")))

    # Safe-demotion check: a long bullet may only be demoted (shortened
    # to a pointer in MEMORY.md) without loss if its exact text already
    # lives in a warm file. Anything else is report-only excess: copy
    # verbatim to warm first, verify, then demote (move != delete).
    warm_texts = {}
    topics = home / "memory" / "topics"
    if topics.is_dir():
        warm_candidates += [str(p) for p in sorted(topics.glob("*.md"))]
    for p in warm_candidates:
        pp = pathlib.Path(p)
        if pp.is_file():
            warm_texts[str(pp.relative_to(home))] = pp.read_text(
                encoding="utf-8", errors="replace")
    verbatim = []
    for no, t in bullets:
        if len(t) <= LONG_BULLET:
            continue
        hits = [name for name, txt in warm_texts.items() if t in txt]
        if hits:
            verbatim.append({"line": no, "chars": len(t), "files": hits,
                             "excess_over_300": len(t) - LONG_BULLET})
    demotion = {
        "warm_files_checked": sorted(warm_texts),
        "long_bullets": bullet_stats["over_300"],
        "verbatim_preserved_long_bullets": verbatim,
        "safely_demotable_excess_chars": sum(
            v["excess_over_300"] for v in verbatim),
        "report_only_long_bullets": bullet_stats["over_300"] - len(verbatim),
    }

    gates = {
        "memory_within_22k_cap": hot["MEMORY.md"]["chars"] <= MEMORY_CAP,
        "hot_within_36k_cap": hot_total <= HOT_CAP,
        "exact_dup_extra_copies_within_15": dup_hot["extra_copies"] <= DUP_GATE,
        "all_pointed_paths_exist": not missing_paths,
    }
    report = {
        "as_of": as_of.isoformat(),
        "hot_files": hot,
        "hot_total_chars": hot_total,
        "hot_cap_chars": HOT_CAP,
        "memory_cap_chars": MEMORY_CAP,
        "memory_target_chars": MEMORY_TARGET,
        "memory_chars_over_target": max(0, hot["MEMORY.md"]["chars"] - MEMORY_TARGET),
        "sections": sections,
        "bullets": bullet_stats,
        "duplicates_memory_only": dup_memory,
        "duplicates_across_hot": dup_hot,
        "near_duplicate_bullet_pairs": near[:10],
        "near_duplicate_total": near_total,
        "near_duplicates_across_hot": cross_near[:10],
        "near_duplicates_across_hot_total": len(cross_near),
        "demotion_safety": demotion,
        "stale_flags": stale,
        "bullet_dates": dates_info,
        "retrieval_probes": probes,
        "missing_probes": missing_probes,
        "top_content_words": top_words,
        "bullets_without_retrieval_anchor": {
            "count": len(unanchored), "lines": unanchored[:12]},
        "pointed_paths": {"total": len(pointed), "missing": missing_paths},
        "warm_coordination": warm,
        "hard_gates": gates,
        "hard_gates_pass": all(gates.values()),
    }
    return report, None


def render(r):
    h = r["hot_files"]
    out = []
    out.append(f"Memory compression check (as of {r['as_of']}, read-only)")
    out.append("")
    out.append("Hot tier (loaded every session):")
    for name in HOT_FILES:
        v = h[name]
        out.append(f"  {name:<14} {v['chars']:>7,} chars  {v['lines']:>4} lines  "
                   f"{v['words']:>5,} words  ~{v['est_tokens_chars_div_4']:,} tok (chars/4 est.)")
    out.append(f"  {'TOTAL':<14} {r['hot_total_chars']:>7,} chars  "
               f"(cap {r['hot_cap_chars']:,})")
    out.append(f"  MEMORY.md cap {r['memory_cap_chars']:,}; demotion target "
               f"{r['memory_target_chars']:,}; over target by "
               f"{r['memory_chars_over_target']:,} chars")
    out.append("")
    out.append("MEMORY.md sections:")
    for s in r["sections"]:
        out.append(f"  {s['title']:<28} {s['chars']:>7,} chars  "
                   f"{s['bullets']:>3} bullets / {s['lines']} lines")
    b = r["bullets"]
    out.append(f"Bullets: {b['count']}  median {b['median_chars']} chars  "
               f"p90 {b['p90_chars']}  max {b['max_chars']}  "
               f">300: {b['over_300']}  >500: {b['over_500']}  "
               f"excess over 300: {b['excess_chars_over_300']:,} chars")
    for item in b["longest"]:
        out.append(f"  longest L{item['line']} ({item['chars']} chars)")  # no bullet echo: surface words must not poison gate
    out.append("")
    dm, dh = r["duplicates_memory_only"], r["duplicates_across_hot"]
    out.append(f"Exact duplicate long lines: MEMORY-only extra copies "
               f"{dm['extra_copies']} ({dm['removable_chars']:,} removable chars); "
               f"across hot tier {dh['extra_copies']} (gate <= {DUP_GATE})")
    for g in dh["groups"][:5]:
        out.append(f"  dup x{len(g['locations'])} {g['locations']}: {g['head']}...")
    out.append(f"Near-duplicate bullet pairs (Jaccard >= {NEAR_DUP_JACCARD}): "
               f"{r['near_duplicate_total']} total, "
               f"{len(r['near_duplicate_bullet_pairs'])} shown (max 10)")
    for p in r["near_duplicate_bullet_pairs"][:5]:
        out.append(f"  L{p['lines'][0]}~L{p['lines'][1]} j={p['jaccard']}: {p['head']}...")
    out.append(f"Near-duplicates MEMORY vs other hot files: "
               f"{r['near_duplicates_across_hot_total']} total")
    for p in r["near_duplicates_across_hot"][:5]:
        out.append(f"  MEMORY L{p['memory_line']} ~ {p['other']} j={p['jaccard']}")
    dm_safe = r["demotion_safety"]
    out.append(f"Safe demotion: {len(dm_safe['verbatim_preserved_long_bullets'])}"
               f"/{dm_safe['long_bullets']} long bullets verbatim in warm "
               f"({len(dm_safe['warm_files_checked'])} warm files checked); "
               f"safely demotable excess {dm_safe['safely_demotable_excess_chars']:,} chars; "
               f"{dm_safe['report_only_long_bullets']} long bullets report-only "
               f"(copy verbatim to warm before any demotion)")
    for v in dm_safe["verbatim_preserved_long_bullets"][:5]:
        out.append(f"  verbatim L{v['line']} ({v['chars']} chars) in {v['files']}")
    out.append("")
    out.append("Stale/review flags (heuristic counts of bullets, not verdicts):")
    for cat, v in r["stale_flags"].items():
        out.append(f"  {cat:<24} {v['bullets']:>3} bullets  lines {v['lines']}")
    d = r["bullet_dates"]
    out.append(f"Bullet dates: {d['dated_bullets']} dated / {d['undated_bullets']} undated; "
               f"oldest {d['oldest_date']}, newest {d['newest_date']}, "
               f">30d since latest date: {d['bullets_latest_date_over_30d_old']}")
    out.append("")
    out.append("Retrieval probes (occurrences / lines in MEMORY.md):")
    out.append("  " + "  ".join(
        f"{t}={v['occurrences']}/{v['lines']}"
        for t, v in r["retrieval_probes"].items()))
    out.append(f"  missing probes: {r['missing_probes'] or 'none'}")
    out.append("Top content words: " + ", ".join(
        f"{w}:{n}" for w, n in r["top_content_words"]))
    ua = r["bullets_without_retrieval_anchor"]
    out.append(f"Bullets without retrieval anchor (no date/path/backtick/proper noun): "
               f"{ua['count']}  lines {ua['lines']}")
    pp = r["pointed_paths"]
    out.append(f"Pointed-to ~/ paths: {pp['total']} referenced, "
               f"missing: {pp['missing'] or 'none'}")
    w = r["warm_coordination"]
    if w["exists"]:
        out.append(f"Warm capri-coordination: {w['files']:,} files "
                   f"({w['md_files']:,} .md), {w['total_bytes']:,} bytes; largest:")
        for item in w["largest"]:
            out.append(f"  {item['bytes']:>9,}  {item['path']}")
    else:
        out.append(f"Warm capri-coordination: MISSING at {w['dir']}")
    out.append("")
    out.append("Hard gates: " + "; ".join(
        f"{k}={'PASS' if v else 'FAIL'}" for k, v in r["hard_gates"].items()))
    out.append("RESULT: " + ("PASS" if r["hard_gates_pass"] else "FAIL"))
    return "\n".join(out)


def self_test():
    """Plant known defects in a temp home; assert the checker finds them."""
    with tempfile.TemporaryDirectory() as td:
        home = pathlib.Path(td)
        dup = "- Hamudi prefers plain language first in every status report always"
        mem = "\n".join([
            "# MEMORY.md", "", "## Facts", "",
            dup,
            dup,  # exact duplicate
            "- Volatile score 84/100 pinned here, re-verify live (2026-01-01)",
            "- Pointer to ~/workspace/nope/missing.md for detail",
            "- a quiet undated note about nothing in particular at all here",
            "- typo date 2026-13-45 must not crash the checker at all here",
            "- " + "verbatim preserved long bullet for demotion safety. " * 8,
            "",
        ])
        (home / "MEMORY.md").write_text(mem, encoding="utf-8")
        for name in HOT_FILES[1:]:
            body = dup + "\n" if name == "SOUL.md" else "short\n"
            (home / name).write_text(f"# {name}\n{body}", encoding="utf-8")
        warm = home / "workspace" / "capri-coordination"
        warm.mkdir(parents=True)
        (warm / "a.md").write_text("x" * 100, encoding="utf-8")
        (warm / "WARM-DEMOTED.md").write_text(
            "- " + "verbatim preserved long bullet for demotion safety. " * 8
            + "\n", encoding="utf-8")
        r, err = measure(home, datetime.date(2026, 12, 22))
        assert err is None, err
        assert r["duplicates_memory_only"]["extra_copies"] == 1, r["duplicates_memory_only"]
        assert r["pointed_paths"]["missing"] == ["~/workspace/nope/missing.md"]
        assert r["stale_flags"]["volatile/re-verify"]["bullets"] == 1
        assert r["stale_flags"]["pinned score/count"]["bullets"] == 1
        assert r["bullet_dates"]["bullets_latest_date_over_30d_old"] == 1
        assert r["retrieval_probes"]["plain language"]["occurrences"] == 2
        assert "CTF" in r["missing_probes"]
        assert r["warm_coordination"]["files"] == 2
        assert r["near_duplicates_across_hot_total"] >= 1, r["near_duplicates_across_hot"]
        verb = r["demotion_safety"]["verbatim_preserved_long_bullets"]
        assert len(verb) == 1 and verb[0]["excess_over_300"] > 0, verb
        assert r["demotion_safety"]["report_only_long_bullets"] == 0
        assert r["hard_gates_pass"] is False  # missing pointed path must fail
    print("self-test PASS: planted duplicate, missing pointer, volatile/score "
          "flags, old/invalid dates, probe counts, cross-hot near-dup, "
          "verbatim-in-warm demotion safety all detected")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json", action="store_true", help="emit JSON instead of text")
    ap.add_argument("--as-of", default=None, help="YYYY-MM-DD (default today Europe/Berlin)")
    ap.add_argument("--home", default=None,
                    help="home dir containing MEMORY.md (default: script's home)")
    ap.add_argument("--self-test", action="store_true", help="run planted-defect self-test")
    args = ap.parse_args(argv)
    if args.self_test:
        return self_test()
    if args.as_of:
        try:
            as_of = datetime.date.fromisoformat(args.as_of)
        except ValueError:
            print(f"bad --as-of date: {args.as_of}", file=sys.stderr)
            return 2
    else:
        try:
            from zoneinfo import ZoneInfo
            as_of = datetime.datetime.now(ZoneInfo("Europe/Berlin")).date()
        except Exception:
            as_of = datetime.date.today()
    home = (pathlib.Path(args.home).expanduser() if args.home
            else pathlib.Path(__file__).resolve().parents[2])
    report, err = measure(home, as_of)
    if err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2) if args.json else render(report))
    return 0 if report["hard_gates_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
