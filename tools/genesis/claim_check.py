#!/usr/bin/env python3
"""Pre-spawn cross-AI dedup (G-006): check task fingerprint vs local claim/ledger surfaces.
Usage: claim_check.py "<task words>" [--self-test]  Exit 1 = likely duplicate, name it.

Recall fix 2026-12-21 (was 2/6 known-done probes): the old matcher needed >=60%
exact tokens on ONE line of INDEX/FETCH-CORE/20 truncated REPORTs, so paraphrase,
verb forms (wire/wired), evidence spread over lines, and work recorded only in
MEMORY/topics (e.g. chess) all missed. Now: all REPORTs + MEMORY + topics,
light stemming + synonyms, generic verbs stopped, IDF-weighted best 3-line
window or discounted whole-file coverage, >=4 matched tokens (or all if fewer).
Precision guard: common-token co-occurrence (github+notion+sync) alone no longer
flags; a hit needs breadth of matched task vocabulary, not just a high ratio."""
import math, pathlib, re, sys
WS = pathlib.Path.home() / "workspace"
HOME = pathlib.Path.home()
STOP = {"the","a","and","to","of","for","in","on","with","capri","task","work",
        "build","copy","fix","make","create","add","update","check","improve",
        "write","plan","open","into","about","everywhere","all","new","use",
        "using","get","done","run","set","put"}
SYN = {"pr": {"pull", "request"}, "dup": {"duplicate"}, "dups": {"duplicate"},
       "repo": {"repository"}, "tb": {"tablebase"}}
def stem(w):
    if w.endswith("ss"):  # chess/lichess are nouns, not plurals
        return w
    for suf in ("ing", "edly", "ed", "es", "s"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            w = w[:-len(suf)]; break
    if len(w) > 3 and w.endswith("e"):
        w = w[:-1]
    return w
def tokens(t):
    out = set()
    for w in re.findall(r"[a-z0-9]+", t.lower()):
        if len(w) <= 2 or w in STOP:
            continue
        out.add(stem(w))
        for s in SYN.get(w, ()):
            out.add(stem(s))
    return out
def _excerpt(line, matched):
    line = line.strip()
    if len(line) <= 160:
        return line
    low = line.lower()
    pos = min([low.find(m) for m in matched if low.find(m) >= 0] or [0])
    start = max(0, pos - 40)
    return ("..." if start else "") + line[start:start + 157]
def check(task, surfaces):
    """Return [(surface, evidence_line, score)] sorted desc; [] = no duplicate."""
    tt = tokens(task)
    if not tt:
        return []
    docs = []
    df = {}
    for name, text in surfaces:
        lines = text.splitlines()
        lt = [tokens(l) for l in lines]
        dt = set().union(*lt) if lt else set()
        docs.append((name, lines, lt, dt))
        for w in dt:
            df[w] = df.get(w, 0) + 1
    n = len(docs)
    # Rare matched tokens are strong evidence; tokens absent everywhere are
    # weak negative evidence (paraphrase), so cap their weight.
    weight = {w: (0.6 if df.get(w, 0) == 0
                  else math.log((n + 1) / (df[w] + 1)) + 0.4) for w in tt}
    total = sum(weight.values())
    need = min(4, len(tt))
    hits = []
    for name, lines, lt, dt in docs:
        matched = tt & dt
        if len(matched) < need:
            continue
        file_cov = sum(weight[w] for w in matched) / total
        win_cov, evidence = 0.0, ""
        for i in range(len(lines)):
            wt = set().union(*lt[i:i + 3]) if lt[i:i + 3] else set()
            cov = sum(weight[w] for w in tt & wt) / total
            if cov > win_cov:
                win_cov = cov
                j = max(range(i, min(i + 3, len(lines))),
                        key=lambda k: sum(weight[w] for w in tt & lt[k]))
                evidence = _excerpt(lines[j], tt & lt[j])
        score = max(win_cov, 0.85 * file_cov)
        if score >= 0.5:
            hits.append((name, evidence, round(score, 2)))
    return sorted(hits, key=lambda h: -h[2])
def surfaces():
    out = []
    for p in [HOME / "MEMORY.md", WS / "capri-coordination/INDEX.md",
              WS / "FETCH-CORE.md"]:
        if p.exists():
            out.append((p.name, p.read_text(errors="ignore")))
    topics = HOME / "memory/topics"
    if topics.exists():
        for p in sorted(topics.glob("*.md")):
            out.append((f"topics/{p.name}", p.read_text(errors="ignore")))
    coord = WS / "capri-coordination"
    if coord.exists():  # all reports (~245KB total), not recent-20 truncated
        for p in sorted(coord.glob("*/REPORT.md")):
            out.append((p.parent.name, p.read_text(errors="ignore")[:30000]))
    return out
def self_test():
    cases = [
        # (task, surfaces, expect_hit) — synthetic, deterministic
        ("wire integration checker health gate",
         [("ledger", "wired integration checker into health gate done"),
          ("x", "unrelated chess")], True),
        ("build stockfish chess engine beat maximum bot",
         [("topics/chess.md", "Stockfish engine\nbeat Maximum bot\nchess")], True),
        ("genesis decay dedup merged pull request",
         [("r", "# Genesis decay+dedup\ndecay.py self-tests PASS, PR merged")], True),
        ("health gate kubernetes deployment checker",
         [("f", "health gate checker notes")], False),  # 3 common tokens only
        ("github notion sync grocery receipts",
         [("f", "github notion sync appended")], False),
        ("translate landlord email broken heating german",
         [("f", "broken heading fixed")], False),
    ]
    ok = True
    for task, surf, expect in cases:
        got = bool(check(task, surf))
        print(("PASS" if got == expect else "FAIL"), task, "hit" if got else "miss")
        ok = ok and got == expect
    print("self-test", "PASS" if ok else "FAIL")
    return 0 if ok else 1
def main():
    if "--self-test" in sys.argv:
        return self_test()
    if len(sys.argv) < 2:
        print(__doc__); return 2
    hits = check(sys.argv[1], surfaces())
    if hits:
        print("LIKELY DUPLICATE — cite/reuse instead of redoing:")
        for name, line, score in hits[:5]:
            print(f"- {name} ({score}): {line}")
        return 1
    print("no duplicate found in local surfaces (Notion claim check still owed for shared work)")
    return 0
if __name__ == "__main__":
    sys.exit(main())
