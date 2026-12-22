#!/usr/bin/env python3
"""Doc detail ledger (frontier-copy gap, lane17 2026-12-22).

Plain purpose: when answering from many files, prove what was read and stop
numbers/names/dates drifting in summary. Deterministic, stdlib only.

  build  files... --out DIR   -> DIR/coverage.md + DIR/ledger.jsonl
  verify --ledger ledger.jsonl --answer FILE
                               -> every number/date in the answer must appear
                                  verbatim in the ledger; exit 1 listing misses
  --self-test

Ledger rows: {kind: number|date|name|pair, value_verbatim, file, location,
quote, conflicts_with[]}. Binary/unknown files are listed unreadable in
coverage, never silently skipped (extract those with the documents skill
first, then feed the extracted text here). Duplicates (same sha256) are
read once, all paths cited.
"""
import argparse, hashlib, json, re, sys, tempfile
from collections import defaultdict
from pathlib import Path

TEXT_EXT = {".txt", ".md", ".csv", ".tsv", ".json", ".jsonl", ".log", ".py",
            ".html", ".xml", ".yaml", ".yml", ".toml", ".ini"}
# Fraction/ratio is one token (15/15 != 15 + 15: else 15/10 drift passes when
# 10 exists elsewhere); k/K/M suffix kept (14k != 14). Both proven live on
# ai-tasks-2026-12-22/REPORT.md, lane3 2026-12-22.
NUM = re.compile(r"(?<![\w.])-?\d+/\d+"
                 r"|(?<![\w.])-?\d{1,3}(?:,\d{3})+(?:\.\d+)?(?:%|[kKM](?![a-zA-Z]))?"
                 r"|(?<![\w.])-?\d+(?:\.\d+)?(?:%|[kKM](?![a-zA-Z]))?")
DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}[./]\d{1,2}[./]\d{2,4}\b")
NAME = re.compile(r"\b(?:[A-Z][a-z]+)(?: [A-Z][a-z]+)+\b")
PAIR = re.compile(r"^\s*[-*]?\s*([A-Za-z][\w /-]{1,40}?)\s*[:=]\s*(-?\d+/\d+|-?[\d.,]+(?:%|[kKM])?)\s*$")


def rows_for(path: Path, text: str):
    rows = []
    for i, line in enumerate(text.splitlines(), 1):
        loc, quote = f"line={i}", line.strip()[:120]
        if not quote:
            continue
        m = PAIR.match(line)
        if m:
            rows.append(dict(kind="pair", key=m.group(1).strip().lower(),
                             value_verbatim=m.group(2), file=str(path),
                             location=loc, quote=quote, conflicts_with=[]))
        date_spans = [m.span() for m in DATE.finditer(line)]
        for kind, rx in (("date", DATE), ("number", NUM), ("name", NAME)):
            for hit in rx.finditer(line):
                if kind == "number" and any(a <= hit.start() < b for a, b in date_spans):
                    continue
                rows.append(dict(kind=kind, value_verbatim=hit.group(),
                                 file=str(path), location=loc, quote=quote,
                                 conflicts_with=[]))
    return rows


def build(files, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    by_hash, coverage, all_rows = {}, [], []
    for f in files:
        p = Path(f)
        if not p.is_file():
            coverage.append((str(p), "missing", 0, "-")); continue
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        if digest in by_hash:
            coverage.append((str(p), f"duplicate of {by_hash[digest]}", 0, digest[:12])); continue
        by_hash[digest] = str(p)
        if p.suffix.lower() not in TEXT_EXT:
            coverage.append((str(p), "unreadable: extract to text first", 0, digest[:12])); continue
        try:
            text = p.read_text(encoding="utf-8", errors="strict")
        except UnicodeDecodeError:
            coverage.append((str(p), "unreadable: not utf-8 text", 0, digest[:12])); continue
        r = rows_for(p, text)
        all_rows += r
        coverage.append((str(p), "read", len(text.splitlines()), digest[:12]))
    # Contradictions: same pair key, differing verbatim values across rows.
    pairs = defaultdict(list)
    for r in all_rows:
        if r["kind"] == "pair":
            pairs[r["key"]].append(r)
    conflicts = 0
    for key, rs in pairs.items():
        if len({r["value_verbatim"] for r in rs}) > 1:
            conflicts += 1
            for r in rs:
                r["conflicts_with"] = [f"{o['file']}#{o['location']}={o['value_verbatim']}"
                                       for o in rs if o is not r]
    (out / "ledger.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in all_rows), encoding="utf-8")
    cov = ["# Coverage (skipped != absent)", "", "| file | status | lines | sha256[:12] |",
           "|---|---|---|---|"] + [f"| {a} | {b} | {c} | {d} |" for a, b, c, d in coverage]
    cov += ["", f"Ledger rows: {len(all_rows)}; conflicting keys: {conflicts} "
            "(see conflicts_with in ledger.jsonl; report both, never average)."]
    (out / "coverage.md").write_text("\n".join(cov) + "\n", encoding="utf-8")
    return coverage, all_rows, conflicts


def verify(ledger: Path, answer: Path):
    known = {json.loads(l)["value_verbatim"]
             for l in ledger.read_text(encoding="utf-8").splitlines() if l.strip()}
    text = answer.read_text(encoding="utf-8")
    claimed = [m.group() for m in DATE.finditer(text)]
    claimed += [m.group() for m in NUM.finditer(DATE.sub(" ", text))]
    misses = sorted({c for c in claimed if c not in known})
    return claimed, misses


def self_test():
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        (d / "a.md").write_text("Budget: 1200\nLaunch 2026-12-22, Hamudi Example paid 42.5%\n"
                                "Health 15/15, target 14k\nScore: 9/9\n")
        (d / "b.md").write_text("Budget: 1500\nOther file, 7 items\n")
        (d / "copy.md").write_text((d / "a.md").read_text())
        (d / "scan.pdf").write_bytes(b"%PDF-fake")
        cov, rows, conflicts = build([d/"a.md", d/"b.md", d/"copy.md", d/"scan.pdf", d/"gone.md"], d/"out")
        status = {Path(c[0]).name: c[1] for c in cov}
        assert status["a.md"] == "read" and status["b.md"] == "read", status
        assert status["copy.md"].startswith("duplicate"), status
        assert status["scan.pdf"].startswith("unreadable"), status
        assert status["gone.md"] == "missing", status
        assert conflicts == 1, conflicts  # Budget 1200 vs 1500
        vals = {(r["kind"], r["value_verbatim"]) for r in rows}
        assert ("date", "2026-12-22") in vals and ("number", "42.5%") in vals, vals
        assert ("number", "15/15") in vals and ("number", "14k") in vals, vals
        assert ("pair", "9/9") in vals, vals
        assert any(r["conflicts_with"] for r in rows)
        (d / "ans.md").write_text("Budget was 1200 on 2026-12-22.")
        _, misses = verify(d/"out/ledger.jsonl", d/"ans.md")
        assert misses == [], misses
        (d / "bad.md").write_text("Budget was 9999.")
        _, misses = verify(d/"out/ledger.jsonl", d/"bad.md")
        assert misses == ["9999"], misses
        # Fraction/suffix drift: components exist in ledger, compound must not.
        (d / "bad2.md").write_text("Health 15/9, target 14.")
        _, misses = verify(d/"out/ledger.jsonl", d/"bad2.md")
        assert misses == ["14", "15/9"], misses
    print("self-test PASS doc_ledger 9/9: dedup, unreadable, missing, conflict, "
          "verbatim rows, fraction+suffix tokens, verify pass, drift caught, "
          "fraction/suffix drift caught")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true")
    sub = ap.add_subparsers(dest="cmd")
    b = sub.add_parser("build"); b.add_argument("files", nargs="+"); b.add_argument("--out", required=True)
    v = sub.add_parser("verify"); v.add_argument("--ledger", required=True); v.add_argument("--answer", required=True)
    a = ap.parse_args(argv)
    if a.self_test:
        return self_test()
    if a.cmd == "build":
        cov, rows, conflicts = build(a.files, Path(a.out))
        print(f"{len(cov)} files, {len(rows)} ledger rows, {conflicts} conflicting keys -> {a.out}/coverage.md + ledger.jsonl")
        return 0
    if a.cmd == "verify":
        claimed, misses = verify(Path(a.ledger), Path(a.answer))
        if misses:
            print(f"FAIL: {len(misses)} number/date(s) in answer not verbatim in ledger: {', '.join(misses)}")
            return 1
        print(f"PASS: all {len(set(claimed))} distinct numbers/dates in answer are verbatim in ledger")
        return 0
    ap.print_help(); return 2


if __name__ == "__main__":
    sys.exit(main())
