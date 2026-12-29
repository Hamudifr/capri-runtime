#!/usr/bin/env python3
"""batch_tool — own-code trial of the agy-fast *pattern* (no upstream code).

Batch many small agent operations into ONE local call, with capped output:
  batch_search : many grep-like queries, single walk over the roots
  read_slices  : many file line-ranges
  run_checks   : many argv commands concurrently, pass/fail summary

Stdlib only. Security: no eval, no shell anywhere (subprocess shell=False,
argv lists only, validated), output caps per item and in total, binary and
oversized files skipped, symlinked dirs not followed.

Usage:
  batch_tool.py all     < spec.json     # {"search":{...},"slices":[...],"checks":[...]}
  batch_tool.py search  < spec.json     # {"queries":[...],"roots":[...],...}
  batch_tool.py slices  < spec.json     # [{"path":..,"start":1,"end":40},...]
  batch_tool.py checks  < spec.json     # [["python3","--version"],...] or [{"name":..,"argv":[..]}]
  batch_tool.py selftest
Spec may also be passed with --spec FILE. Output is plain text (agent-readable).
Exit code: 0 ok; 1 if any check failed / selftest failed; 2 bad spec.
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import re
import subprocess
import sys
import tempfile
import time

# --- caps (hard ceilings; callers may ask for less, never more) -------------
MAX_QUERIES = 32
MAX_ROOTS = 16
MAX_HITS_PER_QUERY = 50
MAX_LINE_CHARS = 240
MAX_FILE_BYTES = 1_000_000
MAX_SLICES = 32
MAX_LINES_PER_SLICE = 200
MAX_CHECKS = 32
MAX_CHECK_OUTPUT_CHARS = 2_000
MAX_TOTAL_CHARS = 60_000
SKIP_DIRS = {".git", "__pycache__", "node_modules", ".venv", "venv"}


def _cap_total(text: str) -> str:
    if len(text) <= MAX_TOTAL_CHARS:
        return text
    return text[:MAX_TOTAL_CHARS] + f"\n...[truncated at {MAX_TOTAL_CHARS} chars]\n"


# --- batch_search -------------------------------------------------------------
def batch_search(queries, roots, *, regex=False, ignore_case=True,
                 max_hits=20, suffixes=None):
    """One walk, every file read once, all queries tested per line.

    Returns (text, stats). Queries are literal substrings unless regex=True
    (compiled with re; a bad pattern is reported, not raised)."""
    queries = [str(q) for q in list(queries)[:MAX_QUERIES] if str(q)]
    roots = [os.path.expanduser(str(r)) for r in list(roots)[:MAX_ROOTS]]
    max_hits = max(1, min(int(max_hits), MAX_HITS_PER_QUERY))
    flags = re.IGNORECASE if ignore_case else 0
    matchers, errors = [], []
    for q in queries:
        if regex:
            try:
                matchers.append(re.compile(q, flags).search)
            except re.error as e:
                matchers.append(None)
                errors.append(f"query {q!r}: bad regex: {e}")
        elif ignore_case:
            needle = q.lower()
            matchers.append(lambda line, n=needle: n in line.lower())
        else:
            matchers.append(lambda line, n=q: n in line)

    hits = [[] for _ in queries]
    counts = [0] * len(queries)
    files_scanned = 0
    for root in roots:
        paths = []
        if os.path.isfile(root):
            paths = [root]
        elif os.path.isdir(root):
            for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
                dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
                paths.extend(os.path.join(dirpath, f) for f in filenames)
        else:
            errors.append(f"root not found: {root}")
        for path in sorted(paths):
            if suffixes and not path.endswith(tuple(suffixes)):
                continue
            try:
                if os.path.getsize(path) > MAX_FILE_BYTES:
                    continue
                with open(path, "rb") as fh:
                    raw = fh.read()
            except OSError:
                continue
            if b"\x00" in raw[:4096]:
                continue  # binary
            files_scanned += 1
            text = raw.decode("utf-8", errors="replace")
            for lineno, line in enumerate(text.splitlines(), 1):
                for i, match in enumerate(matchers):
                    if match is not None and match(line):
                        counts[i] += 1
                        if len(hits[i]) < max_hits:
                            hits[i].append(
                                f"{path}:{lineno}: {line.strip()[:MAX_LINE_CHARS]}")

    out = [f"== search: {len(queries)} queries, {files_scanned} files scanned =="]
    out.extend(f"ERROR {e}" for e in errors)
    for q, qhits, total in zip(queries, hits, counts):
        shown = f", showing {len(qhits)}" if total > len(qhits) else ""
        out.append(f"-- {q!r}: {total} hits{shown}")
        out.extend(qhits)
    return _cap_total("\n".join(out) + "\n"), {
        "files_scanned": files_scanned, "counts": counts}


# --- read_slices --------------------------------------------------------------
def read_slices(slices):
    """slices: [{path, start, end}] 1-indexed inclusive. Returns (text, stats)."""
    out, ok = [], 0
    for spec in list(slices)[:MAX_SLICES]:
        path = os.path.expanduser(str(spec.get("path", "")))
        try:
            start = max(1, int(spec.get("start", 1)))
            end = int(spec.get("end", start + 39))
        except (TypeError, ValueError):
            out.append(f"== {path}: ERROR bad start/end ==")
            continue
        end = min(end, start + MAX_LINES_PER_SLICE - 1)
        try:
            with open(path, encoding="utf-8", errors="replace") as fh:
                lines = fh.read().splitlines()
        except OSError as e:
            out.append(f"== {path}:{start}-{end}: ERROR {e.strerror or e} ==")
            continue
        ok += 1
        body = lines[start - 1:end]
        out.append(f"== {path}:{start}-{start + len(body) - 1} "
                   f"(of {len(lines)} lines) ==")
        out.extend(f"{start + i}: {ln[:MAX_LINE_CHARS]}"
                   for i, ln in enumerate(body))
    return _cap_total("\n".join(out) + "\n"), {"slices_ok": ok}


# --- run_checks ---------------------------------------------------------------
def _run_one(spec, timeout):
    if isinstance(spec, dict):
        argv, name = spec.get("argv"), str(spec.get("name") or "")
    else:
        argv, name = spec, ""
    if (not isinstance(argv, (list, tuple)) or not argv
            or not all(isinstance(a, str) and a for a in argv)):
        return name or repr(spec), False, "invalid argv (need non-empty list of strings)"
    name = name or " ".join(argv)
    try:
        proc = subprocess.run(list(argv), shell=False, capture_output=True,
                              text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as e:
        return name, False, f"{type(e).__name__}: {e}"
    output = (proc.stdout + proc.stderr).strip()
    if len(output) > MAX_CHECK_OUTPUT_CHARS:
        output = output[:MAX_CHECK_OUTPUT_CHARS] + "\n...[truncated]"
    return name, proc.returncode == 0, output


def run_checks(checks, *, timeout=60, max_workers=8):
    """Run argv commands concurrently (shell=False). Returns (text, stats)."""
    checks = list(checks)[:MAX_CHECKS]
    timeout = max(1, min(int(timeout), 600))
    started = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(
            max_workers=max(1, min(int(max_workers), len(checks) or 1))) as pool:
        results = list(pool.map(lambda c: _run_one(c, timeout), checks))
    elapsed = time.perf_counter() - started
    passed = sum(1 for _, ok, _ in results if ok)
    out = [f"== checks: {passed}/{len(results)} passed in {elapsed:.2f}s =="]
    for name, ok, output in results:
        out.append(f"{'PASS' if ok else 'FAIL'} {name}")
        if output and not ok:  # keep passing checks terse; show failure detail
            out.extend(f"    {ln}" for ln in output.splitlines())
        elif output:
            out.append(f"    {output.splitlines()[0][:MAX_LINE_CHARS]}")
    return _cap_total("\n".join(out) + "\n"), {
        "passed": passed, "total": len(results), "elapsed_s": elapsed}


# --- combined / CLI -----------------------------------------------------------
def run_all(spec):
    parts, failed = [], False
    if spec.get("search"):
        s = spec["search"]
        text, _ = batch_search(s.get("queries", []), s.get("roots", []),
                               regex=bool(s.get("regex")),
                               ignore_case=s.get("ignore_case", True),
                               max_hits=s.get("max_hits", 20),
                               suffixes=s.get("suffixes"))
        parts.append(text)
    if spec.get("slices"):
        parts.append(read_slices(spec["slices"])[0])
    if spec.get("checks"):
        text, stats = run_checks(spec["checks"],
                                 timeout=spec.get("check_timeout", 60))
        parts.append(text)
        failed = stats["passed"] != stats["total"]
    return _cap_total("".join(parts)), failed


def selftest() -> int:
    checks = []
    with tempfile.TemporaryDirectory() as td:
        a = os.path.join(td, "a.md")
        b = os.path.join(td, "b.md")
        with open(a, "w") as fh:
            fh.write("Alpha evidence\nbeta line\ngamma EVIDENCE\n")
        with open(b, "w") as fh:
            fh.write("nothing here\nalpha again\n")
        text, stats = batch_search(["evidence", "alpha", "absent"], [td])
        checks.append(("search counts", stats["counts"] == [2, 2, 0]))
        checks.append(("search one walk", stats["files_scanned"] == 2))
        text, _ = batch_search(["a.*a"], [td], regex=True)
        checks.append(("search regex", "hits" in text))
        text, _ = batch_search(["("], [td], regex=True)
        checks.append(("bad regex reported not raised", "bad regex" in text))
        text, stats = read_slices([{"path": a, "start": 2, "end": 3},
                                   {"path": b, "start": 1, "end": 1},
                                   {"path": os.path.join(td, "nope"), "start": 1, "end": 2}])
        checks.append(("slices ok+error", stats["slices_ok"] == 2 and "ERROR" in text))
        checks.append(("slice content", "2: beta line" in text))
        text, stats = run_checks([
            ["python3", "-c", "print('hi')"],
            ["python3", "-c", "import sys; sys.exit(3)"],
            "echo shell-string-must-be-rejected",
            ["python3", "-c", "import time; time.sleep(0.3)"],
            ["python3", "-c", "import time; time.sleep(0.3)"],
        ])
        checks.append(("checks pass/fail", stats["passed"] == 3 and stats["total"] == 5))
        checks.append(("shell string rejected", "invalid argv" in text))
        checks.append(("checks concurrent (<0.55s for 2x0.3s sleeps)",
                       stats["elapsed_s"] < 0.55))
        text, failed = run_all({
            "search": {"queries": ["alpha"], "roots": [td]},
            "slices": [{"path": a, "start": 1, "end": 1}],
            "checks": [["python3", "--version"]]})
        checks.append(("run_all combined", not failed and "search:" in text
                       and "checks: 1/1" in text))
        big = os.path.join(td, "big.md")
        with open(big, "w") as fh:
            fh.write("x" * 500 + "\n")
        text, _ = read_slices([{"path": big, "start": 1, "end": 1}])
        checks.append(("line cap", max(len(ln) for ln in text.splitlines())
                       <= MAX_LINE_CHARS + 10))
    for name, ok in checks:
        print(f"{'PASS' if ok else 'FAIL'} {name}")
    print(f"selftest: {sum(ok for _, ok in checks)}/{len(checks)} passed")
    return 0 if all(ok for _, ok in checks) else 1


def main(argv) -> int:
    if len(argv) < 2 or argv[1] in ("-h", "--help"):
        print(__doc__)
        return 0
    cmd = argv[1]
    if cmd == "selftest":
        return selftest()
    if cmd not in ("all", "search", "slices", "checks"):
        print(f"unknown command: {cmd}", file=sys.stderr)
        return 2
    try:
        if len(argv) >= 4 and argv[2] == "--spec":
            with open(argv[3], encoding="utf-8") as fh:
                spec = json.load(fh)
        else:
            spec = json.load(sys.stdin)
    except (OSError, json.JSONDecodeError) as e:
        print(f"bad spec: {e}", file=sys.stderr)
        return 2
    if cmd == "all":
        text, failed = run_all(spec)
    elif cmd == "search":
        text, _ = batch_search(spec.get("queries", []), spec.get("roots", []),
                               regex=bool(spec.get("regex")),
                               ignore_case=spec.get("ignore_case", True),
                               max_hits=spec.get("max_hits", 20),
                               suffixes=spec.get("suffixes"))
        failed = False
    elif cmd == "slices":
        text, _ = read_slices(spec)
        failed = False
    else:
        text, stats = run_checks(spec)
        failed = stats["passed"] != stats["total"]
    sys.stdout.write(text)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
