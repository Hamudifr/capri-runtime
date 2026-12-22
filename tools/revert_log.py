#!/usr/bin/env python3
"""Append-only outcome / revert log (own code, stdlib only).

Pattern borrowed (not code) from lane02 presence trial: record what was
claimed and whether it survived, so a claim that was reverted before is
flagged when it comes back instead of being re-litigated from scratch.

Log format: JSON Lines, one record per line, opened only in append mode.
Each record carries a hash chain (prev_hash -> hash) so edits/truncation
of history are detectable via `verify`. Records are never rewritten.

Record fields:
  seq        int, 1-based position
  ts         ISO-8601 UTC timestamp (record time)
  claim      the claim text as stated
  fingerprint sha256 of the normalised claim
  verdict    accepted | verified | rejected | reverted | superseded
  revert_of  seq (int) or fingerprint (str) of the record this reverts, or null
  reason     free text, may be ""
  prev_hash  hash of previous record ("0"*64 for the first)
  hash       sha256 over the canonical record without this field

Flag rule: a new non-revert claim is FLAGGED if it repeats a previously
reverted claim, where "repeats" = same fingerprint, or token-Jaccard
>= 0.80 against the reverted claim's text. A revert record marks its
target claim (its own claim text and/or its revert_of target) as reverted.

Usage:
  revert_log.py --log outcomes.jsonl add --claim "..." --verdict verified [--reason ...]
  revert_log.py --log outcomes.jsonl add --claim "..." --verdict reverted --revert-of 3 --reason "..."
  revert_log.py --log outcomes.jsonl check --claim "..."   # exit 2 if flagged
  revert_log.py --log outcomes.jsonl list
  revert_log.py --log outcomes.jsonl verify
  revert_log.py --self-test
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

VERDICTS = ("accepted", "verified", "rejected", "reverted", "superseded")
SIMILARITY_THRESHOLD = 0.80
GENESIS = "0" * 64


def normalise(claim: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", claim.lower())).strip()


def fingerprint(claim: str) -> str:
    return hashlib.sha256(normalise(claim).encode()).hexdigest()


def tokens(claim: str) -> set[str]:
    return set(normalise(claim).split())


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _record_hash(rec: dict) -> str:
    body = {k: v for k, v in rec.items() if k != "hash"}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


class RevertLog:
    def __init__(self, path: str | Path):
        self.path = Path(path)

    def records(self) -> list[dict]:
        if not self.path.exists():
            return []
        out = []
        for i, line in enumerate(self.path.read_text().splitlines(), 1):
            if not line.strip():
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"corrupt log line {i}: {e}") from e
        return out

    def _reverted_claims(self, records: list[dict]) -> list[dict]:
        """Claims known to have been reverted, with the reverting record."""
        by_seq = {r["seq"]: r for r in records}
        by_fp: dict[str, dict] = {}
        for r in records:
            by_fp.setdefault(r["fingerprint"], r)
        reverted = []
        for r in records:
            if r["verdict"] != "reverted":
                continue
            targets = [r]  # the revert record's own claim text
            ref = r.get("revert_of")
            if isinstance(ref, int) and ref in by_seq:
                targets.append(by_seq[ref])
            elif isinstance(ref, str) and ref in by_fp:
                targets.append(by_fp[ref])
            for t in targets:
                reverted.append({
                    "claim": t["claim"],
                    "fingerprint": t["fingerprint"],
                    "reverted_by_seq": r["seq"],
                    "revert_reason": r.get("reason", ""),
                    "revert_ts": r["ts"],
                })
        return reverted

    def check(self, claim: str) -> dict:
        """Would this claim repeat a previously reverted one?"""
        records = self.records()
        fp, toks = fingerprint(claim), tokens(claim)
        hits = []
        seen = set()
        for rv in self._reverted_claims(records):
            sim = 1.0 if rv["fingerprint"] == fp else jaccard(toks, tokens(rv["claim"]))
            if sim >= SIMILARITY_THRESHOLD:
                key = (rv["reverted_by_seq"], rv["fingerprint"])
                if key not in seen:
                    seen.add(key)
                    hits.append({**rv, "similarity": round(sim, 3)})
        return {"claim": claim, "flagged": bool(hits), "matches": hits}

    def add(self, claim: str, verdict: str, revert_of=None, reason: str = "",
            ts: str | None = None) -> dict:
        if verdict not in VERDICTS:
            raise ValueError(f"verdict must be one of {VERDICTS}, got {verdict!r}")
        if not claim.strip():
            raise ValueError("claim must be non-empty")
        if verdict == "reverted" and revert_of is None and not reason:
            raise ValueError("a revert needs --revert-of and/or --reason")
        records = self.records()
        if isinstance(revert_of, int) and revert_of not in {r["seq"] for r in records}:
            raise ValueError(f"revert_of seq {revert_of} not in log")
        if isinstance(revert_of, str) and revert_of not in {r["fingerprint"] for r in records}:
            raise ValueError("revert_of fingerprint not in log")
        if ts is not None and records and ts < records[-1]["ts"]:
            raise ValueError("ts backdated before previous record")
        # Flag BEFORE appending, so a record never matches itself.
        flag = self.check(claim) if verdict != "reverted" else {
            "claim": claim, "flagged": False, "matches": []}
        rec = {
            "seq": len(records) + 1,
            "ts": ts or datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "claim": claim,
            "fingerprint": fingerprint(claim),
            "verdict": verdict,
            "revert_of": revert_of,
            "reason": reason,
            "prev_hash": records[-1]["hash"] if records else GENESIS,
        }
        rec["hash"] = _record_hash(rec)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:  # append-only
            f.write(json.dumps(rec, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())
        return {"record": rec, "flagged_repeat_of_reverted": flag["flagged"],
                "matches": flag["matches"]}

    def verify(self) -> dict:
        records = self.records()
        prev = GENESIS
        required = {"seq", "ts", "claim", "fingerprint", "verdict",
                    "revert_of", "reason", "prev_hash", "hash"}
        for i, r in enumerate(records, 1):
            if not isinstance(r, dict) or not required <= set(r):
                return {"ok": False, "error": f"record missing fields at line {i}"}
            if r["seq"] != i:
                return {"ok": False, "error": f"seq gap at line {i}: {r['seq']}"}
            if r["prev_hash"] != prev:
                return {"ok": False, "error": f"prev_hash mismatch at seq {i}"}
            if _record_hash(r) != r["hash"]:
                return {"ok": False, "error": f"hash mismatch at seq {i} (edited?)"}
            if fingerprint(r["claim"]) != r["fingerprint"]:
                return {"ok": False, "error": f"fingerprint mismatch at seq {i}"}
            prev = r["hash"]
        return {"ok": True, "records": len(records)}


def self_test() -> int:
    checks = []

    def ok(name, cond):
        checks.append((name, bool(cond)))
        print(f"{'PASS' if cond else 'FAIL'} {name}")

    with tempfile.TemporaryDirectory() as td:
        log = RevertLog(Path(td) / "outcomes.jsonl")

        # Clean case first: nothing reverted yet -> no flag.
        ok("clean: empty log does not flag",
           log.check("cache the tree hash in the ledger")["flagged"] is False)

        r1 = log.add("Cache the tree hash in the ledger", "verified",
                     reason="tests pass on current tree")
        ok("clean: first claim not flagged", r1["flagged_repeat_of_reverted"] is False)
        prefix = Path(log.path).read_bytes()

        r2 = log.add("Cache the tree hash in the ledger", "reverted",
                     revert_of=r1["record"]["seq"],
                     reason="stale hash after checkout edits; reverted in PR #999")
        ok("revert recorded with pointer+reason",
           r2["record"]["revert_of"] == 1 and "stale" in r2["record"]["reason"])

        # Reverted-then-repeated: exact repeat (case/punct variant) flags.
        r3 = log.add("cache the tree hash in the ledger!", "accepted")
        ok("repeat: exact repeat of reverted claim flagged",
           r3["flagged_repeat_of_reverted"] is True
           and r3["matches"][0]["reverted_by_seq"] == 2
           and "stale" in r3["matches"][0]["revert_reason"])

        # Near repeat (one word changed, Jaccard >= 0.8) flags via check.
        near = log.check("cache the tree hash in the ledger file")
        ok("repeat: near-repeat flagged by similarity",
           near["flagged"] is True and near["matches"][0]["similarity"] >= 0.8)

        # Clean case after a revert exists: unrelated claim does not flag.
        r4 = log.add("Add outcome digest to session start", "verified")
        ok("clean: unrelated claim not flagged",
           r4["flagged_repeat_of_reverted"] is False
           and log.check("Add outcome digest to session start")["flagged"] is False)

        # Append-only: earlier bytes are an untouched prefix; chain verifies.
        ok("append-only: original bytes are untouched prefix",
           Path(log.path).read_bytes().startswith(prefix))
        ok("verify: hash chain intact", log.verify() == {"ok": True, "records": 4})

        # Tamper evidence: editing history breaks verify (on a copy).
        tampered = Path(td) / "tampered.jsonl"
        lines = Path(log.path).read_text().splitlines()
        rec = json.loads(lines[1]); rec["reason"] = "rewritten"
        lines[1] = json.dumps(rec, sort_keys=True)
        tampered.write_text("\n".join(lines) + "\n")
        ok("verify: edited history detected",
           RevertLog(tampered).verify()["ok"] is False)

        # Guard rails.
        try:
            log.add("x", "reverted")
            ok("guard: bare revert rejected", False)
        except ValueError:
            ok("guard: bare revert rejected", True)
        try:
            log.add("x", "reverted", revert_of=999, reason="nope")
            ok("guard: dangling revert_of rejected", False)
        except ValueError:
            ok("guard: dangling revert_of rejected", True)

    passed = sum(c for _, c in checks)
    print(f"SELF-TEST {passed}/{len(checks)} pass")
    return 0 if passed == len(checks) else 1


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--log", default="outcomes.jsonl")
    p.add_argument("--self-test", action="store_true")
    sub = p.add_subparsers(dest="cmd")
    a = sub.add_parser("add"); a.add_argument("--claim", required=True)
    a.add_argument("--verdict", required=True, choices=VERDICTS)
    a.add_argument("--revert-of", default=None,
                   help="seq (int) or fingerprint of the reverted record")
    a.add_argument("--reason", default="")
    c = sub.add_parser("check"); c.add_argument("--claim", required=True)
    sub.add_parser("list"); sub.add_parser("verify")
    args = p.parse_args(argv)

    if args.self_test:
        return self_test()
    if not args.cmd:
        p.error("a subcommand or --self-test is required")
    log = RevertLog(args.log)
    try:
        if args.cmd == "add":
            ref = args.revert_of
            if ref is not None and ref.isdigit():
                ref = int(ref)
            out = log.add(args.claim, args.verdict, revert_of=ref, reason=args.reason)
            print(json.dumps(out, indent=2))
            if out["flagged_repeat_of_reverted"]:
                print("WARNING: repeats a previously reverted claim (see matches)",
                      file=sys.stderr)
            return 0
        if args.cmd == "check":
            out = log.check(args.claim)
            print(json.dumps(out, indent=2))
            return 2 if out["flagged"] else 0
        if args.cmd == "list":
            for r in log.records():
                print(f"#{r['seq']} {r['ts']} [{r['verdict']}] {r['claim']}"
                      + (f" (revert_of={r['revert_of']})" if r["revert_of"] is not None else "")
                      + (f" — {r['reason']}" if r["reason"] else ""))
            return 0
        if args.cmd == "verify":
            out = log.verify()
            print(json.dumps(out))
            return 0 if out["ok"] else 1
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
