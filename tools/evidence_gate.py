#!/usr/bin/env python3
"""Tree-bound evidence gate: a claim is only as good as the exact files it cites.

Plain purpose (presence pattern, lane02-presence-trial 2026-12-22, adopted as
Capri's own code -- no upstream install/run): record a claim together with the
sha256 of the exact current contents of its evidence files. Later, verify
re-hashes those files in the current tree: allow only if every hash still
matches, block if any evidence changed (stale proof) or is missing. A test
pass recorded against yesterday's files can no longer vouch for today's.

What this is NOT: it does not run the check, judge the claim's truth, or prove
the evidence supports the claim. It binds proof to content, nothing more.
Advisory gate, not access control (same honest label as presence).

Relation to existing tools (checked 2026-12-22, no duplication):
- tools/doc_ledger.py        hashes files only to dedupe reads; proves an
                             answer's numbers appear in sources, not freshness.
- tools/eval_claim_check.py  recomputes pass^k / token claims from trial data.
- tools/genesis/claim_check.py  pre-spawn task dedup reservations ("claim" =
                             work reservation, not an evidence claim).
- tools/genesis/quality.py   counts distinct evidence entries per skill.
None binds a claim to exact file contents or blocks stale proof. This does.

Usage:
  evidence_gate.py record --root DIR --claim "tests pass" \
      --evidence src/a.py logs/test.log [--check "pytest -q"] \
      [--out record.json] [--ledger ledger.jsonl]
  evidence_gate.py verify --root DIR record.json
  evidence_gate.py verify-ledger --root DIR ledger.jsonl
  evidence_gate.py --self-test

Record JSON: {schema, claim, check, recorded_at, root_hint,
              evidence: [{path, sha256, size}], tree_digest}
Paths are stored relative to --root; tree_digest is sha256 over the
canonical JSON of every other record field (schema, claim, check,
recorded_at, root_hint, evidence incl. sizes), so hand-editing any of
them -- swapping the claim included -- fails the record's own digest.
Schema /1 bound only evidence lines and is refused: re-record.
Verify requires an explicit --root: the tree being checked against is
the verifier's choice, never the record's root_hint (kept, digest-bound,
as provenance only). --out/--ledger may not resolve onto an evidence
file (that would destroy the evidence just hashed).
Content-bound, not mtime-bound: touching a file does not stale it, editing
it does, restoring the exact bytes un-stales it.

Exit contract (same shape as eval_claim_check / genesis claim_check):
  0 = allow (all evidence present, hashes match current tree)
  1 = block (stale / missing / tampered / empty evidence)
  2 = could not record or check (usage, IO, path outside root) -- fail closed,
      never a silent allow.
Stdlib only. No network.
"""
import argparse
import hashlib
import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = "capri.evidence-gate/2"
LEGACY_SCHEMA = "capri.evidence-gate/1"  # claim unbound; refused, re-record
CHUNK = 1 << 20


class GateError(Exception):
    """Usage/IO failure: exit 2, fail closed."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def record_digest(schema, claim, check, recorded_at, root_hint,
                  evidence) -> str:
    """Digest over ALL record fields except tree_digest itself (C9-1).

    Canonical JSON (sorted keys, evidence sorted by path) so field order
    in the file does not matter, but any value change does.
    """
    payload = {
        "schema": schema, "claim": claim, "check": check,
        "recorded_at": recorded_at, "root_hint": root_hint,
        "evidence": sorted(evidence, key=lambda x: x["path"]),
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _rel_inside(root: Path, raw: str) -> Path:
    """Resolve raw (relative to root, or absolute) to a path inside root."""
    p = Path(raw)
    cand = p if p.is_absolute() else root / p
    cand = Path(os.path.normpath(cand))
    try:
        rel = cand.relative_to(root)
    except ValueError:
        raise GateError(f"evidence path outside root: {raw!r}")
    if str(rel) in ("", "."):
        raise GateError(f"evidence path is the root itself: {raw!r}")
    # Symlink escape: the real target must also stay inside the real root.
    if cand.exists():
        real_root = root.resolve()
        if real_root not in cand.resolve().parents and cand.resolve() != real_root:
            raise GateError(f"evidence path escapes root via symlink: {raw!r}")
    return rel


def record(root: Path, claim: str, evidence_paths, check=None) -> dict:
    if not claim or not claim.strip():
        raise GateError("claim must be non-empty")
    if not evidence_paths:
        raise GateError("at least one --evidence file is required "
                        "(a claim with no evidence is never recorded)")
    root = Path(os.path.normpath(root.absolute()))
    if not root.is_dir():
        raise GateError(f"root is not a directory: {root}")
    seen, seen_inodes, evidence = set(), set(), []
    for raw in evidence_paths:
        rel = _rel_inside(root, raw)
        key = rel.as_posix()
        if key in seen:
            raise GateError(f"duplicate evidence path: {key}")
        seen.add(key)
        full = root / rel
        if not full.is_file():
            raise GateError(f"evidence missing or not a regular file: {key}")
        st = full.stat()  # follows symlinks: alias of same inode (C9-6)
        inode = (st.st_dev, st.st_ino)
        if inode in seen_inodes:
            raise GateError(f"duplicate evidence file (same inode): {key}")
        seen_inodes.add(inode)
        evidence.append({"path": key, "sha256": sha256_file(full),
                         "size": st.st_size})
    evidence.sort(key=lambda e: e["path"])
    rec = {
        "schema": SCHEMA,
        "claim": claim.strip(),
        "check": check,
        "recorded_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "root_hint": str(root),
        "evidence": evidence,
    }
    rec["tree_digest"] = record_digest(
        rec["schema"], rec["claim"], rec["check"], rec["recorded_at"],
        rec["root_hint"], evidence)
    return rec


def verify(root: Path, rec) -> dict:
    """Return verdict dict; action allow|block. Pure re-hash of current tree."""
    def block(reason, **extra):
        return {"action": "block", "verified": False, "reason": reason, **extra}

    if not isinstance(rec, dict) or rec.get("schema") != SCHEMA:
        if isinstance(rec, dict) and rec.get("schema") == LEGACY_SCHEMA:
            return block("record schema /1 superseded (claim was not "
                         "digest-bound); re-record under /2")
        return block("record schema missing or unknown")
    claim = rec.get("claim")
    if not isinstance(claim, str) or not claim.strip():
        return block("record claim empty")
    if rec.get("check") is not None and not isinstance(rec.get("check"), str):
        return block("record check malformed")
    if not isinstance(rec.get("recorded_at"), str) or not rec["recorded_at"]:
        return block("record recorded_at malformed")
    if not isinstance(rec.get("root_hint"), str) or not rec["root_hint"]:
        return block("record root_hint malformed")
    evidence = rec.get("evidence")
    if not isinstance(evidence, list) or not evidence:
        return block("record has no evidence (missing evidence)")
    if set(rec) - {"schema", "claim", "check", "recorded_at", "root_hint",
                   "evidence", "tree_digest"}:
        return block("record has unknown keys")
    paths = [e.get("path") for e in evidence if isinstance(e, dict)]
    if len(paths) != len(evidence) or len(set(paths)) != len(paths) \
            or not all(isinstance(p, str) and p for p in paths):
        return block("record evidence malformed or duplicated")
    for e in evidence:
        if set(e) - {"path", "sha256", "size"}:
            return block(f"record evidence has unknown keys: {e.get('path')!r}")
        if not isinstance(e.get("sha256"), str) or len(e["sha256"]) != 64 \
                or any(c not in "0123456789abcdef" for c in e["sha256"]):
            return block(f"record evidence hash malformed: {e.get('path')!r}")
        if type(e.get("size")) is not int or e["size"] < 0:
            return block(f"record evidence size malformed: {e.get('path')!r}")
    if rec.get("tree_digest") != record_digest(
            rec["schema"], claim, rec.get("check"), rec["recorded_at"],
            rec["root_hint"], evidence):
        return block("record tree_digest mismatch (record was hand-edited)")

    root = Path(os.path.normpath(root.absolute()))
    if not root.is_dir():
        raise GateError(f"root is not a directory: {root}")
    stale, missing, seen_inodes = [], [], set()
    for e in evidence:
        try:
            rel = _rel_inside(root, e["path"])
        except GateError as exc:
            return block(str(exc))
        full = root / rel
        if not full.is_file():
            missing.append(e["path"])
            continue
        st = full.stat()
        inode = (st.st_dev, st.st_ino)
        if inode in seen_inodes:  # symlink/hardlink alias inflating count
            return block("duplicate evidence file (same inode): "
                         f"{e['path']}", claim=claim)
        seen_inodes.add(inode)
        if sha256_file(full) != e["sha256"] or st.st_size != e["size"]:
            stale.append(e["path"])
    if missing:
        return block("missing evidence", missing=missing, stale=stale,
                     claim=claim)
    if stale:
        return block("stale proof: evidence changed since claim was recorded",
                     stale=stale, claim=claim)
    return {"action": "allow", "verified": True,
            "reason": "all evidence present, hashes match current tree",
            "claim": claim, "evidence_files": len(evidence),
            "tree_digest": rec["tree_digest"]}


def _load_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise GateError(f"cannot read record {path}: {exc}")


def _root_arg(args) -> Path:
    """Explicit --root only (C9-2): never the record's root_hint, which is
    record-supplied input and could point verification at a lookalike tree."""
    if not args.root:
        raise GateError("verify requires explicit --root DIR (the record's "
                        "root_hint is provenance, not authority)")
    return Path(args.root)


def _refuse_dest_over_evidence(root: Path, rec, dest, label) -> None:
    """--out/--ledger must not land on an evidence file (C9-4), including
    via symlink/hardlink alias."""
    dest_path = Path(dest)
    resolved = dest_path.resolve()
    for e in rec["evidence"]:
        full = root / e["path"]
        if resolved == full.resolve() or (
                dest_path.exists() and full.exists()
                and os.path.samefile(dest_path, full)):
            raise GateError(f"{label} resolves onto evidence file "
                            f"{e['path']!r}; refusing to destroy evidence")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--self-test", action="store_true")
    sub = ap.add_subparsers(dest="cmd")

    r = sub.add_parser("record")
    r.add_argument("--root", default=".")
    r.add_argument("--claim", required=True)
    r.add_argument("--evidence", nargs="+", required=True)
    r.add_argument("--check", default=None,
                   help="descriptor of the check that produced the evidence "
                        "(recorded, never executed by this tool)")
    r.add_argument("--out", default=None)
    r.add_argument("--ledger", default=None,
                   help="append the record as one JSONL line")

    v = sub.add_parser("verify")
    v.add_argument("--root", default=None)
    v.add_argument("record")

    vl = sub.add_parser("verify-ledger")
    vl.add_argument("--root", default=None)
    vl.add_argument("ledger")

    args = ap.parse_args(argv)
    if args.self_test:
        return self_test()
    if not args.cmd:
        ap.print_usage(sys.stderr)
        return 2
    try:
        if args.cmd == "record":
            root = Path(os.path.normpath(Path(args.root).absolute()))
            rec = record(root, args.claim, args.evidence, args.check)
            # Validate destinations before writing anything (C9-4).
            if args.out:
                _refuse_dest_over_evidence(root, rec, args.out, "--out")
            if args.ledger:
                _refuse_dest_over_evidence(root, rec, args.ledger, "--ledger")
            if args.out and args.ledger and \
                    Path(args.out).resolve() == Path(args.ledger).resolve():
                raise GateError("--out and --ledger are the same file")
            if args.out:
                Path(args.out).write_text(json.dumps(rec, indent=2) + "\n",
                                           encoding="utf-8")
            if args.ledger:
                with open(args.ledger, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec) + "\n")
            print(json.dumps(rec, indent=2))
            return 0
        if args.cmd == "verify":
            root = _root_arg(args)
            rec = _load_json(Path(args.record))
            verdict = verify(root, rec)
            print(json.dumps(verdict, indent=2))
            return 0 if verdict["action"] == "allow" else 1
        if args.cmd == "verify-ledger":
            root = _root_arg(args)
            lines = Path(args.ledger).read_text(encoding="utf-8").splitlines()
            verdicts = []
            seen_records = set()
            for i, line in enumerate(lines, 1):
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    verdicts.append({"line": i, "action": "block",
                                     "reason": "unparseable ledger line"})
                    continue
                # Canonical-JSON dedup (C9-5): reserialization (spacing /
                # key order) of the same record is still a replay.
                canon = json.dumps(rec, sort_keys=True,
                                   separators=(",", ":"), ensure_ascii=False)
                if canon in seen_records:
                    verdicts.append({"line": i, "action": "block",
                                     "reason": "duplicate ledger record (replayed record)"})
                    continue
                seen_records.add(canon)
                verdicts.append({"line": i, **verify(root, rec)})
            allowed = sum(1 for x in verdicts if x["action"] == "allow")
            print(json.dumps({"records": len(verdicts), "allow": allowed,
                              "block": len(verdicts) - allowed,
                              "verdicts": verdicts}, indent=2))
            return 0 if verdicts and allowed == len(verdicts) else 1
    except GateError as exc:
        print(json.dumps({"action": "error", "reason": str(exc)}))
        return 2
    except (OSError, UnicodeDecodeError) as exc:
        # IO failure = "could not record/check" (exit 2), never a traceback
        # with exit 1 masquerading as "block" (C9-3).
        print(json.dumps({"action": "error", "reason": f"io error: {exc}"}))
        return 2
    return 2


def self_test() -> int:
    n = passed = 0

    def check(name, cond, detail=""):
        nonlocal n, passed
        n += 1
        passed += bool(cond)
        print(f"{'PASS' if cond else 'FAIL'} {name} {detail}".rstrip())

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "src").mkdir()
        (root / "src" / "a.py").write_text("print('v1')\n")
        (root / "test.log").write_text("3 passed\n")

        # 1 positive: record then verify unchanged tree -> allow
        rec = record(root, "tests pass", ["src/a.py", "test.log"], "pytest -q")
        v = verify(root, rec)
        check("positive allow", v["action"] == "allow" and v["verified"], v["reason"])
        def dg(r):
            return record_digest(r["schema"], r["claim"], r["check"],
                                 r["recorded_at"], r["root_hint"],
                                 r["evidence"])

        check("record binds hashes", len(rec["evidence"]) == 2
              and all(len(e["sha256"]) == 64 for e in rec["evidence"])
              and rec["tree_digest"] == dg(rec))

        # 2 mtime-only touch must NOT stale (content-bound)
        os.utime(root / "src" / "a.py", (1_000_000, 1_000_000))
        check("mtime touch still allows", verify(root, rec)["action"] == "allow")

        # 3 stale: edit evidence after recording -> block, naming the file
        (root / "src" / "a.py").write_text("print('v2')\n")
        v = verify(root, rec)
        check("stale blocks", v["action"] == "block" and v["stale"] == ["src/a.py"],
              v["reason"])

        # 4 restoring exact bytes un-stales
        (root / "src" / "a.py").write_text("print('v1')\n")
        check("restore exact bytes allows again",
              verify(root, rec)["action"] == "allow")

        # 5 missing evidence -> block
        (root / "test.log").unlink()
        v = verify(root, rec)
        check("missing blocks", v["action"] == "block"
              and v["missing"] == ["test.log"], v["reason"])
        (root / "test.log").write_text("3 passed\n")

        # 6 recording with missing evidence refuses (fail closed)
        try:
            record(root, "x", ["nope.py"])
            check("record missing refuses", False)
        except GateError:
            check("record missing refuses", True)

        # 7 empty evidence / empty claim refuse; empty-evidence record blocks
        for name, fn in [("record empty evidence refuses",
                          lambda: record(root, "x", [])),
                         ("record empty claim refuses",
                          lambda: record(root, "  ", ["test.log"]))]:
            try:
                fn(); check(name, False)
            except GateError:
                check(name, True)
        hollow = dict(rec, evidence=[])
        hollow["tree_digest"] = dg(hollow)
        check("verify empty-evidence record blocks",
              verify(root, hollow)["action"] == "block")

        # 8 hand-edited record (hash swapped, digest stale) -> block
        tampered = json.loads(json.dumps(rec))
        tampered["evidence"][0]["sha256"] = "0" * 64
        check("tampered record blocks",
              verify(root, tampered)["action"] == "block")

        # 9 path traversal / outside root refuses at record, blocks at verify
        try:
            record(root, "x", ["../outside.py"])
            check("record traversal refuses", False)
        except GateError:
            check("record traversal refuses", True)
        evil_ev = [{"path": "../outside.py", "sha256": "0" * 64, "size": 1}]
        evil = dict(rec, evidence=evil_ev)
        evil["tree_digest"] = dg(evil)
        check("verify traversal blocks", verify(root, evil)["action"] == "block")

        # 10 CLI end-to-end: record file -> verify exit 0; edit -> exit 1
        rec_path = root / "record.json"
        rc = main(["record", "--root", str(root), "--claim", "cli claim",
                   "--evidence", "src/a.py", "test.log",
                   "--out", str(rec_path)])
        check("cli record exit 0", rc == 0 and rec_path.is_file())
        check("cli verify exit 0 (allow)",
              main(["verify", "--root", str(root), str(rec_path)]) == 0)
        (root / "test.log").write_text("4 passed\n")
        check("cli verify exit 1 (stale)",
              main(["verify", "--root", str(root), str(rec_path)]) == 1)
        check("cli verify missing record exit 2",
              main(["verify", "--root", str(root),
                    str(root / "absent.json")]) == 2)

        # 11 ledger: one fresh + one stale record -> 1 allow / 1 block, exit 1
        (root / "test.log").write_text("3 passed\n")
        ledger = root / "ledger.jsonl"
        fresh = record(root, "fresh", ["test.log"])
        (root / "src" / "a.py").write_text("print('v3')\n")
        ledger.write_text(json.dumps(fresh) + "\n" + json.dumps(rec) + "\n")
        check("cli verify-ledger exit 1 (mixed)",
              main(["verify-ledger", "--root", str(root), str(ledger)]) == 1)

        # 12 C9-1: claim/check/recorded_at/root_hint swaps all block
        (root / "src" / "a.py").write_text("print('v1')\n")
        for name, mut in [
                ("claim swap blocks", {"claim": "PROD DEPLOY APPROVED"}),
                ("check swap blocks", {"check": "never-run"}),
                ("recorded_at swap blocks",
                 {"recorded_at": "2999-01-01T00:00:00Z"}),
                ("root_hint swap blocks", {"root_hint": "/tmp/lookalike"})]:
            swapped = dict(rec, **mut)
            check(name, verify(root, swapped)["action"] == "block")
        legacy = dict(rec, schema=LEGACY_SCHEMA)
        check("legacy /1 record blocks (re-record)",
              verify(root, legacy)["action"] == "block")

        # 13 C9-2: verify without explicit --root refuses (exit 2), even
        # though root_hint in the record points at the right tree
        check("cli verify without --root exit 2",
              main(["verify", str(rec_path)]) == 2)
        check("cli verify-ledger without --root exit 2",
              main(["verify-ledger", str(ledger)]) == 2)

        # 14 C9-3: IO errors exit 2, not traceback/exit 1
        check("cli verify-ledger missing file exit 2",
              main(["verify-ledger", "--root", str(root),
                    str(root / "absent.jsonl")]) == 2)
        check("cli record unwritable --out exit 2",
              main(["record", "--root", str(root), "--claim", "x",
                    "--evidence", "test.log",
                    "--out", str(root / "no-dir" / "r.json")]) == 2)

        # 15 C9-4: --out/--ledger onto evidence refuses, evidence intact
        before = (root / "test.log").read_text()
        check("cli record --out onto evidence exit 2",
              main(["record", "--root", str(root), "--claim", "x",
                    "--evidence", "test.log",
                    "--out", str(root / "test.log")]) == 2
              and (root / "test.log").read_text() == before)
        check("cli record --ledger onto evidence exit 2",
              main(["record", "--root", str(root), "--claim", "x",
                    "--evidence", "test.log",
                    "--ledger", str(root / "test.log")]) == 2
              and (root / "test.log").read_text() == before)

        # 16 C9-5: reserialized replay (key order/spacing) still blocks
        replay = root / "replay.jsonl"
        reserialized = json.dumps(
            dict(reversed(list(fresh.items()))), indent=1).replace("\n", " ")
        replay.write_text(json.dumps(fresh) + "\n" + reserialized + "\n")
        check("cli verify-ledger reserialized replay exit 1",
              main(["verify-ledger", "--root", str(root),
                    str(replay)]) == 1)

        # 17 C9-6: symlink alias is not a second evidence file
        try:
            os.symlink(root / "src" / "a.py", root / "alias.py")
            have_alias = True
        except OSError:
            have_alias = False
        if have_alias:
            try:
                record(root, "x", ["src/a.py", "alias.py"])
                check("record symlink-alias duplicate refuses", False)
            except GateError:
                check("record symlink-alias duplicate refuses", True)
            alias_ev = [dict(rec["evidence"][0]),
                        dict(rec["evidence"][0], path="alias.py")]
            alias_rec = dict(rec, evidence=alias_ev)
            alias_rec["tree_digest"] = dg(alias_rec)
            check("verify symlink-alias duplicate blocks",
                  verify(root, alias_rec)["action"] == "block")
        else:
            check("record symlink-alias duplicate refuses", False,
                  "symlink unsupported")
            check("verify symlink-alias duplicate blocks", False,
                  "symlink unsupported")

    print(f"SELF-TEST {passed}/{n} pass")
    return 0 if passed == n else 1


if __name__ == "__main__":
    sys.exit(main())
