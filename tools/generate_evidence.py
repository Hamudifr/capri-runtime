#!/usr/bin/env python3
"""Regenerate per-skill evidence.json from REAL existing records only.

Canonical sync path (lane01 2026-12-22; supersedes the dated
awesome-adopt-2026-12-22/lane05-evidence-gen copy, which never emitted the
gate half, so a verdict recorded in fitness.json never reached the gate).

Sources (read-only):
  tools/skill-data/capri-evolution/fitness.json    (fitness_log.py ledger)
  tools/skill-data/capri-evolution/outcomes.jsonl
  tools/skill-data/capri-evolution/sunset-state.json
  tools/skill-data/<skill>/evals.json              (if present)
  tools/skill-data/capri-quantum-control/feedback.json
  custom-skills/<skill>/SKILL.md                   (live-skill definition only)

Gate half: `verdict` / `real_uses` are copied ONLY from structured fitness
records (verdict_records[{by,date,result,skill,evidence,skill_md_sha256?}]
and real_uses[{date,task,outcome}]) via fitness_log.gate_evidence() -- the
one translation to gate vocabulary (positive->pass, negative->reject,
refine->refine; never "promote"). Aggregate counts (verdicts /
positive_verdicts) carry no by/date and are NEVER converted into a verdict:
no record at source = no verdict key, listed in absent_fields. capri-self
records are carried verbatim; gate_check.py decides promotion (capri-self
never promotes, a hash that no longer matches SKILL.md is stale and holds).
The hash is copied as recorded, never rebound to the current SKILL.md.
Gate records already present in a live evidence.json (e.g. the 47 real_uses
added 2026-12-22 outside fitness) are preserved and unioned with the fitness
records, deduped -- regeneration must never delete recorded evidence.

Every generated record is schema-validated with gate_check.validate_evidence
before writing; an invalid record refuses the whole run (nothing written),
so a bad source record can never half-sync. Writes are atomic per file.

Usage:
  generate_evidence.py [--skill NAME ...] [--generated-at ISO]
      regenerate live custom-skills/<skill>/evidence.json (default: all)
  generate_evidence.py --out DIR     stage into DIR/<skill>/evidence.json
  generate_evidence.py --check       report drift vs live (ignoring
                                     generated_at); exit 1 if any drift
  generate_evidence.py --self-test   synthetic sync/gate checks, no writes
"""
import argparse, datetime, importlib.util, json, os, pathlib, sys, tempfile
from zoneinfo import ZoneInfo

WS = pathlib.Path(__file__).resolve().parents[1]  # tools/ -> workspace/
SKILLS = WS / "custom-skills"
DATA = WS / "tools/skill-data"
SRC = {
    "fitness": "workspace/tools/skill-data/capri-evolution/fitness.json",
    "outcomes": "workspace/tools/skill-data/capri-evolution/outcomes.jsonl",
    "sunset": "workspace/tools/skill-data/capri-evolution/sunset-state.json",
    "quantum_feedback": "workspace/tools/skill-data/capri-quantum-control/feedback.json",
    "evals": "workspace/tools/skill-data/<skill>/evals.json",
    "live_skill": "workspace/custom-skills/<skill>/SKILL.md (existence only)",
}


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fitness_log = _load_module("fitness_log", WS / "tools/genesis/fitness_log.py")
gate_check = _load_module("gate_check", WS / "tools/gate_check.py")


def live_skills():
    return sorted(p.name for p in SKILLS.iterdir() if p.is_dir()
                  and not p.name.startswith(("_", ".")) and (p / "SKILL.md").is_file())


def load():
    # Strict ledger load: duplicate keys, alias splits, malformed counts or
    # verdict_records refuse here, before anything is generated.
    fitness = fitness_log.load_ledger(
        (DATA / "capri-evolution/fitness.json").read_text())
    outcomes = [json.loads(l) for l in
                (DATA / "capri-evolution/outcomes.jsonl").read_text().splitlines() if l.strip()]
    sunset = json.loads((DATA / "capri-evolution/sunset-state.json").read_text())
    feedback = json.loads((DATA / "capri-quantum-control/feedback.json").read_text())
    return fitness, outcomes, sunset, feedback


def build(skill, fitness, outcomes, sunset, feedback, generated_at, existing=None):
    f = fitness.get(skill)                      # None = no ledger entry at all
    if f is not None:
        fitness_log._validate_records(skill, f)  # by/date/result/skill/hash shape
    outs = [o for o in outcomes if o.get("skill") == skill]
    eval_path = DATA / skill / "evals.json"
    evals = json.loads(eval_path.read_text()) if eval_path.is_file() else None
    sun = sunset.get(skill) or (sunset.get("_exempt") or {}).get(skill)
    qfb = (feedback.get("feedback") or {}).get(skill)
    # Gate half, from structured records only; {} fields omitted when absent.
    gate = fitness_log.gate_evidence(f) if f else {}
    if existing is not None and existing.get("skill") not in (None, skill):
        raise ValueError(f"existing evidence.json claims skill "
                         f"{existing.get('skill')!r} != {skill!r}: refusing replay")
    preserved = {}
    for key in ("real_uses", "verdict"):
        old = (existing or {}).get(key)
        old = old if isinstance(old, list) else ([old] if isinstance(old, dict) else [])
        from_fitness = {json.dumps(r, sort_keys=True)
                        for r in gate.get(key) or []}
        merged, seen = [], set()
        for rec in old + list(gate.get(key) or []):
            canon = json.dumps(rec, sort_keys=True)
            if canon not in seen:
                seen.add(canon)
                merged.append(rec)
        if merged:
            gate[key] = merged
            # Only records fitness does not already carry count as preserved,
            # so provenance is stable across regenerations (idempotent).
            preserved[key] = any(json.dumps(r, sort_keys=True) not in from_fitness
                                 for r in old)

    def g(key):                                 # recorded value or None (absent)
        return f.get(key) if f else None

    causes = g("failure_causes") or {}
    absent = []
    def need(name, present):
        if not present:
            absent.append(name)
    need("fitness_entry", f is not None)
    need("fitness.evidence_strings", bool(g("evidence")))
    need("fitness.failure_causes", bool(causes))
    need("fitness.tokens", g("tokens") is not None)
    need("fitness.first_seen", g("first_seen") is not None)
    need("fitness.last_used", g("last_used") is not None)
    need("verdict", "verdict" in gate)          # no verdict_record at source
    need("real_uses", "real_uses" in gate)
    need("outcomes", bool(outs))
    need("evals", evals is not None)
    need("sunset", sun is not None)
    need("quantum_feedback", qfb is not None)

    uses, verdicts = g("uses"), g("verdicts")
    doc = {
        "schema_version": 2,
        "skill": skill,
        "generated_at": generated_at,
        "generated_by": "tools/generate_evidence.py",
        "live_skill": True,
        "fitness": None if f is None else {
            "uses": uses, "successes": g("successes"), "failures": g("failures"),
            "verdicts": verdicts, "positive_verdicts": g("positive_verdicts"),
            "tokens": g("tokens"), "first_seen": g("first_seen"),
            "last_used": g("last_used"),
            "evidence_strings": g("evidence") or [],
            "failure_causes": causes,
            "legacy_evidence_missing": g("legacy_evidence_missing"),
        },
        "outcomes": outs,                       # verbatim records, separate ledger
        "evals": evals,
        "sunset": sun,
        "quantum_feedback": qfb,
        "derived": {                            # computed from recorded numbers only
            "verdict_backed": bool(verdicts),
            "success_rate": (round(g("successes") / uses, 4)
                             if uses else None),
            "repeat_mistakes": sum(c.get("recurrences", 0) for c in causes.values())
                               if causes else None,
            "unresolved_causes": sorted(k for k, c in causes.items()
                                        if not c.get("resolved_by")) if causes else None,
        },
        "absent_fields": absent,                # null/absent above = not in records
        "provenance": {
            "fitness": SRC["fitness"] if f is not None else None,
            "verdict": _gate_src("verdict", gate, preserved, f),
            "real_uses": _gate_src("real_uses", gate, preserved, f),
            "outcomes": SRC["outcomes"] if outs else None,
            "evals": SRC["evals"].replace("<skill>", skill) if evals else None,
            "sunset": SRC["sunset"] if sun else None,
            "quantum_feedback": SRC["quantum_feedback"] if qfb is not None else None,
            "live_skill": SRC["live_skill"].replace("<skill>", skill),
            "derived": "computed by generator from the recorded fields above; no external data",
        },
        "notes": "No proof invented: absent_fields are gaps in the records, not zeroes. "
                 "Fitness/outcomes counts not merged (separate ledgers). "
                 "verdict/real_uses copied only from structured fitness records; "
                 "aggregate counts never become a verdict.",
    }
    if "real_uses" in gate:
        doc["real_uses"] = gate["real_uses"]
    if "verdict" in gate:
        doc["verdict"] = gate["verdict"]
    return doc


def _gate_src(key, gate, preserved, f):
    if key not in gate:
        return None
    parts = []
    if preserved.get(key):
        parts.append("existing evidence.json (preserved)")
    if f and (f.get("verdict_records") if key == "verdict" else f.get("real_uses")):
        parts.append(SRC["fitness"] + (" verdict_records" if key == "verdict"
                                        else " real_uses"))
    return " + ".join(parts) or None


def build_all(skills, generated_at):
    fitness, outcomes, sunset, feedback = load()
    docs = {}
    for s in skills:
        path = SKILLS / s / "evidence.json"
        existing = json.loads(path.read_text()) if path.is_file() else None
        docs[s] = build(s, fitness, outcomes, sunset, feedback, generated_at,
                        existing=existing)
    bad = {s: gate_check.validate_evidence(d, s) for s, d in docs.items()}
    bad = {s: e for s, e in bad.items() if e}
    if bad:  # fail closed: write nothing, name every invalid record
        for s, errs in sorted(bad.items()):
            print(f"REFUSED {s}: " + "; ".join(errs), file=sys.stderr)
        raise SystemExit(1)
    return docs


def atomic_write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def self_test():
    """Synthetic: hamudi verdict syncs + promotes at the gate; capri-self
    syncs but never promotes; stale hash holds; aggregate-only invents
    nothing; a record for another skill refuses."""
    at = "2026-12-22T16:44:03+01:00"
    entry = {"skill": "fake-skill", "uses": 1, "successes": 1, "failures": 0,
             "verdicts": 1, "positive_verdicts": 1, "failure_causes": {},
             "evidence": ["hamudi said good on the real task"],
             "verdict_records": [{"by": "hamudi", "date": "2026-12-22",
                                  "result": "positive", "skill": "fake-skill",
                                  "task": "real task", "evidence": "hamudi said good",
                                  "skill_md_sha256": "a" * 64}],
             "real_uses": [{"date": "2026-12-22", "task": "real task",
                            "outcome": "success", "evidence": "hamudi said good"}]}
    doc = build("fake-skill", {"fake-skill": entry}, [], {}, {}, at)
    assert doc["verdict"] == [{"by": "hamudi", "date": "2026-12-22", "result": "pass",
                               "notes": "hamudi said good",
                               "skill_md_sha256": "a" * 64}], doc["verdict"]
    assert doc["real_uses"] == entry["real_uses"]
    assert gate_check.validate_evidence(doc, "fake-skill") == []
    ok, why = gate_check.check_verdict(doc, "evidence.json", [], "a" * 64)
    assert ok, why                                    # bound hamudi good promotes
    ok, why = gate_check.check_verdict(doc, "evidence.json", [], "b" * 64)
    assert not ok and "stale" in why, why             # SKILL.md changed: hold

    self_entry = json.loads(json.dumps(entry))
    self_entry["verdict_records"][0]["by"] = "capri-self"
    doc = build("fake-skill", {"fake-skill": self_entry}, [], {}, {}, at)
    assert doc["verdict"][0]["by"] == "capri-self"     # carried honestly...
    ok, why = gate_check.check_verdict(doc, "evidence.json", [], "a" * 64)
    assert not ok and "never promotes" in why, why    # ...but never promotes

    agg = {k: v for k, v in entry.items() if k not in ("verdict_records", "real_uses")}
    doc = build("fake-skill", {"fake-skill": agg}, [], {}, {}, at)
    assert "verdict" not in doc and "real_uses" not in doc  # nothing invented
    assert "verdict" in doc["absent_fields"] and "real_uses" in doc["absent_fields"]
    assert gate_check.validate_evidence(doc, "fake-skill") == []

    prior = {"skill": "fake-skill",
             "real_uses": [{"date": "2026-12-21", "task": "earlier real task",
                            "outcome": "success", "evidence": "lane report"}]}
    doc = build("fake-skill", {"fake-skill": entry}, [], {}, {}, at, existing=prior)
    assert [u["task"] for u in doc["real_uses"]] == ["earlier real task", "real task"]
    doc = build("fake-skill", {"fake-skill": entry}, [], {}, {}, at, existing=doc)
    assert len(doc["real_uses"]) == 2 and len(doc["verdict"]) == 1  # dedup, idempotent

    wrong = json.loads(json.dumps(entry))
    wrong["verdict_records"][0]["skill"] = "other-skill"
    try:
        build("fake-skill", {"fake-skill": wrong}, [], {}, {}, at)
        raise AssertionError("verdict_record for another skill accepted")
    except ValueError:
        pass
    print("self-test PASS (hamudi sync promotes, capri-self holds, stale "
          "hash holds, aggregate-only invents nothing, wrong-skill refuses)")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skill", action="append", default=[],
                    help="only this skill (repeatable); default all live skills")
    ap.add_argument("--out", default=None,
                    help="stage into DIR/<skill>/evidence.json instead of live dirs")
    ap.add_argument("--check", action="store_true",
                    help="report drift vs live evidence.json, write nothing")
    ap.add_argument("--generated-at", default=None)
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    generated_at = a.generated_at or datetime.datetime.now(
        ZoneInfo("Europe/Berlin")).isoformat(timespec="seconds")
    live = live_skills()
    skills = a.skill or live
    unknown = [s for s in skills if s not in live]
    if unknown:
        print(f"REFUSED: not live skills: {unknown}", file=sys.stderr)
        return 1
    docs = build_all(skills, generated_at)

    if a.check:
        drift = []
        for s, doc in sorted(docs.items()):
            path = SKILLS / s / "evidence.json"
            cur = json.loads(path.read_text()) if path.is_file() else None
            if cur is not None:
                cur.pop("generated_at", None)
            want = {k: v for k, v in doc.items() if k != "generated_at"}
            if cur != want:
                drift.append(s)
        print(f"evidence drift: {len(drift)}/{len(docs)} skills"
              + (": " + ", ".join(drift) if drift else " (all in sync)"))
        return 1 if drift else 0

    root = pathlib.Path(a.out) if a.out else SKILLS
    for s, doc in sorted(docs.items()):
        atomic_write(root / s / "evidence.json",
                     json.dumps(doc, indent=1, sort_keys=True) + "\n")
    with_verdict = [s for s, d in docs.items() if "verdict" in d]
    records = sum(len(d["verdict"]) for d in docs.values() if "verdict" in d)
    print(f"wrote evidence.json for {len(docs)} skills -> {root} "
          f"(verdict records synced: {records} across {len(with_verdict)} "
          f"skills{': ' + ', '.join(sorted(with_verdict)) if with_verdict else ''})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
