#!/usr/bin/env python3
"""Voyager-style skill promotion gate, hardened (own code, stdlib only).

A skill is admitted only after verified execution, not because its
description sounds good. Prose mentions of "eval" / "verdict" / "real use"
inside SKILL.md count for nothing: real use and verdict must arrive as a
structured, schema-valid evidence record, and the eval fixture must be an
actual file inside the skill dir.

Usage:
    gate_check.py SKILL_DIR [--evidence FILE] [--json] [--enforce]
    gate_check.py --all SKILLS_ROOT [--json] [--enforce] [--verbose]
                  [--include-template]
    gate_check.py --validate-evidence FILE [--skill NAME]
    gate_check.py --print-schema
    gate_check.py --self-test

Evidence record (default: <SKILL_DIR>/evidence.json; full JSON Schema in
evidence.schema.json next to this script, or --print-schema). Schema v2
unifies the v1 gate record with the lane05 provenance record in ONE record;
neither half is dropped or translated into the other:
    {
      "schema_version": 2,                       // optional; 1 or 2 known
      "skill": "capri-chess",                    // optional, must match dir
      // gate half (v1):
      "real_uses": [{"date": "2026-12-22", "task": "...",
                     "outcome": "success"}],     // success|pass|passed|
                                                 // succeeded|fail|failed|failure
      "verdict":   {"by": "hamudi", "date": "2026-12-22",
                    "result": "pass",            // or a list of such objects;
                    "skill_md_sha256": "<hex>"}, // good|pass|passed|promote|
                                                 // approved|approve|bad|fail|
                                                 // reject|refine
      "eval_fixture": "references/EVAL-SET.md"   // optional, relative, in-dir
      // provenance half (lane05, preserved verbatim, type-checked):
      "absent_fields": ["evals", ...], "derived": {...}, "evals": null|{...},
      "fitness": null|{uses, successes, failures, verdicts,
                       positive_verdicts, evidence_strings, ...},
      "generated_at": "2026-12-22T15:09:36+01:00", "generated_by": "...",
      "live_skill": true, "notes": "...",
      "outcomes": [{"date": ..., "ask": ..., "outcome":
                    "success|failure|partial|pending",
                    "verdict": "positive|negative|none",
                    "evidence_ref": "memory/....md:123", ...}],
      "provenance": {"fitness": "path-or-null", ...},
      "quantum_feedback": null|number, "sunset": null|number
    }
Legacy lane05 records labelled schema_version 1 but carrying the provenance
half are accepted as-is (that mismatch is what v2 closes); no field is
stripped, renamed or invented. Unknown TOP-LEVEL keys are still schema
errors (typo guard); unknown keys inside provenance payloads are preserved.
Any schema error fails the evidence-backed gates: an invalid record
promotes nothing. A recorded failure is schema-valid but does not satisfy
its gate.

What counts, honestly:
    - real_use: a successful real_uses[] entry, OR a successful outcomes[]
      entry carrying an evidence_ref (ledger-backed, dated, attributable).
      Aggregate fitness counts alone do not count.
    - verdict (policy, lane19 2026-12-22): ONLY a structured
      verdict{by, date, result[, skill_md_sha256]}. `by` must be exactly
      "hamudi", "capri-self", or "external:<name>" (name non-empty);
      anything else is a schema/policy error. Only hamudi + external:*
      DECIDE promotion; capri-self verdicts are recorded and shown in the
      reason but never promote and never block a deciding verdict (a
      capri-self negative is a warn note only). The latest DECIDING
      verdict (by date, tie: later in list) decides: a deciding negative
      blocks until a newer deciding positive. Verdict date must be a
      valid date, not in the future, and >= the latest real_uses[]/
      outcomes[] date it judges (no such dates: not-future only).
      skill_md_sha256 binds the verdict to the SKILL.md bytes judged
      (sha256 hex of the raw file): a deciding positive whose hash no
      longer matches is STALE and holds (record kept, not deleted); a
      deciding positive with NO hash is legacy/unbound and also holds --
      unbound does not promote, honestly. Aggregate positive counts
      (fitness.positive_verdicts,
      derived.verdict_backed, outcomes[].verdict="positive", evidence
      strings) carry no by/date at source and NEVER satisfy this gate --
      inventing by/date to convert them is exactly what this gate exists
      to prevent. Hamudi's plain chat words on a real task are a valid
      verdict (lane04 2026-12-22): good = positive, bad = negative,
      refine = needs change (holds the promotion label until a newer
      good). Capri records it herself via fitness_log.py --verdict
      good|bad|refine --verdict-by hamudi --task "..." (hash computed
      there); Hamudi never fills a form, and no hamudi verdict is ever
      invented without his actual word.

Gates (all must pass to PROMOTE; any fail -> HOLD with reasons):
    1. skill_md        SKILL.md exists and is non-trivial (>=200 chars)
    2. trigger         frontmatter name == dir name, description >=30 chars
    3. eval_fixture    eval/fixture/test file with >=3 cases, or declared
    4. real_use        >=1 structured real-use record, outcome success/pass
    5. verdict         latest deciding (hamudi/external:*) verdict is
                       positive, date-valid, hash-bound to current SKILL.md

Hardening vs the lane09 prototype:
    - Promotion is INFORMATIONAL, warn-only by default (lane04
      2026-12-22): PROMOTE/HOLD is a label about evidence, never a block
      on doing work. Default runs always exit 0 and just report.
      --enforce is the explicit opt-in that exits 1 on any hold (for a
      deliberate CI-style check); --warn-only is still accepted as the
      explicit spelling of the default.
    - Malformed skills never crash the run: bad JSON, wrong types, binary
      or unreadable files, SKILL.md-as-directory, symlink escapes and
      path traversal in eval_fixture all become HOLD reasons. In --all,
      one broken skill never stops the rest.
    - Deterministic output: skills and fixture candidates sorted, JSON
      keys sorted, no timestamps, no absolute paths, capped file reads.
      One today-dependent check by policy: a future verdict date is a
      schema/policy error (lane19). Warn-only (the default) still
      always exits 0.

Exit codes: 0 = reported (promote, or hold under warn-only default),
            1 = hold under --enforce only,
            2 = usage / IO error (missing dir/root, no skills).
"""
import argparse
import datetime
import hashlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path

MIN_SKILL_CHARS = 200
MIN_DESC_CHARS = 30
MIN_FIXTURE_CHARS = 200
MIN_FIXTURE_CASES = 3
MAX_READ_BYTES = 1_000_000  # cap reads: a giant file cannot OOM the checker
FIXTURE_NAME = re.compile(r"(eval|fixture|test)", re.I)
CASE_LINE = re.compile(r"^\s*(?:\d+[.)]|[-*])\s+\S", re.M)
DATE_SHAPE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
OK_OUTCOMES = {"success", "pass", "passed", "succeeded"}
ALL_OUTCOMES = OK_OUTCOMES | {"fail", "failed", "failure"}
OK_VERDICTS = {"pass", "passed", "promote", "approved", "approve", "good"}
ALL_VERDICTS = OK_VERDICTS | {"fail", "failed", "reject", "rejected", "refine", "bad"}
GATE_ORDER = ["skill_md", "trigger", "eval_fixture", "real_use", "verdict"]
EVIDENCE_KEYS = {"schema_version", "skill", "real_uses", "verdict", "eval_fixture",
                 # provenance half (schema v2; lane05 records)
                 "absent_fields", "derived", "evals", "fitness", "generated_at",
                 "generated_by", "live_skill", "notes", "outcomes",
                 "provenance", "quantum_feedback", "sunset"}
PROVENANCE_KEYS = EVIDENCE_KEYS - {"schema_version", "skill", "real_uses",
                                   "verdict", "eval_fixture"}
OUTCOME_RESULTS = {"success", "failure", "partial", "pending"}
OUTCOME_VERDICTS = {"positive", "negative", "none"}
REAL_USE_KEYS = {"date", "task", "outcome", "evidence"}
VERDICT_KEYS = {"by", "date", "result", "notes", "skill_md_sha256"}
# Verdict attribution policy (lane19): only these `by` values are valid;
# only hamudi + external:<name> decide promotion, capri-self never does.
VERDICT_BY = re.compile(r"^(hamudi|capri-self|external:\S.*)$")
SHA256_HEX = re.compile(r"^[0-9a-f]{64}$")

EVIDENCE_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": "capri-skill-evidence-v2",
    "title": "Capri skill promotion evidence record",
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "schema_version": {"enum": [1, 2]},  # 1 = legacy label, see docstring
        "skill": {"type": "string", "minLength": 1},
        "real_uses": {
            "type": "array", "minItems": 1,
            "items": {
                "type": "object", "additionalProperties": False,
                "required": ["date", "task", "outcome"],
                "properties": {
                    "date": {"type": "string", "format": "date",
                             "pattern": r"^\d{4}-\d{2}-\d{2}$"},
                    "task": {"type": "string", "minLength": 1},
                    "outcome": {"enum": sorted(ALL_OUTCOMES)},
                    "evidence": {"type": "string"},
                },
            },
        },
        "verdict": {
            "anyOf": [{"$ref": "#/$defs/verdict"},
                      {"type": "array", "minItems": 1,
                       "items": {"$ref": "#/$defs/verdict"}}],
        },
        "eval_fixture": {"type": "string", "minLength": 1,
                         "not": {"pattern": r"(^/|(^|/)\.\.(/|$))"}},
        # provenance half: typed + preserved; nested payloads may carry
        # extra ledger keys (additionalProperties stays open inside them).
        "absent_fields": {"type": "array", "items": {"type": "string"}},
        "derived": {"type": "object", "properties": {
            "repeat_mistakes": {"type": ["integer", "null"], "minimum": 0},
            "success_rate": {"type": ["number", "null"],
                             "minimum": 0, "maximum": 1},
            "unresolved_causes": {"type": ["array", "null"],
                                  "items": {"type": "string"}},
            "verdict_backed": {"type": "boolean"}}},
        "evals": {"type": ["object", "null"], "properties": {
            "skill": {"type": "string"},
            "cases": {"type": "array", "items": {
                "type": "object", "required": ["id", "prompt", "expect"],
                "properties": {"id": {"type": "string"},
                               "prompt": {"type": "string"},
                               "expect": {"type": "string"}}}}}},
        "fitness": {"type": ["object", "null"], "properties": {
            "uses": {"type": "integer", "minimum": 0},
            "successes": {"type": "integer", "minimum": 0},
            "failures": {"type": "integer", "minimum": 0},
            "verdicts": {"type": "integer", "minimum": 0},
            "positive_verdicts": {"type": "integer", "minimum": 0},
            "evidence_strings": {"type": "array",
                                 "items": {"type": "string"}},
            "failure_causes": {"type": "object"},
            "first_seen": {"type": ["number", "null"]},
            "last_used": {"type": ["number", "null"]},
            "tokens": {"type": ["number", "null"]},
            "legacy_evidence_missing": {"type": ["boolean", "null"]}}},
        "generated_at": {"type": "string", "format": "date-time"},
        "generated_by": {"type": "string", "minLength": 1},
        "live_skill": {"type": "boolean"},
        "notes": {"type": "string"},
        "outcomes": {"type": "array", "items": {
            "type": "object", "required": ["date", "ask", "outcome"],
            "properties": {
                "date": {"type": "string", "format": "date",
                         "pattern": r"^\d{4}-\d{2}-\d{2}$"},
                "ask": {"type": "string", "minLength": 1},
                "outcome": {"enum": sorted(OUTCOME_RESULTS)},
                "verdict": {"enum": sorted(OUTCOME_VERDICTS)},
                "verdict_quote": {"type": ["string", "null"]},
                "evidence_ref": {"type": "string"},
                "skill": {"type": "string"},
                "category": {"type": "string"},
                "id": {"type": "string"},
                "dedup_key": {"type": "string"},
                "note": {"type": "string"},
                "tokens": {"type": ["number", "null"]}}}},
        "provenance": {"type": "object",
                       "additionalProperties": {"type": ["string", "null"]}},
        "quantum_feedback": {"type": ["number", "null"]},
        "sunset": {"type": ["number", "null"]},
    },
    "$defs": {
        "verdict": {
            "type": "object", "additionalProperties": False,
            "required": ["by", "date", "result"],
            "properties": {
                "by": {"type": "string", "maxLength": 80,
                       "pattern": r"^(hamudi|capri-self|external:\S.*)$"},
                "date": {"type": "string", "format": "date",
                         "pattern": r"^\d{4}-\d{2}-\d{2}$"},
                "result": {"enum": sorted(ALL_VERDICTS)},
                "notes": {"type": "string"},
                "skill_md_sha256": {"type": "string",
                                    "pattern": r"^[0-9a-f]{64}$"},
            },
        },
    },
}


# ---------------------------------------------------------------- utilities

def read_capped(path):
    """Return (text, error). Never raises; reads at most MAX_READ_BYTES."""
    try:
        with open(path, "rb") as fh:
            raw = fh.read(MAX_READ_BYTES)
    except OSError as exc:
        return "", f"unreadable ({exc.strerror or type(exc).__name__})"
    return raw.decode("utf-8", errors="ignore"), None


def valid_date(value):
    return (isinstance(value, str) and bool(DATE_SHAPE.match(value))
            and _is_calendar_date(value))


def _is_calendar_date(value):
    try:
        datetime.date.fromisoformat(value)
        return True
    except ValueError:
        return False


def valid_verdict_by(value):
    return (isinstance(value, str) and len(value) <= 80
            and bool(VERDICT_BY.match(value)))


def is_deciding_by(value):
    """hamudi / external:* decide promotion; capri-self never does."""
    return value == "hamudi" or (isinstance(value, str)
                                  and value.startswith("external:"))


def skill_md_sha256(skill_dir):
    """sha256 hex of the raw SKILL.md bytes, or None if absent/unreadable.
    This is the binding a verdict's skill_md_sha256 is compared against."""
    path = Path(skill_dir) / "SKILL.md"
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    try:
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                digest.update(chunk)
    except OSError:
        return None
    return digest.hexdigest()


def parse_frontmatter(text):
    """Minimal `key: value` frontmatter parse; BOM/CRLF tolerant."""
    text = text.lstrip("\ufeff").replace("\r\n", "\n")
    if not text.startswith("---"):
        return {}
    end = text.find("\n---", 3)
    if end == -1:
        return {}
    fields = {}
    for line in text[3:end].splitlines():
        m = re.match(r"^([A-Za-z_-]+):\s*(.*)$", line)
        if m and m.group(1).lower() not in fields:  # first wins, deterministic
            fields[m.group(1).lower()] = m.group(2).strip().strip("\"'")
    return fields


def inside_dir(skill_dir, path):
    """True iff path resolves inside skill_dir (symlink/traversal guard)."""
    try:
        return Path(os.path.realpath(path)).is_relative_to(
            os.path.realpath(skill_dir))
    except (OSError, ValueError):
        return False


# ------------------------------------------------------- evidence + schema

def validate_evidence(data, skill_name=None, today=None):
    """Schema-validate an evidence record. Returns sorted error strings.

    Mirrors EVIDENCE_SCHEMA using only the stdlib, so the checker needs no
    jsonschema dependency. Empty list = schema-valid.
    """
    errors = []
    if not isinstance(data, dict):
        return [f"evidence is not a JSON object (got {type(data).__name__})"]
    for key in sorted(set(data) - EVIDENCE_KEYS):
        errors.append(f"unknown key {key!r}")
    if "schema_version" in data and (type(data["schema_version"]) is not int
                                     or data["schema_version"] not in (1, 2)):
        errors.append(f"schema_version {data['schema_version']!r} unsupported "
                      f"(only 1 legacy / 2)")
    if skill_name and "skill" not in data:
        errors.append("skill field required (replay guard: evidence must name its skill)")
    if "skill" in data:
        if not isinstance(data["skill"], str) or not data["skill"].strip():
            errors.append("skill must be a non-empty string")
        elif skill_name and data["skill"] != skill_name:
            errors.append(f"skill {data['skill']!r} != dir {skill_name!r}")
    if "real_uses" in data:
        uses = data["real_uses"]
        if not isinstance(uses, list) or not uses:
            errors.append("real_uses must be a non-empty array")
        else:
            for i, use in enumerate(uses):
                errors += _validate_entry(use, REAL_USE_KEYS,
                                          ("date", "task", "outcome"),
                                          f"real_uses[{i}]")
                if isinstance(use, dict):
                    if "date" in use and not valid_date(use["date"]):
                        errors.append(f"real_uses[{i}].date not a valid YYYY-MM-DD date")
                    if "task" in use and not _nonempty_str(use["task"]):
                        errors.append(f"real_uses[{i}].task must be a non-empty string")
                    if "outcome" in use and use["outcome"] not in ALL_OUTCOMES:
                        errors.append(f"real_uses[{i}].outcome {use['outcome']!r} "
                                      f"not one of {sorted(ALL_OUTCOMES)}")
                    if "evidence" in use and not isinstance(use["evidence"], str):
                        errors.append(f"real_uses[{i}].evidence must be a string")
    if "verdict" in data:
        verdicts = data["verdict"] if isinstance(data["verdict"], list) \
            else [data["verdict"]]
        if not verdicts:
            errors.append("verdict list must be non-empty")
        for i, verdict in enumerate(verdicts):
            label = f"verdict[{i}]" if isinstance(data["verdict"], list) else "verdict"
            errors += _validate_entry(verdict, VERDICT_KEYS,
                                      ("by", "date", "result"), label)
            if isinstance(verdict, dict):
                if "by" in verdict and not valid_verdict_by(verdict["by"]):
                    errors.append(
                        f"{label}.by {verdict['by']!r} invalid: must be "
                        f"'hamudi', 'capri-self' or 'external:<name>'")
                if "date" in verdict and not valid_date(verdict["date"]):
                    errors.append(f"{label}.date not a valid YYYY-MM-DD date")
                elif "date" in verdict:
                    # Policy (lane19): not future, and not before the
                    # latest real-use/evidence date it judges. With no
                    # real_uses/outcomes dates, not-future is the only rule.
                    today_s = (today or datetime.date.today()).isoformat()
                    if verdict["date"] > today_s:
                        errors.append(f"{label}.date {verdict['date']} is in "
                                      f"the future (today {today_s})")
                    latest_ev = _latest_evidence_date(data)
                    if latest_ev and verdict["date"] < latest_ev:
                        errors.append(
                            f"{label}.date {verdict['date']} predates latest "
                            f"real-use/evidence date {latest_ev} it judges")
                if "result" in verdict and verdict["result"] not in ALL_VERDICTS:
                    errors.append(f"{label}.result {verdict['result']!r} "
                                  f"not one of {sorted(ALL_VERDICTS)}")
                if "notes" in verdict and not isinstance(verdict["notes"], str):
                    errors.append(f"{label}.notes must be a string")
                if "skill_md_sha256" in verdict and not (
                        isinstance(verdict["skill_md_sha256"], str)
                        and SHA256_HEX.match(verdict["skill_md_sha256"])):
                    errors.append(f"{label}.skill_md_sha256 must be 64 "
                                  f"lowercase hex chars (sha256 of SKILL.md)")
    errors += _validate_provenance(data, skill_name)
    if "eval_fixture" in data:
        declared = data["eval_fixture"]
        if not _nonempty_str(declared):
            errors.append("eval_fixture must be a non-empty string")
        elif os.path.isabs(declared) or ".." in Path(declared).parts:
            errors.append("eval_fixture must be a relative path inside the skill dir")
    return sorted(errors)


def _latest_evidence_date(data):
    """Latest valid date among real_uses[]/outcomes[], or None."""
    dates = []
    for key in ("real_uses", "outcomes"):
        entries = data.get(key)
        if isinstance(entries, list):
            dates += [e["date"] for e in entries
                      if isinstance(e, dict) and valid_date(e.get("date"))]
    return max(dates) if dates else None


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _is_num(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool))


def _validate_provenance(data, skill_name):
    """Type-check the provenance half. Known fields are checked strictly;
    unknown keys inside payloads are preserved, not errors. Absent/null
    means 'not recorded' (see absent_fields) and is never treated as 0."""
    errors = []
    if "absent_fields" in data:
        v = data["absent_fields"]
        if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
            errors.append("absent_fields must be an array of strings")
    if "derived" in data:
        v = data["derived"]
        if not isinstance(v, dict):
            errors.append("derived must be an object")
        else:
            if "repeat_mistakes" in v and v["repeat_mistakes"] is not None \
                    and not (_is_int(v["repeat_mistakes"])
                             and v["repeat_mistakes"] >= 0):
                errors.append("derived.repeat_mistakes must be a non-negative "
                              "integer or null")
            if "success_rate" in v and v["success_rate"] is not None \
                    and not (_is_num(v["success_rate"])
                             and 0 <= v["success_rate"] <= 1):
                errors.append("derived.success_rate must be a number in "
                              "[0,1] or null")
            if "unresolved_causes" in v and v["unresolved_causes"] is not None \
                    and not (isinstance(v["unresolved_causes"], list)
                             and all(isinstance(x, str)
                                     for x in v["unresolved_causes"])):
                errors.append("derived.unresolved_causes must be an array of "
                              "strings or null")
            if "verdict_backed" in v and not isinstance(v["verdict_backed"], bool):
                errors.append("derived.verdict_backed must be a boolean")
    if "evals" in data and data["evals"] is not None:
        v = data["evals"]
        if not isinstance(v, dict):
            errors.append("evals must be an object or null")
        else:
            if "skill" in v and not isinstance(v["skill"], str):
                errors.append("evals.skill must be a string")
            elif skill_name and v.get("skill") not in (None, skill_name):
                errors.append(f"evals.skill {v['skill']!r} != dir {skill_name!r}")
            if "cases" in v:
                if not isinstance(v["cases"], list):
                    errors.append("evals.cases must be an array")
                else:
                    for i, case in enumerate(v["cases"]):
                        if not isinstance(case, dict) or not all(
                                isinstance(case.get(k), str)
                                for k in ("id", "prompt", "expect")):
                            errors.append(f"evals.cases[{i}] must be an object "
                                          f"with string id/prompt/expect")
    if "fitness" in data and data["fitness"] is not None:
        v = data["fitness"]
        if not isinstance(v, dict):
            errors.append("fitness must be an object or null")
        else:
            for k in ("uses", "successes", "failures", "verdicts",
                      "positive_verdicts"):
                if k in v and not (_is_int(v[k]) and v[k] >= 0):
                    errors.append(f"fitness.{k} must be a non-negative integer")
            if _is_int(v.get("positive_verdicts")) and _is_int(v.get("verdicts")) \
                    and v["positive_verdicts"] > v["verdicts"]:
                errors.append("fitness.positive_verdicts exceeds fitness.verdicts")
            if "evidence_strings" in v and not (
                    isinstance(v["evidence_strings"], list)
                    and all(isinstance(x, str) for x in v["evidence_strings"])):
                errors.append("fitness.evidence_strings must be an array of strings")
            if "failure_causes" in v and not isinstance(v["failure_causes"], dict):
                errors.append("fitness.failure_causes must be an object")
            for k in ("first_seen", "last_used", "tokens"):
                if k in v and v[k] is not None and not _is_num(v[k]):
                    errors.append(f"fitness.{k} must be a number or null")
            if "legacy_evidence_missing" in v \
                    and v["legacy_evidence_missing"] is not None \
                    and not isinstance(v["legacy_evidence_missing"], bool):
                errors.append("fitness.legacy_evidence_missing must be a "
                              "boolean or null")
    if "generated_at" in data:
        v = data["generated_at"]
        ok = isinstance(v, str)
        if ok:
            try:
                datetime.datetime.fromisoformat(v)
            except ValueError:
                ok = False
        if not ok:
            errors.append("generated_at must be an ISO-8601 datetime string")
    if "generated_by" in data and not _nonempty_str(data["generated_by"]):
        errors.append("generated_by must be a non-empty string")
    if "live_skill" in data and not isinstance(data["live_skill"], bool):
        errors.append("live_skill must be a boolean")
    if "notes" in data and not isinstance(data["notes"], str):
        errors.append("notes must be a string")
    if "outcomes" in data:
        v = data["outcomes"]
        if not isinstance(v, list):
            errors.append("outcomes must be an array")
        else:
            for i, o in enumerate(v):
                label = f"outcomes[{i}]"
                if not isinstance(o, dict):
                    errors.append(f"{label} is not an object "
                                  f"(got {type(o).__name__})")
                    continue
                for k in ("date", "ask", "outcome"):
                    if k not in o:
                        errors.append(f"{label} missing required key {k!r}")
                if "date" in o and not valid_date(o["date"]):
                    errors.append(f"{label}.date not a valid YYYY-MM-DD date")
                if "ask" in o and not _nonempty_str(o["ask"]):
                    errors.append(f"{label}.ask must be a non-empty string")
                if "outcome" in o and o["outcome"] not in OUTCOME_RESULTS:
                    errors.append(f"{label}.outcome {o['outcome']!r} not one of "
                                  f"{sorted(OUTCOME_RESULTS)}")
                if "verdict" in o and o["verdict"] not in OUTCOME_VERDICTS:
                    errors.append(f"{label}.verdict {o['verdict']!r} not one of "
                                  f"{sorted(OUTCOME_VERDICTS)}")
                if "verdict_quote" in o and o["verdict_quote"] is not None \
                        and not isinstance(o["verdict_quote"], str):
                    errors.append(f"{label}.verdict_quote must be a string or null")
                for k in ("evidence_ref", "skill", "category", "id",
                          "dedup_key", "note"):
                    if k in o and not isinstance(o[k], str):
                        errors.append(f"{label}.{k} must be a string")
                if skill_name and o.get("skill") not in (None, skill_name):
                    errors.append(f"{label}.skill {o['skill']!r} != dir "
                                  f"{skill_name!r}")
                if "tokens" in o and o["tokens"] is not None \
                        and not _is_num(o["tokens"]):
                    errors.append(f"{label}.tokens must be a number or null")
    if "provenance" in data:
        v = data["provenance"]
        if not isinstance(v, dict) or not all(
                x is None or isinstance(x, str) for x in v.values()):
            errors.append("provenance must be an object of string-or-null "
                          "source paths")
    for k in ("quantum_feedback", "sunset"):
        if k in data and data[k] is not None and not _is_num(data[k]):
            errors.append(f"{k} must be a number or null")
    return errors


def _nonempty_str(value):
    return isinstance(value, str) and bool(value.strip())


def _validate_entry(entry, allowed_keys, required, label):
    if not isinstance(entry, dict):
        return [f"{label} is not an object (got {type(entry).__name__})"]
    errors = [f"{label} unknown key {k!r}" for k in sorted(set(entry) - allowed_keys)]
    errors += [f"{label} missing required key {k!r}"
               for k in required if k not in entry]
    return errors


def _loads_strict(text):
    """json.loads that rejects duplicate object keys (last-wins smuggling,
    lane06 adversarial: duplicate verdict/outcome keys)."""
    def no_dupes(pairs):
        obj = {}
        for k, v in pairs:
            if k in obj:
                raise ValueError(f"duplicate JSON key {k!r}")
            obj[k] = v
        return obj
    return json.loads(text, object_pairs_hook=no_dupes)


def load_evidence(skill_dir, evidence_path):
    """Return (evidence_or_None, source_label, schema_errors).

    Source label is a basename only, so reasons carry no absolute paths.
    """
    path = Path(evidence_path) if evidence_path else skill_dir / "evidence.json"
    label = path.name
    if not path.is_file():
        return None, f"no evidence record ({label} absent)", []
    text, error = read_capped(path)
    if error:
        return None, label, [f"evidence record {error}"]
    try:
        data = _loads_strict(text)
    except (json.JSONDecodeError, RecursionError, ValueError) as exc:
        return None, label, [f"evidence record is not valid JSON: {exc}"]
    errors = validate_evidence(data, skill_dir.name)
    return (data if isinstance(data, dict) else None), label, errors


# ------------------------------------------------------------------- gates

def check_skill_md(skill_dir):
    path = skill_dir / "SKILL.md"
    if not path.is_file():
        return False, "SKILL.md missing", ""
    text, error = read_capped(path)
    if error:
        return False, f"SKILL.md {error}", ""
    if len(text) < MIN_SKILL_CHARS:
        return False, f"SKILL.md trivial ({len(text)} chars < {MIN_SKILL_CHARS})", text
    return True, f"SKILL.md present ({len(text)} chars)", text


def check_trigger(skill_dir, skill_text):
    fm = parse_frontmatter(skill_text)
    name, desc = fm.get("name", ""), fm.get("description", "")
    problems = []
    if not name:
        problems.append("frontmatter name missing")
    elif name != skill_dir.name:
        problems.append(f"frontmatter name {name!r} != dir {skill_dir.name!r}")
    if len(desc) < MIN_DESC_CHARS:
        problems.append(f"description too short ({len(desc)} chars < {MIN_DESC_CHARS})")
    if problems:
        return False, "; ".join(problems)
    return True, f"name matches dir, description {len(desc)} chars"


def fixture_ok(path):
    text, error = read_capped(path)
    if error:
        return False, error
    cases = len(CASE_LINE.findall(text))
    if len(text) < MIN_FIXTURE_CHARS:
        return False, f"{len(text)} chars < {MIN_FIXTURE_CHARS}"
    if cases < MIN_FIXTURE_CASES:
        return False, f"only {cases} case lines < {MIN_FIXTURE_CASES}"
    return True, f"{cases} case lines, {len(text)} chars"


def discover_fixtures(skill_dir):
    """Sorted fixture-like files under skill_dir; never raises, no symlink
    escape, unreadable subdirs are skipped rather than fatal."""
    found = []
    for root, dirs, files in os.walk(skill_dir, onerror=lambda _e: None):
        dirs[:] = sorted(d for d in dirs
                         if not os.path.islink(os.path.join(root, d)))
        for name in sorted(files):
            if name in ("SKILL.md", "skill.yaml", "evidence.json"):
                continue
            if FIXTURE_NAME.search(name):
                path = Path(root) / name
                if inside_dir(skill_dir, path):
                    found.append(path)
    return sorted(found, key=lambda p: str(p.relative_to(skill_dir)))


def check_eval_fixture(skill_dir, evidence, schema_errors):
    declared = (evidence or {}).get("eval_fixture")
    if declared is not None:
        if schema_errors and any("eval_fixture" in e for e in schema_errors):
            return False, "evidence-declared fixture invalid: " + "; ".join(
                e for e in schema_errors if "eval_fixture" in e)
        path = skill_dir / str(declared)
        if Path(str(declared)).name in ("SKILL.md", "evidence.json"):
            return False, f"evidence-declared fixture is the skill/evidence file itself: {declared}"
        if not inside_dir(skill_dir, path):
            return False, f"evidence-declared fixture escapes skill dir: {declared}"
        if not path.is_file():
            return False, f"evidence-declared fixture missing: {declared}"
        ok, why = fixture_ok(path)
        return ok, f"evidence-declared {declared}: {why}"
    candidates = discover_fixtures(skill_dir)
    for path in candidates:
        ok, why = fixture_ok(path)
        if ok:
            return True, f"{path.relative_to(skill_dir)}: {why}"
    if candidates:
        rel = ", ".join(str(p.relative_to(skill_dir)) for p in candidates)
        return False, f"fixture-like file(s) too thin: {rel}"
    return False, "no eval/fixture/test file in skill dir"


def _evidence_gate_block(evidence, source, schema_errors):
    """Shared pre-check for evidence-backed gates; reason or None."""
    if schema_errors:
        return "evidence schema-invalid: " + "; ".join(schema_errors)
    if evidence is None:
        return f"no structured evidence ({source}); prose mentions do not count"
    return None


def check_real_use(evidence, source, schema_errors):
    blocked = _evidence_gate_block(evidence, source, schema_errors)
    if blocked:
        return False, blocked
    uses = evidence.get("real_uses")
    good = sum(1 for u in uses if u.get("outcome") in OK_OUTCOMES) \
        if isinstance(uses, list) else 0
    # Ledger outcomes count only when attributable: dated success + ref.
    outcomes = evidence.get("outcomes")
    ledger = sum(1 for o in outcomes
                 if o.get("outcome") == "success"
                 and _nonempty_str(o.get("evidence_ref"))) \
        if isinstance(outcomes, list) else 0
    if good or ledger:
        parts = ([f"{good} real_uses"] if good else []) \
            + ([f"{ledger} outcomes[] with evidence_ref"] if ledger else [])
        return True, "recorded successful real use(s): " + " + ".join(parts)
    recorded = (len(uses) if isinstance(uses, list) else 0) \
        + (len(outcomes) if isinstance(outcomes, list) else 0)
    if recorded:
        return False, (f"no successful real use ({recorded} recorded, none "
                       f"success with evidence_ref)")
    return False, "evidence has no real_uses or outcomes records"


def check_verdict(evidence, source, schema_errors, current_sha256=None):
    blocked = _evidence_gate_block(evidence, source, schema_errors)
    if blocked:
        return False, blocked
    verdict = evidence.get("verdict")
    if verdict is not None:
        verdicts = verdict if isinstance(verdict, list) else [verdict]
        dicts = [(i, v) for i, v in enumerate(verdicts) if isinstance(v, dict)]
        # Policy (lane19): only hamudi/external:* decide. capri-self is
        # recorded, never promotes, never blocks a deciding verdict; a
        # capri-self negative is a warn note in the reason only.
        self_neg = [v for _, v in dicts if v.get("by") == "capri-self"
                    and v.get("result") not in OK_VERDICTS]
        warn = (f"; warn: capri-self negative verdict recorded "
                f"({self_neg[-1].get('result')} on {self_neg[-1].get('date')}), "
                f"does not block deciding verdicts" if self_neg else "")
        deciding = [(i, v) for i, v in dicts if is_deciding_by(v.get("by"))]
        if not deciding:
            seen = ", ".join(sorted({str(v.get("by")) for _, v in dicts})) or "none"
            return False, (f"no deciding verdict (by={seen}); only hamudi / "
                           f"external:<name> promote, capri-self is recorded "
                           f"but never promotes{warn}")
        # Latest deciding verdict decides (by date, tie: later in list):
        # a deciding negative blocks until a newer deciding positive.
        latest = max(deciding,
                     key=lambda iv: (str(iv[1].get("date", "")), iv[0]))[1]
        if latest.get("result") not in OK_VERDICTS:
            return False, (f"latest deciding verdict is "
                           f"{latest.get('result')!r} by {latest.get('by')} on "
                           f"{latest.get('date')} (holds the promotion "
                           f"label only, never blocks work, until a newer "
                           f"hamudi/external good){warn}")
        bound = latest.get("skill_md_sha256")
        if not bound:
            return False, (f"deciding verdict {latest['result']} by "
                           f"{latest['by']} on {latest['date']} is "
                           f"legacy/unbound (no skill_md_sha256): unbound "
                           f"verdicts do not promote; re-judge current "
                           f"SKILL.md to bind it{warn}")
        if current_sha256 is None or bound != current_sha256:
            return False, (f"deciding verdict {latest['result']} by "
                           f"{latest['by']} on {latest['date']} is stale: "
                           f"skill_md_sha256 {bound[:12]}... != current "
                           f"SKILL.md {str(current_sha256)[:12]}... (SKILL.md "
                           f"changed since verdict; record kept, re-judge "
                           f"to promote){warn}")
        return True, (f"verdict {latest['result']} by {latest['by']} on "
                      f"{latest['date']}, bound to current SKILL.md "
                      f"sha256 {bound[:12]}...{warn}")
    # No structured verdict: aggregate counts carry no by/date at source.
    fitness = evidence.get("fitness") or {}
    outcomes = evidence.get("outcomes") or []
    pos = fitness.get("positive_verdicts") or 0
    neg = sum(1 for o in outcomes if o.get("verdict") == "negative")
    pos_o = sum(1 for o in outcomes if o.get("verdict") == "positive")
    if pos or pos_o or neg:
        return False, (f"aggregate verdicts only (fitness.positive_verdicts="
                       f"{pos}, outcomes positive={pos_o} negative={neg}); "
                       f"no structured verdict{{by,date,result}} recorded -- "
                       f"by/date is never invented")
    return False, "evidence has no verdict"


def check(skill_dir, evidence_path=None):
    """Check one skill. Raises FileNotFoundError only if skill_dir itself
    is not a directory; malformed contents become HOLD reasons."""
    skill_dir = Path(skill_dir)
    if not skill_dir.is_dir():
        raise FileNotFoundError(f"not a directory: {skill_dir}")
    evidence, source, schema_errors = load_evidence(skill_dir, evidence_path)
    ok_md, why_md, text = check_skill_md(skill_dir)
    gates = [
        ("skill_md", ok_md, why_md),
        ("trigger", *check_trigger(skill_dir, text)),
        ("eval_fixture", *check_eval_fixture(skill_dir, evidence, schema_errors)),
        ("real_use", *check_real_use(evidence, source, schema_errors)),
        ("verdict", *check_verdict(evidence, source, schema_errors,
                                  skill_md_sha256(skill_dir))),
    ]
    return {
        "skill": skill_dir.name,
        "decision": "promote" if all(ok for _, ok, _ in gates) else "hold",
        "gates": [{"gate": g, "pass": ok, "reason": why} for g, ok, why in gates],
        "schema_errors": schema_errors,
        # Provenance half carried through verbatim, never dropped.
        "evidence_preserved": {
            "keys": sorted(evidence) if isinstance(evidence, dict) else [],
            "absent_fields": (evidence or {}).get("absent_fields"),
            "provenance": (evidence or {}).get("provenance"),
        },
    }


def check_safe(skill_dir, evidence_path=None):
    """check() that cannot raise: unexpected errors become a HOLD result,
    so one malformed skill never kills a sweep."""
    try:
        return check(skill_dir, evidence_path)
    except Exception as exc:  # noqa: BLE001 - isolation is the point
        reason = f"checker error on malformed skill: {type(exc).__name__}: {exc}"
        return {
            "skill": Path(skill_dir).name,
            "decision": "hold",
            "gates": [{"gate": g, "pass": False, "reason": reason}
                      for g in GATE_ORDER],
            "schema_errors": [reason],
            "evidence_preserved": {"keys": [], "absent_fields": None,
                                   "provenance": None},
        }


def sweep(root, include_template=False):
    """Sweep over every skill dir under root, sorted by name.
    Non-directories and _-/. -prefixed dirs (e.g. _template) are skipped
    unless include_template. Returns the summary dict (deterministic)."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"not a directory: {root}")
    names = sorted(
        p.name for p in root.iterdir()
        if p.is_dir() and (include_template or not p.name.startswith(("_", "."))))
    results = [check_safe(root / name) for name in names]
    gate_pass = {g: sum(1 for r in results
                         for gate in r["gates"]
                         if gate["gate"] == g and gate["pass"])
                 for g in GATE_ORDER}
    return {
        "root": root.name,
        "total": len(results),
        "promote": sum(1 for r in results if r["decision"] == "promote"),
        "hold": sum(1 for r in results if r["decision"] == "hold"),
        "gate_pass": gate_pass,
        "results": results,
    }


# ---------------------------------------------------------------- rendering

def render(result):
    lines = [f"{result['decision'].upper():7} {result['skill']}"]
    for g in result["gates"]:
        lines.append(f"  [{'PASS' if g['pass'] else 'FAIL'}] {g['gate']}: {g['reason']}")
    return "\n".join(lines)


def render_sweep(summary, warn_only, verbose=False):
    mode = "warn-only" if warn_only else "enforcing"
    lines = [f"gate sweep ({mode}) over {summary['root']}: "
             f"promote {summary['promote']}/{summary['total']}, "
             f"hold {summary['hold']}/{summary['total']}"]
    lines.append("gate pass: " + ", ".join(
        f"{g} {summary['gate_pass'][g]}/{summary['total']}" for g in GATE_ORDER))
    for r in summary["results"]:
        if verbose:
            lines.append(render(r))
        else:
            failed = ",".join(g["gate"] for g in r["gates"] if not g["pass"])
            suffix = f"  fails: {failed}" if failed else ""
            lines.append(f"{r['decision'].upper():7} {r['skill']}{suffix}")
    if warn_only and summary["hold"]:
        lines.append("warn-only: holds reported, exit 0 (no skill blocked)")
    return "\n".join(lines)


def dump_json(payload):
    return json.dumps(payload, indent=2, sort_keys=True)


# ---------------------------------------------------------------- self-test

def _write_good_skill(path, bom_crlf=False):
    (path / "references").mkdir(parents=True)
    text = (f"---\nname: {path.name}\n"
            "description: Use when testing the promotion gate end to end.\n---\n\n"
            "# Fake good\n" + "Body text that is long enough to be non-trivial. " * 10)
    if bom_crlf:
        text = "\ufeff" + text.replace("\n", "\r\n")
    (path / "SKILL.md").write_text(text, encoding="utf-8")
    (path / "references" / "EVAL-SET.md").write_text(
        "# Eval set\n" + "".join(
            f"{i}. Case {i}: input -> expected behaviour, checked exactly.\n"
            for i in range(1, 6)))
    (path / "evidence.json").write_text(json.dumps({
        "schema_version": 1, "skill": path.name,
        "real_uses": [{"date": "2026-12-22", "task": "gate self-test",
                       "outcome": "success"}],
        # lane19 policy: deciding by + hash bound to the SKILL.md judged.
        "verdict": {"by": "hamudi", "date": "2026-12-22", "result": "pass",
                    "skill_md_sha256": skill_md_sha256(path)},
    }))


def self_test():
    """Bad holds, good promotes, malformed never crashes, sweep is
    deterministic; warn-only is the default (exit 0), --enforce exits 1."""
    failures = []

    def expect(cond, label):
        if not cond:
            failures.append(label)

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "skills"
        root.mkdir()

        bad = root / "fake-bad"
        bad.mkdir()
        (bad / "SKILL.md").write_text("# vibes\nTrust me, eval verdict real use.\n")
        r = check_safe(bad)
        print(render(r))
        expect(r["decision"] == "hold", "fake-bad was not held")
        expect(not any(g["pass"] for g in r["gates"]),
               "fake-bad passed a gate it should fail")

        good = root / "fake-good"
        _write_good_skill(good)
        r = check_safe(good)
        print(render(r))
        expect(r["decision"] == "promote", "fake-good was not promoted")

        bom = root / "fake-bom"
        _write_good_skill(bom, bom_crlf=True)
        expect(check_safe(bom)["decision"] == "promote",
               "BOM/CRLF good skill was not promoted")

        malformed = {}

        def variant(name, setup):
            d = root / name
            d.mkdir()
            _write_good_skill(d)
            setup(d)
            malformed[name] = d

        variant("m-bad-json", lambda d: (d / "evidence.json").write_text("{nope"))
        variant("m-evidence-list",
                lambda d: (d / "evidence.json").write_text("[1,2,3]"))
        variant("m-evidence-types", lambda d: (d / "evidence.json").write_text(
            json.dumps({"real_uses": "yes", "verdict": 42, "eval_fixture": 7})))
        variant("m-unknown-key", lambda d: (d / "evidence.json").write_text(
            json.dumps({"real_use": [], "verdict": {"by": "x",
                        "date": "2026-12-22", "result": "pass"}})))
        variant("m-bad-date", lambda d: (d / "evidence.json").write_text(
            json.dumps({"real_uses": [{"date": "2026-02-30", "task": "t",
                        "outcome": "success"}],
                        "verdict": {"by": "x", "date": "22-12-2026",
                                    "result": "pass"}})))
        variant("m-traversal", lambda d: (d / "evidence.json").write_text(
            json.dumps({"real_uses": [{"date": "2026-12-22", "task": "t",
                        "outcome": "success"}],
                        "verdict": {"by": "x", "date": "2026-12-22",
                                    "result": "pass"},
                        "eval_fixture": "../fake-good/references/EVAL-SET.md"})))
        variant("m-skill-mismatch", lambda d: (d / "evidence.json").write_text(
            json.dumps({"skill": "someone-else",
                        "real_uses": [{"date": "2026-12-22", "task": "t",
                                       "outcome": "success"}],
                        "verdict": {"by": "x", "date": "2026-12-22",
                                    "result": "pass"}})))
        variant("m-binary-skill", lambda d: (d / "SKILL.md").write_bytes(
            b"\x00\xff\xfe" * 200))
        variant("m-no-skill-md", lambda d: (d / "SKILL.md").unlink())

        def skill_md_is_dir(d):
            (d / "SKILL.md").unlink()
            (d / "SKILL.md").mkdir()
        variant("m-skill-md-dir", skill_md_is_dir)

        def honest_failure(d):
            (d / "evidence.json").write_text(json.dumps({
                "skill": d.name,
                "real_uses": [{"date": "2026-12-22", "task": "t",
                               "outcome": "failed"}],
                "verdict": {"by": "hamudi", "date": "2026-12-22",
                            "result": "reject"}}))
        variant("m-honest-failure", honest_failure)

        for name, d in sorted(malformed.items()):
            r = check_safe(d)  # must not raise
            expect(r["decision"] == "hold", f"{name} was not held")
        expect(check_safe(malformed["m-honest-failure"])["schema_errors"] == [],
               "honest-failure evidence should be schema-valid")
        expect(check_safe(malformed["m-traversal"])["schema_errors"] != [],
               "traversal eval_fixture should be a schema error")

        (root / "_template").mkdir()
        (root / "CATALOG.md").write_text("# catalog\n")
        summary = sweep(root)
        total = 3 + len(malformed)
        expect(summary["total"] == total,
               f"sweep total {summary['total']} != {total}")
        expect(summary["promote"] == 2 and summary["hold"] == total - 2,
               f"sweep counts promote={summary['promote']} hold={summary['hold']}")
        expect(dump_json(sweep(root)) == dump_json(summary),
               "sweep output not deterministic across runs")
        names = [r["skill"] for r in summary["results"]]
        expect(names == sorted(names), "sweep results not sorted")

        expect(main(["--all", str(root), "--warn-only"]) == 0,
               "warn-only sweep must exit 0")
        # lane04: warn-only is the DEFAULT -- a hold never blocks work;
        # only explicit --enforce exits 1.
        expect(main(["--all", str(root)]) == 0,
               "default sweep with holds must exit 0 (informational)")
        expect(main(["--all", str(root), "--enforce"]) == 1,
               "--enforce sweep with holds must exit 1")
        expect(main([str(bad)]) == 0,
               "default single hold must exit 0 (never blocks work)")
        expect(main([str(bad), "--warn-only"]) == 0,
               "warn-only single hold must exit 0")
        expect(main([str(bad), "--enforce"]) == 1,
               "--enforce single hold must exit 1")
        expect(main([str(good)]) == 0, "promote must exit 0")
        expect(main([str(root / "does-not-exist")]) == 2,
               "missing dir must exit 2")

        # ---- schema v2: provenance half parses, never invents a verdict
        def provenance_record(name, **over):
            rec = {
                "schema_version": 1,  # legacy lane05 label, provenance keys
                "skill": name,
                "absent_fields": ["evals", "sunset"],
                "derived": {"repeat_mistakes": 0, "success_rate": 1.0,
                            "unresolved_causes": [], "verdict_backed": True},
                "evals": None,
                "fitness": {"uses": 3, "successes": 3, "failures": 0,
                            "verdicts": 2, "positive_verdicts": 2,
                            "evidence_strings": ["2026-12-22 hamudi: good"],
                            "failure_causes": {}, "first_seen": None,
                            "last_used": None, "tokens": None,
                            "legacy_evidence_missing": None},
                "generated_at": "2026-12-22T15:09:36+01:00",
                "generated_by": "lane05-evidence-gen/generate_evidence.py",
                "live_skill": True,
                "notes": "No proof invented.",
                "outcomes": [{"date": "2026-12-22", "ask": "real task",
                              "outcome": "success", "verdict": "positive",
                              "verdict_quote": "good", "skill": name,
                              "evidence_ref": "memory/2026-12-22.md:1",
                              "category": "ops", "id": "x-1",
                              "dedup_key": "k", "tokens": None}],
                "provenance": {"fitness": "workspace/tools/skill-data/f.json",
                               "evals": None, "outcomes": "o.jsonl",
                               "derived": "computed", "live_skill": "SKILL.md",
                               "quantum_feedback": None, "sunset": None},
                "quantum_feedback": None, "sunset": None,
            }
            rec.update(over)
            return rec

        v2root = Path(tmp) / "v2"
        v2root.mkdir()

        def v2_skill(name, record, bind=True):
            d = v2root / name
            d.mkdir()
            _write_good_skill(d)
            if bind and isinstance(record.get("verdict"), (dict, list)):
                vs = record["verdict"] if isinstance(record["verdict"], list) \
                    else [record["verdict"]]
                for v in vs:
                    if isinstance(v, dict):
                        v.setdefault("skill_md_sha256", skill_md_sha256(d))
            (d / "evidence.json").write_text(json.dumps(record))
            return d

        # Provenance-format evidence parses; aggregates do NOT promote.
        d = v2_skill("v2-provenance-only", provenance_record("v2-provenance-only"))
        r = check_safe(d)
        print(render(r))
        expect(r["schema_errors"] == [],
               f"provenance record schema-invalid: {r['schema_errors']}")
        gates = {g["gate"]: g["pass"] for g in r["gates"]}
        expect(gates["real_use"], "outcomes[] success+ref should pass real_use")
        expect(not gates["verdict"],
               "aggregate positive verdicts must not pass verdict gate")
        expect(r["decision"] == "hold", "provenance-only record promoted")
        expect(r["evidence_preserved"]["absent_fields"] == ["evals", "sunset"]
               and r["evidence_preserved"]["provenance"]["fitness"]
               == "workspace/tools/skill-data/f.json"
               and "provenance" in r["evidence_preserved"]["keys"],
               "provenance/absent_fields dropped from result")
        expect(main(["--all", str(v2root), "--warn-only"]) == 0,
               "warn-only must exit 0 over provenance records")

        # Fake verdict without by/date does NOT promote (schema-invalid).
        rec = provenance_record("v2-fake-verdict", schema_version=2,
                                verdict={"result": "pass"})
        r = check_safe(v2_skill("v2-fake-verdict", rec))
        expect(r["decision"] == "hold" and r["schema_errors"],
               "verdict without by/date promoted or parsed clean")
        rec = provenance_record("v2-fake-verdict2", schema_version=2,
                                verdict={"by": "", "date": "22-12-2026",
                                         "result": "pass"})
        r = check_safe(v2_skill("v2-fake-verdict2", rec))
        expect(r["decision"] == "hold" and r["schema_errors"],
               "verdict with empty by/bad date promoted")

        # Genuine-shaped positive fixture promotes (provenance + verdict).
        rec = provenance_record(
            "v2-genuine", schema_version=2,
            verdict={"by": "hamudi", "date": "2026-12-22", "result": "pass"})
        r = check_safe(v2_skill("v2-genuine", rec))
        print(render(r))
        expect(r["decision"] == "promote" and r["schema_errors"] == [],
               f"genuine v2 fixture not promoted: {r['schema_errors']}")

        # Negative verdicts never promote: negative-only, and latest-wins.
        rec = provenance_record(
            "v2-negative", schema_version=2,
            verdict={"by": "hamudi", "date": "2026-12-22", "result": "reject"})
        r = check_safe(v2_skill("v2-negative", rec))
        expect(r["decision"] == "hold" and r["schema_errors"] == [],
               "negative verdict promoted or schema-invalid")
        rec = provenance_record(
            "v2-superseded", schema_version=2,
            verdict=[{"by": "hamudi", "date": "2026-12-22", "result": "pass"},
                     {"by": "hamudi", "date": "2026-12-22",
                      "result": "refine"}])  # tie: later in list decides
        r = check_safe(v2_skill("v2-superseded", rec))
        expect(r["decision"] == "hold",
               "earlier pass promoted despite later negative verdict")

        # ---- lane19 verdict policy: who decides, dates, hash binding
        def policy_skill(name, verdict, bind=True, **over):
            rec = provenance_record(name, schema_version=2, verdict=verdict,
                                    **over)
            return check_safe(v2_skill(name, rec, bind=bind))

        r = policy_skill("v2-capri-self",
                         {"by": "capri-self", "date": "2026-12-22",
                          "result": "pass"})
        expect(r["decision"] == "hold" and r["schema_errors"] == [],
               "capri-self positive promoted or schema-invalid")
        r = policy_skill("v2-external",
                         {"by": "external:lane19-tester",
                          "date": "2026-12-22", "result": "pass"})
        expect(r["decision"] == "promote", "external:* positive not promoted")
        r = policy_skill("v2-bad-by",
                         {"by": "self-test", "date": "2026-12-22",
                          "result": "pass"})
        expect(r["decision"] == "hold" and r["schema_errors"],
               "bad verdict-by accepted")
        r = policy_skill("v2-future",
                         {"by": "hamudi", "date": "2999-01-01",
                          "result": "pass"})
        expect(r["decision"] == "hold" and r["schema_errors"],
               "future verdict date accepted")
        r = policy_skill("v2-before-evidence",
                         {"by": "hamudi", "date": "2026-12-21",
                          "result": "pass"})  # outcomes dated 2026-12-22
        expect(r["decision"] == "hold" and r["schema_errors"],
               "verdict predating evidence accepted")
        r = policy_skill("v2-legacy-unbound",
                         {"by": "hamudi", "date": "2026-12-22",
                          "result": "pass"}, bind=False)
        expect(r["decision"] == "hold" and r["schema_errors"] == []
               and "unbound" in r["gates"][4]["reason"],
               "legacy unbound verdict promoted")
        r = policy_skill("v2-stale",
                         {"by": "hamudi", "date": "2026-12-22",
                          "result": "pass", "skill_md_sha256": "0" * 64},
                         bind=False)
        expect(r["decision"] == "hold"
               and "stale" in r["gates"][4]["reason"],
               "stale-hash verdict promoted")
        r = policy_skill("v2-neg-then-pos",
                         [{"by": "hamudi", "date": "2026-12-22",
                           "result": "reject"},
                          {"by": "external:lane19-tester",
                           "date": "2026-12-22", "result": "pass"}])
        expect(r["decision"] == "promote",
               "newer deciding positive did not supersede negative")
        r = policy_skill("v2-self-neg-then-hamudi",
                         [{"by": "capri-self", "date": "2026-12-22",
                           "result": "refine"},
                          {"by": "hamudi", "date": "2026-12-22",
                           "result": "pass"}])
        expect(r["decision"] == "promote"
               and "warn: capri-self negative" in r["gates"][4]["reason"],
               "capri-self negative blocked hamudi positive")
        # lane04: Hamudi's chat words are valid verdict results.
        r = policy_skill("v2-hamudi-good",
                         {"by": "hamudi", "date": "2026-12-22",
                          "result": "good"})
        expect(r["decision"] == "promote" and r["schema_errors"] == [],
               "hamudi chat 'good' did not promote")
        for word in ("bad", "refine"):
            d = v2_skill(f"v2-hamudi-{word}",
                         provenance_record(f"v2-hamudi-{word}",
                                           schema_version=2,
                                           verdict={"by": "hamudi",
                                                    "date": "2026-12-22",
                                                    "result": word}))
            r = check_safe(d)
            expect(r["decision"] == "hold" and r["schema_errors"] == [],
                   f"hamudi chat '{word}' should hold label, schema-valid")
            # ...but the hold is informational: default run exits 0.
            expect(main([str(d)]) == 0,
                   f"default run on hamudi '{word}' hold blocked work")
            expect(main([str(d), "--enforce"]) == 1,
                   f"--enforce on hamudi '{word}' hold must exit 1")
        r = policy_skill("v2-refine-then-good",
                         [{"by": "hamudi", "date": "2026-12-22",
                           "result": "refine"},
                          {"by": "hamudi", "date": "2026-12-22",
                           "result": "good"}])
        expect(r["decision"] == "promote",
               "newer hamudi 'good' did not supersede 'refine'")

        # Malformed provenance variants rejected, never crash.
        bad_variants = {
            "absent_fields": "evals",
            "provenance": ["not", "an", "object"],
            "fitness": {"uses": "3", "positive_verdicts": 5, "verdicts": 1},
            "derived": {"success_rate": 2.5, "verdict_backed": "yes"},
            "generated_at": "yesterday",
            "outcomes": [{"date": "2026-12-22", "ask": "t",
                          "outcome": "great", "verdict": "positive"}],
            "quantum_feedback": "high",
            "provenence": {},  # typo'd top-level key: typo guard retained
            "schema_version": 3,
        }
        for i, (key, value) in enumerate(sorted(bad_variants.items())):
            name = f"v2-bad-{i}"
            rec = provenance_record(name, schema_version=2,
                                    verdict={"by": "hamudi",
                                             "date": "2026-12-22",
                                             "result": "pass"})
            rec[key] = value
            r = check_safe(v2_skill(name, rec))
            expect(r["decision"] == "hold" and r["schema_errors"],
                   f"malformed {key}={value!r} not rejected")

    if failures:
        print("SELF-TEST FAIL: " + "; ".join(failures))
        return 1
    print(f"SELF-TEST PASS: bad held on all 5 gates, good+BOM promoted, "
          f"{len(malformed)} malformed variants held without crashing, "
          f"sweep deterministic, warn-only/enforcing exit codes correct; "
          f"v2: provenance parses+preserved, aggregate/fake/negative "
          f"verdicts hold, genuine v2 promotes, 9 malformed provenance "
          f"variants rejected; lane19: capri-self/bad-by/future/"
          f"before-evidence/unbound/stale hold, external + neg-then-pos "
          f"promote, capri-self negative warns only; lane04: hamudi "
          f"good promotes, bad/refine hold label only, default exit 0, "
          f"--enforce exit 1")
    return 0


# --------------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("skill_dir", nargs="?", help="skill directory to check")
    ap.add_argument("--all", metavar="ROOT",
                    help="sweep every skill dir under ROOT")
    ap.add_argument("--evidence", help="evidence JSON (default: <skill_dir>/evidence.json)")
    ap.add_argument("--validate-evidence", metavar="FILE",
                    help="schema-validate an evidence file and exit")
    ap.add_argument("--skill", help="expected skill name for --validate-evidence")
    ap.add_argument("--print-schema", action="store_true",
                    help="print the evidence.json JSON Schema")
    ap.add_argument("--include-template", action="store_true",
                    help="with --all, also check _-prefixed dirs (e.g. _template)")
    ap.add_argument("--verbose", action="store_true",
                    help="with --all, show every gate per skill")
    ap.add_argument("--warn-only", action="store_true",
                    help="report holds, exit 0 (this is the default; "
                         "promotion is informational, never blocks work)")
    ap.add_argument("--enforce", action="store_true",
                    help="opt-in: exit 1 on any hold (deliberate CI-style "
                         "check only; never the default work path)")
    ap.add_argument("--json", action="store_true", help="emit JSON instead of text")
    ap.add_argument("--self-test", action="store_true", help="run self-test")
    args = ap.parse_args(argv)
    if args.warn_only and args.enforce:
        ap.error("--warn-only and --enforce conflict: pick one")
    warn_only = not args.enforce  # lane04: informational by default

    if args.self_test:
        return self_test()
    if args.print_schema:
        print(dump_json(EVIDENCE_SCHEMA))
        return 0
    if args.validate_evidence:
        path = Path(args.validate_evidence)
        if not path.is_file():
            print(f"error: not a file: {path}", file=sys.stderr)
            return 2
        text, error = read_capped(path)
        if error:
            print(f"INVALID {path.name}: {error}")
            return 1
        try:
            data = _loads_strict(text)
        except (json.JSONDecodeError, RecursionError, ValueError) as exc:
            print(f"INVALID {path.name}: not valid JSON: {exc}")
            return 1
        errors = validate_evidence(data, args.skill)
        if errors:
            print(f"INVALID {path.name}: " + "; ".join(errors))
            return 1
        print(f"VALID {path.name}: conforms to evidence schema v2")
        return 0
    if args.all:
        if args.skill_dir:
            ap.error("pass either SKILL_DIR or --all ROOT, not both")
        try:
            summary = sweep(args.all, include_template=args.include_template)
        except FileNotFoundError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        if summary["total"] == 0:
            print(f"error: no skill dirs found under {args.all}", file=sys.stderr)
            return 2
        summary["warn_only"] = warn_only
        print(dump_json(summary) if args.json
              else render_sweep(summary, warn_only, args.verbose))
        return 0 if (warn_only or summary["hold"] == 0) else 1
    if not args.skill_dir:
        ap.error("skill_dir required (or --all ROOT / --self-test)")
    try:
        result = check(args.skill_dir, args.evidence)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    result["warn_only"] = warn_only
    print(dump_json(result) if args.json else render(result))
    return 0 if (warn_only or result["decision"] == "promote") else 1


if __name__ == "__main__":
    sys.exit(main())
