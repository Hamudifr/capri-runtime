#!/usr/bin/env python3
"""Validator proposal for outcomes.jsonl (stdlib only). Exit 1 on errors, warnings allowed.
Usage: validate_outcomes.py [path] [--strict]  (--strict promotes warnings to errors)"""
import json, re, sys
from pathlib import Path
from collections import Counter

OUTCOME={"success","partial","failure","pending","declined"}
VERDICT={"positive","negative","none"}
CATEGORY={"3d","advice","build","coordination","data","design","eval","game","image",
 "job","memory","ops","repo","research","skills","social","trading","trust","video"}  # v1 freeze; new value = schema bump
REQUIRED={"id","date","ask","category","skill","outcome","verdict","verdict_quote",
 "evidence_ref","tokens","dedup_key"}
OPTIONAL={"note","schema_version","recorded_at","ask_source","quote_verbatim",
 "declined_by","pending_on","thread_key","supersedes"}
DATE=re.compile(r"^\d{4}-\d{2}-\d{2}$")
EVID=re.compile(r"^memory/(\d{4}-\d{2}-\d{2})\.md:(\d+)$")
def _no_dup_keys(pairs):  # duplicate keys must reject, never last-line-wins (cf. fitness_log)
    obj={}
    for k,v in pairs:
        if k in obj: raise ValueError(f"duplicate key {k!r}")
        obj[k]=v
    return obj
def norm(s):  # case/space/quote-style-insensitive, for dup + quote-in-evidence checks
    s=str(s).casefold().replace("’","'").replace("‘","'").replace("“",'"').replace("”",'"')
    return " ".join(s.split())

def validate(path, memory_dir=Path.home()/"memory"):
    errors, warnings, rows = [], [], []
    for i, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip(): errors.append(f"L{i}: blank line"); continue
        try: r=json.loads(line,object_pairs_hook=_no_dup_keys)
        except Exception as e: errors.append(f"L{i}: invalid JSON: {e}"); continue
        if not isinstance(r,dict): errors.append(f"L{i}: row is not an object"); continue
        rows.append(r)
        keys=set(r)
        if not REQUIRED <= keys: errors.append(f"L{i} {r.get('id')}: missing {sorted(REQUIRED-keys)}")
        if keys-REQUIRED-OPTIONAL: errors.append(f"L{i} {r.get('id')}: unknown keys {sorted(keys-REQUIRED-OPTIONAL)}")
        if not DATE.match(str(r.get("date",""))): errors.append(f"L{i}: bad date")
        if r.get("outcome") not in OUTCOME: errors.append(f"L{i} {r.get('id')}: outcome not in enum")
        if r.get("verdict") not in VERDICT: errors.append(f"L{i} {r.get('id')}: verdict not in enum")
        if r.get("category") not in CATEGORY: errors.append(f"L{i} {r.get('id')}: category '{r.get('category')}' not in v1 enum (schema bump required)")
        if not (r.get("skill") is None or isinstance(r.get("skill"),str)): errors.append(f"L{i}: skill must be str|null")
        if not (r.get("tokens") is None or (type(r.get("tokens")) is int and r["tokens"]>0)):
            errors.append(f"L{i} {r.get('id')}: tokens must be positive int|null (never estimate/divide cohorts)")
        if (r.get("outcome"),r.get("verdict")) in {("success","negative"),("failure","positive")}: errors.append(f"L{i} {r.get('id')}: outcome/verdict contradiction")
        if not str(r.get("ask","")).strip(): errors.append(f"L{i}: ask empty")
        for f in ("id","ask","category","evidence_ref","dedup_key"):
            if not isinstance(r.get(f),str) or not r[f].strip(): errors.append(f"L{i} {r.get('id')}: {f} must be non-empty str")
        if r.get("verdict_quote") is not None and not isinstance(r.get("verdict_quote"),str):
            errors.append(f"L{i} {r.get('id')}: verdict_quote must be str|null")
        elif r.get("verdict_quote") and len(norm(r["verdict_quote"]))<8:
            errors.append(f"L{i} {r.get('id')}: verdict_quote too short to prove provenance (<8 chars occurs in any evidence file); put short verdicts in note")
        for f in ("note","ask_source","thread_key","supersedes"):
            if f in r and (not isinstance(r[f],str) or not r[f].strip()): errors.append(f"L{i} {r.get('id')}: {f} must be non-empty str")
        if "schema_version" in r and not (type(r["schema_version"]) is int and r["schema_version"]>=1):
            errors.append(f"L{i} {r.get('id')}: schema_version must be int>=1")
        if "quote_verbatim" in r and not isinstance(r["quote_verbatim"],bool):
            errors.append(f"L{i} {r.get('id')}: quote_verbatim must be bool")
        if "recorded_at" in r:
            try:
                import datetime; ra=datetime.datetime.fromisoformat(str(r["recorded_at"]).replace("Z","+00:00"))
                if ra.date()>datetime.date.today()+datetime.timedelta(days=1): errors.append(f"L{i} {r.get('id')}: recorded_at in future")
            except Exception: errors.append(f"L{i} {r.get('id')}: recorded_at not ISO date/datetime")
        if r.get("skill") and not ((Path.home()/"workspace/custom-skills"/str(r["skill"])/"SKILL.md").exists() or list((Path.home()/"workspace/archive").glob(f"*/{r['skill']}/SKILL.md"))): errors.append(f"L{i}: ghost skill {r.get('skill')}")
        try:
            import datetime; d=datetime.date.fromisoformat(str(r.get("date","")))
            if d>datetime.date.today()+datetime.timedelta(days=1):  # +1d timezone grace
                errors.append(f"L{i} {r.get('id')}: date {d} is in the future (invented row?)")
        except Exception: errors.append(f"L{i}: date not calendar-valid")
        # verdict/quote honesty: none => null quote (error); verdict without quote = paraphrase-only (warning, needs quote_verbatim:false in v2)
        if r.get("verdict")=="none" and r.get("verdict_quote") is not None:
            errors.append(f"L{i} {r.get('id')}: verdict none but quote present")
        if r.get("verdict")!="none" and not r.get("verdict_quote"):
            warnings.append(f"L{i} {r.get('id')}: verdict {r.get('verdict')} without verbatim quote (paraphrase-only; set quote_verbatim:false)")
        if r.get("quote_verbatim") is False and r.get("verdict_quote"):
            errors.append(f"L{i} {r.get('id')}: quote_verbatim false but quote present — move paraphrase to note")
        # dedup_key consistency
        prefix=f"{r.get('date')}|{r.get('skill') or 'none'}|"
        if not str(r.get("dedup_key","")).startswith(prefix) or len(str(r.get("dedup_key",""))[len(prefix):])<2:
            errors.append(f"L{i} {r.get('id')}: dedup_key must be date|skill-or-none|slug")
        if not str(r.get("id","")).endswith(str(r.get("date",""))):
            warnings.append(f"L{i} {r.get('id')}: id does not end with date")
        # conditional v2 fields
        if "declined_by" in r and r["declined_by"] not in {"agent","user"}:
            errors.append(f"L{i} {r.get('id')}: declined_by must be agent|user")
        if "pending_on" in r and r["pending_on"] not in {"user","external","agent"}:
            errors.append(f"L{i} {r.get('id')}: pending_on must be user|external|agent")
        # evidence anchor resolves
        m=EVID.match(str(r.get("evidence_ref","")))
        if not m: errors.append(f"L{i} {r.get('id')}: evidence_ref must be memory/YYYY-MM-DD.md:LINE")
        else:
            f=memory_dir/f"{m.group(1)}.md"
            if not f.exists(): errors.append(f"L{i} {r.get('id')}: evidence file missing")
            else:
                text=f.read_text(errors='ignore')
                if not 1<=int(m.group(2))<=len(text.splitlines()):
                    errors.append(f"L{i} {r.get('id')}: evidence line out of range (anchor drift?)")
                # invented-evidence guard: a claimed verbatim quote must occur in
                # the cited evidence file (not necessarily on the cited line --
                # real anchors are loose: only 1/13 quotes sit on their line).
                if r.get("verdict_quote") and norm(r["verdict_quote"]) not in norm(text):
                    errors.append(f"L{i} {r.get('id')}: verdict_quote not found in {f.name} (invented quote?)")
            if m.group(1)!=r.get("date"):
                warnings.append(f"L{i} {r.get('id')}: evidence date {m.group(1)} != row date {r.get('date')} (ok if verdict recorded next day; note it)")
    if not rows: errors.append("empty ledger: 0 rows (truncation must fail closed)")
    ids={r.get("id") for r in rows}
    for r in rows:
        if r.get("supersedes") and (r["supersedes"] not in ids or r["supersedes"]==r.get("id")):
            errors.append(f"{r.get('id')}: supersedes {r['supersedes']!r} does not reference another row")
    for field in ("id","dedup_key"):  # normalized: "XAUUSD " must not evade "xauusd"
        for k,c in Counter(norm(r.get(field,"")) for r in rows).items():
            if c>1: errors.append(f"duplicate {field} (normalized): {k} x{c}")
    # same ask+date+skill under a fresh slug = possible double-count; a legit
    # repeat attempt should say so (note/supersedes), so warn, don't block.
    by_ask={}
    for r in rows: by_ask.setdefault((r.get("date"),r.get("skill"),norm(r.get("ask",""))),[]).append(r)
    for k,rs in by_ask.items():
        if len(rs)>1 and len({norm(r.get("dedup_key","")) for r in rs})>1:
            warnings.append(f"possible duplicate ask {k[0]} {k[2]!r} x{len(rs)} under different dedup_keys {[r.get('id') for r in rs]}")
    for k,c in Counter(r.get("evidence_ref") for r in rows).items():
        if c>1: warnings.append(f"evidence_ref reused x{c}: {k} (one line backing {c} rows?)")
    if rows and all(r.get("tokens") is None for r in rows):
        warnings.append(f"tokens null {len(rows)}/{len(rows)}: tokens/verified-success not computable from this ledger")
    return rows, errors, warnings

if __name__=="__main__":
    args=[a for a in sys.argv[1:] if a!="--strict"]
    path=args[0] if args else str(Path.home()/"workspace/tools/skill-data/capri-evolution/outcomes.jsonl")
    rows,errors,warnings=validate(path)
    print(f"{path}: {len(rows)} rows, {len(errors)} errors, {len(warnings)} warnings")
    for w in warnings: print("WARN",w)
    for e in errors: print("ERROR",e)
    sys.exit(1 if errors or ("--strict" in sys.argv and warnings) else 0)
