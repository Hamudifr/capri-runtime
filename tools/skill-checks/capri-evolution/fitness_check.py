#!/usr/bin/env python3
"""Fitness coverage live skills only; archived verified in archive, phantoms FAIL."""
import json, pathlib, re, sys, time
WS=pathlib.Path.home()/"workspace"
p=WS/"tools/skill-data/capri-evolution/fitness.json"
if not p.exists(): print(f"FAIL fitness data missing: {p}"); sys.exit(1)
live={d.name for d in (WS/"custom-skills").iterdir() if d.is_dir() and not d.name.startswith(("_",".")) and (d/"SKILL.md").exists()}
archived_dirs={d.name for base in (WS/"archive").glob("skills-demoted-*") if base.is_dir() for d in base.iterdir() if d.is_dir() and (d/"SKILL.md").exists()}
def _no_dup(pairs):  # duplicate ledger ids reject, never last-line-wins (cf. fitness_log)
    o={}
    for k,v in pairs:
        if k in o: raise ValueError(f"duplicate key {k!r}")
        o[k]=v
    return o
try: d=json.loads(p.read_text(),object_pairs_hook=_no_dup)
except Exception as e: print(f"FAIL fitness ledger unparseable/duplicate keys: {e}"); sys.exit(1)
skills=d.get("skills",d)
items=dict(skills.items()) if isinstance(skills,dict) else {s.get("name"):s for s in skills}
bad=[]; warn=[]
_canon={}
for k in items:  # alias-split identity (capri_learning vs capri-learning) = one skill counted twice
    c=re.sub(r"[-_\s]+","-",str(k).strip().lower()).strip("-")
    if c in _canon: bad.append(k)
    _canon[c]=k
for k,v in items.items():
    if not isinstance(v,dict): bad.append(k); continue
    ks=("uses","successes","failures","verdicts","positive_verdicts")
    if not all(type(v.get(x,0)) is int and v.get(x,0)>=0 for x in ks): bad.append(k); continue
    if v.get("successes",0)+v.get("failures",0)!=v.get("uses",0) or v.get("verdicts",0)>v.get("uses",0) or v.get("positive_verdicts",0)>v.get("verdicts",0): bad.append(k)
    if "skill" in v and v["skill"]!=k: bad.append(k)
    ev=v.get("evidence")
    if ev is not None and not (isinstance(ev,list) and all(isinstance(x,str) and x.strip() for x in ev)): bad.append(k)
    fc=v.get("failure_causes")
    if fc is not None and not (isinstance(fc,dict) and all(isinstance(c,dict)
        and type(c.get("observations",0)) is int and c.get("observations",0)>=0
        and type(c.get("recurrences",0)) is int and c.get("recurrences",0)>=0
        and (c.get("resolved_by") is None or isinstance(c.get("resolved_by"),str)) for c in fc.values())): bad.append(k)
    if v.get("tokens") is not None and not (type(v["tokens"]) is int and v["tokens"]>0): bad.append(k)
    if "legacy_evidence_missing" in v and not isinstance(v["legacy_evidence_missing"],bool): bad.append(k)
    for f in ("first_seen","last_used"):
        if f in v and not (type(v[f]) in (int,float) and 0<=v[f]<=time.time()+86400): bad.append(k)
    # Historical bulk imports carry counts without per-use evidence/verdicts:
    # surface, never silently bless -- but do not fail history retroactively.
    if v.get("uses",0)>len(ev or []): warn.append(f"{k} uses={v['uses']} evidence_items={len(ev or [])}")
    if v.get("successes",0)>v.get("verdicts",0): warn.append(f"{k} successes={v['successes']} verdicts={v.get('verdicts',0)} (verdict-less successes)")
used=[k for k,v in items.items() if k in live and isinstance(v,dict) and v.get("uses",0)>0]
deep=[k for k,v in items.items() if k in live and isinstance(v,dict) and v.get("uses",0)>=3]
verdicted=[k for k,v in items.items() if k in live and isinstance(v,dict) and v.get("verdicts",0)>0]
archived=[k for k in items if k not in live and k in archived_dirs]
phantom=[k for k in items if k not in live and k not in archived_dirs]
print(f"fitness used={len(used)}/{len(live)} deep>=3={len(deep)} verdict_backed={len(verdicted)}/{len(live)} archived={len(archived)}")
for w in warn: print("WARN",w)
ok=bool(used) and not bad and not phantom
if bad: print(f"FAIL invalid fitness records: {sorted(bad)}")
if phantom: print(f"FAIL phantom fitness records (not live, not archived): {sorted(phantom)}")
print("PASS" if ok else "FAIL fitness phantom/invalid")
sys.exit(0 if ok else 1)
