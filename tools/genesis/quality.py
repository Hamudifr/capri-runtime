#!/usr/bin/env python3
"""Genesis quality dashboard (quality-first).
Primary metrics: success rate, repeat mistakes. Verdict trend/pass^k NOT computed from aggregates (null until event ledger).
Repeat mistake = same root cause recurring AFTER a fix (weight 2). Re-observing
an already-open defect is an observation, not a new failure; resolved causes
collapse out of the repeat count with history preserved. Failures logged before
root-cause tracking stay visible as legacy_unclassified, never silently zero.
Tokens are a cost guardrail only, never the goal. Honest n; small n = no trend.
Reliability needs >=5 DISTINCT evidence entries unique to the skill: one quote
repeated 5x (any casing/punctuation/date dressing) is one piece of evidence,
not five. Positive verdicts cannot exceed successes.
Usage: quality.py [--selftest]"""
import json, pathlib, re, sys
H=pathlib.Path.home()
FIT=H/"workspace/tools/skill-data/capri-evolution/fitness.json"
def valid_record(k,v,skills=None):
    if not isinstance(v,dict): return False
    ks=("uses","successes","failures","verdicts","positive_verdicts")
    if not all(type(v.get(x,0)) is int and v.get(x,0)>=0 for x in ks): return False
    if v.get("successes",0)+v.get("failures",0)!=v.get("uses",0): return False
    if v.get("verdicts",0)>v.get("uses",0): return False
    if "skill" in v and v["skill"]!=k: return False
    if v.get("successes",0)>v.get("uses",0) or v.get("positive_verdicts",0)>v.get("verdicts",0): return False
    if v.get("positive_verdicts",0)>v.get("successes",0): return False  # a positive verdict needs a success
    for f in ("evidence","quotes"):
        ev=v.get(f)
        if ev is not None and (not isinstance(ev,list) or not all(
                isinstance(e,str) or (isinstance(e,dict) and isinstance(e.get("quote") or e.get("text") or e.get("evidence"),str))
                for e in ev)): return False
    if skills is not None and k not in skills: return False
    causes=v.get("failure_causes") or {}
    if not isinstance(causes,dict): return False
    return all(isinstance(c,dict) and type(c.get("observations",0)) is int and c.get("observations",0)>=0
               and type(c.get("recurrences",0)) is int and c.get("recurrences",0)>=0 for c in causes.values())
def cause_open(c):
    rb=str(c.get("resolved_by") or "")
    low=rb.lower()
    if "never recurs" in low or "pending only" in low: return c.get("recurrences",0)>0
    return not rb or bool(re.search(r"\b(todo|not resolved|unresolved|pending)\b",rb,re.I)) or c.get("recurrences",0)>0
def _norm(s): return re.sub(r"[^a-z0-9]+"," ",s.lower()).strip()
def evidence_keys(v):
    """One dedup key per evidence/quote entry. If an entry quotes someone, the
    quote itself is the key, so the same quote re-dated/re-cited/re-punctuated
    still collapses to one; unquoted entries key on their whole normalized text."""
    keys=[]
    for f in ("evidence","quotes"):
        for e in v.get(f) or []:
            s=e if isinstance(e,str) else (e.get("quote") or e.get("text") or e.get("evidence") or "")
            quoted=re.findall(r'"([^"]+)"|“([^”]+)”',s)
            parts=[a or b for a,b in quoted]
            key=_norm(" ".join(parts)) if parts else _norm(s)
            if key: keys.append(key)
    return keys
def evidence_stats(fit):
    """{skill: distinct evidence unique to that skill}, {skill: raw->distinct} for dupes.
    Evidence shared verbatim across skills counts for none of them: copy-pasted
    support is not independent support."""
    per={k:evidence_keys(v) for k,v in fit.items()}
    owners={}
    for k,ks in per.items():
        for key in set(ks): owners.setdefault(key,set()).add(k)
    unique={k:sum(1 for key in set(ks) if owners[key]=={k}) for k,ks in per.items()}
    dupes={k:f"{len(ks)}->{len(set(ks))}" for k,ks in per.items() if len(ks)!=len(set(ks))}
    return unique,dupes
def reliable_candidates(fit,unresolved):
    uniq,_=evidence_stats(fit)
    return [k for k,v in fit.items() if v.get("uses",0)>=5
            and v.get("successes",0)/max(v.get("uses",1),1)>=0.8
            and v.get("verdicts",0)>=5
            and v.get("positive_verdicts",0)/max(v.get("verdicts",1),1)>=0.8
            and uniq.get(k,0)>=5 and k not in unresolved]
def clean_fit(fit,skills=None):
    seen={}; invalid=[]; dup=[]; archived=[]
    for k,v in fit.items():
        if skills is not None and k not in skills:
            # valid archived history vs malformed: label honestly, exclude either way
            (archived if valid_record(k,v,None) else invalid).append(k); continue
        if not valid_record(k,v,skills): invalid.append(k); continue
        sig=json.dumps(v,sort_keys=True)
        if sig in seen and v.get("uses",0)>=5: dup.append(k); continue
        seen[sig]=k
    return {k:v for k,v in fit.items() if k not in invalid and k not in dup and k not in archived},invalid,dup,archived
def cause_stats(fit):
    unresolved, resolved, repeat, legacy = {}, {}, {}, {}
    for k,v in fit.items():
        causes=v.get("failure_causes") or {}
        obs=sum(c.get("observations",0) for c in causes.values())
        un=[cid for cid,c in causes.items() if cause_open(c)]
        res=[cid for cid,c in causes.items() if not cause_open(c)]
        rec=sum(c.get("recurrences",0) for c in causes.values())
        if un: unresolved[k]=un
        if res: resolved[k]=res
        if rec: repeat[k]=rec*2  # recurrence after fix counts double
        legacy_n=v.get("failures",0)-min(obs,v.get("failures",0))
        if legacy_n>0: legacy[k]=legacy_n
    return unresolved,resolved,repeat,legacy
def report(fit,skills):
    fit,invalid,dup,archived=clean_fit(fit,skills)
    if archived: print(f"archived_records_excluded={sorted(archived)}")
    if invalid: print(f"invalid_records_excluded={sorted(invalid)}")
    if dup: print(f"duplicate_records_excluded={sorted(dup)}")
    uses=sum(v.get("uses",0) for v in fit.values())
    succ=sum(v.get("successes",0) for v in fit.values())
    fail=sum(v.get("failures",0) for v in fit.values())
    verd=sum(v.get("verdicts",0) for v in fit.values())
    pos=sum(v.get("positive_verdicts",0) for v in fit.values())
    unresolved,resolved,repeat,legacy=cause_stats(fit)
    reliable=reliable_candidates(fit,unresolved)
    _,dup_evidence=evidence_stats(fit)
    verdictless={k:v.get("successes",0)-v.get("positive_verdicts",0) for k,v in fit.items() if v.get("successes",0)>v.get("positive_verdicts",0)}
    print(f"skills_with_fitness={len(fit)} uses={uses} successes={succ} failures={fail} (raw history preserved)")
    print(f"success_rate={succ/uses:.3f} (n={uses})" if uses else "success_rate=null (n=0)")
    print(f"verdicts={verd} positive={pos} positive_rate={pos/verd:.3f} (n={verd})" if verd else "verdicts=0")
    print(f"unresolved_root_causes={unresolved or 'none'}")
    print(f"resolved_root_causes={resolved or 'none'}")
    print(f"repeat_mistakes_recurrence_after_fix_x2={repeat or 'none'}")
    print(f"legacy_unclassified_failures={legacy or 'none'}")
    print(f"legacy_verdictless_successes={verdictless or 'none'} (successes beyond positive verdicts; not reliability evidence)")
    if dup_evidence: print(f"duplicate_evidence_collapsed(raw->distinct)={dup_evidence}")
    print(f"reliability_candidates(>=5 uses,>=80%,>=5 verdicts,>=5 distinct evidence)={sorted(reliable)}")
    if verd<10: print("verdict_trend=unproven (n<10, no trend claim)")
    return uses,succ,fail,verd,pos
def selftest():
    fit={"a":{"uses":10,"successes":9,"failures":1,"verdicts":4,"positive_verdicts":3,
              "failure_causes":{"c1":{"observations":1,"resolved_by":None,"recurrences":0}}},
         # capri-learning fixture: 7 observations, 1 resolved cause -> no repeat, no unresolved
         "capri-learning":{"uses":8,"successes":1,"failures":7,"verdicts":1,"positive_verdicts":1,
              "failure_causes":{"hot-memory-budget":{"observations":7,"resolved_by":"cleanup + health 9/9","recurrences":0}}},
         # recurrence after fix: reopened, repeat weight 2
         "b":{"uses":3,"successes":0,"failures":3,"verdicts":1,"positive_verdicts":0,
              "failure_causes":{"c2":{"observations":3,"resolved_by":None,"recurrences":1}}},
         # pre-schema failures stay legacy-visible
         "old":{"uses":2,"successes":0,"failures":2,"verdicts":0,"positive_verdicts":0}}
    u,s,f,v,p=report(fit,set(fit)); assert (u,s,f,v,p)==(23,10,13,6,4)
    un,res,rep,leg=cause_stats(fit)
    assert un=={"a":["c1"],"b":["c2"]} and res=={"capri-learning":["hot-memory-budget"]}
    assert rep=={"b":2} and leg=={"old":2}
    bad={"ghost":{"uses":5,"successes":100,"failures":-50,"verdicts":2,"positive_verdicts":99},
         "recur":{"uses":6,"successes":6,"failures":0,"verdicts":2,"positive_verdicts":2,
                  "failure_causes":{"c":{"observations":1,"resolved_by":"old fix","recurrences":2}}}}
    cf,inv,_,arch=clean_fit(bad,{"recur"}); assert inv==["ghost"] and arch==[]
    _,_,_,arch2=clean_fit({"old-skill":{"uses":1,"successes":1,"failures":0,"verdicts":0,"positive_verdicts":0}},{"live"}); assert arch2==["old-skill"] and cause_stats(cf)[0]=={"recur":["c"]}
    # positive verdicts cannot exceed successes (4 successes, 5 positive = invented)
    inflated={"uses":5,"successes":4,"failures":1,"verdicts":5,"positive_verdicts":5}
    assert not valid_record("x",inflated) and clean_fit({"x":inflated},{"x"})[1]==["x"]
    # one invented quote repeated 5x, re-dated/re-punctuated, is ONE evidence: not reliable
    base={"uses":5,"successes":5,"failures":0,"verdicts":5,"positive_verdicts":5}
    repeated=dict(base,evidence=[f'2026-01-1{i} Operator: "Great work!" (memory/x.md:{i})' for i in range(5)])
    assert evidence_stats({"r":repeated})==({"r":1},{"r":"5->1"})
    assert reliable_candidates({"r":repeated},{})==[]
    # five genuinely distinct evidence entries do clear the gate
    distinct=dict(base,evidence=[f'2026-01-10 task {i} done, Operator: "good {i}"' for i in range(5)])
    assert reliable_candidates({"d":distinct},{})==["d"]
    # same five quotes copy-pasted into a second skill support neither
    assert reliable_candidates({"d":distinct,"e":dict(distinct)},{})==[]
    # counts alone, no evidence at all: not reliable
    assert reliable_candidates({"n":dict(base)},{})==[]
    print("quality selftest PASS")
if __name__=="__main__":
    if "--selftest" in sys.argv: selftest()
    else:
        skills={x.name for x in (H/"workspace/custom-skills").iterdir() if x.is_dir() and not x.name.startswith(("_",".")) and (x/"SKILL.md").exists()}
        report(json.loads(FIT.read_text()) if FIT.exists() else {},skills)
