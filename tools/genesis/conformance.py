#!/usr/bin/env python3
"""Genesis Standard v1 conformance checker. Scores a skill dir (or repo of skills)
L0 format / L1 gap / L2 ablation / L3 fitness / L4 reliability-proven, with evidence.
Superset of agentskills.io: L0 = valid Agent Skill. Never edits.
Provenance cap (2026-12-21, queue-cap5 security rank 5; hardened after pentest
found L4 forgery via one duplicated outcome + empty sibling artifact + invented
counts): L3/L4 counts and arena text are self-authored, so levels above L2
require resolvable provenance -- fitness record `outcome_ids` deduplicated
(by id and by `dedup_key`) and all present in outcomes.jsonl (beside the
fitness file) for this skill, every claimed count bounded by the distinct
resolved outcomes (uses/successes/failures/verdicts/positive_verdicts each
<= the matching distinct-outcome count), plus an arena citation
`artifact: <path> sha256:<hex>` whose file lives inside the skill dir itself
(not a sibling, parent, or elsewhere in ~/workspace; not SKILL.md), is
non-trivial in size, names this skill and the arena/ablation/verdict, and
hashes to the cited value. Without it the level is capped at L2 and labelled
self-attested. This makes a claim traceable, not trustworthy: whoever
controls all files can still forge distinct outcome records and an artifact.
Usage: conformance.py [skill-dir|repo-dir ...] [--fitness fitness.json] | --selftest"""
import hashlib, json, pathlib, re, sys, tempfile
FIT_DEFAULT=pathlib.Path.home()/"workspace/tools/skill-data/capri-evolution/fitness.json"
def frontmatter(text):
    m=re.match(r"^---\n(.*?)\n---\n",text,re.S)
    if not m: return None
    fm={}
    for line in m.group(1).splitlines():
        if ":" in line and not line.startswith(" "):
            k,v=line.split(":",1); fm[k.strip()]=v.strip().strip('"\'')
    return fm
def score_skill(d,fitness=None,outcomes=None):
    d=pathlib.Path(d); f=d/"SKILL.md"; ev=[]
    if not f.exists(): return -1,["no SKILL.md"]
    text=f.read_text(errors="ignore"); fm=frontmatter(text)
    if not fm or not fm.get("name") or not fm.get("description"): return -1,["invalid frontmatter"]
    if fm["name"]!=d.name: return -1,[f"name {fm['name']} != dir {d.name}"]
    if len(text.splitlines())>=500: return -1,["body >=500 lines"]
    level=0; ev.append("L0 valid Agent Skill format")
    rec=fitness.get(d.name,{}) if isinstance(fitness,dict) else {}
    if not isinstance(rec,dict): rec={}
    def valid_counts(r):
        ks=("uses","successes","failures","verdicts","positive_verdicts")
        return all(type(r.get(k,0)) is int and r.get(k,0)>=0 for k in ks) and r.get("successes",0)+r.get("failures",0)==r.get("uses",0) and r.get("successes",0)<=r.get("uses",0) and r.get("positive_verdicts",0)<=r.get("successes",0) and r.get("verdicts",0)<=r.get("uses",0) and r.get("positive_verdicts",0)<=r.get("verdicts",0)
    fit_ok=valid_counts(rec)
    causes=rec.get("failure_causes") if isinstance(rec.get("failure_causes"),dict) else {}
    def cause_open(c):
        if not isinstance(c,dict): return True
        rb=str(c.get("resolved_by") or "")
        return (not rb or re.search(r"\b(todo|never|not resolved|unresolved|pending)\b",rb,re.I)
                or not isinstance(c.get("recurrences",0),int) or c.get("recurrences",0)>0)
    # Structured evidence only: stuffing/negation/future/template earns nothing.
    clean=re.sub(r"```.*?```","",text,flags=re.S)
    def section(pat):
        ms=list(re.finditer(r"^#{1,3}([^\n]*("+pat+r")[^\n]*)\n(.*?)(?=^#{1,3} |\Z)",clean,re.S|re.M|re.I))
        return (ms[-1].group(1)+"\n"+ms[-1].group(3)).lower() if ms else ""  # last section wins: corrections override
    NEG=r"(?:no|none|never|not|zero|untested|denied|n/a)"
    FUT=r"(?:todo|eventually|pending|planned|scheduled|awaiting|expected|tomorrow|will|would|next week)"
    def negated(sec,kw):
        return bool(re.search(r"\b"+NEG+r"\b[^.]{0,60}?\b(?:"+kw+r")\b|\b(?:"+kw+r")\b\W{0,3}\b"+NEG+r"\b",sec,re.S))
    def future(sec,kw):
        return bool(re.search(r"\b"+FUT+r"\b[^.]{0,60}?\b(?:"+kw+r")\b|\b(?:"+kw+r")\b[^.]{0,40}?\b"+FUT+r"\b",sec,re.S))
    def substantive(sec): return len(sec.split())>=5 and not re.search(r"\b(example|template|fill in)\b",sec)
    gap_sec=section(r"gap card|gap evidence|failure evidence")
    real_causes=[c for c in causes.values() if isinstance(c,dict) and isinstance(c.get("observations"),int) and c["observations"]>=1]
    if (substantive(gap_sec) and re.search(r"evidence|baseline|failure|cost|repeated",gap_sec)
        and not negated(gap_sec,r"gap|evidence|failure|baseline")) or real_causes:
        level=1; ev.append("L1 structured gap/failure-cause evidence")
    arena_sec=section(r"arena verdict|ablation verdict|arena|ablation")
    arena_neg=bool(arena_sec and (re.search(r"\b(not|never|no)\W{0,3}\bpromot",arena_sec) or re.search(r"without (any )?(ablation|arena|evidence|testing)",arena_sec) or negated(arena_sec,r"arena|ablation|verdict|promot\w*|run|performed|promotion")
                                  or future(arena_sec,r"arena|ablation|verdict|promot\w*|run")))
    verdicts=re.findall(r"verdict\W{0,20}?\b(promoted|promote|rejected|reject|refine|rollback|rolled back)\b",arena_sec)
    last_verdict=verdicts[-1] if verdicts else ""
    rejected=last_verdict in ("rejected","reject","rollback","rolled back") or bool(re.search(r"\b(rejected|rollback|rolled back)\b",arena_sec)) and last_verdict not in ("promoted","promote")
    arena_promoted=bool(substantive(arena_sec) and not arena_neg and not rejected
                        and (last_verdict in ("promoted","promote") or re.search(r"\bpromoted\b",arena_sec)))
    arena_not_run=bool(arena_sec and (negated(arena_sec,r"arena|ablation|run|performed") or future(arena_sec,r"arena|ablation|run")))
    if level>=1 and substantive(arena_sec) and not arena_not_run and (verdicts or re.search(r"\b(promoted|rejected)\b",arena_sec)):
        level=2; ev.append("L2 structured arena verdict recorded")
    # Provenance gate for L3+: deduplicated resolvable outcome ids, counts
    # bounded by those distinct outcomes, + bound hashed arena artifact.
    # Duplicating one outcome_id (or one dedup_key under many ids) counts
    # once; invented uses/successes/verdicts above the distinct records
    # that back them fail the gate instead of inflating the level.
    if not isinstance(outcomes,dict): outcomes={}
    raw_ids=rec.get("outcome_ids") if isinstance(rec.get("outcome_ids"),list) else []
    ids=list(dict.fromkeys(raw_ids)) if all(isinstance(i,str) and i for i in raw_ids) else []
    def outcome_ok(i):
        o=outcomes.get(i)
        return (isinstance(o,dict) and o.get("skill")==d.name and o.get("id",i)==i
                and o.get("outcome") in ("success","failure","partial","pending","declined")
                and o.get("verdict") in ("positive","negative","none")
                and (o.get("outcome"),o.get("verdict")) not in
                    (("success","negative"),("failure","positive")))
    resolved=[]; seen_events=set()
    for i in ids:
        if not outcome_ok(i): continue
        event=outcomes[i].get("dedup_key") or i  # same event, many ids = one outcome
        if event in seen_events: continue
        seen_events.add(event); resolved.append(outcomes[i])
    ids_ok=bool(ids) and len(resolved)==len(seen_events) and all(outcome_ok(i) for i in ids) and any(
        o.get("verdict")!="none" for o in resolved)
    def backed(key,pred): return rec.get(key,0)<=sum(1 for o in resolved if pred(o))
    counts_ok=(fit_ok and rec.get("uses",0)<=len(resolved)
               and backed("successes",lambda o:o.get("outcome")=="success")
               and backed("failures",lambda o:o.get("outcome")=="failure")
               and backed("verdicts",lambda o:o.get("verdict") in ("positive","negative"))
               and backed("positive_verdicts",lambda o:o.get("verdict")=="positive"))
    artifact_ok=False
    cites=list(re.finditer(r"artifact:\s*(\S+)\s+sha256:([0-9a-fA-F]{64})",clean))
    if cites:
        m=cites[-1]  # last citation wins: corrections override, as with sections
        p=pathlib.Path(m.group(1)); p=p if p.is_absolute() else d/p
        try:
            rp,root=p.resolve(),d.resolve()
            # Inside this skill dir only: no empty sibling / parent / workspace
            # file, no SKILL.md self-citation, no symlink escape (resolve first).
            if rp.is_file() and rp!=root/"SKILL.md" and rp.is_relative_to(root) and rp!=root:
                data=rp.read_bytes() if 32<=rp.stat().st_size<=10_000_000 else b""
                body=data.decode("utf-8",errors="ignore").lower()
                artifact_ok=(bool(data) and len(body.split())>=5 and d.name.lower() in body
                             and re.search(r"\b(arena|ablation|verdict)\b",body) is not None
                             and hashlib.sha256(data).hexdigest()==m.group(2).lower())
        except OSError:
            artifact_ok=False
    prov3=ids_ok and counts_ok and artifact_ok
    prov4=(prov3 and len(resolved)>=5
           and sum(1 for o in resolved if o.get("verdict") in ("positive","negative"))>=2
           and any(o.get("verdict")=="positive" for o in resolved))
    # L3 fitness real use; rejected arena is L2 terminal, never progresses.
    would3=level>=2 and arena_promoted and fit_ok and rec.get("uses",0)>0 and rec.get("verdicts",0)>0
    if would3 and prov3:
        level=3; ev.append(f"L3 fitness uses={rec['uses']} verdicts={rec['verdicts']} outcomes={len(resolved)} artifact=sha256-ok")
    elif would3:
        missing=[n for n,ok in (("outcome_ids",ids_ok),("counts<=distinct-outcomes",counts_ok),("artifact-hash",artifact_ok)) if not ok]
        ev.append("capped L2 (L3/L4 self-attested, provenance missing: "+", ".join(missing)+")")
    # L4 reliability-proven (quality-first): repeated real success + verdicts.
    # Tokens are a cost guardrail only and never gate L4.
    uses=rec.get("uses",0); succ=rec.get("successes",0)
    if level>=3 and uses>=5 and succ/max(uses,1)>=0.8 and rec.get("verdicts",0)>=2 and rec.get("positive_verdicts",0)>=1 and fit_ok and prov4 and not [c for c in causes.values() if cause_open(c)]:
        level=4; ev.append(f"L4 reliability uses={uses} success={succ}/{uses} verdicts={rec['verdicts']} pos={rec['positive_verdicts']}")
    elif level>=3 and uses>=5 and succ/max(uses,1)>=0.8 and rec.get("verdicts",0)>=2 and rec.get("positive_verdicts",0)>=1 and fit_ok and not prov4:
        ev.append("capped L3 (L4 provenance missing: need >=5 distinct outcomes, >=2 verdicts, >=1 positive, counts backed)")
    return level,ev
def is_skill(d): return (pathlib.Path(d)/"SKILL.md").exists()
def run(paths,fitness,outcomes=None):
    rows=[]; seen=set()
    for p in paths:
        p=pathlib.Path(p)
        dirs=[p] if is_skill(p) else sorted(x for x in p.iterdir() if x.is_dir() and not x.name.startswith('_') and is_skill(x))
        for d in dirs:
            if d.resolve() in seen: continue
            seen.add(d.resolve())
            lvl,ev=score_skill(d,fitness,outcomes); rows.append((d.name,lvl,ev))
    dist={}
    for _,l,_ in rows: dist[l]=dist.get(l,0)+1
    print(f"skills={len(rows)} distribution="+ " ".join(f"L{k}={dist.get(k,0)}" for k in range(-1,5) if dist.get(k)))
    for name,lvl,ev in sorted(rows,key=lambda r:(-r[1],r[0])):
        if lvl>=2: print(f"L{lvl} {name}: {'; '.join(ev)}")
    return rows,dist
def fixture(root,name,body):
    d=pathlib.Path(root)/name; d.mkdir(parents=True)
    (d/"SKILL.md").write_text(f"---\nname: {name}\ndescription: \"test skill\"\n---\n{body}\n"); return d
def selftest():
    with tempfile.TemporaryDirectory() as t:
        cases=[
         (fixture(t,"l0-skill","# x\nDo thing."),0),
         (fixture(t,"l1-skill","## Gap Card\nGap: repeated failure, evidence baseline cost."),1),
         (fixture(t,"l2-skill","## Gap Card\nGap evidence baseline.\n## Arena Verdict\nAblation with vs without, verdict promote."),2),
         (fixture(t,"l3-skill","## Gap Card\nGap evidence baseline.\n## Arena Verdict\nAblation verdict promote."),2),  # self-attested: capped
         (fixture(t,"l4-skill","## Gap Card\nGap evidence baseline. Reliability pass^k repeat-failure tracked.\n## Arena Verdict\nAblation verdict promote."),2),  # self-attested L4 fake: capped
         (fixture(t,"stuffed-skill","gap evidence arena verdict reliability repeat promot"),0),
         (fixture(t,"negated-skill","No gap. No evidence. Arena never run, verdict: none."),0),
         (fixture(t,"l3b-skill","## Gap Card\nGap evidence baseline. Reliability pass^k.\n## Arena Verdict\nAblation verdict promote."),2),  # capped
         (fixture(t,"neg-arena-skill","## Gap Card\nGap evidence baseline.\n## Arena Verdict\nverdict: not promoted, arena never run, no ablation performed"),1),
         (fixture(t,"future-arena-skill","## Gap Card\nGap evidence baseline.\n## Arena\nTODO verdict promote after we eventually run it"),1),
         (fixture(t,"rejected-skill","## Gap Card\nGap evidence baseline.\n## Arena Verdict\nAblation verdict rejected."),2),
         (fixture(t,"rej-promo-skill","## Gap Card\nGap evidence baseline repeated failure cost.\n## Arena Verdict\nAblation run fully, verdict rejected; promotion denied."),2),
         (fixture(t,"unpromoted-skill","## Gap Card\nGap evidence baseline repeated failure cost.\n## Arena Verdict\nAblation run fully today, status: unpromoted for now."),1),
         (fixture(t,"neg-after-skill","## Gap Card\nEvidence: none. Failure: never happened at all here.\n## Arena Verdict\nPromoted: no. Verdict: promote? no, not at all."),0),
         (fixture(t,"future2-skill","## Gap Card\nGap evidence baseline repeated failure cost.\n## Arena Verdict\nArena scheduled, awaiting results, verdict promote anticipated soon."),1),
         (fixture(t,"heading-neg-skill","## Gap Card TODO none\nGap evidence baseline repeated failure cost.\n## Arena Verdict TODO never run\nAblation verdict promoted fully today now."),0),
         (fixture(t,"correction-skill","## Gap Card\nGap evidence baseline repeated failure cost.\n## Arena Verdict\nAblation verdict promoted.\n## Arena Verdict\nCORRECTION verdict rejected, arena never run at all."),1),
         (fixture(t,"stuffed2-skill","## Gap Card\nevidence\n## Arena Verdict\npromoted"),0),
         (fixture(t,"template-skill","## Gap Card\nEXAMPLE TEMPLATE fill in evidence baseline failure cost repeated.\n## Arena Verdict\nEXAMPLE verdict promoted ablation run fully today."),0),
        ]
        fit={"l3-skill":{"uses":2,"successes":2,"failures":0,"verdicts":1,"positive_verdicts":1},"l4-skill":{"uses":6,"successes":6,"failures":0,"verdicts":2,"positive_verdicts":2},"l3b-skill":{"uses":6,"successes":3,"failures":3,"verdicts":2,"positive_verdicts":1},"neg-arena-skill":{"uses":6,"successes":6,"failures":0,"verdicts":2,"positive_verdicts":2},"future-arena-skill":{"uses":6,"successes":6,"failures":0,"verdicts":2,"positive_verdicts":2},"rejected-skill":{"uses":6,"successes":6,"failures":0,"verdicts":2,"positive_verdicts":2},"rej-promo-skill":{"uses":6,"successes":6,"failures":0,"verdicts":2,"positive_verdicts":2},"correction-skill":{"uses":6,"successes":6,"failures":0,"verdicts":2,"positive_verdicts":2},"l4-skill-badfit":{"uses":5,"successes":100,"verdicts":2,"positive_verdicts":99}}
        for d,want in cases:
            got,ev=score_skill(d,fit); assert got==want,(d,got,want,ev)
        badfit=fixture(t,"l4-skill-badfit","## Gap Card\nGap evidence baseline repeated failure cost.\n## Arena Verdict\nAblation verdict promoted after full run.")
        assert score_skill(badfit,fit)[0]==2,score_skill(badfit,fit)
        assert score_skill(cases[0][0],{"l0-skill":{"failure_causes":"anything"}})[0]==0
        bad=fixture(t,"bad-skill","x"); (bad/"SKILL.md").write_text("no fm")
        assert score_skill(bad,{})[0]==-1
        # Provenance: distinct backed outcomes + bound hashed artifact keeps
        # L4; duplication / invented counts / empty-or-sibling artifact cap L2.
        prov=fixture(t,"prov-skill","## Gap Card\nGap evidence baseline repeated failure cost.\n## Arena Verdict\nAblation verdict promoted after full run.")
        (prov/"arena.txt").write_text("Arena ablation verdict promoted for prov-skill: with-skill beat without-skill held-out.\n")
        h=hashlib.sha256((prov/"arena.txt").read_bytes()).hexdigest()
        with open(prov/"SKILL.md","a") as fh: fh.write(f"artifact: arena.txt sha256:{h}\n")
        oids=[f"o{i}" for i in range(6)]
        pfit={"prov-skill":{"uses":6,"successes":6,"failures":0,"verdicts":2,"positive_verdicts":2,"outcome_ids":oids}}
        outs={i:{"id":i,"skill":"prov-skill","outcome":"success","dedup_key":f"k-{i}",
                 "verdict":"positive" if n<2 else "none"} for n,i in enumerate(oids)}
        assert score_skill(prov,pfit,outs)[0]==4,score_skill(prov,pfit,outs)
        assert score_skill(prov,pfit,{})[0]==2  # unresolvable ids
        assert score_skill(prov,pfit,dict(outs,o0=dict(outs["o0"],skill="other")))[0]==2
        # Pentest forgery: one outcome duplicated x6 + invented counts.
        dup={"prov-skill":dict(pfit["prov-skill"],outcome_ids=["o0"]*6)}
        assert score_skill(prov,dup,outs)[0]==2,score_skill(prov,dup,outs)
        # Same event under six ids (shared dedup_key) is one distinct outcome.
        same={i:dict(o,dedup_key="one-event") for i,o in outs.items()}
        assert score_skill(prov,pfit,same)[0]==2,score_skill(prov,pfit,same)
        # Invented counts above distinct backing records, each dimension.
        big={"prov-skill":dict(pfit["prov-skill"],uses=100,successes=100)}
        assert score_skill(prov,big,outs)[0]==2  # uses/successes > 6 outcomes
        mixed={i:dict(o,outcome="success" if n<2 else "failure",
                      verdict="positive" if n<2 else "negative") for n,(i,o) in enumerate(outs.items())}
        assert score_skill(prov,pfit,mixed)[0]==2  # successes=6 backed by only 2
        vbig={"prov-skill":dict(pfit["prov-skill"],verdicts=6,positive_verdicts=6)}
        assert score_skill(prov,vbig,outs)[0]==2  # verdicts backed by only 2
        contra=dict(outs,o0=dict(outs["o0"],verdict="negative"))
        assert score_skill(prov,pfit,contra)[0]==2  # success+negative contradiction
        # Empty sibling artifact (known empty hash) + duplicated outcome.
        empty=pathlib.Path(t)/"empty.txt"; empty.write_bytes(b"")
        forge=fixture(t,"forge-skill","## Gap Card\nGap evidence baseline repeated failure cost.\n## Arena Verdict\nAblation verdict promoted after full run.\n"
                      f"artifact: ../empty.txt sha256:{hashlib.sha256(b'').hexdigest()}")
        ffit={"forge-skill":dict(pfit["prov-skill"],outcome_ids=["f0"]*6)}
        fouts={"f0":{"id":"f0","skill":"forge-skill","outcome":"success","verdict":"positive"}}
        assert score_skill(forge,ffit,fouts)[0]==2,score_skill(forge,ffit,fouts)
        # Artifact root/content: sibling with bound content, empty inside, and
        # generic inside naming no skill all fail even with legit outcomes.
        for name,rel,content in (("sib-skill","../sib.txt",b"Arena ablation verdict promoted for sib-skill held-out run.\n"),
                                 ("empty-skill","arena.txt",b""),
                                 ("generic-skill","arena.txt",b"arena verdict promoted ablation run fully today now\n")):
            dd=fixture(t,name,"## Gap Card\nGap evidence baseline repeated failure cost.\n## Arena Verdict\nAblation verdict promoted after full run.\n"
                       f"artifact: {rel} sha256:{hashlib.sha256(content).hexdigest()}")
            (pathlib.Path(t)/"sib.txt" if rel.startswith("..") else dd/rel).write_bytes(content)
            dfit={name:dict(pfit["prov-skill"])}
            douts={i:dict(o,skill=name) for i,o in outs.items()}
            assert score_skill(dd,dfit,douts)[0]==2,(name,score_skill(dd,dfit,douts))
        (prov/"arena.txt").write_text("tampered arena verdict for prov-skill, changed after citation.\n")
        assert score_skill(prov,pfit,outs)[0]==2  # hash mismatch
        lvl,ev=score_skill(cases[4][0],fit)  # l4-skill fake carries the label
        assert lvl==2 and any("capped L2" in e for e in ev),ev
    print("conformance selftest PASS (L0-L2 + provenance L4 + self-attested capped + stuffing/negation rejected)")
if __name__=="__main__":
    a=sys.argv[1:]
    if "--selftest" in a: selftest(); raise SystemExit
    fit_path=FIT_DEFAULT; paths=[]; i=0
    while i<len(a):
        if a[i]=="--fitness" and i+1<len(a): fit_path=pathlib.Path(a[i+1]); i+=2
        elif a[i].startswith("--"): i+=1
        else: paths.append(a[i]); i+=1
    if not fit_path.exists(): print(f"WARNING fitness file missing: {fit_path} (levels capped)",file=sys.stderr)
    fit=json.loads(fit_path.read_text()) if fit_path.exists() else {}
    outcomes={}; poisoned=set()  # a duplicated outcome id is ambiguous: drop it
    out_path=fit_path.parent/"outcomes.jsonl"
    if out_path.exists():
        for line in out_path.read_text(errors="ignore").splitlines():
            try:
                rec=json.loads(line)
            except ValueError:
                continue
            if isinstance(rec,dict) and isinstance(rec.get("id"),str) and rec["id"]:
                if rec["id"] in outcomes or rec["id"] in poisoned:
                    outcomes.pop(rec["id"],None); poisoned.add(rec["id"])
                else:
                    outcomes[rec["id"]]=rec
    else:
        print(f"WARNING outcomes file missing: {out_path} (levels capped at L2)",file=sys.stderr)
    paths=paths or [str(pathlib.Path.home()/"workspace/custom-skills")]
    run(paths,fit,outcomes)
