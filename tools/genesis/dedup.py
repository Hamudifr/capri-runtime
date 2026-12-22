#!/usr/bin/env python3
"""Genesis dedup: exact, reordered-word and near-duplicate line proposals only.
Never edits. Usage: dedup.py [files...] | --selftest

Detection channels (all three were dead before this fix):
- exact normalized duplicates at ANY length with >=3 content words
  (was: lines <=60 chars excluded entirely, so short dupes were invisible);
- same words reordered (was: 4-gram shingles are disjoint under reordering);
- near-duplicates via adaptive shingles + word-set Jaccard, with NO bucket-size
  skip (was: a shingle shared by >20 lines was skipped, so the most-duplicated
  line in the corpus reported 0 pairs). Exact copies collapse to one
  representative first, which is what keeps large buckets cheap."""
import re,sys,pathlib,collections
STOP=set("the a an and or of to in for on with is are was were be by at from as it this that".split())
def norm(t): return [w for w in re.findall(r"[a-z0-9]+",t.lower()) if w not in STOP and len(w)>2]
def shingles(words,n=4):
    n=max(1,min(n,len(words)))
    return {" ".join(words[i:i+n]) for i in range(max(0,len(words)-n+1))}
def _adaptive_shingles(words):
    return shingles(words, 4 if len(words)>=8 else 3 if len(words)>=5 else 2)
def jaccard(a,b): return len(a&b)/len(a|b) if a|b else 0
def lines(path):
    return [(path,i+1,l.strip()) for i,l in enumerate(pathlib.Path(path).read_text(errors="ignore").splitlines())
            if len(l.strip())>25 and not l.strip().startswith(("- sources:","## Verified"))]
def run(files):
    seen_paths=set(); uniq_files=[]
    for f in files:  # same file twice must not pair every line with itself
        r=str(pathlib.Path(f).resolve())
        if r not in seen_paths: seen_paths.add(r); uniq_files.append(f)
    items=[]
    for f in uniq_files: items+=lines(f)
    words=[norm(t) for _,_,t in items]
    pairs=[]; reported=set()
    def add(j,x,y):
        if x==y: return
        if x>y: x,y=y,x
        if (x,y) not in reported: reported.add((x,y)); pairs.append((round(j,2),items[x],items[y]))
    # exact + reordered-word groups, any length (>=3 / >=4 content words)
    exact=collections.defaultdict(list); reordered=collections.defaultdict(list)
    for i,w in enumerate(words):
        if len(w)>=3: exact[tuple(w)].append(i)
        if len(w)>=4: reordered[tuple(sorted(w))].append(i)
    exact_groups=0
    for ids in exact.values():
        if len(ids)>1:
            exact_groups+=1
            for y in ids[1:]: add(1.0,ids[0],y)  # n copies -> n-1 pairs, not n^2
    for ids in reordered.values():
        reps=sorted({exact[tuple(words[i])][0] for i in ids})  # one rep per exact form
        for x in reps:
            for y in reps:
                if x<y: add(1.0,x,y)
    # near-duplicates among exact-unique representatives only
    reps=sorted({ids[0] for ids in exact.values()} | {i for i,w in enumerate(words) if len(w)<3})
    sig={i:_adaptive_shingles(words[i]) for i in reps}
    wset={i:set(words[i]) for i in reps}
    idx=collections.defaultdict(list)
    for i in reps:
        for sh in sig[i]: idx[sh].append(i)
    seen=set()
    for ids in idx.values():  # no size skip: most-shared shingle is the signal, not noise
        for x in ids:
            for y in ids:
                if x<y and (x,y) not in seen:
                    seen.add((x,y))
                    if (x,y) in reported: continue
                    # size-ratio prefilter: J>=0.45 is impossible outside it
                    a,b=len(sig[x]),len(sig[y])
                    if a and b and min(a,b)/max(a,b)<0.45 and min(len(wset[x]),len(wset[y]))/max(len(wset[x]),len(wset[y]))<0.8: continue
                    j=jaccard(sig[x],sig[y])
                    wj=jaccard(wset[x],wset[y])
                    score=max(j if j>=0.45 else 0, wj if wj>=0.8 else 0)  # word channel: partial reorder/edit
                    if score: add(score,x,y)
    pairs.sort(key=lambda p:(-p[0],p[1][0],p[1][1],p[2][0],p[2][1]))
    print(f"lines={len(items)} unique={len(reps)} exact_dup_groups={exact_groups} dup_pairs={len(pairs)}")
    for j,a,b in pairs[:15]: print(f"{j} {a[0].split('/')[-1]}:{a[1]} ~ {b[0].split('/')[-1]}:{b[1]} | {a[2][:90]}")
    return pairs
def selftest():
    import tempfile,os
    a=shingles(norm("Genesis budget packet trim predict delta token first protocol"))
    b=shingles(norm("Genesis budget packet trim predict delta token first protocol v3"))
    assert jaccard(a,b)>0.45
    assert jaccard(a,shingles(norm("chess stockfish lichess maximum bot game")))==0
    def check(ls,expect,label):
        with tempfile.NamedTemporaryFile("w",suffix=".md",delete=False) as f:
            f.write("\n".join(ls)); p=f.name
        try:
            got=len(run([p])); assert got==expect,(label,got,expect)
        finally: os.unlink(p)
    long="Genesis budget packet trim predict delta token first protocol for every agent session today"
    check(["Genesis budget packet trim protocol"]*2,1,"short exact dup (was invisible)")
    check([long]*25,24,"25 copies (was 0: bucket>20 skip)")
    check(["alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima",
           "lima kilo juliet india hotel golf foxtrot echo delta charlie bravo alpha"],1,"reordered (was 0)")
    check([long,long.replace("today","tomorrow")],1,"near dup word swap")
    check([long,"chess stockfish lichess maximum strength bot game relay latency budget"],0,"unrelated")
    print("dedup selftest PASS")
if __name__=="__main__":
    a=sys.argv[1:]
    if "--selftest" in a: selftest(); raise SystemExit
    home=pathlib.Path.home()
    run(a or [str(home/"MEMORY.md"),str(home/"memory/2026-12-21.md")]+[str(p) for p in sorted((home/"memory/people").glob("*.md"))])
