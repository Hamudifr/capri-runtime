#!/usr/bin/env python3
"""Pure merge verdict over pre-fetched evidence. No I/O, no 429 scanning
(structured status is executor's job; '429' in SHA is not a rate limit)."""
import copy
NON_WAIVABLE={"secret","conflicting","checks_stale_head","pr_closed","checks_failed"}
def verdict(ev):
    if not isinstance(ev,dict): return {"verdict":"skip","blockers":[{"gate":"G10","code":"evidence_missing"}]}
    ev=copy.deepcopy(ev); blockers=[]; warnings=[]
    pr=ev.get("pr") or {}; main=ev.get("main") or {}
    waivers=[w for w in ev.get("waivers") or [] if isinstance(w,dict) and w.get("authorized_by")]
    waived={w.get("gate") for w in waivers}
    def block(gate,code):
        if code in NON_WAIVABLE or gate not in waived:
            blockers.append({"gate":gate,"code":code})
    if pr.get("state")!="open": block("G4","pr_closed")
    scan=ev.get("diff_scan") or {}
    if not scan.get("scanned"): block("G1","unscanned")
    for f in scan.get("findings") or []:
        block("G1", f.get("kind","finding"))
    req=ev.get("required_checks")
    if req is None: block("G2","evidence_missing")
    else:
        checks={c.get("name"):c for c in ev.get("checks") or []}
        for name in req:
            c=checks.get(name)
            if not c: block("G2","checks_missing")
            elif c.get("head_sha")!=pr.get("head_sha"): block("G2","checks_stale_head")
            elif c.get("status")!="completed": block("G2","checks_pending")
            elif c.get("conclusion")!="success": block("G2","checks_failed")
    m=pr.get("mergeable")
    if m=="conflicting": block("G3","conflicting")
    elif m!="clean": block("G3","evidence_missing")
    if pr.get("base_sha") and main.get("sha") and pr["base_sha"]!=main["sha"]:
        block("G3","behind_main")
    if any(p.startswith(".github/workflows/") for p in ev.get("changed_files") or []):
        warnings.append({"code":"workflow_files_touched","detail":"App 403 risk; record exact fix, never weaken CI"})
    if any(p.endswith(".py") for p in ev.get("changed_files") or []) and ev.get("repo")=="Capri":
        block("G1","py_in_capri")
    order={"G1":1,"G2":2,"G3":3,"G4":4,"G10":10}
    blockers.sort(key=lambda b:order.get(b["gate"],9))
    applied=[w for w in waivers if w.get("gate") in waived and not any(b["gate"]==w.get("gate") for b in blockers)]
    if blockers: v="skip"
    elif applied: v="merge_with_waivers"
    else: v="merge"
    return {"verdict":v,"blockers":blockers,"warnings":warnings,
      "pre_actions":["mark_ready"] if pr.get("is_draft") and v!="skip" else [],
      "merge":{"method":"squash","expected_head_sha":pr.get("head_sha")} if v!="skip" else None,
      "waivers_applied":applied if v!="skip" else []}
def verify_merge(before,after,evidence_complete=False):
    ok=bool(after.get("pr_state")=="merged" and after.get("main_sha")
        and after["main_sha"]!=before.get("main_sha")
        and (not after.get("merged_sha") or after["merged_sha"]==after["main_sha"]))
    return {"verified":ok,"issue_close_allowed":bool(ok and evidence_complete)}
def _base():
    return {"repo":"Capri","pr":{"number":1,"state":"open","is_draft":False,"head_sha":"abc429def","base_sha":"m1","mergeable":"clean"},
     "main":{"sha":"m1"},"required_checks":["CodeQL"],
     "checks":[{"name":"CodeQL","status":"completed","conclusion":"success","head_sha":"abc429def"}],
     "diff_scan":{"scanned":True,"findings":[]},"changed_files":["docs/x.md"],"waivers":[]}
if __name__=="__main__":
    cases=[]
    b=_base(); cases.append((verdict(b)["verdict"],"merge"))  # 429 in SHA ok
    b=_base(); b["pr"]["is_draft"]=True; r=verdict(b); cases.append(((r["verdict"],r["pre_actions"]),("merge",["mark_ready"])))
    b=_base(); b["checks"][0]["head_sha"]="old"; cases.append((verdict(b)["blockers"][0]["code"],"checks_stale_head"))
    b=_base(); b["diff_scan"]["findings"]=[{"kind":"secret"}]; b["waivers"]=[{"gate":"G1","authorized_by":"Operator"}]
    cases.append((verdict(b)["verdict"],"skip"))  # secret non-waivable
    b=_base(); b["diff_scan"]["findings"]=[{"kind":"eval"}]; b["waivers"]=[{"gate":"G1","authorized_by":"Operator"}]
    cases.append((verdict(b)["verdict"],"merge_with_waivers"))
    b=_base(); b["diff_scan"]["findings"]=[{"kind":"eval"}]; b["waivers"]=[{"gate":"G1"}]
    cases.append((verdict(b)["verdict"],"skip"))  # waiver no authorizer
    b=_base(); b["pr"]["mergeable"]="unknown"; cases.append((verdict(b)["verdict"],"skip"))
    b=_base(); b["changed_files"]=["x.py"]; cases.append((verdict(b)["blockers"][0]["code"],"py_in_capri"))
    cases.append((verdict({})["verdict"],"skip"))
    cases.append((verify_merge({"main_sha":"a"},{"pr_state":"merged","main_sha":"b","merged_sha":"b"},True),
                  {"verified":True,"issue_close_allowed":True}))
    cases.append((verify_merge({"main_sha":"a"},{"pr_state":"merged","main_sha":"a"},True)["verified"],False))
    ok=sum(a==e for a,e in cases); print(f"merge_gate {ok}/{len(cases)}"); assert ok==len(cases)
