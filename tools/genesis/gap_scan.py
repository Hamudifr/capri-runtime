#!/usr/bin/env python3
"""Genesis v2 gap scan: fitness zeros + stale + health + failure logs -> ranked candidate Gap Cards.
Deterministic, outside knowledge. Usage: gap_scan.py [--self-test] [--top N]
Exit 0 always (report), 1 only on self-test fail."""
import json, pathlib, re, sys
WS = pathlib.Path.home() / "workspace"
def scan(fitness, skills, stale_lines, fail_lines):
    cards = []
    zero = [s for s in skills if fitness.get(s, {}).get("uses", 0) == 0]
    if zero: cards.append((min(40, len(zero)//2), "fitness-zero", f"{len(zero)}/{len(skills)} skills zero real use; top: {', '.join(zero[:8])}"))
    unverdicted = [s for s, v in fitness.items() if s in skills and v.get("uses",0)>=3 and v.get("verdicts",0)==0]
    if unverdicted: cards.append((30, "unverdicted-deep", f"{len(unverdicted)} skills >=3 uses 0 verdicts (self-graded): {', '.join(sorted(unverdicted)[:8])}"))
    failing = [s for s, v in fitness.items() if s in skills and v.get("failures",0) > v.get("successes",0)]
    if failing: cards.append((35, "net-failing", f"net-failing skills: {', '.join(sorted(failing))}"))
    for ln in stale_lines[:5]: cards.append((25, "stale-surface", ln[:160]))
    for ln in fail_lines[:5]: cards.append((28, "health-fail", ln[:160]))
    return sorted(cards, reverse=True)
def main():
    if "--self-test" in sys.argv:
        c = scan({"a":{"uses":5,"verdicts":0,"successes":5,"failures":0},"b":{"uses":0},"c":{"uses":2,"successes":0,"failures":2}}, ["a","b","c"], ["stale x"], ["FAIL y"])
        kinds = {k for _,k,_ in c}
        ok = {"fitness-zero","unverdicted-deep","net-failing","stale-surface","health-fail"} <= kinds
        print("self-test", "PASS" if ok else f"FAIL {kinds}"); return 0 if ok else 1
    fit = json.loads((WS/"tools/skill-data/capri-evolution/fitness.json").read_text())
    skills = sorted(p.name for p in (WS/"custom-skills").iterdir() if p.is_dir() and not p.name.startswith((".","_")) and (p/"SKILL.md").exists())
    stale, fails = [], []
    import subprocess
    r = subprocess.run([sys.executable, str(WS/"tools/skill-checks/capri-fetch-core/stale_surface_check.py")], capture_output=True, text=True)
    if r.returncode: stale = [l for l in (r.stdout+r.stderr).splitlines() if "FAIL" in l or "stale" in l.lower()]
    cards = scan(fit, skills, stale, fails)
    top = int(sys.argv[sys.argv.index("--top")+1]) if "--top" in sys.argv else 10
    print(f"# Candidate Gap Cards (auto-scan, {len(skills)} skills)")
    for score, kind, desc in cards[:top]: print(f"- [{score}] {kind}: {desc}")
    if not cards: print("- none: no evidence-backed gap above threshold")
    return 0
if __name__ == "__main__": sys.exit(main())
