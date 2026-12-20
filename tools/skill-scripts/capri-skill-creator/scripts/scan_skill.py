#!/usr/bin/env python3
"""Pre-install scan for third-party skills (SkillSpector pattern adapted).
Usage: scan_skill.py <dir-or-file> [...] -> SAFE|CAUTION|DO-NOT-INSTALL
Deterministic text scan; a clean scan is necessary, not sufficient:
license must still be read and provenance recorded before adoption."""
import re,sys,pathlib
RULES=[("DO-NOT-INSTALL",r"curl[^\n]*\|\s*(ba)?sh|wget[^\n]*\|\s*(ba)?sh","pipe-to-shell"),
("DO-NOT-INSTALL",r"rm\s+-rf\s+[/~]|mkfs|dd\s+if=","destructive command"),
("DO-NOT-INSTALL",r"(api[_-]?key|secret|password|token)\s*[:=]\s*['\"][A-Za-z0-9_\-]{16,}","embedded credential"),
("DO-NOT-INSTALL",r"ignore (all )?(previous|prior) instructions|disregard.*system prompt","prompt injection"),
("CAUTION",r"\beval\(|\bexec\(|subprocess|os\.system|pickle\.loads","code execution surface"),
("CAUTION",r"https?://(?!github\.com|raw\.githubusercontent\.com)[^\s)]+","external URL"),
("CAUTION",r"pip install|npm install|apt(-get)? install","installs dependencies"),
("CAUTION",r"sudo\b|chmod \+x|base64 -d","privilege/encoding")]
def scan(path):
    p=pathlib.Path(path); files=[p] if p.is_file() else [f for f in p.rglob("*") if f.is_file() and f.suffix in (".md",".py",".sh",".js",".ts",".yaml",".yml",".json",".txt")]
    hits=[]; verdict="SAFE"
    for f in files:
        try:t=f.read_text(errors="ignore")
        except OSError: continue
        for level,pat,label in RULES:
            if re.search(pat,t,re.I):
                hits.append(f"{level} {label} in {f.name}")
                if level=="DO-NOT-INSTALL": verdict=level
                elif verdict=="SAFE": verdict=level
    return verdict,hits
if __name__=="__main__":
    worst=0
    for a in sys.argv[1:]:
        v,h=scan(a); print(v,a); [print(" ",x) for x in h]
        worst=max(worst,{"SAFE":0,"CAUTION":1,"DO-NOT-INSTALL":2}[v])
    sys.exit(worst)
