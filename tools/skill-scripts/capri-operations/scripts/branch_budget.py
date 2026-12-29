#!/usr/bin/env python3
"""Branch-budget gate: count remote heads, warn >20 (arena lesson). Usage: branch_budget.py [repo_url]"""
import subprocess,sys
url=sys.argv[1] if len(sys.argv)>1 else "https://github.com/Hamudifr/Capri.git"
out=subprocess.run(["git","ls-remote","--heads",url],capture_output=True,text=True,timeout=60)
if out.returncode: print("ERROR",out.stderr.strip()[:200]); sys.exit(2)
heads=[l.split("refs/heads/")[-1] for l in out.stdout.splitlines() if "refs/heads/" in l]
print(f"heads={len(heads)} {heads}")
print("PASS" if len(heads)<=20 else "FAIL >20: classify-and-delete audit, manifest into main first")
sys.exit(0 if len(heads)<=20 else 1)
