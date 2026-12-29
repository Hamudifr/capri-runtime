#!/usr/bin/env python3
import pathlib,sys
root=pathlib.Path.home()/"workspace"
capri=(root/"CAPRI.md").read_text(); fetch=(root/"FETCH-CORE.md").read_text()
skills=len([p for p in (root/"custom-skills").iterdir() if p.is_dir()])
checks={"95 skills":str(skills) in capri or str(skills) in fetch,"CAPRI pointer":"CAPRI.md" in fetch}
for k,v in checks.items(): print(k,"PASS" if v else "FAIL")
sys.exit(0 if all(checks.values()) else 1)
