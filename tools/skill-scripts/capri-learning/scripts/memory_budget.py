#!/usr/bin/env python3
"""Hot-memory budget: MEMORY.md <22000 chars. Exit 1 on fail."""
import os,sys
p=os.path.expanduser("~/MEMORY.md"); n=len(open(p,encoding="utf-8").read())
print(f"MEMORY.md chars={n} budget=22000 {'PASS' if n<22000 else 'FAIL demote verbatim to warm'}")
sys.exit(0 if n<22000 else 1)
