#!/usr/bin/env python3
"""Frontmatter-only skill check: name=dir (kebab), description present, catalog sync. No YAML/JSON mirror."""
import re, sys
from pathlib import Path
base = Path(__file__).resolve().parents[2]
issues = []
names = sorted(d.name for d in base.iterdir() if d.is_dir() and not d.name.startswith((".", "_")) and (d / "SKILL.md").is_file())
for d in names:
    body = (base / d / "SKILL.md").read_text(encoding="utf-8")
    fm = re.match(r"^---\n(.*?)\n---\n", body, re.S)
    if not fm:
        issues.append(f"{d}: missing frontmatter"); continue
    nm = re.search(r"^name:\s*(\S+)", fm.group(1), re.M)
    if not nm or nm.group(1) != d: issues.append(f"{d}: frontmatter name != dir")
    if not re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", d): issues.append(f"{d}: name not kebab-case")
    if not re.search(r"^description:\s*\S", fm.group(1), re.M): issues.append(f"{d}: missing description")
cat = (base / "CATALOG.md").read_text(encoding="utf-8") if (base / "CATALOG.md").exists() else ""
for d in names:
    if f"({d}/SKILL.md)" not in cat: issues.append(f"{d}: missing from CATALOG.md (run build_catalog.py)")
print(f"{len(names)} skills, {len(issues)} issues")
for i in issues: print("-", i)
sys.exit(1 if issues else 0)
