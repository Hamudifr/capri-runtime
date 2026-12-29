#!/usr/bin/env python3
"""Regenerate CATALOG.md flat alphabetical from SKILL.md frontmatter. No bundles/registry/YAML mirror."""
import re
from pathlib import Path
base = Path(__file__).resolve().parents[2]
names = sorted(d.name for d in base.iterdir() if d.is_dir() and not d.name.startswith((".", "_")) and (d / "SKILL.md").is_file())
out = ["# Capri Skills Catalog — WARM index, generated", "",
       f"{len(names)} skills, general plain .md. Fetch: CATALOG -> one SKILL.md -> stop. Regenerate: skills/capri-skill-creator/scripts/build_catalog.py.", ""]
for d in names:
    body = (base / d / "SKILL.md").read_text(encoding="utf-8")
    m = re.search(r"^description:\s*\"?(.+?)\"?\s*$", body, re.M)
    desc = m.group(1) if m else ""
    out.append(f"- [{d}]({d}/SKILL.md) — {desc}")
(base / "CATALOG.md").write_text("\n".join(out) + "\n", encoding="utf-8")
print(len(names), "skills catalog regenerated")
