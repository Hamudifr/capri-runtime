#!/usr/bin/env python3
"""Generalized single-defect visual verifier (generalizes the lantern glow-spill gate).

Gate (all must hold):
 1. defect pixels (predicate match OUTSIDE the allowed region) go >0 before -> 0 after
 2. neighbour regression: pixels outside region+margin identical after vs locked base (0, or tolerance)
 3. exported/final artifact re-opened from disk also has 0 defect pixels

Predicate spec: comma list of channel comparisons, e.g. "r>150,g>100,b<110" (channels r,g,b; ops >,<,>=,<=,==).
Region: "x0,y0,x1,y1" inclusive bbox where the defect colour is allowed.

Usage:
  visual_verifier.py --before b.png --after a.png --exported e.png --base base.png \
      --region 196,180,316,340 --predicate 'r>150,g>100,b<110' [--margin 8] [--tolerance 0]
  visual_verifier.py --lantern-fixture OUTDIR   # regression fixture: must reproduce spill 840 -> 0
Exit 0 iff gate_pass.
"""
from __future__ import annotations
import argparse, json, operator, os, sys
from PIL import Image, ImageDraw

OPS = {">": operator.gt, "<": operator.lt, ">=": operator.ge, "<=": operator.le, "==": operator.eq}
CH = {"r": 0, "g": 1, "b": 2}

def parse_predicate(spec: str):
    tests = []
    for part in spec.split(","):
        part = part.strip()
        for op in (">=", "<=", "==", ">", "<"):
            if op in part:
                ch, val = part.split(op)
                tests.append((CH[ch.strip()], OPS[op], int(val)))
                break
        else:
            raise ValueError(f"bad predicate term: {part!r}")
    return lambda px: all(fn(px[i], v) for i, fn, v in tests)

def parse_region(spec: str):
    r = tuple(int(x) for x in spec.split(","))
    if len(r) != 4:
        raise ValueError("region must be x0,y0,x1,y1")
    return r

def in_region(x, y, region, margin=0):
    return region[0] - margin <= x <= region[2] + margin and region[1] - margin <= y <= region[3] + margin

def count_defect(img: Image.Image, region, predicate) -> int:
    img = img.convert("RGB"); px = img.load(); w, h = img.size
    return sum(1 for y in range(h) for x in range(w)
               if not in_region(x, y, region) and predicate(px[x, y]))

def neighbour_diff(after: Image.Image, base: Image.Image, region, margin=8) -> int:
    a, b = after.convert("RGB"), base.convert("RGB")
    if a.size != b.size:
        raise ValueError(f"size mismatch after {a.size} vs base {b.size}")
    pa, pb = a.load(), b.load(); w, h = a.size
    return sum(1 for y in range(h) for x in range(w)
               if not in_region(x, y, region, margin) and pa[x, y] != pb[x, y])

def verify(before, after, region, predicate, base=None, exported=None, margin=8, tolerance=0, defect=""):
    spill_b, spill_a = count_defect(before, region, predicate), count_defect(after, region, predicate)
    diff = neighbour_diff(after, base, region, margin) if base is not None else None
    spill_e = count_defect(exported, region, predicate) if exported is not None else None
    gate = spill_b > 0 and spill_a == 0 and (diff is None or diff <= tolerance) and (spill_e is None or spill_e == 0)
    return {"defect": defect, "region": list(region), "margin": margin,
            "spill_px_before": spill_b, "spill_px_after": spill_a,
            "neighbour_regression_px_outside_region": diff,
            "exported_artifact_spill_px": spill_e, "gate_pass": gate}

# --- Lantern regression fixture (exact geometry/colours of mistake_focus_retest.py) ---
GLASS = (196, 180, 316, 340); GLOW = (255, 190, 60); W = H = 512
def _lantern_base():
    im = Image.new("RGB", (W, H), (18, 20, 38)); d = ImageDraw.Draw(im, "RGBA")
    d.rectangle([0, 400, W, H], fill=(28, 30, 52))
    d.rectangle([246, 90, 266, 180], fill=(90, 70, 50))
    d.rectangle([176, 160, 336, 180], fill=(60, 48, 36))
    d.rectangle(GLASS, fill=(70, 52, 30), outline=(140, 110, 70), width=6)
    d.ellipse([226, 215, 286, 305], fill=(255, 220, 130))
    return im
def lantern_images():
    before = _lantern_base(); d = ImageDraw.Draw(before, "RGBA")
    d.ellipse([116, 120, 396, 400], fill=GLOW + (110,))
    d.ellipse([226, 215, 286, 305], fill=(255, 220, 130)); before = before.convert("RGB")
    after = _lantern_base(); glow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(glow).ellipse([116, 120, 396, 400], fill=GLOW + (110,))
    mask = Image.new("L", (W, H), 0); ImageDraw.Draw(mask).rectangle(GLASS, fill=255)
    after.paste(Image.alpha_composite(after.convert("RGBA"),
        Image.composite(glow, Image.new("RGBA", (W, H), (0, 0, 0, 0)), mask)).convert("RGB"), (0, 0))
    d = ImageDraw.Draw(after); d.rectangle(GLASS, outline=(140, 110, 70), width=6)
    d.ellipse([226, 215, 286, 305], fill=(255, 220, 130))
    return before, after, _lantern_base()

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--before"); ap.add_argument("--after"); ap.add_argument("--exported"); ap.add_argument("--base")
    ap.add_argument("--region"); ap.add_argument("--predicate", default="r>150,g>100,b<110")
    ap.add_argument("--margin", type=int, default=8); ap.add_argument("--tolerance", type=int, default=0)
    ap.add_argument("--defect", default=""); ap.add_argument("--lantern-fixture", metavar="OUTDIR")
    a = ap.parse_args(argv)
    if a.lantern_fixture:
        os.makedirs(a.lantern_fixture, exist_ok=True)
        before, after, base = lantern_images()
        exp_path = os.path.join(a.lantern_fixture, "exported_after.png"); after.save(exp_path)
        before.save(os.path.join(a.lantern_fixture, "before.png")); after.save(os.path.join(a.lantern_fixture, "after.png"))
        res = verify(before, after, GLASS, parse_predicate(a.predicate), base=base,
                     exported=Image.open(exp_path), margin=a.margin,
                     defect="glow spill outside lantern glass (single region, glow layer only)")
        res["expected"] = {"spill_px_before": 840, "spill_px_after": 0}
        res["regression_reproduced"] = res["spill_px_before"] == 840 and res["spill_px_after"] == 0 and res["gate_pass"]
        json.dump(res, open(os.path.join(a.lantern_fixture, "verdict.json"), "w"), indent=1)
        print(json.dumps(res, indent=1)); return 0 if res["regression_reproduced"] else 1
    if not (a.before and a.after and a.region):
        ap.error("--before, --after and --region required (or --lantern-fixture)")
    res = verify(Image.open(a.before), Image.open(a.after), parse_region(a.region), parse_predicate(a.predicate),
                 base=Image.open(a.base) if a.base else None,
                 exported=Image.open(a.exported) if a.exported else None,
                 margin=a.margin, tolerance=a.tolerance, defect=a.defect)
    print(json.dumps(res, indent=1)); return 0 if res["gate_pass"] else 1

if __name__ == "__main__":
    sys.exit(main())
