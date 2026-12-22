#!/usr/bin/env python3
"""Persistent-mode checkpoint/resume + self-critique for chat/subagent runs.
Usage: checkpoint.py write <file> --goal G --budget N --used N --steps N \
         --done a,b --missing c --next "..." [--defect "..."]...
       checkpoint.py resume <file> --goal G   # refuses if goal changed
       checkpoint.py --self-test
Write refuses to clobber an existing checkpoint for a different goal (or an
unreadable one) unless --force; rewriting the same goal is idempotent.
Atomic write (tmp+fsync+rename). Resume prints state + critique verdict:
>=80% budget with evidence missing = NARROW-OR-STOP; same defect twice = STOP."""
import hashlib, json, os, pathlib, sys, tempfile

def fingerprint(goal): return hashlib.sha256(goal.strip().encode()).hexdigest()[:12]

def write(path, goal, budget, used, steps, done, missing, nxt, defects=(), force=False):
    if budget <= 0 or used < 0 or steps < 0: raise ValueError("budget>0, used/steps>=0")
    if not goal.strip() or not nxt.strip(): raise ValueError("goal and --next required")
    done, missing = list(dict.fromkeys(done)), list(dict.fromkeys(missing))
    if set(done) & set(missing):
        raise ValueError(f"evidence both done and missing: {sorted(set(done) & set(missing))}")
    state = {"fingerprint": fingerprint(goal), "goal": goal.strip(),
             "budget_tokens": budget, "used_tokens": used, "steps": steps,
             "evidence_done": done, "evidence_missing": missing,
             "next_step": nxt.strip(), "defects": list(defects)}
    p = pathlib.Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists() and not force:  # never silently destroy another run's state
        try: old = json.loads(p.read_text())
        except (ValueError, OSError): raise ValueError(
            f"refused: {path} exists but is unreadable; use --force to replace it")
        if not isinstance(old, dict) or old.get("fingerprint") != state["fingerprint"]:
            raise ValueError(f"refused: {path} holds checkpoint for "
                             f"'{old.get('goal') if isinstance(old, dict) else '?'}'; use --force to replace it")
    fd, tmp = tempfile.mkstemp(dir=p.parent, suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        json.dump(state, f, indent=1); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, p)
    return state

def critique(s):
    dup = [d for d in set(s["defects"]) if s["defects"].count(d) >= 2]
    if dup: return f"STOP defect-trading x2: {dup[0]} — report, do not iterate again"
    if s["used_tokens"] >= 0.8 * s["budget_tokens"] and s["evidence_missing"]:
        return (f"NARROW-OR-STOP {s['used_tokens']}/{s['budget_tokens']} tokens, "
                f"still missing {s['evidence_missing']}")
    if not s["evidence_missing"]: return "COMPLETE-CHECK all evidence present; verify, then close"
    return "CONTINUE within budget, evidence outstanding"

KEYS = {"fingerprint": str, "goal": str, "budget_tokens": int, "used_tokens": int,
        "steps": int, "evidence_done": list, "evidence_missing": list,
        "next_step": str, "defects": list}

def resume(path, goal):
    s = json.loads(pathlib.Path(path).read_text())
    if not isinstance(s, dict) or any(not isinstance(s.get(k), t) or isinstance(s.get(k), bool)
                                      for k, t in KEYS.items()):
        raise ValueError(f"refused: {path} is not a valid checkpoint (bad/missing fields)")
    if s["fingerprint"] != fingerprint(s["goal"]):
        raise ValueError(f"refused: {path} fingerprint does not match its goal (tampered/corrupt)")
    if s["fingerprint"] != fingerprint(goal):
        raise ValueError(f"refused: checkpoint is for '{s['goal']}', not this goal")
    return s, critique(s)

def opt(a, name, default=""):
    if name not in a: return default
    i = a.index(name)
    if i + 1 >= len(a): raise ValueError(f"{name} requires a value")
    return a[i + 1]

def main():
    a = sys.argv[1:]
    if "--self-test" in a:
        with tempfile.TemporaryDirectory() as d:
            f = f"{d}/ck.json"
            write(f, "ship thing", 1000, 850, 9, ["tests-pass"], ["pr-merged"],
                  "merge PR", ["flaky CI", "flaky CI"])
            s, v = resume(f, "ship thing")
            ok = v.startswith("STOP defect") and s["steps"] == 9
            write(f, "ship thing", 1000, 850, 9, [], ["pr-merged"], "merge PR")
            ok = ok and resume(f, "ship thing")[1].startswith("NARROW-OR-STOP")
            write(f, "ship thing", 1000, 100, 2, ["tests-pass", "pr-merged"], [], "close")
            ok = ok and resume(f, "ship thing")[1].startswith("COMPLETE-CHECK")
            try: resume(f, "different goal"); ok = False
            except ValueError: pass
            before = pathlib.Path(f).read_bytes()  # idempotent rewrite, same bytes
            write(f, "ship thing", 1000, 100, 2, ["tests-pass", "pr-merged"], [], "close")
            ok = ok and pathlib.Path(f).read_bytes() == before
            for bad in (lambda: write(f, "other goal", 1000, 0, 0, [], ["x"], "y"),
                        lambda: write(f, "ship thing", 1000, 0, 0, ["a"], ["a"], "y"),
                        lambda: opt(["--goal"], "--goal")):
                try: bad(); ok = False
                except ValueError: pass
            ok = ok and pathlib.Path(f).read_bytes() == before  # refused writes untouched
            write(f, "other goal", 1000, 0, 0, [], ["x"], "y", force=True)
            ok = ok and resume(f, "other goal")[0]["goal"] == "other goal"
            print("self-test", "PASS" if ok else "FAIL"); return 0 if ok else 1
    if a[:1] in (["write"], ["resume"]) and (len(a) < 2 or a[1].startswith("--")):
        print(__doc__); return 2
    if a[:1] == ["write"]:
        if a[-1:] == ["--defect"]: raise ValueError("--defect requires a value")
        defects = [a[i + 1] for i, x in enumerate(a) if x == "--defect"]
        s = write(a[1], opt(a, "--goal"), int(opt(a, "--budget", "0")),
                  int(opt(a, "--used", "0")), int(opt(a, "--steps", "0")),
                  [x for x in opt(a, "--done").split(",") if x],
                  [x for x in opt(a, "--missing").split(",") if x],
                  opt(a, "--next"), defects, force="--force" in a)
        print("checkpointed", s["fingerprint"], "|", critique(s)); return 0
    if a[:1] == ["resume"]:
        s, v = resume(a[1], opt(a, "--goal"))
        print(json.dumps(s, indent=1)); print("critique:", v); return 0
    print(__doc__); return 2

if __name__ == "__main__":
    try: sys.exit(main())
    except (ValueError, FileNotFoundError, KeyError) as e:
        print("ERROR", e); sys.exit(1)
