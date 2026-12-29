#!/usr/bin/env python3
"""Diff-scoped mutation check: mutate a temp copy, run test cmd with {file}.
Original never touched. Exit 0 = all killed, 1 = survivors, 2 = usage/baseline fail."""
import argparse, subprocess, sys, tempfile, os
OPS = [(">=", ">"), ("<=", "<"), ("==", "!="), ("!=", "=="),
       ("True", "False"), ("False", "True"), (" and ", " or "), (" or ", " and ")]
def run(cmd, path):
    return subprocess.run(cmd.format(file=path), shell=True,
                          capture_output=True, text=True, timeout=300).returncode
def main():
    a = argparse.ArgumentParser(); a.add_argument("--file", required=True)
    a.add_argument("--test-cmd", required=True); a.add_argument("--max", type=int, default=30)
    x = a.parse_args(); src = open(x.file).read()
    if run(x.test_cmd, x.file) != 0:
        print("BASELINE FAIL: tests not green before mutation"); return 2
    mutants = []
    for old, new in OPS:
        start = 0
        while (i := src.find(old, start)) >= 0 and len(mutants) < x.max:
            mutants.append((f"{old.strip()}->{new.strip()}@{src[:i].count(chr(10))+1}",
                            src[:i] + new + src[i+len(old):])); start = i + len(old)
    killed = survived = 0
    for name, mutated in mutants:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
            f.write(mutated); path = f.name
        try:
            rc = run(x.test_cmd, path)
        finally:
            os.unlink(path)
        if rc != 0: killed += 1; print(f"KILLED   {name}")
        else: survived += 1; print(f"SURVIVED {name}  <- blind spot")
    total = killed + survived
    print(f"mutation score {killed}/{total}" + (f" = {killed/total:.2f}" if total else " (no mutants)"))
    return 1 if survived else 0
if __name__ == "__main__":
    sys.exit(main())
