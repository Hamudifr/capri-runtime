#!/usr/bin/env python3
"""Genesis v3 spawn packet compiler: minimal brief instead of inherited chat.
Usage: packet.py --goal "..." [--files a,b] [--gates "..."] [--budget "1.5M tok/25 turns"] [--out FILE]
       packet.py --self-test
Warns when brief >4000 chars (~1000 est tokens): trim before spawn."""
import pathlib, sys
def compile_packet(goal, files=(), gates="", budget=""):
    if not goal or len(goal.strip()) < 12: raise ValueError("goal required (>=12 chars), one outcome")
    lines = [f"# Spawn packet", f"Goal: {goal.strip()}"]
    if files: lines.append("Files: " + ", ".join(files))
    if gates: lines.append(f"Gates: {gates.strip()}")
    if budget: lines.append(f"Budget: {budget.strip()} — checkpoint with progress note if exceeded; stop only >5.8M with no progress")
    lines.append("Rules: script-first, batch calls, no full-surface reads, trim tool output, compact numbers report.")
    return "\n".join(lines) + "\n"
def size_report(text):
    return {"chars": len(text), "est_tokens": len(text)//4, "warn": len(text) > 4000}
def main():
    a = sys.argv[1:]
    if "--self-test" in a:
        p = compile_packet("Build the thing and prove it with tests", ["a.py"], "health PASS", "1.5M/25")
        r = size_report(p)
        ok = "Goal:" in p and "stop only" in p and r["chars"]==len(p) and not r["warn"] and size_report("x"*4001)["warn"]
        try: compile_packet("x"); ok=False
        except ValueError: pass
        print("self-test", "PASS" if ok else "FAIL", r); return 0 if ok else 1
    def opt(name, default=""): return a[a.index(name)+1] if name in a else default
    try: p = compile_packet(opt("--goal"), [f for f in opt("--files").split(",") if f], opt("--gates"), opt("--budget"))
    except ValueError as e: print(f"REFUSED: {e}"); return 1
    if opt("--out"): pathlib.Path(opt("--out")).write_text(p)
    print(p, end=""); print(size_report(p)); return 0
if __name__=="__main__": sys.exit(main())
