#!/usr/bin/env python3
"""Lean browser-relay state for engine-vs-bot games (built 2026-12-20).

Why: relaying the full SAN+UCI list through chat every move re-carries the
whole conversation context each turn (~189k tokens by move 81 vs Lichess
Level 8). With this, the browser reports ONLY the opponent's last UCI move,
state lives in games/relay-state.json, and the reply is one UCI move.

Fair-play gate (same as capri_chess.py): engine moves only vs bots/computers,
disclosed bot APIs, post-game analysis, or agreed private off-platform games.
Never vs humans on Chess.com/Lichess, rated or casual.

Usage:
  relay.py new [white|black] [label]   start a game (default white)
  relay.py move                        compute our move (e.g. move 1 as White)
  relay.py opp <uci>                   record opponent move, reply with ours
  relay.py status                      ply, side to move, last moves
  relay.py finish <result>             archive state to games/<label>-relay.json

Env: CAPRI_MOVE_MS (default 3000), CAPRI_PONDER_MS (default 3000, 0 = off).
Output is one compact line: <uci> <source> score=<..> ply=<n>
"""
import json, os, sys
from pathlib import Path
import capri_chess as c
from predict import predict

STATE = Path(__file__).with_name("games") / "relay-state.json"
MOVE_MS = int(os.environ.get("CAPRI_MOVE_MS", "3000"))
PONDER_MS = int(os.environ.get("CAPRI_PONDER_MS", "3000"))


def load():
    return json.loads(STATE.read_text())


def save(s):
    STATE.parent.mkdir(exist_ok=True)
    STATE.write_text(json.dumps(s))


def our_move(s):
    moves = s["moves"]
    hit = s.get("ponder", {}).get(moves[-1]) if moves else None
    if hit:
        mv, src, score = hit["reply"], "ponder", hit.get("score")
    else:
        b = c.book_move(moves)
        if b:
            mv, src, score = b, "book", c.opening_name(moves) or ""
        else:
            e = c.Engine()
            r = e.best_move(moves=moves, movetime_ms=MOVE_MS)
            e.close()
            mv, src, score = r["bestmove"], "engine", r.get("score")
    if not mv:
        print("none terminal ply=%d" % len(moves)); return s
    s["moves"].append(mv)
    s["ponder"] = {}
    if PONDER_MS:
        s["ponder"] = {k: {"reply": v[0], "score": str(v[1])}
                       for k, v in predict(s["moves"], top_n=3,
                                           reply_ms=PONDER_MS).items()}
    save(s)
    print("%s %s score=%s ply=%d" % (mv, src, score, len(s["moves"])))
    return s


def main(argv):
    cmd = argv[1] if len(argv) > 1 else "status"
    if cmd == "new":
        color = argv[2] if len(argv) > 2 else "white"
        label = argv[3] if len(argv) > 3 else "relay-game"
        save({"color": color, "label": label, "moves": [], "ponder": {}})
        print("new %s %s" % (color, label))
    elif cmd == "move":
        our_move(load())
    elif cmd == "opp":
        s, uci = load(), argv[2].strip().lower()
        e = c.Engine()
        legal = e.legal_moves(moves=s["moves"])
        e.close()
        if uci not in legal:
            # Browser misread or state drift: fail loud, change nothing.
            print("ILLEGAL %s ply=%d legal=%s" % (uci, len(s["moves"]), ",".join(legal)))
            return 1
        s["moves"].append(uci)
        save(s)
        our_move(s)
    elif cmd == "finish":
        s = load()
        s["result"] = argv[2] if len(argv) > 2 else "?"
        out = STATE.with_name(s["label"] + "-relay.json")
        out.write_text(json.dumps(s))
        print("archived %s moves=%d result=%s" % (out.name, len(s["moves"]), s["result"]))
    else:  # status
        s = load()
        print("%s %s ply=%d last=%s ponder=%s" % (
            s["label"], s["color"], len(s["moves"]),
            " ".join(s["moves"][-4:]), ",".join(s.get("ponder", {}))))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
