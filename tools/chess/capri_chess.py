#!/usr/bin/env python3
"""Capri chess system: Stockfish (separate GPL subprocess) via hand-rolled UCI.

Fair-play gate: engine moves only vs bots/computers, disclosed bot APIs,
post-game analysis, or private off-platform games where all parties agree.
Never vs humans on Chess.com/Lichess, rated or casual.
"""
import argparse, json, math, re, statistics, subprocess, sys, time
from pathlib import Path

ENGINE = Path(__file__).with_name("stockfish")

class Engine:
    def __init__(self, threads=2, hash_mb=192, elo=None):
        self.p = subprocess.Popen([str(ENGINE)], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, text=True, bufsize=1)
        self.name = self._handshake()
        self.send(f"setoption name Threads value {threads}")
        self.send(f"setoption name Hash value {hash_mb}")
        if elo:
            self.send("setoption name UCI_LimitStrength value true")
            self.send(f"setoption name UCI_Elo value {elo}")
        syzygy = Path(__file__).with_name("syzygy")
        if syzygy.is_dir() and any(syzygy.glob("*.rtbw")):
            self.send(f"setoption name SyzygyPath value {syzygy}")
        self.send("isready"); self._until("readyok")

    def _handshake(self):
        self.send("uci"); name = "unknown"
        for line in self.p.stdout:
            if line.startswith("id name"): name = line[8:].strip()
            if line.strip() == "uciok": break
        return name

    def send(self, cmd): self.p.stdin.write(cmd + "\n"); self.p.stdin.flush()

    def _until(self, token):
        lines = []
        for line in self.p.stdout:
            lines.append(line.rstrip())
            if line.strip() == token: break
        return lines

    def position(self, moves=None, fen=None):
        if fen: self.send(f"position fen {fen}" + (f" moves {' '.join(moves)}" if moves else ""))
        else: self.send("position startpos" + (f" moves {' '.join(moves)}" if moves else ""))

    def fen_and_checkers(self, moves=None, fen=None):
        self.position(moves, fen); self.send("d")
        out_fen, checkers = None, ""
        for line in self.p.stdout:
            if line.startswith("Fen:"): out_fen = line[4:].strip()
            if line.startswith("Checkers:"):
                checkers = line[9:].strip(); break
        return out_fen, checkers

    def legal_moves(self, moves=None, fen=None):
        self.position(moves, fen); self.send("go perft 1")
        legal = []
        for line in self.p.stdout:
            m = re.match(r"^([a-h][1-8][a-h][1-8][qrbn]?):", line)
            if m: legal.append(m.group(1))
            if line.startswith("Nodes searched"): break
        return legal

    def best_move(self, moves=None, fen=None, nodes=None, movetime_ms=None):
        self.position(moves, fen)
        go = f"go nodes {nodes}" if nodes else f"go movetime {movetime_ms or 1000}"
        t0 = time.perf_counter(); self.send(go)
        info, best = {}, None
        for line in self.p.stdout:
            if line.startswith("info depth") and " score " in line:
                info = line.strip()
            if line.startswith("bestmove"):
                best = line.split()[1]; break
        latency = time.perf_counter() - t0
        parsed = {}
        if info:
            for key in ("depth", "seldepth", "nodes", "nps", "time", "tbhits"):
                m = re.search(rf"\b{key} (\d+)", info)
                if m: parsed[key] = int(m.group(1))
            m = re.search(r"score (cp|mate) (-?\d+)", info)
            if m: parsed["score"] = {m.group(1): int(m.group(2))}
            m = re.search(r"\bpv (.+)$", info)
            if m: parsed["pv"] = m.group(1).split()
        return {"bestmove": None if best == "(none)" else best,
                "latency_s": round(latency, 4), **parsed}

    def close(self):
        try: self.send("quit"); self.p.wait(timeout=5)
        except Exception: self.p.kill()

def insufficient_material(fen):
    pieces = [c for c in fen.split()[0] if c.isalpha() and c.lower() != "k"]
    return len(pieces) == 0 or (len(pieces) == 1 and pieces[0].lower() in "bn")

OPENINGS = [[], ["e2e4"], ["d2d4"], ["c2c4"], ["g1f3"], ["e2e4", "c7c5"],
            ["e2e4", "e7e5"], ["d2d4", "g8f6"], ["d2d4", "d7d5"], ["c2c4", "e7e5"],
            ["g1f3", "d7d5"], ["e2e4", "e7e6"]]

def play_game(full, capped, opening, capri_white, nodes=30000, cap_ms=150, max_ply=240, full_ms=None):
    moves, seen, lat = list(opening), {}, []
    engines = {True: full if capri_white else capped, False: capped if capri_white else full}
    while len(moves) < max_ply:
        white_turn = len(moves) % 2 == 0
        eng = engines[white_turn]
        fen, checkers = full.fen_and_checkers(moves)
        key = " ".join(fen.split()[:4]); seen[key] = seen.get(key, 0) + 1
        if seen[key] >= 3: return {"result": "1/2-1/2", "reason": "threefold", "moves": moves, "lat": lat}
        if int(fen.split()[4]) >= 100: return {"result": "1/2-1/2", "reason": "fifty-move", "moves": moves, "lat": lat}
        if insufficient_material(fen): return {"result": "1/2-1/2", "reason": "insufficient material", "moves": moves, "lat": lat}
        if eng is full:
            r = eng.best_move(moves=moves, nodes=None if full_ms else nodes, movetime_ms=full_ms)
        else:
            r = eng.best_move(moves=moves, movetime_ms=cap_ms)
        if eng is full: lat.append(r["latency_s"])
        if not r["bestmove"]:
            if checkers:
                return {"result": "0-1" if white_turn else "1-0", "reason": "checkmate", "moves": moves, "lat": lat}
            return {"result": "1/2-1/2", "reason": "stalemate", "moves": moves, "lat": lat}
        if r["bestmove"] not in full.legal_moves(moves):
            return {"result": "ERROR", "reason": f"illegal {r['bestmove']}", "moves": moves, "lat": lat}
        moves.append(r["bestmove"])
    return {"result": "1/2-1/2", "reason": f"ply cap {max_ply}", "moves": moves, "lat": lat}

def selftest():
    e = Engine(); out = {"engine": e.name, "tests": {}}
    out["tests"]["legal_startpos"] = len(e.legal_moves())
    out["tests"]["legal_after_e4"] = len(e.legal_moves(["e2e4"]))
    mate1 = e.best_move(fen="r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 0 1", nodes=50000)
    out["tests"]["mate_in_1_scholar"] = mate1
    back = e.best_move(fen="6k1/5ppp/8/8/8/8/8/R6K w - - 0 1", nodes=50000)
    out["tests"]["mate_in_1_backrank"] = back
    mated_fen = "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3"
    fen, checkers = e.fen_and_checkers(fen=mated_fen)
    out["tests"]["checkmated_position"] = {"bestmove": e.best_move(fen=mated_fen, nodes=1000)["bestmove"], "checkers": checkers}
    lat = [e.best_move(moves=m, nodes=100000)["latency_s"]
           for m in ([], ["e2e4"], ["e2e4", "e7e5"], ["d2d4", "g8f6"])]
    out["tests"]["latency_100k_nodes_s"] = {"samples": lat, "median": round(statistics.median(lat), 4)}
    e.close(); return out

def elo_estimate(score, games, cap_elo):
    p = (score + 0.5) / (games + 1)  # smoothed, avoids infinite estimate on sweeps
    return round(cap_elo - 400 * math.log10(1 / p - 1))

def eval_match(games=6, cap_elo=1800, nodes=30000, full_ms=None, cap_ms=150, label=""):
    full, capped = Engine(), Engine(elo=cap_elo)
    rows, score, lat = [], 0.0, []
    for i in range(games):
        capri_white = i % 2 == 0
        opening = OPENINGS[i % len(OPENINGS)]
        g = play_game(full, capped, opening, capri_white, nodes=nodes, full_ms=full_ms, cap_ms=cap_ms)
        pts = {"1-0": 1.0 if capri_white else 0.0, "0-1": 0.0 if capri_white else 1.0}.get(g["result"], 0.5)
        score += pts; lat += g.pop("lat")
        rows.append({"game": i + 1, "capri": "white" if capri_white else "black",
                     "opening": opening, "result": g["result"],
                     "reason": g["reason"], "plies": len(g["moves"]), "moves": g["moves"]})
        print(f"{label}cap {cap_elo} game {i+1}/{games}: Capri {rows[-1]['capri']} {g['result']} ({g['reason']}, {len(g['moves'])} plies) score {score}", flush=True)
    full.close(); capped.close()
    return {"opponent": f"Stockfish UCI_Elo {cap_elo}", "cap_elo": cap_elo, "games": games,
            "capri_score": score, "score_pct": round(100 * score / games, 1),
            "elo_estimate_smoothed": elo_estimate(score, games, cap_elo),
            "full_setting": f"{full_ms}ms/move" if full_ms else f"{nodes} nodes/move",
            "full_engine_latency_s": {"median": round(statistics.median(lat), 4),
                                      "p95": round(sorted(lat)[max(0, int(0.95 * len(lat)) - 1)], 4), "moves": len(lat)},
            "rows": rows}

def ladder(caps, games_per_cap, nodes=30000, full_ms=None, cap_ms=60):
    stages = []
    for cap in caps:
        stages.append(eval_match(games=games_per_cap, cap_elo=cap, nodes=nodes, full_ms=full_ms, cap_ms=cap_ms))
    return {"stages": stages,
            "honesty": "UCI_Elo caps are Stockfish's internal calibration, not human Elo; "
                       "estimates are pool-relative and setting-dependent (nodes/time per move)."}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("move"); m.add_argument("--moves", nargs="*", default=[]); m.add_argument("--fen")
    m.add_argument("--nodes", type=int, default=100000); m.add_argument("--movetime", type=int)
    sub.add_parser("selftest")
    ev = sub.add_parser("eval"); ev.add_argument("--games", type=int, default=6); ev.add_argument("--cap-elo", type=int, default=1800)
    ev.add_argument("--nodes", type=int, default=30000); ev.add_argument("--full-ms", type=int)
    st = sub.add_parser("staged")
    st.add_argument("--caps", type=int, nargs="+", default=[2400, 2800, 3000, 3190])
    st.add_argument("--games-per-cap", type=int, default=12)
    st.add_argument("--confirm-games", type=int, default=20)
    a = ap.parse_args()
    if a.cmd == "move":
        e = Engine(); print(json.dumps(e.best_move(moves=a.moves or None, fen=a.fen,
              nodes=None if a.movetime else a.nodes, movetime_ms=a.movetime), indent=2)); e.close()
    elif a.cmd == "selftest": print(json.dumps(selftest(), indent=2))
    elif a.cmd == "eval":
        result = eval_match(a.games, a.cap_elo, nodes=a.nodes, full_ms=a.full_ms)
        Path(__file__).with_name("eval-2026-12-20.json").write_text(json.dumps(result, indent=2))
        print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2))
    elif a.cmd == "staged":
        print("STAGE 1 fast ladder 30k nodes/move", flush=True)
        fast = ladder(a.caps, a.games_per_cap, nodes=30000)
        # bracket: highest cap where score >=50%, else strongest cap
        bracket = max([s["cap_elo"] for s in fast["stages"] if s["score_pct"] >= 50], default=a.caps[-1])
        print(f"STAGE 2 max-strength confirm 1000ms/move vs cap {bracket}", flush=True)
        confirm = eval_match(games=a.confirm_games, cap_elo=bracket, full_ms=1000, cap_ms=60, label="confirm ")
        result = {"fast_ladder": fast, "bracket_cap": bracket, "max_strength_confirm": confirm}
        Path(__file__).with_name("ladder-2026-12-20.json").write_text(json.dumps(result, indent=2))
        summary = {"fast": [{k: s[k] for k in ("cap_elo", "games", "capri_score", "score_pct", "elo_estimate_smoothed")} for s in fast["stages"]],
                   "bracket_cap": bracket,
                   "confirm": {k: confirm[k] for k in ("cap_elo", "games", "capri_score", "score_pct", "elo_estimate_smoothed", "full_engine_latency_s")},
                   "honesty": fast["honesty"]}
        print("SUMMARY " + json.dumps(summary, indent=2), flush=True)

def ab_experiment(games=20, movetime_ms=200):
    """Candidate (Threads4/Hash1024) vs baseline (Threads2/Hash192), same wall-clock per move.
    Pre-declared: adopt candidate only if bench NPS/depth clearly higher AND match score >=50%.
    20 games cannot detect a small Elo diff; match is a regression check, bench is the signal."""
    bench_fens = [None,
                  "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
                  "r2q1rk1/pp1bppbp/2np1np1/8/3NP3/2N1BP2/PPP3PP/R2QKB1R w KQ - 0 9",
                  "8/5pk1/6p1/8/8/6P1/5PK1/8 w - - 0 1"]
    bench = {}
    for label, kw in (("baseline", dict(threads=2, hash_mb=192)), ("candidate", dict(threads=4, hash_mb=1024))):
        e = Engine(**kw); rows = []
        for fen in bench_fens:
            r = e.best_move(fen=fen, movetime_ms=500)
            rows.append({k: r.get(k) for k in ("bestmove", "depth", "nodes", "nps")})
        bench[label] = rows; e.close()
        print(f"bench {label}: {rows}", flush=True)
    cand, base = Engine(threads=4, hash_mb=1024), Engine(threads=2, hash_mb=192)
    rows, score = [], 0.0
    for i in range(games):
        cand_white = i % 2 == 0; opening = OPENINGS[i % len(OPENINGS)]
        g = play_game(cand, base, opening, cand_white, full_ms=movetime_ms, cap_ms=movetime_ms)
        pts = {"1-0": 1.0 if cand_white else 0.0, "0-1": 0.0 if cand_white else 1.0}.get(g["result"], 0.5)
        score += pts; g.pop("lat")
        rows.append({"game": i + 1, "candidate": "white" if cand_white else "black", "opening": opening,
                     "result": g["result"], "reason": g["reason"], "plies": len(g["moves"]), "moves": g["moves"]})
        print(f"ab game {i+1}/{games}: candidate {rows[-1]['candidate']} {g['result']} ({g['reason']}) score {score}", flush=True)
    cand.close(); base.close()
    result = {"candidate": "Threads4 Hash1024", "baseline": "Threads2 Hash192",
              "movetime_ms": movetime_ms, "bench_500ms": bench, "games": games,
              "candidate_score": score, "score_pct": round(100 * score / games, 1),
              "elo_diff_estimate_smoothed": elo_estimate(score, games, 0), "rows": rows,
              "honesty": "20 games cannot detect a small Elo difference; bench NPS/depth is the primary signal, match is a regression check."}
    Path(__file__).with_name("ab-2026-12-20.json").write_text(json.dumps(result, indent=2))
    print("SUMMARY " + json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2), flush=True)
    return result


_BOOK = None
def book_move(moves, max_ply=24):
    """Most-weighted named-line move from book.json (CC0 lichess openings), or None."""
    global _BOOK
    if len(moves) >= max_ply: return None
    if _BOOK is None:
        path = Path(__file__).with_name("book.json")
        _BOOK = json.loads(path.read_text())["book"] if path.exists() else {}
    entry = _BOOK.get(" ".join(moves), {})
    nxt = entry.get("next")
    if not nxt: return None
    return max(nxt, key=nxt.get)

def opening_name(moves):
    global _BOOK
    if _BOOK is None: book_move([])
    entry = _BOOK.get(" ".join(moves), {})
    return entry.get("name")
