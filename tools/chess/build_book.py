#!/usr/bin/env python3
"""Build opening book trie from lichess-org/chess-openings (CC0).
SAN->UCI matching uses Stockfish legal-move lists + FEN board, no move generator.
Output book.json: {"uci moves so far": {"next": {uci: count}, "name": opening name}}
"""
import json, re
from collections import Counter, defaultdict
from pathlib import Path
from capri_chess import Engine

HERE = Path(__file__).parent

def parse_lines():
    lines = []
    for f in "abcde":
        for row in (HERE / "openings" / f"{f}.tsv").read_text().splitlines()[1:]:
            eco, name, pgn = row.split("\t")
            sans = [t for t in pgn.split() if not re.fullmatch(r"\d+\.+", t)]
            lines.append((eco, name, sans))
    return lines

def board_map(fen):
    board = {}
    for r, rank in enumerate(fen.split()[0].split("/")):
        file = 0
        for ch in rank:
            if ch.isdigit(): file += int(ch)
            else:
                board["abcdefgh"[file] + str(8 - r)] = ch; file += 1
    return board

def san_to_uci(san, legal, fen):
    s = san.rstrip("+#?!")
    if s in ("O-O", "0-0"): cands = [m for m in legal if m in ("e1g1", "e8g8")]
    elif s in ("O-O-O", "0-0-0"): cands = [m for m in legal if m in ("e1c1", "e8c8")]
    else:
        promo = None
        if "=" in s: s, promo = s.split("="); promo = promo.lower()
        dest = s[-2:]; body = s[:-2].replace("x", "")
        piece = "P"
        if body and body[0] in "KQRBN": piece, body = body[0], body[1:]
        board = board_map(fen)
        cands = []
        for m in legal:
            if m[2:4] != dest: continue
            if board.get(m[:2], "").upper() != piece: continue
            if promo and (len(m) < 5 or m[4] != promo): continue
            if not promo and len(m) == 5: continue
            if body and body not in (m[0], m[1], m[:2]): continue
            cands.append(m)
    if len(cands) != 1:
        raise ValueError(f"SAN {san} -> {cands} in {fen}")
    return cands[0]

def main():
    lines = parse_lines()
    # SAN trie: node = {san: node, "_lines": [(eco,name)]}
    root = {}
    for eco, name, sans in lines:
        node = root
        for san in sans:
            node = node.setdefault(san, {})
            node["_weight"] = node.get("_weight", 0) + 1
        node.setdefault("_lines", []).append((eco, name))
    eng = Engine()
    book, errors = {}, []
    # DFS: (san_node, uci_moves)
    stack = [(root, [])]
    nodes = 0
    while stack:
        node, moves = stack.pop()
        nodes += 1
        legal = eng.legal_moves(moves or None)
        fen, _ = eng.fen_and_checkers(moves or None)
        nxt = {}
        for san, child in node.items():
            if san in ("_lines", "_weight"): continue
            try:
                uci = san_to_uci(san, legal, fen)
            except ValueError as e:
                errors.append(str(e)); continue
            nxt[uci] = child.get("_weight", 0)
            stack.append((child, moves + [uci]))
        entry = {}
        if nxt: entry["next"] = nxt
        if "_lines" in node:
            eco, name = node["_lines"][0]
            entry["eco"], entry["name"] = eco, name
        if entry: book[" ".join(moves)] = entry
    eng.close()
    out = {"source": "lichess-org/chess-openings CC0", "lines": len(lines),
           "positions": len(book), "errors": errors[:20], "book": book}
    (HERE / "book.json").write_text(json.dumps(out))
    print(f"lines={len(lines)} trie_nodes={nodes} book_positions={len(book)} errors={len(errors)}")
    for e in errors[:5]: print("ERR", e)
    print("startpos next:", book[""]["next"])
    print("after e4 e5 Nf3 Nc6 Bb5:", book.get("e2e4 e7e5 g1f3 b8c6 f1b5"))

if __name__ == "__main__":
    main()
