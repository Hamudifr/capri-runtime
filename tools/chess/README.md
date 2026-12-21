# Capri chess engine tools

Wrapper system around Stockfish for maximum-strength, honestly measured chess.
Knowledge/procedure lives in the `capri-chess` skill in Hamudifr/Capri
(`skills/capri-chess/SKILL.md`, Stockfish system complete blueprint section);
this directory is the runnable code.

## Fair-play gate (hard)
Engine/book/tablebase help is only for games vs computers/bots, disclosed bot
APIs, post-game analysis, or agreed private off-platform games. Never vs
humans on Chess.com/Lichess, rated or casual, even if the opponent consents.

## Setup (engine and tablebases are NOT in this repo)
1. Download the official Stockfish 19 universal binary for your platform from
   the official-stockfish GitHub `sf_19` release, verify the tarball
   SHA-256 `9defc0d4e55d49c65a6d042f3e571a39fcea499ade6dbe741b53b8c65e03611f`
   (Linux universal tarball used originally), extract, and place the binary
   as `stockfish` beside `capri_chess.py`, executable. Stockfish is GPLv3:
   it runs as a separate UCI subprocess; no Stockfish code is copied or
   linked into this repo, and its license text ships with its own download.
2. Optional Syzygy 3-4-5 tablebases (~939MB, 290 files): download WDL+DTZ
   from the Lichess mirror `tablebase.lichess.ovh/tables/standard/3-4-5-wdl/`
   and `3-4-5-dtz/` into `syzygy/` beside the code; verify file sizes
   against the server. The engine auto-sets `SyzygyPath` when `.rtbw`
   files are present. Not committed: size.
3. Build the opening book: `python3 build_book.py` writes `book.json`
   (not committed: rebuildable). Source data in `openings/*.tsv` is from
   lichess-org/chess-openings, CC0 public domain, attributed here.
4. Verify: `python3 capri_chess.py selftest` (legal-move counts, mate-in-1s,
   latency). No third-party Python dependencies; hand-rolled UCI.

## Components
- `capri_chess.py` — Engine (UCI subprocess, Threads 2 / Hash 192 measured
  optimum on ~1.5 shared cores; re-tune by A/B on new hardware), legality via
  `go perft 1`, adjudication, book lookup, `move`/`selftest`/`eval`/`staged`/
  `ab_experiment` commands.
- `choose_move.py` — one move for a UCI move list: book first, else engine
  at `CAPRI_MOVE_MS` (default 1000).
- `predict.py` / `ponder_cache.py` — MultiPV top-3 opponent prediction with
  precomputed replies (keep last line per MultiPV index).
- `relay.py` — lean bot-game relay: state in `games/relay-state.json`,
  browser reports only opponent's last UCI move, legality-checked.
  `new white|black <label>`, `move`, `opp <uci>`, `status`, `finish <result>`.
  Env `CAPRI_MOVE_MS` / `CAPRI_PONDER_MS` (defaults 3000/3000).
- `games/*.pgn` — archived engine-assisted bot games (honest label in header):
  Chess.com Maximum 3200 x2, Lichess Stockfish Level 8.
- `evidence/` — eval/ladder/A-B JSON+logs behind strength claims. UCI_Elo
  caps are Stockfish internal calibration, not human Elo; report pool-relative.

## Excluded from repo, deliberately
Stockfish binary (99MB, GPLv3, download separately), Syzygy tablebases
(939MB), `book.json` (rebuildable via `build_book.py`), ponder cache and
relay state (runtime state), `__pycache__`, backups.
