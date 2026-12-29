# Provenance

Capri-authored agent runtime: enforcement code, tests, and deterministic
checker tools. Knowledge and documentation live in the separate Capri
repository ([Hamudifr/Capri](https://github.com/Hamudifr/Capri)); this
repository is code only.

## Third-party material

- `tools/chess/openings/*.tsv` — opening data from lichess-org/chess-openings,
  CC0 public domain.
- Stockfish (GPLv3) is not included or linked; the chess tools invoke a
  separately downloaded Stockfish binary as a UCI subprocess. Syzygy
  tablebases are likewise downloaded separately and not committed.
- No other third-party code is vendored. Runtime dependencies are declared
  in `pyproject.toml`.

## Local-only data

Runtime state, evaluation output, game records, and evidence logs are
generated locally by the tools and are not part of this repository.
