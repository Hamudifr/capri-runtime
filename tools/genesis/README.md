# Genesis tools (runtime mirror)

`claim_check.py` — pre-spawn cross-AI dedup (G-006): checks a task
fingerprint against local claim/ledger surfaces (MEMORY, topics, all
coordination REPORTs) with stemming + IDF weighting; exit 1 = likely
duplicate, cite/reuse instead of redoing. Run `--self-test` for the
synthetic regression cases. Surfaces are machine-local paths by design;
the canonical copy lives in the operator workspace, this mirror keeps the
code in the runtime repo per the layout rule (.py here, .md knowledge in
Hamudifr/Capri `docs/GENESIS.md`).
