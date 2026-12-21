# Genesis tools (runtime mirror)

`claim_check.py` — pre-spawn cross-AI dedup (G-006): checks a task
fingerprint against local claim/ledger surfaces (MEMORY, topics, all
coordination REPORTs) with stemming + IDF weighting; exit 1 = likely
duplicate, cite/reuse instead of redoing. Run `--self-test` for the
synthetic regression cases. Surfaces are machine-local paths by design;
the canonical copy lives in the operator workspace, this mirror keeps the
code in the runtime repo per the layout rule (.py here, .md knowledge in
Hamudifr/Capri `docs/GENESIS.md`).

`passk_gen_grade.py` — deterministic seeded pass^k generator+grader
(10 specs x 4 repeats, 0 LLM tokens): S09 grades code by AST +
subprocess with timeout, S02 seeded-defect audit gates recall>=5/FP=0,
S07 requires evidence. `--self-test` (50 seeds perfect-pass/
flawed-reject), `--generate SEED OUTDIR`, `--grade KEYS ANSWERS_DIR`.

`conformance.py` — skill conformance levels L0-L4; L4 requires resolvable
provenance (artifact hash + outcome ids), self-attested labels cap at L2.

`sunset_review.py` — sunset/staleness review with gatekeeper exemptions
(machine-local sunset-state.json, not committed; exemptions expire, e.g.
review_by 2027-02-19).

Claim TOCTOU closed: `claim_check.py --acquire` flock + re-check inside
lock + atomic link(2) reservation (fail-closed), `--release` frees it;
plain check without `--acquire` remains advisory. Stale claims never
auto-expire; flock is local/advisory.
