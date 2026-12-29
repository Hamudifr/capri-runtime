# capri-runtime

Enforcement runtime for Capri — code lives here, knowledge lives in [Hamudifr/Capri](https://github.com/Hamudifr/Capri).

Provider-neutral Python runtime for reliable, evidence-driven AI workflows: durable state, permissioned execution, bounded orchestration, project memory. An agent's work should be provable, not just plausible.

[![Python quality](https://github.com/Hamudifr/capri-runtime/actions/workflows/quality.yml/badge.svg)](https://github.com/Hamudifr/capri-runtime/actions/workflows/quality.yml)
[![CodeQL](https://github.com/Hamudifr/capri-runtime/actions/workflows/codeql.yml/badge.svg)](https://github.com/Hamudifr/capri-runtime/actions/workflows/codeql.yml)
[![Workflow lint](https://github.com/Hamudifr/capri-runtime/actions/workflows/workflow-lint.yml/badge.svg)](https://github.com/Hamudifr/capri-runtime/actions/workflows/workflow-lint.yml)

## Layout
- `capri_core/` — CLI (`capri`, doctor, skills validate).
- `capri_runtime/` — enforcement library: host gate, trust boundary, checkpoint/restore, sync, eval recording, run contract, quantum routing, atlas.
- `tests/` — proof for kept code. `benchmarks/` — labelled retrieval gates.
- `scripts/` — probe/backup/bootstrap helpers. `tools/skill-scripts/` — deterministic skill checkers.
- `docs/` — runtime contracts copied at split; canonical knowledge stays in Capri.

## Quick start
```bash
python -m pip install .
capri doctor
python -m unittest discover -s tests
```

## Rules
Projects are separate repos; branches are short-lived PR only. Knowledge/principles: Capri repo `docs/principles/` + `skills/`. Provenance: [PROVENANCE.md](PROVENANCE.md). Security: [SECURITY.md](SECURITY.md).
