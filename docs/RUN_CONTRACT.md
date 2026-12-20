# Persistent run contract

Behavior copy of "persistent mode" (Astra-class agents), honest scope:
Capri is a harness/memory/skills layer, not model weights. The copyable
behavior is a declared contract per long autonomous run, enforced in
`capri_runtime/run_contract.py` (stdlib only, no network, no scheduler).

## Declare before starting

```python
from capri_runtime.run_contract import RunContract, RunState

contract = RunContract.declare(
    goal="land run contract PR",
    task_class="pr-landing",          # effort routing: low/medium/high/max
    stop_rules=("blocker", "verdict-needed"),
    evidence_required=("tests-pass", "pr-merged"),
)
state = RunState(contract)
```

- `budget_tokens` is a hard ceiling; undeclared/non-positive fails
  closed. Effort defaults: low 200k/5 steps, medium 1.5M/20,
  high 6M/60, max 20M/200. Explicit values override.
- Task classes: terse/record/audit = low, deepen/research = medium,
  pr-landing = high, hard = max. Unknown class fails closed.

## Run, checkpoint, resume

The host executes steps and records actuals (`record_step(tokens,
evidence=...)`); tokens are never invented. The return value is the
decision: `continue`, `stop:budget`, or `stop:max_steps`. Early stops
must use a declared stop rule. `critique()` warns when budget/step
ceilings approach with evidence still missing.

`state.checkpoint(path)` writes atomically (tmp + fsync + rename) to a
host-owned path. `RunState.resume(path, contract)` refuses any contract
whose fingerprint differs — a resumed run is the same run, not a new
goal wearing old progress.

## Completion is evidence-gated

`state.complete()` raises until every `evidence_required` item is
present. A stopped run with missing evidence is a stopped run, labeled
as such — never reported as done. Metric: unattended completions and
tokens per verified success, cohort-over-cohort same class.
