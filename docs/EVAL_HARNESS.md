# Eval harness

`capri_runtime/eval_harness.py` measures Capri evolution honestly.
Stdlib-only; no network; deterministic.

## Components

1. **Task records** — `TaskRecord` with `agent_id`, `task_id`, `task_type`,
   success, duration, estimated tokens, actual tokens, and optional
   provider cache tokens (`cached_input_tokens`, `cache_write_tokens`;
   same names/semantics as `ProviderUsage`). Actual and cache tokens are
   `None` when unavailable and are never invented; known cache detail must
   not exceed `tokens_actual` (provider invariant: cached + cache-write
   ≤ input ≤ total). `summarize_tasks` reports the headline
   **failure-inclusive** metric `tokens_per_verified_success` — measured
   tokens over ALL attempts (successes + failures) divided by verified
   successes — overall and by type, with measured/unmeasured counts for
   successes and failures separately, success/failure token splits, cache
   totals, and `cached_share_of_measured_tokens` (share of measured total
   tokens on cache-reporting attempts; the input split is not recorded,
   so this is not an input cache-hit rate). The legacy key
   `tokens_per_successful_task` remains as an alias with the same
   corrected value; it previously summed only measured successes over
   measured successes, hiding failure cost. `tokens_total_measured`
   likewise now covers all measured attempts (class splits keep the old
   numerator recoverable). With zero verified successes or no measured
   attempts the metric is `None`; when any attempt is unmeasured it is a
   lower bound and `tokens_per_verified_success_partial` is `true`. This
   complements the token budgets and usage journal attribution: budgets
   reserve, the harness evaluates.
2. **Retrieval benchmark** — precision/recall@k for any search callable
   returning ranked ids, over a fixture corpus by default. Wire
   `memory.search_active` (or any store) by adapting its results to ids.
3. **Quality gates** — deterministic checks over report text: no
   fake-closure markers, evidence link/id present, waiver-honesty language
   when waivers are expected.

## Run

```sh
python -m capri_runtime.eval_harness --format markdown
python -m capri_runtime.eval_harness --format json --k 2
python -m capri_runtime.eval_harness --journal-db capri.db --outcomes outcomes.json
```

## Usage-journal wiring

`capri_runtime/eval_journal.py` adapts the real provider usage journal
(`SQLiteProviderUsageJournal`, `provider_usage_events`) into task records:
actual tokens summed per `(agent_id, task_id)`, cache tokens summed the
same way when the journal has the cache columns (`None` for older
journals without them; rows whose cache detail exceeds input tokens are
malformed, counted as `invalid_cache_counts`), duration from provider
latency (`None` when any event lacks it), evidence from event hashes.
The journal records no outcome or task type by design, so the host
supplies `--outcomes` JSON: `{"task_id": {"success": true,
"task_type": "merge", "tokens_estimated": 123}}`. Tasks without a valid
outcome are counted unresolved and excluded from denominators;
unattributed and malformed events are counted by category, never
repaired into fake actuals. Database access is read-only.

## Honesty rules

- Unavailable stays unavailable in JSON (`null`) and Markdown.
- Estimates are labeled estimated; actuals preferred when present.
- A gate passing is a text check, not proof the work is correct.
- Evolution claims require measured tokens/success and retrieval scores
  over time; one fixture run proves the harness, not improvement.

## Host composition (recording real runs)

Nothing records by default and nothing reads the environment. A trusted
host explicitly constructs `EvalRecorder` (`capri_runtime/eval_recording.py`)
with a `SQLiteProviderUsageJournal`, an outcomes file path, and its agent
identity; passes `recorder.usage_observer` to `ToolOrchestrator`; and wraps
each unit of work in `with recorder.task(task_id, task_type):`. Provider
actuals are journaled with host-bound attribution, and the outcome is
persisted atomically when the task ends, success or failure. Usage observed
outside an active task and duplicate outcomes fail closed; recording
failures propagate instead of being swallowed. Longitudinal numbers start
only when a host actually runs this composition.

## Reliability: pass^k and regression gate (2026-12-19)

Repeated trials of the same case group by `case_id` (host-supplied in
outcomes JSON, fallback `task_id`). `reliability()` reports pass@1 and
pass^k (all first k trials succeed; tau-bench pattern adapted) with
eligible-case denominators — cases with fewer than k trials never count.
`regression_gate(baseline, candidate)` reports FAIL_TO_PASS,
PASS_TO_PASS, regressed, still-failing, new and missing cases; the gate
fails on any regression. One successful run is not reliability.

## Operating model, data contract, budgets, provider usage (compiled)
Operating model: transparent reproducible evaluation by default; continuity evaluation is ordinary project work; independent review requires a separate reviewer.
Data contract: record evaluator type, evidence stage (Not Run / Attempted / Evidence Captured / Self-Scored / Independently Reviewed), denominators, and failures; no credentials or private data in eval artifacts.
Budgets: declare token/cost budget and stop rule before a run; budgets reserve, the harness evaluates; unavailable actuals stay unavailable.
Provider usage: actuals come from provider telemetry only, attributed per task; malformed or unattributed events are counted, never repaired into fake actuals.
Strategy and learning gates: promotion requires held-out evidence beating the baseline with failures counted; learning claims need demonstrated outcome change, not activity.
