# Hybrid Quantum-Adaptive Capri — control plane design
Quantum-inspired, classical, honest: no quantum hardware, no speedup, not smarter — more control.
Superposition = candidate amplitudes; interference = overlap/conflict penalty + dependency reward; entanglement = dependency closure co-selection; decoherence = staleness decay; measurement = budget/permission/conflict-constrained collapse with trace; adaptation = bounded feedback from real eval outcomes only.
Layers: registry (provenance/license gate) -> router (state-vector scoring) -> policy (budget, permissions, max skills) -> observability (trace/rejections) -> feedback (eval outcomes).
Not proven better than flat at equal relevance: one lead per overlap cluster, stubs discounted, stale decay, explainable rejection, token budget enforced before loading context.
Limits: lexical relevance, needs labelled benchmark + real outcomes; improvement unproven until measured vs baseline routing.

Benchmark gate: labelled routing queries vs flat-list baseline before improvement claims.

## v2 (2026-12-19)
Fixes v1 benchmark causes: stemming+synonym richer triggers, interference only vs selected (not all candidates), cluster cap by relevance margin, gentler depth/prior, quality|balanced|token Pareto modes. Held-out 30 paraphrases budget 1000: v2-balanced recall 0.900 = flat, precision 0.356 > 0.349, avg cost 777 < 829. Dev recall 0.944 vs flat 0.917. Confound: richer triggers also lift flat baseline; v1 dev recall was 0.700. Selection improvement modest, Pareto/control real; lexical limits remain.


## v6/v7 desaturation
HELD4 frozen: recall +.122 @600, +.067 @1000, +.045 @1500 vs old; MRR .872->.983. Flat with same relevance ties/beats quantum; interference/cap machinery unproven. Benchmark local evidence RESULTS_V7.md.

## v8 abstention floor + cheap-polluter prior (2026-12-19)
`measure(abstention_floor=True)` (default): effective relevance floor
`max(min_relevance, 0.18, 0.40*top_relevance*scale)`,
`scale=min(1, max_per_cluster/capacity)` relaxing only the relative part as
budget grows; selection score shrunk by cheap prior
`(min(1, cost/median_cost))**0.25`. Result gains
`relevance_floor`/`top_relevance`/`abstained`. `abstention_floor=False`
restores exact pre-v8 selection (test-asserted). Parameters chosen on
tuning-exposed HELD4/HELD5/ALL90 only. Frozen HELD6 (30 terse
German/fragment queries, first and only evaluation): new == flat_new
exactly at every budget (recall .456/.589/.611 @600/1000/1500) — quantum
machinery still unproven vs flat given equal relevance+floor. The floor
itself is a precision/cost win vs pre-v8 on fresh data: precision
+.039/+.042/+.068, avg cost -34/-89/-173, recall tie @600 and -0.011
@1000/@1500. HELD6 is now tuning-exposed for future changes. Next lever:
trigger vocabulary, not selection machinery.
