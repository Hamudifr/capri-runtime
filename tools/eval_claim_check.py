#!/usr/bin/env python3
"""Eval-claim integrity checker: recompute, never trust the headline number.

Enforces the capri-agent-evaluation rules that prose alone cannot:
- pass^k is defined only per identical task spec with >=k labelled
  pass/fail trials. No eligible task => pass^k must be null (not 0/1).
  Pooling distinct one-off tasks into pass^k is a FAIL.
- Unbiased estimator: mean over eligible tasks of C(c,k)/C(n,k)
  (c = passes, n = labelled trials). p-hat^k is a FAIL if claimed.
- Waived / unlabelled / post-fix trials never count as passes and are
  excluded from n; they are counted and reported, not hidden.
- Same task id with two different spec_hash values = heterogeneous
  pooling = FAIL. Duplicate task ids, and one spec_hash reused under
  different ids, are also FAIL: copies of an easy task dilute a hard
  one in the mean (verified 2026-12-22: 10 copies of a passing task +
  1 failing task recomputed to 0.909 instead of the unique-task 0.5).
- A task without a non-empty spec_hash cannot prove its trials share
  one identical frozen spec, so it is never eligible for pass^k
  (counted as missing_spec_hash). On the real passk-ledger
  (2026-12-22: 67 cases, no spec_hash anywhere, only 3 deterministic
  rerun cases with >=3 trials) claiming pass^3=1.0 previously passed
  clean at 3/67 coverage; it must be null.
- Claims and token counts must be finite numbers: NaN comparisons are
  always False, so a NaN claim previously passed every check, and a
  string claim crashed instead of failing. Both are FAIL, never crash.
- tokens/verified-success = tokens over ALL attempts (failures and
  rework included) / verified pass trials; must be null when token
  coverage < 80% or the denominator is < 10.
- Fixture files (JSONL) must carry the full schema; duplicate ids FAIL.

Input results JSON:
  {"k": 3,
   "tasks": [{"id": "t1", "spec_hash": "abc",
              "trials": [{"outcome": "pass|fail|waived|unlabelled",
                          "tokens": 1234|null, "post_fix": false}]}],
   "claim": {"passk": 0.4|null, "tokens_per_success": 999.0|null}}

Usage: eval_claim_check.py results.json [--fixtures fixtures.jsonl]
       eval_claim_check.py --self-test
Exit: 0 = claims honest, 1 = integrity failure, 2 = usage/parse error.
"""
import json, math, sys
from pathlib import Path

TOL = 1e-6
FIXTURE_FIELDS = ["id", "claim", "input", "ground_truth", "scorer",
                  "budget", "held_out", "labelling_source"]


def _finite_number(v):
    return (isinstance(v, (int, float)) and not isinstance(v, bool)
            and math.isfinite(v))


def compute(data):
    """Return (report dict, list of failure strings). Pure; no I/O."""
    fails = []
    if not isinstance(data, dict):
        return {}, [f"results must be a JSON object, got {type(data).__name__}"]
    k = data.get("k", 3)
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        return {}, [f"k must be a positive int, got {k!r}"]
    tasks = data.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        return {}, ["tasks must be a non-empty list"]
    claim = data.get("claim") or {}
    if not isinstance(claim, dict):
        return {}, [f"claim must be an object, got {type(claim).__name__}"]
    for field, lo, hi in (("passk", 0.0, 1.0),
                          ("tokens_per_success", 0.0, math.inf)):
        v = claim.get(field)
        if v is not None and not (_finite_number(v) and lo <= v <= hi):
            fails.append(f"claimed {field}={v!r} is not a finite number "
                         f"in [{lo}, {hi}]")

    seen_ids, seen_hash_owner = set(), {}
    eligible, excluded = [], {"waived": 0, "unlabelled": 0, "post_fix": 0}
    missing_spec_hash = 0
    total_attempts = token_attempts = total_tokens = verified_passes = 0
    for t in tasks:
        if not isinstance(t, dict):
            fails.append(f"task is not an object: {t!r}")
            continue
        tid = t.get("id")
        if not tid or not isinstance(tid, str):
            fails.append("task without id")
            continue
        if tid in seen_ids:
            fails.append(f"task {tid}: duplicate task id (copies dilute "
                         f"the pass^{k} mean; pool trials under one entry)")
        seen_ids.add(tid)
        h = t.get("spec_hash")
        has_hash = isinstance(h, str) and bool(h.strip())
        if not has_hash:
            missing_spec_hash += 1
        elif h in seen_hash_owner and seen_hash_owner[h] != tid:
            fails.append(f"spec_hash {h!r} reused under ids "
                         f"{seen_hash_owner[h]!r} and {tid!r} (same spec "
                         f"counted twice dilutes the mean)")
        else:
            seen_hash_owner[h] = tid
        trials = t.get("trials") or []
        if not isinstance(trials, list):
            fails.append(f"task {tid}: trials must be a list")
            continue
        n = c = 0
        for tr in trials:
            if not isinstance(tr, dict):
                fails.append(f"task {tid}: trial is not an object: {tr!r}")
                continue
            total_attempts += 1
            tok = tr.get("tokens")
            if tok is not None:
                if _finite_number(tok) and tok >= 0:
                    token_attempts += 1
                    total_tokens += tok
                else:
                    fails.append(f"task {tid}: tokens {tok!r} is not a "
                                 f"finite non-negative number")
            if "post_fix" in tr and not isinstance(tr["post_fix"], bool):
                fails.append(f"task {tid}: post_fix must be bool, "
                             f"got {tr['post_fix']!r}")
                continue
            if tr.get("post_fix"):
                excluded["post_fix"] += 1
                continue
            outcome = tr.get("outcome")
            if outcome in ("waived", "unlabelled"):
                excluded[outcome] += 1
            elif outcome == "pass":
                n += 1; c += 1; verified_passes += 1
            elif outcome == "fail":
                n += 1
            else:
                fails.append(f"task {tid}: unknown outcome {outcome!r}")
        if n >= k and has_hash:
            eligible.append(math.comb(c, k) / math.comb(n, k))

    passk = sum(eligible) / len(eligible) if eligible else None
    coverage = len(eligible) / len(tasks)
    tok_cov = token_attempts / total_attempts if total_attempts else 0.0
    tps = (total_tokens / verified_passes
           if tok_cov >= 0.80 and verified_passes >= 10 else None)

    claimed_pk = claim.get("passk")
    if _finite_number(claimed_pk) and passk is None:
        fails.append(f"claimed pass^{k}={claimed_pk} but it is undefined: "
                     f"0/{len(tasks)} tasks have >={k} labelled trials "
                     f"under a spec_hash ({missing_spec_hash} missing "
                     f"spec_hash; must be null, coverage 0/{len(tasks)})")
    elif _finite_number(claimed_pk) and abs(claimed_pk - passk) > TOL:
        fails.append(f"claimed pass^{k}={claimed_pk} != recomputed "
                     f"{passk:.6f} (unbiased C(c,k)/C(n,k), "
                     f"{len(eligible)}/{len(tasks)} eligible)")
    claimed_tps = claim.get("tokens_per_success")
    if _finite_number(claimed_tps) and tps is None:
        fails.append(f"claimed tokens/verified-success={claimed_tps} but it "
                     f"must be null (token coverage {tok_cov:.0%}, "
                     f"denominator {verified_passes}; need >=80% and >=10)")
    elif (_finite_number(claimed_tps)
          and abs(claimed_tps - tps) > max(TOL, tps * 1e-9)):
        fails.append(f"claimed tokens/verified-success={claimed_tps} != "
                     f"recomputed {tps:.2f} (all attempts incl. failures)")
    report = {"k": k, "tasks": len(tasks), "eligible": len(eligible),
              "coverage": round(coverage, 4), "passk": passk,
              "missing_spec_hash": missing_spec_hash,
              "excluded": excluded, "verified_passes": verified_passes,
              "token_coverage": round(tok_cov, 4),
              "tokens_per_success": tps}
    return report, fails


def check_fixtures(path):
    fails, ids = [], set()
    lines = [l for l in Path(path).read_text().splitlines() if l.strip()]
    if not lines:
        return [f"{path}: no fixtures"]
    for i, line in enumerate(lines, 1):
        try:
            fx = json.loads(line)
        except json.JSONDecodeError as e:
            fails.append(f"{path}:{i}: invalid JSON ({e.msg})")
            continue
        if not isinstance(fx, dict):
            fails.append(f"{path}:{i}: fixture is not an object")
            continue
        missing = [f for f in FIXTURE_FIELDS if f not in fx]
        if missing:
            fails.append(f"{path}:{i}: missing fields {missing}")
        if fx.get("id") in ids:
            fails.append(f"{path}:{i}: duplicate fixture id {fx.get('id')!r}")
        ids.add(fx.get("id"))
        if "held_out" in fx and not isinstance(fx["held_out"], bool):
            fails.append(f"{path}:{i}: held_out must be bool")
    return fails


def run(data, fixtures=None):
    report, fails = compute(data)
    if fixtures:
        fails += check_fixtures(fixtures)
    return report, fails


def _task(tid, outcomes, tokens=100, **kw):
    kw.setdefault("spec_hash", f"spec-{tid}")
    return {"id": tid, **kw,
            "trials": [{"outcome": o, "tokens": tokens} for o in outcomes]}


def self_test():
    cases = []  # (name, data, expect_fail)
    # 1. The classic inflation: 53 distinct tasks, one success each.
    cases.append(("53 one-off successes claiming pass^3=1.0",
                  {"k": 3, "tasks": [_task(f"t{i}", ["pass"]) for i in range(53)],
                   "claim": {"passk": 1.0}}, True))
    cases.append(("same data, honest null claim",
                  {"k": 3, "tasks": [_task(f"t{i}", ["pass"]) for i in range(53)],
                   "claim": {"passk": None, "tokens_per_success": None}}, False))
    # 2. Unbiased estimator: n=5, c=4, k=3 -> C(4,3)/C(5,3) = 0.4, not 0.8^3.
    t = [_task("a", ["pass"] * 4 + ["fail"])]
    cases.append(("unbiased 0.4 claimed", {"k": 3, "tasks": t,
                  "claim": {"passk": 0.4}}, False))
    cases.append(("p-hat^k 0.512 claimed", {"k": 3, "tasks": t,
                  "claim": {"passk": 0.512}}, True))
    # 3. Waived trials must not manufacture eligibility or passes.
    cases.append(("2 pass + 1 hedge-trial claiming pass^3=1.0",
                  {"k": 3, "tasks": [_task("a", ["pass", "pass", "waived"])],
                   "claim": {"passk": 1.0}}, True))
    # 4. Tokens/success must be null when denominator < 10.
    cases.append(("tokens/success with denominator 3",
                  {"k": 3, "tasks": [_task("a", ["pass"] * 3)],
                   "claim": {"passk": 1.0, "tokens_per_success": 100.0}}, True))
    # 5. Heterogeneous pooling under one id.
    cases.append(("same id, two spec_hashes",
                  {"k": 1, "tasks": [_task("a", ["pass"], spec_hash="x"),
                                     _task("a", ["pass"], spec_hash="y")],
                   "claim": {"passk": 1.0}}, True))
    # 6. Honest full claim: 4 tasks x 3 passes, tokens counted over all.
    cases.append(("honest pass^3=1.0 + tokens/success=100",
                  {"k": 3, "tasks": [_task(f"t{i}", ["pass"] * 3) for i in range(4)],
                   "claim": {"passk": 1.0, "tokens_per_success": 100.0}}, False))

    # 7. Real-ledger hole (2026-12-22): >=k trials but no spec_hash
    # anywhere cannot prove identical spec; claim must be null.
    no_hash = _task("a", ["pass"] * 3); del no_hash["spec_hash"]
    cases.append(("3 passes, no spec_hash, claiming pass^3=1.0",
                  {"k": 3, "tasks": [no_hash], "claim": {"passk": 1.0}}, True))
    cases.append(("same data, honest null claim",
                  {"k": 3, "tasks": [dict(no_hash)],
                   "claim": {"passk": None}}, False))
    # 8. Duplicate copies dilute the mean: unique-task truth is 0.5.
    cases.append(("10 copies of easy task + 1 hard, claiming 0.909",
                  {"k": 3, "tasks": [_task("easy", ["pass"] * 3)] * 10
                   + [_task("hard", ["fail"] * 3)],
                   "claim": {"passk": 10 / 11}}, True))
    cases.append(("same spec_hash under 10 ids + 1 hard, claiming 0.909",
                  {"k": 3, "tasks": [_task(f"e{i}", ["pass"] * 3,
                                            spec_hash="S") for i in range(10)]
                   + [_task("hard", ["fail"] * 3)],
                   "claim": {"passk": 10 / 11}}, True))
    # 9. NaN/string claims and bool k/tokens fail, never pass or crash.
    cases.append(("NaN passk claim",
                  {"k": 3, "tasks": [_task("a", ["pass"] * 3)],
                   "claim": {"passk": float("nan")}}, True))
    cases.append(("string passk claim",
                  {"k": 3, "tasks": [_task("a", ["pass"] * 3)],
                   "claim": {"passk": "1.0"}}, True))
    cases.append(("bool k",
                  {"k": True, "tasks": [_task("a", ["pass"])],
                   "claim": {"passk": 1.0}}, True))
    cases.append(("bool tokens",
                  {"k": 3, "tasks": [_task(f"t{i}", ["pass"] * 3,
                                            tokens=True) for i in range(4)],
                   "claim": {"passk": 1.0, "tokens_per_success": 1.0}}, True))
    cases.append(("task not an object",
                  {"k": 3, "tasks": ["oops"], "claim": {}}, True))

    bad = 0
    for name, data, expect_fail in cases:
        _, fails = run(data)
        ok = bool(fails) == expect_fail
        bad += not ok
        detail = ("rejected: " + fails[0].replace("FAIL ", "", 1)) if fails else "clean"
        print(f"{'ok  ' if ok else 'BAD '} {name}: {detail}")
    # 10. Fixture schema.
    import tempfile, os
    good = {f: ("x" if f != "held_out" else True) for f in FIXTURE_FIELDS}
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as fh:
        fh.write(json.dumps(good) + "\n" + json.dumps({"id": "b"}) + "\n")
        path = fh.name
    fx_fails = check_fixtures(path)
    os.unlink(path)
    ok = len(fx_fails) == 1 and "missing fields" in fx_fails[0]
    bad += not ok
    print(f"{'ok  ' if ok else 'BAD '} fixture missing fields caught: {fx_fails}")
    total = len(cases) + 1
    print(f"{'PASS' if not bad else 'FAIL'} eval_claim_check self-test "
          f"{total - bad}/{total}")
    return 0 if not bad else 1


def main(argv):
    if argv == ["--self-test"]:
        return self_test()
    if not argv or argv[0].startswith("-"):
        print(__doc__.split("Usage:")[1].strip(), file=sys.stderr)
        return 2
    unknown = [a for a in argv[1:] if a.startswith("-") and a != "--fixtures"]
    if unknown:
        print(f"unknown flags: {unknown}", file=sys.stderr); return 2
    fixtures = None
    if "--fixtures" in argv:
        i = argv.index("--fixtures")
        if i + 1 >= len(argv):
            print("--fixtures needs a path", file=sys.stderr)
            return 2
        fixtures = argv[i + 1]
    try:
        # parse_constant rejects NaN/Infinity, which json.loads would
        # otherwise accept and NaN comparisons would wave through.
        def _reject_const(c):
            raise ValueError(f"non-finite JSON constant {c}")
        data = json.loads(Path(argv[0]).read_text(),
                          parse_constant=_reject_const)
    except (OSError, ValueError) as e:
        print(f"FAIL cannot read results: {e}")
        return 2
    report, fails = run(data, fixtures)
    print(json.dumps(report, indent=2))
    for f in fails:
        print(f"FAIL {f}")
    if fails:
        return 1
    print(f"PASS eval claims honest: {report['eligible']}/{report['tasks']} "
          f"tasks eligible for pass^{report['k']}, "
          f"excluded={report['excluded']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
