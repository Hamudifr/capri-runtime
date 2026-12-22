#!/usr/bin/env python3
"""Sunset candidates: zero-use / stale / verdict-negative -> PROPOSALS only, never deletes.

Age honesty (the mtime flaw): SKILL.md mtime is last-touch, not creation or
last use. A bulk install/copy/format resets every clock at once (2026-12-20:
67/100 skills share an mtime within 60s, all 100 <1d), so "young mtime"
proves nothing. mtime-age is only a LOWER bound on true age:
  mtime-age > stale_days  -> definitely old, proposal is sound
  mtime-age <= stale_days -> age UNKNOWN (may be old, recently touched)
Known age comes from first_seen stamps (sunset-state.json, written only with
explicit --stamp) or fitness first_seen/last_used when fitness_log records
them. Stamping starts an honest clock that touches cannot reset.

Gatekeeper exemption: state may carry a reserved "_exempt" object,
{skill: {"reason": str, "review_by": epoch-or-ISO}}. It suppresses ONLY the
zero-use age-archive proposal (routers/gates/safety/spend locks whose
zero-record is a recording gap, not disuse) and reports the skill as watch
with the reason. It never suppresses verdict-negative or stale-used review,
and it lapses at review_by (unparseable review_by = already lapsed, fail
closed) so exemption must be re-justified, never permanent immunity.
Exemption is not merge immunity: a deliberate, gated merge may still
consolidate an exempt skill into its owner.

Stamp validation (fail closed): every stamp this tool trusts — first_seen
(state or fitness), last_used, SKILL.md mtime, exemption review_by — must
be a finite, non-bool number/ISO date, > 0, and not in the future beyond
1d clock-skew tolerance; review_by may be at most 90d out. A future /
NaN / Inf / forged stamp is INVALID, never "known young" / "recently
used" / "exempt": it is ignored in favour of the next honest clock
(fitness first_seen, then mtime lower bound), flagged in the proposal
text, and --stamp repairs it in place. Valid stamps are never overwritten,
so repair cannot reset an honest clock. Without this, one stamp dated
year 9999 evaded sunset forever.
Usage: sunset_review.py [--self-test] [--stamp] [--stale-days N]
       [--fitness PATH] [--skills-dir PATH] [--state PATH] [--now EPOCH]"""
import json, math, pathlib, sys, time
WS = pathlib.Path.home() / "workspace"
DAY = 86400
SKEW = DAY            # future tolerance: clock skew / naive-ISO timezone shift
MAX_EXEMPT_DAYS = 90  # review_by further out = forged/permanent, treated lapsed

def _ts(v):
    """Finite epoch float from epoch number or ISO date/datetime, else None.
    Bool is not a stamp (True == epoch 1); NaN/Inf (which Python's json
    happily loads) are not stamps either — both used to evade forever."""
    if isinstance(v, bool): return None
    if isinstance(v, (int, float)):
        f = float(v)
        return f if math.isfinite(f) else None
    if isinstance(v, str):
        try:
            import datetime
            f = datetime.datetime.fromisoformat(v.replace("Z", "+00:00")).timestamp()
        except (ValueError, OverflowError, OSError): return None
        return f if math.isfinite(f) else None
    return None

def _past_ts(v, now):
    """Valid past stamp, else None: finite, > 0, not future beyond SKEW.
    None means absent OR invalid/forged — callers that must distinguish
    check `v is not None` themselves. Never returns a future clock, so an
    invalid stamp can only lose its evasion, never gain one."""
    t = _ts(v)
    return t if t is not None and 0 < t <= now + SKEW else None

def _exemption(exempt, skill, now):
    """(active, reason, review_by_ts) for a gatekeeper exemption entry.
    Entry is {"reason":..., "review_by":...} or a bare reason string
    (no expiry stated -> treated as lapsed: immunity must carry a date)."""
    e = exempt.get(skill) if isinstance(exempt, dict) else None
    if e is None: return None
    if isinstance(e, str): e = {"reason": e}
    if not isinstance(e, dict): return (False, "malformed exemption entry", None)
    reason = str(e.get("reason") or "gatekeeper (no reason recorded)")
    review_by = _ts(e.get("review_by"))
    if review_by is not None and review_by > now + MAX_EXEMPT_DAYS * DAY:
        # A review_by years out is permanent immunity wearing a date.
        return (False, f"{reason} (review_by >{MAX_EXEMPT_DAYS}d out: "
                       f"treated lapsed, re-justify with a nearer date)", review_by)
    return (review_by is not None and now <= review_by, reason, review_by)

def candidates(fitness, skills, mtimes, now, stale_days=30, first_seen=None,
               stale_used_days=90, exempt=None):
    """Return [(skill, category, why)]; category in
    propose-archive | propose-review | watch. Proposals only.
    exempt: gatekeeper exemptions (see module docstring); they suppress
    only the zero-use age-archive proposal below, never the used-skill
    verdict-negative / stale-used reviews above it."""
    first_seen = first_seen if isinstance(first_seen, dict) else {}
    fitness = fitness if isinstance(fitness, dict) else {}
    mtimes = mtimes if isinstance(mtimes, dict) else {}
    out = []
    for s in skills:
        if s.startswith("_"): continue  # _template etc. are not skills
        e = fitness.get(s)
        if not isinstance(e, dict): e = None  # forged entry: unrecorded, not a crash
        uses = e.get("uses", 0) if e else 0
        if uses > 0:
            verdicts, pos = e.get("verdicts", 0), e.get("positive_verdicts", 0)
            succ, fail = e.get("successes", 0), e.get("failures", 0)
            if fail > succ and ((verdicts >= 2 and pos == 0) or
                                (verdicts >= 4 and pos / verdicts <= 0.25)):
                out.append((s, "propose-review",
                    f"verdict-negative: {pos}/{verdicts} positive, {succ} success/"
                    f"{fail} failure in {uses} uses -> propose repair-or-archive review"))
                continue
            last_raw = e.get("last_used")
            last = _past_ts(last_raw, now)
            if last_raw is not None and last is None:
                # Present but future/NaN/forged: cannot prove recent use.
                out.append((s, "propose-review",
                    "invalid/future last_used stamp (ignored, not recent use) "
                    "-> propose archive/unroute review"))
            elif last is not None and (now - last) / DAY > stale_used_days:
                out.append((s, "propose-review",
                    f"stale-used: last use {(now-last)/DAY:.0f}d ago "
                    f"(>{stale_used_days}d) -> propose archive/unroute review"))
            continue
        label = "zero-use" if e else "unrecorded (no fitness entry)"
        ex = _exemption(exempt, s, now)
        lapsed = ""
        if ex is not None:
            active, reason, review_by = ex
            if active:
                import datetime
                until = datetime.datetime.fromtimestamp(
                    review_by, datetime.timezone.utc).date().isoformat()
                out.append((s, "watch",
                    f"{label} but gatekeeper-exempt: {reason} "
                    f"(review by {until}; age-archive suppressed, "
                    f"verdict/stale review still applies)"))
                continue
            lapsed = f"; gatekeeper exemption lapsed ({reason}) — re-justify or archive"
        # Invalid/future stamps fall through to the next honest clock,
        # flagged — they never read as "known young".
        seen, bad_stamp = None, ""
        for raw in (first_seen.get(s), (e or {}).get("first_seen")):
            if raw is None: continue
            seen = _past_ts(raw, now)
            if seen is not None: break
            bad_stamp = "; invalid/future first_seen stamp ignored (--stamp repairs it)"
        if seen is not None:
            age = max(0.0, (now - seen) / DAY)
            if age > stale_days:
                out.append((s, "propose-archive",
                    f"{label} + first seen {age:.0f}d ago (>{stale_days}d, "
                    f"touch-proof clock) -> propose archive/unroute, keep evidence{lapsed}{bad_stamp}"))
            else:
                out.append((s, "watch", f"{label} (known young, first seen {age:.0f}d ago) -> watch{bad_stamp}"))
            continue
        mt_raw = mtimes.get(s, now)
        mt = _past_ts(mt_raw, now)
        if mt is None:  # future/NaN/forged mtime: tamper/clock break, not youth
            out.append((s, "propose-review",
                f"{label} + invalid/future SKILL.md mtime (ignored, not young) "
                f"-> propose review; --stamp starts an honest clock{lapsed}{bad_stamp}"))
            continue
        touch_age = max(0.0, (now - mt) / DAY)  # lower bound on true age only
        if touch_age > stale_days:
            out.append((s, "propose-archive",
                f"{label} + untouched {touch_age:.0f}d (age at least this) "
                f"-> propose archive/unroute, keep evidence{lapsed}{bad_stamp}"))
        else:
            out.append((s, "watch",
                f"{label}, age unknown (touched {touch_age:.1f}d ago; mtime is "
                f"last-touch, not creation) -> watch; --stamp starts the clock{bad_stamp}"))
    return out

def stamp_state(state, skills, fitness, now):
    """Record first_seen=now for zero-use skills lacking a VALID stamp.
    A valid stamp is never overwritten (repair cannot reset an honest
    clock); an invalid/future/forged one is replaced, or it would block
    stamping — and evade sunset — forever."""
    if _ts(now) is None or now <= 0: raise ValueError(f"invalid stamp time: {now!r}")
    fitness = fitness if isinstance(fitness, dict) else {}
    added = []
    for s in skills:
        if s.startswith("_"): continue
        if s in state and _past_ts(state[s], now) is not None: continue
        e = fitness.get(s)
        if (e if isinstance(e, dict) else {}).get("uses", 0) == 0:
            state[s] = now; added.append(s)
    return added

def _arg(a, flag, default=None):
    return a[a.index(flag) + 1] if flag in a else default

def main():
    a = sys.argv[1:]
    if "--self-test" in a:
        return self_test()
    fit_p = pathlib.Path(_arg(a, "--fitness", WS / "tools/skill-data/capri-evolution/fitness.json"))
    skills_dir = pathlib.Path(_arg(a, "--skills-dir", WS / "custom-skills"))
    state_p = pathlib.Path(_arg(a, "--state", WS / "tools/skill-data/capri-evolution/sunset-state.json"))
    now = float(_arg(a, "--now", time.time()))
    if not math.isfinite(now) or now <= 0: raise SystemExit("--now must be a finite epoch > 0")
    stale = int(_arg(a, "--stale-days", 30))
    fit = json.loads(fit_p.read_text())
    skills = sorted(p.name for p in skills_dir.iterdir() if p.is_dir() and (p / "SKILL.md").exists())
    mtimes = {s: (skills_dir / s / "SKILL.md").stat().st_mtime for s in skills}
    state = json.loads(state_p.read_text()) if state_p.exists() else {}
    if not isinstance(state, dict): state = {}  # forged state: no stamps, no exemptions
    if "--stamp" in a:  # explicit write, own state file only; never fitness/skills
        added = stamp_state(state, skills, fit, now)
        state_p.write_text(json.dumps(state, indent=1, sort_keys=True))
        print(f"stamped first_seen for {len(added)} zero-use skills -> {state_p}")
    exempt = state.get("_exempt") if isinstance(state.get("_exempt"), dict) else {}
    first_seen = {k: v for k, v in state.items() if not k.startswith("_")}
    c = candidates(fit, skills, mtimes, now, stale_days=stale,
                   first_seen=first_seen, exempt=exempt)
    by = {k: [x for x in c if x[1] == k] for k in ("propose-archive", "propose-review", "watch")}
    unknown = sum("age unknown" in w for _, _, w in by["watch"])
    n_exempt = sum("gatekeeper-exempt" in w for _, _, w in by["watch"])
    print(f"sunset proposals={len(by['propose-archive']) + len(by['propose-review'])} "
          f"(archive={len(by['propose-archive'])} review={len(by['propose-review'])}) "
          f"watch={len(by['watch'])} (age-unknown={unknown} gatekeeper-exempt={n_exempt}) "
          f"skills={len([s for s in skills if not s.startswith('_')])} "
          f"(proposals only, nothing deleted)")
    for cat in ("propose-archive", "propose-review"):
        for s, _, why in by[cat][:15]: print(f"- [{cat}] {s}: {why}")
    return 0

def self_test():
    D, now = DAY, 200 * DAY
    def one(fit, skill, mtime, **kw):
        r = candidates(fit, [skill], {skill: mtime}, now, **kw)
        return r[0][1] if r else None
    assert one({}, "a", now - 40 * D) == "propose-archive"          # old mtime: sound
    assert one({}, "a", now) == "watch"                             # touched: NOT young-known
    r = candidates({}, ["a"], {"a": now}, now)
    assert "age unknown" in r[0][2] and "unrecorded" in r[0][2]
    # touch cannot reset a stamped clock
    assert one({}, "a", now, first_seen={"a": now - 31 * D}) == "propose-archive"
    assert one({}, "a", now - 90 * D, first_seen={"a": now - 5 * D}) == "watch"
    bad = {"bad": {"uses": 4, "successes": 0, "failures": 4, "verdicts": 4, "positive_verdicts": 0}}
    assert one(bad, "bad", now) == "propose-review"                 # was invisible before
    good = {"g": {"uses": 4, "successes": 4, "failures": 0, "verdicts": 4, "positive_verdicts": 4}}
    assert one(good, "g", now - 90 * D) is None
    assert one({}, "_template", now - 90 * D) is None
    stale = {"s": {"uses": 2, "successes": 2, "failures": 0, "verdicts": 0,
                   "positive_verdicts": 0, "last_used": now - 100 * D}}
    assert one(stale, "s", now) == "propose-review"
    st = {"a": 123.0}
    assert stamp_state(st, ["a", "b", "_t"], {}, now) == ["b"] and st["a"] == 123.0
    # gatekeeper exemption: suppresses age-archive only, lapses, fail-closed
    ex = {"g": {"reason": "router", "review_by": now + 10 * D}}
    r = candidates({}, ["g"], {"g": now - 90 * D}, now,
                   first_seen={"g": now - 90 * D}, exempt=ex)
    assert r[0][1] == "watch" and "gatekeeper-exempt: router" in r[0][2], r
    ex_old = {"g": {"reason": "router", "review_by": now - D}}  # lapsed
    r = candidates({}, ["g"], {"g": now}, now,
                   first_seen={"g": now - 90 * D}, exempt=ex_old)
    assert r[0][1] == "propose-archive" and "exemption lapsed" in r[0][2], r
    for bad_entry in ("router", {"reason": "router"},  # no/unparseable date
                      {"reason": "router", "review_by": "soon"}, 42):
        r = candidates({}, ["g"], {"g": now}, now,
                       first_seen={"g": now - 90 * D}, exempt={"g": bad_entry})
        assert r[0][1] == "propose-archive", (bad_entry, r)  # never permanent
    # exemption never hides verdict-negative or stale-used review
    assert one(bad, "bad", now, exempt={"bad": {"reason": "gate",
               "review_by": now + D}}) == "propose-review"
    assert one(stale, "s", now, exempt={"s": {"reason": "gate",
               "review_by": now + D}}) == "propose-review"
    # exempt entry for a non-skill / unknown skill is inert; stamp preserves it
    st2 = {"_exempt": ex}
    assert stamp_state(st2, ["b"], {}, now) == ["b"] and st2["_exempt"] is ex
    # --- stamp validation: future/forged stamps must not evade forever ---
    for bad_ts in (now + 100 * 365 * D, "9999-01-01", float("inf"),
                   float("nan"), True, 0, -5, "soon", {}, []):
        # invalid first_seen + old mtime: falls back, still propose-archive
        r = candidates({}, ["a"], {"a": now - 90 * D}, now, first_seen={"a": bad_ts})
        assert r[0][1] == "propose-archive" and "invalid/future first_seen" in r[0][2], (bad_ts, r)
        # invalid first_seen + young mtime: age unknown, NEVER known-young
        r = candidates({}, ["a"], {"a": now}, now, first_seen={"a": bad_ts})
        assert r[0][1] == "watch" and "age unknown" in r[0][2] \
            and "known young" not in r[0][2], (bad_ts, r)
        # --stamp repairs it instead of being blocked by it forever
        st3 = {"a": bad_ts}
        assert stamp_state(st3, ["a"], {}, now) == ["a"] and st3["a"] == now, bad_ts
    # forged state stamp cannot hide a valid old fitness stamp
    fit_old = {"a": {"uses": 0, "first_seen": now - 90 * D}}
    r = candidates(fit_old, ["a"], {"a": now}, now, first_seen={"a": now + 365 * D})
    assert r[0][1] == "propose-archive" and "invalid/future" in r[0][2], r
    # within 1d skew is honest clock drift: known young, age clamped >= 0
    r = candidates({}, ["a"], {"a": now}, now, first_seen={"a": now + D // 2})
    assert r[0][1] == "watch" and "known young, first seen 0d" in r[0][2], r
    assert one({}, "a", now + D // 2) == "watch"          # mtime within skew
    # future/NaN mtime is flagged for review, not read as youth
    for bad_mt in (now + 100 * 365 * D, float("nan"), float("inf"), 0, True):
        r = candidates({}, ["a"], {"a": bad_mt}, now)
        assert r[0][1] == "propose-review" and "invalid/future" in r[0][2], (bad_mt, r)
    # future/NaN last_used cannot prove recent use; absent still inert
    for bad_last in (now + 100 * 365 * D, float("nan"), "9999-01-01", True):
        e = {"uses": 2, "successes": 2, "failures": 0, "verdicts": 0,
             "positive_verdicts": 0, "last_used": bad_last}
        r = candidates({"s": e}, ["s"], {"s": now}, now)
        assert r[0][1] == "propose-review" and "invalid/future last_used" in r[0][2], (bad_last, r)
    e = {"uses": 2, "successes": 2, "failures": 0, "verdicts": 0, "positive_verdicts": 0}
    assert one({"s": e}, "s", now) is None                # no last_used: unchanged
    assert one({"s": {**e, "last_used": now + D // 2}}, "s", now) is None  # skew ok
    # review_by capped: far-future exemption is lapsed, 90d boundary active
    for far in (now + (MAX_EXEMPT_DAYS + 1) * D, now + 100 * 365 * D,
                float("inf"), float("nan"), True):
        r = candidates({}, ["g"], {"g": now}, now, first_seen={"g": now - 90 * D},
                       exempt={"g": {"reason": "router", "review_by": far}})
        assert r[0][1] == "propose-archive" and "exemption lapsed" in r[0][2], (far, r)
    r = candidates({}, ["g"], {"g": now}, now, first_seen={"g": now - 90 * D},
                   exempt={"g": {"reason": "router",
                                 "review_by": now + MAX_EXEMPT_DAYS * D}})
    assert r[0][1] == "watch" and "gatekeeper-exempt" in r[0][2], r
    # valid stamp never overwritten by repair; used skill never stamped
    st4 = {"a": now - 5 * D}
    assert stamp_state(st4, ["a"], {}, now) == [] and st4["a"] == now - 5 * D
    st5 = {"a": now + 365 * D}
    assert stamp_state(st5, ["a"], {"a": {"uses": 1}}, now) == [] \
        and st5["a"] == now + 365 * D  # used: last_used path judges it, not stamp
    try:
        stamp_state({}, ["a"], {}, float("nan")); assert False, "nan now stamped"
    except ValueError: pass
    print("self-test PASS"); return 0

if __name__ == "__main__": sys.exit(main())
