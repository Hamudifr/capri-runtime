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
Usage: sunset_review.py [--self-test] [--stamp] [--stale-days N]
       [--fitness PATH] [--skills-dir PATH] [--state PATH] [--now EPOCH]"""
import json, pathlib, sys, time
WS = pathlib.Path.home() / "workspace"
DAY = 86400

def _ts(v):
    """Epoch float from epoch number or ISO date/datetime string, else None."""
    if isinstance(v, (int, float)): return float(v)
    if isinstance(v, str):
        try:
            import datetime
            return datetime.datetime.fromisoformat(v.replace("Z", "+00:00")).timestamp()
        except ValueError: return None
    return None

def _exemption(exempt, skill, now):
    """(active, reason, review_by_ts) for a gatekeeper exemption entry.
    Entry is {"reason":..., "review_by":...} or a bare reason string
    (no expiry stated -> treated as lapsed: immunity must carry a date)."""
    e = (exempt or {}).get(skill)
    if e is None: return None
    if isinstance(e, str): e = {"reason": e}
    if not isinstance(e, dict): return (False, "malformed exemption entry", None)
    reason = str(e.get("reason") or "gatekeeper (no reason recorded)")
    review_by = _ts(e.get("review_by"))
    return (review_by is not None and now <= review_by, reason, review_by)

def candidates(fitness, skills, mtimes, now, stale_days=30, first_seen=None,
               stale_used_days=90, exempt=None):
    """Return [(skill, category, why)]; category in
    propose-archive | propose-review | watch. Proposals only.
    exempt: gatekeeper exemptions (see module docstring); they suppress
    only the zero-use age-archive proposal below, never the used-skill
    verdict-negative / stale-used reviews above it."""
    first_seen = first_seen or {}
    out = []
    for s in skills:
        if s.startswith("_"): continue  # _template etc. are not skills
        e = fitness.get(s)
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
            last = _ts(e.get("last_used"))
            if last is not None and (now - last) / DAY > stale_used_days:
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
        seen = _ts(first_seen.get(s)) or _ts((e or {}).get("first_seen"))
        if seen is not None:
            age = (now - seen) / DAY
            if age > stale_days:
                out.append((s, "propose-archive",
                    f"{label} + first seen {age:.0f}d ago (>{stale_days}d, "
                    f"touch-proof clock) -> propose archive/unroute, keep evidence{lapsed}"))
            else:
                out.append((s, "watch", f"{label} (known young, first seen {age:.0f}d ago) -> watch"))
            continue
        touch_age = (now - mtimes.get(s, now)) / DAY  # lower bound on true age only
        if touch_age > stale_days:
            out.append((s, "propose-archive",
                f"{label} + untouched {touch_age:.0f}d (age at least this) "
                f"-> propose archive/unroute, keep evidence{lapsed}"))
        else:
            out.append((s, "watch",
                f"{label}, age unknown (touched {touch_age:.1f}d ago; mtime is "
                f"last-touch, not creation) -> watch; --stamp starts the clock"))
    return out

def stamp_state(state, skills, fitness, now):
    """Record first_seen=now for zero-use skills lacking one. Never overwrites."""
    added = []
    for s in skills:
        if s.startswith("_") or s in state: continue
        if (fitness.get(s) or {}).get("uses", 0) == 0:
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
    stale = int(_arg(a, "--stale-days", 30))
    fit = json.loads(fit_p.read_text())
    skills = sorted(p.name for p in skills_dir.iterdir() if p.is_dir() and (p / "SKILL.md").exists())
    mtimes = {s: (skills_dir / s / "SKILL.md").stat().st_mtime for s in skills}
    state = json.loads(state_p.read_text()) if state_p.exists() else {}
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
    print("self-test PASS"); return 0

if __name__ == "__main__": sys.exit(main())
