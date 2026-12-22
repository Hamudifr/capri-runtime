#!/usr/bin/env python3
"""Append one real skill use+verdict. Refuses verdict-less success inflation / synthetic.
Failures are root-caused: re-observing an already-open defect increments its
observation count, not the distinct-failure count. Recurrence after resolved_by
is set is the true repeat mistake (recurrences++, cause reopens).
Resolving a cause never awards a success or verdict (no self-awarded verdicts).
Ledger integrity: duplicate JSON keys (ledger IDs) are REJECTED on load, never
silently last-line-wins. Skill/root-cause aliases (case, '_'/' '/'-' variants,
e.g. capri_learning, Pre-Delivery-Surface-Check) resolve to the one existing
identity (ledger key or skill dir, e.g. pre_delivery_surface_check); a ledger
already split across alias variants is rejected, not silently merged/picked.
Verdict attribution (2026-12-22): a verdict is recorded at source as
verdict_records[{by,date,result,skill,evidence,evidence_ref?}] -- aggregate
counts alone lost who/when, which the promotion gate (verdict{by,date,result}
+ real_uses[{date,task,outcome}]) needs. --verdict therefore REQUIRES
--verdict-by (no anonymous verdicts); --verdict-date defaults to the local
recording date (pass it explicitly when logging a verdict given earlier;
future dates refuse). Optional --task additionally appends a gate-shaped
real_uses[{date,task,outcome,evidence}] entry; without --task no real_use
is fabricated. Legacy entries without these lists parse unchanged and are
never backfilled -- their by/date were not recorded and must not be invented.
result stays positive|negative|refine (a use verdict, NOT a promotion
approval). Hamudi's plain chat words on a real task ARE the verdict
(lane04 2026-12-22): --verdict good|bad|refine is accepted and stored
canonically (good->positive, bad->negative, refine->refine). Capri does
the recording herself (--verdict-by hamudi --task "...", hash computed by
the CLI); Hamudi never fills a form. "refine" = real use, needs change:
counted as a verdict, never positive, contradicts neither outcome, and
holds the promotion label at the gate until a newer good. Never invent a
hamudi verdict: no chat word from him, no --verdict-by hamudi.
Verdict policy (lane19 2026-12-22): --verdict-by must be exactly hamudi,
capri-self, or external:<name> (name non-empty, <=80 chars total); anything
else refuses. Only hamudi/external:* decide promotion at the gate;
capri-self is recorded honestly and never promotes. The verdict record
carries skill_md_sha256 (sha256 of the skill's SKILL.md bytes at record
time, computed by the CLI; log() takes it explicitly) so the gate can
hold a verdict stale after SKILL.md changes. A verdict date before the
latest recorded real_use date refuses (it cannot judge evidence from
after itself); future dates already refuse.
Counts are validated on load and before every log: all five counts present,
ints (not bool/str), >=0, uses=successes+failures,
0<=positive_verdicts<=verdicts<=uses; evidence/evidence_keys/failure_causes
shapes checked (len(evidence)<=uses: legacy aggregate uses may exceed the
evidence list, never the reverse). Replay dedup: each counted record stores
evidence_keys += sha256(canonical [skill,outcome,verdict,root_cause,
whitespace-normalized evidence]); re-logging the same record raises
DuplicateRecord before any mutation (CLI: prints duplicate, exit 0, no write).
Pre-patch evidence strings carry no outcome/verdict, so an exact match against
a legacy (key-less) evidence entry for the same skill is also a duplicate.
Tradeoff: two genuinely distinct uses with identical evidence text count once
-- evidence must say what actually happened, distinctly.
gate_evidence() is the only translation to gate vocabulary (pass/reject).
Usage: fitness_log.py <skill> success --evidence "..." --verdict good|bad|refine|positive|negative --verdict-by hamudi|capri-self|external:<name> [--verdict-date YYYY-MM-DD] [--evidence-ref <ref>] [--task "..."]
       fitness_log.py <skill> failure --evidence "..." --root-cause <id> [--verdict bad|refine|negative --verdict-by <who>]
       fitness_log.py --resolve <skill> <root-cause-id> --resolved-by "<fix evidence>"
       fitness_log.py --self-test"""
import datetime, fcntl, hashlib, json, os, pathlib, re, stat, sys, tempfile, time
class DuplicateRecord(ValueError):
    """Same content-hash record already counted; replay is a no-op, not a use."""
# Anchored to __file__, never Path.home()/$HOME: a redirectable HOME let a
# caller point the ledger + skill check at a fake tree and log fabricated
# verdicts there (lane19 risk 8, 2026-12-22). Layout:
# <HOME>/workspace/tools/genesis/fitness_log.py; a copy elsewhere anchors
# to its own tree (ledger then missing -> REFUSED, never a fresh one).
_FILE = pathlib.Path(__file__).resolve()
try:
    WS = _FILE.parents[2]  # genesis/ -> tools/ -> workspace/
except IndexError:  # too shallow to be the real layout: fail closed
    WS = _FILE.parent
P = WS / "tools/skill-data/capri-evolution/fitness.json"
SKILLS = WS / "custom-skills"
def canonical_id(name):
    """Alias-normal form: lower, '_'/' '/'-' runs -> single '-'. Rejects junk/paths."""
    if not isinstance(name, str): raise ValueError(f"invalid id {name!r}")
    c = re.sub(r"[-_\s]+", "-", name.strip().lower()).strip("-")
    if not c or not re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", c):
        raise ValueError(f"invalid id {name!r} (want letters/digits with - _ or space separators)")
    return c
def _resolve_identity(name, existing, kind="skill"):
    """Return the existing key `name` aliases, else its canonical form.
    >1 existing alias variants = split identity: reject, never pick one."""
    c = canonical_id(name)
    hits = sorted({k for k in existing if canonical_id(k) == c}) if existing else []
    if len(hits) > 1: raise ValueError(f"split {kind} identity {sorted(hits)}: merge manually, refusing to pick one")
    return hits[0] if hits else c
def _valid_date(v):
    if not isinstance(v, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", v): return False
    try: datetime.date.fromisoformat(v); return True
    except ValueError: return False
_VERDICT_BY = re.compile(r"^(hamudi|capri-self|external:\S.*)$")
def valid_verdict_by(by):
    """lane19 policy: hamudi | capri-self | external:<name>, name non-empty.
    Only hamudi/external:* decide promotion; capri-self never does."""
    return isinstance(by, str) and len(by) <= 80 and bool(_VERDICT_BY.match(by))
def _check_verdict_fields(by, date, today=None):
    """Validate attribution; return the date to record (default: recording day)."""
    if not by or not str(by).strip(): raise ValueError("verdict requires --verdict-by hamudi|capri-self|external:<name> (no anonymous verdicts; by/date were the lost fields)")
    by = str(by).strip()
    if not valid_verdict_by(by): raise ValueError(f"verdict-by {by!r} invalid: must be 'hamudi', 'capri-self' or 'external:<name>' (<=80 chars)")
    date = date or (today or datetime.date.today()).isoformat()
    if not _valid_date(date): raise ValueError(f"verdict date {date!r} not a valid YYYY-MM-DD date")
    if date > (today or datetime.date.today()).isoformat(): raise ValueError(f"verdict date {date} is in the future")
    return by, date
def skill_md_sha256(skill):
    """sha256 hex of SKILLS/<skill>/SKILL.md raw bytes, or None if absent.
    Binds a verdict to the exact SKILL.md judged (gate holds it stale
    after edits). Read-only."""
    p = SKILLS / skill / "SKILL.md"
    if not p.is_file(): return None
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""): h.update(chunk)
    return h.hexdigest()
def _validate_records(key, entry):
    """Structured records, when present, must be well-formed and belong to
    this skill. Absent (legacy) is fine; counts may exceed records (legacy
    verdicts have no record and none is invented for them)."""
    recs = entry.get("verdict_records")
    if recs is not None:
        if not isinstance(recs, list): raise ValueError(f"{key!r} verdict_records is not a list")
        for r in recs:
            if not isinstance(r, dict) or set(r) - {"by","date","result","skill","evidence","evidence_ref","skill_md_sha256","task"} \
               or not {"by","date","result","skill","evidence"} <= set(r):
                raise ValueError(f"{key!r} verdict_record malformed: {r!r}")
            if not valid_verdict_by(r["by"]) or not _valid_date(r["date"]) or r["result"] not in ("positive","negative","refine") \
               or canonical_id(r["skill"]) != canonical_id(key) or not isinstance(r["evidence"], str) \
               or ("task" in r and not (isinstance(r["task"], str) and r["task"].strip())) \
               or ("evidence_ref" in r and not isinstance(r["evidence_ref"], str)) \
               or ("skill_md_sha256" in r and not (isinstance(r["skill_md_sha256"], str) and re.fullmatch(r"[0-9a-f]{64}", r["skill_md_sha256"]))):
                raise ValueError(f"{key!r} verdict_record invalid: {r!r}")
    uses = entry.get("real_uses")
    if uses is not None:
        if not isinstance(uses, list): raise ValueError(f"{key!r} real_uses is not a list")
        for u in uses:
            if not isinstance(u, dict) or set(u) - {"date","task","outcome","evidence"} \
               or not {"date","task","outcome"} <= set(u) or not _valid_date(u["date"]) \
               or not str(u["task"]).strip() or u["outcome"] not in ("success","failure"):
                raise ValueError(f"{key!r} real_use invalid: {u!r}")
def gate_evidence(entry):
    """Gate-shaped view from structured records ONLY ({} fields omitted when
    absent; legacy counts never converted). positive->pass, negative->reject,
    refine->refine: a use verdict, not a promotion approval -- 'promote' is
    never emitted."""
    out = {"skill": entry.get("skill")}
    if entry.get("real_uses"): out["real_uses"] = [dict(u) for u in entry["real_uses"]]
    if entry.get("verdict_records"):
        out["verdict"] = [dict({"by": r["by"], "date": r["date"],
                           "result": {"positive": "pass", "negative": "reject",
                                      "refine": "refine"}[r["result"]],
                           "notes": r["evidence"] + (f" [{r['evidence_ref']}]" if r.get("evidence_ref") else "")},
                           **({"skill_md_sha256": r["skill_md_sha256"]}
                              if r.get("skill_md_sha256") else {}))
                          for r in entry["verdict_records"]]
    return out
def _no_dup_keys(pairs):
    obj = {}
    for k, v in pairs:
        if k in obj: raise ValueError(f"duplicate ledger id/key {k!r}: refusing last-line-wins, fix the ledger")
        obj[k] = v
    return obj
_COUNTS = ("uses", "successes", "failures", "verdicts", "positive_verdicts")
def _is_int(v): return isinstance(v, int) and not isinstance(v, bool)
def _validate_entry(key, entry):
    """Count/shape validation (lane19 risk 10). Legacy-tolerant only where the
    live ledger is: aggregate uses may exceed len(evidence); failure-cause
    observations need not sum to failures (unclassified legacy failures)."""
    for f in _COUNTS:
        if f not in entry: raise ValueError(f"{key!r} missing count {f!r}")
        if not _is_int(entry[f]) or entry[f] < 0:
            raise ValueError(f"{key!r} {f}={entry[f]!r} is not a non-negative int")
    if entry["uses"] != entry["successes"] + entry["failures"]:
        raise ValueError(f"{key!r} uses={entry['uses']} != successes+failures="
                         f"{entry['successes'] + entry['failures']}")
    if not 0 <= entry["positive_verdicts"] <= entry["verdicts"] <= entry["uses"]:
        raise ValueError(f"{key!r} need 0<=positive_verdicts<=verdicts<=uses, got "
                         f"{entry['positive_verdicts']}/{entry['verdicts']}/{entry['uses']}")
    ev = entry.get("evidence")
    if ev is not None:
        if not isinstance(ev, list) or not all(isinstance(e, str) and e.strip() for e in ev):
            raise ValueError(f"{key!r} evidence must be a list of non-empty strings")
        if len(ev) > entry["uses"]:
            raise ValueError(f"{key!r} {len(ev)} evidence strings > uses={entry['uses']}")
    keys = entry.get("evidence_keys")
    if keys is not None:
        if (not isinstance(keys, list) or len(set(keys)) != len(keys)
                or not all(isinstance(k, str) and re.fullmatch(r"[0-9a-f]{64}", k) for k in keys)):
            raise ValueError(f"{key!r} evidence_keys must be unique sha256 hex strings")
        if len(keys) > entry["uses"] or len(keys) > len(ev or []):
            raise ValueError(f"{key!r} {len(keys)} evidence_keys exceed uses/evidence")
    tok = entry.get("tokens")
    if tok is not None and (not _is_int(tok) or tok < 0):
        raise ValueError(f"{key!r} tokens={tok!r} is not None or a non-negative int")
    for f in ("first_seen", "last_used"):
        v = entry.get(f)
        if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0):
            raise ValueError(f"{key!r} {f}={v!r} is not a non-negative timestamp")
    if entry.get("first_seen") is not None and entry.get("last_used") is not None \
            and entry["first_seen"] > entry["last_used"]:
        raise ValueError(f"{key!r} first_seen > last_used")
    for rc, c in (entry.get("failure_causes") or {}).items():
        if not isinstance(c, dict): raise ValueError(f"{key!r} cause {rc!r} is not an object")
        obs, rec = c.get("observations"), c.get("recurrences", 0)
        if not _is_int(obs) or obs < 1:
            raise ValueError(f"{key!r} cause {rc!r} observations={obs!r} is not an int >=1")
        if not _is_int(rec) or not 0 <= rec <= obs:
            raise ValueError(f"{key!r} cause {rc!r} recurrences={rec!r} outside 0..observations")
        rb = c.get("resolved_by")
        if rb is not None and not (isinstance(rb, str) and rb.strip()):
            raise ValueError(f"{key!r} cause {rc!r} resolved_by must be None or non-empty string")
def _norm_evidence(evidence): return " ".join(evidence.strip().split())
def dedup_key(skill, outcome, verdict, root_cause, evidence):
    """Content hash of the canonical record. Full normalized evidence (not the
    200-char stored truncation), so records differing past char 200 differ."""
    payload = json.dumps([skill, outcome, verdict, root_cause, _norm_evidence(evidence)],
                         ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
def load_ledger(text):
    """Strict load: duplicate keys at any level, alias-split skill/cause
    identities, and inner 'skill' != outer key all reject."""
    data = json.loads(text, object_pairs_hook=_no_dup_keys)
    if not isinstance(data, dict): raise ValueError("ledger must be a JSON object keyed by skill")
    seen = {}
    for key, entry in data.items():
        c = canonical_id(key)
        if c in seen: raise ValueError(f"split skill identity {seen[c]!r} vs {key!r}: merge manually, refusing to pick one")
        seen[c] = key
        if not isinstance(entry, dict): raise ValueError(f"ledger entry {key!r} is not an object")
        inner = entry.get("skill")
        if inner is not None and canonical_id(inner) != c:
            raise ValueError(f"ledger entry {key!r} claims skill {inner!r}: identity mismatch")
        _validate_records(key, entry)
        _validate_entry(key, entry)
        causes = entry.get("failure_causes") or {}
        if not isinstance(causes, dict): raise ValueError(f"{key!r} failure_causes is not an object")
        cseen = {}
        for rc in causes:
            cc = canonical_id(rc)
            if cc in cseen: raise ValueError(f"split root-cause identity {cseen[cc]!r} vs {rc!r} for {key!r}")
            cseen[cc] = rc
    return data
def _skill(data, skill):
    return data.setdefault(skill, {"skill":skill,"uses":0,"successes":0,"failures":0,
        "verdicts":0,"positive_verdicts":0,"tokens":None,"failure_causes":{}})
def log(data, skill, outcome, evidence, verdict=None, root_cause=None,
        verdict_by=None, verdict_date=None, evidence_ref=None, task=None, today=None,
        skill_md_sha256=None):
    if outcome not in ("success","failure"): raise ValueError("outcome must be success|failure")
    if not evidence or len(evidence.strip()) < 12: raise ValueError("evidence required (>=12 chars): what actually happened")
    # Hamudi's chat words are the verdict (lane04): good/bad/refine store
    # canonically; positive/negative keep working for existing callers.
    verdict = {"good": "positive", "bad": "negative"}.get(verdict, verdict)
    if outcome == "success" and not verdict: raise ValueError("success requires --verdict good|bad|refine (no verdict-less inflation)")
    if verdict and verdict not in ("positive","negative","refine"): raise ValueError("verdict good|bad|refine (or positive|negative)")
    if not verdict and (verdict_by or verdict_date or skill_md_sha256): raise ValueError("--verdict-by/--verdict-date/skill_md_sha256 without --verdict would imply a verdict that was not given")
    if skill_md_sha256 is not None and not (isinstance(skill_md_sha256, str) and re.fullmatch(r"[0-9a-f]{64}", skill_md_sha256)):
        raise ValueError("skill_md_sha256 must be 64 lowercase hex chars (sha256 of SKILL.md)")
    if evidence_ref is not None and not str(evidence_ref).strip(): raise ValueError("evidence_ref must be non-empty when given")
    if task is not None and not str(task).strip(): raise ValueError("task must be non-empty when given")
    if verdict: verdict_by, verdict_date = _check_verdict_fields(verdict_by, verdict_date, today)
    if (outcome=="success" and verdict=="negative") or (outcome=="failure" and verdict=="positive"): raise ValueError("outcome/verdict contradiction")
    if outcome == "failure" and not root_cause: raise ValueError("failure requires --root-cause <id> (distinct defects, not raw counts)")
    skill = _resolve_identity(skill, data.keys())
    existing = data.get(skill)
    if existing is not None:
        _validate_entry(skill, existing)  # never increment malformed counts
        _validate_records(skill, existing)
        if verdict:  # a verdict cannot judge evidence dated after itself
            prior = [u["date"] for u in existing.get("real_uses") or []]
            if prior and verdict_date < max(prior):
                raise ValueError(f"verdict date {verdict_date} predates latest recorded real_use {max(prior)} for {skill}")
    causes0 = (existing or {}).get("failure_causes") or {}
    if outcome == "failure":
        root_cause = _resolve_identity(root_cause, causes0.keys(), "root-cause")
    key = dedup_key(skill, outcome, verdict, root_cause if outcome == "failure" else None, evidence)
    if existing is not None:
        keys = existing.get("evidence_keys") or []
        ev = existing.get("evidence") or []
        # Legacy (pre-patch) evidence has no key/outcome; keys append in parallel
        # with evidence, so the key-less prefix is the legacy part. Exact match
        # there (stored form is strip()[:200]) is a replay of a counted record.
        legacy = ev[:len(ev) - len(keys)] if len(ev) >= len(keys) else []
        if key in keys or _norm_evidence(evidence.strip()[:200]) in [_norm_evidence(e) for e in legacy]:
            raise DuplicateRecord(f"duplicate record for {skill} key={key[:12]}: already counted, not counting again")
    s = _skill(data, skill); s["skill"] = skill
    s.setdefault("first_seen", time.time()); s["last_used"] = time.time()
    s["uses"] += 1; s["successes" if outcome=="success" else "failures"] += 1
    if verdict:
        s["verdicts"] += 1
        if verdict == "positive": s["positive_verdicts"] += 1
    if outcome == "failure":
        causes = s.setdefault("failure_causes", {})
        c = causes.setdefault(root_cause, {"observations":0,"resolved_by":None,"recurrences":0})
        c["observations"] += 1
        if c.get("resolved_by"):  # recurrence after fix = true repeat mistake
            c["recurrences"] = c.get("recurrences",0) + 1
            c["last_recurrence_evidence"] = evidence.strip()[:200]
            c["resolved_by"] = None  # reopened; history preserved in recurrences
    s.setdefault("evidence", []).append(evidence.strip()[:200])
    s.setdefault("evidence_keys", []).append(key)
    if verdict:  # attribution at source; counts above stay the aggregate view
        rec = {"by": verdict_by, "date": verdict_date, "result": verdict,
               "skill": skill, "evidence": evidence.strip()[:200]}
        if task: rec["task"] = str(task).strip()[:200]  # verdict binds task+skill+hash
        if evidence_ref: rec["evidence_ref"] = str(evidence_ref).strip()[:300]
        if skill_md_sha256: rec["skill_md_sha256"] = skill_md_sha256
        s.setdefault("verdict_records", []).append(rec)
    if task:  # gate-shaped real use; date = verdict date or recording day
        s.setdefault("real_uses", []).append(
            {"date": verdict_date or (today or datetime.date.today()).isoformat(),
             "task": str(task).strip()[:200], "outcome": outcome,
             "evidence": evidence.strip()[:200]})
    return s
def resolve(data, skill, root_cause, resolved_by):
    if not resolved_by or len(resolved_by.strip()) < 12: raise ValueError("resolved-by evidence required (>=12 chars)")
    skill = _resolve_identity(skill, data.keys())
    s = data.get(skill)
    if not s: raise ValueError(f"unknown root cause {root_cause} for {skill}")
    _validate_entry(skill, s)
    root_cause = _resolve_identity(root_cause, (s.get("failure_causes") or {}).keys(), "root-cause")
    if root_cause not in s.get("failure_causes", {}): raise ValueError(f"unknown root cause {root_cause} for {skill}")
    c = s["failure_causes"][root_cause]
    if c.get("resolved_by"): raise ValueError("already resolved; a new failure is a recurrence, log it as failure")
    c["resolved_by"] = resolved_by.strip()[:200]
    return c  # deliberately no success/verdict awarded
def _arg(a, flag): return a[a.index(flag)+1] if flag in a else None
def _known_skill_dirs():
    # Same live-skill definition as fitness_check/quality/gap_scan: _template
    # and other _/. dirs are not skills, else logging one creates a phantom
    # record outside the fitness denominator.
    return [p.name for p in SKILLS.iterdir() if p.is_dir()
            and not p.name.startswith(("_", ".")) and (p/"SKILL.md").is_file()] if SKILLS.is_dir() else []
def _atomic_write(path, text):
    """Temp file in same dir + fsync + os.replace + dir fsync: a crash
    mid-write leaves the old ledger intact, never a truncated history
    (lane19 risk 11). Mode of the existing ledger is preserved."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as fh:
            fh.write(text); fh.flush(); os.fsync(fh.fileno())
        os.chmod(tmp, stat.S_IMODE(path.stat().st_mode))
        os.replace(tmp, path)
    except BaseException:
        try: os.unlink(tmp)
        except OSError: pass
        raise
    dfd = os.open(path.parent, os.O_RDONLY)
    try: os.fsync(dfd)
    finally: os.close(dfd)
def main():
    a = sys.argv[1:]
    if a == ["--self-test"]:  # sole arg only: anywhere-in-argv hijacked real logs (risk 11)
        d = {}
        for fn in (lambda: log(d,"x","success","real task done well"),
                   lambda: log(d,"x","failure",""),
                   lambda: log(d,"x","failure","defect seen in slice one")):  # no root cause
            try: fn(); print("self-test FAIL accepted invalid"); return 1
            except ValueError: pass
        log(d,"x","success","real task, user approved","positive",verdict_by="hamudi",verdict_date="2026-12-22",evidence_ref="memory/2026-12-22.md",task="self-test task",today=__import__("datetime").date(2026,12,22))
        # same open defect observed 7 times = 1 distinct cause, 7 observations
        for i in range(7): log(d,"capri-learning","failure",f"hot budget fail slice {i}",root_cause="hot-memory-budget")
        causes = d["capri-learning"]["failure_causes"]
        assert len(causes)==1 and causes["hot-memory-budget"]["observations"]==7
        resolve(d,"capri-learning","hot-memory-budget","cleanup landed, health 9/9 PASS re-run")
        assert d["capri-learning"]["successes"]==0 and d["capri-learning"]["verdicts"]==0  # no self-award
        # recurrence after fix reopens and counts as repeat mistake
        log(d,"capri-learning","failure","hot budget fail again after fix",root_cause="hot-memory-budget")
        c = causes["hot-memory-budget"]
        assert c["recurrences"]==1 and c["resolved_by"] is None and c["observations"]==8
        # duplicate ledger IDs reject (top-level and nested), never last-line-wins
        for bad in ('{"capri-learning":{"uses":1},"capri-learning":{"uses":99}}',
                    '{"s":{"uses":1,"uses":99}}',
                    '{"capri-learning":{},"capri_learning":{}}',          # alias-split identity
                    '{"capri-learning":{"skill":"capri-operations"}}',     # inner/outer mismatch
                    '{"s":{"failure_causes":{"a-b":{},"a_b":{}}}}'):      # alias-split cause
            try: load_ledger(bad); print("self-test FAIL accepted", bad); return 1
            except ValueError: pass
        assert load_ledger('{"capri-learning":{"skill":"capri-learning","uses":1,"successes":1,"failures":0,"verdicts":1,"positive_verdicts":1}}')["capri-learning"]["uses"]==1
        # count/shape validation: malformed ledgers reject, never increment
        for bad in ('{"s":{"uses":-5,"successes":99,"failures":0,"verdicts":99,"positive_verdicts":99}}',
                    '{"s":{"uses":1,"successes":1,"failures":1,"verdicts":0,"positive_verdicts":0}}',
                    '{"s":{"uses":1,"successes":1,"failures":0,"verdicts":5,"positive_verdicts":9}}',
                    '{"s":{"uses":"3","successes":3,"failures":0,"verdicts":0,"positive_verdicts":0}}',
                    '{"s":{"uses":1,"successes":true,"failures":0,"verdicts":0,"positive_verdicts":0}}',
                    '{"s":{"uses":1,"successes":1,"failures":0,"verdicts":1}}',
                    '{"s":{"uses":1,"successes":1,"failures":0,"verdicts":1,"positive_verdicts":1,"evidence":"nope"}}',
                    '{"s":{"uses":0,"successes":0,"failures":0,"verdicts":0,"positive_verdicts":0,"evidence":["one evidence string"]}}',
                    '{"s":{"uses":1,"successes":0,"failures":1,"verdicts":0,"positive_verdicts":0,"failure_causes":{"a":{"observations":0,"recurrences":0,"resolved_by":null}}}}'):
            try: load_ledger(bad); print("self-test FAIL accepted malformed", bad); return 1
            except ValueError: pass
        # replay dedup: same record twice counts once; distinct counts twice
        d3 = {}
        log(d3,"x","success","real task, user approved","positive",verdict_by="hamudi")
        for replay in ("real task, user approved", "  real task,   user approved "):
            try: log(d3,"x","success",replay,"positive",verdict_by="hamudi"); print("self-test FAIL replay counted"); return 1
            except DuplicateRecord: pass
        assert d3["x"]["uses"]==1 and d3["x"]["positive_verdicts"]==1 and len(d3["x"]["evidence_keys"])==1
        log(d3,"x","success","different real task, user approved","positive",verdict_by="hamudi")
        assert d3["x"]["uses"]==2 and len(set(d3["x"]["evidence_keys"]))==2
        log(d3,"x","failure","defect seen in slice one",root_cause="bad-thing")
        try: log(d3,"x","failure","defect seen in slice one",root_cause="Bad_Thing"); print("self-test FAIL failure replay"); return 1
        except DuplicateRecord: pass
        assert d3["x"]["failure_causes"]["bad-thing"]["observations"]==1 and d3["x"]["failures"]==1
        # legacy key-less evidence: exact replay of a pre-patch record dedups
        d4 = {"x":{"skill":"x","uses":5,"successes":5,"failures":0,"verdicts":5,"positive_verdicts":5,
                   "evidence":["legacy real task, user approved"],"failure_causes":{}}}
        try: log(d4,"x","success","legacy real task, user approved","positive",verdict_by="hamudi"); print("self-test FAIL legacy replay"); return 1
        except DuplicateRecord: pass
        assert d4["x"]["uses"]==5
        log(d4,"x","success","new distinct task, user approved","positive",verdict_by="hamudi")
        assert d4["x"]["uses"]==6 and len(d4["x"]["evidence_keys"])==1
        # aliases merge into the one existing identity (skill + root cause)
        d2 = {"pre_delivery_surface_check":{"skill":"pre_delivery_surface_check","uses":0,"successes":0,
              "failures":0,"verdicts":0,"positive_verdicts":0,"failure_causes":{"Wrong_Surface":{"observations":1,"resolved_by":None,"recurrences":0}}}}
        log(d2,"Pre-Delivery Surface-Check","failure","audited the wrong surface again",root_cause="wrong-surface")
        assert list(d2)==["pre_delivery_surface_check"] and d2["pre_delivery_surface_check"]["uses"]==1
        assert list(d2["pre_delivery_surface_check"]["failure_causes"])==["Wrong_Surface"]
        assert d2["pre_delivery_surface_check"]["failure_causes"]["Wrong_Surface"]["observations"]==2
        resolve(d2,"pre_delivery_surface_check","WRONG_SURFACE","surface check now resolves goal first, verified")
        # new skill via alias spelling is stored canonically; junk ids reject
        log(d2,"Capri_Learning","success","real task, user approved","positive",verdict_by="hamudi")
        assert "capri-learning" in d2
        for junk in ("../capri-learning","capri/learning","", "capri..learning"):
            try: log(d2,junk,"success","real task, user approved","positive",verdict_by="hamudi"); print("self-test FAIL junk",junk); return 1
            except ValueError: pass
        assert not any(s.startswith(("_", ".")) for s in _known_skill_dirs())  # _template is not a live skill
        # verdict attribution: record round-trips, gate view is schema-shaped,
        # anonymous/future/by-without-verdict refuse, legacy entry untouched
        rec = d["x"]["verdict_records"][0]
        assert rec == {"by":"hamudi","date":"2026-12-22","result":"positive","skill":"x",
                       "task":"self-test task",
                       "evidence":"real task, user approved","evidence_ref":"memory/2026-12-22.md"}, rec
        assert d["x"]["real_uses"] == [{"date":"2026-12-22","task":"self-test task",
                                        "outcome":"success","evidence":"real task, user approved"}]
        assert gate_evidence(d["x"])["verdict"][0]["result"] == "pass"
        assert "verdict_records" not in d["capri-learning"]  # failures w/o verdict: nothing invented
        import datetime as _dt
        for fn in (lambda: log({},"y","success","real task, user approved","positive"),
                   lambda: log({},"y","success","real task, user approved","positive",verdict_by="hamudi",verdict_date="2026-12-23",today=_dt.date(2026,12,22)),
                   lambda: log({},"y","failure","defect seen in slice one",root_cause="r",verdict_by="hamudi"),
                   lambda: load_ledger('{"s":{"uses":1,"successes":1,"failures":0,"verdicts":1,"positive_verdicts":1,"verdict_records":[{"by":"hamudi","date":"2026-13-01","result":"positive","skill":"s","evidence":"e"}]}}'),
                   lambda: load_ledger('{"s":{"uses":1,"successes":1,"failures":0,"verdicts":1,"positive_verdicts":1,"verdict_records":[{"by":"hamudi","date":"2026-12-22","result":"positive","skill":"other","evidence":"e"}]}}'),
                   # lane19: bad by / empty external / bad hash refuse at source + load
                   lambda: log({},"y","success","real task, user approved","positive",verdict_by="self-test"),
                   lambda: log({},"y","success","real task, user approved","positive",verdict_by="external:"),
                   lambda: log({},"y","success","real task, user approved","positive",verdict_by="hamudi",skill_md_sha256="xyz"),
                   lambda: log({},"y","failure","defect seen in slice one",root_cause="r",skill_md_sha256="0"*64),
                   lambda: load_ledger('{"s":{"uses":1,"successes":1,"failures":0,"verdicts":1,"positive_verdicts":1,"verdict_records":[{"by":"capri","date":"2026-12-22","result":"positive","skill":"s","evidence":"e"}]}}')):
            try: fn(); print("self-test FAIL accepted unattributed/invalid verdict"); return 1
            except ValueError: pass
        assert load_ledger(json.dumps(d))["x"]["verdict_records"] == d["x"]["verdict_records"]
        # lane19: capri-self + external record honestly; hash binds + round-trips to gate view
        d5 = {}
        log(d5,"y","success","self judged real task done","positive",verdict_by="capri-self",verdict_date="2026-12-22",today=_dt.date(2026,12,22),skill_md_sha256="a"*64)
        log(d5,"y","success","externally judged real task","positive",verdict_by="external:lane19-tester",verdict_date="2026-12-22",today=_dt.date(2026,12,22),skill_md_sha256="b"*64)
        assert [r["by"] for r in d5["y"]["verdict_records"]] == ["capri-self","external:lane19-tester"]
        assert gate_evidence(d5["y"])["verdict"][1]["skill_md_sha256"] == "b"*64
        assert load_ledger(json.dumps(d5))["y"]["verdict_records"] == d5["y"]["verdict_records"]
        # verdict predating latest recorded real_use refuses
        d6 = {}
        log(d6,"z","success","real task, user approved","positive",verdict_by="hamudi",verdict_date="2026-12-22",task="dated task",today=_dt.date(2026,12,22))
        try: log(d6,"z","success","another real task approved","positive",verdict_by="hamudi",verdict_date="2026-12-21",today=_dt.date(2026,12,22)); print("self-test FAIL verdict before real_use"); return 1
        except ValueError: pass
        # lane04: Hamudi chat words good/bad/refine record canonically,
        # task+skill+hash bound in the verdict record; refine counts as a
        # verdict, never positive, fits either outcome; gate view keeps it.
        d7 = {}
        log(d7,"capri-persona","success","hamudi said good on the real reply","good",verdict_by="hamudi",verdict_date="2026-12-22",task="chat reply task",today=_dt.date(2026,12,22),skill_md_sha256="c"*64)
        log(d7,"capri-persona","success","hamudi said refine the tone here","refine",verdict_by="hamudi",verdict_date="2026-12-22",task="chat reply task 2",today=_dt.date(2026,12,22),skill_md_sha256="c"*64)
        log(d7,"capri-persona","failure","hamudi said bad, jargon dump again","bad",root_cause="jargon",verdict_by="hamudi",verdict_date="2026-12-22",task="status report",today=_dt.date(2026,12,22),skill_md_sha256="c"*64)
        e7 = d7["capri-persona"]
        assert [r["result"] for r in e7["verdict_records"]] == ["positive","refine","negative"]
        assert e7["verdicts"]==3 and e7["positive_verdicts"]==1 and e7["uses"]==3
        assert e7["verdict_records"][1]["task"]=="chat reply task 2" and e7["verdict_records"][1]["skill_md_sha256"]=="c"*64
        assert [v["result"] for v in gate_evidence(e7)["verdict"]] == ["pass","refine","reject"]
        assert load_ledger(json.dumps(d7))["capri-persona"]["verdict_records"] == e7["verdict_records"]
        # replay of the same chat verdict (alias spelling) still dedups
        try: log(d7,"capri-persona","success","hamudi said good on the real reply","positive",verdict_by="hamudi"); print("self-test FAIL good/positive replay"); return 1
        except DuplicateRecord: pass
        for fn in (lambda: log({},"y","success","real task done here ok","meh",verdict_by="hamudi"),
                   lambda: log({},"y","success","real task done here ok","bad",verdict_by="hamudi"),
                   lambda: log({},"y","failure","real task failed here","good",root_cause="r",verdict_by="hamudi")):
            try: fn(); print("self-test FAIL accepted bad chat verdict"); return 1
            except ValueError: pass
        ok = d["x"]["uses"]==1 and d["x"]["verdicts"]==1
        print("self-test", "PASS" if ok else "FAIL"); return 0 if ok else 1
    if not P.is_file(): print(f"REFUSED: ledger missing {P} (not creating a fresh one over history)"); return 1
    try:
        # Lock a stable sidecar, not P itself: atomic replace swaps P's
        # inode, so flock(P) would not serialize a waiter that opened the
        # old inode. Lock across read-modify-write: no lost update.
        with P.with_name(P.name + ".lock").open("a+") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            data = load_ledger(P.read_text())
            raw = a[a.index("--resolve")+1] if "--resolve" in a else (a[0] if a else "")
            if not raw: print(__doc__); return 2
            # alias -> existing ledger key, else -> real skill dir name, else canonical
            skill = _resolve_identity(raw, list(data) + _known_skill_dirs())
            if not (SKILLS/skill/"SKILL.md").is_file():
                print(f"REFUSED: phantom skill refused {raw} -> {skill} (no SKILL.md)"); return 1
            if "--resolve" in a:
                rc = a[a.index("--resolve")+2]
                c = resolve(data, skill, rc, _arg(a,"--resolved-by") or "")
                out = f"resolved {skill}/{rc} observations={c['observations']} recurrences={c.get('recurrences',0)} (no verdict awarded)"
            else:
                if len(a) < 2: print(__doc__); return 2
                try:
                    s = log(data, skill, a[1], _arg(a,"--evidence") or "", _arg(a,"--verdict"), _arg(a,"--root-cause"),
                            verdict_by=_arg(a,"--verdict-by"), verdict_date=_arg(a,"--verdict-date"),
                            evidence_ref=_arg(a,"--evidence-ref"), task=_arg(a,"--task"),
                            skill_md_sha256=skill_md_sha256(skill) if _arg(a,"--verdict") else None)
                except DuplicateRecord as e:
                    print(f"duplicate {skill}: {e} (idempotent replay, ledger unchanged)"); return 0
                out = f"logged {skill} uses={s['uses']} successes={s['successes']} failures={s['failures']} verdicts={s['verdicts']} key={s['evidence_keys'][-1][:12]} causes={s.get('failure_causes',{})}"
            _atomic_write(P, json.dumps(data, indent=1, sort_keys=True))
    except (ValueError, IndexError) as e: print(f"REFUSED: {e}"); return 1
    print(out); return 0
if __name__ == "__main__": sys.exit(main())
