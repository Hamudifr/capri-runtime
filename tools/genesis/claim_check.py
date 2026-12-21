#!/usr/bin/env python3
"""Pre-spawn cross-AI dedup (G-006): check task fingerprint vs local claim/ledger surfaces.
Usage: claim_check.py <task words...> [--allow-partial] [--acquire|--release]
       claim_check.py --self-test
Exit contract: 0 = checked clean / claim acquired / claim released,
1 = likely duplicate (or no such claim to release), 2 = could not check
(usage error, fingerprint too short, missing core surfaces, lock or IO
failure -- always fail closed, never a silent clean). Unquoted task words
are joined -- checking only argv[1] silently truncated tasks (parallel10
scout08 #1, 2026-12-21).

--acquire closes the check-then-spawn TOCTOU (all29b, 2026-12-21: 8 parallel
checks all passed, no reservation): under an exclusive flock it re-runs the
check with live reservations as a surface, then atomically publishes a
reservation file named by the normalized-token fingerprint (temp file +
link(2) test-and-set, so readers see nothing or the complete claim). Exactly
one racer wins -- identical, homoglyph/camel/ZWSP-variant, and fuzzy
near-duplicate tasks alike; losers exit 1 naming the held claim. Plain
checks also see reservations. --release removes the fingerprint's claim
(abandoned/failed work); claims never auto-expire, so a stale claim blocks
until released -- its age/owner are printed on every refusal.

Recall fix 2026-12-21 (was 2/6 known-done probes): the old matcher needed >=60%
exact tokens on ONE line of INDEX/FETCH-CORE/20 truncated REPORTs, so paraphrase,
verb forms (wire/wired), evidence spread over lines, and work recorded only in
MEMORY/topics (e.g. chess) all missed. Now: all REPORTs + MEMORY + topics,
light stemming + synonyms, generic verbs stopped, IDF-weighted best 3-line
window or discounted whole-file coverage, >=4 matched tokens (or all if fewer).
Precision guard: common-token co-occurrence (github+notion+sync) alone no longer
flags; a hit needs breadth of matched task vocabulary, not just a high ratio.
Precision fix 2026-12-21 (blind probes 12/17 -> 17/17): whole-file coverage
flagged tokens scattered across unrelated MEMORY bullets, so evidence must now
co-occur in a 3-line window (or discounted 8-line window); synonyms canonicalize
to one token (pr/tb were dead via the len<=2 filter, repo/dup expansion inflated
need+denominator); stemming handles ies->y, yses->ysis, doubled consonants
(logging->log), and stop-checks the stem (checking==check, both stopped)."""
import unicodedata
import hashlib, math, os, pathlib, re, socket, sys, time
try:
    import fcntl
except ImportError:  # non-POSIX: --acquire fails closed, plain check works
    fcntl = None
WS = pathlib.Path.home() / "workspace"
HOME = pathlib.Path.home()
# Derived from WS (not __file__) so every copy/mirror of this tool shares one
# reservation store. No env override: a redirectable store is an evasion path.
def claim_dir():
    return WS / "tools/genesis/.claims"
STOP = {"the","a","and","to","of","for","in","on","with","capri","task","work",
        "build","copy","fix","make","create","add","update","check","improve",
        "write","plan","open","into","about","everywhere","all","new","use",
        "using","get","done","run","set","put"}
SYN = {"k8s":"kubernetes","js":"javascript","ts":"typescript","ai":"ai","ml":"ml","db":"db","pr": "pullrequest", "tb": "tablebas", "repo": "repository",
       "dup": "duplicat", "dups": "duplicat"}  # canonical: one concept, one token
def stem(w):
    if w.endswith("ss") or w.endswith("sis"):  # chess/analysis are nouns
        return w
    if w.endswith("yses") and len(w) > 6:  # analyses -> analysis
        w = w[:-4] + "ysis"
    elif w.endswith("ies") and len(w) > 4:  # studies/copies -> study/copy
        w = w[:-3] + "y"
    else:
        for suf in ("ing", "edly", "ed", "es", "s"):
            if len(w) > len(suf) + 3 and w.endswith(suf):
                w = w[:-len(suf)]
                if suf in ("ing", "ed") and len(w) > 3 and w[-1] == w[-2] \
                        and w[-1] not in "lsz":  # logging->log, running->run
                    w = w[:-1]
                break
    if len(w) > 3 and w.endswith("e"):
        w = w[:-1]
    return w
# Cyrillic/Greek/Latin confusables -> Latin (evasion fix 2026-12-21, queue-cap5
# security rank 1): mixed-script homoglyphs must fold to the ASCII fingerprint.
# Denylist, not language support: unmapped scripts still evade (dedup, not a
# security boundary).
CONF = str.maketrans({
    "а":"a","е":"e","о":"o","р":"p","с":"c","у":"y","х":"x","к":"k","м":"m",
    "н":"h","т":"t","в":"b","ѕ":"s","і":"i","ј":"j","һ":"h","ԁ":"d",
    "α":"a","β":"b","ε":"e","η":"n","ι":"i","κ":"k","μ":"u","ν":"v","ο":"o",
    "ρ":"p","τ":"t","υ":"u","χ":"x","ω":"w","ϲ":"c","ɑ":"a","ɡ":"g","ı":"i"})
def _tokens_one(t):
    t=unicodedata.normalize("NFKD", unicodedata.normalize("NFC", t).casefold().translate(CONF).replace("ß","ss").replace("ä","ae").replace("ö","oe").replace("ü","ue"))
    t="".join(c for c in t if not unicodedata.combining(c))
    words = re.findall(r"[^\W_]+", t, flags=re.UNICODE)
    out = set()
    paired = any(a == "pull" and b == "request" for a, b in zip(words, words[1:]))
    if paired:
        out.add("pullrequest")
    for w in words:
        if paired and w in ("pull", "request"):
            continue
        if w in SYN:
            out.add(SYN[w]); continue
        s = stem(w)
        if (len(w) <= 2 and w not in ("ai","ml","db","go")) or w in STOP or s in STOP:
            continue
        out.add(s)
    return out
def tokens(t):
    # Evasion handling: NFKC first (fullwidth/ligature, so fullwidth camel
    # still splits). Cf format chars (ZWSP/ZWNJ/BOM/soft hyphen): a boundary
    # with a short (<=3) fragment is intra-word noise, join it
    # (gen<ZWSP>esis); both sides word-length is a separator
    # (genesis<ZWSP>decay) -- either fixed reading misses the other, and
    # unioning both dilutes the score with fragments. camelCase split before
    # casefold destroys the boundary; compound kept via the unsplit variant
    # (claimCheck -> claimcheck too, else claimcheck surfaces regress), then
    # dropped when it merely concatenates split tokens already present
    # (genesisdecay = genesis+decay would double-count one phrase).
    t = unicodedata.normalize("NFKC", t)
    if not any(unicodedata.category(c) == "Cf" for c in t) and not re.search(
            r"[a-z0-9][A-Z]|[A-Z][A-Z][a-z]", t):
        return _tokens_one(t)  # fast path: most surface lines
    out, readings = set(), []
    for chunk in t.split():
        words, cur = [], ""
        for c in chunk:
            if unicodedata.category(c) == "Cf":
                if cur:
                    words.append(cur); cur = ""
            else:
                cur += c
        if cur:
            words.append(cur)
        if len(words) <= 1:
            reading = words[0] if words else ""
        else:
            reading = words[0]
            for i, w in enumerate(words[1:], 1):
                join = min(len(words[i - 1]), len(w)) <= 3
                reading += ("" if join else " ") + w
        readings.append(reading)
        if len(words) > 1 and not _tokens_one(reading):
            out |= _tokens_one("".join(words))  # claim<ZWSP>check: parts are stops
    full = " ".join(readings)
    out |= _tokens_one(full) | _tokens_one(re.sub(
        r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", full))
    return {w for w in out
            if not any(w == a + b for a in out for b in out if a != w and b != w)}
def _excerpt(line, matched):
    line = line.strip()
    if len(line) <= 160:
        return line
    low = line.lower()
    pos = min([low.find(m) for m in matched if low.find(m) >= 0] or [0])
    start = max(0, pos - 40)
    return ("..." if start else "") + line[start:start + 157]
def check(task, surfaces):
    """Return [(surface, evidence_line, score)] sorted desc; [] = no duplicate;
    None = inconclusive fingerprint (scout08 #2: 0-1 content tokens, or a
    2-token task whose tokens are too common to fingerprint anything)."""
    tt = tokens(task)
    if len(tt) <= 1:
        return None
    docs = []
    df = {}
    for name, text in surfaces:
        lines = text.splitlines()
        lt = [tokens(l) for l in lines]
        dt = set().union(*lt) if lt else set()
        docs.append((name, lines, lt, dt))
        for w in dt:
            df[w] = df.get(w, 0) + 1
    n = len(docs)
    # Rare matched tokens are strong evidence; tokens absent everywhere are
    # weak negative evidence (paraphrase), so cap their weight.
    weight = {w: (0.6 if df.get(w, 0) == 0
                  else math.log((n + 1) / (df[w] + 1)) + 0.4) for w in tt}
    total = sum(weight.values())
    if len(tt) <= 3 and all(df.get(w, 0) > max(2, n // 20) for w in tt):
        return None  # e.g. "genesis decay": both common, hit would be noise
    need = min(4, len(tt))
    win_need = min(3, len(tt))  # breadth inside the scoring window itself
    hits = []
    for name, lines, lt, dt in docs:
        matched = tt & dt
        if len(matched) < need:
            continue
        # Locality guard: no whole-file coverage (scattered tokens across a
        # long file are not the same task). Evidence spread over a short
        # bullet list still counts via a discounted 8-line window.
        win_cov, wide_cov, evidence = 0.0, 0.0, ""
        for i in range(len(lines)):
            for span in (3, 8):
                wt = set().union(*lt[i:i + span]) if lt[i:i + span] else set()
                if len(tt & wt) < win_need:
                    continue  # doc-level need met by scattered tokens != hit
                cov = sum(weight[w] for w in tt & wt) / total
                if span == 8:
                    wide_cov = max(wide_cov, cov)
                elif cov > win_cov:
                    win_cov = cov
                    j = max(range(i, min(i + 3, len(lines))),
                            key=lambda k: sum(weight[w] for w in tt & lt[k]))
                    evidence = _excerpt(lines[j], tt & lt[j])
        score = max(win_cov, 0.9 * wide_cov)
        if score >= 0.5:
            hits.append((name, evidence, round(score, 2)))
    return sorted(hits, key=lambda h: -h[2])
def surfaces():
    """Return (docs, missing). Missing core surfaces are reported, never
    silently skipped (scout08 #4: zero surfaces used to read as clean)."""
    out, missing = [], []
    def add(name, path):
        try:
            out.append((name, path.read_text(errors="ignore")))
        except OSError as e:
            missing.append(f"{name} ({e.__class__.__name__})")
    for p in [HOME / "MEMORY.md", WS / "capri-coordination/INDEX.md",
              WS / "FETCH-CORE.md"]:
        if p.exists():
            add(p.name, p)
        else:
            missing.append(p.name)
    topics = HOME / "memory/topics"
    topic_files = sorted(topics.glob("*.md")) if topics.exists() else []
    if not topic_files:
        missing.append("memory/topics/*.md")
    for p in topic_files:
        add(f"topics/{p.name}", p)
    coord = WS / "capri-coordination"
    # REPORTs are evidence; CLAIMs are the primary dedup surface -- both.
    # No 30k truncation: total is ~200KB, truncation hid evidence silently.
    coord_files = sorted(coord.glob("*/REPORT.md")) + sorted(coord.glob("*/CLAIM.md")) \
        if coord.exists() else []
    if not coord_files:
        missing.append("capri-coordination/*/REPORT.md+CLAIM.md")
    for p in coord_files:
        add(f"{p.parent.name}/{p.name}", p)
    # Live --acquire reservations are a dedup surface too. Absent dir = no
    # claims yet (not missing); present-but-unreadable fails closed via
    # missing, like every other surface.
    cdir = claim_dir()
    if cdir.exists():
        try:
            # iterdir, not glob: glob suppresses permission errors, which
            # would read as "no claims" -- fail open. iterdir raises.
            claim_files = sorted(p for p in cdir.iterdir()
                                 if p.name.endswith(".claim"))
        except OSError as e:
            claim_files = []
            missing.append(f"claims/ ({e.__class__.__name__})")
        for p in claim_files:
            add(f"claims/{p.name[:12]}", p)
    return out, missing
def fingerprint(task):
    """Reservation identity: normalized token set, so homoglyph/camel/ZWSP
    and word-order variants of one task collide on one claim file."""
    return hashlib.sha256(
        "\0".join(sorted(tokens(task))).encode()).hexdigest()
def _fsync_dir(d):
    fd = os.open(d, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
def _claim_lock(cdir, timeout=30.0):
    """Exclusive flock on cdir/.lock, bounded wait. Returns fd or None.
    The critical section is one surface check (~50ms locally); a lock held
    past the timeout means a stuck holder -- fail closed, never proceed
    unlocked. flock is advisory and local-filesystem only (see residuals)."""
    if fcntl is None:
        return None
    fd = os.open(cdir / ".lock", os.O_CREAT | os.O_RDWR, 0o600)
    deadline = time.monotonic() + timeout
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return fd
        except BlockingIOError:
            if time.monotonic() >= deadline:
                os.close(fd)
                return None
            time.sleep(0.02)
        except OSError:
            os.close(fd)
            raise
def acquire(task, allow_partial=False):
    """Atomically check + reserve. 0 acquired, 1 duplicate/held, 2 could not
    check or reserve (fail closed: no reservation is left behind)."""
    cdir = claim_dir()
    try:
        cdir.mkdir(parents=True, exist_ok=True, mode=0o700)
        lock_fd = _claim_lock(cdir)
    except OSError as e:
        print(f"INCONCLUSIVE — could not open claim store {cdir}: {e}")
        return 2
    if lock_fd is None:
        print("INCONCLUSIVE — claim lock unavailable or held >30s; "
              "failing closed, retry or investigate the holder")
        return 2
    try:
        # Re-check INSIDE the lock, reservations included: this is the
        # TOCTOU closure. A racer that lost sees the winner's claim here.
        docs, missing = surfaces()
        if missing and not allow_partial:
            print("INCONCLUSIVE — could not check, missing surfaces: "
                  + ", ".join(missing)
                  + " (use --allow-partial to check anyway)")
            return 2
        if missing:
            print("warning: partial check, missing: " + ", ".join(missing),
                  file=sys.stderr)
        hits = check(task, docs)
        if hits is None:
            print("INCONCLUSIVE — fingerprint too short/common, "
                  "add distinguishing words; no claim reserved")
            return 2
        if hits:
            print("LIKELY DUPLICATE — claim not acquired, cite/reuse "
                  "instead of redoing:")
            for name, line, score in hits[:5]:
                print(f"- {name} ({score}): {line}")
            return 1
        final = cdir / (fingerprint(task) + ".claim")
        body = (f"task: {task}\n"
                f"tokens: {' '.join(sorted(tokens(task)))}\n"
                f"pid: {os.getpid()} host: {socket.gethostname()}\n"
                f"acquired: {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")
        # Publish atomically: fully write+fsync a temp file, then link(2)
        # it to the fingerprint name -- link fails if the name exists, so
        # it is the test-and-set even if the flock is bypassed, and plain
        # readers never see a half-written claim.
        tmp = cdir / f".tmp-{os.getpid()}-{time.time_ns()}"
        try:
            fd = os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            try:
                os.write(fd, body.encode())
                os.fsync(fd)
            finally:
                os.close(fd)
            try:
                os.link(tmp, final)
            except FileExistsError:
                held = final.read_text(errors="ignore").strip()
                print("LIKELY DUPLICATE — claim already held:\n" + held)
                return 1
            _fsync_dir(cdir)
        except OSError as e:
            print(f"INCONCLUSIVE — could not reserve claim in {cdir}: {e}")
            return 2
        finally:
            tmp.unlink(missing_ok=True)
        print(f"CLAIM ACQUIRED {final.name[:12]} — {task}\n"
              f"release when done/abandoned: claim_check.py --release {task}")
        return 0
    finally:
        os.close(lock_fd)  # closing releases the flock
def release(task):
    """Remove this fingerprint's claim. 0 released, 1 none held, 2 error.
    Same trust domain as acquire (any local agent can release); the prior
    claim body is printed so a mistaken release is visible, not silent."""
    cdir = claim_dir()
    final = cdir / (fingerprint(task) + ".claim")
    try:
        cdir.mkdir(parents=True, exist_ok=True, mode=0o700)
        lock_fd = _claim_lock(cdir)
    except OSError as e:
        print(f"INCONCLUSIVE — could not open claim store {cdir}: {e}")
        return 2
    if lock_fd is None:
        print("INCONCLUSIVE — claim lock unavailable or held >30s; "
              "failing closed")
        return 2
    try:
        try:
            held = final.read_text(errors="ignore").strip()
            final.unlink()
            _fsync_dir(cdir)
        except FileNotFoundError:
            print(f"no claim held for: {task}")
            return 1
        except OSError as e:
            print(f"INCONCLUSIVE — could not release claim {final}: {e}")
            return 2
        print("CLAIM RELEASED:\n" + held)
        return 0
    finally:
        os.close(lock_fd)
def self_test():
    cases = [
        # (task, surfaces, expect_hit) — synthetic, deterministic
        ("wire integration checker health gate",
         [("ledger", "wired integration checker into health gate done"),
          ("x", "unrelated chess")], True),
        ("build stockfish chess engine beat maximum bot",
         [("topics/chess.md", "Stockfish engine\nbeat Maximum bot\nchess")], True),
        ("genesis decay dedup merged pull request",
         [("r", "# Genesis decay+dedup\ndecay.py self-tests PASS, PR merged")], True),
        ("health gate kubernetes deployment checker",
         [("f", "health gate checker notes")], False),  # 3 common tokens only
        ("github notion sync grocery receipts",
         [("f", "github notion sync appended")], False),
        ("translate landlord email broken heating german",
         [("f", "broken heading fixed")], False),
        # precision-fix probes (blind, 2026-12-21)
        ("stockfish chess engine maximum bot relay puzzle",
         [("MEMORY", "chess stockfish notes\n" + "cooking recipes filler\n" * 20
           + "maximum bot lichess\n" + "gardening filler\n" * 20
           + "engine relay puzzle")], False),  # scattered != same task
        ("pr tb repo dup",
         [("r", "pull request tablebase repository duplicate")], True),
        ("fitness verdicts logging failures",
         [("r", "fitness verdict log failure root cause")], True),
        ("studies copies analyses running",
         [("r", "study copy analysis run log")], True),
        ("genesis decay dedup merged pull request",
         [("r", "genesis decay\nnotes\ndedup done\nPR merged")], True),  # 8-line spread
        # evasion probes (queue-cap5 security rank 1): must hit like plain text
        ("g\u0435n\u0435sis d\u0435c\u0430y d\u0435dup m\u0435rg\u0435d pull r\u0435qu\u0435st",
         [("r", "genesis decay dedup merged pull request done")], True),  # Cyrillic homoglyph
        ("g\u03b5n\u03b5sis d\u03b5c\u03b1y dedup merged pull request",
         [("r", "genesis decay dedup merged pull request done")], True),  # Greek homoglyph
        ("genesisDecay dedupMerged pullRequest",
         [("r", "genesis decay dedup merged pull request done")], True),  # camelCase
        ("genesis\u200bdecay dedup\u200bmerged pull\u200brequest",
         [("r", "genesis decay dedup merged pull request done")], True),  # ZWSP between words
        ("gen\u200besis dec\u200bay ded\u200bup mer\u200bged pull req\u200buest",
         [("r", "genesis decay dedup merged pull request done")], True),  # ZWSP intra-word
    ]
    ok = True
    # scout08 #2 tiers: short/common fingerprints are inconclusive, not hits
    tiers = [
        ("chess", [("m", "chess stockfish engine")], None),
        ("build fix update", [("m", "chess stockfish")], None),  # stop-only
        ("genesis decay", [(f"d{i}", "genesis decay dedup") for i in range(4)], None),
        ("chess stockfish", [("m", "chess stockfish engine"),
                             ("x", "unrelated cooking"), ("y", "gardening notes")], True),
        # window breadth: 2 in window + 2 scattered far away != duplicate
        ("alpha bravo charlie delta",
         [("m", "alpha bravo\n" + "filler line\n" * 10 + "charlie delta")], False),
    ]
    for task, surf, expect in tiers:
        got = check(task, surf)
        got = None if got is None else bool(got)
        print(("PASS" if got == expect else "FAIL"), task, "inconclusive" if got is None else got)
        ok = ok and got == expect
    # scout08 #4: missing surfaces reported, not fail-open clean
    global HOME, WS
    saved = (HOME, WS)
    HOME = WS = pathlib.Path("/nonexistent-claim-check-selftest")
    docs, missing = surfaces()
    HOME, WS = saved
    print(("PASS" if not docs and len(missing) >= 3 else "FAIL"),
          "missing surfaces reported", missing)
    ok = ok and not docs and len(missing) >= 3
    for task, surf, expect in cases:
        got = bool(check(task, surf))
        print(("PASS" if got == expect else "FAIL"), task, "hit" if got else "miss")
        ok = ok and got == expect
    # TOCTOU race (all29b): 8 parallel --acquire of one task via the real
    # CLI in a fixture HOME -- exactly one wins, seven fail closed (exit 1),
    # exactly one reservation file. Then lifecycle: plain check and fuzzy /
    # homoglyph re-acquire see the claim, inconclusive reserves nothing,
    # release frees it for re-acquire.
    import subprocess, tempfile
    task = "zephyr quasar nebula vortex"
    with tempfile.TemporaryDirectory() as td:
        home = pathlib.Path(td)
        for rel, text in [("MEMORY.md", "unrelated cooking notes"),
                          ("workspace/FETCH-CORE.md", "routing notes"),
                          ("workspace/capri-coordination/INDEX.md", "index"),
                          ("memory/topics/x.md", "gardening"),
                          ("workspace/capri-coordination/a/REPORT.md", "done")]:
            p = home / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text)
        env = {**os.environ, "HOME": td}
        cli = [sys.executable, str(pathlib.Path(__file__).resolve())]
        def run(*a):
            return subprocess.run(cli + list(a), env=env,
                                  capture_output=True, text=True).returncode
        procs = [subprocess.Popen(cli + ["--acquire", task], env=env,
                                  stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, text=True)
                 for _ in range(8)]
        codes = [p.wait() for p in procs]
        cdir = home / "workspace/tools/genesis/.claims"
        n_claims = len(list(cdir.glob("*.claim"))) if cdir.exists() else 0
        race_ok = codes.count(0) == 1 and codes.count(1) == 7 \
            and n_claims == 1
        print(("PASS" if race_ok else "FAIL"),
              f"parallel acquire x8: {codes.count(0)} won, "
              f"{codes.count(1)} refused, {n_claims} claim file(s)")
        ok = ok and race_ok
        lifecycle = [
            ("plain check sees held claim", run(task), 1),
            ("fuzzy near-duplicate acquire refused",
             run("--acquire", task + " extra"), 1),
            ("homoglyph-variant acquire refused",
             run("--acquire", "z\u0435phyr qu\u0430sar n\u0435bula vortex"), 1),
            ("inconclusive acquire reserves nothing",
             run("--acquire", "chess"), 2),
            ("release held claim", run("--release", task), 0),
            ("re-acquire after release", run("--acquire", task), 0),
            ("release again", run("--release", task), 0),
            ("release with none held", run("--release", task), 1),
        ]
        for name, got, expect in lifecycle:
            print(("PASS" if got == expect else "FAIL"), name,
                  f"exit {got} (want {expect})")
            ok = ok and got == expect
        left = len(list(cdir.glob("*.claim"))) if cdir.exists() else 0
        print(("PASS" if left == 0 else "FAIL"),
              f"no claim files left after release ({left})")
        ok = ok and left == 0
    print("self-test", "PASS" if ok else "FAIL")
    return 0 if ok else 1
def main():
    args = sys.argv[1:]
    if args == ["--self-test"]:
        return self_test()
    allow_partial = "--allow-partial" in args
    do_acquire = "--acquire" in args
    do_release = "--release" in args
    args = [a for a in args
            if a not in ("--allow-partial", "--acquire", "--release")]
    if not args or any(a.startswith("--") for a in args) \
            or (do_acquire and do_release):
        print(__doc__); return 2
    task = " ".join(args)  # join unquoted words; never check argv[1] only
    if do_acquire:
        return acquire(task, allow_partial)
    if do_release:
        return release(task)
    docs, missing = surfaces()
    if missing and not allow_partial:
        print("INCONCLUSIVE — could not check, missing surfaces: "
              + ", ".join(missing) + " (use --allow-partial to check anyway)")
        return 2
    if missing:
        print("warning: partial check, missing: " + ", ".join(missing),
              file=sys.stderr)
    hits = check(task, docs)
    if hits is None:
        print("INCONCLUSIVE — fingerprint too short/common, "
              "add distinguishing words")
        return 2
    if hits:
        print("LIKELY DUPLICATE — cite/reuse instead of redoing:")
        for name, line, score in hits[:5]:
            print(f"- {name} ({score}): {line}")
        return 1
    print("no duplicate found in local surfaces (Notion claim check still owed for shared work)")
    return 0
if __name__ == "__main__":
    sys.exit(main())
