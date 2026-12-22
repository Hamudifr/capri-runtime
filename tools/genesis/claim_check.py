#!/usr/bin/env python3
"""Pre-spawn cross-AI dedup (G-006): check task fingerprint vs local claim/ledger surfaces.
Usage: claim_check.py <task words...> [--allow-partial] [--acquire|--release]
                       [--owner ID] [--ttl-seconds N]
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
(abandoned/failed work) but only for its owner: pass the same --owner ID
(or CLAIM_CHECK_OWNER) used at --acquire; the default owner is
user@host, so agents sharing one account must pass distinct IDs -- this
stops accidental cross-agent release, it is not a security boundary.
Claims carry a TTL (default 24h, --ttl-seconds at acquire): an expired
claim no longer blocks checks/acquires (acquire prunes it under the lock)
and anyone may release it. Legacy claims without an expiry expire 24h
after their acquired timestamp (else file mtime); an unparseable expiry
never expires -- fail closed; TTL is capped at 7 days. Empty surfaces
are inconclusive, never clean: an empty surface counts as missing, and
a check whose surfaces hold no tokens at all returns exit 2.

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
(logging->log), and stop-checks the stem (checking==check, both stopped).
Fuzzy fix 2026-12-22 (lane6): confusables skeleton (Cyrillic/Greek/
Armenian/Coptic/IPA/small-cap lookalikes, leet digits, intra-word
@/$/EUR/|/!, vv->w, rn->m; decomposition before skeleton so yo/tonos
forms fold too), typo matching (Damerau edit distance 1, 2 for >=9
chars, truncation prefix; <=4-char words exact-only, fuzzy scores at
0.85 weight), filler-dilution cap (score denominator = 8 strongest
task tokens, padding cannot dilute a duplicate under threshold), and
the claim flock moved from cdir/.lock to the claim directory itself
(deleting .lock split the lock across inodes; directory identity is
re-verified after flocking and before publish/release).
Lane-report fix 2026-12-22 (lane18): surfaces() scanned REPORT/CLAIM
but not */lanes/lane*.md, so lane-only work was invisible to dedup;
lane reports now scan under the same count/size caps. Naive inclusion
tripled check() time via tokens()' pairwise compound filter on dense
camelCase lines; the split-point form is exactly equivalent and
linear per token."""
import unicodedata
import calendar, functools, hashlib, math, os, pathlib, re, socket, sys, time
try:
    import fcntl
except ImportError:  # non-POSIX: --acquire fails closed, plain check works
    fcntl = None
# Anchored to __file__, never Path.home()/$HOME: a redirectable HOME let a
# caller point surfaces + claim store at a fake empty home, get a clean
# check, and split reservations across stores (lane5, 2026-12-22). Layout:
# <HOME>/workspace/tools/genesis/claim_check.py; a copy elsewhere anchors
# to its own tree (its surfaces then miss -> fail closed, never clean).
_FILE = pathlib.Path(__file__).resolve()
try:
    WS, HOME = _FILE.parents[2], _FILE.parents[3]
except IndexError:  # too shallow to be the real layout
    WS = HOME = _FILE.parent
def claim_dir():
    return WS / "tools/genesis/.claims"
DEFAULT_TTL_SECONDS = 24 * 3600
MAX_TTL_SECONDS = 7 * DEFAULT_TTL_SECONDS
def _valid_owner(owner):
    # No whitespace/newlines: an owner must not inject claim fields.
    return bool(re.fullmatch(r"[A-Za-z0-9._@:+/-]{1,128}", owner or ""))
def _owner(owner=None):
    return (owner or os.environ.get("CLAIM_CHECK_OWNER")
            or f"{os.environ.get('USER') or os.environ.get('LOGNAME') or 'unknown'}"
               f"@{socket.gethostname()}")
def _claim_field(text, key):
    m = re.search(rf"^{key}:[ \t]*(.*)$", text, flags=re.MULTILINE)
    return m.group(1).strip() if m else None
def _claim_expired(path, text, now=None):
    """True only on positive evidence of expiry; anything unparseable
    keeps blocking (fail closed)."""
    now = time.time() if now is None else now
    expires = _claim_field(text, "expires")
    if expires is not None:
        try:
            return now >= float(expires)
        except ValueError:
            return False
    acquired = _claim_field(text, "acquired")
    if acquired:
        try:
            start = calendar.timegm(
                time.strptime(acquired, "%Y-%m-%dT%H:%M:%SZ"))
            return now >= start + DEFAULT_TTL_SECONDS
        except ValueError:
            pass
    try:
        return now >= path.stat().st_mtime + DEFAULT_TTL_SECONDS
    except OSError:
        return False
# Size caps (DoS): real surfaces are ~200 files / ~0.4MB total / <=30KB
# each (2026-12-22), so these have >10x headroom. Oversize/empty surfaces
# are reported missing (inconclusive), never truncated or read unbounded:
# truncation hid evidence, unbounded read let one planted file OOM/hang
# every check (and the --acquire lock holder with it).
MAX_SURFACE_BYTES = 1 << 20
MAX_TOTAL_BYTES = 8 << 20
MAX_SURFACES = 2000
MAX_TASK_CHARS = 8192
def _read_capped(path, limit=MAX_SURFACE_BYTES):
    if not path.is_file():  # FIFO/device/dir: opening could block forever
        raise OSError("not a regular file")
    with path.open("rb") as f:
        data = f.read(limit + 1)  # bounded even if file grows after stat
    if len(data) > limit:
        raise ValueError(f"oversize >{limit}B")
    return data.decode(errors="ignore")
STOP = {"the","a","and","to","of","for","in","on","with","capri","task","work",
        "build","copy","fix","make","create","add","update","check","improve",
        "write","plan","open","into","about","everywhere","all","new","use",
        "using","get","done","run","set","put"}
SYN = {"k8s":"kubemet","js":"javascript","ts":"typescript","ai":"ai","ml":"ml","db":"db","pr": "pullrequest", "tb": "tablebas", "repo": "repository",
       "dup": "duplicat", "dups": "duplicat"}  # canonical: one concept, one token; values must be post-stem/skeleton forms (kubernetes->kubemet via rn->m + -es strip; unstemmed "kubernetes" never matched, lane4 2026-12-22)
# Speed (lane06 simplify-speed 2026-12-22): compiled once, not per line.
_CAMEL_RE = re.compile(r"[a-z0-9][A-Z]|[A-Z][A-Z][a-z]")
_SYMBOL_RE = re.compile(r"(?<=[^\W_])[@$€|!](?=[^\W_])")
_SYMBOL_MAP = {"@": "a", "$": "s", "€": "e", "|": "l", "!": "i"}
_WORD_RE = re.compile(r"[^\W_]+", flags=re.UNICODE)
_CAMEL_SPLIT_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
# Surfaces repeat vocabulary heavily (~192k words / ~11k distinct,
# 2026-12-22), so stem/skeleton are cached; both are pure functions.
@functools.lru_cache(maxsize=65536)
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
# Confusables skeleton -> Latin (evasion fix 2026-12-21 queue-cap5 rank 1;
# lane6 2026-12-22 widened): mixed-script homoglyphs must fold to the ASCII
# fingerprint. Best-effort denylist, not language support: unmapped scripts
# (Cherokee, Deseret, ...) still evade -- dedup, not a security boundary.
# Keys are post-casefold forms (ς->σ, ϵ->ε, ϱ->ρ, ϰ->κ, ϖ->π, ϑ->θ, ϕ->φ,
# ſ->s); NFKD handles fullwidth/math/circled/ligature forms before this.
CONF = str.maketrans({
    # Cyrillic
    "а":"a","е":"e","о":"o","р":"p","с":"c","у":"y","х":"x","к":"k","м":"m",
    "н":"h","т":"t","в":"b","ѕ":"s","і":"i","ј":"j","һ":"h","ԁ":"d",
    "є":"e","ґ":"g","ъ":"b","ы":"b","э":"e","ю":"io","я":"r","ѵ":"v","ѡ":"w",
    "ѣ":"b","ѳ":"o","ҏ":"p","қ":"k","ң":"h","ү":"y","ұ":"y","ҟ":"k","ҡ":"k",
    "ҩ":"o","ҫ":"c","ҭ":"t","ӏ":"l","ԥ":"p","ԭ":"x",
    # Greek
    "α":"a","β":"b","ε":"e","η":"n","ι":"i","κ":"k","μ":"u","ν":"v","ο":"o",
    "ρ":"p","τ":"t","υ":"u","χ":"x","ω":"w","ϲ":"c","γ":"y","δ":"d","θ":"o",
    "π":"n","σ":"o","φ":"o","ψ":"y","ϳ":"j","ϻ":"m","ͻ":"c",
    # Armenian / Coptic lookalikes
    "ա":"a","բ":"b","գ":"q","դ":"d","ե":"e","է":"t","ը":"n","թ":"p","ի":"i",
    "լ":"l","խ":"x","ծ":"o","կ":"k","հ":"h","մ":"u","յ":"j","ն":"n","ո":"o",
    "պ":"u","ռ":"n","ս":"u","վ":"v","տ":"t","ր":"r","ց":"g","օ":"o","ֆ":"f",
    "ⲁ":"a","ⲃ":"b","ⲅ":"r","ⲉ":"e","ⲏ":"n","ⲓ":"i","ⲕ":"k","ⲙ":"m","ⲛ":"n",
    "ⲟ":"o","ⲡ":"n","ⲣ":"p","ⲧ":"t","ⲩ":"y","ⲭ":"x","ⲱ":"w","ⲥ":"c",
    # Latin / IPA / small-cap lookalikes (æ/œ expand)
    "ɑ":"a","ɡ":"g","ı":"i","ɐ":"a","ɒ":"o","æ":"ae","œ":"oe","ð":"d","þ":"p",
    "ø":"o","đ":"d","ł":"l","ħ":"h","ŧ":"t","ŋ":"n","ƒ":"f","ʃ":"s","ʒ":"z",
    "ɩ":"i","ɨ":"i","ƴ":"y","ʋ":"v","ʌ":"v","ɔ":"o","ə":"e","ɘ":"e","ɵ":"o",
    "ɶ":"oe","ʙ":"b","ᴄ":"c","ᴅ":"d","ᴇ":"e","ꜰ":"f","ɢ":"g","ʜ":"h","ɪ":"i",
    "ᴊ":"j","ᴋ":"k","ʟ":"l","ᴍ":"m","ɴ":"n","ᴏ":"o","ᴘ":"p","ʀ":"r","ꜱ":"s",
    "ᴛ":"t","ᴜ":"u","ᴠ":"v","ᴡ":"w","ʏ":"y","ᴢ":"z","ᴀ":"a","ʁ":"r","ɦ":"h",
    "ɥ":"y","ʉ":"u","ɯ":"m","ɱ":"m","ɳ":"n","ɲ":"n","ʈ":"t","ɖ":"d","ʂ":"s",
    "ʐ":"z","ʑ":"z","ɕ":"c","ʝ":"j","ɟ":"j","ʄ":"f","ɠ":"g","ʛ":"g","ɓ":"b",
    "ɗ":"d","ʠ":"q","ʊ":"u","ɚ":"e","ɜ":"e","ɣ":"y","ɤ":"o","ɧ":"h","ɫ":"l",
    "ɬ":"l","ɭ":"l","ɸ":"o","ɹ":"r","ɺ":"r","ɻ":"r","ɼ":"r","ɽ":"r","ɾ":"r",
    "ʇ":"t","ʍ":"w","ʎ":"y","ʚ":"o","ʞ":"k","ǀ":"l"})
LEET = str.maketrans("0123456789", "olzeasbtbg")
@functools.lru_cache(maxsize=65536)
def _skeleton_word(w):
    if w in SYN:
        return w  # k8s must reach SYN, not leet-decode to kbs
    if w.isalpha() or any(c.isalpha() for c in w):
        w = w.translate(LEET)  # g3n3sis->genesis; pure numbers keep digits
    # vvire->wire, rnerged->merged; genuine rn folds too (modern->modem on
    # both sides, so matching survives; only m-word collisions cost).
    return w.replace("vv", "w").replace("rn", "m")
@functools.lru_cache(maxsize=65536)
def _word_token(w):
    """Skeleton word -> canonical token, or None if stopped/too short.
    Pure; cached because surface vocabulary repeats ~17x per check."""
    if w in SYN:
        return SYN[w]
    s = stem(w)
    if (len(w) <= 2 and w not in ("ai", "ml", "db", "go")) \
            or w in STOP or s in STOP:
        return None
    return s
def _tokens_one(t):
    # Decompose BEFORE skeleton: ё/ά reach е/α only after NFKD+strip, so
    # translating first left them unmapped. German expansions first, else
    # ä decomposes to plain a and the ae reading is lost.
    if t.isascii():
        # Exact-equivalence fast path (78% of surface lines): NFC/NFKD
        # are identity on ASCII, casefold == lower, no combining marks,
        # no CONF keys, no ß/ä/ö/ü -- all verified over range(128).
        t = t.lower()
    else:
        t = unicodedata.normalize("NFC", t).casefold()
        t = t.replace("ß", "ss").replace("ä", "ae") \
             .replace("ö", "oe").replace("ü", "ue")
        t = unicodedata.normalize("NFKD", t)
        t = "".join(c for c in t if not unicodedata.combining(c)).translate(CONF)
    # Intra-word symbol homoglyphs only (g@nesis, dec@y, c|aim): a symbol
    # at a boundary stays a separator, so "cost $5" gains no token.
    t = _SYMBOL_RE.sub(lambda m: _SYMBOL_MAP[m.group()], t)
    words = [_skeleton_word(w) for w in _WORD_RE.findall(t)]
    out = set()
    paired = any(a == "pull" and b == "request" for a, b in zip(words, words[1:]))
    if paired:
        out.add("pullrequest")
    for w in words:
        if paired and w in ("pull", "request"):
            continue
        tok = _word_token(w)
        if tok is not None:
            out.add(tok)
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
    if t.isascii():
        # NFKC is identity on ASCII and no ASCII char is category Cf,
        # so only the camelCase boundary can force the slow path.
        if not _CAMEL_RE.search(t):
            return _tokens_one(t)
    else:
        t = unicodedata.normalize("NFKC", t)
        if not any(unicodedata.category(c) == "Cf" for c in t) \
                and not _CAMEL_RE.search(t):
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
    out |= _tokens_one(full) | _tokens_one(_CAMEL_SPLIT_RE.sub(" ", full))
    # Drop compounds that merely concatenate two tokens already present.
    # Split-point lookup, exactly equivalent to the old pairwise
    # any(w == a+b) but O(len) per token instead of O(|out|^2)
    # concatenations: dense camelCase lines (lane reports) made the
    # pairwise form dominate check() (lane18, 2026-12-22).
    return {w for w in out
            if not any(w[:i] in out and w[i:] in out
                       for i in range(1, len(w)))}
def _excerpt(line, matched):
    line = line.strip()
    if len(line) <= 160:
        return line
    low = line.lower()
    pos = min([low.find(m) for m in matched if low.find(m) >= 0] or [0])
    start = max(0, pos - 40)
    return ("..." if start else "") + line[start:start + 157]
def _edit(a, b, cap):
    """Damerau (optimal string alignment) distance, early-exits >cap:
    a transposition is one typo, not two."""
    la, lb = len(a), len(b)
    prev2, prev = None, list(range(lb + 1))
    for i in range(1, la + 1):
        cur = [i] + [0] * lb
        for j in range(1, lb + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1,
                         prev[j - 1] + (a[i - 1] != b[j - 1]))
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] \
                    and a[i - 2] == b[j - 1]:
                cur[j] = min(cur[j], prev2[j - 2] + 1)
        if min(cur) > cap:
            return cap + 1
        prev2, prev = prev, cur
    return prev[lb]
def _fuzzy(a, b):
    """Typo match surface token a ~ task token b: distance or None.
    1 edit for words >=5 chars, 2 for >=9, truncation (prefix, <=2
    short) counts; <=4-char words exact only -- heat/head, gate/date
    are different tasks, not typos, and short-word fuzzy is a
    precision sink."""
    lo, hi = sorted((len(a), len(b)))
    if lo < 4 or hi < 5 or hi - lo > 2:
        return None
    if lo >= 5 and (a.startswith(b) or b.startswith(a)):
        return hi - lo
    cap = 1 if hi < 9 else 2
    if hi - lo > cap:
        return None
    d = _edit(a, b, cap)
    return d if d <= cap else None
def check(task, surfaces):
    """Return [(surface, evidence_line, score)] sorted desc; [] = no duplicate;
    None = inconclusive fingerprint (scout08 #2: 0-1 content tokens, or a
    2-token task whose tokens are too common to fingerprint anything)."""
    if len(task) > MAX_TASK_CHARS:
        return None
    if not surfaces or all(not text.strip() for _, text in surfaces):
        return None  # empty evidence is inconclusive, never clean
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
    if not any(dt for _, _, _, dt in docs):
        return None  # zero/empty surfaces: inconclusive, never clean
    n = len(docs)
    # Typo fuzzy (lane6): map each distinct surface token to at most
    # one task token it is a typo of (closest; exact tokens never
    # remap, so one surface word cannot count for two task words).
    # Computed once over the vocabulary (~5k), not per window.
    # Fuzzy-only matches count for breadth, score at 0.85 weight.
    fmap = {}
    # _fuzzy can only match lengths within 2, so bucket task tokens by
    # length instead of trying every pair. (d, t) ordering preserves
    # the old sorted(tt) tie-break: closest, then alphabetically first.
    tt_by_len = {}
    for t in tt:
        tt_by_len.setdefault(len(t), []).append(t)
    for w in set().union(*(dt for _, _, _, dt in docs)):
        if w in tt or len(w) < 4:
            continue
        best = None
        for ln in range(len(w) - 2, len(w) + 3):
            for t in tt_by_len.get(ln, ()):
                d = _fuzzy(w, t)
                if d is not None and (best is None or (d, t) < best):
                    best = (d, t)
        if best:
            fmap[w] = best[1]
    fdf = {}
    for _, _, _, dt in docs:
        for t in {fmap[w] for w in dt if w in fmap}:
            fdf[t] = fdf.get(t, 0) + 1
    # Rare matched tokens are strong evidence; tokens absent everywhere are
    # weak negative evidence (paraphrase), so cap their weight. A typo
    # token absent exactly inherits its surface variant's rarity --
    # otherwise the 0.6 cap let one heavy exact token dilute four
    # typo matches under threshold on real surfaces.
    weight = {w: (math.log((n + 1) / (df[w] + 1)) + 0.4 if df.get(w, 0)
                  else math.log((n + 1) / (fdf[w] + 1)) + 0.4
                  if fdf.get(w, 0) else 0.6) for w in tt}
    # Filler-dilution cap (lane6): denominator is the 8 strongest task
    # tokens only, so padding a duplicate with 30 filler words cannot
    # dilute it under threshold. <=8-token tasks unchanged; heavy
    # unmatched scope tokens still occupy the top 8 and block.
    total = sum(sorted(weight.values(), reverse=True)[:8])
    if len(tt) <= 3 and all(df.get(w, 0) > max(2, n // 20) for w in tt):
        return None  # e.g. "genesis decay": both common, hit would be noise
    need = min(4, len(tt))
    win_need = min(3, len(tt))  # breadth inside the scoring window itself
    hits = []
    for name, lines, lt, dt in docs:
        matched = (tt & dt) | {fmap[w] for w in dt if w in fmap}
        if len(matched) < need:
            continue
        lf = [{fmap[w] for w in line if w in fmap} for line in lt] \
            if fmap else [set()] * len(lines)
        # Window scoring only ever reads tt & line, so pre-restrict each
        # line to task tokens: window unions then merge tiny sets
        # instead of every token on the line (exactly equivalent).
        rel = [tt & line for line in lt]
        # Locality guard: no whole-file coverage (scattered tokens across a
        # long file are not the same task). Evidence spread over a short
        # bullet list still counts via a discounted 8-line window.
        win_cov, wide_cov, evidence = 0.0, 0.0, ""
        for i in range(len(lines)):
            for span in (3, 8):
                wt = set().union(*rel[i:i + span]) if rel[i:i + span] else set()
                wf = (set().union(*lf[i:i + span])
                      if lf[i:i + span] else set()) - wt
                if len(wt | wf) < win_need:
                    continue  # doc-level need met by scattered tokens != hit
                cov = (sum(weight[w] for w in wt)
                       + 0.85 * sum(weight[w] for w in wf)) / total
                if span == 8:
                    wide_cov = max(wide_cov, cov)
                elif cov > win_cov:
                    win_cov = cov
                    def line_weight(k):
                        exact = rel[k]
                        return (sum(weight[w] for w in exact)
                                + 0.85 * sum(weight[w]
                                             for w in lf[k] - exact))
                    j = max(range(i, min(i + 3, len(lines))),
                            key=line_weight)
                    evidence = _excerpt(lines[j], rel[j] | lf[j])
        score = min(1.0, max(win_cov, 0.9 * wide_cov))
        if score >= 0.5:
            hits.append((name, evidence, round(score, 2)))
    return sorted(hits, key=lambda h: -h[2])
def _capped_sorted(paths, missing, label):
    """Bounded enumeration: >MAX_SURFACES entries = missing (fail closed),
    and the list itself never grows unboundedly in memory."""
    out = []
    for p in paths:
        out.append(p)
        if len(out) > MAX_SURFACES:
            missing.append(f"{label} (too many >{MAX_SURFACES})")
            break
    return sorted(out[:MAX_SURFACES])
def surfaces():
    """Return (docs, missing). Missing core surfaces are reported, never
    silently skipped (scout08 #4: zero surfaces used to read as clean)."""
    out, missing = [], []
    total = [0]
    def add(name, path, claim=False):
        if len(out) >= MAX_SURFACES or total[0] > MAX_TOTAL_BYTES:
            if not any("cap" in m for m in missing):
                missing.append("surfaces (count/size cap exceeded)")
            return
        try:
            text = _read_capped(path)
        except ValueError:
            missing.append(f"{name} (oversize >{MAX_SURFACE_BYTES}B)")
            return
        except OSError as e:
            missing.append(f"{name} ({e.__class__.__name__})")
            return
        if not text.strip():
            missing.append(f"{name} (empty)")
            return
        if claim and _claim_expired(path, text):
            return  # stale claim: no longer evidence, not missing
        total[0] += len(text)
        out.append((name, text))
    for p in [HOME / "MEMORY.md", WS / "capri-coordination/INDEX.md",
              WS / "FETCH-CORE.md"]:
        if p.exists():
            add(p.name, p)
        else:
            missing.append(p.name)
    topics = HOME / "memory/topics"
    topic_files = _capped_sorted(topics.glob("*.md"), missing, "memory/topics") if topics.exists() else []
    if not topic_files:
        missing.append("memory/topics/*.md")
    for p in topic_files:
        add(f"topics/{p.name}", p)
    coord = WS / "capri-coordination"
    # REPORTs are evidence; CLAIMs are the primary dedup surface -- both.
    # Lane reports (*/lanes/lane*.md) are evidence too: work recorded
    # only there was invisible to dedup (lane18, 2026-12-22). Bounded
    # by the same caps as every surface (_capped_sorted count,
    # MAX_SURFACE_BYTES/MAX_TOTAL_BYTES in add(); empty/oversize lane
    # report = missing, fail closed like an empty REPORT). The
    # lane*.md name bound excludes non-report catalogs dumped in
    # lanes/ (awesome-mining-2026-12-22: 10 files, 939KB). Absent
    # lanes are not missing: most swarms have none.
    # No 30k truncation: total is ~200KB, truncation hid evidence silently.
    coord_files = (_capped_sorted(coord.glob("*/REPORT.md"), missing, "REPORT.md")
                   + _capped_sorted(coord.glob("*/CLAIM.md"), missing, "CLAIM.md")) \
        if coord.exists() else []
    if not coord_files:
        missing.append("capri-coordination/*/REPORT.md+CLAIM.md")
    for p in coord_files:
        add(f"{p.parent.name}/{p.name}", p)
    lane_files = _capped_sorted(coord.glob("*/lanes/lane*.md"), missing,
                                 "lanes/lane*.md") if coord.exists() else []
    for p in lane_files:
        add(f"{p.parent.parent.name}/lanes/{p.name}", p)
    # Live --acquire reservations are a dedup surface too. Absent dir = no
    # claims yet (not missing); present-but-unreadable fails closed via
    # missing, like every other surface.
    cdir = claim_dir()
    if cdir.exists():
        try:
            # iterdir, not glob: glob suppresses permission errors, which
            # would read as "no claims" -- fail open. iterdir raises.
            claim_files = _capped_sorted(
                (p for p in cdir.iterdir() if p.name.endswith(".claim")),
                missing, "claims/")
        except OSError as e:
            claim_files = []
            missing.append(f"claims/ ({e.__class__.__name__})")
        for p in claim_files:
            add(f"claims/{p.name[:12]}", p, claim=True)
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
def _same_dir(fd, path):
    """True iff path still names the directory fd was opened on (a
    delete/rename+recreate swap changes the inode)."""
    try:
        a, b = os.fstat(fd), os.stat(path)
    except OSError:
        return False
    return (a.st_dev, a.st_ino) == (b.st_dev, b.st_ino)
def _claim_lock(cdir, timeout=30.0):
    """Exclusive flock on the claim DIRECTORY itself, bounded wait.
    Returns fd or None. Locking cdir/.lock was splittable (lane6,
    2026-12-22): deleting .lock while held left the holder on an
    unlinked inode and the next acquirer created+locked a fresh
    .lock -- two holders, both checks pass, fuzzy duplicates both
    reserve. A directory cannot be unlinked while non-empty, and
    identity is re-verified after flocking and before publish/
    release, so a rename+recreate swap fails closed instead of
    splitting the lock. The critical section is one surface check;
    a lock held past the timeout means a stuck holder -- fail
    closed, never proceed unlocked. flock is advisory and
    local-filesystem only (see residuals)."""
    if fcntl is None:
        return None
    deadline = time.monotonic() + timeout
    while True:
        cdir.mkdir(parents=True, exist_ok=True, mode=0o700)
        fd = os.open(cdir, os.O_RDONLY)
        try:
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        os.close(fd)
                        return None
                    time.sleep(0.02)
            if _same_dir(fd, cdir):
                return fd
        except OSError:
            os.close(fd)
            raise
        os.close(fd)  # swapped under us: retry on the live directory
        if time.monotonic() >= deadline:
            return None
        time.sleep(0.02)
def acquire(task, allow_partial=False, owner=None, ttl=DEFAULT_TTL_SECONDS):
    """Atomically check + reserve. 0 acquired, 1 duplicate/held, 2 could not
    check or reserve (fail closed: no reservation is left behind)."""
    owner = _owner(owner)
    if not _valid_owner(owner) or not (0 < ttl <= MAX_TTL_SECONDS):
        print("INCONCLUSIVE \u2014 invalid owner or TTL; no claim reserved")
        return 2
    if len(task) > MAX_TASK_CHARS or len(tokens(task)) <= 1:
        print("INCONCLUSIVE \u2014 fingerprint too short/oversize; no claim reserved")
        return 2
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
        # Prune stale claims under the lock so an expired fingerprint
        # file cannot block link(2); unreadable/empty claims stay and
        # fail closed via surfaces() below.
        try:
            pruned = False
            for p in cdir.iterdir():
                if not p.name.endswith(".claim"):
                    continue
                try:
                    text = _read_capped(p)
                except (OSError, ValueError):
                    continue
                if text.strip() and _claim_expired(p, text):
                    p.unlink(); pruned = True
            if pruned:
                _fsync_dir(cdir)
        except OSError as e:
            print(f"INCONCLUSIVE \u2014 could not prune stale claims: {e}")
            return 2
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
        now = time.time()
        # Task text is single-lined in the body: embedded newlines must
        # not inject owner:/expires: fields ahead of the real ones.
        body = (f"task: {' '.join(task.splitlines())}\n"
                f"tokens: {' '.join(sorted(tokens(task)))}\n"
                f"owner: {owner}\n"
                f"pid: {os.getpid()} host: {socket.gethostname()}\n"
                f"acquired: {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(now))}\n"
                f"expires: {int(now + ttl)}\n")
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
            if not _same_dir(lock_fd, cdir):
                print("INCONCLUSIVE — claim store swapped under lock; "
                      "failing closed, no claim reserved")
                return 2
            try:
                os.link(tmp, final)
            except FileExistsError:
                try:
                    held = _read_capped(final).strip() or "(empty claim)"
                except (OSError, ValueError):
                    held = "(held claim unreadable/oversize)"
                print("LIKELY DUPLICATE — claim already held:\n" + held)
                return 1
            _fsync_dir(cdir)
        except OSError as e:
            print(f"INCONCLUSIVE — could not reserve claim in {cdir}: {e}")
            return 2
        finally:
            tmp.unlink(missing_ok=True)
        print(f"CLAIM ACQUIRED {final.name[:12]} — {task}\n"
              f"owner: {owner} ttl: {ttl}s\n"
              f"release when done/abandoned: claim_check.py --release "
              f"--owner {owner} {task}")
        return 0
    finally:
        os.close(lock_fd)  # closing releases the flock
def release(task, owner=None):
    """Remove this fingerprint's claim. 0 released, 1 none held or not
    the owner, 2 error. Owner-only while the claim is live; an expired
    claim, a legacy claim with no owner field, and empty/corrupt claim
    cleanup may be released by anyone. The prior claim body is printed
    so a mistaken release is visible, not silent."""
    owner = _owner(owner)
    if not _valid_owner(owner):
        print("INCONCLUSIVE \u2014 invalid owner; nothing released")
        return 2
    if len(task) > MAX_TASK_CHARS or len(tokens(task)) <= 1:
        # Never fingerprint-match the empty-token claim file.
        print("INCONCLUSIVE \u2014 fingerprint too short/oversize; nothing released")
        return 2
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
            try:
                held = _read_capped(final).strip() or "(empty claim)"
            except (OSError, ValueError):
                if not final.exists() and not final.is_symlink():
                    raise FileNotFoundError(final)
                # Cleanup of an empty/oversize/corrupt claim stays possible.
                held = "(held claim unreadable/oversize; removing anyway)"
            held_owner = _claim_field(held, "owner")
            if held_owner and held_owner != owner \
                    and not _claim_expired(final, held):
                print(f"claim held by owner {held_owner}; release refused "
                      f"for owner {owner} (live claim, owner-only release)")
                return 1
            if not _same_dir(lock_fd, cdir):
                print("INCONCLUSIVE — claim store swapped under lock; "
                      "nothing released")
                return 2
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
        ("k8s deployment checker health",
         [("r", "kubernetes deployment checker health done"),
          ("x", "unrelated cooking")], True),  # SYN value must be stemmed form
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
        # lane6 fuzzy: skeleton / typo / filler must hit like plain text
        ("g3n3sis d3c4y d3dup m3rg3d pull r3qu3st",
         [("r", "genesis decay dedup merged pull request done")], True),  # leet
        ("\u0262enesis dec\u2c81y dedup merged pull reque\u017ft",
         [("r", "genesis decay dedup merged pull request done")], True),  # small-cap G, Coptic a, long s
        ("g\u0451nesis decay dedup merged pull request",
         [("r", "genesis decay dedup merged pull request done")], True),  # yo decomposes to e
        ("g@nesis dec@y dedup merged pull request",
         [("r", "genesis decay dedup merged pull request done")], True),  # symbol homoglyph
        ("vvire rnerged genesis decay dedup",
         [("r", "wire merged genesis decay dedup done")], True),  # vv/rn skeleton
        ("gnesis decai dedupp mergd",
         [("r", "genesis decay dedup merged done")], True),  # 1-edit typos
        ("genesi decay dedup merged",
         [("r", "genesis decay dedup merged done")], True),  # truncation
        ("genesis decay dedup merged pull request "
         + " ".join(f"filler{i}word" for i in range(30)),
         [("r", "genesis decay dedup merged pull request done")]
         + [(f"d{i}", "unrelated cooking gardening notes")
            for i in range(20)], True),  # filler dilution cap
        # lane6 precision: short-word fuzzy / common+filler must miss
        ("broken heating landlord email",
         [("f", "broken heading landlord email fixed")], False),  # heat/head exact-only
        ("alpha bravo charlie delta "
         + " ".join(f"filler{i}word" for i in range(20)),
         [(f"d{i}", "alpha bravo charlie delta")
          for i in range(20)], False),  # common matched + filler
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
                          ("workspace/capri-coordination/a/REPORT.md", "done"),
                          ("workspace/capri-coordination/swarm/lanes/lane01.md",
                           "# Lane 01\nxylophone marmalade telescope harbor done")]:
            p = home / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text)
        # __file__-anchored store/surfaces: run a copy inside the fixture
        # tree with a bogus $HOME -- if HOME env still redirected anything,
        # surfaces would miss and every acquire would fail closed.
        script = home / "workspace/tools/genesis/claim_check.py"
        script.parent.mkdir(parents=True, exist_ok=True)
        script.write_bytes(pathlib.Path(__file__).resolve().read_bytes())
        env = {**os.environ, "HOME": str(home / "bogus-home")}
        env.pop("CLAIM_CHECK_OWNER", None)
        cli = [sys.executable, str(script)]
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
            # lane18: duplicate recorded only in a lane report is caught;
            # an unrelated task still passes clean.
            ("lane-report-only duplicate caught",
             run("xylophone marmalade telescope harbor"), 1),
            ("clean task passes with lane reports scanned",
             run("quixotic jamboree waterfall cactus"), 0),
            ("plain check sees held claim", run(task), 1),
            ("fuzzy near-duplicate acquire refused",
             run("--acquire", task + " extra"), 1),
            ("homoglyph-variant acquire refused",
             run("--acquire", "z\u0435phyr qu\u0430sar n\u0435bula vortex"), 1),
            ("typo-variant acquire refused",
             run("--acquire", "zephy quasar nebula vortex"), 1),
            ("filler-padded acquire refused",
             run("--acquire", task + " " + " ".join(
                 f"filler{i}word" for i in range(30))), 1),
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
        # Owner-only release + stale expiry (lane7): a live claim refuses
        # a non-owner release and stays held; once expired it neither
        # blocks a plain check/acquire nor needs its owner to release.
        def backdate():
            claim = next(cdir.glob("*.claim"))
            claim.write_text(re.sub(r"^expires:.*$", "expires: 1",
                                    claim.read_text(), flags=re.MULTILINE))
        steps = [
            ("acquire as alice",
             lambda: run("--acquire", "--owner", "alice", task), 0),
            ("non-owner release refused",
             lambda: run("--release", "--owner", "bob", task), 1),
            ("claim still held after refused release",
             lambda: run(task), 1),
            ("backdate claim past TTL", lambda: backdate() or 0, 0),
            ("expired claim does not block plain check",
             lambda: run(task), 0),
            ("expired claim re-acquired by bob (pruned)",
             lambda: run("--acquire", "--owner", "bob",
                         "--ttl-seconds", "3600", task), 0),
            ("alice cannot release bob's live claim",
             lambda: run("--release", "--owner", "alice", task), 1),
            ("owner release succeeds",
             lambda: run("--release", "--owner", "bob", task), 0),
            ("acquire as alice again",
             lambda: run("--acquire", "--owner", "alice", task), 0),
            ("backdate again", lambda: backdate() or 0, 0),
            ("anyone may release an expired claim",
             lambda: run("--release", "--owner", "bob", task), 0),
            ("zero TTL refused",
             lambda: run("--acquire", "--ttl-seconds", "0", task), 2),
            ("owner without value refused",
             lambda: run("--acquire", "--owner"), 2),
        ]
        for name, fn, expect in steps:
            got = fn()
            print(("PASS" if got == expect else "FAIL"), name,
                  f"exit {got} (want {expect})")
            ok = ok and got == expect
        poison = [("empty claim fail-closed", cdir / "empty.claim", ""),
                  ("empty surface fail-closed", home / "MEMORY.md", ""),
                  ("oversize surface fail-closed",
                   home / "workspace/capri-coordination/a/REPORT.md",
                   "x" * (MAX_SURFACE_BYTES + 1))]
        for name, path, text in poison:
            saved_text = path.read_text() if path.exists() else None
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
            got = run(task)
            print(("PASS" if got == 2 else "FAIL"), name,
                  f"exit {got} (want 2)")
            ok = ok and got == 2
            if saved_text is None:
                path.unlink()
            else:
                path.write_text(saved_text)
        left = len(list(cdir.glob("*.claim"))) if cdir.exists() else 0
        print(("PASS" if left == 0 else "FAIL"),
              f"no claim files left after release ({left})")
        ok = ok and left == 0
        # lane6: flock is on the directory, so deleting .lock cannot
        # split it; a rename+recreate swap shows up as inode change.
        lock_fd = _claim_lock(cdir, timeout=5)
        (cdir / ".lock").write_text("stale")
        (cdir / ".lock").unlink()
        second = _claim_lock(cdir, timeout=0.2)
        lock_ok = lock_fd is not None and second is None
        print(("PASS" if lock_ok else "FAIL"),
              ".lock deletion does not split directory flock")
        ok = ok and lock_ok
        if second is not None:
            os.close(second)
        cdir.rename(cdir.with_name(".claims-swapped"))
        cdir.mkdir()
        swapped = lock_fd is not None and not _same_dir(lock_fd, cdir)
        print(("PASS" if swapped else "FAIL"),
              "claim-store swap detected by inode identity")
        ok = ok and swapped
        if lock_fd is not None:
            os.close(lock_fd)
    unit = [
        ("empty surfaces inconclusive", check(task, []), None),
        ("blank surface inconclusive", check(task, [("x", " \n")]), None),
        ("oversize task inconclusive",
         check("zephyr " * 2000, [("x", "zephyr quasar")]), None),
        ("skeleton fingerprint leet",
         fingerprint("g3n3sis d3c4y d3dup"),
         fingerprint("genesis decay dedup")),
        ("skeleton fingerprint rn/vv",
         fingerprint("vvire rnerged"), fingerprint("wire merged")),
    ]
    for name, got, expect in unit:
        print(("PASS" if got == expect else "FAIL"), name)
        ok = ok and got == expect
    print("self-test", "PASS" if ok else "FAIL")
    return 0 if ok else 1
def main():
    args = sys.argv[1:]
    if args == ["--self-test"]:
        return self_test()
    allow_partial = do_acquire = do_release = False
    owner, ttl, words, i = None, DEFAULT_TTL_SECONDS, [], 0
    while i < len(args):
        a = args[i]
        if a == "--allow-partial":
            allow_partial = True
        elif a == "--acquire":
            do_acquire = True
        elif a == "--release":
            do_release = True
        elif a in ("--owner", "--ttl-seconds"):
            if i + 1 >= len(args):
                print(__doc__); return 2
            if a == "--owner":
                owner = args[i + 1]
            else:
                try:
                    ttl = int(args[i + 1])
                except ValueError:
                    print(__doc__); return 2
            i += 1
        elif a.startswith("--"):
            print(__doc__); return 2
        else:
            words.append(a)
        i += 1
    if not words or (do_acquire and do_release) \
            or (owner is not None and not (do_acquire or do_release)) \
            or (ttl != DEFAULT_TTL_SECONDS and not do_acquire):
        print(__doc__); return 2
    task = " ".join(words)  # join unquoted words; never check argv[1] only
    if len(task) > MAX_TASK_CHARS:
        print("INCONCLUSIVE \u2014 task oversize, shorten it")
        return 2
    if do_acquire:
        return acquire(task, allow_partial, owner, ttl)
    if do_release:
        return release(task, owner)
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
