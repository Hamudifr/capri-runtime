#!/usr/bin/env python3
"""License-safe repo audit for Capri. Stdlib only, terminal-first.

Ideas adapted (own implementation, no copied code):
- License gate + credit rule: MIT/Apache repos audited 2026-12-22 (see report).
- Digest-pinned manifest, fail-closed bounds: HiveForensics-AI/knolo-core (Apache-2.0).
- Probe categories, candidate != confirmed: NVIDIA/garak (Apache-2.0);
  challenge-then-judge finding flow: openhackai/OpenHack (AGPL-3.0, idea only).
- Doctor/measure-before-claim: affaan-m/ECC, 1jehuang/jcode (both MIT).

Safety: repo args are strictly validated before any network use (no path/query
injection into the GitHub API URL). --scan/--manifest never follow symlinks
below the given root, and only read regular files whose size (checked via
lstat before open, re-checked via fstat after a no-follow non-blocking open)
fits the bound -- so FIFOs/devices cannot hang the tool and huge files are
rejected before being read. --manifest fails closed on any symlink/special/
oversize file (a digest must be complete); --scan skips such files (a
candidate finder must not read outside its root).

Usage:
  repo_license_audit.py owner/repo [owner/repo ...]   # live GitHub license gate
  repo_license_audit.py --manifest DIR                # sha256 manifest + root digest
  repo_license_audit.py --scan DIR                    # risky-pattern candidates (not confirmed)
  repo_license_audit.py --self-test
"""
import hashlib, json, os, re, stat, sys, urllib.parse, urllib.request

COPY_OK = {"MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "CC-BY-4.0", "ISC", "Unlicense"}
IDEA_ONLY = {"AGPL-3.0", "GPL-2.0", "GPL-3.0", "LGPL-2.1", "LGPL-3.0", "CC-BY-NC-4.0", "CC-BY-NC-SA-4.0"}

def classify(spdx, license_first_line=""):
    """Return (verdict, rule). NOASSERTION/none -> read LICENSE text, else held."""
    if spdx in COPY_OK:
        return "copy-with-credit", f"{spdx}: copy/adapt allowed, keep copyright+license notice, credit source"
    if spdx in IDEA_ONLY:
        return "idea-only", f"{spdx}: do NOT copy code/text into Capri; clean-room idea only (share-alike if distributed)"
    head = license_first_line.strip().lower()
    if head.startswith("mit license"):
        return "copy-with-credit", "LICENSE file is MIT (GitHub NOASSERTION): copy/adapt with credit"
    if head.startswith("apache license"):
        return "copy-with-credit", "LICENSE file is Apache (GitHub NOASSERTION): copy/adapt with credit+NOTICE"
    if "affero" in head or "gnu general public" in head:
        return "idea-only", "LICENSE file is GPL/AGPL: idea only, no copying"
    return "held", "no recognized license: held until LICENSE read; public on GitHub != free to copy"

# GitHub owner: 1-39 chars, alnum/single hyphens, no leading/trailing hyphen.
# Repo: 1-100 chars of alnum . _ - ("." / ".." excluded). Anything else --
# extra path segments, "..", %2f, ?query, #frag, @, whitespace, other hosts --
# is rejected before the value is ever interpolated into an API URL.
_OWNER_RE = re.compile(r"[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}\Z")
_REPO_RE = re.compile(r"[A-Za-z0-9._-]{1,100}\Z")

def validate_repo(arg):
    """Normalize 'owner/repo' or 'https://github.com/owner/repo' or raise ValueError."""
    if not isinstance(arg, str) or not arg or arg != arg.strip():
        raise ValueError(f"invalid repo: {arg!r} (expected owner/repo)")
    s = arg
    if s.startswith("https://github.com/"):
        s = s[len("https://github.com/"):]
    elif "://" in s or s.startswith(("git@", "github.com/", "www.")):
        raise ValueError(f"invalid repo: {arg!r} (expected owner/repo or https://github.com/owner/repo)")
    s = s[:-1] if s.endswith("/") else s
    parts = s.split("/")
    if len(parts) != 2 or len(parts[0]) > 39 or not _OWNER_RE.fullmatch(parts[0]) \
            or not _REPO_RE.fullmatch(parts[1]) or parts[1] in (".", ".."):
        raise ValueError(f"invalid repo: {arg!r} (expected owner/repo)")
    return f"{parts[0]}/{parts[1]}"

def fetch_repo(repo):
    repo = validate_repo(repo)  # before any network use
    owner, name = (urllib.parse.quote(p, safe="") for p in repo.split("/"))
    def get(url):
        req = urllib.request.Request(url, headers={"User-Agent": "capri-repo-audit", "Accept": "application/vnd.github+json"})
        return json.load(urllib.request.urlopen(req, timeout=20))
    d = get(f"https://api.github.com/repos/{owner}/{name}")
    spdx = (d.get("license") or {}).get("spdx_id")
    first = ""
    if spdx in (None, "NOASSERTION"):
        try:
            import base64
            lic = get(f"https://api.github.com/repos/{owner}/{name}/license")
            txt = base64.b64decode(lic["content"]).decode("utf-8", "ignore").strip()
            first = txt.splitlines()[0] if txt else ""
        except Exception:
            pass
    verdict, rule = classify(spdx, first)
    return {"repo": repo, "spdx": spdx, "license_first_line": first, "verdict": verdict,
            "rule": rule, "stars": d.get("stargazers_count"), "pushed_at": d.get("pushed_at"),
            "description": d.get("description")}

class _UnsafeFile(Exception):
    """Symlink, non-regular file (FIFO/device/socket), or oversize: never read it."""

def _read_regular(path, max_bytes):
    """Read a regular file of at most max_bytes, or raise _UnsafeFile/OSError.

    Type+size are checked with lstat BEFORE open, so a FIFO is never opened
    (opening one blocks) and a huge file is never read. The open itself is
    O_NOFOLLOW|O_NONBLOCK and the fd is fstat-rechecked (same inode, regular,
    within bound) so a swap between lstat and open cannot redirect the read
    to a symlink target, FIFO, or device; the read is capped at max_bytes+1
    so a file growing mid-read cannot exceed the bound either.
    """
    st = os.lstat(path)
    if not stat.S_ISREG(st.st_mode):  # covers symlink, FIFO, device, socket, dir
        raise _UnsafeFile(f"not a regular file: {path}")
    if st.st_size > max_bytes:
        raise _UnsafeFile(f"oversize ({st.st_size} > {max_bytes} bytes): {path}")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) \
        | getattr(os, "O_CLOEXEC", 0)
    fd = os.open(path, flags)
    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode) or (fst.st_dev, fst.st_ino) != (st.st_dev, st.st_ino) \
                or fst.st_size > max_bytes:
            raise _UnsafeFile(f"changed or unsafe on open: {path}")
        chunks, remaining = [], max_bytes + 1
        while remaining > 0:
            chunk = os.read(fd, min(65536, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        data = b"".join(chunks)
        if len(data) > max_bytes:
            raise _UnsafeFile(f"grew past bound while reading: {path}")
        return data
    finally:
        os.close(fd)

def _check_root(root):
    # The root itself is the caller's explicit choice (a symlinked root is
    # followed once, here); everything below it must not escape via symlink.
    try:
        st = os.stat(root)
    except OSError as e:
        raise SystemExit(f"fail-closed: cannot stat root {root}: {e.strerror}")
    if not stat.S_ISDIR(st.st_mode):
        raise SystemExit(f"fail-closed: root is not a directory: {root}")

def _walk(root):
    """Yield (dirpath, filenames) without descending into symlinked dirs.

    Yields symlinked dir names separately via the second element being None:
    (path, None) marks a symlinked directory the caller must not enter.
    """
    def onerror(e):
        raise SystemExit(f"fail-closed: cannot walk {e.filename}: {e.strerror}")
    for dirpath, dirnames, filenames in os.walk(root, topdown=True,
                                                onerror=onerror, followlinks=False):
        dirnames.sort()
        for d in list(dirnames):
            if os.path.islink(os.path.join(dirpath, d)):
                dirnames.remove(d)
                yield os.path.join(dirpath, d), None
        yield dirpath, sorted(filenames)

def manifest(root, max_files=5000, max_bytes=50_000_000):
    """Deterministic sha256 manifest; fail closed on symlinks/overflow (knolo idea)."""
    _check_root(root)
    entries, total = [], 0
    for dirpath, filenames in _walk(root):
        if filenames is None:
            raise SystemExit(f"fail-closed: symlink {dirpath}")
        for name in filenames:
            if len(entries) >= max_files:
                raise SystemExit("fail-closed: manifest bounds exceeded (too many files)")
            path = os.path.join(dirpath, name)
            try:
                data = _read_regular(path, max_bytes - total)
            except _UnsafeFile as e:
                raise SystemExit(f"fail-closed: {e}")
            except OSError as e:
                raise SystemExit(f"fail-closed: cannot read {path}: {e.strerror}")
            total += len(data)
            entries.append({"path": os.path.relpath(path, root), "bytes": len(data),
                            "sha256": hashlib.sha256(data).hexdigest()})
    root_digest = hashlib.sha256(
        "".join(f"{e['path']}\0{e['sha256']}\n" for e in entries).encode()).hexdigest()
    return {"root": root, "files": len(entries), "bytes": total,
            "root_sha256": root_digest, "entries": entries}

PROBES = [  # garak-style categories; hits are candidates, need PoC to confirm (OpenHack flow)
    ("remote-exec", re.compile(r"curl[^\n]*\|\s*(sh|bash)|wget[^\n]*\|\s*(sh|bash)")),
    ("dynamic-exec", re.compile(r"\beval\(|\bexec\(|os\.system\(|subprocess[^\n]*shell\s*=\s*True")),
    ("secret-name", re.compile(r"(?i)(api[_-]?key|secret|password|token)\s*=\s*['\"][^'\"]{8,}")),
    ("prompt-override", re.compile(r"(?i)ignore (all )?(previous|prior) instructions|system prompt")),
]

def scan(root, max_files=5000, max_file_bytes=5_000_000, max_total_bytes=50_000_000):
    """Candidate hits under root. Symlinks (file or dir), non-regular files
    (FIFO/device/socket) and oversize files are skipped unread, so a scan
    cannot escape root, hang on a FIFO, or blow up on a huge file. Bounds on
    file count / total bytes fail closed rather than returning a partial
    scan that looks complete."""
    _check_root(root)
    hits, seen, total = [], 0, 0
    for dirpath, filenames in _walk(root):
        if filenames is None:
            continue  # symlinked dir: never descend (escape)
        for name in filenames:
            seen += 1
            if seen > max_files:
                raise SystemExit("fail-closed: scan bounds exceeded (too many files)")
            path = os.path.join(dirpath, name)
            try:
                data = _read_regular(path, max_file_bytes)
            except (_UnsafeFile, OSError):
                continue  # symlink/special/oversize/unreadable: skip, never read
            total += len(data)
            if total > max_total_bytes:
                raise SystemExit("fail-closed: scan bounds exceeded (too many bytes)")
            for i, line in enumerate(data.decode("utf-8", "ignore").splitlines(), 1):
                for cat, pat in PROBES:
                    if pat.search(line):
                        hits.append({"candidate": cat, "file": os.path.relpath(path, root),
                                     "line": i, "status": "candidate-not-confirmed-needs-PoC"})
    return hits

def self_test():
    assert classify("MIT")[0] == "copy-with-credit"
    assert classify("Apache-2.0")[0] == "copy-with-credit"
    assert classify("AGPL-3.0")[0] == "idea-only"
    assert classify("NOASSERTION", "MIT License")[0] == "copy-with-credit"
    assert classify(None, "")[0] == "held"
    # repo arg validation: legit forms pass, injection/traversal rejected pre-network
    assert validate_repo("Hamudifr/Capri") == "Hamudifr/Capri"
    assert validate_repo("https://github.com/Hamudifr/Capri") == "Hamudifr/Capri"
    assert validate_repo("https://github.com/Hamudifr/Capri/") == "Hamudifr/Capri"
    assert validate_repo("a/b") == "a/b"
    for bad in ["", "owner", "a/b/c", "../etc", "owner/..", "owner/.", "a//b",
                "owner/repo?x=1", "owner/repo#frag", "owner%2frepo", "own er/repo",
                "-owner/repo", "owner-/repo", "own--er/repo", "owner/repo/extra",
                "https://evil.com/a/b", "http://github.com/a/b", "git@github.com:a/b",
                "github.com/a/b", "owner/repo ", "owner\\repo", "owner/repo\n",
                "a" * 40 + "/repo", "a-" * 38 + "a/repo", "owner/" + "r" * 101]:
        try:
            validate_repo(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"validate_repo accepted {bad!r}")
    import tempfile
    with tempfile.TemporaryDirectory() as td, tempfile.TemporaryDirectory() as outside:
        with open(os.path.join(td, "a.txt"), "w") as f:
            f.write("hello\n")
        with open(os.path.join(td, "b.py"), "w") as f:
            f.write("x = eval('1')\n")
        m1, m2 = manifest(td), manifest(td)
        assert m1["root_sha256"] == m2["root_sha256"] and m1["files"] == 2
        hits = scan(td)
        assert len(hits) == 1 and hits[0]["candidate"] == "dynamic-exec"
        # symlink escape: file and dir links to outside must never be read
        with open(os.path.join(outside, "evil.py"), "w") as f:
            f.write("x = eval('1')\n")
        os.symlink(os.path.join(outside, "evil.py"), os.path.join(td, "link.py"))
        os.symlink(outside, os.path.join(td, "linkdir"))
        assert [h["file"] for h in scan(td)] == ["b.py"], scan(td)
        for fn in (manifest,):  # manifest fails closed on either symlink kind
            try:
                fn(td)
            except SystemExit:
                pass
            else:
                raise AssertionError("manifest accepted symlinks")
        os.unlink(os.path.join(td, "link.py"))
        try:
            manifest(td)  # symlinked dir alone still fails closed
        except SystemExit:
            pass
        else:
            raise AssertionError("manifest accepted symlinked dir")
        os.unlink(os.path.join(td, "linkdir"))
        # FIFO: scan skips it, manifest fails closed -- neither may hang
        if hasattr(os, "mkfifo"):
            os.mkfifo(os.path.join(td, "pipe"))
            assert [h["file"] for h in scan(td)] == ["b.py"]
            try:
                manifest(td)
            except SystemExit:
                pass
            else:
                raise AssertionError("manifest accepted FIFO")
            os.unlink(os.path.join(td, "pipe"))
        # oversize: rejected by size before read (sparse file, tiny bound)
        with open(os.path.join(td, "big.py"), "wb") as f:
            f.write(b"x = eval('1')\n")
            f.truncate(10_000_000)
        assert [h["file"] for h in scan(td, max_file_bytes=1024)] == ["b.py"]
        try:
            manifest(td, max_bytes=1024)
        except SystemExit:
            pass
        else:
            raise AssertionError("manifest accepted oversize file")
        os.unlink(os.path.join(td, "big.py"))
        # root validation: file / missing root is an error, not an empty result
        for bad_root in [os.path.join(td, "a.txt"), os.path.join(td, "nope")]:
            for fn in (scan, manifest):
                try:
                    fn(bad_root)
                except SystemExit:
                    pass
                else:
                    raise AssertionError(f"{fn.__name__} accepted root {bad_root}")
    print("self-test PASS")

if __name__ == "__main__":
    args = sys.argv[1:]
    if args == ["--self-test"]:
        self_test()
    elif len(args) == 2 and args[0] == "--manifest":
        print(json.dumps(manifest(args[1]), indent=1))
    elif len(args) == 2 and args[0] == "--scan":
        print(json.dumps(scan(args[1]), indent=1))
    elif args and not args[0].startswith("--"):
        try:
            repos = [validate_repo(a) for a in args]  # validate all before any fetch
        except ValueError as e:
            print(e, file=sys.stderr); sys.exit(2)
        for repo in repos:
            print(json.dumps(fetch_repo(repo)))
    else:
        print(__doc__); sys.exit(2)
