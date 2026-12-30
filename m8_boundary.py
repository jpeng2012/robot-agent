#!/usr/bin/env python3
"""SCALE001-M8-R0: trusted boundary checks used by the outer loop (pure Python; no model call, no simulator).

  inside(path, root)         canonical containment: the path must resolve inside root and no component below root may
                             be a symbolic link (a link is refused even when it points back inside)
  scan_text(s)               credential / privileged-information / protected-partition findings in a free-text string
  scan_tree(dir)             the same over every string leaf of stored JSON / JSONL files (counts only, never values)
  scrub_env(env)             the environment a candidate execution may see: an explicit allowlist of names
  verify_memory()            rebuilds the M7 library and experience products and compares them byte for byte with the
                             stored files; raises unless identical. Called before any acquisition context is built.
  keyscan(diff)              pre-commit scan of a staged diff. A match is tolerated only when the added line is, exactly,
                             a line registered for that file in the COMMITTED docs/scale001/m8/keyscan_synthetic_fixtures.json.
  read_small(path, root, n)  bounded read of a regular file through one no-follow descriptor

  .venv/bin/python m8_boundary.py keyscan            exit 1 on any unregistered match (run before every commit)
  .venv/bin/python m8_boundary.py scan <dir>         free-text scan of projected traces
  .venv/bin/python m8_boundary.py verify-memory"""
import hashlib
import json
import os
import re
import stat
import subprocess
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FIXTURES = ROOT / "docs/scale001/m8/keyscan_synthetic_fixtures.json"
PROTECTED_SEEDS = (range(10600, 10660), range(10900, 11000))          # as m7_trace_projection.PROTECTED_SEEDS
CREDENTIAL = {
    "anthropic_key": re.compile(r"sk-ant-[A-Za-z0-9_-]{8,}"),
    "openai_key": re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}"),
    "hf": re.compile(r"\bhf_[A-Za-z0-9]{20,}"),
    "aws_key": re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    "github": re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{20,})"),
    "slack": re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}"),
    "private_key": re.compile(r"BEGIN [A-Z ]*PRIVATE KEY"),
    "bearer": re.compile(r"\bBearer\s+[A-Za-z0-9._-]{20,}"),
    "assigned": re.compile(r"[A-Za-z0-9_]*(?:api[_-]?key|token|secret|passw(?:or)?d)[A-Za-z0-9_]*['\"]?\s*[=:]\s*['\"]?[A-Za-z0-9_\-/+.]{8,}", re.I),
    "environ_dump": re.compile(r"/proc/[\w-]+/environ|\.anthropic_robot_agent\.env|huggingface/token|os\.environ|\bprintenv\b|\bgetenv\b", re.I),
}
_W = r"(?<![A-Za-z0-9])"                                               # word edges that treat "_" as a separator, so block_poses and is_success_flag match
PRIVILEGED = {
    "privileged_word": re.compile(_W + r"(?:privileged|priv_[\w.-]+|oracle)", re.I),
    "privileged_field": re.compile(_W + r"(?:is[_\s-]?success|success[_\s-]?signal|check[_\s-]?success|(?:object|block|actor)[_\s-]?poses?|get[_\s-]?pose|evaluator[_\s-]?seed|construct[_\s-]?valid|b[23][_\s-]?on[_\s-]?b[12])", re.I),
    "contact4": re.compile(r"contact[-_\s]?4(?!\d)", re.I),
}
NUMBER = re.compile(r"(?<!\d)\d{5,}(?!\d)")                           # 010612, 10612. and seed10612.json all count
HEX = re.compile(r"^[0-9a-f]{32,}$")
DIGEST_FIELD = re.compile(r"(?:sha256|hash)$")                         # only a value of a digest-named field is exempt from the seed rule (scan_tree)
FORMAT_CHARS = re.compile(r"[\u00ad\u200b-\u200f\u2060-\u2064\ufeff]")
ENV_ALLOW = ("PATH", "HOME", "LANG", "LC_ALL", "TZ", "TMPDIR", "PYTHONHASHSEED", "VIRTUAL_ENV")


class BoundaryError(Exception):
    pass


def inside(path, root):
    """The canonical path if `path` is inside `root` without passing through a symbolic link; BoundaryError otherwise."""
    root, p = Path(root).resolve(), Path(path)
    p = p if p.is_absolute() else root / p
    try:
        rel = Path(os.path.normpath(p)).relative_to(root)
    except ValueError:
        raise BoundaryError(f"{Path(path).name}: outside {root.name}") from None
    cur = root
    for part in rel.parts:
        cur = cur / part
        if cur.is_symlink():
            raise BoundaryError(f"{Path(path).name}: symbolic link in the path")
    if p.resolve() != root / rel:
        raise BoundaryError(f"{Path(path).name}: does not resolve inside {root.name}")
    return root / rel


def scan_text(s, digest=False):
    """Sorted finding categories in one string, after Unicode compatibility folding and removal of invisible format
    characters. A protected seed is any digit run whose value is in a protected range. `digest`: the caller states
    that the string is the value of a digest field (a hex digest may contain any digits)."""
    s = FORMAT_CHARS.sub("", unicodedata.normalize("NFKC", s))
    out = {f"credential:{k}" for k, r in CREDENTIAL.items() if r.search(s)} | {f"privileged:{k}" for k, r in PRIVILEGED.items() if r.search(s)}
    if not (digest and HEX.match(s)) and any(int(n) in r for n in NUMBER.findall(s) for r in PROTECTED_SEEDS):
        out.add("protected:seed")
    return sorted(out)


def _strings(obj, path=""):
    if isinstance(obj, str):
        yield path, obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield f"{path}/<key>", str(k)                              # keys are text too (wildcard schemas let a record choose them)
            yield from _strings(v, f"{path}/{k}")
    elif isinstance(obj, list):
        for v in obj:
            yield from _strings(v, f"{path}/[]")


def scan_obj(obj):
    """Sorted finding categories over every key and string leaf of a parsed JSON value."""
    return sorted({c for path, t in _strings(obj) for c in scan_text(t, digest=bool(DIGEST_FIELD.search(path)))})


def scan_tree(directory, skip=()):
    """{"files", "strings", "findings": {category: {"n", "fields": {field path: n}, "files": n}}}; no matched text is returned.
    EVERY regular file is read (any name, any suffix); a file that is not JSON or JSON lines is itself a finding.
    `skip` names files to leave out; only the stored-projection scan uses it, for the projection manifest, which lists
    the NAMES of the dropped keys and is not trace content."""
    files = strings = 0
    found = {}

    def hit(cat, path, f):
        c = found.setdefault(cat, {"n": 0, "fields": {}, "files": set()})
        c["n"] += 1
        c["fields"][path] = c["fields"].get(path, 0) + 1
        c["files"].add(str(f))

    for f in sorted(x for x in Path(directory).rglob("*") if x.is_file()):
        if f.name in skip:
            continue
        files += 1
        try:
            text = f.read_text()
            try:
                docs = [json.loads(text)]
            except json.JSONDecodeError:
                docs = [json.loads(line) for line in text.split("\n") if line.strip()]
        except (UnicodeDecodeError, json.JSONDecodeError):
            hit("format:not_json", "", f)
            continue
        for doc in docs:
            for path, t in _strings(doc):
                strings += 1
                for cat in scan_text(t, digest=bool(DIGEST_FIELD.search(path))):
                    hit(cat, re.sub(r"/<key>$", "/<key>", path), f)
    return {"files": files, "strings": strings, "findings": {k: {"n": v["n"], "fields": v["fields"], "files": len(v["files"])} for k, v in sorted(found.items())}}


def read_small(path, root, max_bytes):
    """Bytes of a regular file inside root, read through ONE descriptor opened without following a link, so the
    type, the size and the content are those of the same file (no check-then-read gap)."""
    p = inside(path, root)
    try:
        fd = os.open(p, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError as e:
        raise BoundaryError(f"{Path(path).name}: cannot be opened as a plain file ({e.__class__.__name__})") from None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size > max_bytes or st.st_nlink != 1:
            raise BoundaryError(f"{Path(path).name}: must be a regular, singly linked file of at most {max_bytes} bytes")
        return os.read(fd, max_bytes + 1)[:max_bytes]
    finally:
        os.close(fd)


def scrub_env(env=None):
    env = os.environ if env is None else env
    return {k: env[k] for k in ENV_ALLOW if k in env}


def verify_memory():
    """Hashes of the verified M7 products. Raises BoundaryError when a stored product differs from a fresh build."""
    import m7_experience as EXP
    import m7_library as LIB
    bad = [n for n, t in LIB.products().items() if not (LIB.OUT / n).exists() or (LIB.OUT / n).read_text() != t]
    if not EXP.OUT.exists() or EXP.OUT.read_text() != EXP.text_of():
        bad.append(EXP.OUT.name)
    if bad:
        raise BoundaryError(f"M7 memory differs from its sources: {bad}; no acquisition context is built from it")
    return {**{n: hashlib.sha256((LIB.OUT / n).read_bytes()).hexdigest() for n in sorted(LIB.products())}, EXP.OUT.name: hashlib.sha256(EXP.OUT.read_bytes()).hexdigest()}


HUNK = re.compile(r"^@@ -\d+(?:,(\d+))? \+\d+(?:,(\d+))? @@")
DIFF_CMD = ["git", "diff", "--cached", "-U0", "--no-color", "--no-ext-diff", "--no-textconv", "--text", "--src-prefix=a/", "--dst-prefix=b/"]
REGISTRY = "docs/scale001/m8/keyscan_synthetic_fixtures.json"


def committed_fixtures():
    """The registry AS COMMITTED (HEAD). A registry edited in the working tree or in the same commit cannot excuse a
    line of that commit; only fixtures under tests/ count."""
    p = subprocess.run(["git", "show", f"HEAD:{REGISTRY}"], capture_output=True, text=True, cwd=ROOT)
    fx = json.loads(p.stdout)["fixtures"] if p.returncode == 0 else []
    return [f for f in fx if f["file"].startswith("tests/")]


def keyscan(diff=None, fixtures=None):
    """Counts only. `unregistered` must be 0 before a commit. Every ADDED line of every hunk is scanned (hunk line
    counts are followed, so content that itself starts with "++" is still content; lines are split on LF only; binary
    files are diffed as text). A match is tolerated only when the sha256 of the stripped line is registered for that
    file in the committed registry (the registry holds hashes, so it never repeats a credential-shaped string)."""
    if diff is None:
        diff = subprocess.run(DIFF_CMD, capture_output=True, cwd=ROOT, check=True).stdout.decode("utf-8", "replace")
    fx = committed_fixtures() if fixtures is None else [f for f in fixtures if f["file"].startswith("tests/")]
    allowed = {(f["file"], h) for f in fx for h in f["line_sha256"]}
    pats = [r for k, r in CREDENTIAL.items() if k != "environ_dump"]   # value-shaped patterns; naming a credential file is not a key
    cur, hits, synthetic, files, minus, plus = None, 0, 0, set(), 0, 0
    for line in diff.split("\n"):
        if minus or plus:                                              # inside a hunk: classify by the counts of its header
            if line.startswith("-") and minus:
                minus -= 1
            elif line.startswith("+") and plus:
                plus -= 1
                body = line[1:]
                if any(r.search(body) for r in pats):
                    if (cur, hashlib.sha256(body.strip().encode()).hexdigest()) in allowed:
                        synthetic += 1
                    else:
                        hits += 1
                        files.add(cur or "?")
            continue
        m = HUNK.match(line)
        if m:
            minus, plus = int(m.group(1) or 1), int(m.group(2) or 1)
        elif line.startswith("+++ "):
            name = line[4:].split("\t")[0].strip('"')
            cur = name[2:] if name.startswith("b/") else None
    return {"unregistered": hits, "registered_synthetic": synthetic, "files_with_unregistered": sorted(files)}


if __name__ == "__main__":
    a = sys.argv[1:]
    if a == ["keyscan"]:
        r = keyscan()
        print(json.dumps(r))
        sys.exit(1 if r["unregistered"] else 0)
    elif len(a) == 2 and a[0] == "scan":
        print(json.dumps(scan_tree(a[1], skip=("manifest.json",)), indent=1))
    elif a == ["verify-memory"]:
        print(json.dumps(verify_memory(), indent=1))
    else:
        sys.exit(__doc__)
