#!/usr/bin/env python3
"""Read-only provenance audit of file hashes recorded in JSON files under docs/. For every recorded (path, sha256) whose
path is missing or no longer matches, look for the recorded content in the file's Git history. Nothing is modified.

  .venv/bin/python provenance_audit.py > docs/provenance_audit/audit.json"""
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HEX = re.compile(r"^[0-9a-f]{64}$")
PATHLIKE = re.compile(r"^[\w./-]+\.(py|json|jsonl|md|txt|yaml|yml|toml|pt|npz|npy|csv|sh|lock|xml|usd|parquet)$")


def git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True).stdout


def pairs(o):
    if isinstance(o, dict):
        for k, v in o.items():
            if isinstance(v, str) and HEX.match(v) and (PATHLIKE.match(k) or (ROOT / k).is_file()):
                yield k, v
            else:
                yield from pairs(v)
    elif isinstance(o, list):
        for v in o:
            yield from pairs(v)


_hist = {}


def history(path):
    """sha256 of every committed version of `path` -> (first commit holding it, date), oldest first."""
    if path not in _hist:
        h = {}
        for line in reversed(git("log", "--all", "--format=%h %ad", "--date=short", "--", path).decode().splitlines()):
            c, d = line.split()
            blob = git("show", f"{c}:{path}")
            h.setdefault(hashlib.sha256(blob).hexdigest(), (c, d))
        _hist[path] = h
    return _hist[path]


_blobs = None


def snapshot(path, sha):
    """The recorded content kept under another path: any Git object (reachable or not), else an untracked local copy."""
    global _blobs
    if _blobs is None:
        _blobs = {}
        for line in git("cat-file", "--batch-all-objects", "--batch-check").decode().splitlines():
            o, t, n = line.split()
            if t == "blob" and int(n) < 3_000_000:
                _blobs.setdefault(hashlib.sha256(git("cat-file", "blob", o)).hexdigest(), o)
    if sha in _blobs:
        out = git("log", "--all", "--reverse", "--find-object=" + _blobs[sha], "--format=%h %ad", "--date=short", "--name-only").decode().split()
        return {"git_blob": _blobs[sha][:10], "commit": out[0] if out else None, "date": out[1] if out else None, "as": out[2] if len(out) > 2 else None}
    stem = Path(path).stem
    for f in (ROOT / "traces").rglob(f"*{stem}*"):
        if f.is_file() and f.stat().st_size < 3_000_000 and hashlib.sha256(f.read_bytes()).hexdigest() == sha:
            return {"untracked_local_copy": str(f.relative_to(ROOT))}
    return None


def kind(path):
    if path == "docs/agent_campaign/budget.json":
        return "historical budget reallocation"
    if path.startswith("tests/") or path.endswith(".md"):
        return "documentation and test change"
    if path.startswith("traces/") or path.startswith("docs/"):
        return "experimental artifact (trace, result or record)"
    if re.search(r"evaluat|goal|verify|plan_check|_gate|safety|budget", path):
        return "evaluator or protected configuration"
    if re.search(r"policy|provider|programs/|capabilit|checkpoint|\.pt$", path):
        return "frozen policy or provider"
    if path.startswith("src/") or re.search(r"worker|blackbox|server|sim|env|loop|runtime|agent|coder", path):
        return "runtime or simulator"
    return "experiment script (study, collection, analysis)"


def main():
    rows, checked = [], 0
    tracked = set(git("ls-files").decode().splitlines())
    for rec in sorted((ROOT / "docs").rglob("*.json")):
        try:
            data = json.loads(rec.read_text())
        except Exception:
            continue
        r = str(rec.relative_to(ROOT))
        rc = git("log", "--format=%h %ad", "--date=short", "--diff-filter=A", "--", r).decode().split()
        for path, sha in pairs(data):
            checked += 1
            f = ROOT / path
            state = "missing" if not f.is_file() else ("match" if hashlib.sha256(f.read_bytes()).hexdigest() == sha else "mismatch")
            if state == "match":
                continue
            found = history(path).get(sha)
            snap = None if found or state != "mismatch" else snapshot(path, sha)
            at_record = hashlib.sha256(git("show", f"{rc[0]}:{path}")).hexdigest() == sha if rc and state == "mismatch" else None
            rows.append({"record": r, "record_added": rc[:2], "path": path, "recorded_sha256": sha, "state": state, "tracked_now": path in tracked,
                         "ever_committed": bool(history(path)), "recoverable_from": list(found) if found else None, "matches_at_record_commit": at_record,
                         "snapshot_copy": snap, "kind": kind(path)})
    json.dump({"head": git("rev-parse", "--short", "HEAD").decode().strip(), "recorded_hashes_checked": checked, "not_matching": rows}, sys.stdout, indent=1)


def trace_audit():
    """Second pass (read-only): the recorded pairs whose path is not a repository path. Each is resolved against the
    record's own directory, against local trace directories and against the members of archives committed under docs/
    or provenance_archives/.
    Usage: .venv/bin/python provenance_audit.py traces > docs/provenance_audit/trace_audit.json"""
    import collections
    import os
    import tarfile
    first = json.loads((ROOT / "docs/provenance_audit/audit.json").read_text())
    refs = [x for x in first["not_matching"] if x["state"] == "missing"]
    tracked = set(git("ls-files").decode().splitlines())
    names = {Path(x["path"]).name for x in refs}
    by_name = collections.defaultdict(list)                               # basename -> local files under traces/
    for dp, _, fn in os.walk(ROOT / "traces"):
        for f in fn:
            if f in names:
                by_name[f].append(Path(dp) / f)
    cache = {}

    def sha(p):
        if p not in cache:
            h = hashlib.sha256()
            with open(p, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
            cache[p] = h.hexdigest()
        return cache[p]
    archived = {}                                                         # sha256 -> "archive::member" for archives committed under docs/ or provenance_archives/
    for arc in sorted([*(ROOT / "docs").rglob("*.tar.gz"), *(ROOT / "provenance_archives").glob("*.tar.gz")]):
        rel = str(arc.relative_to(ROOT))
        if rel not in tracked:
            continue
        try:
            with tarfile.open(arc) as t:
                for m in t:
                    if m.isfile() and Path(m.name).name in names:
                        archived.setdefault(hashlib.sha256(t.extractfile(m).read()).hexdigest(), f"{rel}::{m.name}")
        except (tarfile.TarError, OSError):
            continue
    rows = []
    for x in refs:
        rec_dir, path, want = (ROOT / x["record"]).parent, x["path"], x["recorded_sha256"]
        row = {"record": x["record"], "path": path, "recorded_sha256": want, "in_record_directory": None, "local_trace_copy": None, "committed_archive_member": archived.get(want), "same_path_other_content": []}
        beside = rec_dir / path
        if beside.is_file():
            row["in_record_directory"] = {"path": str(beside.relative_to(ROOT)), "tracked": str(beside.relative_to(ROOT)) in tracked, "matches": sha(beside) == want}
        for p in by_name.get(Path(path).name, []):
            if str(p).endswith("/" + path):
                if sha(p) == want:
                    row["local_trace_copy"] = row["local_trace_copy"] or str(p.relative_to(ROOT))
                else:
                    row["same_path_other_content"].append(str(p.relative_to(ROOT)))
        if not row["local_trace_copy"] and not (row["in_record_directory"] or {}).get("matches"):
            other = next((p for p in by_name.get(Path(path).name, []) if sha(p) == want), None)
            row["content_under_another_local_path"] = str(other.relative_to(ROOT)) if other else None
        in_git = bool(row["committed_archive_member"] or ((row["in_record_directory"] or {}).get("matches") and row["in_record_directory"]["tracked"]))
        local = bool(row["local_trace_copy"] or row.get("content_under_another_local_path") or (row["in_record_directory"] or {}).get("matches"))
        row["state"] = "byte-exact in Git" if in_git else "byte-exact locally only (untracked)" if local else "different content at the recorded path" if row["same_path_other_content"] or row["in_record_directory"] else "unresolved"
        rows.append(row)
    json.dump({"head": git("rev-parse", "--short", "HEAD").decode().strip(), "references": len(rows), "rows": rows}, sys.stdout, indent=1)


if __name__ == "__main__":
    trace_audit() if sys.argv[1:] == ["traces"] else main()
