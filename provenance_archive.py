#!/usr/bin/env python3
"""Experiment-level archives of the trace files that committed records pin by SHA-256 and that exist only as untracked
local files (docs/provenance_audit/trace_audit.json). Reads the originals, never changes or deletes them. Each archive
is verified by reading it back and comparing every member's SHA-256 with the hash recorded in the repository.

  .venv/bin/python provenance_archive.py build      archives -> provenance_archives/ (not committed); manifests -> docs/provenance_audit/archives/
  .venv/bin/python provenance_archive.py verify     re-read every archive and check it against its manifest"""
import collections
import hashlib
import json
import os
import re
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
AUDIT, DEST, MANIFESTS = ROOT / "docs/provenance_audit/trace_audit.json", ROOT / "provenance_archives", ROOT / "docs/provenance_audit/archives"
SECRET = re.compile(rb"sk-ant-[A-Za-z0-9_-]{8,}|ANTHROPIC_API_KEY\s*=\s*\S+|-----BEGIN [A-Z ]*PRIVATE KEY-----")


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def groups():
    """experiment -> {local path: (recorded sha256, [records that pin it])}"""
    rows = json.loads(AUDIT.read_text())["rows"]
    out = collections.defaultdict(dict)
    for x in rows:
        if not x["state"].startswith("byte-exact locally"):
            continue
        p = x["local_trace_copy"] or x.get("content_under_another_local_path") or (x["in_record_directory"] or {}).get("path")
        parts = x["record"].split("/")
        exp = parts[1] if len(parts) > 2 else Path(parts[-1]).stem
        out[exp].setdefault(p, (x["recorded_sha256"], []))[1].append(f"{x['record']}::{x['path']}")
    return out


def build():
    DEST.mkdir(exist_ok=True)
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    key = None
    env = Path.home() / ".anthropic_robot_agent.env"
    if env.exists():
        key = env.read_text().strip().split("=", 1)[-1].encode() or None
    index = []
    for exp, files in sorted(groups().items()):
        arc, members, skipped = DEST / f"{exp}.tar.gz", [], []
        if arc.exists():
            sys.exit(f"{arc} exists: nothing is overwritten")
        with tarfile.open(arc, "w:gz", compresslevel=9) as t:
            for p, (want, pinned_by) in sorted(files.items()):
                data = (ROOT / p).read_bytes()
                if hashlib.sha256(data).hexdigest() != want:
                    skipped.append({"path": p, "why": "content no longer matches the recorded hash"})
                elif SECRET.search(data) or (key and key in data):
                    skipped.append({"path": p, "why": "matches a credential pattern"})
                else:
                    t.add(ROOT / p, arcname=p, recursive=False)
                    members.append({"path": p, "sha256": want, "bytes": len(data), "pinned_by": pinned_by})
        man = {"archive": f"provenance_archives/{arc.name}", "archive_sha256": sha_file(arc), "archive_bytes": arc.stat().st_size, "members": members, "members_bytes": sum(m["bytes"] for m in members), "skipped": skipped,
               "originals": "left in place under traces/ (git-ignored); not modified, not deleted"}
        (MANIFESTS / f"{exp}.json").write_text(json.dumps(man, indent=1) + "\n")
        index.append({k: man[k] for k in ("archive", "archive_sha256", "archive_bytes", "members_bytes")} | {"members": len(members), "skipped": len(skipped), "experiment": exp})
    (MANIFESTS / "INDEX.json").write_text(json.dumps({"archives": index, "total_archive_bytes": sum(i["archive_bytes"] for i in index), "total_members": sum(i["members"] for i in index),
                                                      "total_members_bytes": sum(i["members_bytes"] for i in index), "total_skipped": sum(i["skipped"] for i in index)}, indent=1) + "\n")
    verify()


def verify():
    bad, n = [], 0
    for mf in sorted(MANIFESTS.glob("*.json")):
        if mf.name == "INDEX.json":
            continue
        man = json.loads(mf.read_text())
        if "archive" not in man:                                          # other records kept beside the manifests
            continue
        arc = ROOT / man["archive"]
        if not arc.exists() or sha_file(arc) != man["archive_sha256"]:
            bad.append(f"{man['archive']}: missing or changed")
            continue
        want = {m["path"]: m["sha256"] for m in man["members"]}
        with tarfile.open(arc) as t:
            got = {m.name: hashlib.sha256(t.extractfile(m).read()).hexdigest() for m in t if m.isfile()}
        bad += [f"{man['archive']}::{p}" for p in want if got.get(p) != want[p]] + [f"{man['archive']}::{p} (unlisted)" for p in got if p not in want]
        n += len(want)
    print(json.dumps({"members_verified": n - len([b for b in bad if "::" in b]), "problems": bad}))
    if bad:
        sys.exit(1)


if __name__ == "__main__":
    {"build": build, "verify": verify}.get(sys.argv[1] if len(sys.argv) > 1 else "", lambda: sys.exit(__doc__))()
