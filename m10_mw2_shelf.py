#!/usr/bin/env python3
"""SCALE001-M10 external skill reuse: the external reference shelf (TRUSTED SIDE builder; the shelf itself is untrusted data).
Turn 101. Builds the five-skill shelf approved in turn 99 from a local copy of the pinned upstream tree, file by file against
docs/scale001/m10/external_skills/shelf_proposal.json. Nothing upstream is imported, executed or interpreted here: files are
read as bytes, hashed and copied.

  python3 -I m10_mw2_shelf.py build <upstream copy> [<dest>]     once; refuses a file whose git blob hash or size differs
  python3 -I m10_mw2_shelf.py verify [<dest>]                    the built shelf against the committed provenance manifest

Rules (shelf_proposal.json, accepted by the user in turn 99):
  include                  bytes unchanged at the upstream path
  include_as_link_record   a regular file at the link's path holding the link's target as one line; the link is never
                           created and never followed
  exclude                  not copied (images, meshes, other binaries); listed in the manifest
No file is edited, summarized, renamed, reordered or annotated. index.json is the only file written here: source, license,
the list of paths with sizes in the manifest's (upstream) order, and (user turn 102) for each skill the description entry of
its own SKILL.md front matter, copied line for line. Nothing in it is written here: no summary, ranking, relevance mark or hint."""
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "docs/scale001/m10/external_skills"
PROPOSAL = DOCS / "shelf_proposal.json"
MANIFEST = DOCS / "e1/shelf_manifest.json"
DEST = ROOT.parent / "external/scale001/out/m10mw2/shelf"
UPSTREAM_DIR = "unitree_robotskills"                               # /evidence/external/unitree_robotskills/<upstream path>
NOTE = ("Files from a public collection of robot skills written by other people for other robots, unchanged. Paths are relative to "
        f"/evidence/external/{UPSTREAM_DIR}/. A row of kind link_record is a one-line record of where an upstream link pointed; the link was not followed. "
        "skills gives, for each skill's SKILL.md, the description entry of that file's own front matter, copied line for line.")


def blob_sha1(b):
    return hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()


def sha256(b):
    return hashlib.sha256(b).hexdigest()


def plan(proposal=None):
    p = proposal or json.loads(PROPOSAL.read_text())
    keep = [f for f in p["files"] if f["decision"] in ("include", "include_as_link_record")]
    for f in keep:
        parts = Path(f["path"]).parts
        if Path(f["path"]).is_absolute() or ".." in parts or not parts:
            raise SystemExit(f"unsafe path in the manifest: {f['path']!r}; nothing was written")
    return p, keep


def read_source(src, f):
    """The bytes the manifest names: a regular file's content, or a link's target text. Never follows a link."""
    p = Path(src) / f["path"]
    if f["decision"] == "include_as_link_record":
        b = os.readlink(p).encode() if p.is_symlink() else p.read_bytes() if p.is_file() else None
    else:
        b = p.read_bytes() if p.is_file() and not p.is_symlink() else None
    if b is None:
        raise SystemExit(f"missing in the upstream copy: {f['path']}; nothing further was written")
    if blob_sha1(b) != f["git_blob_sha1"] or len(b) != f["bytes"]:
        raise SystemExit(f"upstream copy differs from the pinned tree: {f['path']}; nothing further was written")
    return b


def description_lines(b):
    """The description entry of a SKILL.md front matter as the upstream lines themselves (the key line and its indented
    continuation lines), or None. The text is not parsed, joined, trimmed or translated."""
    lines = b.decode("utf-8").split("\n")
    if lines[:1] != ["---"] or "---" not in lines[1:]:
        return None
    fm = lines[1:lines.index("---", 1)]
    i = next((k for k, x in enumerate(fm) if x.startswith("description:")), None)
    if i is None:
        return None
    j = next((k for k in range(i + 1, len(fm)) if fm[k][:1] not in (" ", "\t", "")), len(fm))
    out = fm[i:j]
    while out and not out[-1].strip():
        out.pop()
    return out


def skill_descriptions(data):
    """[{path, description_lines}] for every skills/<skill>/SKILL.md among the kept files, in the manifest's order. A skill file
    without a description entry refuses the build: the index never carries a description written here."""
    out = []
    for f, b in data:
        parts = Path(f["path"]).parts
        if len(parts) == 3 and parts[0] == "skills" and parts[2] == "SKILL.md" and f["decision"] == "include":
            d = description_lines(b)
            if not d:
                raise SystemExit(f"no description entry in the front matter of {f['path']}; nothing was written")
            out.append({"path": f["path"], "description_lines": d})
    return out


def build(src, dest=DEST, manifest=MANIFEST):
    dest = Path(dest)
    if dest.exists():
        raise SystemExit(f"{dest} exists; the shelf is built once")
    p, keep = plan()
    data = [(f, read_source(src, f)) for f in keep]                # every file is verified before anything is written
    skills = skill_descriptions(data)
    rows = []
    for f, b in data:
        out = dest / UPSTREAM_DIR / f["path"]
        out.parent.mkdir(parents=True, exist_ok=True)
        body = b if f["decision"] == "include" else b + b"\n"
        out.write_bytes(body)
        rows.append({"path": f["path"], "bytes": len(body), "kind": "file" if f["decision"] == "include" else "link_record", "sha256": sha256(body),
                     "git_blob_sha1": f["git_blob_sha1"], "scope": f["scope"]})
    index = {"note": NOTE, "source": p["source"]["repository"], "license": p["source"]["license"], "tree": p["source"]["tree_sha"],
             "skills": skills, "files": [{"path": r["path"], "bytes": r["bytes"], "kind": r["kind"]} for r in rows]}
    (dest / "index.json").write_text(json.dumps(index, indent=1, ensure_ascii=False) + "\n")
    m = {"kind": "external reference shelf: provenance manifest of the built files (trusted side)", "source": p["source"], "skills_on_shelf": p["skills_on_shelf"],
         "rule": p["rule"], "decisions_turn_99": p.get("decisions_turn_99"), "proposal_sha256": sha256(PROPOSAL.read_bytes()),
         "counts": {"files": sum(r["kind"] == "file" for r in rows), "link_records": sum(r["kind"] == "link_record" for r in rows),
                    "bytes": sum(r["bytes"] for r in rows), "excluded": sum(f["decision"] == "exclude" for f in p["files"])},
         "license_files": [r["path"] for r in rows if Path(r["path"]).name.upper().startswith(("LICENSE", "NOTICE"))],
         "index_skill_descriptions": {"source": "the description entry of each skills/<skill>/SKILL.md front matter, upstream lines unchanged (user turn 102)",
                                      "skills": [x["path"] for x in skills]},
         "index_sha256": sha256((dest / "index.json").read_bytes()), "tree_sha256": tree_sha256(dest), "files": rows}
    Path(manifest).parent.mkdir(parents=True, exist_ok=True)
    Path(manifest).write_text(json.dumps(m, indent=1) + "\n")
    return {k: m[k] for k in ("counts", "index_sha256", "tree_sha256", "license_files")}


def tree_sha256(dest):
    dest = Path(dest)
    return sha256("".join(f"{p.relative_to(dest)}:{sha256(p.read_bytes())}\n" for p in sorted(dest.rglob("*")) if p.is_file()).encode())


def verify(dest=DEST, manifest=MANIFEST):
    """Findings (empty when sound): exactly the manifest's files plus index.json, each with its hash; no link; no other file."""
    dest, m, bad = Path(dest), json.loads(Path(manifest).read_text()), []
    want = {f"{UPSTREAM_DIR}/{r['path']}": r["sha256"] for r in m["files"]}
    want["index.json"] = m["index_sha256"]
    have = {}
    for p in sorted(dest.rglob("*")):
        if p.is_symlink():
            bad.append(f"link: {p.relative_to(dest)}")
        elif p.is_file():
            have[str(p.relative_to(dest))] = sha256(p.read_bytes())
    bad += [f"missing: {k}" for k in sorted(set(want) - set(have))] + [f"not in the manifest: {k}" for k in sorted(set(have) - set(want))]
    bad += [f"changed: {k}" for k in sorted(set(want) & set(have)) if want[k] != have[k]]
    return bad


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["build"] and len(a) >= 2:
        print(json.dumps(build(a[1], *(a[2:3] or [DEST])), indent=1))
    elif a[:1] == ["verify"]:
        r = verify(*(a[1:2] or [DEST]))
        print(json.dumps({"findings": r}, indent=1))
        sys.exit(1 if r else 0)
    else:
        print(__doc__)
