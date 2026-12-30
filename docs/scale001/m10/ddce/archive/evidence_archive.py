#!/usr/bin/env python3
"""DDCE raw-evidence archive: build, verify, copy to a second physical disk. Standard library, `tar` and `zstd` only. It never deletes or changes evidence.

  python evidence_archive.py build  <out folder> <archive folder>    one .tar.zst per top-level entry, MANIFEST.json, SHA256SUMS; then verifies
  python evidence_archive.py verify <archive folder>                 every archive's hash, and every file INSIDE it against the manifest (nothing is extracted)
  python evidence_archive.py source <out folder> <archive folder>    the original files still equal the manifest
  python evidence_archive.py copy   <archive folder> <folder on the external SSD>
      refuses unless the destination lies on another PHYSICAL disk, attached by USB, on the migration SSD's file system. /media/jonathan/Backup is at present
      a bind mount of a folder on the internal NVMe and is refused. After copying, everything is read back from the device and verified."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

SSD_LABEL, SSD_FSTYPE, SSD_MARK = "Backup", "ext4", "ddce_migration_v1_20261219"     # docs/migration/2026-12-19_cachyos/MIGRATION_README.md
CHUNK = 1 << 22


def sha(f):
    h = hashlib.sha256()
    for b in iter(lambda: f.read(CHUNK), b""):
        h.update(b)
    return h.hexdigest()


def sha_file(p):
    with open(p, "rb") as f:
        return sha(f)


def listing(root, name):
    """{relative path: {"size", "sha256"} or {"link"}} of one top-level entry; empty folders are kept by tar and not listed."""
    out, top = {}, root / name
    todo = [top] if top.is_symlink() or top.is_file() else [Path(d) / f for d, ds, fs in os.walk(top) for f in fs + [x for x in ds if os.path.islink(os.path.join(d, x))]]
    for p in sorted(todo):
        k = str(p.relative_to(root))
        out[k] = {"link": os.readlink(p)} if p.is_symlink() else {"size": p.stat().st_size, "sha256": sha_file(p)}
    return out


def inside(archive):
    """The same listing, read from the compressed archive."""
    out, links = {}, {}
    p = subprocess.Popen(["zstd", "-dcq", str(archive)], stdout=subprocess.PIPE)
    with tarfile.open(fileobj=p.stdout, mode="r|") as t:
        for m in t:
            if m.issym():
                out[m.name] = {"link": m.linkname}
            elif m.islnk():
                links[m.name] = m.linkname
            elif m.isfile():
                out[m.name] = {"size": m.size, "sha256": sha(t.extractfile(m))}
            elif not m.isdir():
                raise SystemExit(f"unexpected member {m.name}")
    p.stdout.close()
    if p.wait() != 0:
        raise SystemExit(f"{archive}: zstd failed")
    out.update({k: out[v] for k, v in links.items()})
    return out


def build(src, dst):
    src, dst = Path(src).resolve(), Path(dst).resolve()
    if dst.exists() and any(dst.iterdir()):
        raise SystemExit(f"{dst} is not empty: an archive is never overwritten")
    dst.mkdir(parents=True, exist_ok=True)
    git = lambda *a: subprocess.run(["git", "-C", str(src.parent), *a], capture_output=True, text=True).stdout.strip()                    # noqa: E731
    man = {"schema": "ddce.evidence.v1", "created": time.strftime("%Y-%m-%d %H:%M:%S %z"), "source": "out/ of the DDCE worktree (untracked by git)", "repository_commit": git("rev-parse", "HEAD"), "branch": git("rev-parse", "--abbrev-ref", "HEAD"), "entries": {}}
    for name in sorted(os.listdir(src)):
        files, a = listing(src, name), dst / f"{name}.tar.zst"
        _pack(src, name, a)
        man["entries"][name] = {"archive": a.name, "archive_bytes": a.stat().st_size, "archive_sha256": sha_file(a), "files": files}
        print(name, len(files), "files", a.stat().st_size, "bytes", flush=True)
    (dst / "MANIFEST.json").write_text(json.dumps(man, indent=0) + "\n")
    here = Path(__file__).resolve()
    for f in (here, here.parent / "README.md"):
        if f.exists():
            shutil.copy2(f, dst / f.name)
    (dst / "SHA256SUMS").write_text("".join(f"{sha_file(p)}  {p.name}\n" for p in sorted(dst.iterdir()) if p.name != "SHA256SUMS"))
    return verify(dst)


def _pack(src, name, a):
    t = subprocess.Popen(["tar", "--sort=name", "--numeric-owner", "-C", str(src), "-cf", "-", name], stdout=subprocess.PIPE)
    z = subprocess.run(["zstd", "-10", "-T0", "-q", "-o", str(a)], stdin=t.stdout)
    t.stdout.close()
    if t.wait() != 0 or z.returncode != 0:
        raise SystemExit(f"packing {name} failed")


def verify(dst):
    dst, bad, n = Path(dst), [], 0
    listed = dict(reversed(x.split("  ", 1)) for x in (dst / "SHA256SUMS").read_text().splitlines())
    present = {p.name for p in dst.iterdir() if p.name != "SHA256SUMS"}
    bad += [f"missing: {x}" for x in sorted(set(listed) - present)] + [f"not listed: {x}" for x in sorted(present - set(listed))]
    bad += [f"hash differs: {k}" for k, h in listed.items() if k in present and sha_file(dst / k) != h]
    man = json.loads((dst / "MANIFEST.json").read_text())
    if not bad:
        for name, e in man["entries"].items():
            got = inside(dst / e["archive"])
            n += len(got)
            bad += [f"{name}: {k}" for k in sorted(set(got) | set(e["files"])) if got.get(k) != e["files"].get(k)]
    print("VERIFIED" if not bad else "FAILED", len(man["entries"]), "archives,", n, "files", *bad[:20], sep="\n  " if bad else " ", flush=True)
    return not bad


def source(src, dst):
    src, man = Path(src).resolve(), json.loads((Path(dst) / "MANIFEST.json").read_text())
    bad = [n for n, e in man["entries"].items() if listing(src, n) != e["files"]]
    new = sorted(set(os.listdir(src)) - set(man["entries"]))
    print("the originals equal the manifest" if not bad else f"DIFFERENT: {bad}", f"; added since: {new}" if new else "")
    return not bad


# ------------------------------------------------------------------ the second copy
def _run(*a):
    return subprocess.run(a, capture_output=True, text=True).stdout


def device(path):
    """What really lies under a path: mounted source (without a btrfs subfolder), file system, label, and the physical disk with its transport."""
    m = json.loads(_run("findmnt", "-J", "-T", str(path), "-o", "SOURCE,FSTYPE,TARGET"))["filesystems"][0]
    dev = m["source"].split("[")[0]
    disks = [x for x in json.loads(_run("lsblk", "-J", "-s", "-o", "NAME,TYPE,TRAN,MODEL,SERIAL,LABEL", dev))["blockdevices"]]

    def bottom(x):
        return [x] if x["type"] == "disk" else [d for c in x.get("children") or [] for d in bottom(c)]
    b = [d for x in disks for d in bottom(x)]
    return {"source": m["source"], "fstype": m["fstype"], "target": m["target"], "label": disks[0].get("label") if disks else None, "disks": sorted({d["name"] for d in b}), "transport": sorted({str(d.get("tran")) for d in b}),
            "model": sorted({str(d.get("model")) for d in b})}


def why_not(primary, dest):
    """Reasons to refuse the destination, from two `device` records and whether the migration package is there."""
    out = []
    if not dest["disks"] or not primary["disks"]:
        out.append("the physical disk could not be determined")
    if set(primary["disks"]) & set(dest["disks"]):
        out.append(f"the destination is on the same physical disk ({', '.join(dest['disks'])}): {dest['source']}")
    if dest["transport"] != ["usb"]:
        out.append(f"not attached by USB: {dest['transport']}")
    if dest["fstype"] != SSD_FSTYPE or dest["label"] != SSD_LABEL:
        out.append(f"not the migration SSD's file system: {dest['fstype']}, label {dest['label']}")
    if not dest.get("mark"):
        out.append(f"{SSD_MARK} is not on it")
    return out


def copy(src, dst, probe=device):
    src, dst = Path(src).resolve(), Path(dst)
    there = next(p for p in [dst, *dst.parents] if p.exists()).resolve()
    a, b = probe(src), probe(there)
    b["mark"] = (Path(b["target"]) / SSD_MARK).is_dir()
    print(json.dumps({"primary": a, "destination": b}, indent=1))
    if why := why_not(a, b):
        raise SystemExit("REFUSED: " + "; ".join(why))
    if dst.exists() and any(dst.iterdir()):
        raise SystemExit(f"{dst} is not empty: nothing is overwritten")
    if not verify(src):
        raise SystemExit("the primary archive does not verify; nothing copied")
    need = sum(p.stat().st_size for p in src.iterdir())
    if shutil.disk_usage(there).free < 1.1 * need:
        raise SystemExit("not enough space")
    dst.mkdir(parents=True, exist_ok=True)
    for p in sorted(src.iterdir()):
        shutil.copy2(p, dst / p.name)
        with open(dst / p.name, "rb") as f:                             # written out, then dropped from memory: the check below reads the device
            os.fsync(f.fileno())
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    ok = verify(dst) and (dst / "SHA256SUMS").read_bytes() == (src / "SHA256SUMS").read_bytes()
    print("SECOND COPY VERIFIED" if ok else "THE SECOND COPY IS NOT GOOD")
    return ok


if __name__ == "__main__":
    c = {"build": build, "verify": verify, "source": source, "copy": copy}.get(sys.argv[1] if len(sys.argv) > 1 else "")
    if c is None:
        sys.exit(__doc__)
    sys.exit(0 if c(*sys.argv[2:]) else 1)
