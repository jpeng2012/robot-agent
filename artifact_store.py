#!/usr/bin/env python3
"""External-disk artifact management for the files under traces/ (not committed to Git).

Nothing here deletes, moves or overwrites anything unless the command says so AND --execute is given. Copying never
removes the source. Removing a local source is a separate command that needs --execute and an approval phrase, and
re-reads both copies first. Standard library only; no database, no service.

  .venv/bin/python artifact_store.py inventory [--write]          sizes by experiment, type and tier; references; candidates
  .venv/bin/python artifact_store.py plan [--tiers T2,T3] [--volume ID]   dry-run migration plan and expected space recovery
  .venv/bin/python artifact_store.py register [--tiers ..] [--prefix P] [--jobs N]   hash local files into the registry (reads only)
  .venv/bin/python artifact_store.py volume-add --id ID --uuid FS_UUID --role archive|backup [--subpath DIR] [--execute]
  .venv/bin/python artifact_store.py copy --volume ID [--tiers ..] [--prefix P] [--execute]      copy, then verify the copy
  .venv/bin/python artifact_store.py verify [--local] [--volume ID] [--prefix P]                 re-hash against the registry
  .venv/bin/python artifact_store.py resolve PATH                where a logical path's bytes are now
  .venv/bin/python artifact_store.py restore --volume ID [--prefix P] [--symlink] [--execute]    bring artifacts back to their logical paths
  .venv/bin/python artifact_store.py status                      missing, offline, corrupted, single-copy
  .venv/bin/python artifact_store.py usage                       bytes by volume and experiment
  .venv/bin/python artifact_store.py audit-provenance            every hash pinned by a committed record: where its bytes are
  .venv/bin/python artifact_store.py release-local --prefix P --approve "<phrase>" [--execute]   remove verified local sources
  .venv/bin/python artifact_store.py backup-repo --volume ID [--execute]                         Git bundle of the repository on a volume
  .venv/bin/python artifact_store.py retire-volume --volume ID --approve "<phrase>" [--execute]  remove this tool's store from a volume

Files (Git-tracked): docs/artifact_store/policy.json (tier rules), registry.jsonl (one record per registered file),
volumes.json (external volumes by filesystem UUID). The logical path of an artifact never changes: frozen protocols and
manifests keep naming traces/..., and `resolve` / `restore` map that name to wherever the bytes are.

Tiers: T0 active runtime dependency (stays local) | T1 critical research evidence | T2 historical reproducibility |
T3 reconstructible intermediate."""
import argparse
import collections
import datetime
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(os.environ.get("ARTIFACT_STORE_ROOT", Path(__file__).resolve().parent))
STORE = ROOT / "docs/artifact_store"
POLICY, REGISTRY, VOLUMES, INVENTORY = STORE / "policy.json", STORE / "registry.jsonl", STORE / "volumes.json", STORE / "inventory.json"
TRACES = "traces"
VOLUME_DIR, MARKER = "robot-agent-artifacts", "VOLUME.json"              # on an external volume: <mount>/robot-agent-artifacts/tree/<logical path>
APPROVAL = "I approve removing verified local sources"
RETIRE_APPROVAL = "I approve removing this store from the volume"
REF = re.compile(r"traces/[A-Za-z0-9_./-]+")
TYPES = (("checkpoint_training_state", lambda p: "/training_state/" in p), ("checkpoint_model", lambda p: "/pretrained_model/" in p and p.endswith(".safetensors")),
         ("checkpoint_config", lambda p: "/pretrained_model/" in p), ("array", lambda p: p.endswith((".npz", ".npy", ".parquet", ".pkl", ".pt"))), ("video", lambda p: p.endswith((".mp4", ".png", ".gif"))),
         ("record", lambda p: p.endswith((".json", ".jsonl", ".log", ".csv", ".txt", ".md", ".sh", ".out"))))


def now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(p, chunk=1 << 24):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def sha256_from_device(p):
    """Hash of what the storage device returns: the file is flushed and its cached pages are dropped first, so the read
    does not come from memory. (Dropping is advisory; where the system ignores it the hash is still of the file's content.)"""
    try:
        fd = os.open(p, os.O_RDONLY)
        try:
            os.fsync(fd)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except OSError:
        pass
    return sha256_file(p)


def artifact_id(logical):
    return "art_" + hashlib.sha256(logical.encode()).hexdigest()[:16]


def artifact_type(p):
    return next((t for t, f in TYPES if f(p)), "other")


def experiment_of(p):
    """traces/v2/train/f067_expert_s2000/... -> v2/f067 ; traces/v2/f031/... -> v2/f031 ; traces/per002/... -> per002"""
    parts = p.split("/")
    if len(parts) > 3 and parts[1] == "v2" and parts[2] == "train":
        return "v2/" + (re.match(r"f\d+", parts[3]) or re.match(r"[^_.]+", parts[3])).group(0)
    if len(parts) > 2 and parts[1] == "v2":
        return "v2/" + parts[2].split(".")[0]
    return parts[1].split(".")[0] if len(parts) > 1 else "?"


def git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout


# ---------------------------------------------------------------- policy, references, tiers
def load_policy():
    return json.loads(POLICY.read_text())


def references(policy):
    """{reference path: set of classes} from every Git-tracked text file. Classes: runtime, test, frozen, other."""
    refs = collections.defaultdict(set)
    runtime = set(policy["runtime_files"])
    for f in git("ls-files").splitlines():
        if not f.endswith((".py", ".json", ".md", ".sh", ".toml", ".yaml", ".txt")) or f.startswith(str(STORE.relative_to(ROOT))):
            continue
        try:
            text = (ROOT / f).read_text(errors="ignore")
        except OSError:
            continue
        found = set(REF.findall(text))
        if not found:
            continue
        cls = "runtime" if f in runtime else "test" if f.startswith("tests/") else "frozen" if (f.endswith(".json") and f.startswith("docs/") and ("sha256" in text or "git_blobs" in text)) else "other"
        for r in found:
            refs[r.rstrip("/.")].add(cls)
    return refs


def pinned_hashes():
    """{logical path: (recorded sha256, where it is recorded)} from committed records. Nothing is regenerated."""
    out = {}
    for name in ("trace_audit_after_archive.json", "trace_audit.json"):
        p = ROOT / "docs/provenance_audit" / name
        if p.exists():
            for r in json.loads(p.read_text())["rows"]:
                lp = r.get("local_trace_copy") or r.get("content_under_another_local_path")
                if lp and lp.startswith(TRACES + "/"):
                    out.setdefault(lp, (r["recorded_sha256"], r["record"]))
            break
    bp = ROOT / "docs/v2_baseline_policy.json"
    if bp.exists():
        b = json.loads(bp.read_text())["policy_baseline"]
        for f, h in b["files_sha256"].items():
            out[f"{b['path']}/{f}"] = (h, "docs/v2_baseline_policy.json")
    return out


def walk():
    """Every file and symlink under traces/: (logical path, lstat). Hard links are reported once for disk usage by the caller."""
    base = ROOT / TRACES
    for dp, dn, fn in os.walk(base, followlinks=False):
        for d in list(dn):
            if os.path.islink(os.path.join(dp, d)):
                yield os.path.relpath(os.path.join(dp, d), ROOT), os.lstat(os.path.join(dp, d))
        for f in fn:
            p = os.path.join(dp, f)
            yield os.path.relpath(p, ROOT), os.lstat(p)


class Tiers:
    def __init__(self, policy=None):
        self.policy = policy or load_policy()
        self.refs = references(self.policy)
        self.pins = pinned_hashes()
        self.by_class = collections.defaultdict(list)
        for r, cls in self.refs.items():
            for c in cls:
                self.by_class[c].append(r)
        self._cache = {}

    def _canon(self, p):
        """A reference through checkpoints/last names the checkpoint the link points at."""
        m = re.match(r"(.*/checkpoints)/last(/.*)?$", p)
        if m and os.path.islink(ROOT / m.group(1) / "last"):
            return f"{m.group(1)}/{os.readlink(ROOT / m.group(1) / 'last')}{m.group(2) or ''}"
        return p

    def _prefixes(self, cls):
        if cls not in self._cache:
            self._cache[cls] = sorted({self._canon(r) for r in self.by_class[cls]})
        return self._cache[cls]

    def classes(self, p):
        """Reference classes that name this file, its checkpoint or a directory above it (run-level and deeper only)."""
        out = set()
        for cls in ("runtime", "test", "frozen", "other"):
            for r in self._prefixes(cls):
                if (p == r or p.startswith(r + "/")) and r not in self.policy["broad_references"]:
                    out.add(cls)
                    break
        return out

    def tier(self, p):
        """(tier, reason). First matching rule wins; the rules are in docs/artifact_store/policy.json."""
        pol = self.policy
        for t in ("T0", "T1", "T3", "T2"):
            for prefix, why in pol["explicit"][t].items():
                if p == prefix or p.startswith(prefix.rstrip("/") + "/"):
                    return t, why
        cls = self.classes(p)
        if not p.startswith(pol["migration_root"] + "/"):
            return "T1", "outside the migration root: V1, agent-campaign, VABAR and perception records; small, kept local"
        if "runtime" in cls or "test" in cls:
            return "T0", "named by a current runtime file or a regression test"
        if p in self.pins:
            return "T1", f"content hash recorded in {self.pins[p][1]}"
        if "/training_state/" in p:
            return "T3", "optimizer and scheduler state: needed only to resume training"
        if re.search(r"/checkpoints/[^/]+/", p):
            return ("T2", "checkpoint named by a committed record, document or script") if self._named_checkpoint(p) else ("T3", "intermediate checkpoint not named by any committed file")
        return "T2", "recorded data or output of a historical experiment" + (", named by a committed record that carries hashes" if "frozen" in cls else "")

    def _named_checkpoint(self, p):
        ck = re.match(r"(.*/checkpoints/[^/]+)", p).group(1)
        return any(r == ck or r.startswith(ck + "/") for c in ("frozen", "other") for r in self._prefixes(c))


# ---------------------------------------------------------------- registry and volumes
def load_registry():
    if not REGISTRY.exists():
        return {}
    return {r["logical_path"]: r for r in map(json.loads, filter(None, REGISTRY.read_text().splitlines()))}


def save_registry(reg):
    STORE.mkdir(parents=True, exist_ok=True)
    tmp = REGISTRY.with_suffix(".jsonl.tmp")
    tmp.write_text("".join(json.dumps(reg[k], sort_keys=True) + "\n" for k in sorted(reg)))
    os.replace(tmp, REGISTRY)


def load_volumes():
    return json.loads(VOLUMES.read_text()) if VOLUMES.exists() else {}


def mount_of_uuid(uuid):
    """Mount point of the filesystem with this UUID, or None (not attached / not mounted). Device names are not used as identity."""
    dev = Path("/dev/disk/by-uuid") / uuid
    if not dev.exists():
        return None
    real = os.path.realpath(dev)
    for line in Path("/proc/self/mounts").read_text().splitlines():
        parts = line.split()
        if os.path.realpath(parts[0]) == real:
            return parts[1].replace("\\040", " ")
    return None


def volume_root(vol_id, volumes=None, need_marker=True):
    """<mount>/robot-agent-artifacts of a registered volume, or None when it is offline. The marker file must name the same volume."""
    v = (volumes or load_volumes()).get(vol_id)
    if v is None:
        sys.exit(f"unknown volume {vol_id!r}: register it with volume-add")
    if v.get("role") == "retired":
        return None
    m = mount_of_uuid(v["fs_uuid"])
    if m is None:
        return None
    root = Path(m) / v.get("subpath", "") / VOLUME_DIR
    if need_marker:
        mk = root / MARKER
        if not mk.exists() or json.loads(mk.read_text()).get("fs_uuid") != v["fs_uuid"] or json.loads(mk.read_text()).get("volume_id") != vol_id:
            sys.exit(f"{root} has no matching {MARKER}: refusing to use it as volume {vol_id}")
    return root


def link_ok(dp, rec, copy):
    return bool(copy.get("link_in_registry_only")) or (os.path.islink(dp) and os.readlink(dp) == rec["link_target"])


def copy_times(src, dst):
    """Modification times where the filesystem allows it; never a reason to fail a copy that verified."""
    try:
        shutil.copystat(src, dst)
    except OSError:
        pass


def new_record(p, st, tier, why, pins):
    rec = {"artifact_id": artifact_id(p), "experiment_id": experiment_of(p), "artifact_type": "symlink" if os.path.islink(ROOT / p) else artifact_type(p), "logical_path": p, "bytes": int(st.st_size),
           "sha256": None, "hash_source": None, "source_ref": pins[p][1] if p in pins else None, "retention": tier, "retention_reason": why,
           "local": {"status": "present", "verified_utc": None}, "copies": [], "storage_status": "local_only"}
    if rec["artifact_type"] == "symlink":
        rec["link_target"] = os.readlink(ROOT / p)
    return rec


def storage_status(rec):
    ok = [c for c in rec["copies"] if c["status"] == "verified"]
    local = rec["local"]["status"] in ("present", "verified")
    if not ok:
        return "local_only" if local else "MISSING"
    return "local_and_external" if local else "external_single_copy" if len(ok) == 1 else "external_replicated"


def selected(reg_or_paths, args, tiers=None):
    want = set(args.tiers.split(",")) if getattr(args, "tiers", None) else None
    for p in sorted(reg_or_paths):
        if getattr(args, "prefix", None) and not (p == args.prefix or p.startswith(args.prefix.rstrip("/") + "/")):
            continue
        if want is not None:
            t = reg_or_paths[p]["retention"] if isinstance(reg_or_paths, dict) and isinstance(reg_or_paths[p], dict) else tiers.tier(p)[0]
            if t not in want:
                continue
        yield p


# ---------------------------------------------------------------- commands
def scan(tiers):
    rows, seen = [], set()
    for p, st in walk():
        link = os.path.islink(ROOT / p)
        key = (st.st_dev, st.st_ino)
        disk = 0 if (key in seen or link) else st.st_blocks * 512
        seen.add(key)
        t, why = tiers.tier(p)
        rows.append({"path": p, "bytes": 0 if link else st.st_size, "disk": disk, "tier": t, "why": why, "type": "symlink" if link else artifact_type(p), "experiment": experiment_of(p), "classes": sorted(tiers.classes(p)), "pinned": p in tiers.pins})
    return rows


def gb(n):
    return round(n / 1e9, 2)


def cmd_inventory(args):
    tiers = Tiers()
    rows = scan(tiers)
    agg = lambda key: {k: {"files": len(v), "gb_on_disk": gb(sum(r["disk"] for r in v)), "gb_apparent": gb(sum(r["bytes"] for r in v))} for k, v in sorted(group(rows, key).items(), key=lambda kv: -sum(r["disk"] for r in kv[1]))}   # noqa: E731
    ck = [r for r in rows if "/checkpoints/" in r["path"] and r["type"] != "symlink"]
    runs = collections.defaultdict(lambda: collections.defaultdict(lambda: {"model_gb": 0.0, "state_gb": 0.0, "tiers": set(), "classes": set()}))
    for r in ck:
        m = re.match(r"traces/v2/train/([^/]+)/checkpoints/([^/]+)/", r["path"])
        if not m:
            continue
        c = runs[m.group(1)][m.group(2)]
        c["state_gb" if r["type"] == "checkpoint_training_state" else "model_gb"] += r["disk"] / 1e9
        if r["type"] != "checkpoint_training_state":
            c["tiers"].add(r["tier"])
            c["classes"] |= set(r["classes"]) | ({"pinned"} if r["pinned"] else set())
    roles = tiers.policy["checkpoint_roles"]
    ckpts = {run: {"role": next((v for k, v in roles.items() if run.startswith(k)), "superseded or exploratory"), "checkpoints": {s: {"model_gb": round(c["model_gb"], 2), "state_gb": round(c["state_gb"], 2), "model_tier": min(c["tiers"]) if c["tiers"] else None,
                                                                                                                                       "referenced_by": sorted(c["classes"])} for s, c in sorted(v.items())}} for run, v in sorted(runs.items())}
    big = sorted((r for r in rows if r["type"] not in ("checkpoint_model", "checkpoint_training_state")), key=lambda r: -r["disk"])[:25]
    cand = [r for r in rows if r["tier"] in ("T2", "T3")]
    out = {"generated_utc": now(), "root": TRACES, "files": len(rows), "gb_on_disk": gb(sum(r["disk"] for r in rows)), "gb_apparent": gb(sum(r["bytes"] for r in rows)),
           "by_tier": agg(lambda r: r["tier"]), "by_type": agg(lambda r: r["type"]), "by_tier_and_type": agg(lambda r: f"{r['tier']} {r['type']}"), "by_experiment": agg(lambda r: r["experiment"]),
           "by_experiment_and_tier": agg(lambda r: f"{r['experiment']} {r['tier']}"), "by_reason": agg(lambda r: f"{r['tier']}: {r['why']}"),
           "referenced": {c: {"files": sum(1 for r in rows if c in r["classes"]), "gb_on_disk": gb(sum(r["disk"] for r in rows if c in r["classes"]))} for c in ("runtime", "test", "frozen", "other")},
           "hash_pinned_files_present": sum(r["pinned"] for r in rows), "hash_pinned_paths_recorded": len(tiers.pins), "hash_pinned_missing_locally": sorted(set(tiers.pins) - {r["path"] for r in rows})[:50],
           "training_checkpoints": ckpts, "largest_non_checkpoint_files": [{"path": r["path"], "gb": gb(r["disk"]), "tier": r["tier"]} for r in big],
           "archival_candidates": {"tiers": ["T2", "T3"], "files": len(cand), "gb_recoverable_on_disk": gb(sum(r["disk"] for r in cand)), "by_tier": {t: gb(sum(r["disk"] for r in cand if r["tier"] == t)) for t in ("T2", "T3")},
                                   "by_experiment": {k: gb(sum(r["disk"] for r in cand if r["experiment"] == k)) for k in sorted({r["experiment"] for r in cand}, key=lambda k: -sum(r["disk"] for r in cand if r["experiment"] == k))}}}
    if args.write:
        STORE.mkdir(parents=True, exist_ok=True)
        INVENTORY.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("files", "gb_on_disk", "gb_apparent", "by_tier", "by_type", "referenced", "hash_pinned_files_present", "hash_pinned_paths_recorded", "archival_candidates")}, indent=1))


def group(rows, key):
    g = collections.defaultdict(list)
    for r in rows:
        g[key(r)].append(r)
    return g


def cmd_plan(args):
    tiers = Tiers()
    want = set((args.tiers or "T2,T3").split(","))
    rows = [r for r in scan(tiers) if r["tier"] in want and (not args.prefix or r["path"].startswith(args.prefix))]
    need = sum(r["bytes"] for r in rows)
    out = {"dry_run": True, "tiers": sorted(want), "files": len(rows), "gb_to_copy": gb(need), "gb_freed_only_after_an_approved_release": gb(sum(r["disk"] for r in rows)),
           "by_experiment_gb": {k: gb(sum(r["bytes"] for r in v)) for k, v in sorted(group(rows, lambda r: r["experiment"]).items(), key=lambda kv: -sum(r["bytes"] for r in kv[1]))},
           "steps": ["register (hash sources)", "copy --volume ID --execute (copies, then re-reads the copy)", "verify --local --volume ID", "second copy to a backup volume for T1 and T2", "release-local with the approval phrase, only for verified artifacts"]}
    if args.volume:
        root = volume_root(args.volume, need_marker=False)
        out["volume"] = {"id": args.volume, "online": root is not None, **({"free_gb": gb(shutil.disk_usage(root.parent).free), "fits": shutil.disk_usage(root.parent).free > need * 1.02} if root is not None and root.parent.exists() else {})}
    print(json.dumps(out, indent=1))


def _hash_job(p):
    return p, sha256_file(ROOT / p)


def cmd_register(args):
    tiers, reg = Tiers(), load_registry()
    todo = []
    for p, st in walk():
        t, why = tiers.tier(p)
        if (args.tiers and t not in args.tiers.split(",")) or (args.prefix and not p.startswith(args.prefix)):
            continue
        rec = reg.get(p) or new_record(p, st, t, why, tiers.pins)
        rec.update(retention=t, retention_reason=why, bytes=int(st.st_size))
        reg[p] = rec
        if rec["artifact_type"] != "symlink" and (rec["sha256"] is None or args.rehash):
            todo.append(p)
    print(f"{len(todo)} files to hash, {gb(sum(reg[p]['bytes'] for p in todo))} GB", file=sys.stderr)
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        for i, (p, h) in enumerate(ex.map(_hash_job, todo, chunksize=8)):
            rec = reg[p]
            if p in tiers.pins and tiers.pins[p][0] != h:                 # a recorded hash is never replaced: the difference is reported
                rec.update(sha256=tiers.pins[p][0], hash_source=f"recorded in {tiers.pins[p][1]}", local={"status": "DIFFERS_FROM_RECORDED_HASH", "verified_utc": now(), "found_sha256": h})
            else:
                rec.update(sha256=h, hash_source=(f"recorded in {tiers.pins[p][1]}; confirmed locally" if p in tiers.pins else "computed from the local file"), local={"status": "verified", "verified_utc": now()})
            rec["storage_status"] = storage_status(rec)
    save_registry(reg)
    bad = [p for p in todo if reg[p]["local"]["status"] != "verified"]
    print(json.dumps({"registered": len(reg), "hashed_now": len(todo), "differs_from_recorded_hash": bad[:20]}, indent=1))


def cmd_volume_add(args):
    vols = load_volumes()
    m = mount_of_uuid(args.uuid)
    sub = (args.subpath or "").strip("/")
    if sub.startswith("..") or "/../" in f"/{sub}/":
        sys.exit("--subpath must stay inside the volume")
    plan = {"volume_id": args.id, "fs_uuid": args.uuid, "role": args.role, "mounted_at": m, "subpath": sub, "would_create": str(Path(m) / sub / VOLUME_DIR / MARKER) if m else None, "execute": bool(args.execute)}
    if args.execute:
        if m is None:
            sys.exit("the filesystem with this UUID is not mounted")
        if args.id in vols and vols[args.id]["fs_uuid"] != args.uuid:
            sys.exit(f"{args.id} is already registered with another UUID")
        if not (Path(m) / sub).is_dir():
            sys.exit(f"{Path(m) / sub} does not exist: the folder a store goes under is not created here")
        root = Path(m) / sub / VOLUME_DIR
        (root / "tree").mkdir(parents=True, exist_ok=True)
        if not (root / MARKER).exists():
            (root / MARKER).write_text(json.dumps({"volume_id": args.id, "fs_uuid": args.uuid, "role": args.role, "created_utc": now()}, indent=1) + "\n")
        vols[args.id] = {"fs_uuid": args.uuid, "role": args.role, "subpath": sub, "registered_utc": now(), "note": args.note or ""}
        STORE.mkdir(parents=True, exist_ok=True)
        VOLUMES.write_text(json.dumps(vols, indent=1, sort_keys=True) + "\n")
    print(json.dumps(plan, indent=1))


def cmd_copy(args):
    reg, vols = load_registry(), load_volumes()
    root = volume_root(args.volume, vols, need_marker=args.execute)
    if root is None:
        sys.exit(f"volume {args.volume} is offline")
    todo = [p for p in selected(reg, args) if not any(c["volume_id"] == args.volume and c["status"] == "verified" for c in reg[p]["copies"])]
    unhashed = [p for p in todo if reg[p]["artifact_type"] != "symlink" and not reg[p]["sha256"]]
    if unhashed:
        sys.exit(f"{len(unhashed)} selected files have no registered hash: run register first")
    need = sum(reg[p]["bytes"] for p in todo)
    print(json.dumps({"dry_run": not args.execute, "volume": args.volume, "files": len(todo), "gb": gb(need), "destination": str(root / "tree"), "source_is_left_in_place": True}, indent=1))
    if not args.execute:
        return
    if shutil.disk_usage(root).free < need * 1.02:
        sys.exit("not enough free space on the volume")
    done = 0
    for p in todo:
        rec, src, dst = reg[p], ROOT / p, root / "tree" / p
        dst.parent.mkdir(parents=True, exist_ok=True)
        entry = {"volume_id": args.volume, "relative_path": f"tree/{p}", "status": "copied", "verified_utc": None}
        if rec["artifact_type"] == "symlink":
            try:
                if not os.path.lexists(dst):
                    os.symlink(rec["link_target"], dst)
            except OSError:                                               # a filesystem without links (exFAT): the registry already holds the target
                entry["link_in_registry_only"] = True
            entry.update(status="verified" if link_ok(dst, rec, entry) else "CORRUPTED", verified_utc=now())
        else:
            if dst.exists() and sha256_from_device(dst) != rec["sha256"]:
                sys.exit(f"{dst} exists with other content: nothing is overwritten")
            if not dst.exists():
                tmp = dst.with_name(dst.name + ".partial")
                shutil.copyfile(src, tmp)
                os.replace(tmp, dst)
                copy_times(src, dst)
            entry.update(status="verified" if sha256_from_device(dst) == rec["sha256"] else "CORRUPTED", verified_utc=now())   # the copy is read back from the volume
        rec["copies"] = [c for c in rec["copies"] if c["volume_id"] != args.volume] + [entry]
        rec["storage_status"] = storage_status(rec)
        done += 1
        if done % 200 == 0:
            save_registry(reg)
    save_registry(reg)
    (root / "registry.snapshot.jsonl").write_text(REGISTRY.read_text())
    print(json.dumps({"copied_and_read_back": done, "corrupted": [p for p in todo if any(c["status"] == "CORRUPTED" for c in reg[p]["copies"])]}, indent=1))


def cmd_verify(args):
    reg, vols = load_registry(), load_volumes()
    report = {"local": collections.Counter(), "volumes": {}}
    targets = [v for v in ([args.volume] if args.volume else [])]
    roots = {v: volume_root(v, vols) for v in targets}
    for p in selected(reg, args):
        rec = reg[p]
        if args.local:
            lp = ROOT / p
            if not os.path.lexists(lp):
                st = "absent"
            elif rec["artifact_type"] == "symlink":
                st = "verified" if os.path.islink(lp) and os.readlink(lp) == rec["link_target"] else "CORRUPTED"
            else:
                st = "verified" if rec["sha256"] and sha256_file(lp) == rec["sha256"] else "CORRUPTED" if rec["sha256"] else "present"
            rec["local"] = {"status": st, "verified_utc": now()}
            report["local"][st] += 1
        for v in targets:
            c = next((c for c in rec["copies"] if c["volume_id"] == v), None)
            if c is None:
                continue
            cnt = report["volumes"].setdefault(v, collections.Counter())
            if roots[v] is None:
                cnt["offline"] += 1
                continue
            dp = roots[v] / c["relative_path"]
            if rec["artifact_type"] == "symlink":
                c["status"] = "verified" if link_ok(dp, rec, c) else "CORRUPTED"
            else:
                c["status"] = "MISSING" if not os.path.lexists(dp) else "verified" if sha256_from_device(dp) == rec["sha256"] else "CORRUPTED"
            c["verified_utc"] = now()
            cnt[c["status"]] += 1
        rec["storage_status"] = storage_status(rec)
    save_registry(reg)
    print(json.dumps({"local": dict(report["local"]), "volumes": {k: dict(v) for k, v in report["volumes"].items()}}, indent=1))


def resolve(p, reg=None, vols=None):
    reg, vols = reg if reg is not None else load_registry(), vols if vols is not None else load_volumes()
    out = {"logical_path": p, "local": os.path.lexists(ROOT / p), "registered": p in reg, "copies": []}
    for c in reg.get(p, {}).get("copies", []):
        root = volume_root(c["volume_id"], vols) if c["volume_id"] in vols else None
        out["copies"].append({"volume_id": c["volume_id"], "status": c["status"], "online": root is not None, "path": str(root / c["relative_path"]) if root is not None else None})
    out["readable_at"] = str(ROOT / p) if out["local"] else next((c["path"] for c in out["copies"] if c["online"] and c["status"] == "verified"), None)
    return out


def cmd_resolve(args):
    print(json.dumps(resolve(args.path), indent=1))


def cmd_restore(args):
    reg, vols = load_registry(), load_volumes()
    root = volume_root(args.volume, vols)
    if root is None:
        sys.exit(f"volume {args.volume} is offline")
    todo = [p for p in selected(reg, args) if not os.path.lexists(ROOT / p) and any(c["volume_id"] == args.volume and c["status"] == "verified" for c in reg[p]["copies"])]
    print(json.dumps({"dry_run": not args.execute, "files": len(todo), "gb": gb(sum(reg[p]["bytes"] for p in todo)), "as": "symlinks into the volume" if args.symlink else "copies", "existing_local_files_are_never_overwritten": True}, indent=1))
    if not args.execute:
        return
    for p in todo:
        rec, src, dst = reg[p], root / "tree" / p, ROOT / p
        dst.parent.mkdir(parents=True, exist_ok=True)
        if rec["artifact_type"] == "symlink":
            os.symlink(rec["link_target"], dst)
        elif args.symlink:
            os.symlink(src, dst)
        else:
            tmp = dst.with_name(dst.name + ".partial")
            shutil.copyfile(src, tmp)
            if sha256_file(tmp) != rec["sha256"]:
                os.remove(tmp)
                sys.exit(f"{src} does not match its registered hash: not restored")
            os.replace(tmp, dst)
            copy_times(src, dst)
        rec["local"] = {"status": "linked_to_volume" if args.symlink and rec["artifact_type"] != "symlink" else "verified", "verified_utc": now()}
        rec["storage_status"] = storage_status(rec)
    save_registry(reg)


def cmd_status(args):
    reg, vols = load_registry(), load_volumes()
    online = {v: volume_root(v, vols, need_marker=False) is not None for v in vols}
    out = {"registered": len(reg), "volumes": {v: {"role": vols[v]["role"], "online": online[v]} for v in vols}, "by_storage_status": collections.Counter(), "problems": collections.defaultdict(list)}
    for p, rec in reg.items():
        local = os.path.lexists(ROOT / p)
        ok = [c for c in rec["copies"] if c["status"] == "verified"]
        out["by_storage_status"]["local_only" if local and not ok else "local_and_external" if local else "MISSING" if not ok else "external_single_copy" if len(ok) == 1 else "external_replicated"] += 1
        if not local and not ok:
            out["problems"]["missing_everywhere"].append(p)
        if not local and ok and not any(online.get(c["volume_id"]) for c in ok):
            out["problems"]["offline"].append(p)
        if rec["local"]["status"] in ("CORRUPTED", "DIFFERS_FROM_RECORDED_HASH") or any(c["status"] in ("CORRUPTED", "MISSING") for c in rec["copies"]):
            out["problems"]["corrupted_or_missing_copy"].append(p)
        if not local and len(ok) == 1:
            out["problems"]["single_copy_no_backup"].append(p)
        if rec["retention"] == "T0" and not local:
            out["problems"]["T0_not_local"].append(p)
    out["by_storage_status"] = dict(out["by_storage_status"])
    out["problems"] = {k: {"count": len(v), "first": v[:10]} for k, v in out["problems"].items()}
    print(json.dumps(out, indent=1))


def cmd_usage(args):
    reg = load_registry()
    use = collections.defaultdict(lambda: collections.Counter())
    for p, rec in reg.items():
        if os.path.lexists(ROOT / p):
            use["local"][rec["experiment_id"]] += rec["bytes"]
        for c in rec["copies"]:
            if c["status"] == "verified":
                use[c["volume_id"]][rec["experiment_id"]] += rec["bytes"]
    print(json.dumps({v: {"total_gb": gb(sum(e.values())), "by_experiment_gb": {k: gb(n) for k, n in e.most_common()}} for v, e in use.items()}, indent=1))


def cmd_audit_provenance(args):
    """Every (path, sha256) a committed record pins: is it in a committed archive, on this disk, on a volume, or nowhere."""
    reg, pins = load_registry(), pinned_hashes()
    rows = {}
    ap = ROOT / "docs/provenance_audit/trace_audit_after_archive.json"
    in_git = {(r.get("local_trace_copy") or r.get("content_under_another_local_path")) for r in json.loads(ap.read_text())["rows"] if r.get("committed_archive_member")} if ap.exists() else set()
    c = collections.Counter()
    for p, (h, where) in pins.items():
        rec, local = reg.get(p), os.path.lexists(ROOT / p)
        ext = [x["volume_id"] for x in (rec or {}).get("copies", []) if x["status"] == "verified"]
        state = "REGISTRY_HASH_DIFFERS" if rec and rec["sha256"] and rec["sha256"] != h else "in a committed archive" if p in in_git else "local" if local else "external only" if ext else "NOT FOUND"
        rows[p] = {"recorded_in": where, "state": state, "also_local": local, "external": ext}
        c[state + (" and local" if state == "in a committed archive" and local else "")] += 1
    print(json.dumps({"pinned_paths": len(pins), "states": dict(c), "problems": [p for p, r in rows.items() if r["state"] in ("NOT FOUND", "REGISTRY_HASH_DIFFERS")][:20]}, indent=1))


def cmd_release_local(args):
    reg, vols = load_registry(), load_volumes()
    if not args.prefix:
        sys.exit("release-local needs --prefix: nothing is released wholesale")
    plan, refused = [], collections.Counter()
    for p in selected(reg, args):
        rec = reg[p]
        ok = [c for c in rec["copies"] if c["status"] == "verified"]
        if not os.path.lexists(ROOT / p):
            continue
        if rec["retention"] == "T0":
            refused["T0 stays local"] += 1
        elif not ok:
            refused["no verified external copy"] += 1
        elif rec["retention"] in ("T1", "T2") and len(ok) < 2 and not args.allow_single_copy:
            refused["T1/T2 needs two verified external copies (or --allow-single-copy)"] += 1
        else:
            plan.append(p)
    approved = args.execute and args.approve == APPROVAL
    print(json.dumps({"dry_run": not approved, "would_remove_files": len(plan), "gb_freed": gb(sum(reg[p]["bytes"] for p in plan)), "refused": dict(refused),
                      "needs": f'--execute and --approve "{APPROVAL}"' if not approved else "approved"}, indent=1))
    if not approved:
        return
    removed = 0
    for p in plan:
        rec = reg[p]
        for c in [c for c in rec["copies"] if c["status"] == "verified"]:    # every external copy is read again immediately before the local file goes
            root = volume_root(c["volume_id"], vols)
            if root is None:
                sys.exit(f"volume {c['volume_id']} is offline: nothing more is removed")
            dp = root / c["relative_path"]
            good = link_ok(dp, rec, c) if rec["artifact_type"] == "symlink" else (dp.exists() and sha256_from_device(dp) == rec["sha256"])
            if not good:
                c["status"] = "CORRUPTED"
                save_registry(reg)
                sys.exit(f"{dp} no longer matches: nothing more is removed")
        if rec["artifact_type"] != "symlink" and sha256_file(ROOT / p) != rec["sha256"]:
            sys.exit(f"{p} no longer matches its registered hash: not removed")
        os.remove(ROOT / p)
        rec["local"] = {"status": "released", "verified_utc": now()}
        rec["storage_status"] = storage_status(rec)
        removed += 1
    save_registry(reg)
    print(json.dumps({"removed": removed}))


def cmd_retire_volume(args):
    """Remove this tool's store from a volume. A registered copy is deleted only if the same artifact has another verified
    copy (on another volume, re-read now) or is present locally with the registered hash (re-read now). Only files the
    registry lists, the store's bundles, marker and snapshot are touched; anything else in the store stops the removal of
    its directories. Dry run unless --execute and the approval phrase are given."""
    reg, vols = load_registry(), load_volumes()
    root = volume_root(args.volume, vols)
    if root is None:
        sys.exit(f"volume {args.volume} is offline")
    mine = [p for p in sorted(reg) if any(c["volume_id"] == args.volume for c in reg[p]["copies"])]
    extras = sorted(str(f.relative_to(root)) for f in (root / "git").glob("*")) if (root / "git").is_dir() else []
    approved = args.execute and args.approve == RETIRE_APPROVAL
    print(json.dumps({"dry_run": not approved, "volume": args.volume, "store": str(root), "registered_copies": len(mine), "gb": gb(sum(reg[p]["bytes"] for p in mine)), "bundles_and_checksums": extras,
                      "needs": f'--execute and --approve "{RETIRE_APPROVAL}"' if not approved else "approved"}, indent=1))
    if not approved:
        return
    removed = 0
    for p in mine:
        rec = reg[p]
        dp = root / next(c["relative_path"] for c in rec["copies"] if c["volume_id"] == args.volume)
        if rec["artifact_type"] == "symlink":
            elsewhere = os.path.islink(ROOT / p) or any(c["volume_id"] != args.volume and c["status"] == "verified" for c in rec["copies"])
        else:
            elsewhere = os.path.isfile(ROOT / p) and sha256_file(ROOT / p) == rec["sha256"]
            for c in rec["copies"]:
                if not elsewhere and c["volume_id"] != args.volume and c["status"] == "verified":
                    r2 = volume_root(c["volume_id"], vols)
                    elsewhere = r2 is not None and (r2 / c["relative_path"]).is_file() and sha256_from_device(r2 / c["relative_path"]) == rec["sha256"]
        if not elsewhere:
            save_registry(reg)
            sys.exit(f"{p} has no other verified copy: nothing more is removed")
        if os.path.lexists(dp):
            os.remove(dp)
        rec["copies"] = [c for c in rec["copies"] if c["volume_id"] != args.volume]
        rec["storage_status"] = storage_status(rec)
        removed += 1
    save_registry(reg)
    for f in extras + [MARKER, "registry.snapshot.jsonl"]:
        if (root / f).is_file():
            os.remove(root / f)
    for dp, dn, fn in os.walk(root, topdown=False):                       # directories only when empty: nothing unlisted is deleted
        if not os.listdir(dp):
            os.rmdir(dp)
    vols[args.volume].update(retired_utc=now(), role="retired")
    VOLUMES.write_text(json.dumps(vols, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"removed_copies": removed, "store_directory_still_exists": root.exists()}))


def cmd_backup_repo(args):
    """A Git bundle of every ref on a registered volume: a second copy of the repository (records, protocols and the 19
    provenance archives). Not a push and not an upload. Untracked files are NOT in a bundle; they are listed."""
    vols = load_volumes()
    root = volume_root(args.volume, vols, need_marker=args.execute)
    if root is None:
        sys.exit(f"volume {args.volume} is offline")
    head = git("rev-parse", "--short", "HEAD").strip()
    name = f"robot-agent-{datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d')}-{head}.bundle"
    untracked = [x[3:] for x in git("status", "--porcelain").splitlines() if x.startswith("??")]
    print(json.dumps({"dry_run": not args.execute, "bundle": str(root / "git" / name), "head": head, "untracked_paths_not_in_the_bundle": untracked}, indent=1))
    if not args.execute:
        return
    (root / "git").mkdir(parents=True, exist_ok=True)
    out = root / "git" / name
    if out.exists():
        sys.exit(f"{out} exists: nothing is overwritten")
    r = subprocess.run(["git", "bundle", "create", str(out), "--all"], cwd=ROOT, capture_output=True, text=True)
    v = subprocess.run(["git", "bundle", "verify", str(out)], cwd=ROOT, capture_output=True, text=True)
    if r.returncode or v.returncode:
        sys.exit((r.stderr + v.stderr)[-500:])
    (root / "git" / (name + ".sha256")).write_text(f"{sha256_file(out)}  {name}\n")
    print(json.dumps({"written": str(out), "bytes": out.stat().st_size, "verified_by_git": True}))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name, fn, *opts):
        p = sub.add_parser(name)
        p.set_defaults(fn=fn)
        for o in opts:
            if o in ("execute", "write", "local", "symlink", "rehash", "allow_single_copy"):
                p.add_argument("--" + o.replace("_", "-"), action="store_true")
            elif o == "path":
                p.add_argument("path")
            elif o == "jobs":
                p.add_argument("--jobs", type=int, default=4)
            else:
                p.add_argument("--" + o)
        return p
    add("inventory", cmd_inventory, "write")
    add("plan", cmd_plan, "tiers", "prefix", "volume")
    add("register", cmd_register, "tiers", "prefix", "jobs", "rehash")
    add("volume-add", cmd_volume_add, "id", "uuid", "role", "note", "subpath", "execute")
    add("copy", cmd_copy, "volume", "tiers", "prefix", "execute")
    add("verify", cmd_verify, "volume", "tiers", "prefix", "local")
    add("resolve", cmd_resolve, "path")
    add("restore", cmd_restore, "volume", "tiers", "prefix", "symlink", "execute")
    add("status", cmd_status)
    add("usage", cmd_usage)
    add("audit-provenance", cmd_audit_provenance)
    add("release-local", cmd_release_local, "prefix", "tiers", "approve", "allow_single_copy", "execute")
    add("backup-repo", cmd_backup_repo, "volume", "execute")
    add("retire-volume", cmd_retire_volume, "volume", "approve", "execute")
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
