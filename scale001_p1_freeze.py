#!/usr/bin/env python3
"""SCALE001-M3-P1: dataset manifest and freeze hashes (before any paid call).

  python scale001_p1_freeze.py          -> docs/scale001/p1/dataset_manifest.json, docs/scale001/p1/freeze_hashes.json
  python scale001_p1_freeze.py verify   -> exit 1 if any frozen file or view changed"""
import collections
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
FILES = ["docs/scale001/p1/frozen_protocol.json", "docs/scale001/p1/diagnostic_scenes.json", "docs/scale001/p1/mug_asset_geometry.json", "docs/scale001/p1/budget.json",
         "docs/scale001/p1/localize_object_interface.md", "docs/scale001/p1/instructions_diag.json", "docs/scale001/p1/instructions_absent.json",
         "docs/scale001/p1/baselines/baseline_rgbd.py", "docs/scale001/p1/baselines/baseline_rgb.py",
         "scale001_p1_scorer.py", "scale001_p1_runner.py", "scale001_p1_evaluate.py", "scale001_p1_toolhost.py", "scale001_p1_coder.py", "scale001_p1_rgbd_sidecar.py",
         "scale001_serve_p1.py", "scale001_p1_collect.py", "scale001_m3_runtime.py", "scale001_m3_cap_child.py", "src/robot_agent/code_sandbox.py", "ag_capability_deps.py", "docs/scale001/p1/dataset_manifest.json"]


def sha(b):
    return hashlib.sha256(b).hexdigest()


def views_hash():
    import scale001_p1_runner as RN
    out = {}
    for part in sorted(p for p in RN.VIEWS.iterdir() if p.is_dir()):
        h = hashlib.sha256()
        n = 0
        for f in sorted(part.rglob("*")):
            if f.is_file():
                h.update(str(f.relative_to(part)).encode() + b"\0" + sha(f.read_bytes()).encode())
                n += 1
        out[part.name] = {"files": n, "sha256": h.hexdigest()}
    return out


def current():
    return {"files": {f: sha((ROOT / f).read_bytes()) for f in FILES}, "views": views_hash()}


def manifest():
    import scale001_p1_evaluate as EV
    import scale001_p1_runner as RN
    import scale001_p1_scorer as SC
    rho0 = EV.FROZEN["visibility"]["rho0"]
    out = {"rho0": rho0, "partitions": {}}
    for part in ("acquisition", "dev_validation", "internal_confirmation"):
        views = sorted(p for p in (RN.VIEWS / part).iterdir() if p.is_dir())
        T = EV.truth_for(views)
        eps = collections.defaultdict(lambda: {"keyframes": 0, "visibility": collections.Counter()})
        for t in T.values():
            e = eps[f"{t['collection']}/{t['episode']}"]
            e["keyframes"] += 1
            e["visibility"][SC.visibility(t, rho0)] += 1
            e["scene"] = t["scene"]
        out["partitions"][part] = {"scenes": sorted({e["scene"] for e in eps.values()}), "episodes": {k: {**v, "visibility": dict(v["visibility"])} for k, v in sorted(eps.items())},
                                   "items": len(T), "visibility": dict(collections.Counter(SC.visibility(t, rho0) for t in T.values()))}
    out["variety_note"] = ("hanging_mug keyframes cover: mug on the table at its initial pose, grasped and lifted by the left arm, reoriented, set down, "
                           "re-grasped by the right arm, near / on the rack, after failed releases (acquisition replays end just after the second release), "
                           "dropped off the table (out of scene); occlusion by arms and grippers; wrist cameras mostly without the mug. Mug models vary by scene. "
                           "Absent-object scenes: stack_blocks_three and turn_switch (no mug).")
    return out


if __name__ == "__main__":
    if sys.argv[1:] == ["verify"]:
        f = json.loads((ROOT / "docs/scale001/p1/freeze_hashes.json").read_text())
        cur = current()
        bad = [k for k in f["files"] if f["files"][k] != cur["files"].get(k)] + [k for k in f["views"] if f["views"][k] != cur["views"].get(k)]
        print(json.dumps({"changed": bad}))
        sys.exit(1 if bad else 0)
    m = manifest()
    (ROOT / "docs/scale001/p1/dataset_manifest.json").write_text(json.dumps(m, indent=1) + "\n")
    (ROOT / "docs/scale001/p1/freeze_hashes.json").write_text(json.dumps({"frozen_at": "2026-12-03, before any paid call", **current()}, indent=1) + "\n")
    print(json.dumps({p: {k: v for k, v in d.items() if k != "episodes"} for p, d in m["partitions"].items()}, indent=1))
