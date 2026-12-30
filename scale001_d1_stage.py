#!/usr/bin/env python3
"""SCALE001-M3-P1-D1 staging of D1 collections into provider inputs (policy-venv; CPU). The unchanged P1 staging code
(scale001_p1_runner.stage / audit_view / write_index) with D1 paths: views go to out/p1d1/views/<partition>/<collection>,
partitions come from the frozen D1 declaration (docs/scale001/p1d1/d1_scenes.json; the "pilot" partition is never
evaluated). Labels are never read by staging.

  python scale001_d1_stage.py stage <collection_dir> [...]
  python scale001_d1_stage.py prune <collection_dir>      remove the collection's RAW sensor copies after verifying that
                                                          every raw keyframe has a staged provider-input file (disk
                                                          ceiling; D1's own intermediates only, never earlier records)"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import scale001_p1_runner as RN  # noqa: E402

D1 = Path("/home/user/workspace/robot_policy/external/scale001/out/p1d1")
RN.VIEWS = D1 / "views"
RN.DECL = ROOT / "docs/scale001/p1d1/d1_scenes.json"


def prune(coll):
    coll = Path(coll)
    part_of = RN.partition_of()
    missing, n = [], 0
    for sd in sorted((coll / "sensor").glob("sensor_*")):
        tag = sd.name[len("sensor_"):]
        task, rest = tag.split("_seed")
        part = part_of.get(f"{task}|{int(rest.split('_ep')[0])}")
        for f in sorted(sd.glob("s*.npz")):
            v = RN.VIEWS / str(part) / coll.name / tag / f.name
            n += 1
            if part is None or not v.exists() or int(np.load(v)["step"]) != int(np.load(f)["step"]):
                missing.append(str(f))
    if missing:
        raise SystemExit(f"not pruned: {len(missing)} of {n} raw keyframes have no staged copy (first: {missing[0]})")
    shutil.rmtree(coll / "sensor")
    (coll / "sensor_pruned.json").write_text(json.dumps({"raw_keyframes_removed": n, "reason": "disk ceiling; every raw keyframe verified to have its staged provider-input file"}))
    print(json.dumps({"collection": coll.name, "raw_keyframes_removed": n}))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "stage":
        for c in a[1:]:
            for v in RN.stage(c):
                print(json.dumps(RN.audit_view(v)))
    elif a and a[0] == "prune" and len(a) == 2:
        prune(a[1])
    else:
        sys.exit(__doc__)
