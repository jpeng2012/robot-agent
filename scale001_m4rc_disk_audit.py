#!/usr/bin/env python3
"""SCALE001-M4-RC-R1 lossless-compression feasibility audit of closed SCALE001 raw records (READ-ONLY).
Nothing is written, moved, compressed or deleted under external/scale001: each sampled file is streamed through
`zstd -c` into a byte counter. Seeded stratified sample per (stage directory, file type); size-weighted ratio applied
to the stratum's total bytes.  python3 scale001_m4rc_disk_audit.py <out.json>"""
import json
import os
import random
import subprocess
import sys
import time
from collections import defaultdict

OUT = "/home/user/workspace/robot_policy/external/scale001/out"
KEEP = {"m4r1": "active: RC-R0/R1 replay inputs, M4-V1 frozen-outcome records and every RC analysis read it directly; never archived before RC-C closes"}
LEVEL, PER_STRATUM, SEED = 9, 40, 0


def zsize(path):
    p = subprocess.run(["zstd", f"-{LEVEL}", "-q", "-c", "-T4", path], capture_output=True)
    return len(p.stdout)


def main(dst):
    rng = random.Random(SEED)
    strata = defaultdict(list)
    for stage in sorted(os.listdir(OUT)):
        top = os.path.join(OUT, stage)
        files = [os.path.join(dp, f) for dp, _, fs in os.walk(top) for f in fs] if os.path.isdir(top) else [top]
        for f in files:
            ext = f.rsplit(".", 1)[-1] if "." in os.path.basename(f) else "(none)"
            strata[(stage if os.path.isdir(top) else "(top-level files)", ext)].append((f, os.path.getsize(f)))
    rows, t0 = [], time.time()
    for (stage, ext), fl in sorted(strata.items()):
        tot = sum(s for _, s in fl)
        if tot < 5e6 or ext in ("jpg", "mp4", "png", "pt"):          # already-compressed media / weights; or negligible
            rows.append({"stage": stage, "ext": ext, "files": len(fl), "gb": round(tot / 1e9, 4), "sampled": 0, "ratio": 1.0 if ext in ("jpg", "mp4", "png", "pt") else None, "est_saving_gb": 0.0})
            continue
        smp = rng.sample(fl, min(PER_STRATUM, len(fl)))
        o = sum(s for _, s in smp)
        c = sum(zsize(f) for f, _ in smp)
        r = c / o if o else 1.0
        rows.append({"stage": stage, "ext": ext, "files": len(fl), "gb": round(tot / 1e9, 4), "sampled": len(smp), "sample_gb": round(o / 1e9, 4),
                     "ratio": round(r, 3), "est_saving_gb": round(tot * (1 - r) / 1e9, 3)})
        print(stage, ext, rows[-1]["gb"], "ratio", rows[-1]["ratio"], "save", rows[-1]["est_saving_gb"], flush=True)
    by_stage = defaultdict(lambda: {"gb": 0.0, "est_saving_gb": 0.0})
    for r in rows:
        by_stage[r["stage"]]["gb"] += r["gb"]
        by_stage[r["stage"]]["est_saving_gb"] += r["est_saving_gb"]
    cand = {k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in by_stage.items() if k not in KEEP}
    res = {"id": "SCALE001-M4-RC-R1 compression feasibility audit (read-only)", "zstd_level": LEVEL, "per_stratum_sample": PER_STRATUM, "seed": SEED,
           "excluded_stages": KEEP, "strata": rows, "by_stage": {k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in by_stage.items()},
           "candidate_saving_gb": round(sum(v["est_saving_gb"] for v in cand.values()), 3), "audit_wall_s": round(time.time() - t0, 1)}
    json.dump(res, open(dst, "w"), indent=1)
    print(json.dumps({"by_stage": res["by_stage"], "candidate_saving_gb": res["candidate_saving_gb"], "wall_s": res["audit_wall_s"]}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
