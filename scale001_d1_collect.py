#!/usr/bin/env python3
"""SCALE001-M3-P1-D1 collection launcher (host side). Every simulator run goes through here:

  python3 scale001_d1_collect.py run <label> <plan.json> <worst_case_s>   controlled scenarios (scale001_d1_scenarios.py)
  python3 scale001_d1_collect.py ledger

Budget guards (frozen in docs/scale001/p1d1/frozen_d1.json "resources"): a run starts only if the D1 GPU wall ledger
plus its declared worst case fits GPU_CAP_S (3 GPU-h for all of D1) and the SCALE001 disk footprint plus the run's
declared worst-case size stays under the 40 GB ceiling (decimal GB, the strict reading) minus a 0.1 GB margin. The container is killed at the worst
case (timeout), and its wall time is always appended to the ledger. Labels are never reused. No ANTHROPIC* variable
reaches the container."""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

R = Path(__file__).resolve().parent
EXT = Path("/home/user/workspace/robot_policy/external/scale001")
OUT = EXT / "out/p1d1"
LEDGER = OUT / "gpu_wall_ledger.jsonl"
GPU_CAP_S = 3 * 3600
DISK_CEILING_GB, MARGIN_GB, IMAGE_GB = 40.0, 0.1, 17.1      # decimal GB (strict reading); image size as `docker images` reports it
KF_MB = 0.65                                                 # measured: staged P1 keyframe 0.62 MB


def used_s():
    return sum(json.loads(l)["wall_s"] for l in open(LEDGER)) if LEDGER.exists() else 0.0


def footprint_gb():
    out = subprocess.run(["du", "-sb", str(EXT)], capture_output=True, text=True).stdout.split()[0]
    return int(out) / 1e9 + IMAGE_GB


def run(label, plan, worst_s):
    o = OUT / label
    if o.exists():
        raise SystemExit(f"{o} exists; labels are never reused")
    p = json.load(open(plan))
    worst_gb = 2 * KF_MB * p["max_keyframes"] * len(p["episodes"]) / 1000      # raw + staged copy, upper bound
    if used_s() + float(worst_s) > GPU_CAP_S:
        raise SystemExit(f"GPU cap: ledger {used_s() / 3600:.2f} h + worst case {float(worst_s) / 3600:.2f} h > 3 h; not started")
    fp = footprint_gb()
    if fp + worst_gb > DISK_CEILING_GB - MARGIN_GB:
        raise SystemExit(f"disk: footprint {fp:.2f} GB + worst case {worst_gb:.2f} GB > {DISK_CEILING_GB - MARGIN_GB} GB; not started")
    for d in ("rt", "sensor", "labels", "scenario_log"):
        (o / d).mkdir(parents=True, exist_ok=True)
        os.chmod(o / d, 0o777)
    shutil.copy(plan, o / "plan.json")
    name = f"scale001-d1-{label}"
    mounts = []
    for f in ("scale001_d1_scenarios.py", "scale001_m3_sidecar.py", "scale001_p1_rgbd_sidecar.py"):
        mounts += ["-v", f"{R / f}:/d1/{f}:ro"]
    cmd = ["docker", "run", "--rm", "--name", name, "--gpus", "all", "--network", "none", "--shm-size", "4g", *mounts,
           "-v", f"{o / 'plan.json'}:/d1/plan.json:ro", "-v", f"{o}:/out", "lerobot-sim-robotwin:m0-cu128",
           "python", "/d1/scale001_d1_scenarios.py", "run", "/d1/plan.json", "/out"]
    env = {k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC")}
    t = time.time()
    with open(o / "driver.log", "w") as log:
        try:
            rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, timeout=float(worst_s)).returncode
        except subprocess.TimeoutExpired:
            subprocess.run(["docker", "rm", "-f", name], capture_output=True)
            rc = "timeout"
    wall = round(time.time() - t, 1)
    # files written by the container user are handed back to the host user (so D1's own intermediates can be pruned)
    subprocess.run(["docker", "run", "--rm", "--user", "0", "--network", "none", "--entrypoint", "chown", "-v", f"{o}:/x", "lerobot-sim-robotwin:m0-cu128",
                    "-R", f"{os.getuid()}:{os.getgid()}", "/x"], capture_output=True)
    with open(LEDGER, "a") as f:
        f.write(json.dumps({"label": label, "episodes": len(p["episodes"]), "wall_s": wall, "rc": rc, "t": time.time()}) + "\n")
    print(json.dumps({"label": label, "rc": rc, "wall_s": wall, "ledger_h": round(used_s() / 3600, 3), "footprint_gb": round(footprint_gb(), 2)}))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "run" and len(a) == 4:
        run(a[1], a[2], a[3])
    elif a and a[0] == "ledger":
        print(json.dumps({"used_h": round(used_s() / 3600, 3), "cap_h": GPU_CAP_S / 3600, "footprint_gb": round(footprint_gb(), 2)}))
    else:
        sys.exit(__doc__)
