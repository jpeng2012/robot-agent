#!/usr/bin/env python3
"""SCALE001-M4-R0 simulator launcher (host side) for the oracle-assisted control-feasibility probe
(scale001_m4r0_scenarios.py). Adapted from scale001_d1_collect.py (unchanged).

  python3 scale001_m4r0_collect.py run <label> <plan.json> <worst_case_s>
  python3 scale001_m4r0_collect.py ledger

Guards: a run starts only if the M4-R0 GPU wall ledger plus its declared worst case fits GPU_CAP_S (2 GPU-h for all
of M4-R0) and the SCALE001 disk footprint stays under the 45 GB ceiling minus a 0.1 GB margin. The container is killed
at the worst case and its wall time is always appended to the ledger. Labels are never reused. No ANTHROPIC* variable
reaches the container; no network."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

R = Path(__file__).resolve().parent
EXT = Path("/home/user/workspace/robot_policy/external/scale001")
OUT = EXT / "out/m4r0"
LEDGER = OUT / "gpu_wall_ledger.jsonl"
GPU_CAP_S = 2 * 3600
DISK_CEILING_GB, MARGIN_GB, IMAGE_GB, WORST_GB = 45.0, 0.1, 17.1, 0.05


def used_s():
    return sum(json.loads(l)["wall_s"] for l in open(LEDGER)) if LEDGER.exists() else 0.0


def footprint_gb():
    return int(subprocess.run(["du", "-sb", str(EXT)], capture_output=True, text=True).stdout.split()[0]) / 1e9 + IMAGE_GB


def run(label, plan, worst_s):
    o = OUT / label
    if o.exists():
        raise SystemExit(f"{o} exists; labels are never reused")
    if used_s() + float(worst_s) > GPU_CAP_S:
        raise SystemExit(f"GPU cap: ledger {used_s() / 3600:.3f} h + worst case {float(worst_s) / 3600:.3f} h > {GPU_CAP_S / 3600} h; not started")
    if footprint_gb() + WORST_GB > DISK_CEILING_GB - MARGIN_GB:
        raise SystemExit("disk ceiling; not started")
    (o / "scenario_log").mkdir(parents=True)
    os.chmod(o / "scenario_log", 0o777)
    (o / "plan.json").write_text(Path(plan).read_text())
    name = f"scale001-m4r0-{label}"
    cmd = ["docker", "run", "--rm", "--name", name, "--gpus", "all", "--network", "none", "--shm-size", "4g",
           "-v", f"{R / 'scale001_m4r0_scenarios.py'}:/m4/scale001_m4r0_scenarios.py:ro", "-v", f"{R / 'scale001_m3_kin.py'}:/m4/scale001_m3_kin.py:ro",
           "-v", f"{EXT / 'm3/robot/arx5_description_isaac.urdf'}:/m4/robot.urdf:ro", "-v", f"{o / 'plan.json'}:/m4/plan.json:ro", "-v", f"{o}:/out",
           "lerobot-sim-robotwin:m0-cu128", "python", "/m4/scale001_m4r0_scenarios.py", "run", "/m4/plan.json", "/out"]
    env = {k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC")}
    t = time.time()
    with open(o / "driver.log", "w") as log:
        try:
            rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, timeout=float(worst_s)).returncode
        except subprocess.TimeoutExpired:
            subprocess.run(["docker", "rm", "-f", name], capture_output=True)
            rc = "timeout"
    wall = round(time.time() - t, 1)
    subprocess.run(["docker", "run", "--rm", "--user", "0", "--network", "none", "--entrypoint", "chown", "-v", f"{o}:/x", "lerobot-sim-robotwin:m0-cu128",
                    "-R", f"{os.getuid()}:{os.getgid()}", "/x"], capture_output=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(LEDGER, "a") as f:
        f.write(json.dumps({"label": label, "wall_s": wall, "rc": rc, "t": time.time()}) + "\n")
    print(json.dumps({"label": label, "rc": rc, "wall_s": wall, "ledger_h": round(used_s() / 3600, 3), "footprint_gb": round(footprint_gb(), 2)}))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "run" and len(a) == 4:
        run(a[1], a[2], a[3])
    elif a == ["ledger"]:
        print(json.dumps({"used_h": round(used_s() / 3600, 3), "cap_h": GPU_CAP_S / 3600, "footprint_gb": round(footprint_gb(), 2)}))
    else:
        sys.exit(__doc__)
