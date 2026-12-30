#!/usr/bin/env python3
"""SCALE001-M3-P2 simulator launcher (host side). Every P2 simulator run goes through here:

  python3 scale001_p2_collect.py probe <label> <task> <first_seed> <last_seed> <worst_case_s>    scene-attribute probe
  python3 scale001_p2_collect.py run <label> <plan.json> <worst_case_s>                         compact P2 recording
  python3 scale001_p2_collect.py ledger

Budget guards (frozen in docs/scale001/p2/frozen_p2.json "resources"): a run starts only if the P2 GPU wall ledger plus
its declared worst case fits GPU_CAP_S (2 GPU-h for all of P2) and the SCALE001 footprint (du -sb external/scale001 +
the 17.1 GB image, decimal GB) plus the run's declared worst-case size stays under 40 GB minus a 0.1 GB margin. P2
recordings are written directly in their retained compact form (head-camera provider inputs + evaluation-only labels;
no raw copy), so the worst case is the retained size. The container is killed at the worst case and its wall time is
always appended to the ledger. Labels (run names) are never reused. No ANTHROPIC* variable reaches the container."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

R = Path(__file__).resolve().parent
EXT = Path("/home/user/workspace/robot_policy/external/scale001")
OUT = EXT / "out/p2"
LEDGER = OUT / "gpu_wall_ledger.jsonl"
GPU_CAP_S = 2 * 3600
DISK_CEILING_GB, MARGIN_GB, IMAGE_GB = 40.0, 0.1, 17.1
ITEM_MB = 0.16                      # head-camera rgb + float32 depth (measured 0.127 MB compressed) + segmentation label + margin
IMAGE = "lerobot-sim-robotwin:m0-cu128"
SCRIPTS = ("scale001_p2_probe.py", "scale001_p2_scenarios.py", "scale001_d1_scenarios.py", "scale001_m3_sidecar.py", "scale001_p1_rgbd_sidecar.py")


def used_s():
    return sum(json.loads(l)["wall_s"] for l in open(LEDGER)) if LEDGER.exists() else 0.0


def footprint_gb():
    out = subprocess.run(["du", "-sb", str(EXT)], capture_output=True, text=True).stdout.split()[0]
    return int(out) / 1e9 + IMAGE_GB


def guard(worst_s, worst_gb):
    if used_s() + float(worst_s) > GPU_CAP_S:
        raise SystemExit(f"GPU cap: ledger {used_s() / 3600:.3f} h + worst case {float(worst_s) / 3600:.3f} h > {GPU_CAP_S / 3600} h; not started")
    fp = footprint_gb()
    if fp + worst_gb > DISK_CEILING_GB - MARGIN_GB:
        raise SystemExit(f"disk: footprint {fp:.3f} GB + worst case {worst_gb:.3f} GB > {DISK_CEILING_GB - MARGIN_GB} GB; not started")
    return fp


def _docker(label, o, args, worst_s, extra_mounts=()):
    name = f"scale001-p2-{label}"
    mounts = []
    for f in SCRIPTS:
        mounts += ["-v", f"{R / f}:/p2/{f}:ro"]
    cmd = ["docker", "run", "--rm", "--name", name, "--gpus", "all", "--network", "none", "--shm-size", "4g", *mounts, *extra_mounts,
           "-v", f"{o}:/out", IMAGE, "python", *args]
    env = {k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC")}
    t = time.time()
    with open(o / "driver.log", "w") as log:
        try:
            rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, timeout=float(worst_s)).returncode
        except subprocess.TimeoutExpired:
            subprocess.run(["docker", "rm", "-f", name], capture_output=True)
            rc = "timeout"
    wall = round(time.time() - t, 1)
    subprocess.run(["docker", "run", "--rm", "--user", "0", "--network", "none", "--entrypoint", "chown", "-v", f"{o}:/x", IMAGE, "-R", f"{os.getuid()}:{os.getgid()}", "/x"],
                   capture_output=True)
    return rc, wall


def _new(label):
    o = OUT / label
    if o.exists():
        raise SystemExit(f"{o} exists; labels are never reused")
    o.mkdir(parents=True)
    os.chmod(o, 0o777)
    return o


def _book(label, kind, n, wall, rc):
    with open(LEDGER, "a") as f:
        f.write(json.dumps({"label": label, "kind": kind, "n": n, "wall_s": wall, "rc": rc, "t": time.time()}) + "\n")
    print(json.dumps({"label": label, "rc": rc, "wall_s": wall, "ledger_h": round(used_s() / 3600, 3), "footprint_gb": round(footprint_gb(), 3)}))


def probe(label, task, a, b, worst_s):
    guard(worst_s, 0.001)
    o = _new(label)
    rc, wall = _docker(label, o, ["/p2/scale001_p2_probe.py", task, str(a), str(b), "/out/probe.jsonl"], worst_s)
    _book(label, "probe", int(b) - int(a) + 1, wall, rc)


def run(label, plan, worst_s):
    p = json.load(open(plan))
    worst_gb = ITEM_MB * p["max_keyframes"] * len(p["episodes"]) / 1000
    guard(worst_s, worst_gb)
    o = _new(label)
    for d in ("inputs", "labels", "scenario_log"):
        (o / d).mkdir()
        os.chmod(o / d, 0o777)
    (o / "plan.json").write_text(Path(plan).read_text())
    rc, wall = _docker(label, o, ["/p2/scale001_p2_scenarios.py", "run", "/p2/plan.json", "/out"], worst_s, ["-v", f"{o / 'plan.json'}:/p2/plan.json:ro"])
    _book(label, "run", len(p["episodes"]), wall, rc)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "probe" and len(a) == 6:
        probe(*a[1:])
    elif a and a[0] == "run" and len(a) == 4:
        run(*a[1:])
    elif a and a[0] == "ledger":
        print(json.dumps({"used_h": round(used_s() / 3600, 3), "cap_h": GPU_CAP_S / 3600, "footprint_gb": round(footprint_gb(), 3)}))
    else:
        sys.exit(__doc__)
