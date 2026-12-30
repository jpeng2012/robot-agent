#!/usr/bin/env python3
"""SCALE001-M3-P2-A1 simulator launcher (host side) for the controlled tipped-mug scenes. Reuses the frozen P2 launcher
(scale001_p2_collect.py, NOT modified: same GPU wall ledger, same 2 GPU-h aggregate cap, same container isolation, no
ANTHROPIC* variable) with the user-authorized amended disk ceiling (2026-12-03: 40 -> 45 GB, conditional on physical
capacity) and the A1 scenario script.

  python3 scale001_p2a1_collect.py run <label> <plan.json> <worst_case_s>
  python3 scale001_p2a1_collect.py disk                 physical-capacity check of the amended ceiling

Physical check before every run: free space on the filesystem holding external/scale001 must cover the whole remaining
headroom to the amended ceiling plus a 20 GB physical safety margin."""
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scale001_p2_collect as COL  # noqa: E402

AMENDED_CEILING_GB = 45.0
PHYSICAL_MARGIN_GB = 20.0
COL.DISK_CEILING_GB = AMENDED_CEILING_GB
COL.SCRIPTS = COL.SCRIPTS + ("scale001_p2a1_scenarios.py",)
ITEM_MB = COL.ITEM_MB


def disk():
    fp = COL.footprint_gb()
    free = shutil.disk_usage(COL.EXT).free / 1e9
    need = AMENDED_CEILING_GB - fp + PHYSICAL_MARGIN_GB
    return {"footprint_gb": round(fp, 3), "amended_ceiling_gb": AMENDED_CEILING_GB, "physical_free_gb": round(free, 2), "headroom_to_ceiling_gb": round(AMENDED_CEILING_GB - fp, 3),
            "physical_margin_gb": PHYSICAL_MARGIN_GB, "ok": free >= need}


def run(label, plan, worst_s):
    d = disk()
    if not d["ok"]:
        raise SystemExit(f"physical disk: {d}; not started")
    p = json.load(open(plan))
    worst_gb = ITEM_MB * p["max_keyframes"] * len(p["episodes"]) / 1000
    COL.guard(worst_s, worst_gb)
    o = COL._new(label)
    for x in ("inputs", "labels", "scenario_log"):
        (o / x).mkdir()
        os.chmod(o / x, 0o777)
    (o / "plan.json").write_text(Path(plan).read_text())
    rc, wall = COL._docker(label, o, ["/p2/scale001_p2a1_scenarios.py", "run", "/p2/plan.json", "/out"], worst_s, ["-v", f"{o / 'plan.json'}:/p2/plan.json:ro"])
    COL._book(label, "run_a1", len(p["episodes"]), wall, rc)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "run" and len(a) == 4:
        run(*a[1:])
    elif a == ["disk"]:
        print(json.dumps(disk()))
    else:
        sys.exit(__doc__)
