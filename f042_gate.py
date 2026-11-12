#!/usr/bin/env python3
"""F042 Phase 1A gate client (evaluation-only, uncommitted; no model calls).

  uv run python f042_gate.py e0  <out_dir_name> <seed> [<seed> ...]
  uv run python f042_gate.py e0b <out_dir_name> <seed>:<roll> [...]

Runs f042_gate_worker.py in the robocasa env (F038_ROBOCASA_PYTHON), one worker process per seed; writes JSON records under
traces/<out_dir_name>/ (the name, not a path, is used).
"""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORKER = ROOT / "f042_gate_worker.py"


def rpc(proc, op, **kw):
    proc.stdin.write(json.dumps({"op": op, **kw}) + "\n")
    proc.stdin.flush()
    line = proc.stdout.readline()
    if not line:
        raise RuntimeError(f"worker exited during {op}")
    r = json.loads(line)
    if not r["ok"]:
        raise RuntimeError(r["error"])
    return r["result"]


def run(seed, op, group="dish_brush", **kw):
    log = tempfile.NamedTemporaryFile("w+", prefix="f042_worker_", suffix=".log", delete=False)
    p = subprocess.Popen([os.environ["F038_ROBOCASA_PYTHON"], "-I", str(WORKER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=log, text=True, cwd=ROOT, env={**os.environ, "MUJOCO_GL": "egl"})
    try:
        rpc(p, "init", seed=seed, group=group)
        return rpc(p, op, **kw)
    finally:
        try:
            rpc(p, "close")
        except Exception:
            pass
        p.wait(timeout=60)
        log.close()
        os.unlink(log.name)


def write(out, name, obj):
    out.mkdir(parents=True, exist_ok=True)
    b = json.dumps(obj, indent=1, default=str).encode()
    (out / name).write_bytes(b)
    return hashlib.sha256(b).hexdigest()


if __name__ == "__main__":
    mode, out = sys.argv[1], ROOT / "traces" / Path(sys.argv[2]).name
    if mode == "e0c":  # e0c <out> <group> <seed> ...
        grp = sys.argv[3]
        for a in sys.argv[4:]:
            try:
                r = run(int(a), "e0c", group=grp)
            except Exception as ex:
                r = {"seed": int(a), "group": grp, "error": str(ex)[-1500:]}
            h = write(out / "e0c" / grp, f"seed_{a}.json", r)
            print("E0C", grp, a, json.dumps({"error": r["error"][-200:]} if "error" in r else
                                             {"model": r["geometry"]["object"]["model"], "levels": r["levels"], "reasons": r["reason_counts"],
                                              "h_above_floor": round(r["tight"]["height_above_drawer_floor_m"], 3), "wall_s": r["wall_s"], "sha256": h}), flush=True)
        sys.exit(0)
    for a in sys.argv[3:]:
        if mode == "e0":
            r = run(int(a), "e0")
            h = write(out / "e0", f"seed_{a}.json", r)
            g = r["geometry"]
            print("E0", a, json.dumps({"frac": round(g["drawer"]["fraction_robocasa"], 4), "exposed_share": round(g["object"]["exposed_share"], 3),
                                       "width": round(g["object"]["footprint_short_m"], 3), "static_robot_drawer_m": g["base"]["min_static_robot_to_drawer_m"],
                                       "ok": {rk: {dx: v["ok"] for dx, v in rv.items()} for rk, rv in r["ik"].items()},
                                       "first_fail": {rk: {dx: v["first_fail"] for dx, v in rv.items()} for rk, rv in r["ik"].items()}, "sha256": h}), flush=True)
        elif mode == "e1a_plan":
            r = run(int(a), "e1a_plan")
            h = write(out / "e1a_plan", f"seed_{a}.json", r)
            print("E1APLAN", a, json.dumps({"chosen": r["chosen_roll"], "width_ok": r["width_ok"], "fingertip_ok": r["fingertip_ok"], "local": {k: v for k, v in r["local"].items() if k != "candidates"}, "candidates": [(round(c["t"], 3), c.get("local_top_z") and round(c["local_top_z"], 3), c.get("max_width_m") and round(c["max_width_m"], 3), round(c["fingertip_above_bottom_m"], 3), round(geo_y, 3), c["feasible"]) for c in r["local"].get("candidates", []) for geo_y in [c["xy"][1]]], "stop": r.get("stop"),
                                            "rolls": {k: {"ok": v["ok"], "path_ok": v["path_ok"], "extraction": v["extraction"],
                                                          "segs": {n: (sg["ok"], round(sg["min_joint_margin_rad"], 3), sg["min_clear_m"] and round(sg["min_clear_m"], 4), sg["clear_pair"],
                                                                       sg["contacts"][:2], sg["object_contacts_disallowed"][:2], sg.get("closure")) for n, sg in v["segments"].items()}}
                                                      for k, v in r["rolls"].items()}, "sha256": h}, default=str), flush=True)
        elif mode == "e0b":
            s, roll = a.split(":")
            r = run(int(s), "e0b", roll=roll)
            h = write(out / "e0b", f"seed_{s}_{roll}.json", r)
            print("E0B", a, json.dumps({"reached": r["reached_pre_grasp"], "stop": r["stop"], "phases": r["phases"],
                                        "max_abs_q_diff_exec_vs_ik": r["max_abs_q_diff_exec_vs_ik"], "sha256": h}), flush=True)
