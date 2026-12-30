#!/usr/bin/env python3
"""SCALE001-M10 block handover, Resume1 closure (turn 75): CPU analysis of the hand-back events of m10ho_resume1 from the
existing launch records only (no simulation, no model). Trusted side: reads simulator truth from the run directories.

For every continuation run of v1..v4 and the two situations where the program moved (case_01, case_15):
  block pose (position, tilt of its long axis from vertical, yaw) at reset, at the trigger T and at hand-back; what touches the
  block at hand-back; the robot's 14-D state at hand-back against the natural pi0.5 state 5 steps before its own first left-finger
  contact in the replayed prefix; the policy's first commanded action after hand-back against the state (the per-step jump),
  set against the per-step changes of the natural policy over all replayed prefixes; the block's tilt over the next steps;
  the natural range of each left-arm joint over the prefixes.

  [M10_HO_RUNS=<root>/m4r1] ../external/scale001/policy-venv/bin/python -B m10_ho_handback.py [out.json]"""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot

RUNS = Path(os.environ.get("M10_HO_RUNS", "/home/user/workspace/robot_policy/external/scale001/out/m4r1"))   # or a restored copy (scale001_archive.py restore m10ho_closed <root>)
ARM = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]                 # 14-D state: left 6 joints, left gripper, right 6 joints, right gripper
UPRIGHT_MAX_DEG = 30


def jl(p):
    return [json.loads(x) for x in open(p)]


def box(q):
    """[x y z qw qx qy qz]; the block's long axis is its local z (0.2 m)."""
    r = Rot.from_quat([q[4], q[5], q[6], q[3]])
    return {"x": round(q[0], 3), "y": round(q[1], 3), "z": round(q[2], 3), "tilt_deg": round(math.degrees(math.acos(min(1.0, abs(r.apply([0, 0, 1])[2])))), 1),
            "yaw_deg": round(math.degrees(r.as_euler("zyx")[0]), 0)}


def touching(rec):
    return sorted({c[1] if c[0] == "box" else c[0] for c in rec.get("contacts", []) if "box" in c[:2]} - {"box"})


def run(v):
    d = RUNS / f"ho_res_score{v}_v{v}"
    trusted = json.loads((d / "continuation_trusted.json").read_text())["records"]
    natural_steps, prefix_states, events = [], [], []
    for e in jl(d / "record/episodes.jsonl"):
        case, ep, seed, T = e["plan"]["situation"], e["episode"], e["seed"], e["plan"]["replay"]["until"]
        rd = d / f"record/ep{ep:02d}_seed{seed}"
        st = {r["step"]: r for r in jl(rd / "steps.jsonl")}
        S = np.array([st[s]["state"] for s in range(T + 1)])
        natural_steps += np.abs(np.diff(S[:, ARM], axis=0)).max(axis=1).tolist()
        prefix_states += S.tolist()
        hb = trusted[case]["last_handback_step"]
        if hb is None:
            continue
        priv = {r["step"]: r for r in jl(d / f"privileged/priv_handover_block_seed{seed}_ep{ep:02d}.jsonl")[1:] if "step" in r}
        lf = next((s for s in range(1, T) if s in priv and any(n.startswith("fl_") for n in touching(priv[s]))), None)
        ev = {"version": v, "case": case, "trigger_step": T, "handback_step": hb, "outcome": trusted[case]["outcome"], "call_endings": trusted[case]["call_endings"],
              "block_at_reset": box(priv[0]["objects"]["box"]), "block_at_T": box(priv[T]["objects"]["box"]), "block_at_handback": box(priv[hb]["objects"]["box"]),
              "touching_block_at_handback": touching(priv[hb]), "state_at_handback": [round(x, 3) for x in st[hb]["state"]],
              "natural_first_left_contact_step": lf, "natural_state_5_steps_before": [round(x, 3) for x in st[lf - 5]["state"]] if lf else None}
        if trusted[case]["outcome"] != "completed_by_program" and hb + 1 in st:
            x0 = np.array(st[hb]["state"])
            after = []
            for s in range(hb + 1, min(hb + 51, max(st) + 1)):
                a, x1 = np.array(st[s]["action"]), np.array(st[s]["state"])
                after.append({"step": s, "source": st[s].get("source"), "max_arm_change_rad": round(float(np.abs(x1[ARM] - x0[ARM]).max()), 3),
                              "joint": int(ARM[int(np.abs(x1[ARM] - x0[ARM]).argmax())]), "block_tilt_deg": box(priv[s]["objects"]["box"])["tilt_deg"] if s in priv else None,
                              "grippers": [round(x1[6], 2), round(x1[13], 2)]})
                x0 = x1
            ev["first_policy_step"] = after[0]
            ev["steps_until_block_not_upright"] = next((r["step"] - hb for r in after if r["block_tilt_deg"] is not None and r["block_tilt_deg"] > UPRIGHT_MAX_DEG), None)
            ev["next_steps"] = after[:5]
            ch = np.load(rd / "predicted_chunks.npz", allow_pickle=True)
            ev["policy_predicted_at_handback"] = bool(hb in set(int(x) for x in ch["prediction_step"]))
        events.append(ev)
    return events, natural_steps, prefix_states


def main(out=None):
    events, nat, prefix = [], [], None
    for v in (1, 2, 3, 4):
        e, n, p = run(v)
        events += e
        nat += n
        prefix = prefix or p                                    # the prefixes are identical in every run (same replay); one run's suffices
    P = np.array(prefix)
    rep = {"what": "hand-back events of m10ho_resume1 (trusted, CPU, existing records)", "upright_threshold_deg": UPRIGHT_MAX_DEG,
           "natural_policy_per_step_max_arm_change_rad": {"n_steps": len(nat), "median": round(float(np.median(nat)), 3), "p99": round(float(np.percentile(nat, 99)), 3), "max": round(float(max(nat)), 3)},
           "natural_left_arm_joint_range_rad": {f"joint{j}": [round(float(P[:, j].min()), 2), round(float(P[:, j].max()), 2)] for j in range(6)},
           "runtime_limits_for_programs": "scale001_m3_runtime.BOUNDS: max_arm_step_rad 0.25 per step; left joint5 allowed in [-pi, 1.85]; pi0.5's own actions are not rate-limited",
           "policy": "pi05_robotwin_m0a2: n_obs_steps 1 (no observation history), chunk_size 50, n_action_steps 50; an attempt's hand-back clears the action queue (m10_ho_calling)",
           "events": events}
    if out:
        Path(out).write_text(json.dumps(rep, indent=1) + "\n")
    return rep


if __name__ == "__main__":
    r = main(sys.argv[1] if len(sys.argv) > 1 else None)
    print(json.dumps({k: v for k, v in r.items() if k != "events"}, indent=1))
    for e in r["events"]:
        f = e.get("first_policy_step") or {}
        print(e["version"], e["case"], e["outcome"], "hb", e["handback_step"], "block", e["block_at_handback"], "touch", e["touching_block_at_handback"],
              "first step", f.get("max_arm_change_rad"), "joint", f.get("joint"), "tilt", f.get("block_tilt_deg"), "not upright after", e.get("steps_until_block_not_upright"))
