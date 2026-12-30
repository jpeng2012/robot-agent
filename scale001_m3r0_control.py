#!/usr/bin/env python3
"""SCALE001-M3-R0 generic control feasibility (offline part; CPU).

  policy-venv/bin/python scale001_m3r0_control.py ik <out.json>          IK on small Cartesian/orientation adjustments
  policy-venv/bin/python scale001_m3r0_control.py tracking <out.json>    commanded vs measured execution in existing runs

ik: from the commanded state of each of the 12 acquisition triggers (and both arms), targets = current TCP pose moved
by small translations (1, 2, 5, 10 cm along +-x, +-y, +-z) or rotated (0.05, 0.1, 0.2, 0.4 rad about the TCP x, y, z
axes); scale001_m3_kin.Kinematics.ik (the tool available to candidates) with the frozen bounds; convergence, residual
position / orientation error, iterations, compute time and the largest joint change (vs the frozen 0.25 rad/step).
tracking: in the acquisition-side capability executions recorded by M3 (b_test1_v2, b_test2_v3, smoke E-hold) the
commanded 14-D targets vs the sidecar's measured joints and measured TCP, per step after each command."""
import glob
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scale001_m3_kin as kin  # noqa: E402
import scale001_m3r0_perception as P  # noqa: E402

URDF = "/home/user/workspace/robot_policy/external/scale001/m3/robot/arx5_description_isaac.urdf"
OUT = "/home/user/workspace/robot_policy/external/scale001/out/m3"


def ik_study(out):
    cases = [c["case"] for c in json.load(open(f"{P.EVID}/index.json"))["cases"]]
    rows = []
    for case in cases:
        h, o = P.load_npz(f"{P.EVID}/{case}/history.npz"), P.load_npz(f"{P.EVID}/{case}/trigger_obs.npz")
        K = kin.Kinematics(URDF, h["robot"]["base_pose"])
        lo, hi = np.asarray(h["robot"]["bounds_lo"]), np.asarray(h["robot"]["bounds_hi"])
        for side, sl in (("left", slice(0, 6)), ("right", slice(7, 13))):
            q0 = np.asarray(o["joint_cmd"][sl], float)
            T0 = K.fk(side, q0)["tcp"]
            targets = []
            for d in (0.01, 0.02, 0.05, 0.10):
                for ax in range(3):
                    for sg in (1, -1):
                        T = T0.copy()
                        T[ax, 3] += sg * d
                        targets.append(("translate", d, T))
            for a in (0.05, 0.1, 0.2, 0.4):
                for ax in range(3):
                    for sg in (1, -1):
                        T = T0.copy()
                        T[:3, :3] = T0[:3, :3] @ kin.axis_angle_R(np.eye(3)[ax], sg * a)
                        targets.append(("rotate", a, T))
            for kind, mag, T in targets:
                t0 = time.perf_counter()
                q, info = K.ik(side, T, q0, orientation=True, lower=lo[sl], upper=hi[sl], iters=400)
                dt = time.perf_counter() - t0
                Tq = K.fk(side, q)["tcp"]
                rows.append({"case": case, "side": side, "kind": kind, "mag": mag, "converged": bool(info["converged"]), "pos_err_mm": 1000 * float(np.linalg.norm(Tq[:3, 3] - T[:3, 3])),
                             "rot_err_rad": float(kin.rot_err(Tq[:3, :3], T[:3, :3])), "iters": int(info["iters"]), "ms": 1000 * dt, "max_dq_rad": float(np.abs(np.asarray(q) - q0).max()),
                             "at_bound": bool(np.any(np.isclose(q, lo[sl], atol=1e-6) | np.isclose(q, hi[sl], atol=1e-6))), "tcp_z_ok": bool(Tq[2, 3] >= 0.745)})
    summ = {}
    for kind in ("translate", "rotate"):
        for mag in sorted({r["mag"] for r in rows if r["kind"] == kind}):
            R = [r for r in rows if r["kind"] == kind and r["mag"] == mag]
            conv = [r for r in R if r["converged"]]
            summ[f"{kind}_{mag:g}"] = {"n": len(R), "converged": len(conv), "pos_err_mm_max_conv": round(max([r["pos_err_mm"] for r in conv] or [0]), 3),
                                      "rot_err_rad_max_conv": round(max([r["rot_err_rad"] for r in conv] or [0]), 5), "nonconv_pos_err_mm_median": round(float(np.median([r["pos_err_mm"] for r in R if not r["converged"]] or [0])), 1),
                                      "at_bound": sum(r["at_bound"] for r in R), "tcp_z_violations": sum(not r["tcp_z_ok"] for r in R),
                                      "max_dq_rad_median": round(float(np.median([r["max_dq_rad"] for r in R])), 3), "steps_needed_at_0.25_median": int(np.median([np.ceil(r["max_dq_rad"] / 0.25) for r in R])),
                                      "ms_median": round(float(np.median([r["ms"] for r in R])), 1), "ms_max": round(max(r["ms"] for r in R), 1)}
    json.dump({"rows": rows, "summary": summ}, open(out, "w"), indent=1)
    print(json.dumps(summ, indent=1))


def tracking(out):
    """Commanded (capability) target at step s vs measured state recorded after step s."""
    res = {}
    for label in ("b_test1_v2", "b_test2_v3", "smoke_harness"):
        errs = {"joint_abs_rad": [], "tcp_mm": [], "lag1_joint_abs_rad": [], "grip_settle_steps": []}
        for ep_dir in sorted(glob.glob(f"{OUT}/{label}/record/ep*_seed*")):
            steps = [json.loads(l) for l in open(f"{ep_dir}/steps.jsonl")]
            seed = ep_dir.rsplit("seed", 1)[1]
            rtf = sorted(glob.glob(f"{OUT}/{label}/rt/rt_*seed{seed}_ep{int(ep_dir.split('/ep')[1][:2]):02d}.jsonl"))
            if not rtf:
                continue
            L = [json.loads(l) for l in open(rtf[0])]
            K = kin.Kinematics(URDF, L[0]["robot_base_pose"]["left"])
            rt = {int(r["step"]): r for r in L[1:] if r.get("step") is not None}
            cap = [s for s in steps if s.get("source") == "capability"]
            for i, s in enumerate(cap):
                a = np.asarray(s["action"], float)
                r = rt.get(s["step"])
                if r is None:
                    continue
                qm = np.asarray(r["qpos_measured"], float)
                qc = np.r_[a[:6], a[7:13]]
                errs["joint_abs_rad"].append(float(np.abs(qm - qc).max()))
                for side, sl in (("left", slice(0, 6)), ("right", slice(7, 13))):
                    errs["tcp_mm"].append(1000 * float(np.linalg.norm(K.fk(side, a[sl])["tcp"][:3, 3] - np.asarray(r["tcp_pose"][side][:3]))))
                nxt = rt.get(s["step"] + 1)
                if nxt is not None and i + 1 < len(cap) and cap[i + 1]["step"] == s["step"] + 1 and np.allclose(cap[i + 1]["action"], a):
                    errs["lag1_joint_abs_rad"].append(float(np.abs(np.asarray(nxt["qpos_measured"], float) - qc).max()))
        res[label] = {k: ({"n": len(v), "median": round(float(np.median(v)), 4), "p95": round(float(np.percentile(v, 95)), 4), "max": round(float(np.max(v)), 4)} if v else None) for k, v in errs.items()}
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    {"ik": ik_study, "tracking": tracking}[sys.argv[1]](sys.argv[2])
