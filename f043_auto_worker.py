#!/usr/bin/env python3
"""F043 autonomous skill improvement (evaluation-only, uncommitted; scratch only, NO registered episode).

  python f043_auto_worker.py        JSON-lines protocol: init {seed}, auto {config}, close      (robocasa env, Python 3.11)

Imports the UNCHANGED Phase 6 worker (guarded executor) and, through it, the F042 executor, monitors and scratch dynamics.
One scene-independent pipeline, driven by a config (no per-seed values):
  1. lift-off height from the scene: as high as the space between the drawer floor and the counter-lip underside allows
     (balanced between the two), capped;
  2. geometric plan: Phase 1 grasps x pitch-while-withdrawing paths, checked by the F042 swept-path checker, kept only if the
     arm and the carried cup keep a required margin ABOVE the monitor limits and the IK path is continuous; ranked for
     robustness (clearance margin, then low gravity torque on the pinch);
  3. scratch dynamic trial with the Phase 6 lift-off guard and all F042 monitors unchanged.
"""
import importlib.util
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("f043_p6_worker", ROOT / "f043_p6_worker.py")
P6W = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P6W)
P5W, P6 = P6W.P5W, P6W.P6
P4W, P3W, P2W, P1W, X, M, C, G, E1, EW, D, P5 = P5W.P4W, P5W.P3W, P5W.P2W, P5W.P1W, P5W.X, P5W.M, P5W.C, P5W.G, P5W.E1, P5W.EW, P5W.D, P5W.P5
MON = P5["cup_monitor_m"]
ARM = D.E0D["near_clear_m"]

DEFAULT = {"lift_cap_m": 0.04, "lift_min_m": 0.02, "cup_margin_m": 0.002, "arm_margin_m": 0.002, "families": ["A"], "yaw_deg": [0, 30, -30], "dx_m": [0.0, 0.06, -0.06],
           "theta_deg": [20, 25, 30, 35, 40], "phi_deg": [20, 30, 40, 50], "continuity_rad": 0.10, "rank": "margin", "gate_margin_m": 0.001, "carried_cap_m": None, "lift_bias": 0.5, "sync_rotation": True, "lead_m": 0.012, "lead_rad": 0.05, "plan_joint_margin_rad": 0.20, "sag_rad": 0.0, "sag_margin_m": 0.0005, "compensate": True, "plan_rank": 0, "comp_max_rad": 0.08, "comp_max_m": 0.012}


class Auto(P6W.Trial6):
    def lift_scan(self):
        """Measured clearance of the level cup to everything (gripper excluded) when raised by h from rest: floor below, ceiling above."""
        import mujoco
        dd = mujoco.MjData(self.m)
        out = []
        for h in np.arange(0.016, 0.0451, 0.001):
            dd.qpos[:] = self.d.qpos
            dd.qpos[self.ojq + 2] += h
            mujoco.mj_forward(self.m, dd)
            cl, pair = self._mind(dd, self.tgt, self.env_nt)
            out.append([round(float(h), 3), float(cl), pair[1] if pair else None])
        return out

    def lift_height(self, cfg):
        scan = self.lift_scan()
        best = max(c for _, c, _ in scan)
        ok = [h for h, c, _ in scan if c >= best - 0.0005]              # plateau of the best achievable static clearance
        h = ok[0] + cfg["lift_bias"] * (ok[-1] - ok[0])                  # 0 = lowest, 1 = highest height on that plateau
        self._scan = {"best_static_clear_m": best, "plateau_m": [ok[0], ok[-1]], "table": scan[::3]}
        return float(np.clip(round(h, 3), cfg["lift_min_m"], cfg["lift_cap_m"]))

    def plan_search(self, cfg):
        p1 = json.loads((ROOT / P4W.P4["phase1_dir"] / f"seed_{self.seed}.json").read_text())
        b = self.obj_bid["obj"]
        com, mass = self.d.subtree_com[b].copy(), float(self.m.body_subtreemass[b])
        ok, n_paths, n_grasps, rej, near = [], 0, 0, {}, []
        for fam in cfg["families"]:
            geo = self.geo2
            if fam == "B":
                geo = json.loads(json.dumps(self.geo2, default=float))
                geo["counter"]["front_y"] = 1e9
            cands = P1W._sub(self.candidates(geo, self.tg)[0], P1W.P1["max_grasp_points"][fam])
            for rec in [r for r in p1[fam]["records"] if r["L3"]]:
                pg, Rg = P2W.Extract.rebuild(self, rec, cands)
                ap = self.approach(pg, Rg)
                S = ap.pop("_state", None)
                if S is None or not ap.get("retention_plausible"):
                    continue
                n_grasps += 1
                r = com - S["p"]
                tq = float(abs(np.cross(r, [0.0, 0.0, -mass * 9.81]) @ Rg[:, 0]))
                for psi in cfg["yaw_deg"]:
                    for dx in cfg["dx_m"]:
                        for th in cfg["theta_deg"]:
                            for phi in cfg["phi_deg"]:
                                n_paths += 1
                                segs = P4W.Pitch.pitch_segs(self, S, psi, dx, th, "pitch_while_withdraw", phi)[0]
                                self.dd.qpos[:] = S["q"]
                                try:
                                    st = self.run(segs, S["p"], S["R"], rel=S["rel"], st=dict(S["st"], min_cup_clear_m=9.0, cup_pair=None))
                                except D.Fail as f:
                                    k = f"{f.seg}:{f.reason}"
                                    rej[k] = rej.get(k, 0) + 1
                                    continue
                                e = P3W.Coupled.end(self)
                                if not (e["cup_clear_of_lip"] and e["cup_above_counter_and_drawer"] and e["cup_contact"] is None):
                                    rej["end_state"] = rej.get("end_state", 0) + 1
                                    continue
                                if st["min_cup_clear_m"] < MON + cfg["cup_margin_m"] or st["min_arm_clear_m"] < ARM + cfg["arm_margin_m"] or st["min_joint_margin_rad"] < cfg["plan_joint_margin_rad"]:
                                    rej["below_required_margin"] = rej.get("below_required_margin", 0) + 1
                                    near.append([round(min(st["min_cup_clear_m"] - MON, st["min_arm_clear_m"] - ARM), 4), round(st["min_cup_clear_m"], 4), st["cup_pair"][1][-22:], round(st["min_arm_clear_m"], 4), st["arm_pair"][1][-22:],
                                                 rec["cand"], rec["roll"], psi, dx, th, phi])
                                    continue
                                sag = None
                                if cfg["sag_rad"]:
                                    # robustness: the same path with the cup rotated in the pinch (about the closing axis, centre of mass down) by sag_rad
                                    cl = S["R"].T @ r
                                    Rs = max((P4W.rx(np.degrees(sg * cfg["sag_rad"])) for sg in (1, -1)), key=lambda Rx_: -(S["R"] @ (Rx_ @ cl))[2])
                                    rel2 = (Rs @ S["rel"][0], Rs @ S["rel"][1])
                                    self.dd.qpos[:] = S["q"]
                                    try:
                                        self.run(segs[:1], S["p"], S["R"], rel=S["rel"], st=dict(S["st"], min_cup_clear_m=9.0, cup_pair=None))
                                        s2 = self.run(segs[1:], segs[0][1], segs[0][2], rel=rel2, st={"min_arm_clear_m": 9.0, "arm_pair": None, "min_cup_clear_m": 9.0, "cup_pair": None, "min_joint_margin_rad": 9.0, "substeps": 0})
                                        sag = s2["min_cup_clear_m"]
                                    except D.Fail as f:
                                        rej["sagged_cup:" + f.reason] = rej.get("sagged_cup:" + f.reason, 0) + 1
                                        continue
                                    if sag < MON + cfg["sag_margin_m"]:
                                        rej["sagged_cup_below_monitor"] = rej.get("sagged_cup_below_monitor", 0) + 1
                                        near.append([round(sag - MON, 4), round(sag, 4), s2["cup_pair"][1][-22:], round(st["min_cup_clear_m"], 4), "nominal", rec["cand"], rec["roll"], psi, dx, th, phi])
                                        continue
                                ok.append({"sagged_cup_clear_m": sag, "grasp": {k: rec[k] for k in ("cand", "tilt_deg", "azimuth_deg", "roll")} | {"family": fam}, "path": {"yaw_deg": psi, "dx_m": dx, "theta_deg": th, "sequencing": "pitch_while_withdraw", "phi_deg": phi},
                                           "recorded": {k: st[k] for k in ("min_arm_clear_m", "min_cup_clear_m", "min_joint_margin_rad")}, "pinch_torque_mNm": tq * 1e3, "com_lever_m": float(np.linalg.norm(r)),
                                           "margin_m": min(st["min_cup_clear_m"] - MON, st["min_arm_clear_m"] - ARM, 9.0 if sag is None else sag - MON), "_S": S, "_segs": segs})
        if cfg["rank"] == "margin":
            key = lambda c: (-round(c["margin_m"], 3), c["pinch_torque_mNm"], -c["recorded"]["min_joint_margin_rad"])
        else:   # "torque": lowest gravity torque on the pinch first, then margin
            key = lambda c: (round(c["pinch_torque_mNm"], 0), -round(c["margin_m"], 3), -c["recorded"]["min_joint_margin_rad"])
        chosen, skipped, n_cont = None, [], 0
        for c in sorted(ok, key=key):
            ms = P3W.Coupled.measure(self, c["_S"], c["_segs"])
            if ms["max_joint_step_rad"] <= cfg["continuity_rad"]:
                c["max_joint_step_rad"] = ms["max_joint_step_rad"]
                if n_cont == cfg["plan_rank"]:
                    chosen = c
                    break
                n_cont += 1
                continue
            skipped.append([c["grasp"], c["path"], ms["max_joint_step_rad"]])
            if len(skipped) >= 30:
                break
        for c in ok:
            c.pop("_S", None)
            c.pop("_segs", None)
        return chosen, {"grasps": n_grasps, "paths": n_paths, "accepted_with_margin": len(ok), "rejections": dict(sorted(rej.items(), key=lambda kv: -kv[1])[:6]), "skipped_discontinuous": len(skipped), "best_below_margin": sorted(near, key=lambda x: -x[0])[:8],
                        "torque_range_mNm": [min((c["pinch_torque_mNm"] for c in ok), default=None), max((c["pinch_torque_mNm"] for c in ok), default=None)],
                        "margin_range_m": [min((c["margin_m"] for c in ok), default=None), max((c["margin_m"] for c in ok), default=None)]}

    def comp(self, p_t, R_t):
        """Cup-frame correction: the hand target that puts the CUP where the plan wants it, given the cup's measured pose in the hand
        (it creeps in the pinch). Bounded; the slip monitor (0.01 m / 0.15 rad) is unchanged and still stops a real slip."""
        if not self.cfg.get("compensate") or self.rel0 is None:
            return p_t, R_t
        d, b = self.x, self.obj_bid["obj"]
        e, Re = self.eef(d), self.eef_R(d)
        rp, rR = Re.T @ (d.xpos[b] - e), Re.T @ d.xmat[b].reshape(3, 3)
        R_h = R_t @ self.rel0[1] @ rR.T
        p_h = p_t + R_t @ self.rel0[0] - R_h @ rp
        da, dp = G.axis_angle(R_h @ R_t.T), p_h - p_t
        k = min(1.0, self.cfg["comp_max_rad"] / max(np.linalg.norm(da), 1e-9), self.cfg["comp_max_m"] / max(np.linalg.norm(dp), 1e-9))
        if k < 1.0:
            from scipy.spatial.transform import Rotation
            R_h, p_h = Rotation.from_rotvec(k * da).as_matrix() @ R_t, p_t + k * dp
        return p_h, R_h

    def hold(self, phase, p, R, grip, n):
        if not self.cfg.get("compensate") or self.rel0 is None or not phase.startswith("cp_"):
            return super().hold(phase, p, R, grip, n)
        d = self.x
        for _ in range(n):
            pc, Rc = self.comp(p, R)
            dv = 0.8 * (pc - self.eef(d))
            if np.linalg.norm(dv) > E1["near_max_step_m"]:
                dv = dv / np.linalg.norm(dv) * E1["near_max_step_m"]
            self.step(dv, np.clip(0.5 * G.axis_angle(Rc @ self.eef_R(d).T), -E1["near_max_rot_rad"], E1["near_max_rot_rad"]), grip, phase, pc, Rc, (pc, pc), Rc)
        self.phases.append({"phase": phase, "steps": n, "converged": True})

    def track(self, name, p, R, grip):
        """Path-parameterised tracking for carried segments that translate AND rotate: the commanded orientation is a function of
        the hand's measured progress along the straight segment, so rotation cannot run ahead of or behind translation.
        Same command caps, convergence test, budgets and monitors as the F042 near tracker."""
        d = self.x
        p0, R0 = self.eef(d), self.eef_R(d)
        seg = p - p0
        L = float(np.linalg.norm(seg))
        theta = G.axis_angle(R @ R0.T)                       # total rotation vector (world frame)
        ang = float(np.linalg.norm(theta))
        if not getattr(self, "sync", False) or name not in ("reorient", "withdraw_lift", "level") or (L < 0.02 and ang < 0.05):
            return super().track(name, p, R, grip)
        from scipy.spatial.transform import Rotation, Slerp
        sl = Slerp([0.0, 1.0], Rotation.from_matrix(np.stack([R0, R])))
        if L < 0.02:
            return self.track_rotation(name, p, R, grip, p0, R0, sl, theta, ang)
        u = seg / L
        lead = self.cfg["lead_m"] / L
        hist = []
        for n in range(E1["budget"][name]):
            e, Re = self.eef(d), self.eef_R(d)
            s_now = float(np.clip((e - p0) @ u / L, 0.0, 1.0))
            s_t = min(1.0, s_now + lead)
            p_t, R_t = self.comp(p0 + s_t * seg, sl(s_t).as_matrix())
            _, R_s = self.comp(p0 + s_now * seg, sl(s_now).as_matrix())
            pc, Rc = self.comp(p, R)
            err, rerr = pc - e, G.axis_angle(Rc @ Re.T)
            if s_t >= 1.0 and np.linalg.norm(err) < G.SERVO_TOL and np.linalg.norm(rerr) < G.ROT_TOL:
                self.phases.append({"phase": name, "steps": n, "converged": True})
                return
            dv = 0.8 * (p_t - e)
            cap_t = min(E1["near_max_step_m"], 0.7 * E1["near_max_rot_rad"] * L / max(ang, 1e-9))   # never ask rotation for more than its cap
            if np.linalg.norm(dv) > cap_t:
                dv = dv / np.linalg.norm(dv) * cap_t
            ff = theta * max(0.0, float(dv @ u)) / L         # rotation that belongs to the commanded translation step
            fb = 0.5 * G.axis_angle((R_s if s_t < 1.0 else Rc) @ Re.T)
            dr = ff + fb
            if np.linalg.norm(dr) > E1["near_max_rot_rad"]:
                dr = dr / np.linalg.norm(dr) * E1["near_max_rot_rad"]
            self.step(dv, dr, grip, name, p_t, R_t, (p0, p), R_s if s_t < 1.0 else Rc)
            hist.append(float(np.linalg.norm(p - self.eef(d))) + 0.1 * float(np.linalg.norm(G.axis_angle(R @ self.eef_R(d).T))))
            w = E1["stall_window_steps"]
            if len(hist) > w and hist[-1 - w] - hist[-1] < E1["stall_progress_m"] and hist[-1] > G.SERVO_TOL:
                raise M.Stop(f"stall: < {E1['stall_progress_m']} m progress in {w} steps")
        self.phases.append({"phase": name, "steps": E1["budget"][name], "converged": False})
        raise M.Stop(f"{name} did not converge in {E1['budget'][name]} steps")

    def track_rotation(self, name, p, R, grip, p0, R0, sl, theta, ang):
        """Rotation in place (yaw at the lift-off height, levelling at the top): the commanded orientation leads the measured
        rotation progress by a fixed small angle, so the orientation error stays well inside the tracking monitor."""
        d, axis, lead = self.x, theta / ang, self.cfg["lead_rad"] / ang
        hist = []
        for n in range(E1["budget"][name]):
            e, Re = self.eef(d), self.eef_R(d)
            s_now = float(np.clip(G.axis_angle(Re @ R0.T) @ axis / ang, 0.0, 1.0))
            s_t = min(1.0, s_now + lead)
            pc, R_t = self.comp(p, sl(s_t).as_matrix())
            _, Rc = self.comp(p, R)
            err, rerr = pc - e, G.axis_angle(Rc @ Re.T)
            if s_t >= 1.0 and np.linalg.norm(err) < G.SERVO_TOL and np.linalg.norm(rerr) < G.ROT_TOL:
                self.phases.append({"phase": name, "steps": n, "converged": True})
                return
            dv = 0.8 * err
            if np.linalg.norm(dv) > E1["near_max_step_m"]:
                dv = dv / np.linalg.norm(dv) * E1["near_max_step_m"]
            dr = 0.6 * G.axis_angle(R_t @ Re.T)
            if np.linalg.norm(dr) > E1["near_max_rot_rad"]:
                dr = dr / np.linalg.norm(dr) * E1["near_max_rot_rad"]
            self.step(dv, dr, grip, name, pc, R_t, (p0, pc), R_t)
            hist.append(float(np.linalg.norm(G.axis_angle(R @ self.eef_R(d).T))))
            w = E1["stall_window_steps"]
            if len(hist) > w and hist[-1 - w] - hist[-1] < 0.002 and hist[-1] > G.ROT_TOL:
                raise M.Stop(f"stall: rotation not progressing in {w} steps")
        self.phases.append({"phase": name, "steps": E1["budget"][name], "converged": False})
        raise M.Stop(f"{name} did not converge in {E1['budget'][name]} steps")

    def auto(self, cfg):
        t0 = time.time()
        cfg = {**DEFAULT, **cfg}
        self.prep()
        h = self.lift_height(cfg)
        P4W.P4["lift_off_m"], P5["lift_off_m"] = h, h
        P6["gate_m"] = MON + cfg["gate_margin_m"]
        if cfg["carried_cap_m"]:
            E1["near_max_step_m"] = cfg["carried_cap_m"]
        self.cfg = cfg
        chosen, info = self.plan_search(cfg)
        self.sync, self.cfg = bool(cfg["sync_rotation"]), cfg
        res = {"seed": self.seed, "config": cfg, "lift_off_m": h, "lift_scan": self._scan, "cup_top_z": self.tg["top_z"], "lip_underside_z": self.op["counter_lip_underside_z"], "search": info, "chosen": chosen,
               "model": self.geo["object"]["model"], "cup": {k: self.tg[k] for k in ("length_m", "height_m", "mass_kg")}}
        if chosen is None:
            res["outcome"] = "no_plan"
            res["wall_s"] = round(time.time() - t0, 1)
            return res, None
        c = {"id": f"auto_{self.seed}", "seed": self.seed, "role": "dev", "kind": "pitch", "grasp": chosen["grasp"], "path": chosen["path"], "recorded": chosen["recorded"]}
        t, tr = self.trial6(c, "B", [])
        res.update({"trial": t, "outcome": t["outcome"], "wall_s": round(time.time() - t0, 1)})
        return res, tr


def main():
    proto = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    g = None
    for line in sys.stdin:
        req = json.loads(line)
        try:
            if req["op"] == "init":
                g, res = Auto(req["seed"], "measuring_cup"), None
            elif req["op"] == "auto":
                res, tr = g.auto(req.get("config", {}))
                if tr is not None and req.get("trace_path"):
                    Path(req["trace_path"]).write_text(json.dumps(tr, default=float))
            elif req["op"] == "close":
                proto.write(json.dumps({"ok": True, "result": None}) + "\n")
                break
            else:
                raise ValueError(req["op"])
            proto.write(json.dumps({"ok": True, "result": res}, default=float) + "\n")
        except Exception:
            proto.write(json.dumps({"ok": False, "error": traceback.format_exc()}) + "\n")
    if g is not None:
        g.env.close()


if __name__ == "__main__":
    main()
