#!/usr/bin/env python3
"""F025 deterministic vs learned-residual extraction after a common deterministic prefix (simulator environment's Python).

Per scene, in one process:
  1. restore the F017 checkpoint (frozen planner from reset, stopped before the checkpoint step; fingerprint == F017)
  2. PREFIX = F022 scripted lift-off -> 9-step stationary hold at the pose captured at the withdraw event -> one 10-step
     chunk with the training-derived constant withdrawal-onset target (F024). Run once in scratch from the restored
     checkpoint (every step checked by the frozen monitor), restore, run again: per-step fingerprints must be identical.
     Any monitor stop, pad loss or lift-off abort excludes the scene (no continuation is forced).
  3. snapshot after the prefix; for each variant restore that snapshot (fingerprint checked) and continue:
       A  deterministic: training-derived mean target per 10-step progress bin of withdraw_move / stabilize (hold when a bin
          has too few training episodes)
       B  learned: F024 residual model C (seed 0) composed with the phase constant
     Both: phase withdraw_move -> stabilize when the end-effector rise since begin_lift >= 204 mm (F020 causal rule), a new
     target every 10 steps, the F018 gain-4 tracker, gripper closed, frozen monitor and extraction evaluator, no retries.
The drawer axis (privileged) is used only to score outward motion. Ops: init {seed}; extract {config}; close."""
import importlib.util
import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


F22W = _load("v2_f022_worker")
F18W, F17, R, C, DS, G, P19, P20 = F22W.F18W, F22W.F17, F22W.R, F22W.C, F22W.DS, F22W.G, F22W.P19, F22W.P20
F24 = _load("v2_f024_residual")
H, SCALE, REST_ACTION, Rz = F22W.H, F22W.SCALE, F22W.REST_ACTION, F22W.Rz
LIFT_TARGET_M, LIFT_RATE_M, TRACK_ABORT_M, LIFT_MAX_STEPS = F22W.LIFT_TARGET_M, F22W.LIFT_RATE_M, F22W.TRACK_ABORT_M, F22W.LIFT_MAX_STEPS
HOLD_STEPS = F24.HOLD_STEPS


class Extract(C.Collect):
    def extract(self, cfg):
        env, d = self.env, self.d
        assert int(env.timestep) == 0
        if DS.split_of(self.seed) != "val":
            raise ValueError("F025 uses the preregistered validation scenes only")
        out = ROOT / cfg["out_dir"]
        meta, S = DS.load_episode(ROOT / cfg["expert_dir"])
        tg = F17.checkpoint_step(meta, S)
        z = np.load(ROOT / cfg["model"])
        M = {k: (z[k].astype(np.float64) if z[k].dtype.kind == "f" else z[k]) for k in z.files}
        sched = json.loads((ROOT / cfg["schedule"]).read_text())
        cons = {4: np.array(sched["constants"]["withdraw_move"]), 5: np.array(sched["constants"]["stabilize"])}
        table = {4: sched["withdraw_move_bins"], 5: sched["stabilize_bins"]}
        u = np.array(cfg["drawer_outward_world"], float)
        K, max_steps = float(cfg["gain"]), int(cfg.get("max_steps", 750))

        # ---- monitor context (as F017-F022)
        keep = dict(self.__dict__)
        self.prep()
        b = self.obj_bid["obj"]
        mine = {k: v for k, v in self.__dict__.items() if k not in keep or keep[k] is not v}
        mine.update({"x": d, "dry": False, "t": 0, "trace": [], "rel0": None, "cup0": d.xpos[b].copy(), "cup_low0": float(self.verts(d)[:, 2].min()), "base0": d.xpos[self.base_bid].copy()})
        for k in list(self.__dict__):
            if k not in keep:
                del self.__dict__[k]
            else:
                self.__dict__[k] = keep[k]
        swap = sorted(set(mine) | set(F17.MONITOR_ATTRS))
        MISSING = object()

        def observe(grip):
            saved = {k: self.__dict__.get(k, MISSING) for k in swap}
            self.__dict__.update({k: mine[k] for k in swap if k in mine})
            try:
                return self.observe("policy", self.eef(d), self.eef_R(d), (self.eef(d), self.eef(d)), self.eef_R(d), np.zeros(3), np.zeros(3), grip)
            finally:
                for k, v in saved.items():
                    if v is MISSING:
                        self.__dict__.pop(k, None)
                    else:
                        self.__dict__[k] = v

        st = {"mon": DS.RolloutMonitor(R.LIMITS), "ev": DS.ExtractionEvaluator(mine["cup_low0"])}
        start_violation, _ = st["mon"].update(observe(-1.0), -1.0)
        st["mon"] = DS.RolloutMonitor(R.LIMITS)
        real_step = env.step
        yaw_of = lambda: float(np.arctan2(d.xmat[self.base_bid][3], d.xmat[self.base_bid][0]))
        poses = {"p": [self.eef(d).copy()], "R": [self.eef_R(d).copy()], "yaw": [yaw_of()], "a": []}
        log = C.StepLog(self)

        def mstate():
            return {"mon": st["mon"], "ev": st["ev"], "rel0": mine["rel0"], "t": mine["t"], "trace": list(mine["trace"]), "poses": {k: list(v) for k, v in poses.items()}, "log_n": len(log.rows)}

        def mload(s):
            mine["rel0"], mine["t"] = s["rel0"], s["t"]
            mine["trace"][:] = s["trace"]
            for k in poses:
                poses[k][:] = s["poses"][k]
            del log.rows[s["log_n"]:]
            st["mon"], st["ev"] = s["mon"], s["ev"]

        def step(a):
            log.before(np.asarray(a, float))
            real_step(a)
            mine["t"] = int(env.timestep)
            r = observe(float(a[6]))
            mine["trace"].append(r)
            why, set_ref = st["mon"].update(r, float(a[6]))
            if set_ref:
                Re = self.eef_R(d)
                mine["rel0"] = (Re.T @ (d.xpos[b] - self.eef(d)), Re.T @ d.xmat[b].reshape(3, 3))
            poses["p"].append(self.eef(d).copy())
            poses["R"].append(self.eef_R(d).copy())
            poses["yaw"].append(yaw_of())
            poses["a"].append(np.asarray(a, float).copy())
            return why, st["ev"].update(r), r

        # ---- 1. checkpoint restoration
        def planner_step(a):
            if int(env.timestep) == tg:
                raise F17.AtCheckpoint()
            why, done, _ = step(a)
            if why or done:
                raise RuntimeError(f"monitor event in the expert prefix: {why or 'success'}")
        orig_rr = self._retreat_reg

        def retreat_reg(c):
            rt, tr_r = orig_rr(c)
            rt, _ = DS.retreat_passthrough(rt)
            return rt, tr_r
        env.step, self._retreat_reg = planner_step, retreat_reg
        try:
            self.reg_task({**F17.PLANNER_CFG, "grasp_dir": str((out / "planner_grasps").relative_to(ROOT))})
            raise RuntimeError("planner finished before the checkpoint")
        except F17.AtCheckpoint:
            pass
        finally:
            env.__dict__.pop("step", None)
            self.__dict__.pop("_retreat_reg", None)
        ref = dict(np.load(ROOT / cfg["f017_planner_dir"] / "planner_continuation.npz"))
        fpC = F17.fingerprint(env, d)
        res = {"seed": self.seed, "checkpoint": {"step": tg, "fingerprint_equals_f017": fpC == str(ref["checkpoint_fingerprint"]), "monitor_grasped": st["mon"].grasped, "start_violation": start_violation}}
        if not (res["checkpoint"]["fingerprint_equals_f017"] and st["mon"].grasped and not start_violation):
            res["prefix"] = {"certified": False, "stage": "checkpoint", "reason": "checkpoint not verified"}
            (out / "result.json").write_text(json.dumps(res, indent=1, default=float))
            return res
        snapC = F18W.Snapshot(self, mstate())
        p_bl = self.eef(d).copy()

        def row_of(stage, r):
            pe = self.eef(d)
            return {"t": int(env.timestep), "stage": stage, "eef": pe.tolist(), "rise_mm": float((pe[2] - p_bl[2]) * 1000), "cup_rise_mm": float((r["cup_low_z"] - mine["cup_low0"]) * 1000),
                    "arm_clear_mm": r["arm_clear_m"] * 1000, "cup_clear_mm": r["cup_clear_m"] * 1000,
                    "margin_mm": 1000 * min(r["arm_clear_m"] - R.LIMITS["arm_clear_m"], (r["cup_clear_m"] - R.LIMITS["cup_clear_m"]) if st["mon"].carried else 9.0),
                    "pads": len(r["pads"]), "cup_contacts": len(r["cup_contacts"]), "robot_fixture_contacts": len(r["robot_fixture_contacts"]),
                    "speed_mm_s": float(np.linalg.norm(np.array(poses["p"][-1]) - np.array(poses["p"][-2])) * 20000)}

        def track_to(Dp, DR, Rb, stage, rows, on_step=None):
            """One tracker step toward a desired world pose. Returns (stop reason or None, success)."""
            p, Rn = self.eef(d), Rotation.from_matrix(self.eef_R(d))
            a = np.concatenate([np.clip(K * np.r_[Rb.T @ (Dp - p), Rb.T @ (DR * Rn.inv()).as_rotvec()] / SCALE, -1, 1), [1.0], REST_ACTION])
            why, done, r = step(a)
            rows.append(row_of(stage, r))
            if on_step:
                on_step()
            return why, done

        def chunk(A, stage, rows, on_step=None, allow_success=True):
            """Track the relative 10-step target A (base frame, representation A) by straight-line / slerp interpolation."""
            p0, R0 = self.eef(d).copy(), Rotation.from_matrix(self.eef_R(d))
            Rb = Rz(yaw_of())
            p_end = p0 + Rb @ A[:3]
            rv = (Rotation.from_matrix(Rb @ Rotation.from_rotvec(A[3:]).as_matrix() @ Rb.T)).as_rotvec()
            for k in range(1, H + 1):
                why, done = track_to(p0 + (k / H) * (p_end - p0), Rotation.from_rotvec((k / H) * rv) * R0, Rb, stage, rows, on_step)
                if why:
                    return {"reason": why, "step": int(env.timestep), "stage": stage}, False
                if rows[-1]["pads"] < 2:
                    return {"reason": "pad contact lost", "step": int(env.timestep), "stage": stage}, False
                if done and allow_success:
                    return None, True
                if int(env.timestep) >= max_steps:
                    break
            return None, False

        # ---- 2. common deterministic prefix
        def prefix():
            rows, fps = [], []
            fp = lambda: fps.append(F17.fingerprint(env, d))
            # lift-off (F022)
            p0, R0 = self.eef(d).copy(), Rotation.from_matrix(self.eef_R(d))
            Rb = Rz(yaw_of())
            ok = None
            for k in range(LIFT_MAX_STEPS):
                rise_des = min((k + 1) * LIFT_RATE_M, LIFT_TARGET_M)
                Dp = np.array([p0[0], p0[1], p0[2] + rise_des])
                why, _ = track_to(Dp, R0, Rb, "lift_off", rows, fp)
                rw = rows[-1]
                track = float(np.linalg.norm(self.eef(d) - Dp))
                if why:
                    return {"certified": False, "stage": "lift_off", "reason": f"monitor stop: {why}"}, rows, fps
                if rw["pads"] < 2:
                    return {"certified": False, "stage": "lift_off", "reason": "pad contact lost"}, rows, fps
                if track > TRACK_ABORT_M:
                    return {"certified": False, "stage": "lift_off", "reason": f"tracking error {track * 1000:.2f} mm"}, rows, fps
                if rw["rise_mm"] >= P20.LIFT_RISE_M * 1000 and rw["speed_mm_s"] < P20.SETTLE_SPEED_MPS * 1000 and rise_des >= LIFT_TARGET_M:
                    ok = True
                    break
            if not ok:
                return {"certified": False, "stage": "lift_off", "reason": f"no withdraw event within {LIFT_MAX_STEPS} steps"}, rows, fps
            n_lift = len(rows)
            # 9-step stationary hold at the captured pose
            ph, Rh = self.eef(d).copy(), Rotation.from_matrix(self.eef_R(d))
            for _ in range(HOLD_STEPS):
                why, _ = track_to(ph, Rh, Rb, "hold", rows, fp)
                if why or rows[-1]["pads"] < 2:
                    return {"certified": False, "stage": "hold", "reason": f"monitor stop: {why}" if why else "pad contact lost"}, rows, fps
            hold_drift = float(np.linalg.norm(self.eef(d) - ph) * 1000)
            t_bw = int(env.timestep)
            # constant withdrawal-onset chunk
            stop, _ = chunk(cons[4], "onset", rows, fp, allow_success=False)
            if stop:
                return {"certified": False, "stage": "onset", "reason": stop["reason"]}, rows, fps
            seg = lambda s_: [x for x in rows if x["stage"] == s_]
            mm = lambda s_, k_: min(x[k_] for x in seg(s_))
            on = seg("onset")
            dxy = np.array(on[-1]["eef"]) - np.array(seg("hold")[-1]["eef"])
            return {"certified": True, "lift_off_steps": n_lift, "begin_withdraw_step": t_bw, "hold_drift_mm": hold_drift, "hold_max_speed_mm_s": max(x["speed_mm_s"] for x in seg("hold")),
                    "onset_outward_mm": float(dxy[:2] @ u[:2] * 1000), "onset_vertical_mm": float(dxy[2] * 1000),
                    "min_arm_clear_mm": {s_: mm(s_, "arm_clear_mm") for s_ in ("lift_off", "hold", "onset")}, "min_cup_clear_mm": {"hold": mm("hold", "cup_clear_mm"), "onset": mm("onset", "cup_clear_mm")},
                    "min_margin_mm": {s_: mm(s_, "margin_mm") for s_ in ("lift_off", "hold", "onset")}, "min_pads": min(x["pads"] for x in rows), "robot_fixture_contact_steps": sum(x["robot_fixture_contacts"] > 0 for x in rows),
                    "max_slip_mm": 1000 * st["mon"].diag["max_grasp_drift_m"], "max_slip_rad": st["mon"].diag["max_grasp_drift_rad"], "carried": st["mon"].carried}, rows, fps

        mload(snapC.restore(self))
        r1 = F17.fingerprint(env, d) == fpC
        pre, pre_rows, pre_fps = prefix()
        mload(snapC.restore(self))
        r2 = F17.fingerprint(env, d) == fpC
        exe, exe_rows, exe_fps = prefix()
        identical = bool(r1 and r2 and pre_fps == exe_fps)
        res["prefix"] = {"scratch": pre, "executed": exe, "restore_fingerprint_equal": bool(r1 and r2), "execution_identical_to_scratch": identical,
                         "certified": bool(pre["certified"] and exe["certified"] and identical), "stage": None if pre["certified"] else pre["stage"]}
        np.savez(out / "prefix.npz", eef=np.array([x["eef"] for x in exe_rows]), margin=np.array([x["margin_mm"] for x in exe_rows]), arm=np.array([x["arm_clear_mm"] for x in exe_rows]),
                 cup=np.array([x["cup_clear_mm"] for x in exe_rows]), pads=np.array([x["pads"] for x in exe_rows]), stage=np.array([x["stage"] for x in exe_rows]))
        if not res["prefix"]["certified"]:
            (out / "result.json").write_text(json.dumps(res, indent=1, default=float))
            return res
        t_bw = exe["begin_withdraw_step"]
        p_bw = np.array(poses["p"][t_bw])
        snapH = F18W.Snapshot(self, mstate())
        fpH = F17.fingerprint(env, d)
        base_pose0 = S["obs.base_pose"][0].astype(np.float64)

        # ---- 3. continuation variants
        def variant(name):
            mload(snapH.restore(self))
            same = F17.fingerprint(env, d) == fpH
            ph = {"phase": 4, "tau": int(env.timestep) - t_bw, "switch_step": None}
            rows, chunks, stop, success = [], [], None, False

            def on_step():
                if ph["phase"] == 4 and self.eef(d)[2] - p_bl[2] >= P20.STABILIZE_RISE_M:
                    ph["phase"], ph["tau"], ph["switch_step"] = 5, 0, int(env.timestep)
                else:
                    ph["tau"] += 1

            while stop is None and not success and int(env.timestep) < max_steps:
                k, tau = ph["phase"], ph["tau"]
                if name == "A":
                    bins = table[k]
                    i = tau // H
                    A = np.array(bins[i]["target"]) if i < len(bins) and bins[i]["use"] else np.zeros(6)
                else:
                    log.before(np.zeros(12))
                    row = log.rows.pop()
                    x = DS.base_frame_state(row["obs.joint_pos"], row["obs.joint_vel"], row["obs.eef_pos"], row["obs.eef_quat"], row["obs.gripper_qpos"], row["obs.base_pose"], base_pose0).astype(np.float32)
                    Pp, PRm, Py = np.array(poses["p"]), np.array(poses["R"]), np.array(poses["yaw"])
                    hist = G.rel(Pp, PRm, Py, len(Pp) - 1 - H, H)
                    inp = np.concatenate([x, hist, np.eye(len(F24.PHASES))[k], [min(tau, 300) / P20.PROGRESS_SCALE]]).astype(np.float32)
                    A = F24.compose(cons[k][None, :3], cons[k][None, 3:], P19.forward(M, inp[None]))[0]
                chunks.append({"t": int(env.timestep), "phase": F24.PHASES[k], "tau": tau, "target": A.tolist()})
                stop, success = chunk(A, F24.PHASES[k], rows, on_step)
            lastr = mine["trace"][-1]
            eefs = np.array([x["eef"] for x in rows]) if rows else np.zeros((0, 3))
            disp = (eefs[-1] - p_bw) if len(eefs) else np.zeros(3)
            dout = float(disp[:2] @ u[:2])
            hor = float(np.linalg.norm(disp[:2]))
            first20 = [x for x in exe_rows if x["stage"] == "onset"] + rows[:max(0, 20 - H)]
            return {"starts_from_identical_state": bool(same), "extraction_success": bool(success), "success_step": st["ev"].success_step, "ended_by": "success" if success else "monitor_stop" if stop else "step_limit", "stop": stop,
                    "stop_within_20_steps_of_begin_withdraw": bool(stop and stop["step"] - t_bw <= 20), "steps_after_prefix": len(rows), "steps_from_checkpoint": int(env.timestep) - tg,
                    "stabilize_entered_step": ph["switch_step"], "final_phase": F24.PHASES[ph["phase"]], "final_rise_mm": rows[-1]["rise_mm"] if rows else None, "cup_rise_max_mm": max((x["cup_rise_mm"] for x in rows), default=None),
                    "cup_rise_final_mm": rows[-1]["cup_rise_mm"] if rows else None, "withdrawal_from_begin_withdraw": {"outward_mm": dout * 1000, "horizontal_mm": hor * 1000, "direction_error_deg": float(np.degrees(np.arccos(np.clip(dout / max(hor, 1e-9), -1, 1)))),
                                                                                                                          "vertical_mm": float(disp[2] * 1000)},
                    "min_margin_mm": min((x["margin_mm"] for x in rows), default=None), "min_margin_mm_first_20_steps_after_begin_withdraw": min(x["margin_mm"] for x in first20),
                    "min_arm_clear_mm": min((x["arm_clear_mm"] for x in rows), default=None), "min_cup_clear_mm_while_carried": (1000 * st["mon"].diag["min_carried_cup_clear_m"]) if st["mon"].diag["min_carried_cup_clear_m"] is not None else None,
                    "pad_loss_steps": int(sum(x["pads"] < 2 for x in rows)), "robot_fixture_contact_steps": int(sum(x["robot_fixture_contacts"] > 0 for x in rows)),
                    "max_slip_mm": 1000 * st["mon"].diag["max_grasp_drift_m"], "max_slip_rad": st["mon"].diag["max_grasp_drift_rad"], "final_criteria": st["ev"].criteria(lastr),
                    "gripper_open_commands": int(sum(a_[6] < 0 for a_ in poses["a"][tg:])), "chunks": chunks}, eefs, np.array([x["margin_mm"] for x in rows])

        tr = {}
        for name in ("A", "B"):
            res[name], eefs, margins = variant(name)
            tr[name] = eefs
            np.savez(out / f"variant_{name}.npz", eef=eefs, margin=margins)
        n = min(len(tr["A"]), len(tr["B"]))
        res["A_vs_B"] = {"common_steps": n, "eef_difference_mm_mean": float(np.linalg.norm(tr["A"][:n] - tr["B"][:n], axis=1).mean() * 1000) if n else None,
                         "eef_difference_mm_max": float(np.linalg.norm(tr["A"][:n] - tr["B"][:n], axis=1).max() * 1000) if n else None}
        (out / "result.json").write_text(json.dumps(res, indent=1, default=float))
        return res


def main():
    proto = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    g = None
    for line in sys.stdin:
        req = json.loads(line)
        try:
            res = None
            if req["op"] == "init":
                g = Extract(req["seed"], "measuring_cup")
            elif req["op"] == "close":
                proto.write(json.dumps({"ok": True, "result": None}) + "\n")
                break
            elif req["op"] == "extract":
                res = g.extract(req.get("config", {}))
            else:
                raise ValueError(req["op"])
            proto.write(json.dumps({"ok": True, "result": res}, default=float) + "\n")
        except Exception:
            proto.write(json.dumps({"ok": False, "error": traceback.format_exc()}) + "\n")
    if g is not None:
        g.env.close()


if __name__ == "__main__":
    main()
