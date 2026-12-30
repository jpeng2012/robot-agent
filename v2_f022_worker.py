#!/usr/bin/env python3
"""F022 deterministic lift-off and learned-withdraw handoff (simulator environment's Python).

Per scene, in one process:
  1. restore the F017 checkpoint (frozen planner from reset, stopped before the checkpoint step; fingerprint == F017)
  2. snapshot; restore; PREFLIGHT the scripted lift-off in scratch; restore again (fingerprint re-checked each time)
  3. EXECUTE the same lift-off; every per-step fingerprint must equal the preflight's (the certified path is the executed path)
  4. at the causal withdraw event: build the F021-C input from the actual state and causal history, predict the first
     10-step target (not executed), sweep the progress input with state/history held, execute the first target in
     scratch from a snapshot to check feasibility, restore
  5. only with cfg["rollout"]: the learned withdrawal in closed loop (F019 execution protocol, causal phase machine)

Scripted lift-off: desired pose on the vertical line from the checkpoint pose, advancing LIFT_RATE_M per step up to
LIFT_TARGET_M of rise, orientation held; the F018 gain-4 tracker with unchanged scaling and caps; gripper closed. It then
holds the top pose until the end-effector speed is below the F020 settle criterion (5 mm/s) with rise >= 20 mm (the
causal withdraw event). Abort (hold, no handoff) on: a frozen-monitor stop, fewer than two pads on the cup, tracking error
above TRACK_ABORT_M, or no withdraw event within LIFT_MAX_STEPS. Every step logs arm clearance, cup clearance, contacts,
pads and the end-effector position.

Ops: init {seed}; handoff {config}; close."""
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


F18W = _load("v2_f018_worker")
F17, R, C, DS = F18W.F17, F18W.R, F18W.C, F18W.DS
G = _load("v2_f018_geometry")
P19 = _load("v2_f019_policy")
P20 = _load("v2_f020_phase")
H, SCALE, REST_ACTION, Rz = F18W.H, F18W.SCALE, F18W.REST_ACTION, F18W.Rz
LIFT_TARGET_M, LIFT_RATE_M, TRACK_ABORT_M, LIFT_MAX_STEPS = 0.0205, 0.001, 0.003, 80
TAU_SWEEP = (0, 5, 10, 15, 20, 30, 40, 60, 80, 100, 150)


class Handoff(C.Collect):
    def handoff(self, cfg):
        env, d = self.env, self.d
        assert int(env.timestep) == 0
        if DS.split_of(self.seed) != "val":
            raise ValueError("F022 uses the preregistered validation scenes only")
        out = ROOT / cfg["out_dir"]
        meta, S = DS.load_episode(ROOT / cfg["expert_dir"])
        tg = F17.checkpoint_step(meta, S)
        z = np.load(ROOT / cfg["model"])
        M = {k: (z[k].astype(np.float64) if z[k].dtype.kind == "f" else z[k]) for k in z.files}
        K, max_steps = float(cfg["gain"]), int(cfg.get("max_steps", 750))

        # ---- monitor context (as F017-F019)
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
        close = int(np.argmax(np.array(poses["a"])[:, 6] > 0))
        res = {"seed": self.seed, "checkpoint": {"step": tg, "fingerprint_equals_f017": fpC == str(ref["checkpoint_fingerprint"]), "monitor_grasped": st["mon"].grasped, "start_violation": start_violation,
                                                  "close_command_step": close, "begin_lift_rule_holds": bool(tg - close == P20.CLOSE_HOLD_STEPS)}}
        if not (res["checkpoint"]["fingerprint_equals_f017"] and st["mon"].grasped and res["checkpoint"]["begin_lift_rule_holds"] and not start_violation):
            res["liftoff"] = {"certified": False, "reason": "checkpoint not verified"}
            (out / "result.json").write_text(json.dumps(res, indent=1, default=float))
            return res
        snapC = F18W.Snapshot(self, mstate())
        p_bl = self.eef(d).copy()

        # ---- 2/3. scripted lift-off: preflight (scratch), restore, execute
        def liftoff():
            p0, R0 = self.eef(d).copy(), Rotation.from_matrix(self.eef_R(d))
            Rb = Rz(yaw_of())
            rows, fps, outcome = [], [], None
            for k in range(LIFT_MAX_STEPS):
                z_des = p0[2] + min((k + 1) * LIFT_RATE_M, LIFT_TARGET_M)
                Dp = np.array([p0[0], p0[1], z_des])
                p, Rn = self.eef(d), Rotation.from_matrix(self.eef_R(d))
                dpos, drot = Rb.T @ (Dp - p), Rb.T @ (R0 * Rn.inv()).as_rotvec()
                a = np.concatenate([np.clip(K * np.r_[dpos, drot] / SCALE, -1, 1), [1.0], REST_ACTION])
                why, done, r = step(a)
                fps.append(F17.fingerprint(env, d))
                pe = self.eef(d)
                speed = float(np.linalg.norm(np.array(poses["p"][-1]) - np.array(poses["p"][-2])) * 20.0)
                rise = float(pe[2] - p_bl[2])
                track = float(np.linalg.norm(pe - np.array([p0[0], p0[1], p0[2] + min((k + 1) * LIFT_RATE_M, LIFT_TARGET_M)])))
                rows.append({"k": k, "t": int(env.timestep), "eef": pe.tolist(), "rise_mm": rise * 1000, "horizontal_mm": float(np.linalg.norm(pe[:2] - p0[:2]) * 1000), "speed_mm_s": speed * 1000,
                             "tracking_error_mm": track * 1000, "arm_clear_mm": r["arm_clear_m"] * 1000, "cup_clear_mm": r["cup_clear_m"] * 1000, "cup_contacts": len(r["cup_contacts"]), "pads": len(r["pads"]),
                             "robot_fixture_contacts": len(r["robot_fixture_contacts"]), "rotation_error_rad": float((Rotation.from_matrix(self.eef_R(d)) * R0.inv()).magnitude())})
                if why:
                    outcome = {"certified": False, "reason": f"monitor stop: {why}", "step": int(env.timestep)}
                elif len(r["pads"]) < 2:
                    outcome = {"certified": False, "reason": "pad contact lost", "step": int(env.timestep)}
                elif track > TRACK_ABORT_M:
                    outcome = {"certified": False, "reason": f"tracking error {track * 1000:.2f} mm", "step": int(env.timestep)}
                elif rise >= P20.LIFT_RISE_M and speed < P20.SETTLE_SPEED_MPS and (k + 1) * LIFT_RATE_M >= LIFT_TARGET_M:
                    outcome = {"certified": True, "reason": "withdraw event (rise >= 20 mm, speed < 5 mm/s)", "step": int(env.timestep)}
                if outcome:
                    break
            if outcome is None:
                outcome = {"certified": False, "reason": f"no withdraw event within {LIFT_MAX_STEPS} steps", "step": int(env.timestep)}
            outcome.update({"steps": len(rows), "final_rise_mm": rows[-1]["rise_mm"], "max_rise_mm": max(x["rise_mm"] for x in rows), "max_horizontal_mm": max(x["horizontal_mm"] for x in rows),
                            "max_tracking_error_mm": max(x["tracking_error_mm"] for x in rows), "min_arm_clear_mm": min(x["arm_clear_mm"] for x in rows),
                            "min_cup_clear_mm_off_support": min((x["cup_clear_mm"] for x in rows if x["cup_contacts"] == 0), default=None), "min_pads": min(x["pads"] for x in rows),
                            "robot_fixture_contact_steps": sum(x["robot_fixture_contacts"] > 0 for x in rows), "max_rotation_error_rad": max(x["rotation_error_rad"] for x in rows)})
            return outcome, rows, fps

        mload(snapC.restore(self))                                     # preflight and execution both start from the restored (F018-verified) state,
        restored_pre = F17.fingerprint(env, d) == fpC                  # so the certified path is reproduced exactly (live vs restored differ by < 1 um)
        pre, pre_rows, pre_fps = liftoff()
        mload(snapC.restore(self))
        restored = restored_pre and F17.fingerprint(env, d) == fpC
        exe, exe_rows, exe_fps = liftoff()
        identical = restored and exe_fps == pre_fps
        mism = [i for i in range(min(len(pre_fps), len(exe_fps))) if pre_fps[i] != exe_fps[i]]
        dev = [float(np.linalg.norm(np.array(a_["eef"]) - np.array(b_["eef"])) * 1000) for a_, b_ in zip(pre_rows, exe_rows)]
        res["liftoff_reproducibility"] = {"steps_preflight": len(pre_fps), "steps_executed": len(exe_fps), "first_mismatch_index": mism[0] if mism else None, "mismatched_steps": len(mism),
                                          "max_eef_difference_mm": max(dev) if dev else None, "eef_difference_mm_by_step": dev}
        res["liftoff"] = {"preflight": pre, "executed": exe, "restore_fingerprint_equal": restored, "execution_identical_to_preflight": identical,
                          "certified": bool(pre["certified"] and exe["certified"] and identical)}
        np.savez(out / "liftoff.npz", **{f"exe_{k}": np.array([r_[k] for r_ in exe_rows]) for k in exe_rows[0] if k != "eef"}, exe_eef=np.array([r_["eef"] for r_ in exe_rows]))
        if not res["liftoff"]["certified"]:
            (out / "result.json").write_text(json.dumps(res, indent=1, default=float))
            return res

        # ---- 4. handoff
        t_w = int(env.timestep)
        last = mine["trace"][-1]
        hand = {"step": t_w, "rise_mm": float((self.eef(d)[2] - p_bl[2]) * 1000), "pads": len(last["pads"]), "cup_contacts": len(last["cup_contacts"]), "monitor_grasped": st["mon"].grasped, "monitor_lifted": st["mon"].lifted,
                "speed_mm_s": exe_rows[-1]["speed_mm_s"], "eef": self.eef(d).tolist()}
        hand["valid"] = bool(hand["pads"] == 2 and st["mon"].grasped and hand["rise_mm"] >= P20.LIFT_RISE_M * 1000 and hand["speed_mm_s"] < P20.SETTLE_SPEED_MPS * 1000)
        base_pose0 = S["obs.base_pose"][0].astype(np.float64)

        def model_input(tau):
            log.before(np.zeros(12))
            row = log.rows.pop()
            x = DS.base_frame_state(row["obs.joint_pos"], row["obs.joint_vel"], row["obs.eef_pos"], row["obs.eef_quat"], row["obs.gripper_qpos"], row["obs.base_pose"], base_pose0).astype(np.float32)
            Pp, PRm, Py = np.array(poses["p"]), np.array(poses["R"]), np.array(poses["yaw"])
            h = G.rel(Pp, PRm, Py, len(Pp) - 1 - H, H)
            return np.concatenate([x, h, P20.one_hot(np.array([3]))[0], [min(tau, 300) / P20.PROGRESS_SCALE]]).astype(np.float32), h

        inp0, hist0 = model_input(0)
        A0 = P19.forward(M, inp0[None])[0]
        sweep = {}
        for tau in TAU_SWEEP:
            x_ = inp0.copy()
            x_[-1] = min(tau, 300) / P20.PROGRESS_SCALE
            sweep[str(tau)] = P19.forward(M, x_[None])[0].tolist()
        hand.update({"input": inp0.tolist(), "history_translation_mm": float(np.linalg.norm(hist0[:3]) * 1000), "first_target": A0.tolist(), "progress_sweep_targets": sweep})
        # feasibility of the first target: scratch execution from a snapshot, then restore
        snapH = F18W.Snapshot(self, mstate())
        fpH = F17.fingerprint(env, d)

        def track_target(A):
            p0, R0 = self.eef(d).copy(), Rotation.from_matrix(self.eef_R(d))
            Rb = Rz(yaw_of())
            p_end = p0 + Rb @ A[:3]
            R_end = Rotation.from_matrix(Rb @ Rotation.from_rotvec(A[3:]).as_matrix() @ Rb.T) * R0
            rv = (R_end * R0.inv()).as_rotvec()
            ks = np.arange(1, H + 1)
            Dp = p0[None] + (ks[:, None] / H) * (p_end - p0)[None]
            DR = Rotation.from_rotvec((ks[:, None] / H) * rv[None]) * R0
            out_, margins, stop = [], [], None
            for k in range(H):
                p, Rn = self.eef(d), Rotation.from_matrix(self.eef_R(d))
                a = np.concatenate([np.clip(K * np.r_[Rb.T @ (Dp[k] - p), Rb.T @ (DR[k] * Rn.inv()).as_rotvec()] / SCALE, -1, 1), [1.0], REST_ACTION])
                why, done, r = step(a)
                margins.append(min(r["arm_clear_m"] - R.LIMITS["arm_clear_m"], (r["cup_clear_m"] - R.LIMITS["cup_clear_m"]) if st["mon"].carried else 9.0))
                if why:
                    stop = {"reason": why, "step": int(env.timestep)}
                    break
            return {"stop": stop, "min_monitored_margin_mm": 1000 * min(margins), "realized_translation_mm": float(np.linalg.norm(self.eef(d) - p0) * 1000)}, stop is None, (why, done)

        feas, ok, _ = track_target(A0)
        mload(snapH.restore(self))
        hand["first_target_scratch_execution"] = feas | {"feasible": ok, "restore_fingerprint_equal": F17.fingerprint(env, d) == fpH}
        res["handoff"] = hand

        # ---- 5. learned withdrawal rollout (only when the gate has passed)
        if cfg.get("rollout"):
            rows, stop, success, tau, phase = [], None, False, 0, 3
            margins = []
            while stop is None and not success and int(env.timestep) < max_steps:
                inp, _ = model_input(tau)
                inp[32:37] = P20.one_hot(np.array([phase]))[0]
                A = P19.forward(M, inp[None])[0]
                p0, R0 = self.eef(d).copy(), Rotation.from_matrix(self.eef_R(d))
                Rb = Rz(yaw_of())
                p_end = p0 + Rb @ A[:3]
                R_end = Rotation.from_matrix(Rb @ Rotation.from_rotvec(A[3:]).as_matrix() @ Rb.T) * R0
                rv = (R_end * R0.inv()).as_rotvec()
                ks = np.arange(1, H + 1)
                Dp = p0[None] + (ks[:, None] / H) * (p_end - p0)[None]
                DR = Rotation.from_rotvec((ks[:, None] / H) * rv[None]) * R0
                for k in range(H):
                    if stop is not None or success or int(env.timestep) >= max_steps:
                        break
                    p, Rn = self.eef(d), Rotation.from_matrix(self.eef_R(d))
                    a = np.concatenate([np.clip(K * np.r_[Rb.T @ (Dp[k] - p), Rb.T @ (DR[k] * Rn.inv()).as_rotvec()] / SCALE, -1, 1), [1.0], REST_ACTION])
                    why, done, r = step(a)
                    margins.append(min(r["arm_clear_m"] - R.LIMITS["arm_clear_m"], (r["cup_clear_m"] - R.LIMITS["cup_clear_m"]) if st["mon"].carried else 9.0))
                    tau += 1
                    if phase == 3 and self.eef(d)[2] - p_bl[2] >= P20.STABILIZE_RISE_M:
                        phase, tau = 4, 0
                    if why:
                        stop = {"reason": why, "step": int(env.timestep), "after_handoff_steps": int(env.timestep) - t_w}
                    success = success or done
                rows.append({"t": int(env.timestep), "pred": A.tolist(), "phase": phase})
            cont = mine["trace"][t_w:]
            lastr = mine["trace"][-1]
            res["rollout"] = {"extraction_success": bool(success), "success_step": st["ev"].success_step, "ended_by": "success" if success else "monitor_stop" if stop else "step_limit", "stop": stop,
                              "steps_after_handoff": int(env.timestep) - t_w, "steps_from_checkpoint": int(env.timestep) - tg, "min_monitored_margin_mm": 1000 * min(margins) if margins else None,
                              "min_arm_clear_mm": 1000 * min(x["arm_clear_m"] for x in cont), "min_cup_clear_mm_while_carried": (1000 * st["mon"].diag["min_carried_cup_clear_m"]) if st["mon"].diag["min_carried_cup_clear_m"] is not None else None,
                              "cup_rise_max_m": max(x["cup_low_z"] - mine["cup_low0"] for x in mine["trace"][tg:]), "pads_lost_steps": int(sum(len(x["pads"]) < 2 for x in cont)),
                              "max_slip_mm": 1000 * st["mon"].diag["max_grasp_drift_m"], "max_slip_rad": st["mon"].diag["max_grasp_drift_rad"], "final_criteria": st["ev"].criteria(lastr), "chunks": rows,
                              "gripper_open_commands": int(sum(a_[6] < 0 for a_ in poses["a"][tg:]))}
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
                g = Handoff(req["seed"], "measuring_cup")
            elif req["op"] == "close":
                proto.write(json.dumps({"ok": True, "result": None}) + "\n")
                break
            elif req["op"] == "handoff":
                res = g.handoff(req.get("config", {}))
            else:
                raise ValueError(req["op"])
            proto.write(json.dumps({"ok": True, "result": res}, default=float) + "\n")
        except Exception:
            proto.write(json.dumps({"ok": False, "error": traceback.format_exc()}) + "\n")
    if g is not None:
        g.env.close()


if __name__ == "__main__":
    main()
