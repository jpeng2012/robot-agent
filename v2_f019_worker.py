#!/usr/bin/env python3
"""F019 closed-loop rollout of the F018 geometric-target predictor from an F017 checkpoint (simulator environment's Python).

Restoration: the frozen planner from the registered reset, stopped before the F017 checkpoint step (F017 mechanism);
refused unless the state fingerprint equals the F017 checkpoint fingerprint. Live end-effector poses are recorded from
reset, so the motion history at the checkpoint is the verified expert motion.

Policy loop (causal): every 10 executed steps the predictor receives the 26-D base-frame state of the current step
(base pose relative to the reset pose, as in training) and the realized end-effector motion over the previous 10 steps
(from the live poses only: expert prefix before the checkpoint, the policy's own motion after it). It returns the
relative pose 10 steps ahead. The F018 tracker interpolates from the current pose to that endpoint and commands
clip(K * (desired next pose - current pose) / scale) with the unchanged scale (0.05 m / 0.5 rad) and caps (+-1); the
gripper stays commanded closed; base, torso and mode as in the expert's arm phases. The frozen monitor's stop ends the
rollout; the frozen extraction evaluator decides success; no retry, no intervention.

Diagnostics only (never policy inputs): the expert recording and the cup's simulator pose, to measure divergence from
the expert path and the prediction's difference from the expert's own target at the nearest expert state.

Ops: init {seed}; rollout {config}; close."""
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
H, SCALE, REST_ACTION, Rz = F18W.H, F18W.SCALE, F18W.REST_ACTION, F18W.Rz


class Rollout19(C.Collect):
    def rollout19(self, cfg):
        env, d = self.env, self.d
        assert int(env.timestep) == 0
        if DS.split_of(self.seed) != "val":
            raise ValueError("F019 uses the preregistered validation scenes only")
        out = ROOT / cfg["out_dir"]
        meta, S, PR = DS.load_episode(ROOT / cfg["expert_dir"], privileged=True)
        tg = F17.checkpoint_step(meta, S)
        names = [meta["phases"][l] if l >= 0 else "?" for l in S["label.phase"]]
        seg_end = (max(i for i, n in enumerate(names) if n == "cp_extraction") + 1) if "cp_extraction" in names else len(names)
        Ex_p = S["obs.eef_pos"].astype(float)
        Ex_R = G.mats(S["obs.eef_quat"])
        Ex_yaw = S["obs.base_pose"][:, 2].astype(float)
        Ex_cup = PR["priv.obj_pos"].astype(float)
        M = P19.load_model()
        K, max_steps = float(cfg["gain"]), int(cfg.get("max_steps", 750))
        smoke = bool(cfg.get("smoke"))                                 # software check: zero-motion stub target, 20 steps; never the learned policy

        # ---- monitor context (as F017/F018)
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

        mon, ev = DS.RolloutMonitor(R.LIMITS), DS.ExtractionEvaluator(mine["cup_low0"])
        start_violation, _ = mon.update(observe(-1.0), -1.0)
        mon = DS.RolloutMonitor(R.LIMITS)
        real_step = env.step
        yaw_of = lambda: float(np.arctan2(d.xmat[self.base_bid][3], d.xmat[self.base_bid][0]))
        poses = {"p": [self.eef(d).copy()], "R": [self.eef_R(d).copy()], "yaw": [yaw_of()]}       # live pose after every step, index = env timestep
        trace, rows = [], []
        log = C.StepLog(self)

        def step(a):
            log.before(np.asarray(a, float))
            real_step(a)
            mine["t"] = int(env.timestep)
            r = observe(float(a[6]))
            mine["trace"].append(r)
            trace.append(r)
            why, set_ref = mon.update(r, float(a[6]))
            if set_ref:
                Re = self.eef_R(d)
                mine["rel0"] = (Re.T @ (d.xpos[b] - self.eef(d)), Re.T @ d.xmat[b].reshape(3, 3))
            poses["p"].append(self.eef(d).copy())
            poses["R"].append(self.eef_R(d).copy())
            poses["yaw"].append(yaw_of())
            return why, ev.update(r)

        # ---- restore the checkpoint: the frozen planner from reset, stopped before step tg
        def planner_step(a):
            if int(env.timestep) == tg:
                raise F17.AtCheckpoint()
            why, done = step(a)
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
        fp = F17.fingerprint(env, d)
        if start_violation or int(env.timestep) != tg or not mon.grasped or fp != str(ref["checkpoint_fingerprint"]):
            raise RuntimeError(f"checkpoint not verified: t {int(env.timestep)} vs {tg}, grasped {mon.grasped}, fingerprint equal {fp == str(ref['checkpoint_fingerprint'])}")
        prefix_dev = float(np.abs(np.array(poses["p"][:tg + 1]) - Ex_p[:tg + 1]).max())

        # ---- closed loop
        base_pose0 = S["obs.base_pose"][0].astype(np.float64)
        exp_seg = np.arange(tg, min(seg_end, len(Ex_p) - H))                # expert states with a full 10-step target, from the checkpoint on
        exp_A = np.array([G.rel(Ex_p, Ex_R, Ex_yaw, j, H) for j in exp_seg])
        stop, success, margins = None, False, []
        while stop is None and not success and int(env.timestep) < max_steps:
            t0 = int(env.timestep)
            log.before(np.zeros(12))
            row = log.rows.pop()
            x = DS.base_frame_state(row["obs.joint_pos"], row["obs.joint_vel"], row["obs.eef_pos"], row["obs.eef_quat"], row["obs.gripper_qpos"], row["obs.base_pose"], base_pose0).astype(np.float32)
            Pp, PRm, Py = np.array(poses["p"]), np.array(poses["R"]), np.array(poses["yaw"])
            h = G.rel(Pp, PRm, Py, t0 - H, H)                                # realized motion over the previous 10 steps (t0 >= tg > 10)
            inp = np.concatenate([x, h.astype(np.float32)]).astype(np.float32)
            A = P19.forward(M, inp[None])[0]
            if smoke:
                A = np.zeros(6)
                max_steps = min(max_steps, tg + 20)
            p0, R0 = self.eef(d).copy(), Rotation.from_matrix(self.eef_R(d))
            Rb = Rz(yaw_of())
            p_end = p0 + Rb @ A[:3]
            R_end = Rotation.from_matrix(Rb @ Rotation.from_rotvec(A[3:]).as_matrix() @ Rb.T) * R0
            rv = (R_end * R0.inv()).as_rotvec()
            ks = np.arange(1, H + 1)
            Dp = p0[None] + (ks[:, None] / H) * (p_end - p0)[None]
            DR = Rotation.from_rotvec((ks[:, None] / H) * rv[None]) * R0
            # diagnostics: nearest expert state (end-effector position) on the expert path from the checkpoint on
            dist = np.linalg.norm(Ex_p[exp_seg] - p0[None], axis=1)
            j = int(np.argmin(dist))
            cup_div = float(np.min(np.linalg.norm(Ex_cup[tg:seg_end] - d.xpos[b][None], axis=1)))
            for k in range(H):
                if stop is not None or success or int(env.timestep) >= max_steps:
                    break
                p, Rn = self.eef(d), Rotation.from_matrix(self.eef_R(d))
                dpos = Rb.T @ (Dp[k] - p)
                drot = Rb.T @ (DR[k] * Rn.inv()).as_rotvec()
                a = np.concatenate([np.clip(K * np.r_[dpos, drot] / SCALE, -1, 1), [1.0], REST_ACTION])
                why, done = step(a)
                margins.append(min(trace[-1]["arm_clear_m"] - R.LIMITS["arm_clear_m"], (trace[-1]["cup_clear_m"] - R.LIMITS["cup_clear_m"]) if mon.carried else 9.0))
                if why:
                    stop = {"reason": why, "step": int(env.timestep), "inside_chunk": k < H - 1}
                success = success or done
            n_done = int(env.timestep) - t0
            Pp, PRm, Py = np.array(poses["p"]), np.array(poses["R"]), np.array(poses["yaw"])
            realized = G.rel(Pp, PRm, Py, t0, n_done) if n_done > 0 else np.zeros(6)
            rows.append({"t": t0, "input": inp, "pred": A, "realized": realized, "executed_steps": n_done, "nearest_expert_index": int(exp_seg[j]), "path_divergence_m": float(dist[j]),
                         "cup_path_divergence_m": cup_div, "expert_target_at_nearest": exp_A[j], "time_aligned_expert_index": min(t0, len(Ex_p) - 1)})
        # ---- summary
        cont, last = trace[tg:], trace[-1]
        pads = [len(r_["pads"]) for r_ in cont]
        eef = np.array(poses["p"][tg + 1:])
        exp_eef = Ex_p[tg:seg_end]
        dpath = np.min(np.linalg.norm(eef[:, None] - exp_eef[None], axis=2), axis=1) if len(eef) else np.zeros(0)
        pe = lambda r_: float(np.linalg.norm(r_["pred"][:3] - r_["expert_target_at_nearest"][:3]) * 1000)
        full = [r_ for r_ in rows if r_["executed_steps"] == H]
        res = {"smoke_stub_target": smoke, "seed": self.seed, "model": "F018 A / state + 10-step history MLP (no images, no language)", "checkpoint": {"step": tg, "fingerprint_equals_f017": True, "prefix_max_abs_eef_deviation_from_recording_m": prefix_dev},
               "extraction_success": bool(success), "success_step": ev.success_step, "steps_from_checkpoint": int(env.timestep) - tg, "ended_by": "success" if success else "monitor_stop" if stop else "step_limit", "stop": stop,
               "final_criteria": ev.criteria(last), "diagnostics": mon.diag, "limits": R.LIMITS, "gain": K, "chunks": len(rows),
               "min_arm_clear_m": min(r_["arm_clear_m"] for r_ in cont), "min_cup_clear_m_while_carried": mon.diag["min_carried_cup_clear_m"], "min_monitored_margin_mm": 1000 * min(margins) if margins else None,
               "grasp": {"both_pads_at_end": len(last["pads"]) == 2, "steps_with_fewer_than_two_pads": int(sum(p_ < 2 for p_ in pads)), "max_slip_m": mon.diag["max_grasp_drift_m"], "max_slip_rad": mon.diag["max_grasp_drift_rad"],
                         "cup_dropped": bool(not last["pads"] and bool(last["cup_contacts"]))},
               "cup_rise_max_m": max(r_["cup_low_z"] - mine["cup_low0"] for r_ in cont), "cup_rise_final_m": last["cup_low_z"] - mine["cup_low0"],
               "gripper_open_commands_after_checkpoint": int(sum(r_["action"][6] < 0 for r_ in log.rows[tg:])),
               "adapter": {"clipped_steps": int(sum(np.any(np.abs(r_["action"][:6]) >= 1.0) for r_ in log.rows[tg:])), "steps": len(log.rows) - tg},
               "eef_deviation_from_expert_path_mm": {"mean": float(dpath.mean() * 1000) if len(dpath) else None, "max": float(dpath.max() * 1000) if len(dpath) else None},
               "chunk_diagnostics": {"t": [r_["t"] for r_ in rows], "path_divergence_mm": [1000 * r_["path_divergence_m"] for r_ in rows], "cup_path_divergence_mm": [1000 * r_["cup_path_divergence_m"] for r_ in rows],
                                     "prediction_minus_nearest_expert_target_mm": [pe(r_) for r_ in rows],
                                     "prediction_minus_realized_mm": [float(np.linalg.norm(r_["pred"][:3] - r_["realized"][:3]) * 1000) for r_ in full],
                                     "predicted_translation_mm": [float(np.linalg.norm(r_["pred"][:3]) * 1000) for r_ in rows], "predicted_rotation_rad": [float(np.linalg.norm(r_["pred"][3:])) for r_ in rows],
                                     "expert_progress_index": [r_["nearest_expert_index"] - tg for r_ in rows], "elapsed_steps": [r_["t"] - tg for r_ in rows]}}
        np.savez(out / "chunks.npz", t=np.array([r_["t"] for r_ in rows]), inputs=np.array([r_["input"] for r_ in rows]), pred=np.array([r_["pred"] for r_ in rows]), realized=np.array([r_["realized"] for r_ in rows]),
                 expert_target=np.array([r_["expert_target_at_nearest"] for r_ in rows]), nearest=np.array([r_["nearest_expert_index"] for r_ in rows]), eef=np.array(poses["p"]), margins=np.array(margins))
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
                g = Rollout19(req["seed"], "measuring_cup")
            elif req["op"] == "close":
                proto.write(json.dumps({"ok": True, "result": None}) + "\n")
                break
            elif req["op"] == "rollout":
                res = g.rollout19(req.get("config", {}))
            else:
                raise ValueError(req["op"])
            proto.write(json.dumps({"ok": True, "result": res}, default=float) + "\n")
        except Exception:
            proto.write(json.dumps({"ok": False, "error": traceback.format_exc()}) + "\n")
    if g is not None:
        g.env.close()


if __name__ == "__main__":
    main()
