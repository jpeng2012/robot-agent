#!/usr/bin/env python3
"""F018 scratch-only execution feasibility of geometric end-effector targets (simulator environment's Python).

A deterministic execution layer tracks short-horizon end-effector targets with the existing controller (the frozen
OSC arm controller, normalized delta commands in the base frame). No learned policy runs here: targets are the expert's
REALIZED future poses (oracle), optionally perturbed, or perturbed by recorded held-out prediction errors of the F018
lightweight predictors. Everything is scratch: nothing is written to frozen artifacts, safety limits are the frozen
rollout monitor's, and a monitor stop ends the run.

  A  endpoint target 10 steps ahead, executed by straight-line / slerp interpolation from the pose at the chunk start
  B  ten intermediate poses, executed as given
  tracker  per step: command = clip(K * (desired next pose - current pose) / scale), scale 0.05 m / 0.5 rad; K fixed
           before the held-out runs (dev on training scenes, approach only)

Per held-out scene: (1) the frozen planner from reset is stopped at the F017 grasp checkpoint (F017 mechanism, checked
against the F017 checkpoint fingerprint); (2) in-process snapshots at reset and at the checkpoint are verified by
replaying the planner's own float64 actions (prefix from reset, F017 continuation from the checkpoint) and requiring
bit-identical per-step fingerprints; (3) approach conditions run from the reset snapshot (until the expert's close
step) and extraction conditions from the checkpoint snapshot (until extraction success, a monitor stop or the step
limit). The monitor and evaluator state is snapshotted with the simulator.

Ops: init {seed}; scratch {config}; close."""
import copy
import importlib.util
import json
import os
import sys
import time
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


F17 = _load("v2_f017_worker")
R, C, DS = F17.R, F17.C, F17.DS
H = 10
SCALE = np.r_[[0.05] * 3, [0.5] * 3]
REST_ACTION = np.array([0.0, 0.0, 0.0, 0.0, -1.0])                     # base x, y, yaw, torso, mode (arm) as in the expert's arm phases


def Rz(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


class Snapshot:
    """Simulator, robosuite and monitor state that a continuation depends on."""

    def __init__(self, g, mon_state):
        import mujoco
        env, m, d = g.env, g.m, g.d
        self.spec = mujoco.mjtState.mjSTATE_INTEGRATION
        self.buf = np.zeros(mujoco.mj_stateSize(m, self.spec))
        mujoco.mj_getState(m, d, self.buf, self.spec)
        r = env.robots[0]
        self.objs = [env] + list(r.part_controllers.values()) + list(r.gripper.values()) + [r.composite_controller, r]
        keys = {id(env): ("timestep", "cur_time", "done"), id(r.composite_controller): ("_applied_action_dict",), id(r): ("recent_ee_forcetorques", "recent_ee_pose", "recent_ee_vel", "recent_ee_vel_buffer", "recent_ee_acc")}
        self.vals = []
        for o in self.objs:
            if id(o) in keys:
                v = {k: getattr(o, k) for k in keys[id(o)]}
            else:
                v = {k: x for k, x in vars(o).items() if isinstance(x, (np.ndarray, float, int, bool)) or x is None or k.startswith("interpolator")}
            self.vals.append(copy.deepcopy(v))                         # one deepcopy per object keeps aliases (e.g. OSC initial_ref_pos is ref_pos)
        self.mon = copy.deepcopy(mon_state)

    def restore(self, g):
        import mujoco
        mujoco.mj_setState(g.m, g.d, self.buf, self.spec)
        mujoco.mj_forward(g.m, g.d)                                    # derived quantities for the observation code
        mujoco.mj_setState(g.m, g.d, self.buf, self.spec)              # mj_forward overwrites qacc_warmstart: put the saved warm start back
        for o, v in zip(self.objs, self.vals):
            for k, x in copy.deepcopy(v).items():
                setattr(o, k, x)
        return copy.deepcopy(self.mon)


class Scratch(C.Collect):
    def scratch(self, cfg):
        env, d = self.env, self.d
        assert int(env.timestep) == 0
        out = ROOT / cfg["out_dir"]
        out.mkdir(parents=True, exist_ok=True)
        meta, S = DS.load_episode(ROOT / cfg["expert_dir"])
        assert meta["seed"] == self.seed
        names = [meta["phases"][l] if l >= 0 else "?" for l in S["label.phase"]]
        t_close = names.index("close")
        tg = F17.checkpoint_step(meta, S) if "lift_off" in names else None
        seg_end = (max(i for i, n in enumerate(names) if n == "cp_extraction") + 1) if "cp_extraction" in names else len(names)
        Pw = S["obs.eef_pos"].astype(float)
        Rw = Rotation.from_quat(np.concatenate([S["obs.eef_quat"][:, 1:], S["obs.eef_quat"][:, :1]], 1).astype(float))
        max_steps, K = int(cfg.get("max_steps", 750)), float(cfg["gain"])

        # ---- monitor context (as F017: a private copy of what the read-only frozen observation code reads)
        keep = dict(self.__dict__)
        self.prep()
        b = self.obj_bid["obj"]
        mine = {k: v for k, v in self.__dict__.items() if k not in keep or keep[k] is not v}
        mine.update({"x": d, "dry": False, "t": 0, "trace": [], "rel0": None, "cup0": d.xpos[b].copy(), "cup_low0": float(self.verts(d)[:, 2].min()), "base0": d.xpos[self.base_bid].copy()})
        if cfg.get("planner", True):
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

        def mstate(mon, ev):
            return {"mon": mon, "ev": ev, "rel0": mine["rel0"], "t": mine["t"], "trace": list(mine["trace"])}

        def mload(s):
            mine["rel0"], mine["t"] = s["rel0"], s["t"]
            mine["trace"][:] = s["trace"]
            return s["mon"], s["ev"]

        mon, ev = DS.RolloutMonitor(R.LIMITS), DS.ExtractionEvaluator(mine["cup_low0"])
        start_violation, _ = mon.update(observe(-1.0), -1.0)
        mon = DS.RolloutMonitor(R.LIMITS)
        real_step = env.step
        snap0 = Snapshot(self, mstate(mon, ev))
        fp0 = F17.fingerprint(env, d)
        res = {"seed": self.seed, "gain": K, "t_close": t_close, "checkpoint_step": tg, "extraction_end": seg_end, "start_violation": start_violation, "runs": {}}

        def step(a, mon, ev, log):
            r_ = real_step(a)
            mine["t"] = int(env.timestep)
            r = observe(float(a[6]))
            mine["trace"].append(r)
            why, set_ref = mon.update(r, float(a[6]))
            if set_ref:
                Re = self.eef_R(d)
                mine["rel0"] = (Re.T @ (d.xpos[b] - self.eef(d)), Re.T @ d.xmat[b].reshape(3, 3))
            done = ev.update(r)
            if log is not None:
                log.append(r)
            return why, done, r_

        # ---- (1) the frozen planner to the checkpoint, recording its float64 actions and fingerprints
        snapg, verification = None, {}
        if cfg.get("planner", True) and tg is not None:
            pre_actions, pre_fps = [], []

            def planner_step(a):
                if int(env.timestep) == tg:
                    raise F17.AtCheckpoint()
                a64 = np.asarray(a, np.float64).copy()
                why, done, r_ = step(a, mon, ev, None)
                pre_actions.append(a64)
                pre_fps.append(F17.fingerprint(env, d))
                if why or done:
                    raise RuntimeError(f"monitor event in the expert prefix: {why or 'success'}")
                return r_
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
            assert int(env.timestep) == tg and mon.grasped
            ref = dict(np.load(ROOT / cfg["f017_planner_dir"] / "planner_continuation.npz"))
            fpg = F17.fingerprint(env, d)
            verification["checkpoint_equals_f017"] = bool(fpg == str(ref["checkpoint_fingerprint"]))
            snapg = Snapshot(self, mstate(mon, ev))
            # ---- (2) verify both snapshots against the planner's own float64 actions
            mon_, ev_ = mload(snap0.restore(self))
            verification["reset_restore_fingerprint_equal"] = F17.fingerprint(env, d) == fp0
            bad = 0
            for i, a in enumerate(pre_actions):
                step(a, mon_, ev_, None)
                bad += int(F17.fingerprint(env, d) != pre_fps[i])
            verification["prefix_replay_from_reset_snapshot"] = {"steps": len(pre_actions), "mismatched": bad}
            mon_, ev_ = mload(snapg.restore(self))
            verification["checkpoint_restore_fingerprint_equal"] = F17.fingerprint(env, d) == fpg
            bad = 0
            for i, a in enumerate(ref["actions"]):
                step(a, mon_, ev_, None)
                bad += int(F17.fingerprint(env, d) != str(ref["fingerprints"][i]))
            verification["f017_continuation_replay_from_checkpoint_snapshot"] = {"steps": int(len(ref["actions"])), "mismatched": bad}
            verification["passed"] = bool(verification["checkpoint_equals_f017"] and verification["reset_restore_fingerprint_equal"] and verification["checkpoint_restore_fingerprint_equal"]
                                          and verification["prefix_replay_from_reset_snapshot"]["mismatched"] == 0 and verification["f017_continuation_replay_from_checkpoint_snapshot"]["mismatched"] == 0)
            if not verification["passed"]:
                res["verification"] = verification
                return res
        res["verification"] = verification

        # ---- (3) tracking conditions
        preds = dict(np.load(ROOT / cfg["predictions"], allow_pickle=True)) if cfg.get("predictions") else None

        def pred_error(t0, kind):
            """Held-out prediction error of the learned model at the latest predicted row <= t0 of this episode (base frame at that row)."""
            if preds is None:
                return None
            m = np.nonzero((preds["episode"] == cfg["expert_dir"]) & (preds["t"] <= t0))[0]
            if not len(m):
                return None
            i = m[np.argmax(preds["t"][m])]
            P = preds[cfg["learned_key"].replace("KIND", kind)][i].reshape(-1, 6)
            T = (preds["A_true"][i] if kind == "A" else preds["B_true"][i]).reshape(-1, 6)
            return P, T

        def run(name, kind, seg, perturb_mm, learned, gripper, rng_seed):
            snap = snap0 if seg == "approach" else snapg
            mon_, ev_ = mload(snap.restore(self))
            t_start = int(env.timestep)
            t_end = t_close if seg == "approach" else seg_end
            limit = min(max_steps, t_end + (20 if seg == "approach" else 60))
            rng = np.random.default_rng(rng_seed)
            log, err_t, err_r, stop, success, chunk_min_end, chunk_min_path, margins = [], [], [], None, False, [], [], []
            yaw = float(np.arctan2(d.xmat[self.base_bid][3], d.xmat[self.base_bid][0]))
            Rb = Rz(yaw)
            path = []
            while int(env.timestep) < limit and stop is None and not success:
                t0 = int(env.timestep)
                p0, R0 = self.eef(d).copy(), Rotation.from_matrix(self.eef_R(d))
                ks = np.arange(1, H + 1)
                last_i = min(t_end, len(Pw) - 1)
                idx = np.minimum(t0 + ks, last_i)                        # expert timeline; holds the final expert pose after the segment end
                Dp, DR = Pw[idx].copy(), Rw[idx]
                if perturb_mm:
                    u = rng.normal(size=3)
                    e = Rb @ (u / np.linalg.norm(u) * perturb_mm / 1000.0)
                    if kind == "B":
                        Dp = Dp + (ks[:, None] / H) * e[None]                # error grows along the horizon to the full offset at the endpoint
                    else:
                        Dp[-1] = Dp[-1] + e
                if learned:
                    pe = pred_error(t0, kind)
                    if pe is not None:
                        P, T = pe
                        dP = P - T                                         # error in the base frame at the predicted row
                        if kind == "A":
                            Dp[-1] = Dp[-1] + Rb @ dP[0, :3]
                            DR = Rotation.concatenate([DR[:-1], Rotation.from_matrix(Rb @ (Rotation.from_rotvec(P[0, 3:]) * Rotation.from_rotvec(T[0, 3:]).inv()).as_matrix() @ Rb.T) * DR[-1]])
                        else:
                            Dp = Dp + (Rb @ dP[:, :3].T).T
                            DR = Rotation.from_matrix(np.stack([Rb @ (Rotation.from_rotvec(P[k, 3:]) * Rotation.from_rotvec(T[k, 3:]).inv()).as_matrix() @ Rb.T for k in range(H)])) * DR
                if kind == "A":                                          # straight line and slerp from the current pose to the endpoint
                    rv = (DR[-1] * R0.inv()).as_rotvec()
                    Dp = p0[None] + (ks[:, None] / H) * (Dp[-1] - p0)[None]
                    DR = Rotation.from_rotvec((ks[:, None] / H) * rv[None]) * R0
                mins = []
                for k in range(H):
                    if int(env.timestep) >= limit or stop is not None or success:
                        break
                    p, Rn = self.eef(d), Rotation.from_matrix(self.eef_R(d))
                    dpos = Rb.T @ (Dp[k] - p)
                    drot = Rb.T @ (DR[k] * Rn.inv()).as_rotvec()
                    a = np.concatenate([np.clip(K * np.r_[dpos, drot] / SCALE, -1, 1), [gripper], REST_ACTION])
                    why, done, _ = step(a, mon_, ev_, log)
                    te = int(env.timestep)
                    path.append(self.eef(d).copy())
                    ref_i = min(te, t_end, len(Pw) - 1)
                    err_t.append(float(np.linalg.norm(self.eef(d) - Pw[ref_i])))
                    err_r.append(float((Rotation.from_matrix(self.eef_R(d)) * Rw[ref_i].inv()).magnitude()))
                    margin = min(log[-1]["arm_clear_m"] - R.LIMITS["arm_clear_m"], (log[-1]["cup_clear_m"] - R.LIMITS["cup_clear_m"]) if mon_.carried else 9.0)   # what the frozen monitor checks
                    mins.append(margin)
                    margins.append(margin)
                    if why:
                        stop = {"reason": why, "step": te, "inside_chunk": k < H - 1}
                    success = success or (seg == "extraction" and done)
                if mins:
                    chunk_min_end.append(mins[-1])
                    chunk_min_path.append(min(mins))
            last = log[-1] if log else None
            r = {"kind": kind, "segment": seg, "perturb_mm": perturb_mm, "learned_error": bool(learned), "steps": int(env.timestep) - t_start, "expert_steps": t_end - t_start,
                 "stop": stop, "extraction_success": bool(success) if seg == "extraction" else None,
                 "tracking_error_mm": {"mean": float(np.mean(err_t) * 1000) if err_t else None, "max": float(np.max(err_t) * 1000) if err_t else None, "final": float(err_t[-1] * 1000) if err_t else None},
                 "tracking_error_rad": {"mean": float(np.mean(err_r)) if err_r else None, "final": float(err_r[-1]) if err_r else None},
                 "min_arm_clear_m": min((x["arm_clear_m"] for x in log), default=None),
                 "min_cup_clear_m_while_carried": mon_.diag["min_carried_cup_clear_m"], "max_slip_m": mon_.diag["max_grasp_drift_m"], "max_slip_rad": mon_.diag["max_grasp_drift_rad"],
                 "pad_loss_steps": mon_.diag["pad_loss_steps_while_lifted"], "cup_shift_before_grasp_m": mon_.diag["max_cup_shift_before_grasp_m"], "lifted": mon_.diag["lift_step"] is not None, "carried": mon_.diag["carried_step"] is not None,
                 "cup_rise_max_m": max((x["cup_low_z"] - mine["cup_low0"] for x in log), default=None),
                 "monitored_margin_mm": {"min_at_chunk_endpoints": 1000 * min(chunk_min_end, default=9.0), "min_along_path": 1000 * min(chunk_min_path, default=9.0),
                                         "chunks_with_interior_minimum_below_endpoint_by_1mm": int(sum(e_ - p_ > 0.001 for e_, p_ in zip(chunk_min_end, chunk_min_path)))},
                 "final_criteria": ev_.criteria(last) if (last and seg == "extraction") else None}
            if seg == "approach":
                r["reached_pre_close_pose"] = bool(stop is None and err_t and err_t[-1] * 1000 <= cfg.get("reach_tol_mm", 5.0) and err_r[-1] <= cfg.get("reach_tol_rad", 0.05))
            res["runs"][name] = r
            np.savez_compressed(out / f"{name.replace('/', '__')}.npz", eef=np.array(path), margin=np.array(margins), err_t=np.array(err_t), err_r=np.array(err_r))
            print(name, json.dumps({k: r[k] for k in ("steps", "stop", "extraction_success", "tracking_error_mm")}), flush=True)

        t_run = time.time()
        for c in cfg["conditions"]:
            if c["segment"] == "extraction" and snapg is None:
                continue
            run(c["name"], c["kind"], c["segment"], c.get("perturb_mm", 0), c.get("learned", False), -1.0 if c["segment"] == "approach" else 1.0, c.get("rng_seed", 0))
        res["scratch_wall_s"] = round(time.time() - t_run, 1)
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
                g = Scratch(req["seed"], "measuring_cup")
            elif req["op"] == "close":
                proto.write(json.dumps({"ok": True, "result": None}) + "\n")
                break
            elif req["op"] == "scratch":
                res = g.scratch(req.get("config", {}))
            else:
                raise ValueError(req["op"])
            proto.write(json.dumps({"ok": True, "result": res}, default=float) + "\n")
        except Exception:
            proto.write(json.dumps({"ok": False, "error": traceback.format_exc()}) + "\n")
    if g is not None:
        g.env.close()


if __name__ == "__main__":
    main()
