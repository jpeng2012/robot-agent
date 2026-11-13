#!/usr/bin/env python3
"""F048: registered retreat-to-extraction integration check (evaluation-only, uncommitted). NO placement, one attempt, no retry.

  python f048_worker.py        JSON-lines protocol: init {seed}, <op> {config}, close      (robocasa env, Python 3.11)

Imports the UNCHANGED F047 bring-up worker (and through it the unchanged F047 retreat, F046, F045, ...). Nothing is copied:
  retreat      f047_worker.Retreat.retreat through f047_reg_worker.RegDyn (env.step, base mode)             - as in the F047 bring-up
  planning     F045 grasp generation and F046 auto46 from the OBSERVED post-retreat state (kinematics and scratch rollouts)
  extraction   the frozen pipeline that auto46 already runs (trial6 -> trial -> begin -> extraction_new -> finish), with the
               backend switched to the registered environment by overriding begin(), exactly as f043_transfer_worker.py does.
               The frozen monitored step, checks, checkpoints, stop and hold logic all run unchanged.

Adapter (the only thing this file adds to the frozen execution path)
  The frozen trial() refuses to run unless `int(env.timestep) == 0` ("reset_state_untouched"). After a registered retreat the
  counter is not zero. With clock="relative" the frozen code sees the environment through SinceHandover, whose step counter
  counts from the handover; the wrapper separately checks that the state is untouched between handover and the first extraction
  step, and SinceHandover.step stops the run (frozen Stop -> frozen hold) when the TRUE counter reaches the frozen horizon, so
  the total step limit, retreat included, is not loosened. With clock="absolute" the frozen check is left to fail as written.

Ops
  scratch_check   no environment step. Scratch retreat, settled state, then the frozen pipeline in scratch while the environment
                  reports `fake_retreat_steps` elapsed steps, under clock "absolute" or "relative". Shows what the frozen check does.
  integrate       ONE registered retreat, then planning from the observed state, then ONE registered extraction attempt.
"""
import hashlib
import importlib.util
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("f047_reg_worker", ROOT / "f047_reg_worker.py")
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)
W = R.W


class SinceHandover:
    """The environment as the frozen extraction code sees it: identical, except that `timestep` counts from the handover."""

    def __init__(self, env, t0, stop_cls, horizon, fake_now=None):
        object.__setattr__(self, "_e", env)
        object.__setattr__(self, "_t0", int(t0))
        object.__setattr__(self, "_stop", stop_cls)
        object.__setattr__(self, "_horizon", horizon)
        object.__setattr__(self, "_fake", fake_now)
        object.__setattr__(self, "actions", [])
        object.__setattr__(self, "log", {"steps": 0, "last_action": None, "guard_fired": False})

    def _now(self):
        return int(self._e.timestep) if self._fake is None else int(self._fake)

    @property
    def timestep(self):
        return self._now() - self._t0

    def step(self, a):
        if self._horizon is not None and self._now() >= self._horizon:   # backstop only: the frozen horizon checks are given the remaining budget in begin()
            self.log["guard_fired"] = True
            raise self._stop(f"horizon ({self._horizon} total steps including the retreat) reached")
        if len(self.actions) < 5:
            self.actions.append({"true_env_timestep_before": self._now(), "relative_before": self._now() - self._t0, "action": np.asarray(a, float).tolist()})
        self.log["steps"] += 1
        self.log["last_action"] = {"true_env_timestep_before": self._now(), "action": np.asarray(a, float).tolist()}
        return self._e.step(a)

    def __getattr__(self, k):
        return getattr(self._e, k)

    def __setattr__(self, k, v):
        setattr(self._e, k, v)


class Integrity(Exception):
    """Raised by the wrapper BEFORE the first extraction action when a handover condition does not hold."""


PHYSICAL = ("qpos", "qvel", "act", "ctrl", "time", "mocap_pos", "mocap_quat")


class Integ(R.Reg):
    _registered = False
    _proxy = None
    _gate = None
    _fault = None            # verification only: [phase, after_n_steps, field, value], applied to the record the frozen monitor reads
    _total_horizon = None

    def observe(self, phase, *a):
        """Frozen observation, then (verification only) one injected fault in the record handed to the UNCHANGED frozen check().
        The frozen fault facility is scratch-only (it asserts dry), so the registered test injects here, with the same semantics."""
        r = super().observe(phase, *a)
        f = self._fault
        if f is not None and self._proxy is not None and phase == f[0]:
            self._fault_n = getattr(self, "_fault_n", 0) + 1
            if self._fault_n > f[1]:
                r["injected"], r[f[2]] = f[2], f[3]
        return r

    def snapshot(self):
        """Physical simulation state of the live environment (hashes), plus solver bookkeeping kept separately."""
        d = self.d
        h = lambda x: hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
        return {**{k: h(getattr(d, k)) for k in PHYSICAL if k != "time"}, "time": h(np.array([d.time])), "bookkeeping": {"qacc_warmstart": h(d.qacc_warmstart)}}

    def begin(self, dry):
        """Backend switch (as f043_transfer_worker.py), then the handover gate: runs after the frozen preflight passed and
        after the frozen begin() took its references, before any extraction action."""
        r = super().begin(False if self._registered else dry)
        g = self._gate
        if g is not None and (self._registered or g.get("scratch")) and not g.get("done"):
            g["done"] = True
            now = self.snapshot() if not g.get("scratch") else g["live"]()
            real = self._proxy._e
            g["at_begin"] = {"true_env_timestep": int(real.timestep), "relative_env_timestep": int(self.env.timestep), "extraction_local_t": int(self.t),
                             "physical_state_equal": {k: now[k] == g["snapshot"][k] for k in PHYSICAL}, "bookkeeping_equal": {k: now["bookkeeping"][k] == v for k, v in g["snapshot"]["bookkeeping"].items()},
                             "base_drift_reference_xy": np.asarray(self.base0)[:2].tolist(), "expected_settled_xy": np.asarray(g["p_settled"])[:2].tolist(),
                             "base_drift_reference_minus_settled_m": float(np.linalg.norm(np.asarray(self.base0)[:2] - np.asarray(g["p_settled"])[:2])),
                             "base_drift_reference_equals_settled_pose": bool(np.linalg.norm(np.asarray(self.base0)[:2] - np.asarray(g["p_settled"])[:2]) <= 1e-6),   # 1 micrometre; the monitor limit is 2 mm
                             "monitors_read_live_state": bool(self.x is self.d) if self._registered else None, "dry": bool(self.dry),
                             "true_counter_unchanged_since_handover": int(real.timestep) == g["t_handover"] if self._registered else None}
            ab = g["at_begin"]
            bad = [k for k, v in ab["physical_state_equal"].items() if not v]
            if self._registered:
                if bad:
                    raise Integrity(f"physical state changed between handover and extraction start: {bad}")
                if not ab["base_drift_reference_equals_settled_pose"]:
                    raise Integrity("base-drift reference is not the observed settled pose")
                if not ab["monitors_read_live_state"] or ab["dry"] or not ab["true_counter_unchanged_since_handover"] or ab["relative_env_timestep"] != 0:
                    raise Integrity(f"extraction initialisation inconsistent: {ab}")
                # total horizon, retreat and settle included: the frozen horizon checks (step and latched hold) compare the
                # extraction-relative counter with the value of the frozen setter, so they are given the remaining budget
                X = W.J6.A.P5W.X
                X.set_horizon(int(self._total_horizon) - g["t_handover"])
                ab["frozen_horizon_set_to_remaining_budget"] = {"total": int(self._total_horizon), "retreat_and_settle": g["t_handover"], "remaining": int(self._total_horizon) - g["t_handover"]}
        return r

    def trial6(self, c, stage, faults):
        if self._proxy is None:
            return super().trial6(c, stage, faults)
        real, self.env = self.env, self._proxy                         # frozen code below sees the adapter (or, for clock="absolute", the true counter)
        self._registered = bool(self._go_registered)
        self._sha_at_trial = hashlib.sha256(self.d.qpos.tobytes()).hexdigest()
        try:
            return super().trial6(c, stage, faults)
        finally:
            self._registered, self.env = False, real
            W.J6.A.P5W.X.set_horizon(W.J6.P5["horizon_steps"])            # frozen default restored

    def _stop_and_horizon(self):
        G_ = type(self).step.__globals__
        return G_["Stop"], W.J6.P5["horizon_steps"]

    def _plan_summary(self, a):
        d = ((a.get("trial") or {}).get("dynamic")) or {}
        ch = a.get("chosen") or {}
        return {"outcome": a.get("outcome"), "stages": a.get("stages"), "n_grasps": a.get("n_grasps"), "plans": a.get("plans"), "rollouts": len(a.get("rollouts") or []),
                "chosen_grasp": ch.get("grasp"), "chosen_plan": ch.get("plan"), "algorithm_preflight": ((a.get("trial") or {}).get("preflight") or {}).get("checks"),
                "dynamic": {k: v for k, v in d.items() if k not in ("checkpoints",)}, "checkpoints": d.get("checkpoints"), "planning_s": a.get("planning_s"), "wall_s": a.get("wall_s")}

    # ------------------------------------------------------------ pre-motion: what the frozen reset check does after a retreat (scratch only)
    def scratch_check(self, cfg):
        import mujoco
        t_env0 = int(self.env.timestep)
        res, _ = self.retreat({})                                      # scratch retreat (f047_worker, DynB); the environment is not stepped
        out = {"seed": self.seed, "clock": cfg["clock"], "fake_retreat_steps": cfg["fake_retreat_steps"], "retreat": {k: res.get(k) for k in ("outcome", "steps", "observed_m", "final_arm_clear_m")}}
        if res["outcome"] != "recovered":
            return out, None
        self.d.qpos[:], self.d.qvel[:] = self._settled[0], 0.0           # settled state in this scratch process only, as f047_worker.downstream does
        mujoco.mj_forward(self.m, self.d)
        snap = self.snapshot()                                         # live state before planning
        gr = self.grasps(dict(W.J5.J["grasp_cfg"]))
        gdir = Path(cfg["grasp_dir"])
        (ROOT / gdir).mkdir(parents=True, exist_ok=True)
        (ROOT / gdir / f"seed_{self.seed}.json").write_text(json.dumps(gr, default=float))
        stop_cls, hz = self._stop_and_horizon()
        fake = int(cfg["fake_retreat_steps"])                          # what env.timestep will read after a registered retreat
        self._proxy = SinceHandover(self.env, fake if cfg["clock"] == "relative" else 0, stop_cls, None, fake_now=fake)
        self._go_registered = False                                    # scratch execution
        self._fault, self._fault_n = cfg.get("fault"), 0
        self._gate = {"scratch": True, "snapshot": snap, "live": self.snapshot, "p_settled": self.d.xpos[self.base_bid].copy(), "t_handover": t_env0}
        try:
            a, tr = self.auto46({"grasp_dir": str(gdir)})
        finally:
            self._proxy, self._fault = None, None
        out.update({"fault": cfg.get("fault"), "extraction": self._plan_summary(a), "environment_stepped": int(self.env.timestep) != t_env0, "live_state_across_planning": self._gate.get("at_begin")})
        return out, tr

    # ------------------------------------------------------------ the registered integration attempt
    def integrate(self, cfg):
        t0 = time.time()
        env, d, m = self.env, self.d, self.m
        out = {"seed": self.seed, "clock": cfg["clock"], "phases": {"retreat": None, "handover": None, "planning": None, "extraction": None}, "env_timestep": {"start": int(env.timestep)}}
        if int(env.timestep) != 0:
            out["outcome"] = "not_at_reset_nothing_run"
            return out, None
        p_reset = d.xpos[self.base_bid].copy()
        # 1. registered retreat (frozen F047 through the F047 bring-up backend)
        rt, tr_r = self._retreat_reg({})
        out["phases"]["retreat"] = {k: rt.get(k) for k in ("outcome", "stop_reason", "steps", "move_steps", "commanded_m", "observed_m", "final_arm_clear_m", "final_clear_m", "min_clear_m", "peak", "contacts",
                                                           "hold_drift_m", "final_lateral_m", "final_yaw_rad", "substep")}
        out["phases"]["retreat"]["preflight"] = {k: rt["preflight"].get(k) for k in ("status", "reason", "dir_deg", "target_m", "reset_clear_m")}
        out["env_timestep"]["after_retreat"] = int(env.timestep)
        if rt["outcome"] != "recovered":
            out["outcome"] = "retreat_not_recovered_no_extraction"
            return out, {"retreat_trace": tr_r}
        # 2. handover state (observed, nothing commanded)
        cc = env.robots[0].composite_controller
        ac, bc = cc.part_controllers["right"], cc.part_controllers["base"]
        ids = [m.joint(n).id for n in W.BASE_JOINTS]
        bq, bv = [int(m.jnt_qposadr[j]) for j in ids], [int(m.jnt_dofadr[j]) for j in ids]
        tq = int(m.jnt_qposadr[m.joint("mobilebase0_joint_torso_height").id])
        sha_h = hashlib.sha256(d.qpos.tobytes()).hexdigest()
        snap_h = self.snapshot()                                       # planning snapshot: the physical state every later step is checked against
        q_arm_h, base_q_h, p_settled = d.qpos[self.qadr].copy(), d.qpos[bq].copy(), d.xpos[self.base_bid].copy()
        Rb = d.xmat[self.base_bid].reshape(3, 3)
        hv = {"settled_base_xy": p_settled[:2].tolist(), "base_displacement_from_reset_m": float(np.linalg.norm(p_settled[:2] - p_reset[:2])), "base_yaw_rad": float(np.arctan2(Rb[1, 0], Rb[0, 0])),
              "base_qvel_abs_max": float(np.max(np.abs(d.qvel[bv]))), "arm_qvel_abs_max": float(np.max(np.abs(d.qvel[self.vadr]))), "arm_clear_m": self.arm_clear(d)[0],
              "robot_contacts": self.contacts47(d), "finger_q": d.qpos[self.fq].tolist(), "torso_q": float(d.qpos[tq]),
              "arm_goal_mode_before": ac._goal_update_mode, "arm_goal_pos_base_frame": np.array(ac.goal_pos).tolist(), "base_goal_qvel": np.array(bc.goal_qvel).tolist()}
        # 3. plan from the observed state (kinematics and scratch rollouts only; the environment is not stepped)
        gr = self.grasps(dict(W.J5.J["grasp_cfg"]))
        gdir = Path(cfg["grasp_dir"])
        (ROOT / gdir).mkdir(parents=True, exist_ok=True)
        (ROOT / gdir / f"seed_{self.seed}.json").write_text(json.dumps(gr, default=float))
        hv["grasps"] = {"blocked_at_reset": gr["blocked_at_reset"], "reset_arm_clear_m": gr["reset_arm_clear_m"], "funnel": gr["funnel"], "n_plausible": sum(g["retention_plausible"] for g in gr["grasps"])}
        stop_cls, hz = self._stop_and_horizon()
        total = int(cfg.get("test_total_horizon") or hz)                 # a lower total is a registered test parameter only (it tightens the limit)
        assert total <= hz
        t_h = int(env.timestep)
        self._proxy = SinceHandover(env, t_h if cfg["clock"] == "relative" else 0, stop_cls, total)
        self._go_registered, self._total_horizon = True, total
        self._fault, self._fault_n = cfg.get("fault"), 0
        out["test"] = {"fault": cfg.get("fault"), "total_horizon": total, "frozen_horizon": hz}
        # read-only substep sampler for the extraction (the frozen monitors themselves are per control step and unchanged)
        samp = {"n": 0, "robot_fixture_substeps": 0, "pairs": {}, "base_dev_max_m": 0.0, "torso": [9.0, -9.0], "yaw_dev_max": 0.0}
        tgt = set(self.obj_g["obj"])
        orig = env._update_observables

        def hook(*a_, **k_):
            o = orig(*a_, **k_)
            samp["n"] += 1
            hit = False
            for ct in d.contact[: d.ncon]:
                g1, g2 = int(ct.geom1), int(ct.geom2)
                if (g1 in self.robot) != (g2 in self.robot) and not (g1 in tgt or g2 in tgt):
                    r_, o_ = (g1, g2) if g1 in self.robot else (g2, g1)
                    key = f"{self.gname(r_)}~{self.gname(o_)}"
                    samp["pairs"][key] = samp["pairs"].get(key, 0) + 1
                    hit = True
            samp["robot_fixture_substeps"] += int(hit)
            samp["base_dev_max_m"] = max(samp["base_dev_max_m"], float(np.linalg.norm(d.qpos[bq[:2]] - base_q_h[:2])))
            samp["yaw_dev_max"] = max(samp["yaw_dev_max"], float(abs(d.qpos[bq[2]] - base_q_h[2])))
            samp["torso"] = [min(samp["torso"][0], float(d.qpos[tq])), max(samp["torso"][1], float(d.qpos[tq]))]
            return o
        env._update_observables = hook
        self._gate = {"snapshot": snap_h, "p_settled": p_settled, "t_handover": t_h}
        halted = None
        try:
            a, tr_x = self.auto46({"grasp_dir": str(gdir)})
        except Integrity as e:                                         # raised before any extraction action
            halted = {"kind": "handover_integrity", "reason": str(e)}
        except stop_cls as e:                                          # the total-horizon guard fired outside the frozen stop handling (e.g. during a hold): no further command
            halted = {"kind": "total_horizon", "reason": str(e)}
        finally:
            env._update_observables = orig
            proxy, self._proxy = self._proxy, None
            self._fault = None
        t_ret = int(env.timestep)
        out["stopped_state"] = {"true_env_timestep_at_return": t_ret, "steps_issued_by_extraction_code": proxy.log["steps"], "last_action": proxy.log["last_action"], "backstop_guard_fired": proxy.log["guard_fired"],
                                "arm_qvel_abs_max": float(np.max(np.abs(d.qvel[self.vadr]))), "base_qvel_abs_max": float(np.max(np.abs(d.qvel[bv]))), "robot_contacts": self.contacts47(d),
                                "clear_m": {k: v[0] for k, v in self.clear47(d).items()}, "arm_clear_m": self.arm_clear(d)[0], "finger_q": d.qpos[self.fq].tolist(),
                                "base_displacement_from_settled_m": float(np.linalg.norm(d.qpos[bq[:2]] - base_q_h[:2])), "arm_joint_displacement_from_handover_rad": float(np.max(np.abs(d.qpos[self.qadr] - q_arm_h)))}
        out["counters"] = {"reset": {"true": 0}, "after_retreat_and_settle": {"true": t_h}, "handover": {"true": t_h, "relative": 0}, "extraction_begin": self._gate.get("at_begin"),
                           "end": {"true": int(env.timestep), "relative": int(env.timestep) - t_h}, "total_horizon": total, "true_counter_within_total_horizon": int(env.timestep) <= total, "extraction_steps_taken": int(env.timestep) - t_h}
        hv["gate"] = self._gate.get("at_begin")
        if halted is not None:
            hv["first_extraction_actions"] = proxy.actions
            out["phases"]["handover"] = hv
            out["phases"]["extraction"] = {"executed_registered": int(env.timestep) > t_h, "halted": halted, "substep": samp, "env_timestep_end": int(env.timestep)}
            out["env_timestep"]["end"] = int(env.timestep)
            out["outcome"] = "halted:" + halted["kind"]
            out["placement_attempted"], out["retry"], out["wall_s"] = False, False, round(time.time() - t0, 1)
            return out, {"retreat_trace": tr_r}
        ps = self._plan_summary(a)
        hv.update({"state_unchanged_from_handover_to_first_extraction_step": getattr(self, "_sha_at_trial", None) == sha_h, "env_steps_during_planning": 0 if getattr(self, "_sha_at_trial", None) == sha_h else None,
                   "base_drift_reference_xy": None if not hasattr(self, "base0") else np.asarray(self.base0)[:2].tolist(),
                   "base_drift_reference_equals_settled_pose": bool(hasattr(self, "base0") and np.allclose(np.asarray(self.base0)[:2], p_settled[:2], atol=1e-9)),
                   "first_extraction_actions": proxy.actions, "arm_goal_mode_after": ac._goal_update_mode})
        if tr_x:
            f = tr_x[0]
            hv["first_extraction_step"] = {"phase": f["phase"], "t_env": f["t_env"], "arm_joint_change_rad": float(np.max(np.abs(np.array(f["q"]) - q_arm_h))), "base_drift_m": f["base_drift_m"],
                                           "arm_clear_m": f["arm_clear_m"], "pos_err_m": f["pos_err_m"], "action_dpos": f["action_dpos"], "action_drot": f["action_drot"], "grip": f["grip"]}
        out["phases"]["handover"] = hv
        out["phases"]["planning"] = {k: ps[k] for k in ("outcome", "stages", "n_grasps", "plans", "rollouts", "chosen_grasp", "chosen_plan", "algorithm_preflight", "planning_s")}
        dy = ps["dynamic"]
        ext = {"executed_registered": bool(tr_x) and int(env.timestep) > t_h, "outcome": ps["outcome"], "dynamic": dy, "checkpoints": ps["checkpoints"], "substep": samp,
               "extraction_steps": dy.get("steps"), "total_steps_with_retreat": None if dy.get("steps") is None else dy["steps"] + rt["steps"], "env_timestep_end": int(env.timestep)}
        if tr_x:
            order = [t["phase"] for t in tr_x]
            ext["phase_boundaries"] = [{"phase": ph, "first_relative": tr_x[order.index(ph)]["t_env"], "first_true": tr_x[order.index(ph)]["t_env"] + t_h, "steps": order.count(ph)} for ph in sorted(set(order), key=order.index)]
            ext["trace_summary"] = {"max_base_drift_m": max(t["base_drift_m"] for t in tr_x), "min_arm_clear_m": min(t["arm_clear_m"] for t in tr_x), "max_te_m": max(t["te_m"] for t in tr_x),
                                    "max_pos_err_m": max(t["pos_err_m"] for t in tr_x), "max_rot_err_rad": max(t["rot_err_rad"] for t in tr_x), "robot_fixture_contact_steps": sum(bool(t["robot_fixture_contacts"]) for t in tr_x),
                                    "min_joint_margin_rad": min(min(t["joint_margins"]) for t in tr_x), "phases": sorted({t["phase"] for t in tr_x}, key=[t["phase"] for t in tr_x].index)}
        out["phases"]["extraction"] = ext
        out["env_timestep"]["end"] = int(env.timestep)
        out["outcome"] = ps["outcome"]
        out["placement_attempted"], out["retry"], out["wall_s"] = False, False, round(time.time() - t0, 1)
        return out, {"retreat_trace": tr_r, "extraction_trace": tr_x}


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
                g = Integ(req["seed"], "measuring_cup")
            elif req["op"] == "close":
                proto.write(json.dumps({"ok": True, "result": None}) + "\n")
                break
            elif req["op"] in ("scratch_check", "integrate"):
                res, tr = getattr(g, req["op"])(req.get("config", {}))
                if tr is not None and req.get("trace_path"):
                    Path(req["trace_path"]).write_text(json.dumps(tr, default=float))
            else:
                raise ValueError(req["op"])
            proto.write(json.dumps({"ok": True, "result": res}, default=float) + "\n")
        except Exception:
            proto.write(json.dumps({"ok": False, "error": traceback.format_exc()}) + "\n")
    if g is not None:
        g.env.close()


if __name__ == "__main__":
    main()
