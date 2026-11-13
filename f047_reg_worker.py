#!/usr/bin/env python3
"""F047 registered-environment bring-up of the base retreat (evaluation-only, uncommitted). RETREAT ONLY: no grasp, extraction or placement.

  python f047_reg_worker.py    JSON-lines protocol: init {seed}, <op> {config}, close      (robocasa env, Python 3.11)

Imports the UNCHANGED F047 scratch candidate (f047_worker.py) and runs its retreat (preflight, command law, monitors, stop logic:
Retreat.retreat / _move47, not copied) with the scratch dynamics object replaced by RegDyn, which sends each command through
env.step as a base-mode action. A read-only hook on the environment's per-substep observable update samples contacts,
clearances and base velocity at every physics substep.

Ops
  interface   no environment step: action layout, base forward/side/yaw mapping, base-frame arm hold, gripper and torso elements,
              base-drift reference code path. Controller functions are called; the simulation is not advanced.
  stubtest    no environment step: env.step is replaced by a stub that only fires the substep hook, to exercise this file's code.
  bringup     ONE registered retreat. If it completes: the manipulation references are taken exactly as the frozen `begin` takes
              them (base-drift reference = settled base pose) and `hold_steps` zero-delta arm-mode steps are run through the
              UNCHANGED frozen monitored step (act / observe / check) to show the normal monitors run from the settled pose.
"""
import hashlib
import importlib.util
import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("f047_worker", ROOT / "f047_worker.py")
W = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(W)

REG = {"hold_steps": 10}


class RegDyn:
    """Same interface as f047_worker.DynB, backed by the registered environment (env.step, base mode)."""

    def __init__(self, g):
        self.g, self.m, self.d = g, g.m, g.d
        env, m = g.env, g.m
        self.nsub = int(round(env.control_timestep / env.model_timestep))
        ids = [m.joint(n).id for n in W.BASE_JOINTS]
        self.bq, self.bv = [int(m.jnt_qposadr[j]) for j in ids], [int(m.jnt_dofadr[j]) for j in ids]
        tj = m.joint("mobilebase0_joint_torso_height").id
        self.tq = int(m.jnt_qposadr[tj])
        r = env.robots[0]
        self.arm_act = np.array(r._ref_actuators_indexes_dict["right"])
        self.split = {k: list(v) for k, v in r.composite_controller._action_split_indexes.items()}
        self.sat, self.acc_sub, self.steps, self.samples = 0, 0.0, [], []
        self.v_last = self.d.qvel[self.bv[:2]].copy()
        self.info = {"backend": "registered environment (env.step)", "substeps": self.nsub, "model_timestep": float(env.model_timestep), "action_split": self.split,
                     "lite_physics": bool(getattr(env, "lite_physics", False)), "env_timestep_at_start": int(env.timestep)}
        self._orig = env._update_observables

        def hook(*a, **k):
            out = self._orig(*a, **k)
            self._sample()
            return out
        env._update_observables = hook

    def release(self):
        self.g.env._update_observables = self._orig

    def _sample(self):                                                   # read-only, once per physics substep
        g, d = self.g, self.d
        v = d.qvel[self.bv[:2]].copy()
        con = g.contacts47(d)
        tau = d.ctrl[self.arm_act]
        cr = self.m.actuator_ctrlrange[self.arm_act]
        self.samples.append({"acc": float(np.linalg.norm(v - self.v_last)) / float(self.m.opt.timestep), "con": con, "clear": {k: x[0] for k, x in g.clear47(d).items()},
                             "torso": float(d.qpos[self.tq]), "yaw_q": float(d.qpos[self.bq[2]]), "speed": float(np.linalg.norm(v)), "base_q": d.qpos[self.bq[:2]].tolist(), "finger_q": d.qpos[g.fq].tolist(), "sat": bool(np.any(tau <= cr[:, 0]) or np.any(tau >= cr[:, 1]))})
        self.v_last = v

    def hold_goal(self):
        pass                                                             # in base mode the registered arm controller keeps its goal in the base frame itself

    def step_base(self, cmd, grip=-1.0):
        a = np.zeros(12)
        a[self.split["right_gripper"][0]] = grip
        b0 = self.split["base"][0]
        a[b0:b0 + 3] = cmd
        a[-1] = 1.0                                                      # base mode
        self.samples = []
        self.g.env.step(a)
        S = self.samples
        seen = {}
        for s in S:
            for x in s["con"]:
                seen[(x[0], x[1])] = min(x[2], seen.get((x[0], x[1]), 9.0))
        self.acc_sub = max([s["acc"] for s in S], default=0.0)
        self.sat += sum(s["sat"] for s in S)
        self.steps.append({"n_samples": len(S), "zero_cmd": bool(not np.any(cmd)), "acc_sub": self.acc_sub, "contact_substeps": sum(bool(s["con"]) for s in S),
                           "min_clear": {k: min(s["clear"][k] for s in S) for k in S[0]["clear"]} if S else {},
                           "torso": [min(s["torso"] for s in S), max(s["torso"] for s in S)] if S else None, "action": a.tolist(),
                           "speed_sub": [min(s["speed"] for s in S), max(s["speed"] for s in S)] if S else None, "speed_end": S[-1]["speed"] if S else None, "base_q_end": S[-1]["base_q"] if S else None,
                           "yaw_q": [min(s["yaw_q"] for s in S), max(s["yaw_q"] for s in S)] if S else None, "finger_q_end": S[-1]["finger_q"] if S else None})
        return [[x, y, round(v, 6)] for (x, y), v in seen.items()]


class Reg(W.Retreat):
    def _sha(self):
        return hashlib.sha256(self.d.qpos.tobytes()).hexdigest()

    # ------------------------------------------------------------ interface (no environment step)
    def interface(self, cfg):
        import mujoco
        m, d, env = self.m, self.d, self.env
        self.prep()
        self.groups47()
        r = env.robots[0]
        cc = r.composite_controller
        t0, time0, sha0, ctrl0 = int(env.timestep), float(env.sim.data.time), self._sha(), d.ctrl.copy()
        out = {"seed": self.seed, "action_dim": int(r.action_dim), "action_split": {k: list(v) for k, v in cc._action_split_indexes.items()},
               "part_controllers": {k: type(v).__name__ for k, v in cc.part_controllers.items()},
               "actuators": {k: [m.actuator(int(i)).name for i in v] for k, v in r._ref_actuators_indexes_dict.items() if len(v)},
               "substeps_per_step": int(round(env.control_timestep / env.model_timestep)), "lite_physics": bool(getattr(env, "lite_physics", False))}
        bc, ac = cc.part_controllers["base"], cc.part_controllers["right"]
        out["base"] = {"forward_joint_reversed": bool(bc._check_forward_joint_reversed()), "actuator_min": np.array(bc.actuator_min).tolist(), "actuator_max": np.array(bc.actuator_max).tolist(), "cases": []}
        for base in ([0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1], [-0.15, 0.05, 0.0], [0, 0, 0]):
            a = cc.create_action_vector({"base": np.array(base, float), "right_gripper": np.array([-1.0]), "base_mode": 1.0})
            cc.set_goal(a.copy())
            o = cc.run_controller(r._enabled_parts)
            out["base"]["cases"].append({"base_action": base, "action": a.tolist(), "base_actuator_output": np.array(o["base"]).tolist(), "arm_goal_mode": ac._goal_update_mode,
                                         "gripper_output": np.array(o["right_gripper"]).tolist(), "torso_output": np.array(o["torso"]).tolist()})
        # gripper element: what the scratch model commands for the same input (open, -1)
        dyn = W.DynB(self)
        gr = r.gripper["right"]
        out["gripper"] = {"controller_output_for_minus1": out["base"]["cases"][-1]["gripper_output"], "scratch_ctrl_for_minus1": (dyn.gbias + dyn.gweight * np.clip(dyn.cur0 + np.array([-1.0, 1.0]) * dyn.gspeed * -1.0, -1, 1)).tolist(),
                          "current_action_at_reset": np.array(gr.current_action).tolist(), "finger_q": d.qpos[self.fq].tolist()}
        # torso element: zero action -> position hold at the current height
        tc = cc.part_controllers["torso"]
        out["torso"] = {"controller": type(tc).__name__, "q": float(d.qpos[m.jnt_qposadr[m.joint("mobilebase0_joint_torso_height").id]]), "goal_qpos": np.array(getattr(tc, "goal_qpos", [np.nan])).tolist(),
                        "output_for_zero_action": out["base"]["cases"][-1]["torso_output"], "joint_frictionloss": float(m.dof_frictionloss[m.jnt_dofadr[m.joint("mobilebase0_joint_torso_height").id]]),
                        "scratch_model": "held fixed"}
        # arm hold in the base frame: torque unchanged when the base is displaced kinematically (goal moves with the base)
        vi = np.array(ac.qvel_index)
        tau0 = np.array(cc.run_controller(r._enabled_parts)["right"]) - d.qfrc_bias[vi]
        goal = np.array(ac.goal_pos).copy()
        q0 = d.qpos.copy()
        d.qpos[dyn.bq[0]] -= 0.01
        d.qpos[dyn.bq[1]] += 0.005
        mujoco.mj_forward(m, d)
        tau1 = np.array(cc.run_controller(r._enabled_parts)["right"]) - d.qfrc_bias[vi]
        d.qpos[:] = q0
        mujoco.mj_forward(m, d)
        d.ctrl[:] = ctrl0
        out["arm_hold"] = {"origin_site": f"{ac.naming_prefix}{ac.part_name}_center", "input_ref_frame": ac.input_ref_frame, "goal_mode_in_base_mode": "desired",
                           "torque_minus_bias_at_reset_max": float(np.max(np.abs(tau0))), "torque_minus_bias_after_kinematic_base_shift_max": float(np.max(np.abs(tau1))),
                           "torque_change_max": float(np.max(np.abs(tau1 - tau0))), "goal_in_base_frame_unchanged": bool(np.allclose(goal, ac.goal_pos)),
                           "world_fixed_goal_would_add_N": float(np.linalg.norm(np.array(ac.kp[:3]) * np.array([0.005, 0.01, 0.0])))}
        step_g = type(self).step.__globals__
        out["base_drift_monitor"] = {"stop_m": step_g["E1"]["base_drift_stop_m"], "reference": "self.base0, set to the current base position by begin(); observe() reports |base_xy - base0_xy| every step",
                                     "step_defined_in": step_g["__file__"].split("/")[-1] if "__file__" in step_g else None}
        out["unchanged"] = {"env_timestep": [t0, int(env.timestep)], "sim_time": [time0, float(env.sim.data.time)], "qpos_sha_equal": sha0 == self._sha()}
        return out, None

    # ------------------------------------------------------------ the retreat through the registered environment
    def _retreat_reg(self, cfg, stub=False):
        env = self.env
        t_env0, sha0 = int(env.timestep), self._sha()
        made = []

        def factory(g):
            made.append(RegDyn(g))
            return made[-1]
        real_step, W.DynB_saved = env.step, W.DynB
        if stub:
            env.step = lambda a: [env._update_observables() for _ in range(int(round(env.control_timestep / env.model_timestep)))]
        W.DynB = factory
        try:
            res, tr = self.retreat(cfg)
        finally:
            W.DynB = W.DynB_saved
            if stub:
                env.step = real_step
            for x in made:
                x.release()
        res["backend"] = "stub (no physics)" if stub else "registered environment"
        res["env_timestep"] = [t_env0, int(env.timestep)]
        res["qpos_sha_unchanged"] = sha0 == self._sha()
        if made:
            S, move_n = made[0].steps, res.get("move_steps") or 0
            mv, af = S[:move_n], S[move_n:]
            keys = list(S[0]["min_clear"]) if S and S[0]["min_clear"] else []
            res["substep"] = {"samples_per_step": sorted({s["n_samples"] for s in S}), "physics_substeps_sampled": sum(s["n_samples"] for s in S),
                              "contact_substeps": sum(s["contact_substeps"] for s in S), "peak_accel_move_mps2": max([s["acc_sub"] for s in mv], default=None),
                              "peak_decel_after_move_mps2": max([s["acc_sub"] for s in af], default=None), "min_clear_m": {k: min(s["min_clear"][k] for s in S) for k in keys},
                              "torso_range_m": [min(s["torso"][0] for s in S), max(s["torso"][1] for s in S)] if S and S[0]["torso"] else None,
                              "first_action": S[0]["action"] if S else None, "max_abs_base_action": float(max(np.max(np.abs(np.array(s["action"])[7:10])) for s in S)) if S else None}
        if made and tr is not None:
            tr["substep_steps"] = made[0].steps                         # per control step: substep-resolution acceleration, speed range, clearances, torso, yaw, fingers
        return res, tr

    def stubtest(self, cfg):
        res, tr = self._retreat_reg(cfg.get("retreat", {}), stub=True)
        return res, tr

    def bringup(self, cfg):
        cfg = {**REG, **cfg}
        env, d = self.env, self.d
        p_reset = d.xpos[self.base_bid].copy()
        res, tr = self._retreat_reg(cfg.get("retreat", {}))
        out = {"seed": self.seed, "retreat": res, "handover": None}
        if res["outcome"] != "recovered":
            out["after_stop"] = {"env_timestep": int(env.timestep), "extraction_started": False, "retry": False}   # stopped recovery state: nothing further is commanded
            return out, tr
        # references exactly as the frozen begin() takes them at the start of manipulation (begin itself needs an extraction plan, which is not made here)
        b = self.obj_bid["obj"]
        self.dry, self.x, self.t = False, d, int(env.timestep)
        self.trace, self.cps, self.phases, self.over, self.rel0 = [], [], [], {"te": 0, "rot": 0, "pads": 0}, None
        self.cup0, self.cup_low0, self.base0 = d.xpos[b].copy(), float(self.verts(d)[:, 2].min()), d.xpos[self.base_bid].copy()
        G_ = type(self).step.__globals__
        free, Stop = G_["FREE"][0], G_["Stop"]
        q0 = d.qpos[self.qadr].copy()
        e, Re = self.eef(d).copy(), self.eef_R(d).copy()
        rows, stop = [], None
        try:
            for _ in range(cfg["hold_steps"]):                           # zero-delta arm-mode steps through the UNCHANGED frozen monitored step
                r = self.step(np.zeros(3), np.zeros(3), -1.0, free, e, Re, (e, e), Re, monitor=True)
                rows.append({"t_env": r["t_env"], "base_drift_m": r["base_drift_m"], "arm_clear_m": r["arm_clear_m"], "robot_fixture_contacts": r["robot_fixture_contacts"],
                             "min_joint_margin_rad": float(min(r["joint_margins"])), "cup_shift_m": r["cup_shift_m"], "pos_err_m": r["pos_err_m"],
                             "arm_joint_dev_rad": float(np.max(np.abs(d.qpos[self.qadr] - q0)))})
        except Stop as s:
            stop = str(s)
        out["handover"] = {"hold_steps_run": len(rows), "monitor_stop": stop, "phase": free, "base0_is_settled_pose": True,
                           "base_drift_vs_settled_max_m": max([r["base_drift_m"] for r in rows], default=None),
                           "base_drift_vs_reset_m": float(np.linalg.norm(d.xpos[self.base_bid][:2] - p_reset[:2])), "base_drift_stop_m": G_["E1"]["base_drift_stop_m"],
                           "arm_clear_min_m": min([r["arm_clear_m"] for r in rows], default=None), "free_clear_stop_m": G_["E1"]["free_clear_stop_m"],
                           "arm_joint_dev_after_mode_switch_max_rad": max([r["arm_joint_dev_rad"] for r in rows], default=None),
                           "eef_hold_error_max_m": max([r["pos_err_m"] for r in rows], default=None), "rows": rows, "env_timestep_end": int(env.timestep)}
        return out, tr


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
                g = Reg(req["seed"], "measuring_cup")
            elif req["op"] == "close":
                proto.write(json.dumps({"ok": True, "result": None}) + "\n")
                break
            elif req["op"] in ("interface", "stubtest", "bringup"):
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
