#!/usr/bin/env python3
"""F052 registered verification of the EXPERIMENTAL achieved-pose protective hold (evaluation-only, uncommitted).

  python f052_reg_worker.py    JSON-lines protocol: init {seed}, preflight52 {}, protect_reg {config}, close

Imports the UNCHANGED f052_worker.py (and through it F051, F048, F047, F046, ...). Nothing frozen is edited or copied.
Retreat, handover gate, relative clock, total horizon, registered extraction and fault injection are
f048_worker.Integ.integrate with the F051 rollout exemption, called as they are.

EXPERIMENTAL EXCEPTION to the frozen policy "hard stop: no further command" (not a safety-contract change):
  the frozen latched_stop() classifies the stop and returns its unchanged summary (class "hard", original reason). Only
  then, in the executed registered trial, this wrapper latches the achieved hand pose and commands a hold at it through the
  frozen executor step and the registered controller interface (the same call the frozen soft-stop latched hold uses:
  arm-mode action, zero base and torso elements, gripper command unchanged, command clipped as in the frozen hold).
  No frozen monitor is bypassed: the frozen hard-rule hold monitor (contact, robot-cup contact, joint margin, clearance,
  base drift) is evaluated on every hold step and recorded, together with pad contact, in-hand motion and cup clearance;
  a violation is RECORDED and does not end the hold (ending it would be the passive behaviour under test).
  The hold ends when BOTH the frozen hold-settle criteria and the stricter diagnostic criterion (every arm joint speed
  below 0.001 rad/s for five consecutive control steps) are met -> stopped_and_settled; or at the frozen hold limit of 120
  steps or the true total horizon -> stopped_unsettled. No retry, no replanning, no resumption, no placement.
  After the hold ends the simulator is observed with NO new command (the F051 passive-observation mechanism) to the end
  of a 60-period window, so the window equals the F051 passive reference and the F052 scratch runs.

Every physics substep is sampled read-only: the live state is read into a scratch MjData and forwarded there; the live
simulation state is never written.
"""
import importlib.util
import json
import os
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("f052_worker", ROOT / "f052_worker.py")
X52 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(X52)
X51, X8, W, EW = X52.X51, X52.X8, X52.W, X52.EW

R52 = {"window_periods": 60, "strict_joint_speed_radps": 0.001, "strict_consecutive_steps": 5}


class RegProtect(X52.Protect):
    _reg52 = None
    _h52 = None
    _watch = None

    # ------------------------------------------------------------ hook: frozen classification first, then the experimental hold
    def latched_stop(self, reason, grip):
        out = super().latched_stop(reason, grip)                       # frozen: class and reason; hard -> "no further command issued"
        if self._reg52 is not None and self._h52 is None and out["class"] == "hard" and not self.dry and self._registered and not self._selecting and self._proxy is not None:
            try:
                self._h52 = self.hold52(reason, grip, dict(out))
            except Exception:                                          # a wrapper fault must not disturb the frozen return path
                self._h52 = {"error": traceback.format_exc()}
        return out

    # ------------------------------------------------------------ read-only substep sampling
    def _mkwatch(self):
        import mujoco
        m, d = self.m, self.d
        ds = mujoco.MjData(m)
        spec = mujoco.mjtState.mjSTATE_INTEGRATION
        buf = np.zeros(mujoco.mj_stateSize(m, spec))
        tq = int(m.jnt_qposadr[m.joint("mobilebase0_joint_torso_height").id])
        ids = [m.joint(n).id for n in W.BASE_JOINTS]
        bq, bv = [int(m.jnt_qposadr[j]) for j in ids], [int(m.jnt_dofadr[j]) for j in ids]
        cc = self.env.robots[0].composite_controller.part_controllers["right"]
        amin, amax = np.array(cc.actuator_min, float), np.array(cc.actuator_max, float)
        w = SimpleNamespace(states=[], applied=[], amin=amin, amax=amax, cc=cc)

        def state():
            mujoco.mj_getState(m, d, buf, spec)                         # read the live state ...
            mujoco.mj_setState(m, ds, buf, spec)                        # ... into the scratch data (as the frozen Dyn.snapshot/restore do)
            mujoco.mj_forward(m, ds)
            b = self.obj_bid["obj"]
            e, Re = ds.site_xpos[self.site].copy(), ds.site_xmat[self.site].reshape(3, 3).copy()
            cp, cR = ds.xpos[b].copy(), ds.xmat[b].reshape(3, 3).copy()
            r0 = getattr(self, "rel0", None)
            rel = (Re.T @ (cp - e), Re.T @ cR)
            rob_fix, cup_fix = [], []
            for ct in ds.contact[: ds.ncon]:
                g1, g2 = int(ct.geom1), int(ct.geom2)
                r1, r2, t1, t2 = g1 in self.robot, g2 in self.robot, g1 in self.tgt, g2 in self.tgt
                if (r1 and r2) or ((r1 or r2) and (t1 or t2)):
                    continue
                if r1 or r2:
                    rob_fix.append(f"{self.gname(g1 if r1 else g2)}~{self.gname(g2 if r1 else g1)}")
                elif t1 != t2:
                    cup_fix.append(self.gname(g2 if t1 else g1))
            c47 = self.clear47(ds)
            w.states.append({"time": float(ds.time), "eef": e.tolist(), "q": ds.qpos[self.qadr].tolist(), "qd": ds.qvel[self.vadr].tolist(),
                             "arm_clear_m": float(self.arm_clear(ds)[0]), "cup_clear_m": float(self.obj_clear(ds)[0]), "link0_clear_m": float(c47["link0"][0]), "mobile_base_clear_m": float(c47["mobile_base"][0]),
                             "pads": len(self._pads(ds)), "cup_pos": cp.tolist(), "cup_shift_m": None if r0 is None else float(np.linalg.norm(rel[0] - r0[0])),
                             "cup_rot_rad": None if r0 is None else X51._angle(rel[1] @ r0[1].T), "robot_fixture": rob_fix, "cup_fixture": sorted(set(cup_fix)),
                             "finger_q": ds.qpos[self.fq].tolist(), "base_q": ds.qpos[bq].tolist(), "base_qd_abs_max": float(np.max(np.abs(ds.qvel[bv]))), "torso_q": float(ds.qpos[tq]), "_R": Re})

        def substep():                                                 # called after each physics substep of the live simulation
            c = d.ctrl[self._arm_act].copy()
            w.applied.append({"ctrl": c.tolist(), "saturated": bool(np.any((c <= amin) | (c >= amax))), "ctrl_gripper": d.ctrl[self._grip_act].tolist(), "ctrl_base": d.ctrl[self._base_act].tolist(),
                              "qacc": d.qacc[self.vadr].tolist()})
            state()
        w.state, w.substep = state, substep
        return w

    # ------------------------------------------------------------ the experimental protective hold (registered)
    def hold52(self, reason, grip, frozen_summary):
        import mujoco
        E, E1 = EW.E1E, EW.E1
        cfg = self._reg52
        real, d, m = self._proxy._e, self.d, self.m
        total = int(self._total_horizon)
        pL, RL = self.eef(d).copy(), self.eef_R(d).copy()
        last = self.trace[-1]
        free = last["phase"] in EW.M.FREE
        carried = self.rel0 is not None
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        mujoco.mj_jacSite(m, d, jp, jr, self.site)                      # reads the live state; writes only jp, jr
        v0 = jp @ d.qvel
        u = v0 / max(np.linalg.norm(v0), 1e-12)
        w = self._watch = self._mkwatch()
        w.state()                                                      # the stop boundary
        boundary = {"reason": reason, "frozen_stop_summary": frozen_summary, "stop_phase": last["phase"], "stop_k": last["k"], "grip": float(grip), "free_phase": bool(free), "carried": bool(carried),
                    "true_env_timestep": int(real.timestep), "relative_env_timestep": int(self.env.timestep), "trace_rows": len(self.trace),
                    "hand_velocity_mps": v0.tolist(), "hand_speed_mps": float(np.linalg.norm(v0)), "hazard_direction": u.tolist(),
                    "hazard_direction_definition": "unit hand velocity at the stop boundary (the fault is injected, so the hazard is taken to lie along the motion that was being executed)",
                    "eef": pL.tolist(), "qd_arm": d.qvel[self.vadr].tolist(), "qd_arm_abs_max": float(np.max(np.abs(d.qvel[self.vadr]))),
                    "ctrl_arm": d.ctrl[self._arm_act].tolist(), "ctrl_gripper": d.ctrl[self._grip_act].tolist(), "ctrl_base": d.ctrl[self._base_act].tolist(),
                    "arm_clear_m": float(self.arm_clear(d)[0]), "arm_pair": self.arm_clear(d)[1], "cup_clear_m": float(self.obj_clear(d)[0]), "pads": sorted(self._pads(d)),
                    "arm_goal_pos_before_hold": np.array(w.cc.goal_pos).tolist(), "arm_goal_mode": w.cc._goal_update_mode, "torque_limits": [w.amin.tolist(), w.amax.tolist()], "sim_time": float(d.time),
                    "frozen_horizon_remaining_relative": int(E["horizon_steps"]), "total_horizon": total}
        orig = real._update_observables

        def hook(*a, **k):
            o = orig(*a, **k)
            w.substep()
            return o
        rows, viol, soft, actions = [], [], [], []
        frozen_at, strict_at, quiet, slow, end = None, None, 0, 0, None
        pp, qp = pL.copy(), d.qpos[self.qadr].copy()
        real._update_observables = hook
        try:
            for i in range(int(E["hold_max_steps"])):
                if int(real.timestep) >= total or int(self.env.timestep) >= E["horizon_steps"]:
                    end = "total horizon reached during the protective hold: no further command"
                    break
                p, R = self.eef(d), self.eef_R(d)
                dp, dr = pL - p, EW.axis_angle(RL @ R.T)
                n1, n2 = float(np.linalg.norm(dp)), float(np.linalg.norm(dr))
                if n1 > E["cmd_max_m"]:
                    dp = dp / n1 * E["cmd_max_m"]
                if n2 > E["cmd_max_rad"]:
                    dr = dr / n2 * E["cmd_max_rad"]
                try:
                    r = self.step(dp, dr, grip, EW.HOLD, pL, RL, (pL, pL), RL, monitor=False)   # frozen executor step -> registered env.step
                except EW.M.Stop as s:
                    end = f"stop raised by the frozen step during the protective hold: {s}"
                    break
                a = np.array(self._proxy.log["last_action"]["action"])
                actions.append(a.tolist())
                hv = self.hold_check(r, free)                           # frozen hard rules, live state
                r["hold_checked"], r["hold_violation"], r["f052_experimental_protective_hold"] = True, hv, True
                sv = []
                if carried:
                    if len(r["pads"]) < 2:
                        sv.append(f"pad contact lost {r['pads']}")
                    if r["grasp_drift_rad"] is not None and r["grasp_drift_rad"] > E1["slip_rot_stop_rad"]:
                        sv.append(f"in-hand rotation {r['grasp_drift_rad']} rad")
                    if r["grasp_drift_m"] is not None and r["grasp_drift_m"] > E1["slip_stop_m"]:
                        sv.append(f"in-hand shift {r['grasp_drift_m']} m")
                    if r["cup_clear_m"] < E1["near_clear_stop_m"]:
                        sv.append(f"carried-cup clearance {r['cup_clear_m']} m")
                if hv:
                    viol.append({"hold_step": i + 1, "violation": hv})
                if sv:
                    soft.append({"hold_step": i + 1, "violations": sv})
                e, q = np.array(r["eef"]), np.array(r["q"])
                disp, hs, js = float(np.linalg.norm(e - pL)), float(np.linalg.norm(e - pp)), float(np.max(np.abs(q - qp)))
                pp, qp = e, q
                qdmax = float(np.max(np.abs(d.qvel[self.vadr])))
                quiet = quiet + 1 if (hs < E["settle_hand_step_m"] and js < E["settle_joint_step_rad"] and disp < E["settle_disp_m"]) else 0
                slow = slow + 1 if qdmax < cfg["strict_joint_speed_radps"] else 0
                if frozen_at is None and i + 1 >= E["hold_min_steps"] and quiet >= E["settle_steps"]:
                    frozen_at = i + 1
                if strict_at is None and slow >= cfg["strict_consecutive_steps"]:
                    strict_at = i + 1
                map_ok = bool(np.all(a[7:11] == 0.0) and a[11] == -1.0 and a[6] == grip)
                rows.append({"hold_step": i + 1, "true_env_timestep": int(real.timestep), "relative_env_timestep": int(self.env.timestep), "disp_from_latched_m": disp, "hand_step_m": hs, "joint_step_rad": js,
                             "qd_arm_abs_max": qdmax, "cmd_m": min(n1, E["cmd_max_m"]), "cmd_rad": min(n2, E["cmd_max_rad"]), "quiet": quiet, "slow": slow, "hold_violation": hv, "soft_violations": sv,
                             "arm_clear_m": r["arm_clear_m"], "cup_clear_m": r["cup_clear_m"], "pads": r["pads"], "grasp_drift_m": r["grasp_drift_m"], "grasp_drift_rad": r["grasp_drift_rad"],
                             "joint_margin_min_rad": float(min(r["joint_margins"])), "base_drift_m": r["base_drift_m"], "robot_fixture_contacts": r["robot_fixture_contacts"], "grip": r["grip"],
                             "action_base_torso_zero_arm_mode_grip_unchanged": map_ok})
                if not map_ok:
                    end = "action mapping check failed: no further command"
                    break
                if frozen_at is not None and strict_at is not None:
                    end = "frozen hold-settle criteria and strict velocity criterion both met"
                    break
            else:
                end = "hold step limit reached"
        finally:
            real._update_observables = orig
        settled = frozen_at is not None and strict_at is not None
        return {"boundary": boundary, "latched_eef": pL.tolist(), "hold_steps": len(rows), "hold_end": end,
                "frozen_hold_settle": {"met": frozen_at is not None, "at_hold_step": frozen_at, "criteria": {k: E[k] for k in ("hold_min_steps", "settle_steps", "settle_hand_step_m", "settle_joint_step_rad", "settle_disp_m")}},
                "strict_velocity_settle": {"met": strict_at is not None, "at_hold_step": strict_at, "criteria": {"arm_joint_speed_below_radps": cfg["strict_joint_speed_radps"], "consecutive_control_steps": cfg["strict_consecutive_steps"]}},
                "terminal_state": "stopped_and_settled" if settled else "stopped_unsettled",
                "hard_rule_violations_during_hold": viol, "other_monitor_violations_during_hold": soft, "hold_actions": actions,
                "true_env_timestep_at_hold_end": int(real.timestep), "relative_env_timestep_at_hold_end": int(self.env.timestep), "substeps_sampled_in_hold": len(w.applied),
                "max_disp_from_latched_m": max((x["disp_from_latched_m"] for x in rows), default=None), "final_disp_from_latched_m": rows[-1]["disp_from_latched_m"] if rows else None,
                "max_cmd_m": max((x["cmd_m"] for x in rows), default=None), "hold_rows": rows, "retry": False, "resumed": False, "replanned": False, "placement": False}

    def _passive52(self, periods):
        """The F051 passive-observation mechanism: the registered simulator advances with NO new policy action."""
        env, w = self.env, self._watch
        nsub = int(round(env.control_timestep / env.model_timestep))
        zero = np.zeros(env.action_dim)                                  # never used as a goal: policy_step=False does not call set_goal
        t0 = int(env.timestep)
        for _ in range(periods):
            for _ in range(nsub):
                if env.lite_physics:
                    env.sim.step1()
                else:
                    env.sim.forward()
                env._pre_action(zero, False)                             # controllers run on their EXISTING goals; no goal is set
                if env.lite_physics:
                    env.sim.step2()
                else:
                    env.sim.step()
                w.substep()
        return {"periods": periods, "env_timestep_unchanged": int(env.timestep) == t0}

    # ------------------------------------------------------------ ops
    def protect_reg(self, cfg):
        self._acts()
        self._reg52 = {"strict_joint_speed_radps": float(cfg.get("strict_joint_speed_radps", R52["strict_joint_speed_radps"])), "strict_consecutive_steps": int(cfg.get("strict_consecutive_steps", R52["strict_consecutive_steps"]))}
        self._h52, self._watch = None, None
        try:
            out, tr = self.integrate({k: v for k, v in cfg.items() if k in ("clock", "grasp_dir", "fault")})      # frozen F048 path with the F051 rollout exemption
        finally:
            h, self._reg52 = self._h52, None
        res = {"seed": self.seed, "fault": cfg.get("fault"), "integration": out, "f052_reg": None}
        xt = (tr or {}).get("extraction_trace") or []
        if h is None or "error" in h:
            res["f052_reg"] = h
            return res, tr
        w = self._watch
        N = int(cfg.get("window_periods", R52["window_periods"]))
        h["passive_after_hold"] = self._passive52(max(0, N - h["hold_steps"]))
        cc = w.cc
        h["controller_state_end"] = {"arm_goal_pos": np.array(cc.goal_pos).tolist(), "arm_goal_mode": cc._goal_update_mode, "env_timestep": int(self.env.timestep)}
        inj = [t for t in xt if t.get("injected")]
        dy = out["phases"]["extraction"]["dynamic"]
        st = dy.get("stop")
        after = [] if st is None else xt[st["k"] + 1:]
        h["monitor"] = {"stop": st and {k: st[k] for k in ("reason", "phase", "k", "t_env")}, "frozen_hold_summary": dy.get("hold") and {k: v for k, v in dy["hold"].items() if k not in ("latched_eef", "latched_quat")},
                        "first_injected": None if not inj else {"k": inj[0]["k"], "phase": inj[0]["phase"], "t_env_relative": inj[0]["t_env"], "field": inj[0]["injected"]}, "injected_rows": len(inj),
                        "injected_phases": sorted({t["phase"] for t in inj}), "steps_from_first_injection_to_stop": None if (not inj or st is None) else st["k"] - inj[0]["k"] + 1,
                        "commands_after_stop_decision": len(after), "phases_after_stop": sorted({t["phase"] for t in after}), "all_post_stop_rows_are_experimental_hold": all(t.get("f052_experimental_protective_hold") for t in after),
                        "phase_boundaries": out["phases"]["extraction"].get("phase_boundaries"), "checkpoints": out["phases"]["extraction"].get("checkpoints"), "grasp_established": dy.get("grasp_established"),
                        "retry": out.get("retry"), "placement_attempted": out.get("placement_attempted"), "counters": out.get("counters"), "backstop_guard_fired": out["stopped_state"]["backstop_guard_fired"]}
        n = len(w.applied)
        S = [{**w.states[i], **w.applied[i]} for i in range(n)]
        series = {"states": [{k: v for k, v in s.items() if k != "_R"} for s in w.states], "applied": w.applied}
        try:
            nh = h["substeps_sampled_in_hold"]
            b = h["boundary"]
            h["summary_window"] = self._summ52(S, w.states[n], b, w)
            h["summary_hold_only"] = self._summ52(S[:nh], w.states[nh], b, w) if nh else None
            C, base0 = np.array([a["ctrl"] for a in w.applied]), np.array(w.states[0]["base_q"])
            h["registered_extras"] = {"torque_onset_step_Nm": (C[0] - np.array(b["ctrl_arm"])).tolist(), "torque_slew_peak_Nm_per_substep": float(max(np.max(np.abs(np.diff(C, axis=0))), np.max(np.abs(C[0] - np.array(b["ctrl_arm"]))))),
                                      "base_drift_max_m": float(max(np.linalg.norm(np.array(s["base_q"])[:2] - base0[:2]) for s in w.states)), "base_yaw_change_max_rad": float(max(abs(s["base_q"][2] - base0[2]) for s in w.states)),
                                      "base_speed_max": float(max(s["base_qd_abs_max"] for s in w.states)), "torso_range_m": [float(min(s["torso_q"] for s in w.states)), float(max(s["torso_q"] for s in w.states))],
                                      "min_link0_clear_m": float(min(s["link0_clear_m"] for s in w.states)), "min_mobile_base_clear_m": float(min(s["mobile_base_clear_m"] for s in w.states)),
                                      "ctrl_base_all_zero": bool(all(not np.any(a["ctrl_base"]) for a in w.applied)), "ctrl_gripper_constant": bool(all(a["ctrl_gripper"] == w.applied[0]["ctrl_gripper"] for a in w.applied))}
        except Exception:
            h["summary_error"] = traceback.format_exc()
        res["f052_reg"] = h
        return res, {**(tr or {}), "f052_series": series}

    def preflight52(self, cfg):
        """Non-moving check of the measurement path at the reset state: nothing is stepped and nothing is commanded."""
        import hashlib
        d = self.d
        t0 = int(self.env.timestep)
        self._acts()
        self.prep()
        self.groups47()
        hh = lambda: {k: hashlib.sha256(np.ascontiguousarray(getattr(d, k)).tobytes()).hexdigest() for k in ("qpos", "qvel", "act", "ctrl", "qacc", "qacc_warmstart", "xpos")}
        h0, time0 = hh(), float(d.time)
        w = self._mkwatch()
        w.state()
        s = {k: v for k, v in w.states[0].items() if k != "_R"}
        h1 = hh()
        return {"seed": self.seed, "environment_stepped": int(self.env.timestep) != t0 or float(d.time) != time0, "live_state_unchanged_by_sampling": {k: h0[k] == h1[k] for k in h0},
                "action_dim": int(self.env.action_dim), "arm_actuators": self._arm_act.tolist(), "gripper_actuators": self._grip_act.tolist(), "base_actuators": self._base_act.tolist(),
                "torque_limits": [w.amin.tolist(), w.amax.tolist()], "arm_goal_mode": w.cc._goal_update_mode, "substeps_per_control_step": int(round(self.env.control_timestep / self.env.model_timestep)),
                "sample_at_reset": {k: s[k] for k in ("arm_clear_m", "cup_clear_m", "link0_clear_m", "mobile_base_clear_m", "pads", "robot_fixture", "cup_fixture", "torso_q", "base_q")},
                "frozen_constants": {"hold": {k: EW.E1E[k] for k in ("hold_max_steps", "hold_min_steps", "settle_steps", "settle_hand_step_m", "settle_joint_step_rad", "settle_disp_m", "cmd_max_m", "cmd_max_rad", "hard_prefixes")},
                                     "slip_rot_stop_rad": EW.E1["slip_rot_stop_rad"], "slip_stop_m": EW.E1["slip_stop_m"], "near_clear_stop_m": EW.E1["near_clear_stop_m"], "free_clear_stop_m": EW.E1["free_clear_stop_m"],
                                     "horizon_steps": int(W.J6.P5["horizon_steps"])}}, None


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
                g = RegProtect(req["seed"], "measuring_cup")
            elif req["op"] == "close":
                proto.write(json.dumps({"ok": True, "result": None}) + "\n")
                break
            elif req["op"] in ("protect_reg", "preflight52"):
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
