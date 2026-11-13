#!/usr/bin/env python3
"""F051: registered stop-behaviour verification after an F047 retreat and the F048 handover (evaluation-only, uncommitted).

  python f051_worker.py        JSON-lines protocol: init {seed}, stoptest {config}, close      (robocasa env, Python 3.11)

Imports the UNCHANGED F048 wrapper (and through it F047, F046, ...). Nothing frozen is edited or copied:
  retreat, handover gate, relative clock, total horizon, registered extraction and the fault-injection point are
  f048_worker.Integ.integrate, called as it is. The fault is one field of the record handed to the unchanged frozen check().

This file adds measurement only:
  at_stop     the state when the frozen code returns (after its latched hold for a soft stop; immediately for a hard stop):
              joint velocities, actuator commands, clearances, contacts, cup pose in the hand, pad contacts.
  passive     PASSIVE OBSERVATION, not a stop behaviour of the frozen code: the registered simulator is advanced with NO new
              policy action (the environment's own between-action path: step1, controllers run on their existing goals with
              policy_step=False, step2). No goal is set and nothing is commanded; the environment step counter does not
              advance. It shows what the simulated robot and cup do if time continues after the frozen code has stopped.
"""
import importlib.util
import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("f048_worker", ROOT / "f048_worker.py")
X8 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(X8)
W = X8.W

F51 = {"passive_periods": 60}


def _angle(R):
    return float(np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)))


class StopTest(X8.Integ):
    def observe(self, phase, *a):
        """The fault is a test of the execution monitor, so it is withheld from the frozen predictive rollouts of plan selection
        (which run the carried phases through the same observe and would reject every candidate before any motion). In the
        final trial the unchanged f048_worker.Integ.observe injects exactly as before."""
        if self._selecting and self._fault is not None:
            f, self._fault = self._fault, None
            try:
                return super().observe(phase, *a)
            finally:
                self._fault = f
        return super().observe(phase, *a)

    def state51(self):
        """Everything measured from the live simulation state; nothing is commanded."""
        d, m = self.d, self.m
        b = self.obj_bid["obj"]
        e, Re = self.eef(d), self.eef_R(d)
        cp, cR = d.xpos[b].copy(), d.xmat[b].reshape(3, 3).copy()
        rel = (Re.T @ (cp - e), Re.T @ cR)
        r0 = getattr(self, "rel0", None)
        rob_fix, rob_cup, cup_fix = [], [], []
        for ct in d.contact[: d.ncon]:
            g1, g2 = int(ct.geom1), int(ct.geom2)
            r1, r2, t1, t2 = g1 in self.robot, g2 in self.robot, g1 in self.tgt, g2 in self.tgt
            if r1 and r2:
                continue
            if (r1 or r2) and (t1 or t2):
                rob_cup.append(self.gname(g1 if r1 else g2))
            elif r1 or r2:
                rob_fix.append(f"{self.gname(g1 if r1 else g2)}~{self.gname(g2 if r1 else g1)}")
            elif t1 != t2:
                cup_fix.append(self.gname(g2 if t1 else g1))
        ids = [m.joint(n).id for n in W.BASE_JOINTS]
        bq, bv = [int(m.jnt_qposadr[j]) for j in ids], [int(m.jnt_dofadr[j]) for j in ids]
        c47 = self.clear47(d)
        oj = m.jnt_dofadr[m.joint(self.env.objects["obj"].joints[0]).id]
        return {"q_arm": d.qpos[self.qadr].tolist(), "qd_arm": d.qvel[self.vadr].tolist(), "qd_arm_abs_max": float(np.max(np.abs(d.qvel[self.vadr]))),
                "base_q": d.qpos[bq].tolist(), "base_qd_abs_max": float(np.max(np.abs(d.qvel[bv]))), "finger_q": d.qpos[self.fq].tolist(),
                "ctrl_arm": d.ctrl[self._arm_act].tolist(), "ctrl_gripper": d.ctrl[self._grip_act].tolist(), "ctrl_base": d.ctrl[self._base_act].tolist(),
                "eef": e.tolist(), "arm_clear_m": self.arm_clear(d)[0], "arm_pair": self.arm_clear(d)[1], "cup_clear_m": self.obj_clear(d)[0], "cup_pair": self.obj_clear(d)[1],
                "link0_clear_m": c47["link0"][0], "mobile_base_clear_m": c47["mobile_base"][0],
                "cup_pos": cp.tolist(), "cup_lowest_z": float(self.verts(d)[:, 2].min()), "cup_speed_mps": float(np.linalg.norm(d.qvel[oj:oj + 3])),
                "cup_in_hand_shift_m": None if r0 is None else float(np.linalg.norm(rel[0] - r0[0])), "cup_in_hand_rotation_rad": None if r0 is None else _angle(rel[1] @ r0[1].T),
                "pads": sorted(self._pads(d)), "robot_fixture_contacts": rob_fix, "robot_cup_contacts": sorted(set(rob_cup)), "cup_fixture_contacts": sorted(set(cup_fix)),
                "sim_time": float(d.time), "env_timestep": int(self.env.timestep)}

    def passive51(self, periods):
        """Advance the registered simulator with NO new policy action; sample every physics substep. Nothing is commanded."""
        env, d = self.env, self.d
        nsub = int(round(env.control_timestep / env.model_timestep))
        zero = np.zeros(env.action_dim)                                  # never used as a goal: policy_step=False does not call set_goal
        s0 = self.state51()
        q0, f0, b0, c0 = np.array(s0["q_arm"]), np.array(s0["finger_q"]), np.array(s0["base_q"]), np.array(s0["cup_pos"])
        peak = {"arm_joint_disp_rad": 0.0, "arm_joint_speed_radps": s0["qd_arm_abs_max"], "base_disp_m": 0.0, "finger_disp_m": 0.0, "cup_disp_m": 0.0, "cup_speed_mps": s0["cup_speed_mps"]}
        mins = {"arm_clear_m": s0["arm_clear_m"], "cup_clear_m": s0["cup_clear_m"], "link0_clear_m": s0["link0_clear_m"], "mobile_base_clear_m": s0["mobile_base_clear_m"], "cup_lowest_z": s0["cup_lowest_z"]}
        con = {"robot_fixture_substeps": 0, "cup_fixture_substeps": 0, "robot_fixture_pairs": {}, "cup_fixture_geoms": {}, "pads_both_substeps": 0, "pads_lost_substeps": 0}
        rows, n = [], 0
        for p in range(periods):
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
                n += 1
                s = self.state51()
                peak["arm_joint_disp_rad"] = max(peak["arm_joint_disp_rad"], float(np.max(np.abs(np.array(s["q_arm"]) - q0))))
                peak["arm_joint_speed_radps"] = max(peak["arm_joint_speed_radps"], s["qd_arm_abs_max"])
                peak["base_disp_m"] = max(peak["base_disp_m"], float(np.linalg.norm(np.array(s["base_q"])[:2] - b0[:2])))
                peak["finger_disp_m"] = max(peak["finger_disp_m"], float(np.max(np.abs(np.array(s["finger_q"]) - f0))))
                peak["cup_disp_m"] = max(peak["cup_disp_m"], float(np.linalg.norm(np.array(s["cup_pos"]) - c0)))
                peak["cup_speed_mps"] = max(peak["cup_speed_mps"], s["cup_speed_mps"])
                for k in mins:
                    mins[k] = min(mins[k], s[k])
                if s["robot_fixture_contacts"]:
                    con["robot_fixture_substeps"] += 1
                    for x in s["robot_fixture_contacts"]:
                        con["robot_fixture_pairs"][x] = con["robot_fixture_pairs"].get(x, 0) + 1
                if s["cup_fixture_contacts"]:
                    con["cup_fixture_substeps"] += 1
                    for x in s["cup_fixture_contacts"]:
                        con["cup_fixture_geoms"][x] = con["cup_fixture_geoms"].get(x, 0) + 1
                con["pads_both_substeps"] += int(len(s["pads"]) == 2)
                con["pads_lost_substeps"] += int(len(s["pads"]) < 2)
            rows.append({"period": p + 1, "qd_arm_abs_max": s["qd_arm_abs_max"], "arm_joint_disp_rad": float(np.max(np.abs(np.array(s["q_arm"]) - q0))), "cup_disp_m": float(np.linalg.norm(np.array(s["cup_pos"]) - c0)),
                         "cup_speed_mps": s["cup_speed_mps"], "pads": s["pads"], "cup_in_hand_rotation_rad": s["cup_in_hand_rotation_rad"], "cup_in_hand_shift_m": s["cup_in_hand_shift_m"],
                         "arm_clear_m": s["arm_clear_m"], "cup_clear_m": s["cup_clear_m"], "finger_q": s["finger_q"]})
        end = self.state51()
        return {"periods": periods, "substeps": n, "simulated_s": float(end["sim_time"] - s0["sim_time"]), "env_timestep_unchanged": end["env_timestep"] == s0["env_timestep"],
                "peak": peak, "min": mins, "contacts": con, "residual": {"arm_joint_disp_rad": float(np.max(np.abs(np.array(end["q_arm"]) - q0))), "base_disp_m": float(np.linalg.norm(np.array(end["base_q"])[:2] - b0[:2])),
                                                                         "finger_disp_m": float(np.max(np.abs(np.array(end["finger_q"]) - f0))), "cup_disp_m": float(np.linalg.norm(np.array(end["cup_pos"]) - c0))},
                "end": end, "rows": rows}

    def _acts(self):
        r = self.env.robots[0]
        self._arm_act = np.array(r._ref_actuators_indexes_dict["right"])
        self._grip_act = np.array(r._ref_actuators_indexes_dict["right_gripper"])
        self._base_act = np.array(r._ref_actuators_indexes_dict["base"])

    def passive_check(self, cfg):
        """Harness check at the reset state: the passive observation path with no policy action. No goal is set, no command is issued."""
        self._acts()
        self.prep()
        self.groups47()
        cc = self.env.robots[0].composite_controller.part_controllers["right"]
        g0 = None if cc.goal_pos is None else np.array(cc.goal_pos).copy()
        p = self.passive51(int(cfg.get("periods", 2)))
        return {"seed": self.seed, "periods": p["periods"], "substeps": p["substeps"], "env_timestep_unchanged": p["env_timestep_unchanged"], "simulated_s": p["simulated_s"], "peak": p["peak"], "contacts": p["contacts"],
                "arm_goal_unchanged": bool(g0 is not None and np.array_equal(g0, np.array(cc.goal_pos))), "arm_goal_mode": cc._goal_update_mode}, None

    def stoptest(self, cfg):
        self._acts()
        out, tr = self.integrate({k: v for k, v in cfg.items() if k in ("clock", "grasp_dir", "fault")})      # frozen F048 path, unchanged
        res = {"seed": self.seed, "fault": cfg.get("fault"), "integration": out, "at_stop": None, "passive": None, "monitor": None}
        xt = (tr or {}).get("extraction_trace") or []
        if not xt:
            return res, tr
        dy = out["phases"]["extraction"]["dynamic"]
        st, hold = dy.get("stop"), dy.get("hold")
        inj = [t for t in xt if t.get("injected")]
        k_stop = None if st is None else st["k"]
        after = [] if k_stop is None else xt[k_stop + 1:]
        res["monitor"] = {"stop": st and {k: st[k] for k in ("reason", "phase", "k", "t_env")}, "class": hold and hold.get("class"), "hold_invoked": hold and hold.get("invoked"), "hold": hold and {k: v for k, v in hold.items() if k not in ("latched_eef", "latched_quat")},
                          "first_injected": None if not inj else {"k": inj[0]["k"], "phase": inj[0]["phase"], "t_env_relative": inj[0]["t_env"], "field": inj[0]["injected"]},
                          "injected_rows": len(inj), "injected_phases": sorted({t["phase"] for t in inj}), "rows_before_first_injection_without_fault": all(not t.get("injected") for t in xt[: inj[0]["k"]]) if inj else None,
                          "steps_from_first_injection_to_stop": None if (not inj or k_stop is None) else k_stop - inj[0]["k"] + 1,
                          "commands_after_stop_decision": len(after), "phases_after_stop": sorted({t["phase"] for t in after}),
                          "post_stop_actions": [{"k": t["k"], "phase": t["phase"], "action_dpos": t["action_dpos"], "action_drot": t["action_drot"], "grip": t["grip"]} for t in after[:3] + after[-1:]] if after else [],
                          "env_steps_issued_by_extraction_code": out["stopped_state"]["steps_issued_by_extraction_code"], "trace_rows": len(xt),
                          "phases_reached": out["phases"]["extraction"].get("phase_boundaries"), "checkpoints": out["phases"]["extraction"].get("checkpoints"),
                          "grasp_established": dy.get("grasp_established"), "retry": out.get("retry"), "placement_attempted": out.get("placement_attempted")}
        res["at_stop"] = self.state51()
        res["passive"] = self.passive51(int(cfg.get("passive_periods", F51["passive_periods"])))
        return res, tr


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
                g = StopTest(req["seed"], "measuring_cup")
            elif req["op"] == "close":
                proto.write(json.dumps({"ok": True, "result": None}) + "\n")
                break
            elif req["op"] in ("stoptest", "passive_check", "scratch_check"):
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
