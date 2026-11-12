#!/usr/bin/env python3
"""F042 E2 Phase 0: counter placement feasibility after the E1e extraction (evaluation-only, uncommitted; NO registered motion).

  python f042_e2p0_worker.py        JSON-lines protocol: init {seed}, survey, restore, place, close     (robocasa env, Python 3.11)

Imports the UNCHANGED E1e worker (and through it E1d ... E0c v3). The registered env is reset and inspected but never
stepped; there is no run operation. Everything dynamic happens on a scratch MjData copy.

Scratch dynamic simulation = E1d's validated OSC re-implementation plus the gripper, which E1d held fixed:
  Panda gripper (robosuite): per policy step  a <- clip(a + [-1, 1] * 0.2 * sign(grip), -1, 1);  finger actuator
  ctrl = bias + weight * a (ctrl-range mapping of SimpleGripController). Finger joints are simulated, not held.
`restore` replays the recorded E1e actions (arm deltas and gripper command) open-loop from the reset state and compares
arm, hand, fingers and cup with the E1e telemetry at every step; the end of that replay is the scratch copy of the E1e
terminal state from which `place` runs candidate continuations:
  carry (+dy over the counter at the extraction height) -> place_lower (until the cup is DROP above the counter top) ->
  place_settle -> release (open) -> clear (straight up) -> withdraw (toward the robot and up) -> settle.
Monitors: the registered E1a/E1c rules (contacts, 1.8 cm arm clearance, 0.05 rad joint margin, near tracking limits,
retention while carried, 1.8 cm carried-cup clearance during carry). Placement needs two explicit allowances that the
extraction never had, and they are reported, not hidden: (1) during place_lower / release and afterwards the cup may come
closer than 1.8 cm to, and touch, counter geoms only; (2) gripper-cup contact is allowed until the release has finished.
Native success is re-implemented from the task source: cup in contact with any counter fixture AND |grip site - cup
body| > 0.25 m.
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
_spec = importlib.util.spec_from_file_location("f042_e1e_worker", ROOT / "f042_e1e_worker.py")
EW = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(EW)
DW, C, B, M, G, E1 = EW.DW, EW.C, EW.B, EW.M, EW.G, EW.E1
axis_angle = G.axis_angle

E2 = {"e1e_trace": "traces/f042_e1e_v1/e1e_seed_18.json", "e1e_steps": 669, "horizon": 750,
      "candidates_dy_m": [0.12, 0.16, 0.195, 0.22], "lip_margin_full_m": 0.02, "drop_m": 0.0015,
      "fast_cap_m": B.E1B["fast_step_m"], "slow_cap_m": E1["near_max_step_m"], "rot_cap_rad": E1["near_max_rot_rad"],
      "place_settle_steps": 8, "release_steps": 15, "clear_dz_m": 0.03, "withdraw": [0.0, -0.19, 0.13], "settle_steps": 20,
      "budget": {"carry": 200, "place_lower": 80, "clear": 80, "withdraw": 200},
      "gripper_far_m": 0.25, "cup_disturb_m": 0.01, "cup_tilt_rad": 0.10, "profiles": {"fast": ["carry", "withdraw"], "slow": []},
      "stop_tests": {"soft_stop_while_carrying": [["carry", 20, "te_m", 0.02]], "soft_stop_while_lowering": [["place_lower", 10, "te_m", 0.02]],
                     "hard_stop_while_carrying": [["carry", 20, "arm_clear_m", 0.017]]},
      "replay_tol": {"eef_m": 0.003, "cup_m": 0.004, "finger_gap_m": 0.002}}
CARRY, LOWER, REL, AFTER = ("carry",), ("place_lower", "place_settle"), ("release",), ("clear", "withdraw", "settle")


class DynG(DW.Dyn):
    """E1d scratch OSC simulation + gripper actuation (fingers simulated)."""

    def __init__(self, g):
        super().__init__(g)
        m, r = g.m, g.env.robots[0]
        gr = r.gripper["right"]
        self.gact = np.array(r._ref_joint_gripper_actuator_indexes["right"])
        fj = [m.joint(n).id for n in gr.joints]
        fq, fv = {int(m.jnt_qposadr[j]) for j in fj}, {int(m.jnt_dofadr[j]) for j in fj}
        self.hold_q = [q for q in self.hold_q if q not in fq]
        self.hold_v = [v for v in self.hold_v if v not in fv]
        self.cur0, self.gspeed = np.array(gr.current_action, float).copy(), float(gr.speed)
        cr = m.actuator_ctrlrange[self.gact]
        self.gbias, self.gweight = 0.5 * (cr[:, 1] + cr[:, 0]), 0.5 * (cr[:, 1] - cr[:, 0])
        self.info.update({"gripper_actuators": self.gact.tolist(), "gripper_ctrlrange": cr.tolist(), "gripper_speed": self.gspeed, "gripper_current_action_at_reset": self.cur0.tolist(),
                          "gripper_joints": list(gr.joints), "held_joints": [n for n in self.info["held_joints"] if n not in gr.joints]})
        self.reset()

    def reset(self):
        super().reset()
        if hasattr(self, "cur0"):
            self.cur = self.cur0.copy()

    def snapshot(self):
        return super().snapshot() + (self.cur.copy(),)

    def restore(self, snap):
        super().restore(snap)
        self.cur = snap[3].copy()

    def step(self, dpos, drot, grip=-1.0):
        self.cur = np.clip(self.cur + np.array([-1.0, 1.0]) * self.gspeed * np.sign(grip), -1.0, 1.0)
        self.d.ctrl[self.gact] = self.gbias + self.gweight * self.cur
        super().step(dpos, drot)


class E2p0(EW.E1e):
    # ------------------------------------------------------------ helpers
    def cup_state(self, d):
        b = self.obj_bid["obj"]
        V = self.verts(d)
        return {"pos": d.xpos[b].copy(), "R": d.xmat[b].reshape(3, 3).copy(), "low_z": float(V[:, 2].min()), "y": [float(V[:, 1].min()), float(V[:, 1].max())],
                "x": [float(V[:, 0].min()), float(V[:, 0].max())], "top_z": float(V[:, 2].max())}

    def native(self, d):
        on = False
        for ct in d.contact[: d.ncon]:
            g1, g2 = int(ct.geom1), int(ct.geom2)
            if (g1 in self.tgt and g2 in self.counter_g) or (g2 in self.tgt and g1 in self.counter_g):
                on = True
        dist = float(np.linalg.norm(d.site_xpos[self.site] - d.xpos[self.obj_bid["obj"]]))
        return {"on_counter": on, "gripper_to_cup_m": dist, "gripper_far": dist > E2["gripper_far_m"], "success": bool(on and dist > E2["gripper_far_m"])}

    def _dry_step(self, dpos, drot, grip):
        self.dyn.step(dpos, drot, grip)
        self.x = self.dyn.d

    # ------------------------------------------------------------ op: survey (read-only)
    def survey(self):
        from robocasa.models.fixtures import Counter
        m, d = self.m, self.d
        self.prep()
        T = json.loads((ROOT / E2["e1e_trace"]).read_text())["physical"]
        last = T["trace"][-1]
        cn = [f.name for f in self.env.fixtures.values() if isinstance(f, Counter)]
        top = self.geo["counter"]["top_z"]
        slabs, above = [], []
        for g in range(m.ngeom):
            if g in self.robot or not (m.geom_contype[g] or m.geom_conaffinity[g]):
                continue
            p, ext = d.geom_xpos[g], np.abs(d.geom_xmat[g].reshape(3, 3)) @ m.geom_size[g]
            lo, hi = p - ext, p + ext
            if g in self.counter_g and abs(hi[2] - top) < 0.005 and hi[0] > 0.2 and lo[0] < 0.9:
                slabs.append({"geom": self.gname(g), "x": [float(lo[0]), float(hi[0])], "y": [float(lo[1]), float(hi[1])], "top_z": float(hi[2])})
            if lo[2] > top + 0.02 and hi[0] > 0.3 and lo[0] < 0.7 and hi[1] > -0.9 and lo[1] < -0.3 and g not in self.tgt:
                above.append({"geom": self.gname(g), "x": [float(lo[0]), float(hi[0])], "y": [float(lo[1]), float(hi[1])], "bottom_z": float(lo[2])})
        distr = None
        if "distr" in self.obj_bid:
            V = np.vstack([d.geom_xpos[g] for g in self.obj_g["distr"]])
            distr = {"pos": M._l(d.xpos[self.obj_bid["distr"]]), "model": getattr(self.env.objects["distr"], "name", None)}
        return {"native_success_source": "PickPlaceDrawerToCounter._check_success: OU.check_obj_any_counter_contact(obj) and OU.gripper_obj_far(obj, th=0.25)",
                "counter_fixtures": cn, "all_counter_fixture_names_start_with_counter": all(n.startswith("counter") for n in cn),
                "counter_top_z": top, "opening": self.op, "counter_top_slabs_near": slabs, "geoms_above_counter_near": sorted(above, key=lambda a: a["bottom_z"])[:12],
                "distractor": distr, "official_horizon": int(getattr(self.env, "horizon", -1)), "ep_meta_lang": self.env.get_ep_meta().get("lang"),
                "e1e_terminal": {"t_env": last["t_env"], "eef": last["eef"], "eef_quat": last["eef_quat"], "q": last["q"], "joint_margins": last["joint_margins"],
                                 "cup_pos": last["cup_pos"], "cup_quat": last["cup_quat"], "cup_low_z": last["cup_low_z"], "cup_y": [last["cup_min_y"], last["cup_max_y"]],
                                 "finger_gap_m": last["finger_gap_m"], "pads": last["pads"], "arm_clear_m": last["arm_clear_m"], "cup_clear_m": last["cup_clear_m"],
                                 "steps_remaining": last["steps_remaining"], "cup_low_above_counter_m": last["cup_low_z"] - top,
                                 "cup_behind_lip_needed_dy_full_m": self.op["counter_lip_y"] + E2["lip_margin_full_m"] - last["cup_min_y"]},
                "cup": {"mass_kg": self.tg["mass_kg"], "length_m": self.tg["length_m"], "width_m": self.tg["width_m"], "height_m": self.tg["height_m"]},
                "env_timestep": int(self.env.timestep)}

    # ------------------------------------------------------------ op: restore (replay E1e incl. the grasp)
    def _replay(self):
        self.prep()
        dyn = DynG(self)
        T = json.loads((ROOT / E2["e1e_trace"]).read_text())["physical"]["trace"]
        b = self.obj_bid["obj"]
        self.cup0_reset, self.base0_reset = dyn.d.xpos[b].copy(), dyn.d.xpos[self.base_bid].copy()
        self.cup_low0_reset = float(self.verts(dyn.d)[:, 2].min())
        err = {"q": [], "eef": [], "cup": [], "gap": [], "pads": []}
        for t in T:
            dyn.step(t["action_dpos"], t["action_drot"], t["grip"])
            d = dyn.d
            f = d.qpos[self.fq]
            err["q"].append(float(np.max(np.abs(d.qpos[self.qadr] - np.array(t["q"])))))
            err["eef"].append(float(np.linalg.norm(d.site_xpos[self.site] - np.array(t["eef"]))))
            err["cup"].append(float(np.linalg.norm(d.xpos[b] - np.array(t["cup_pos"]))))
            err["gap"].append(abs(float(abs(f[0]) + abs(f[1])) - t["finger_gap_m"]))
            err["pads"].append(sorted(self._pads(d)) == t["pads"])
        ph = np.array([t["phase"] for t in T])
        by = {p: {k: float(np.max(np.array(err[k])[ph == p])) for k in ("q", "eef", "cup", "gap")} | {"pad_state_matches_share": float(np.mean(np.array(err["pads"])[ph == p]))} for p in dict.fromkeys(ph)}
        cs, last = self.cup_state(dyn.d), T[-1]
        e, Re = dyn.d.site_xpos[self.site].copy(), self.eef_R(dyn.d)
        rel_sim = Re.T @ (cs["pos"] - e)
        rel_rec = DW._R(last["eef_quat"]).T @ (np.array(last["cup_pos"]) - np.array(last["eef"]))
        out = {"controller": dyn.info, "steps": len(T), "max_q_err_rad": max(err["q"]), "max_eef_err_m": max(err["eef"]), "max_cup_err_m": max(err["cup"]),
               "max_finger_gap_err_m": max(err["gap"]), "pad_state_matches_share": float(np.mean(err["pads"])), "err_by_phase": by,
               "terminal": {"eef_sim": M._l(e), "eef_rec": last["eef"], "eef_err_m": err["eef"][-1], "cup_sim": M._l(cs["pos"]), "cup_rec": last["cup_pos"], "cup_err_m": err["cup"][-1],
                            "cup_in_hand_err_m": float(np.linalg.norm(rel_sim - rel_rec)), "finger_gap_sim": float(abs(dyn.d.qpos[self.fq[0]]) + abs(dyn.d.qpos[self.fq[1]])),
                            "finger_gap_rec": last["finger_gap_m"], "pads_sim": sorted(self._pads(dyn.d)), "pads_rec": last["pads"], "cup_low_z_sim": cs["low_z"], "cup_low_z_rec": last["cup_low_z"],
                            "q_err_rad": err["q"][-1], "torque_saturated_substeps": dyn.sat}}
        tol = E2["replay_tol"]
        out["terminal_state_restored"] = bool(out["terminal"]["eef_err_m"] <= tol["eef_m"] and out["terminal"]["cup_err_m"] <= tol["cup_m"] and out["max_finger_gap_err_m"] <= tol["finger_gap_m"]
                                              and out["terminal"]["pads_sim"] == ["pad1", "pad2"] and out["max_eef_err_m"] <= tol["eef_m"] and out["max_cup_err_m"] <= tol["cup_m"])
        return dyn, out

    def restore(self):
        dyn, out = self._replay()
        out["env_timestep"] = int(self.env.timestep)
        return out

    # ------------------------------------------------------------ continuation executor (scratch only)
    def ctrack(self, name, p, R, grip, cap):
        d = self.x
        p_start = self.eef(d)
        subs = G.substeps(p_start, self.eef_R(d), p, R)
        i, hist = 0, []
        for n in range(E2["budget"][name]):
            while True:
                ps, Rs, _ = subs[i]
                err, rerr = ps - self.eef(d), axis_angle(Rs @ self.eef_R(d).T)
                if i < len(subs) - 1 and np.linalg.norm(err) < G.TRACK_POS and np.linalg.norm(rerr) < G.TRACK_ROT:
                    i += 1
                    continue
                break
            if i == len(subs) - 1 and np.linalg.norm(err) < G.SERVO_TOL and np.linalg.norm(rerr) < G.ROT_TOL:
                self.phases.append({"phase": name, "steps": n, "converged": True})
                return
            dv = 0.8 * err
            if np.linalg.norm(dv) > cap:
                dv = dv / np.linalg.norm(dv) * cap
            self.step(dv, np.clip(0.5 * rerr, -E2["rot_cap_rad"], E2["rot_cap_rad"]), grip, name, ps, Rs, (p_start, p), Rs)
            hist.append(float(np.linalg.norm(p - self.eef(d))))
            w = E1["stall_window_steps"]
            if len(hist) > w and hist[-1 - w] - hist[-1] < E1["stall_progress_m"] and hist[-1] > G.SERVO_TOL:
                raise M.Stop(f"stall in {name}")
        raise M.Stop(f"{name} did not converge in {E2['budget'][name]} steps")

    def check(self, r):
        ph, ov = r["phase"], self.over
        if r["robot_fixture_contacts"]:
            return f"non-target contact {r['robot_fixture_contacts'][:3]}"
        bad = [c["geom"] for c in r["robot_cup_contacts"] if not c["gripper"]]
        if bad:
            return f"robot-cup contact (non-gripper) {bad[:3]}"
        if ph in AFTER and r["robot_cup_contacts"]:
            return f"gripper touches the released cup in {ph} ({[c['geom'] for c in r['robot_cup_contacts']][:2]})"
        other = [c for c in r["cup_contacts"] if c not in self.counter_names]
        if r["cup_contacts"] and (ph in CARRY or other):
            return f"cup contact {(other or r['cup_contacts'])[:3]}"
        jm = np.array(r["joint_margins"])
        if jm.min() < E1["joint_margin_stop_rad"]:
            return f"joint margin {jm.min():.4f} rad"
        if r["arm_clear_m"] < E1["near_clear_stop_m"]:
            return f"clearance {r['arm_clear_m']:.4f} m < {E1['near_clear_stop_m']} ({r['arm_pair']})"
        if ph in CARRY and r["cup_clear_m"] < C.E1C["cup_clear_stop_m"]:
            return f"carried cup clearance {r['cup_clear_m']:.4f} m ({r['cup_pair']})"
        if ph in CARRY + LOWER:
            if r["grasp_drift_m"] > E1["slip_stop_m"] or r["grasp_drift_rad"] > E1["slip_rot_stop_rad"]:
                return f"grasp slip {r['grasp_drift_m']:.4f} m / {r['grasp_drift_rad']:.3f} rad"
            ov["pads"] = ov["pads"] + 1 if len(r["pads"]) < 2 else 0
            if ov["pads"] >= E1["pad_loss_sustain_steps"]:
                return "pad contact lost"
        if ph in REL + AFTER and self.placed is not None:
            dp = float(np.linalg.norm(np.array(r["cup_pos"]) - self.placed["pos"]))
            tilt = float(np.linalg.norm(axis_angle(DW._R(r["cup_quat"]) @ self.placed["R"].T)))
            r["cup_moved_since_place_m"], r["cup_tilt_since_place_rad"] = round(dp, 5), round(tilt, 5)
            if dp > E2["cup_disturb_m"] or tilt > E2["cup_tilt_rad"]:
                return f"cup disturbed after placement: {dp:.4f} m / {tilt:.3f} rad"
        ov["te"] = ov["te"] + 1 if r["te_m"] > E1["te_near_stop_m"] else 0
        ov["rot"] = ov["rot"] + 1 if r["rot_err_rad"] > E1["rot_near_stop_rad"] else 0
        if ov["te"] >= E1["near_sustain_steps"]:
            return f"tracking error > {E1['te_near_stop_m']} m"
        if ov["rot"] >= E1["near_sustain_steps"]:
            return f"orientation error > {E1['rot_near_stop_rad']} rad"
        return None

    def continuation(self, dyn, snap, dy, profile, faults=()):
        dyn.restore(snap)
        d = dyn.d
        self.dyn, self.dry, self.x, self.inject, self.faults, self.park = dyn, True, d, None, tuple(tuple(f) for f in faults), False
        self._fn, self._inj_n = {}, {}
        self.trace, self.cps, self.phases, self.over, self.t = [], [], [], {"te": 0, "rot": 0, "pads": 0}, E2["e1e_steps"]
        self.cup0, self.cup_low0, self.base0 = self.cup0_reset, self.cup_low0_reset, self.base0_reset
        e, Re, b = self.eef(d), self.eef_R(d), self.obj_bid["obj"]
        self.rel0 = (Re.T @ (d.xpos[b] - e), Re.T @ d.xmat[b].reshape(3, 3))
        self.cupR_grasp, self.placed = d.xmat[b].reshape(3, 3).copy(), None
        top, cs0 = self.geo["counter"]["top_z"], self.cup_state(d)
        fast = E2["profiles"][profile]
        cap = lambda n: E2["fast_cap_m"] if n in fast else E2["slow_cap_m"]
        p1 = e + np.array([0.0, dy, 0.0])
        p2 = p1 - np.array([0.0, 0.0, cs0["low_z"] - top - E2["drop_m"]])
        p3 = p2 + np.array([0.0, 0.0, E2["clear_dz_m"]])
        p4 = p3 + np.array(E2["withdraw"])
        plan = {"start": M._l(e), "carry": M._l(p1), "place": M._l(p2), "clear": M._l(p3), "withdraw": M._l(p4),
                "cup_y_after_carry": [cs0["y"][0] + dy, cs0["y"][1] + dy], "overhang_beyond_lip_m": max(0.0, self.op["counter_lip_y"] - (cs0["y"][0] + dy)),
                "cup_body_origin_behind_lip_m": float(cs0["pos"][1] + dy - self.op["counter_lip_y"])}
        stop, succ_series, rel, hold, grip = None, [], {}, None, 1.0
        try:
            self.ctrack("carry", p1, Re, 1.0, cap("carry"))
            self.ctrack("place_lower", p2, Re, 1.0, cap("place_lower"))
            self.hold("place_settle", p2, Re, 1.0, E2["place_settle_steps"])
            cs = self.cup_state(d)
            self.placed = {"pos": cs["pos"], "R": cs["R"]}
            rel["before_release"] = {"cup_low_above_counter_m": cs["low_z"] - top, "cup_contacts": self.trace[-1]["cup_contacts"], "pads": self.trace[-1]["pads"],
                                     "grasp_drift_m": self.trace[-1]["grasp_drift_m"], "native": self.native(d)}
            grip = -1.0
            self.hold("release", p2, Re, -1.0, E2["release_steps"])
            rs = [t for t in self.trace if t["phase"] == "release"]
            rel["release"] = {"pads_off_after_steps": next((i + 1 for i, t in enumerate(rs) if not t["pads"]), None), "finger_gap_end_m": rs[-1]["finger_gap_m"],
                              "cup_moved_m": rs[-1].get("cup_moved_since_place_m"), "cup_tilt_rad": rs[-1].get("cup_tilt_since_place_rad"),
                              "max_cup_moved_m": max(t.get("cup_moved_since_place_m", 0) for t in rs), "cup_contacts": rs[-1]["cup_contacts"]}
            self.ctrack("clear", p3, Re, -1.0, cap("clear"))
            self.ctrack("withdraw", p4, Re, -1.0, cap("withdraw"))
            for _ in range(E2["settle_steps"]):
                self.hold("settle", p4, Re, -1.0, 1)
                succ_series.append(self.native(d)["success"])
        except M.Stop as s:
            last = self.trace[-1]
            stop = {"reason": str(s), "phase": last["phase"], "k": last["k"], "t": last["t_env"]}
            hold = self.latched_stop(str(s), grip)   # E1e stop handling (soft -> monitored latched hold; hard -> no further command)
        self.faults = ()
        tr = [t for t in self.trace if t["phase"] != EW.HOLD]
        ps = {}
        for i, r in enumerate(tr):
            s = ps.setdefault(r["phase"], {"steps": 0, "max_te_mm": 0.0, "min_arm_clear_m": 9.0, "arm_pair": None, "min_joint_margin_rad": 9.0, "min_cup_clear_m": 9.0, "max_joint_step_rad": 0.0,
                                           "max_grasp_drift_m": 0.0})
            s["steps"] += 1
            s["max_te_mm"] = max(s["max_te_mm"], r["te_m"] * 1e3)
            if r["arm_clear_m"] < s["min_arm_clear_m"]:
                s["min_arm_clear_m"], s["arm_pair"] = r["arm_clear_m"], r["arm_pair"]
            s["min_joint_margin_rad"], s["min_cup_clear_m"] = min(s["min_joint_margin_rad"], min(r["joint_margins"])), min(s["min_cup_clear_m"], r["cup_clear_m"])
            s["max_grasp_drift_m"] = max(s["max_grasp_drift_m"], r["grasp_drift_m"] or 0.0)
            if i:
                s["max_joint_step_rad"] = max(s["max_joint_step_rad"], float(np.max(np.abs(np.subtract(r["q"], tr[i - 1]["q"])))))
        nat, csf = self.native(d), self.cup_state(d)
        vel = float(np.linalg.norm(d.qvel[self.m.jnt_dofadr[self.m.joint(self.env.objects["obj"].joints[0]).id]:][:3]))
        first = next((t["t_env"] for t in tr if t["phase"] in ("withdraw", "settle") and float(np.linalg.norm(np.subtract(t["eef"], t["cup_pos"]))) > E2["gripper_far_m"]), None)
        end = {"native": nat, "native_success_all_settle_steps": bool(succ_series and all(succ_series)), "cup_speed_m_s": vel,
               "cup_moved_since_place_m": None if self.placed is None else float(np.linalg.norm(csf["pos"] - self.placed["pos"])),
               "cup_tilt_since_place_rad": None if self.placed is None else float(np.linalg.norm(axis_angle(csf["R"] @ self.placed["R"].T))),
               "cup_low_above_counter_m": csf["low_z"] - top, "cup_y": csf["y"], "cup_contacts": tr[-1]["cup_contacts"], "first_step_gripper_far": first}
        self.dyn = None
        return {"dy_m": dy, "profile": profile, "plan": plan, "completed": stop is None, "stop": stop, "hold": hold, "faults": [list(f) for f in faults], "steps": len(tr), "total_steps": E2["e1e_steps"] + len(tr),
                "over_horizon_by": E2["e1e_steps"] + len(tr) - E2["horizon"], "phase_steps": {k: v["steps"] for k, v in ps.items()}, "phase_stats": ps, "release": rel, "end": end,
                "min_arm_clear_m": min((s["min_arm_clear_m"] for s in ps.values()), default=None), "min_joint_margin_rad": min((s["min_joint_margin_rad"] for s in ps.values()), default=None),
                "min_carried_cup_clear_m": ps.get("carry", {}).get("min_cup_clear_m"), "max_te_mm": max((s["max_te_mm"] for s in ps.values()), default=None),
                "allowances_used": ["cup-counter proximity/contact from place_lower onward", "gripper-cup contact until the release has finished"]}

    def place(self):
        dyn, rep = self._replay()
        out = {"restore": {k: rep[k] for k in ("terminal_state_restored", "max_eef_err_m", "max_cup_err_m", "max_finger_gap_err_m", "terminal")}, "candidates": []}
        if not rep["terminal_state_restored"]:
            out["note"] = "terminal state not restored within tolerance: no continuation simulated"
            return out
        self.counter_names = {self.gname(g) for g in self.counter_g}
        snap = dyn.snapshot()
        for dy in E2["candidates_dy_m"]:
            out["candidates"].append(self.continuation(dyn, snap, dy, "fast"))
        ok = [c for c in out["candidates"] if c["completed"] and c["end"]["native_success_all_settle_steps"]]
        if ok:
            best = min(ok, key=lambda c: (c["plan"]["overhang_beyond_lip_m"] > 0, c["steps"]))
            out["recommended_dy_m"] = best["dy_m"]
            out["candidates"].append(self.continuation(dyn, snap, best["dy_m"], "slow"))
            out["stop_tests"] = {k: self.continuation(dyn, snap, best["dy_m"], "fast", faults=f) for k, f in E2["stop_tests"].items()}
        out["env_timestep"] = int(self.env.timestep)
        return out


def main():
    proto = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    g = None
    for line in sys.stdin:
        req = json.loads(line)
        try:
            if req["op"] == "init":
                assert int(req["seed"]) == E1["seed"]
                g, res = E2p0(req["seed"], M.D.E0D["group"]), None
            elif req["op"] in ("survey", "restore", "place"):
                t0 = time.time()
                res = getattr(g, req["op"])()
                res["wall_s"] = round(time.time() - t0, 1)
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
