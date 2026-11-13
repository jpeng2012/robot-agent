#!/usr/bin/env python3
"""V1 complete task: autonomous extraction -> frozen placement -> verification (evaluation-only, uncommitted).

  python v1_task_worker.py     JSON-lines protocol: init {seed}, camera_check {config}, scratch_task {config}, reg_task {config}, close

Imports the UNCHANGED F048 wrapper (and through it F047, F046, ... F042). Nothing frozen is edited or copied.
  extraction   frozen: F047 retreat if the scene is blocked at reset, F045 grasp generation, F046 selection and execution;
               in the registered environment through f048_worker.Integ.integrate (handover gate, relative clock, total horizon).
  placement    frozen: f042_e2_worker.E2full.placement() with its monitors (place_check), release rule and 20-step
               verification, called unchanged right after the frozen extraction returns with every checkpoint passed.
  this file    the handover only:
                 - placement shift and target counter-top geom from the frozen f043_p0_worker placement_rule, applied to
                   the cup as MEASURED at the end of extraction (the frozen rule's own inputs: rearmost cup y, centroid);
                 - the two attributes the frozen E2full.setup() would set (carry settle steps, cup-to-non-target geometry),
                   without calling setup(), which would re-plan;
                 - a clearance-aware placement target: lateral offsets 0, +-2 ... +-12 cm, smallest feasible first; for each the
                   whole placement trajectory (lateral carry, forward carry, lowering, release, clear, withdraw) is predicted
                   kinematically with the frozen posture-model IK and clearance functions; the lateral leg is executed with the
                   frozen carry tracker under the frozen carry monitors;
                 - a step-budget gate before placement (decline, never truncate);
                 - explicit postcondition summary; in the registered environment the native RoboCasa checker.
               No retry, no replanning. Stop handling is the frozen one (soft -> latched hold, hard -> no further command);
               the F052 protective hold is NOT used.
  cameras      read-only recording: after each environment step the live state is read into a SEPARATE model copy and
               data and rendered there. The live model, data and controller are never written; frames are not control steps.
"""
import copy
import importlib.util
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


X8 = _load("f048_worker")
W = X8.W
X = W.J6.A.P5W.X                                                         # the chain's f042_e2_worker: E2F, PLACE, set_horizon
E1, E2, E2F, EW, M = X.E1, X.E2, X.E2F, X.EW, X.M
P0W = _load("f043_p0_worker")                                            # only for the frozen placement_rule function (and its constants)

V1 = {"placement_reserve_steps": 260, "expected_checkpoints": ["grasp", "lift", "extraction"], "total_horizon": 1050,
      # clearance-aware placement target (prediction only; every execution monitor and threshold is the frozen one)
      "lateral_offsets_m": [0.0, 0.02, -0.02, 0.04, -0.04, 0.06, -0.06, 0.08, -0.08, 0.10, -0.10, 0.12, -0.12],
      "pred_cup_clear_m": 0.023,          # predicted carried-cup clearance required (frozen execution threshold: 0.018)
      "pred_arm_clear_m": 0.020,          # frozen near-phase arm limit 0.018 + the frozen minimum planning margin 0.002
      "pred_joint_margin_rad": 0.10,      # the frozen fallback planning level (execution limit 0.05)
      "pred_continuity_rad": 0.10,        # frozen planner continuity per checker sub-step
      "pred_gripper_cup_after_release_m": 0.002}
G = X.G


class Recorder:
    """Read-only video capture from a separate copy of the model. Never writes the live model or data."""

    def __init__(self, g, out_dir, cams, width, height, fps):
        import imageio
        import mujoco
        self.g, self.mj = g, mujoco
        self.mr = copy.copy(g.m)                                         # rendering-only copy: the offscreen buffer size is set on the copy
        self.mr.vis.global_.offwidth, self.mr.vis.global_.offheight = max(width, int(self.mr.vis.global_.offwidth)), max(height, int(self.mr.vis.global_.offheight))
        self.ds = mujoco.MjData(self.mr)
        self.spec = mujoco.mjtState.mjSTATE_INTEGRATION
        self.buf = np.zeros(mujoco.mj_stateSize(g.m, self.spec))
        self.r = mujoco.Renderer(self.mr, height, width)
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[0] = 0                                        # visual geoms only: group 0 holds the collision geoms (robosuite convention)
        self.cams, self.writers, self.meta, self.overhead_s, self.dir = [], [], [], 0.0, Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        for c in cams:
            if c.get("name_in_model"):
                cam = c["name_in_model"]
            else:
                cam = mujoco.MjvCamera()
                cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = c["lookat"], c["distance"], c["azimuth"], c["elevation"]
            self.cams.append((c["id"], cam))
            self.writers.append(None if fps is None else imageio.get_writer(str(self.dir / f"{c['id']}.mp4"), fps=fps, codec="libx264", quality=8, macro_block_size=16))

    def frames(self):
        mj, g = self.mj, self.g
        mj.mj_getState(g.m, g.d, self.buf, self.spec)                    # read the live state ...
        mj.mj_setState(self.mr, self.ds, self.buf, self.spec)            # ... into the rendering copy
        mj.mj_forward(self.mr, self.ds)
        out = []
        for _, cam in self.cams:
            self.r.update_scene(self.ds, camera=cam, scene_option=self.opt)
            out.append(self.r.render().copy())
        return out

    def capture(self, env_timestep):
        t0 = time.perf_counter()
        for w, f in zip(self.writers, self.frames()):
            w.append_data(f)
        self.meta.append({"frame": len(self.meta), "true_env_timestep": int(env_timestep), "sim_time": float(self.g.d.time)})
        self.overhead_s += time.perf_counter() - t0

    def close(self):
        for w in self.writers:
            if w is not None:
                w.close()
        self.r.close()


class Task(X8.Integ):
    _place = None            # set only for a complete-task run
    _pl = None

    # ------------------------------------------------------------ the handover: frozen extraction, then frozen placement
    def extraction_new(self):
        super().extraction_new()                                         # frozen; raises Stop on any monitor violation
        if self._place is None or self._selecting or self.stage != "B":  # never in plan-selection rollouts or probes
            return
        if self._handover():
            self._pl["placement_started"] = True
            dx = self._pl["placement_rule"]["dx_m"]
            if dx != 0.0:                                                # lateral carry leg: the frozen carry tracker and the frozen carry monitors (phase "carry")
                self.in_place = True
                self.ctrack("carry", self.eef(self.x) + np.array([dx, 0.0, 0.0]), self.eef_R(self.x), 1.0, E2["fast_cap_m"])
                self._pl["lateral_leg_steps"] = sum(1 for t in self.trace if t["phase"] == "carry")
            self.placement()                                             # frozen f042_e2_worker.E2full.placement, unchanged
            self._pl["placement_returned"] = True

    def _handover(self):
        d, top = self.x, self.geo["counter"]["top_z"]
        cps = {c["checkpoint"]: bool(c["passed"]) for c in self.cps}
        V = self.verts(d)
        e, Re = self.eef(d), self.eef_R(d)
        b = self.obj_bid["obj"]
        cR = d.xmat[b].reshape(3, 3)
        t_h = int(self._proxy._t0) if self._proxy is not None else 0
        used = t_h + int(self.t)
        last = self.trace[-1]
        pl = self._pl = {"checkpoints": cps, "extraction_complete": all(cps.get(k) for k in V1["expected_checkpoints"]), "steps_before_handover_to_extraction": t_h, "extraction_steps": int(self.t), "total_steps_at_placement_handover": used,
                         "remaining_steps": V1["total_horizon"] - used, "reserve_required": self._place["reserve"], "hand": e.tolist(),
                         "cup": {"min_y": float(V[:, 1].min()), "max_y": float(V[:, 1].max()), "lowest_above_counter_m": float(V[:, 2].min() - top), "centroid_xy": V[:, :2].mean(0).tolist(),
                                 "tilt_from_grasp_rad": float(np.linalg.norm(EW.axis_angle(cR @ self.cupR_grasp.T))), "in_hand_drift_m": last["grasp_drift_m"], "in_hand_drift_rad": last["grasp_drift_rad"], "pads": last["pads"]},
                         "arm_clear_m": last["arm_clear_m"], "cup_clear_m": last["cup_clear_m"], "base_drift_m": last["base_drift_m"], "base_drift_reference_is_extraction_start": True,
                         "placement_started": False, "placement_returned": False, "declined": None}
        if not pl["extraction_complete"]:
            pl["declined"] = "extraction checkpoints not all passed"
            return False
        chosen, cands, plan_s = self._plan_place(V)
        pl["clearance_plan"] = {"requirements": {k: self._place[k] for k in ("cup_clear", "arm_clear", "joint_margin", "continuity", "gripper_cup")}, "offsets_m": self._place["offsets"], "planning_s": plan_s,
                                "candidates": [{k: v for k, v in c.items() if k != "waypoints"} for c in cands], "chosen_dx_m": None if chosen is None else chosen["dx_m"], "chosen": chosen}
        if chosen is None:
            pl["declined"] = "clearance-aware placement: no lateral offset passes the predicted clearance, margin and continuity requirements"
            return False
        dx, dy, geom = chosen["dx_m"], chosen["dy_m"], chosen["target_counter_geom"]
        pl["placement_rule"] = {"dx_m": dx, "dy_m": dy, "target_counter_geom": geom, "counter_lip_y": self.op["counter_lip_y"], "lip_margin_m": P0W.F43["lip_margin_m"],
                                "cup_y_after_carry": [float(V[:, 1].min()) + dy, float(V[:, 1].max()) + dy], "counter_top_z": top}
        if pl["remaining_steps"] < self._place["reserve"]:
            pl["declined"] = f"step budget: {pl['remaining_steps']} remaining < {self._place['reserve']} reserved for placement"
            return False
        self._e2f_saved = (E2F["dy_m"], E2F["target_counter_geom"])
        E2F["dy_m"], E2F["target_counter_geom"] = dy, geom               # as the frozen f043_p0_worker does before its full-task run
        self.carry_settle = E2F["carry_settle_steps"]                    # the two attributes E2full.setup() sets (setup() itself would re-plan)
        tg = [g for g in self.counter_g if self.gname(g) == geom]
        self.obj_other_nt = np.array([g for g in self.obj_other if g not in tg])
        pl["frozen_placement_constants"] = {"carry_settle_steps": self.carry_settle, "drop_m": E2["drop_m"], "clear_dz_m": E2["clear_dz_m"], "withdraw": E2["withdraw"], "release_steps": E2["release_steps"],
                                            "settle_steps": E2["settle_steps"], "budget": E2["budget"], "gripper_far_m": E2["gripper_far_m"], "cup_disturb_m": E2["cup_disturb_m"], "cup_tilt_rad": E2["cup_tilt_rad"]}
        return True

    # ------------------------------------------------------------ clearance-aware placement target (kinematic prediction on the scratch data self.dd)
    def _predict(self, dx, dy, geom):
        """One candidate: lateral carry by dx, forward carry by dy, lowering, release, clear and withdraw, exactly the frozen
        placement() geometry started from the laterally shifted hand pose. Frozen posture-model IK, clearance and margin
        functions on self.dd; the live state self.x is only read."""
        import mujoco
        m, dd, x, c = self.m, self.dd, self.x, self._place
        dd.qpos[:], dd.qvel[:] = x.qpos, 0.0
        mujoco.mj_forward(m, dd)
        b = self.obj_bid["obj"]
        e, Re = self.eef(x).copy(), self.eef_R(x).copy()
        rel = (Re.T @ (x.xpos[b] - e), Re.T @ x.xmat[b].reshape(3, 3))
        top, low = self.geo["counter"]["top_z"], float(self.verts(x)[:, 2].min())
        pL = e + np.array([dx, 0.0, 0.0])
        p1 = pL + np.array([0.0, dy, 0.0])
        p2 = p1 - np.array([0.0, 0.0, low - top - E2["drop_m"]])
        p3 = p2 + np.array([0.0, 0.0, E2["clear_dz_m"]])
        p4 = p3 + np.array(E2["withdraw"])
        tg = [g for g in self.counter_g if self.gname(g) == geom]
        other_nt = np.array([g for g in self.obj_other if g not in tg])
        arm_g = np.array(sorted(self.armcol))
        legs = [("lateral", e, pL, True, self.obj_other), ("forward", pL, p1, True, self.obj_other), ("lower", p1, p2, True, other_nt), ("clear", p2, p3, False, None), ("withdraw", p3, p4, False, None)]
        out = {"dx_m": dx, "feasible": False, "fail": None, "legs": {}, "min_cup_clear_m": 9.0, "cup_pair": None, "min_arm_clear_m": 9.0, "arm_pair": None, "min_joint_margin_rad": 9.0, "max_joint_step_rad": 0.0,
               "min_gripper_cup_after_release_m": None, "substeps": 0}
        for name, pa, pb, carried, others in legs:
            if np.linalg.norm(pb - pa) < 1e-9:
                continue
            L = out["legs"][name] = {"min_cup_clear_m": None, "cup_pair": None, "min_arm_clear_m": 9.0, "min_joint_margin_rad": 9.0, "max_joint_step_rad": 0.0, "substeps": 0}
            if not carried and name == "clear":                          # released: fingers open, the cup stays where it was lowered
                dd.qpos[self.fq[0]], dd.qpos[self.fq[1]] = G.FINGER_OPEN, -G.FINGER_OPEN
            for ps, Rs, _ in G.substeps(pa, Re, pb, Re):
                q0 = dd.qpos[self.qadr].copy()
                err = self._ik(dd, ps, Rs)
                if carried:
                    Rw = dd.site_xmat[self.site].reshape(3, 3)
                    q4 = np.zeros(4)
                    mujoco.mju_mat2Quat(q4, (Rw @ rel[1]).reshape(-1))
                    dd.qpos[self.ojq:self.ojq + 3], dd.qpos[self.ojq + 3:self.ojq + 7] = dd.site_xpos[self.site] + Rw @ rel[0], q4
                mujoco.mj_forward(m, dd)
                out["substeps"] += 1
                L["substeps"] += 1
                js, mg = float(np.max(np.abs(dd.qpos[self.qadr] - q0))), self._margin(dd)
                ac, ap = self.arm_clear(dd)
                L["max_joint_step_rad"], L["min_joint_margin_rad"], L["min_arm_clear_m"] = max(L["max_joint_step_rad"], js), min(L["min_joint_margin_rad"], mg), min(L["min_arm_clear_m"], ac)
                out["max_joint_step_rad"], out["min_joint_margin_rad"] = max(out["max_joint_step_rad"], js), min(out["min_joint_margin_rad"], mg)
                if ac < out["min_arm_clear_m"]:
                    out["min_arm_clear_m"], out["arm_pair"] = ac, ap
                why = None
                if err[0] >= G.IK_POS_TOL or err[1] >= G.IK_ROT_TOL:
                    why = "ik"
                elif js > c["continuity"]:
                    why = "posture_jump"
                elif mg < c["joint_margin"]:
                    why = "joint_margin"
                elif ac < c["arm_clear"]:
                    why = f"arm_clearance {ac:.4f} {ap}"
                if carried:
                    oc, opair = self._mind(dd, self.tgt, others)
                    if L["min_cup_clear_m"] is None or oc < L["min_cup_clear_m"]:
                        L["min_cup_clear_m"], L["cup_pair"] = oc, opair
                    if oc < out["min_cup_clear_m"]:
                        out["min_cup_clear_m"], out["cup_pair"] = oc, opair
                    if why is None and oc < c["cup_clear"]:
                        why = f"cup_clearance {oc:.4f} {opair}"
                else:
                    gc, gp = self._mind(dd, self.tgt, arm_g)
                    if out["min_gripper_cup_after_release_m"] is None or gc < out["min_gripper_cup_after_release_m"]:
                        out["min_gripper_cup_after_release_m"], out["gripper_cup_pair"] = gc, gp
                    if why is None and gc < c["gripper_cup"]:
                        why = f"gripper_cup_after_release {gc:.4f} {gp}"
                if why is not None:
                    out["fail"] = {"leg": name, "reason": why, "hand": ps.tolist()}
                    return out
        out["feasible"] = True
        out["waypoints"] = {"start": e.tolist(), "lateral": pL.tolist(), "carry": p1.tolist(), "place": p2.tolist(), "clear": p3.tolist(), "withdraw": p4.tolist()}
        return out

    def _plan_place(self, V):
        """Smallest feasible lateral offset. For each offset the frozen placement rule gives the shift and the counter-top geom
        under the placed cup; the whole placement trajectory is then predicted."""
        t0 = time.time()
        cands, chosen = [], None
        for dx in self._place["offsets"]:
            dy, geom, why = P0W.F43scene.placement_rule(self, float(V[:, 1].min()), V[:, :2].mean(0) + np.array([dx, 0.0]))    # frozen rule
            if geom is None:
                cands.append({"dx_m": dx, "feasible": False, "fail": {"leg": "placement_rule", "reason": why}, "dy_m": dy, "target_counter_geom": None})
                continue
            r = self._predict(dx, dy, geom)
            r.update({"dy_m": dy, "target_counter_geom": geom})
            cands.append(r)
            if chosen is None and r["feasible"]:
                chosen = r                                               # offsets are ordered by |dx|: the first feasible one is the smallest
                if not self._place["evaluate_all"]:
                    break
        return chosen, cands, round(time.time() - t0, 2)

    def _restore(self):
        s = getattr(self, "_e2f_saved", None)
        if s is not None:
            E2F["dy_m"], E2F["target_counter_geom"] = s
            self._e2f_saved = None

    # ------------------------------------------------------------ outcome summary from the frozen trace (nothing is commanded)
    def _summary(self, tr, dyn, t_handover, registered):
        pl = self._pl or {}
        out = {"handover": pl, "extraction": {"complete": bool(pl.get("extraction_complete")), "checkpoints": pl.get("checkpoints")}, "placement": None, "postconditions": None, "native": None}
        if not tr:
            return out
        ph = {}
        for t in tr:
            ph[t["phase"]] = ph.get(t["phase"], 0) + 1
        place = [t for t in tr if t["phase"] in X.PLACE]
        stop, hold = (dyn or {}).get("stop"), (dyn or {}).get("hold")
        out["steps"] = {"retreat_and_settle": t_handover, "extraction": sum(1 for t in tr if t["phase"] not in X.PLACE and t["phase"] != EW.HOLD), "placement": len(place),
                        "latched_hold": ph.get(EW.HOLD, 0), "total": t_handover + len(tr), "total_horizon": V1["total_horizon"], "within_total_horizon": t_handover + len(tr) <= V1["total_horizon"],
                        "within_official_750": t_handover + len(tr) <= 750, "by_phase": ph}
        out["stop"] = stop and {k: stop[k] for k in ("reason", "phase", "k", "t_env")}
        out["hold"] = hold and {k: hold.get(k) for k in ("class", "invoked", "steps", "stabilised", "end")}
        skills = {"retreat": "recovered" if t_handover else "not_needed", "grasp": bool((pl.get("checkpoints") or {}).get("grasp")), "lift": bool((pl.get("checkpoints") or {}).get("lift")),
                  "extraction": bool(pl.get("extraction_complete")), "placement_handover": "started" if pl.get("placement_started") else (pl.get("declined") or "not reached")}
        if place:
            settle = [t for t in place if t["phase"] == "settle"]
            rel = [t for t in place if t["phase"] == "release"]
            carried = [t for t in place if t["phase"] in ("carry", "carry_settle", "place_lower", "place_settle")]
            tgt = (pl.get("placement_rule") or {}).get("target_counter_geom")
            first_nat = next((t for t in place if t.get("native_reimpl", {}).get("success")), None)
            first_env = next((t for t in place if t.get("native_env")), None)
            out["placement"] = {"phase_steps": {k: v for k, v in ph.items() if k in X.PLACE}, "info": {k: self.place_info[k] for k in ("plan", "release")} if self.place_info else None,
                                "min_arm_clear_m": min(t["arm_clear_m"] for t in place), "min_carried_cup_clear_m": min((t["cup_clear_m"] for t in place if t["phase"] in ("carry", "carry_settle")), default=None),
                                "min_cup_clear_other_while_lowering_m": min((t["cup_clear_other_m"] for t in place if t["phase"] in ("place_lower", "place_settle") and "cup_clear_other_m" in t), default=None),
                                "min_joint_margin_rad": min(min(t["joint_margins"]) for t in place), "max_te_mm": max(t["te_m"] for t in place) * 1e3, "max_rot_err_rad": max(t["rot_err_rad"] for t in place),
                                "max_grasp_drift_m": max((t["grasp_drift_m"] for t in carried if t["grasp_drift_m"] is not None), default=None), "max_grasp_drift_rad": max((t["grasp_drift_rad"] for t in carried if t["grasp_drift_rad"] is not None), default=None),
                                "pads_lost_steps_while_carried": sum(len(t["pads"]) < 2 for t in carried), "robot_fixture_contact_steps": sum(bool(t["robot_fixture_contacts"]) for t in place), "max_base_drift_m": max(t["base_drift_m"] for t in place),
                                "cup_on_counter_first_step": next((t["t_env"] for t in place if tgt in t["cup_contacts"]), None), "pads_off_first_step": next((t["t_env"] for t in rel if not t["robot_cup_contacts"]), None),
                                "native_reimpl_first_true_step": first_nat and first_nat["t_env"], "native_env_first_true_step": first_env and first_env["t_env"]}
            last = place[-1]
            out["postconditions"] = {"placement_sequence_completed": bool(pl.get("placement_returned")), "released": bool(self.released), "verification_steps": len(settle), "verification_steps_expected": E2["settle_steps"],
                                     "no_stop": stop is None, "cup_contacts_only_target_counter_during_verification": bool(settle) and all(t["cup_contacts"] == [tgt] for t in settle),
                                     "no_gripper_cup_contact_during_verification": bool(settle) and all(not t["robot_cup_contacts"] for t in settle), "no_robot_fixture_contact": all(not t["robot_fixture_contacts"] for t in place),
                                     "cup_moved_since_place_max_m": max((t.get("cup_moved_since_place_m", 0.0) for t in settle), default=None), "cup_tilt_since_place_max_rad": max((t.get("cup_tilt_since_place_rad", 0.0) for t in settle), default=None),
                                     "cup_step_motion_last_m": float(np.linalg.norm(np.subtract(settle[-1]["cup_pos"], settle[-2]["cup_pos"]))) if len(settle) > 1 else None,
                                     "gripper_to_cup_min_m_during_verification": min((t["native_reimpl"]["gripper_to_cup_m"] for t in settle), default=None), "gripper_far_threshold_m": E2["gripper_far_m"],
                                     "cup_final_pos": last["cup_pos"], "within_total_horizon": out["steps"]["within_total_horizon"]}
            out["native"] = {"reimplementation_all_verification_steps": bool(len(settle) == E2["settle_steps"] and all(t["native_reimpl"]["success"] for t in settle)), "reimplementation_final": bool(last["native_reimpl"]["success"]),
                             "environment_checker_all_verification_steps": (bool(len(settle) == E2["settle_steps"] and all(t.get("native_env") for t in settle)) if registered else None),
                             "environment_checker_evaluated_steps": sum("native_env" in t for t in place) if registered else 0,
                             "environment_checker_agrees_with_reimplementation": (all(bool(t["native_env"]) == bool(t["native_reimpl"]["success"]) for t in place if "native_env" in t) if registered else None)}
            skills["placement"] = bool(pl.get("placement_returned") and stop is None)
            skills["release"] = bool(self.released)
            skills["verification"] = out["native"]["reimplementation_all_verification_steps"] if not registered else bool(out["native"]["environment_checker_all_verification_steps"])
        out["skills"] = skills
        return out

    @staticmethod
    def _place_cfg(cfg):
        return {"reserve": int(cfg.get("placement_reserve_steps", V1["placement_reserve_steps"])), "offsets": [float(v) for v in cfg.get("lateral_offsets_m", V1["lateral_offsets_m"])],
                "cup_clear": float(cfg.get("pred_cup_clear_m", V1["pred_cup_clear_m"])), "arm_clear": float(cfg.get("pred_arm_clear_m", V1["pred_arm_clear_m"])),
                "joint_margin": float(cfg.get("pred_joint_margin_rad", V1["pred_joint_margin_rad"])), "continuity": float(cfg.get("pred_continuity_rad", V1["pred_continuity_rad"])),
                "gripper_cup": float(cfg.get("pred_gripper_cup_after_release_m", V1["pred_gripper_cup_after_release_m"])), "evaluate_all": bool(cfg.get("evaluate_all_offsets", True))}

    # ------------------------------------------------------------ op: scratch complete task (the registered environment is not stepped)
    def scratch_task(self, cfg):
        import mujoco
        t_env0 = int(self.env.timestep)
        res, _ = self.retreat({})                                      # frozen scratch retreat (or "not_needed")
        out = {"seed": self.seed, "mode": "scratch", "retreat": {k: res.get(k) for k in ("outcome", "steps", "observed_m", "final_arm_clear_m")}}
        if res["outcome"] not in ("recovered", "not_needed"):
            out["outcome"] = "retreat_declined_nothing_run"
            return out, None
        fake = int(res["steps"]) if res["outcome"] == "recovered" else 0
        if fake:
            self.d.qpos[:], self.d.qvel[:] = self._settled[0], 0.0       # settled state in this scratch process only, as the frozen downstream does
            mujoco.mj_forward(self.m, self.d)
        gr = self.grasps(dict(W.J5.J["grasp_cfg"]))
        gdir = Path(cfg["grasp_dir"])
        (ROOT / gdir).mkdir(parents=True, exist_ok=True)
        (ROOT / gdir / f"seed_{self.seed}.json").write_text(json.dumps(gr, default=float))
        self._place, self._pl = self._place_cfg(cfg), None
        if fake:                                                       # relative clock for the frozen reset check, exactly as f048_worker.scratch_check
            stop_cls, _ = self._stop_and_horizon()
            self._proxy = X8.SinceHandover(self.env, fake, stop_cls, None, fake_now=fake)
            self._go_registered = False
            self._gate = {"scratch": True, "snapshot": self.snapshot(), "live": self.snapshot, "p_settled": self.d.xpos[self.base_bid].copy(), "t_handover": t_env0}
        try:
            a, tr = self.auto46({"grasp_dir": str(gdir)})
        finally:
            self._proxy, self._place = None, None
        ps = self._plan_summary(a)
        out.update({"planning": {k: ps[k] for k in ("outcome", "stages", "n_grasps", "plans", "rollouts", "chosen_grasp", "chosen_plan", "algorithm_preflight", "planning_s")},
                    "frozen_dynamic_summary": ps["dynamic"], **self._summary(tr, ps["dynamic"], fake, False), "environment_stepped": int(self.env.timestep) != t_env0})
        self._restore()
        out["outcome"] = self._outcome(out)
        return out, {"extraction_and_placement_trace": tr}

    @staticmethod
    def _outcome(out):
        pc, nat = out.get("postconditions"), out.get("native") or {}
        if not out["extraction"]["complete"]:
            return "extraction_not_completed"
        if pc is None:
            return "extraction_complete_placement_not_started"
        if out.get("stop") is not None:
            return "stopped_during_placement"
        ok = nat.get("environment_checker_all_verification_steps") if nat.get("environment_checker_all_verification_steps") is not None else nat.get("reimplementation_all_verification_steps")
        return "task_complete_native_success" if (ok and pc["placement_sequence_completed"] and pc["released"]) else "placement_completed_native_not_satisfied"

    # ------------------------------------------------------------ op: registered complete task, one attempt, optional read-only cameras
    def reg_task(self, cfg):
        env, d = self.env, self.d
        self._place, self._pl = self._place_cfg(cfg), None
        rec, orig_step = None, None
        cam = cfg.get("cameras")
        if cam:
            rec = Recorder(self, ROOT / cam["dir"], cam["views"], cam["width"], cam["height"], cam["fps"])
            orig_step = env.step

            def step(a):                                               # the action passes through unchanged; the frame is taken after the step returns
                r = orig_step(a)
                rec.capture(env.timestep)
                return r
            rec.capture(env.timestep)                                  # the reset state
            env.step = step
        try:
            out, tr = self.integrate({"clock": cfg.get("clock", "relative"), "grasp_dir": cfg["grasp_dir"]})      # frozen F048 path; placement through extraction_new above
        finally:
            self._place = None
            if rec is not None:
                del env.step                                           # back to the class method
        res = {"seed": self.seed, "mode": "registered", "integration": out}
        xt = (tr or {}).get("extraction_trace") or []
        ext = (out.get("phases") or {}).get("extraction") or {}
        t_h = int((out.get("env_timestep") or {}).get("after_retreat", 0))
        res.update(self._summary(xt, ext.get("dynamic"), t_h, True))
        self._restore()
        if xt:
            import robocasa.utils.object_utils as OU
            res["native_environment_checker_at_end"] = {"_check_success": bool(env._check_success()), "check_obj_any_counter_contact": bool(OU.check_obj_any_counter_contact(env, "obj")),
                                                        "gripper_obj_far": bool(OU.gripper_obj_far(env, "obj")), "true_env_timestep": int(env.timestep)}      # read-only calls on the final state
            res["true_env_timestep_end"] = int(env.timestep)
            res["arm_qvel_abs_max_end"] = float(np.max(np.abs(d.qvel[self.vadr])))
            res["outcome"] = self._outcome(res)
            if res["outcome"] == "task_complete_native_success" and not res["native_environment_checker_at_end"]["_check_success"]:
                res["outcome"] = "placement_completed_native_not_satisfied"
        else:
            res["outcome"] = out.get("outcome")
        if rec is not None:
            rec.close()
            res["recording"] = {"dir": cam["dir"], "views": [c["id"] for c in cam["views"]], "frames": len(rec.meta), "fps": cam["fps"], "width": cam["width"], "height": cam["height"],
                                "capture_overhead_s": round(rec.overhead_s, 2), "frames_equal_env_steps_plus_one": len(rec.meta) == int(env.timestep) + 1, "frame_index": rec.meta}
        return res, tr

    # ------------------------------------------------------------ op: non-moving camera check at the reset state
    def camera_check(self, cfg):
        import hashlib
        import imageio
        d = self.d
        t0, time0 = int(self.env.timestep), float(d.time)
        hh = lambda: {k: hashlib.sha256(np.ascontiguousarray(getattr(d, k)).tobytes()).hexdigest() for k in ("qpos", "qvel", "act", "ctrl", "qacc", "qacc_warmstart", "xpos", "xquat", "site_xpos", "sensordata")}
        mk = ("body_pos", "body_mass", "dof_frictionloss", "dof_damping", "geom_size", "geom_friction", "actuator_gainprm", "actuator_biasprm", "jnt_range")
        mh = lambda: hashlib.sha256(b"".join(np.ascontiguousarray(getattr(self.m, k)).tobytes() for k in mk)).hexdigest()
        h0, m0 = hh(), mh()
        vis0 = (int(self.m.vis.global_.offwidth), int(self.m.vis.global_.offheight))
        rec = Recorder(self, ROOT / cfg["dir"], cfg["views"], cfg["width"], cfg["height"], None)
        t = time.perf_counter()
        frames = rec.frames()
        dt = time.perf_counter() - t
        files = []
        for (cid, _), f in zip(rec.cams, frames):
            p = ROOT / cfg["dir"] / f"{cid}.png"
            imageio.imwrite(str(p), f)
            files.append({"view": cid, "file": str(p.relative_to(ROOT)), "shape": list(f.shape), "mean": float(f.mean()), "std": float(f.std())})
        rec.close()
        h1, m1 = hh(), mh()
        names = [self.m.camera(i).name for i in range(self.m.ncam)]
        return {"seed": self.seed, "environment_stepped": int(self.env.timestep) != t0 or float(d.time) != time0, "live_data_unchanged": {k: h0[k] == h1[k] for k in h0}, "live_model_unchanged": m0 == m1,
                "live_model_offscreen_size_unchanged": vis0 == (int(self.m.vis.global_.offwidth), int(self.m.vis.global_.offheight)), "render_s_for_all_views": round(dt, 3), "files": files, "model_cameras": names,
                "base_xy": d.xpos[self.base_bid][:2].tolist(), "cup_pos": d.xpos[self.obj_bid["obj"]].tolist(), "eef": self.eef(d).tolist()}, None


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
                g = Task(req["seed"], "measuring_cup")
            elif req["op"] == "close":
                proto.write(json.dumps({"ok": True, "result": None}) + "\n")
                break
            elif req["op"] in ("scratch_task", "reg_task", "camera_check"):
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
