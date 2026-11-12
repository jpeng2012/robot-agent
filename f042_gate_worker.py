#!/usr/bin/env python3
"""F042 Phase 1A: drawer-retrieval feasibility gate worker (evaluation-only, uncommitted; robocasa env, Python 3.11).

  python f042_gate_worker.py        JSON-lines protocol: init {seed}, e0, e0b {seed-independent registered thresholds}, close

Task: RoboCasa native PickPlaceDrawerToCounter, layout 1 / style 1, PandaOmron, native robot placement (no override), the
robosuite composite controller (arm OSC_POSE delta in the base frame, 20 Hz, default null-space posture), base and torso
commands held at zero. The only task change is the object group: F042DishBrush copies the native object configs with
obj_groups="dish_brush" (exclude_obj_groups dropped); drawer opening, placement regions, distractor and success are native.

E0 (no motion; the scene is only built and reset): drawer fraction / joint / interior, counter front edge, dish brush pose,
yaw, oriented footprint and exposure in front of the counter edge, base placement and base-to-drawer distance, and a
scratch-IK continuation check (no posture term; F041 showed it is optimistic) of the planned path
lateral -> transit -> pre_grasp -> grasp -> lift -> place -> retreat for both top-down wrist rolls, with per-segment joint
margins, arm/gripper clearance to fixtures and the target, and scratch contacts.
E0b (motion, free space only): the real OSC follows lateral -> transit -> pre_grasp (above the opening, never below
max(counter top, object top) + PRE_DZ) with bounded lookahead, then holds; it stops on the first registered threshold
violation (see THRESHOLDS) and never moves toward the object.
"""
import hashlib
import importlib.util
import json
import os
import platform
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("f041v2", ROOT / "f041_drawer_worker_v2.py")
F041 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(F041)
axis_angle, substeps = F041._axis_angle, F041.Backend._substeps  # shared, unchanged F041 path interpolation

LAYOUT_ID, STYLE_ID, CONTROL_FREQ = 1, 1, 20
ARM_JOINTS = F041.ARM_JOINTS
GRIPPER_MAX_OPEN = 0.08     # Panda finger opening (m)
GRASP_WIDTH_MAX = 0.075     # graspable short-axis width with margin (m)
PRE_DZ = 0.10               # pre-grasp height above max(counter top, object top) (m)
SAFE_DZ = 0.20              # transit height above the counter top (m)
GRASP_BELOW_TOP = 0.02      # grip site below the object top at grasp (m)
FINGERTIP_BELOW_SITE = 0.0114  # Panda fingertip body below the grip site along the approach (F041 probe)
BOTTOM_MARGIN = 0.01        # fingertip above the drawer interior bottom (m)
LIFT_DZ = 0.15              # lift to this height above the counter top (m)
PLACE_BACK = 0.15           # counter placement point this far behind the counter front edge (m)
PLACE_DX = (-0.25, 0.0, 0.25)
RETREAT = 0.25              # native gripper_obj_far threshold (m)
RETREAT_DIR = (0.0, -0.6, 0.8)  # plan v2: retreat toward the robot and up (unit; a straight-up retreat hit the wall cabinet)
GRASP_EDGE = 0.03           # plan v2: grasp candidates at least this far from the object's long-axis ends (m)
STATIC_ROBOT_PREFIX = ("mobilebase0", "robot0_link0")  # static w.r.t. the base: excluded from moving-arm clearance
JOINT_MARGIN_OK = 0.05      # E0 scratch feasibility margin (rad)
CLEAR_RADIUS, CLEAR_DISTMAX = 0.40, 0.20
IK_ITERS, IK_POS_TOL, IK_ROT_TOL = 200, 0.003, 0.03
LOOKAHEAD, TRACK_POS, TRACK_ROT, SERVO_TOL, ROT_TOL, MAX_STEP = 4, 0.01, 0.08, 0.004, 0.05, 0.015
BUDGET = {"lateral": 300, "transit": 300, "pre_grasp": 200, "hold": 20}
E1A = {  # F042 Phase 1B (E1a) constants and stop rules, registered before physical execution
    "grasp_depth_below_local_top_m": 0.015, "fingertip_above_bottom_min_m": 0.02, "width_margin_m": 0.005,
    "lift_off_m": 0.02, "extract_margin_m": 0.03, "clear_above_m": 0.03, "near_max_step_m": 0.004,
    "clearance_free_stop_m": 0.03, "clearance_near_stop_m": 0.015, "plan_clearance_min_m": 0.018,
    "te_near_stop_m": 0.01, "rot_near_stop_rad": 0.10, "slip_stop_m": 0.01, "close_steps": 25, "verify_steps": 20,
    "budget": {"descend": 200, "lift_off": 60, "slide": 200, "lift": 300}, "grasp_candidates": 15}
NEAR_PHASES = ("descend", "close", "lift_off", "slide", "lift", "verify")
THRESHOLDS = {  # E0b stop rules, registered before physical execution
    "joint_margin_stop_rad": 0.02, "joint_margin_warn_rad": 0.05,
    "te_stop_m": 0.03, "rot_err_stop_rad": 0.15, "sustain_steps": 10,
    "clearance_stop_m": 0.03, "base_drift_stop_m": 0.002, "stall_window_steps": 40, "stall_progress_m": 0.002,
    "any_unexpected_contact_stops": True}


def _l(v):
    return [float(x) for x in v]


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def make_task_class(group="dish_brush"):
    from robocasa.environments.kitchen.atomic.kitchen_pick_place import PickPlaceDrawerToCounter

    class F042DishBrush(PickPlaceDrawerToCounter):
        """Native PickPlaceDrawerToCounter with the target object group pinned to dish_brush (all else native)."""

        def _get_obj_cfgs(self):
            cfgs = super()._get_obj_cfgs()
            assert cfgs[0]["name"] == "obj"
            cfgs[0] = {**cfgs[0], "obj_groups": group}
            cfgs[0].pop("exclude_obj_groups", None)
            return cfgs

    return F042DishBrush


class Gate:
    def __init__(self, seed, group="dish_brush"):
        import robocasa  # noqa: F401
        import robosuite
        from robosuite.controllers import load_composite_controller_config
        self.seed = int(seed)
        self.group = group
        cls = make_task_class(group)
        t = time.time()
        self.env = robosuite.make(env_name=cls.__name__, robots="PandaOmron",
                                  controller_configs=load_composite_controller_config(controller=None, robot="PandaOmron"),
                                  layout_ids=LAYOUT_ID, style_ids=STYLE_ID, seed=self.seed, obj_registries=("lightwheel",),
                                  translucent_robot=False, has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False,
                                  ignore_done=True, control_freq=CONTROL_FREQ, horizon=1_000_000)
        self.build_s = round(time.time() - t, 1)
        self.env.reset()
        self._refs()

    # ------------------------------------------------------------ references and geometry
    def _refs(self):
        e = self.env
        mw = e.sim.model
        self.m, self.d = mw._model, e.sim.data._data
        m = self.m
        r = e.robots[0]
        self.site = mw.site_name2id(r.gripper["right"].important_sites["grip_site"])
        self.base_bid = mw.body_name2id("mobilebase0_base")
        name = lambda g: m.geom(g).name or ""
        bname = lambda g: m.body(m.geom_bodyid[g]).name
        pref = ("robot0", "gripper0", "mobilebase0")
        self.robot = {g for g in range(m.ngeom) if name(g).startswith(pref) or bname(g).startswith(pref)}
        self.base_g = {g for g in self.robot if name(g).startswith("mobilebase0") or bname(g).startswith("mobilebase0")}
        self.grip_g = {g for g in self.robot if name(g).startswith("gripper0") or bname(g).startswith("gripper0")}
        col = lambda g: bool(m.geom_contype[g] or m.geom_conaffinity[g])
        static = {g for g in self.robot if name(g).startswith(STATIC_ROBOT_PREFIX) or bname(g).startswith(STATIC_ROBOT_PREFIX)}
        self.armcol = [g for g in self.robot - self.base_g - static if col(g)]
        self.staticcol = [g for g in static if col(g)]
        self.basecol = [g for g in self.base_g if col(g)]
        self.drawer = e.drawer
        self.drawer_g = {g for g in range(m.ngeom) if (name(g).startswith(self.drawer.name) or bname(g).startswith(self.drawer.name)) and col(g)}
        self.counter_g = {g for g in range(m.ngeom) if (name(g).startswith("counter") or bname(g).startswith("counter")) and col(g)}
        self.obj_g = {k: {mw.geom_name2id(g) for g in o.contact_geoms} for k, o in e.objects.items()}
        self.obj_bid = {k: mw.body_name2id(o.root_body) for k, o in e.objects.items()}
        self.envcol = np.array([g for g in range(m.ngeom) if g not in self.robot and col(g)])
        self.qadr = [int(m.jnt_qposadr[m.joint(j).id]) for j in ARM_JOINTS]
        self.vadr = [int(m.jnt_dofadr[m.joint(j).id]) for j in ARM_JOINTS]
        self.rng = np.array([m.jnt_range[m.joint(j).id] for j in ARM_JOINTS])
        self.jname = self.drawer.door_joint_names[0]
        self.jid = m.joint(self.jname).id

    def eef(self, d=None):
        return (d or self.d).site_xpos[self.site].copy()

    def eef_R(self, d=None):
        return (d or self.d).site_xmat[self.site].reshape(3, 3).copy()

    def base(self):
        return self.d.xpos[self.base_bid].copy()

    def gname(self, g):
        return self.m.geom(g).name or f"geom{g}@{self.m.body(self.m.geom_bodyid[g]).name}"

    def geometry(self):
        e, d = self.env, self.d
        from robosuite.utils import transform_utils as T
        ds = self.drawer.get_door_state(e)
        frac = float(min(ds.values()))
        p0, px, py, pz = list(self.drawer.get_int_sites(relative=False).values())[0]
        c = e.counter
        cs = c.get_ext_sites(relative=False)
        counter_front_y = float(min(s[1] for s in cs))
        counter_top = float(max(s[2] for s in cs))
        o = e.objects["obj"]
        pos = d.xpos[self.obj_bid["obj"]].copy()
        quat = T.convert_quat(d.xquat[self.obj_bid["obj"]], to="xyzw")
        bbox = np.array(o.get_bbox_points(trans=pos, rot=quat))
        xy = bbox[:, :2] - bbox[:, :2].mean(0)
        w, V = np.linalg.eigh(xy.T @ xy)
        short_ax, long_ax = V[:, 0], V[:, 1]
        width = float(np.ptp(xy @ short_ax))
        length = float(np.ptp(xy @ long_ax))
        yaw = float(np.degrees(np.arctan2(long_ax[1], long_ax[0])))
        open_dir = np.array([0.0, -1.0])  # layout-1 drawers open toward -y (F041 E0); verified below from the joint axis
        ax = d.xmat[self.m.jnt_bodyid[self.jid]].reshape(3, 3) @ self.m.jnt_axis[self.jid]
        # exposure: share of the footprint (sampled) in front of the counter front edge and inside the drawer interior
        g = np.linspace(-0.5, 0.5, 21)
        pts = np.array([bbox[:, :2].mean(0) + a * length * long_ax + b * width * short_ax for a in g for b in g])
        inner_front = float(min(p0[1], py[1]))
        inside = (pts[:, 0] >= min(p0[0], px[0])) & (pts[:, 0] <= max(p0[0], px[0])) & (pts[:, 1] >= inner_front) & (pts[:, 1] <= max(p0[1], py[1]))
        exposed = inside & (pts[:, 1] < counter_front_y)
        base_drawer = self.min_dist(self.staticcol, self.drawer_g)
        # plan v2 grasp point: the candidate along the long axis (>= GRASP_EDGE from the ends) farthest from the counter edge
        cen = bbox[:, :2].mean(0)
        cands = [cen + t * long_ax for t in np.linspace(-length / 2 + GRASP_EDGE, length / 2 - GRASP_EDGE, 9)]
        gxy = min(cands, key=lambda q: q[1]) if open_dir[1] < 0 else max(cands, key=lambda q: q[1])
        return {"drawer": {"fixture": self.drawer.name, "pos": _l(self.drawer.pos), "size": _l(self.drawer.size), "door_state": {k: float(v) for k, v in ds.items()},
                           "fraction_robocasa": frac, "joint": self.jname, "joint_qpos": float(d.qpos[self.m.jnt_qposadr[self.jid]]),
                           "joint_range_model": _l(self.m.jnt_range[self.jid]), "joint_info_range": _l(self.drawer._joint_infos[self.jname]["range"]),
                           "normalisation_m": float(self.drawer.size[1] * 0.55), "joint_axis_world": _l(ax),
                           "interior_world": {"p0": _l(p0), "px": _l(px), "py": _l(py), "pz": _l(pz)}, "interior_bottom_z": float(p0[2]),
                           "interior_front_y": inner_front, "exposed_depth_m": float(counter_front_y - inner_front),
                           "f041_open_predicate_fraction_ge_0.95": frac >= 0.95},
                "counter": {"fixture": c.name, "front_y": counter_front_y, "top_z": counter_top},
                "object": {"model": os.path.relpath(o.mjcf_path, os.path.dirname(os.path.dirname(o.mjcf_path))) if hasattr(o, "mjcf_path") else o.name,
                           "pos": _l(pos), "yaw_long_axis_deg": yaw, "footprint_long_m": length, "footprint_short_m": width,
                           "height_m": float(np.ptp(bbox[:, 2])), "top_z": float(bbox[:, 2].max()), "bottom_z": float(bbox[:, 2].min()),
                           "short_axis": _l(short_ax), "long_axis": _l(long_ax), "grasp_xy": _l(gxy),
                           "grasp_offset_from_centre_m": float(np.linalg.norm(gxy - cen)), "grasp_to_counter_edge_m": float(counter_front_y - gxy[1]), "inside_drawer_share": float(inside.mean()),
                           "exposed_share": float(exposed.mean()), "graspable_width": width <= GRASP_WIDTH_MAX,
                           "inside_native": bool(__import__("robocasa.utils.object_utils", fromlist=["x"]).obj_inside_of(e, "obj", self.drawer))},
                "distractor": {"pos": _l(d.xpos[self.obj_bid["distr"]])} if "distr" in self.obj_bid else None,
                "base": {"pos": _l(self.base()), "yaw_deg": float(np.degrees(np.arctan2(*(d.xmat[self.base_bid].reshape(3, 3)[[1, 0], 0])))),
                         "min_static_robot_to_drawer_m": base_drawer[0], "pair": base_drawer[1], "ep_meta_init": _l(e.get_ep_meta()["init_robot_base_pos"])},
                "eef_home": _l(self.eef()), "lang": e.get_ep_meta()["lang"], "native_success_at_reset": bool(e._check_success()),
                "open_dir_assumed": _l(open_dir)}

    def min_dist(self, A, B, d=None):
        import mujoco
        d = d or self.d
        best = (None, None)
        for a in A:
            for b in B:
                x = float(mujoco.mj_geomDistance(self.m, d, int(a), int(b), CLEAR_DISTMAX, None))
                if best[0] is None or x < best[0]:
                    best = (x, [self.gname(a), self.gname(b)])
        return best

    def clearance(self, d=None, exclude_target=True):
        """Min distance from moving arm/gripper collision geoms (mobile base and robot0_link0 excluded) near the hand to non-robot geoms near the hand:
        overall (target object excluded), drawer, counter, target object."""
        import mujoco
        d = d or self.d
        m = self.m
        eef = self.eef(d)
        near = self.envcol[np.linalg.norm(d.geom_xpos[self.envcol] - eef, axis=1) - m.geom_rbound[self.envcol] < CLEAR_RADIUS]
        rnear = [g for g in self.armcol if np.linalg.norm(d.geom_xpos[g] - eef) - m.geom_rbound[g] < CLEAR_RADIUS]
        tgt = self.obj_g.get("obj", set())
        out = {"env": (None, None), "drawer": None, "counter": None, "target": None}
        for og in near:
            for rg in rnear:
                x = float(mujoco.mj_geomDistance(m, d, int(rg), int(og), CLEAR_DISTMAX, None))
                key = "target" if og in tgt else "drawer" if og in self.drawer_g else "counter" if og in self.counter_g else None
                if key and (out[key] is None or x < out[key]):
                    out[key] = x
                if og not in tgt and (out["env"][0] is None or x < out["env"][0]):
                    out["env"] = (x, [self.gname(rg), self.gname(og)])
        return out

    # ------------------------------------------------------------ planning (shared by E0 and E0b)
    def rolls(self, geo):
        s = np.array([*geo["object"]["short_axis"], 0.0])
        z = np.array([0.0, 0.0, -1.0])
        R = lambda x: np.column_stack([x, np.cross(z, x), z])
        return {"roll_a": R(s), "roll_b": R(-s)}

    def segments(self, geo, Rt, place_dx=0.0):
        o, c, dr = geo["object"], geo["counter"], geo["drawer"]
        ox, oy = o["grasp_xy"]
        top = max(c["top_z"], o["top_z"])
        pre = np.array([ox, oy, top + PRE_DZ])
        hi = np.array([ox, oy, c["top_z"] + SAFE_DZ])
        cur, Rc = self.eef(), self.eef_R()
        lat = np.array([hi[0], cur[1], hi[2]])
        gz = max(o["top_z"] - GRASP_BELOW_TOP, dr["interior_bottom_z"] + FINGERTIP_BELOW_SITE + BOTTOM_MARGIN)
        grasp = np.array([ox, oy, gz])
        lift = np.array([ox, oy, c["top_z"] + LIFT_DZ])
        place = np.array([dr["pos"][0] + place_dx, c["front_y"] + PLACE_BACK, c["top_z"] + (o["pos"][2] - o["bottom_z"]) + 0.01 + (gz - o["pos"][2])])
        rd = np.array(RETREAT_DIR) / np.linalg.norm(RETREAT_DIR)
        return [("lateral", lat, Rc), ("transit", hi, Rt), ("pre_grasp", pre, Rt), ("grasp", grasp, Rt), ("lift", lift, Rt),
                ("place_transit", place + np.array([0, 0, LIFT_DZ]), Rt), ("place", place, Rt), ("retreat", place + rd * RETREAT, Rt)]

    def ik_path(self, geo, Rt, place_dx=0.0):
        import mujoco
        m = self.m
        dd = mujoco.MjData(m)
        dd.qpos[:], dd.qvel[:] = self.d.qpos, 0.0
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        p_prev, R_prev = self.eef(), self.eef_R()
        out, ok = {}, True
        for name, p, R in self.segments(geo, Rt, place_dx):
            we = wr = 0.0
            mm = np.inf
            clr = {"env": np.inf, "drawer": np.inf, "counter": np.inf, "target": np.inf}
            bad = set()
            n = 0
            for ps, Rs, _ in substeps(p_prev, R_prev, p, R):
                n += 1
                for _ in range(IK_ITERS):
                    mujoco.mj_kinematics(m, dd)
                    mujoco.mj_comPos(m, dd)
                    err = ps - dd.site_xpos[self.site]
                    rerr = axis_angle(Rs @ dd.site_xmat[self.site].reshape(3, 3).T)
                    if np.linalg.norm(err) < IK_POS_TOL * 0.3 and np.linalg.norm(rerr) < IK_ROT_TOL * 0.3:
                        break
                    mujoco.mj_jacSite(m, dd, jp, jr, self.site)
                    J = np.vstack([jp[:, self.vadr], jr[:, self.vadr]])
                    dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(6), np.concatenate([err, rerr]))
                    dd.qpos[self.qadr] = np.clip(dd.qpos[self.qadr] + np.clip(dq, -0.05, 0.05), self.rng[:, 0] + 0.01, self.rng[:, 1] - 0.01)
                mujoco.mj_forward(m, dd)
                q = dd.qpos[self.qadr]
                we, wr = max(we, float(np.linalg.norm(err))), max(wr, float(np.linalg.norm(rerr)))
                mm = min(mm, float(np.min(np.minimum(q - self.rng[:, 0], self.rng[:, 1] - q))))
                cl = self.clearance(dd)
                for k in clr:
                    v = cl[k][0] if k == "env" else cl[k]
                    if v is not None:
                        clr[k] = min(clr[k], v)
                tgt = self.obj_g.get("obj", set())
                for ct in dd.contact[: dd.ncon]:
                    g1, g2 = int(ct.geom1), int(ct.geom2)
                    r1, r2 = g1 in self.robot, g2 in self.robot
                    if r1 == r2:
                        continue
                    rg, og = (g1, g2) if r1 else (g2, g1)
                    if not (name in ("grasp", "lift") and rg in self.grip_g and og in tgt):  # scratch: the object is not carried
                        bad.add(f"{self.gname(rg)}~{self.gname(og)}")
            s_ok = bool(we < IK_POS_TOL and wr < IK_ROT_TOL and mm >= JOINT_MARGIN_OK and not bad)
            jm = np.minimum(dd.qpos[self.qadr] - self.rng[:, 0], self.rng[:, 1] - dd.qpos[self.qadr])
            out[name] = {"ok": s_ok, "target": _l(p), "substeps": n, "max_pos_err_m": we, "max_rot_err_rad": wr, "min_joint_margin_rad": mm,
                         "end_joint_margins": _l(jm), "q_end": _l(dd.qpos[self.qadr]),
                         "min_clearance_m": {k: (None if v == np.inf else v) for k, v in clr.items()}, "contacts": sorted(bad)[:8]}
            ok &= s_ok
            p_prev, R_prev = p, R
        return ok, out

    def e0(self):
        geo = self.geometry()
        res = {}
        for rk, Rt in self.rolls(geo).items():
            res[rk] = {}
            for dx in PLACE_DX:
                ok, out = self.ik_path(geo, Rt, dx)
                res[rk][str(dx)] = {"ok": ok, "segments": out,
                                    "first_fail": next((k for k, v in out.items() if not v["ok"]), None),
                                    "place_to_distractor_m": None if geo["distractor"] is None else float(np.linalg.norm(
                                        np.array(out["place"]["target"][:2]) - np.array(geo["distractor"]["pos"][:2])))}
        return {"seed": self.seed, "geometry": geo, "ik": res, "info": self.info()}

    def info(self):
        import mujoco
        import robocasa
        import robosuite
        r = self.env.robots[0]
        cc = r.composite_controller.part_controllers["right"]
        return {"task": "PickPlaceDrawerToCounter (dish_brush pinned)", "layout_style": [LAYOUT_ID, STYLE_ID], "seed": self.seed, "robot": "PandaOmron",
                "controller": type(r.composite_controller).__name__, "arm_controller": type(cc).__name__, "kp": _l(cc.kp[:3]),
                "nullspace_initial_joint": _l(cc.initial_joint), "control_freq": CONTROL_FREQ, "env_build_s": self.build_s,
                "joint_ranges": {j: _l(r_) for j, r_ in zip(ARM_JOINTS, self.rng)},
                "constants": {k: v for k, v in globals().items() if k.isupper() and isinstance(v, (int, float, tuple, dict))},
                "versions": {"python": platform.python_version(), "robosuite": robosuite.__version__, "mujoco": mujoco.__version__,
                             "worker_sha256": _sha(__file__), "f041_v2_sha256": _sha(ROOT / "f041_drawer_worker_v2.py"),
                             "robocasa_path": robocasa.__path__[0]}}

    # ------------------------------------------------------------ E0b: monitored free-space approach to the pre-grasp
    def act(self, dpos, drot, grip=-1.0):
        Rb = self.d.xmat[self.base_bid].reshape(3, 3)
        a = np.zeros(12)
        a[0:3] = np.clip(Rb.T @ dpos / 0.05, -1, 1)
        a[3:6] = np.clip(Rb.T @ drot / 0.5, -1, 1)
        a[6] = grip
        a[11] = -1.0
        self.env.step(a)

    def e0b(self, roll):
        geo = self.geometry()
        Rt = self.rolls(geo)[roll]
        segs = [s for s in self.segments(geo, Rt) if s[0] in ("lateral", "transit", "pre_grasp")]
        ik_ok, ik = self.ik_path(geo, Rt)
        TH = THRESHOLDS
        base0 = self.base()
        trace, stop = [], None
        over = {"te": 0, "rot": 0}

        def step_log(phase, ps, Rs, line):
            q = self.d.qpos[self.qadr]
            jm = np.minimum(q - self.rng[:, 0], self.rng[:, 1] - q)
            e = self.eef()
            p0, p1 = line
            dv = p1 - p0
            u = float(np.clip((e - p0) @ dv / max(dv @ dv, 1e-12), 0, 1))
            te = float(np.linalg.norm(e - p0 - u * dv))
            rot = float(np.linalg.norm(axis_angle(Rs @ self.eef_R().T)))
            cl = self.clearance()
            cont = []
            for ct in self.d.contact[: self.d.ncon]:
                g1, g2 = int(ct.geom1), int(ct.geom2)
                if (g1 in self.robot) != (g2 in self.robot):
                    cont.append(f"{self.gname(g1)}~{self.gname(g2)}")
            drift = float(np.linalg.norm(self.base()[:2] - base0[:2]))
            trace.append({"k": len(trace), "t_env": int(self.env.timestep), "phase": phase, "eef": [round(v, 5) for v in e], "q": [round(float(v), 5) for v in q],
                          "joint_margins": [round(float(v), 5) for v in jm], "te_m": round(te, 5), "rot_err_rad": round(rot, 5),
                          "clear_env_m": cl["env"][0], "clear_pair": cl["env"][1], "clear_drawer_m": cl["drawer"], "clear_counter_m": cl["counter"],
                          "clear_target_m": cl["target"], "contacts": cont, "base_drift_m": round(drift, 6)})
            over["te"] = over["te"] + 1 if te > TH["te_stop_m"] else 0
            over["rot"] = over["rot"] + 1 if rot > TH["rot_err_stop_rad"] else 0
            if cont and TH["any_unexpected_contact_stops"]:
                return f"unexpected contact {cont[:3]}"
            if float(jm.min()) < TH["joint_margin_stop_rad"]:
                return f"joint margin {float(jm.min()):.4f} rad < stop ({ARM_JOINTS[int(np.argmin(jm))]})"
            if cl["env"][0] is not None and cl["env"][0] < TH["clearance_stop_m"]:
                return f"clearance {cl['env'][0]:.4f} m < stop ({cl['env'][1]})"
            if drift > TH["base_drift_stop_m"]:
                return f"base drift {drift:.4f} m"
            if over["te"] >= TH["sustain_steps"]:
                return f"tracking error > {TH['te_stop_m']} m for {TH['sustain_steps']} steps"
            if over["rot"] >= TH["sustain_steps"]:
                return f"orientation error > {TH['rot_err_stop_rad']} rad for {TH['sustain_steps']} steps"
            return None

        phases = []
        for name, p, R in segs:
            p_start = self.eef()
            subs = substeps(p_start, self.eef_R(), p, R)
            i, n, conv = 0, 0, False
            hist = []
            L = LOOKAHEAD if name in ("lateral", "transit") else 0
            for n in range(BUDGET[name]):
                while True:
                    ps, Rs, _ = subs[i]
                    err, rerr = ps - self.eef(), axis_angle(Rs @ self.eef_R().T)
                    if i < len(subs) - 1 and np.linalg.norm(err) < TRACK_POS and np.linalg.norm(rerr) < TRACK_ROT:
                        i += 1
                        continue
                    ahead = [k for k in range(i + 1, min(i + L, len(subs) - 1) + 1)
                             if np.linalg.norm(subs[k][0] - self.eef()) < TRACK_POS and np.linalg.norm(axis_angle(subs[k][1] @ self.eef_R().T)) < TRACK_ROT]
                    if ahead:
                        i = ahead[-1]
                        continue
                    break
                if i == len(subs) - 1 and np.linalg.norm(err) < SERVO_TOL and np.linalg.norm(rerr) < ROT_TOL:
                    conv = True
                    break
                R_ref = subs[i][1]  # attempt 2: orientation the hand should have at the reached path point (tracking reference)
                j = min(i + L, len(subs) - 1)
                ps, Rs, _ = subs[j]
                err, rerr = ps - self.eef(), axis_angle(Rs @ self.eef_R().T)
                dv = 0.8 * err
                if np.linalg.norm(dv) > MAX_STEP:
                    dv = dv / np.linalg.norm(dv) * MAX_STEP
                self.act(dv, np.clip(0.5 * rerr, -0.1, 0.1))
                why = step_log(name, ps, R_ref, (p_start, p))
                hist.append(float(np.linalg.norm(p - self.eef())))
                if why is None and len(hist) > THRESHOLDS["stall_window_steps"] and \
                        hist[-1 - THRESHOLDS["stall_window_steps"]] - hist[-1] < THRESHOLDS["stall_progress_m"] and hist[-1] > SERVO_TOL:
                    why = f"stall: < {THRESHOLDS['stall_progress_m']} m progress in {THRESHOLDS['stall_window_steps']} steps"
                if why is not None:
                    stop = {"phase": name, "step": len(trace), "reason": why}
                    break
            phases.append({"phase": name, "steps": n + (0 if conv else 1), "converged": conv})
            if stop or not conv:
                if not conv and stop is None:
                    stop = {"phase": name, "step": len(trace), "reason": f"{name} did not converge in {BUDGET[name]} steps"}
                break
        if stop is None:
            for _ in range(BUDGET["hold"]):
                self.act(np.zeros(3), np.clip(0.5 * axis_angle(Rt @ self.eef_R().T), -0.1, 0.1))
                why = step_log("hold", segs[-1][1], Rt, (segs[-1][1], segs[-1][1]))
                if why:
                    stop = {"phase": "hold", "step": len(trace), "reason": why}
                    break
        else:
            for _ in range(10):  # stop: hold position (no further approach), log only
                self.act(np.zeros(3), np.zeros(3))
                step_log("stopped_hold", self.eef(), self.eef_R(), (self.eef(), self.eef()))
        q_exec = trace[-1]["q"] if trace else None
        return {"seed": self.seed, "roll": roll, "geometry": geo, "thresholds": THRESHOLDS, "phases": phases, "stop": stop,
                "reached_pre_grasp": stop is None, "ik_pre_grasp": ik.get("pre_grasp"), "ik_path_ok": ik_ok,
                "q_exec_end": q_exec, "q_ik_pre_grasp": ik["pre_grasp"]["q_end"],
                "max_abs_q_diff_exec_vs_ik": None if q_exec is None else float(np.max(np.abs(np.array(q_exec) - np.array(ik["pre_grasp"]["q_end"])))),
                "trace": trace, "info": self.info()}


# ---------------------------------------------------------------------------------------------- F042 Phase 1B (E1a)
def _mesh_or_prim_ray(m, d, g, pnt, vec):
    import mujoco
    if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
        return float(mujoco.mj_rayMesh(m, d, g, pnt, vec))
    return float(mujoco.mju_rayGeom(d.geom_xpos[g], d.geom_xmat[g], m.geom_size[g], pnt, vec, m.geom_type[g]))


class GateE1a(Gate):
    """E1a: monitored grasp and extraction (no placement). Plan check (no motion) and execution share one plan."""

    def ray_target(self, pnt, vec, d=None):
        d = d or self.d
        best = None
        for g in self.obj_g["obj"]:
            x = _mesh_or_prim_ray(self.m, d, g, np.asarray(pnt, float), np.asarray(vec, float))
            if x >= 0 and (best is None or x < best):
                best = x
        return best

    def local_geometry(self, geo):
        """Grasp point from local geometry (plan attempt 2): candidates along the long axis (>= GRASP_EDGE from the ends);
        for each, the local top (downward ray) and the width along the finger axis at pad height (horizontal rays), both
        against the target's own collision geoms. Feasible: fingertips >= fingertip_above_bottom_min above the drawer
        bottom, width + 2 x margin <= gripper opening, and the grasp point in front of the counter edge. Chosen: the
        feasible candidate farthest from the counter edge (most exposed). None feasible -> no motion."""
        o = geo["object"]
        cen = np.array(o["pos"][:2])
        la = np.array(o["long_axis"])
        L = o["footprint_long_m"]
        cands = []
        for t in np.linspace(-L / 2 + GRASP_EDGE, L / 2 - GRASP_EDGE, 15):
            xy = cen + t * la
            loc = self._local_at(geo, xy)
            loc["t"], loc["xy"] = float(t), _l(xy)
            loc["feasible"] = bool(loc.get("max_width_m") is not None and loc["max_width_m"] + 2 * E1A["width_margin_m"] <= GRIPPER_MAX_OPEN
                                   and loc["fingertip_above_bottom_m"] >= E1A["fingertip_above_bottom_min_m"]
                                   and xy[1] < geo["counter"]["front_y"])
            cands.append(loc)
        feas = [c for c in cands if c["feasible"]]
        best = min(feas, key=lambda c: c["xy"][1]) if feas else None
        return {"candidates": cands, "chosen": best, **(best or {})}

    def _local_at(self, geo, xy):
        o = geo["object"]
        gx, gy = xy
        down = self.ray_target([gx, gy, o["top_z"] + 0.2], [0, 0, -1])
        top_local = None if down is None else o["top_z"] + 0.2 - down
        out = {"local_top_z": top_local}
        if top_local is None:
            out.update({"max_width_m": None, "fingertip_above_bottom_m": -1.0})
            return out
        gz = top_local - E1A["grasp_depth_below_local_top_m"]
        sa = np.array([*o["short_axis"], 0.0])
        widths = []
        for dz in (0.0, -0.008, 0.008):  # pad height span
            c = np.array([gx, gy, gz + dz])
            a = self.ray_target(c + sa * 0.15, -sa)
            b = self.ray_target(c - sa * 0.15, sa)
            widths.append(None if a is None or b is None else 0.30 - a - b)
        w = [v for v in widths if v is not None]
        out.update({"grasp_site_z": gz, "width_at_pads_m": widths, "max_width_m": max(w) if w else None,
                    "fingertip_z": gz - FINGERTIP_BELOW_SITE, "fingertip_above_bottom_m": gz - FINGERTIP_BELOW_SITE - geo["drawer"]["interior_bottom_z"]})
        return out

    def e1a_plan_segments(self, geo, loc, Rt):
        """lateral -> transit -> pre_grasp (free) ; descend -> [close] -> lift_off -> slide -> lift (near, object carried after close)."""
        o, c, dr = geo["object"], geo["counter"], geo["drawer"]
        gx, gy = loc["xy"]
        gz = loc["grasp_site_z"]
        cur, Rc = self.eef(), self.eef_R()
        hi = np.array([gx, gy, c["top_z"] + SAFE_DZ])
        lat = np.array([hi[0], cur[1], hi[2]])
        pre = np.array([gx, gy, max(c["top_z"], o["top_z"]) + PRE_DZ])
        grasp = np.array([gx, gy, gz])
        off = grasp + np.array([0, 0, E1A["lift_off_m"]])
        # slide toward the opening direction (-y) until the object's footprint is in front of the counter edge by a margin
        ymax = self.obj_bbox()[:, 1].max()
        d_out = max(0.0, ymax - (c["front_y"] - E1A["extract_margin_m"]))
        ymin_after = self.obj_bbox()[:, 1].min() - d_out
        slide = off + np.array([0, -d_out, 0])
        z_clear = max(c["top_z"], dr["interior_world"]["pz"][2]) + E1A["clear_above_m"]  # object bottom above counter top / drawer top
        lift = slide + np.array([0, 0, max(0.0, z_clear - (o["bottom_z"] + E1A["lift_off_m"]))])
        return [("lateral", lat, Rc, False), ("transit", hi, Rt, False), ("pre_grasp", pre, Rt, False), ("descend", grasp, Rt, False),
                ("lift_off", off, Rt, True), ("slide", slide, Rt, True), ("lift", lift, Rt, True)], \
            {"slide_m": d_out, "object_min_y_after_slide": float(ymin_after), "interior_front_y": dr["interior_front_y"],
             "slide_fits_in_drawer": bool(ymin_after >= dr["interior_front_y"] + 0.005), "z_clear": z_clear}

    def obj_bbox(self, d=None):
        from robosuite.utils import transform_utils as T
        d = d or self.d
        b = self.obj_bid["obj"]
        return np.array(self.env.objects["obj"].get_bbox_points(trans=d.xpos[b].copy(), rot=T.convert_quat(d.xquat[b], to="xyzw")))

    def _finger_q(self):
        return list(self.env.robots[0]._ref_gripper_joint_pos_indexes["right"])

    def plan_check(self, geo, loc, Rt):
        """Scratch check of the full E1a path (no motion): IK continuation; closure in scratch (finger joints closed until both
        pads touch the target, contacts must be target-only); then the object is carried rigidly with the hand through
        lift_off / slide / lift, with object and arm contacts and clearances checked at every substep."""
        import mujoco
        m = self.m
        dd = mujoco.MjData(m)
        dd.qpos[:], dd.qvel[:] = self.d.qpos, 0.0
        if getattr(self, "scratch_fingers_open", False):  # E0c: the executed approach has the gripper commanded open
            fo = self._finger_q()
            dd.qpos[fo[0]], dd.qpos[fo[1]] = FINGER_OPEN, -FINGER_OPEN
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        segs, ex = self.e1a_plan_segments(geo, loc, Rt)
        tgt = self.obj_g["obj"]
        ojq = int(m.jnt_qposadr[m.joint(self.env.objects["obj"].joints[0]).id])
        pads = [g for g in self.grip_g if "pad_collision" in (m.geom(g).name or "")]
        fq = self._finger_q()
        out, ok, rel = {}, True, None
        mujoco.mj_forward(m, dd)
        resting = {self.gname(int(ct.geom2) if int(ct.geom1) in tgt else int(ct.geom1)) for ct in dd.contact[: dd.ncon]
                   if (int(ct.geom1) in tgt) != (int(ct.geom2) in tgt) and not (int(ct.geom1) in self.robot or int(ct.geom2) in self.robot)}
        p_prev, R_prev = self.eef(), self.eef_R()
        for name, p, R, carry in segs:
            res = {"substeps": 0, "max_pos_err_m": 0.0, "min_joint_margin_rad": np.inf, "min_clear_m": np.inf, "clear_pair": None,
                   "contacts": set(), "object_contacts": set()}
            for ps, Rs, _ in substeps(p_prev, R_prev, p, R):
                res["substeps"] += 1
                for _ in range(IK_ITERS):
                    mujoco.mj_kinematics(m, dd)
                    mujoco.mj_comPos(m, dd)
                    err = ps - dd.site_xpos[self.site]
                    rerr = axis_angle(Rs @ dd.site_xmat[self.site].reshape(3, 3).T)
                    if np.linalg.norm(err) < IK_POS_TOL * 0.3 and np.linalg.norm(rerr) < IK_ROT_TOL * 0.3:
                        break
                    mujoco.mj_jacSite(m, dd, jp, jr, self.site)
                    J = np.vstack([jp[:, self.vadr], jr[:, self.vadr]])
                    dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(6), np.concatenate([err, rerr]))
                    dd.qpos[self.qadr] = np.clip(dd.qpos[self.qadr] + np.clip(dq, -0.05, 0.05), self.rng[:, 0] + 0.01, self.rng[:, 1] - 0.01)
                if carry and rel is not None:  # object rigidly attached to the grip site
                    Rw = dd.site_xmat[self.site].reshape(3, 3)
                    pos = dd.site_xpos[self.site] + Rw @ rel[0]
                    Ro = Rw @ rel[1]
                    q = np.zeros(4)
                    mujoco.mju_mat2Quat(q, Ro.reshape(-1))
                    dd.qpos[ojq:ojq + 3], dd.qpos[ojq + 3:ojq + 7] = pos, q
                mujoco.mj_forward(m, dd)
                qa = dd.qpos[self.qadr]
                res["max_pos_err_m"] = max(res["max_pos_err_m"], float(np.linalg.norm(err)))
                res["min_joint_margin_rad"] = min(res["min_joint_margin_rad"], float(np.min(np.minimum(qa - self.rng[:, 0], self.rng[:, 1] - qa))))
                cl = self.clearance(dd)
                if cl["env"][0] is not None and cl["env"][0] < res["min_clear_m"]:
                    res["min_clear_m"], res["clear_pair"] = cl["env"][0], cl["env"][1]
                for ct in dd.contact[: dd.ncon]:
                    g1, g2 = int(ct.geom1), int(ct.geom2)
                    r1, r2, t1, t2 = g1 in self.robot, g2 in self.robot, g1 in tgt, g2 in tgt
                    if r1 != r2:
                        rg, og = (g1, g2) if r1 else (g2, g1)
                        if not (og in tgt and rg in self.grip_g and name in ("descend", "lift_off", "slide", "lift")):
                            res["contacts"].add(f"{self.gname(rg)}~{self.gname(og)}")
                    elif (t1 or t2) and not (r1 or r2):
                        og = g2 if t1 else g1
                        if og not in tgt:
                            res["object_contacts"].add(self.gname(og))
            if name == "descend":
                # scratch closure: close the fingers until both pads touch the target; record width and contacts
                qo = dd.qpos[fq].copy()
                closed = None
                for k in range(1, 81):
                    dd.qpos[fq[0]], dd.qpos[fq[1]] = qo[0] * (1 - k / 80), qo[1] * (1 - k / 80)
                    mujoco.mj_forward(m, dd)
                    touch = {self.gname(int(ct.geom1 if int(ct.geom2) in tgt else ct.geom2)) for ct in dd.contact[: dd.ncon]
                             if (int(ct.geom1) in pads and int(ct.geom2) in tgt) or (int(ct.geom2) in pads and int(ct.geom1) in tgt)}
                    other = {f"{self.gname(int(ct.geom1))}~{self.gname(int(ct.geom2))}" for ct in dd.contact[: dd.ncon]
                             if ((int(ct.geom1) in self.grip_g) != (int(ct.geom2) in self.grip_g)) and not (int(ct.geom1) in tgt or int(ct.geom2) in tgt)
                             and not (int(ct.geom1) in self.robot and int(ct.geom2) in self.robot)}
                    if other:
                        closed = {"ok": False, "k": k, "other_contacts": sorted(other)}
                        break
                    if len(touch) >= 2:
                        closed = {"ok": True, "k": k, "finger_qpos": _l(dd.qpos[fq]), "pads_on_target": sorted(touch),
                                  "pad_gap_m": float(abs(dd.qpos[fq[0]]) + abs(dd.qpos[fq[1]]))}
                        break
                res["closure"] = closed or {"ok": False, "k": 80, "reason": "fingers closed fully without two pad contacts"}
                Rw = dd.site_xmat[self.site].reshape(3, 3)
                b = self.obj_bid["obj"]
                Ro = dd.xmat[b].reshape(3, 3)
                rel = (Rw.T @ (dd.xpos[b] - dd.site_xpos[self.site]), Rw.T @ Ro)
            near = name in ("descend", "lift_off", "slide", "lift")
            th = E1A["plan_clearance_min_m"] if near else E1A["clearance_free_stop_m"]
            obj_bad = sorted(res["object_contacts"] - (resting if name in ("lateral", "transit", "pre_grasp", "descend", "lift_off") else set()))
            res["object_contacts"] = sorted(res["object_contacts"])
            res["contacts"] = sorted(res["contacts"])
            s_ok = bool(res["max_pos_err_m"] < IK_POS_TOL and res["min_joint_margin_rad"] >= JOINT_MARGIN_OK and not res["contacts"] and not obj_bad
                        and res["min_clear_m"] >= th and (name != "descend" or res["closure"]["ok"]))
            res.update({"resting_contacts_at_start": sorted(resting), "ok": s_ok, "clearance_required_m": th, "object_contacts_disallowed": obj_bad, "q_end": _l(dd.qpos[self.qadr]),
                        "min_clear_m": None if res["min_clear_m"] == np.inf else res["min_clear_m"]})
            out[name] = res
            ok &= s_ok
            if not s_ok:
                break
            p_prev, R_prev = p, R
        return ok, out, ex

    def e1a_plan(self):
        geo = self.geometry()
        loc = self.local_geometry(geo)
        res = {"seed": self.seed, "geometry": geo, "local": loc, "rolls": {}}
        width_ok = tip_ok = loc.get("chosen") is not None
        if loc.get("chosen") is None:
            res.update({"width_ok": False, "fingertip_ok": False, "chosen_roll": None, "info": self.info(), "e1a_constants": E1A,
                        "stop": "no grasp candidate satisfies fingertip-height, width and exposure constraints"})
            return res
        for rk, Rt in self.rolls(geo).items():
            ok, segs, ex = self.plan_check(geo, loc, Rt)
            res["rolls"][rk] = {"ok": bool(ok and width_ok and tip_ok and ex["slide_fits_in_drawer"]), "path_ok": ok, "segments": segs, "extraction": ex}
        res["width_ok"], res["fingertip_ok"] = bool(width_ok), bool(tip_ok)
        feas = {k: min(s["min_joint_margin_rad"] for s in v["segments"].values()) for k, v in res["rolls"].items() if v["ok"]}
        res["chosen_roll"] = max(feas, key=feas.get) if feas else None
        res["info"] = self.info()
        res["e1a_constants"] = E1A
        return res


# ---------------------------------------------------------------------------------------------- F042 E0c (no motion)
FINGER_OPEN = 0.04          # Panda finger joint fully open (m per finger)
E0C = {"grasp_depths_m": (0.005, 0.015, 0.03), "ray_dz_m": (0.004, 0.0, -0.004, -0.008, 0.008), "ray_half_span_m": 0.045, "long_points": 13, "short_offsets": (-0.3, 0.0, 0.3), "max_candidates_stage_a": 120,
       "sweep_steps": 40, "retention_min_normal_alignment": 0.7, "retention_max_asymmetry_m": 0.015, "stage_b_max_candidates": 3,
       "placement_clearance_min_m": E1A["plan_clearance_min_m"], "fingertip_above_bottom_min_m": E1A["fingertip_above_bottom_min_m"],
       "width_margin_m": E1A["width_margin_m"], "joint_margin_min_rad": JOINT_MARGIN_OK}


class GateE0c(GateE1a):
    """E0c: grasp feasibility from actual collision geometry, in four levels (all on scratch MjData copies; no env.step):
    L1 reachable pre-grasp; L2 collision-free open-gripper placement at the grasp pose; L3 feasible finger closure (full
    closing sweep); L4 plausible retention (pad-normal alignment, closing asymmetry) and a collision-free extraction path
    with the object carried rigidly."""
    scratch_fingers_open = True

    def verts(self, d=None):
        import mujoco
        d, m, out = d or self.d, self.m, []
        for g in self.obj_g["obj"]:
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                mid = m.geom_dataid[g]
                v = m.mesh_vert[m.mesh_vertadr[mid]: m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            else:
                sz = m.geom_size[g]
                v = np.array([[a * sz[0], b * sz[1], c * sz[2]] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)])
            out.append(d.geom_xpos[g] + v @ d.geom_xmat[g].reshape(3, 3).T)
        return np.vstack(out)

    def obj_bbox(self, d=None):  # tight world AABB corners from collision vertices (replaces the loose model bbox)
        V = self.verts(d)
        lo, hi = V.min(0), V.max(0)
        return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])

    def tight(self, geo):
        V = self.verts()
        xy = V[:, :2]
        c0 = xy.mean(0)
        w, E = np.linalg.eigh((xy - c0).T @ (xy - c0))
        sa, la = E[:, 0], E[:, 1]
        pl, ps = (xy - c0) @ la, (xy - c0) @ sa
        cen = c0 + la * (pl.max() + pl.min()) / 2 + sa * (ps.max() + ps.min()) / 2
        return {"centre_xy": _l(cen), "centroid_xy": _l(c0), "long_axis": _l(la), "short_axis": _l(sa), "length_m": float(np.ptp(pl)), "width_m": float(np.ptp(ps)),
                "top_z": float(V[:, 2].max()), "bottom_z": float(V[:, 2].min()), "height_m": float(np.ptp(V[:, 2])),
                "height_above_drawer_floor_m": float(V[:, 2].max() - geo["drawer"]["interior_bottom_z"]),
                "exposed_vertex_share": float((xy[:, 1] < geo["counter"]["front_y"]).mean()), "n_vertices": int(len(V)),
                "mass_kg": float(self.m.body_subtreemass[self.obj_bid["obj"]]), "y_min": float(xy[:, 1].min()), "y_max": float(xy[:, 1].max())}

    def _ik(self, dd, p, R):
        import mujoco
        m = self.m
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        for _ in range(IK_ITERS):
            mujoco.mj_kinematics(m, dd)
            mujoco.mj_comPos(m, dd)
            err = p - dd.site_xpos[self.site]
            rerr = axis_angle(R @ dd.site_xmat[self.site].reshape(3, 3).T)
            if np.linalg.norm(err) < IK_POS_TOL * 0.3 and np.linalg.norm(rerr) < IK_ROT_TOL * 0.3:
                break
            mujoco.mj_jacSite(m, dd, jp, jr, self.site)
            J = np.vstack([jp[:, self.vadr], jr[:, self.vadr]])
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(6), np.concatenate([err, rerr]))
            dd.qpos[self.qadr] = np.clip(dd.qpos[self.qadr] + np.clip(dq, -0.05, 0.05), self.rng[:, 0] + 0.01, self.rng[:, 1] - 0.01)
        return float(np.linalg.norm(err)), float(np.linalg.norm(rerr))

    def _ik_line(self, dd, p0, R0, p1, R1):
        worst = (0.0, 0.0)
        for ps, Rs, _ in substeps(p0, R0, p1, R1):
            e = self._ik(dd, ps, Rs)
            worst = (max(worst[0], e[0]), max(worst[1], e[1]))
        return worst

    def _margin(self, dd):
        q = dd.qpos[self.qadr]
        return float(np.min(np.minimum(q - self.rng[:, 0], self.rng[:, 1] - q)))

    def candidates(self, geo, tg):
        """Grid over the tight footprint x two finger-closing axes x grasp depths; ray prefilter on local collision geometry."""
        cen, la, sa = np.array(tg["centre_xy"]), np.array(tg["long_axis"]), np.array(tg["short_axis"])
        floor, front = geo["drawer"]["interior_bottom_z"], geo["counter"]["front_y"]
        out, why = [], {}
        for t in np.linspace(-tg["length_m"] / 2 + 0.01, tg["length_m"] / 2 - 0.01, E0C["long_points"]):
            for u in E0C["short_offsets"]:
                xy = cen + t * la + u * tg["width_m"] * sa
                down = self.ray_target([xy[0], xy[1], tg["top_z"] + 0.2], [0, 0, -1])
                if down is None:
                    why["no_surface"] = why.get("no_surface", 0) + 2 * len(E0C["grasp_depths_m"])
                    continue
                top_local = tg["top_z"] + 0.2 - down
                for axis_name, f in (("short", sa), ("long", la)):
                    f3 = np.array([f[0], f[1], 0.0])
                    for depth in E0C["grasp_depths_m"]:
                        gz = top_local - depth
                        tip = gz - FINGERTIP_BELOW_SITE - floor
                        ws = []
                        H = E0C["ray_half_span_m"]  # v2: local width of what lies between the open fingers (rays start just outside them)
                        for dz in E0C["ray_dz_m"]:
                            c = np.array([xy[0], xy[1], gz + dz])
                            a, b = self.ray_target(c + f3 * H, -f3), self.ray_target(c - f3 * H, f3)
                            ws.append(None if a is None or b is None or a > 2 * H or b > 2 * H else 2 * H - a - b)
                        wv = [v for v in ws if v is not None and v > 0]
                        cand = {"xy": _l(xy), "t": float(t), "u": float(u), "axis": axis_name, "finger_axis": _l(f3), "depth_m": depth,
                                "local_top_z": float(top_local), "grasp_site_z": float(gz), "fingertip_above_bottom_m": float(tip),
                                "ray_width_m": max(wv) if wv else None, "to_counter_edge_m": float(front - xy[1])}
                        r = None
                        if tip < E0C["fingertip_above_bottom_min_m"]:
                            r = "fingertip_floor_clearance"
                        elif not wv:
                            r = "no_object_between_pads"
                        elif max(wv) + 2 * E0C["width_margin_m"] > GRIPPER_MAX_OPEN:
                            r = "too_wide"
                        elif xy[1] >= front:
                            r = "under_counter"
                        if r:
                            why[r] = why.get(r, 0) + 1
                        else:
                            out.append(cand)
        return out, why

    def stage_a(self, geo, tg, cands):
        import mujoco
        m = self.m
        tgt = self.obj_g["obj"]
        fq = self._finger_q()
        fingers = [g for g in self.grip_g if "finger" in (m.geom(g).name or "") and (m.geom_contype[g] or m.geom_conaffinity[g])]
        floor_g = [g for g in self.drawer_g if "inner_bottom" in (m.geom(g).name or "")]
        pre_z = max(geo["counter"]["top_z"], tg["top_z"]) + PRE_DZ
        cen = np.array([*tg["centre_xy"], pre_z])
        hi = np.array([cen[0], cen[1], geo["counter"]["top_z"] + SAFE_DZ])
        z = np.array([0.0, 0.0, -1.0])
        pre = {}
        for axis_name in ("short", "long"):
            f3 = np.array([*tg[f"{axis_name}_axis"], 0.0])
            for roll, x in (("roll_a", f3), ("roll_b", -f3)):
                Rt = np.column_stack([x, np.cross(z, x), z])
                dd = mujoco.MjData(m)
                dd.qpos[:] = self.d.qpos
                dd.qpos[fq[0]], dd.qpos[fq[1]] = FINGER_OPEN, -FINGER_OPEN
                e1 = self._ik_line(dd, self.eef(), self.eef_R(), hi, Rt)
                e2 = self._ik_line(dd, hi, Rt, cen, Rt)
                mujoco.mj_forward(m, dd)
                cl = self.clearance(dd)
                ok = bool(max(e1[0], e2[0]) < IK_POS_TOL and max(e1[1], e2[1]) < IK_ROT_TOL and self._margin(dd) >= E0C["joint_margin_min_rad"]
                          and (cl["env"][0] is None or cl["env"][0] >= E1A["clearance_free_stop_m"]))
                pre[(axis_name, roll)] = {"ok": ok, "q": dd.qpos.copy(), "Rt": Rt, "margin": self._margin(dd), "clear": cl["env"][0], "pos_err": max(e1[0], e2[0])}
        res = []
        for c in cands:
            opts = [(r, pre[(c["axis"], r)]) for r in ("roll_a", "roll_b") if pre[(c["axis"], r)]["ok"]]
            rec = {**c, "L1_pre_grasp": bool(opts), "L2_placement": False, "L3_closure": False}
            if not opts:
                rec["reason"] = "pre_grasp_unreachable"
                res.append(rec)
                continue
            roll, P = max(opts, key=lambda o: o[1]["margin"])
            Rt = P["Rt"]
            dd = mujoco.MjData(m)
            dd.qpos[:] = P["q"]
            above = np.array([c["xy"][0], c["xy"][1], pre_z])
            grasp = np.array([c["xy"][0], c["xy"][1], c["grasp_site_z"]])
            e1 = self._ik_line(dd, cen, Rt, above, Rt)
            e2 = self._ik_line(dd, above, Rt, grasp, Rt)
            mujoco.mj_forward(m, dd)
            cont = []
            for ct in dd.contact[: dd.ncon]:
                g1, g2 = int(ct.geom1), int(ct.geom2)
                if (g1 in self.robot) != (g2 in self.robot):
                    rg, og = (g1, g2) if g1 in self.robot else (g2, g1)
                    cont.append(("target" if og in tgt else self.gname(og), self.gname(rg)))
            cl = self.clearance(dd)
            fl = self.min_dist(fingers, floor_g, dd)[0] if floor_g else None
            rec.update({"roll": roll, "ik_pos_err_m": max(e1[0], e2[0]), "joint_margin_rad": self._margin(dd), "placement_contacts": sorted(set(cont))[:6],
                        "clear_env_m": cl["env"][0], "clear_pair": cl["env"][1], "clear_drawer_m": cl["drawer"], "clear_counter_m": cl["counter"],
                        "clear_target_m": cl["target"], "finger_to_floor_m": fl})
            if max(e1[0], e2[0]) >= IK_POS_TOL or max(e1[1], e2[1]) >= IK_ROT_TOL:
                rec["reason"] = "grasp_pose_ik"
            elif rec["joint_margin_rad"] < E0C["joint_margin_min_rad"]:
                rec["reason"] = "joint_margin"
            elif any(a != "target" for a, _ in cont):
                rec["reason"] = "placement_contact:" + sorted({a for a, _ in cont if a != "target"})[0]
            elif cont:
                rec["reason"] = "open_gripper_hits_object"
            elif cl["env"][0] is not None and cl["env"][0] < E0C["placement_clearance_min_m"]:
                rec["reason"] = "placement_clearance:" + str(cl["env"][1][1])
            else:
                rec["L2_placement"] = True
            if not rec["L2_placement"]:
                res.append(rec)
                continue
            f3 = np.array(c["finger_axis"])
            first, normal, bad, min_sweep_clear = {}, {}, None, np.inf
            N = E0C["sweep_steps"]
            for k in range(1, N + 1):
                dd.qpos[fq[0]], dd.qpos[fq[1]] = FINGER_OPEN * (1 - k / N), -FINGER_OPEN * (1 - k / N)
                mujoco.mj_forward(m, dd)
                for ct in dd.contact[: dd.ncon]:
                    g1, g2 = int(ct.geom1), int(ct.geom2)
                    a, b = g1 in self.grip_g, g2 in self.grip_g
                    if a == b:
                        continue
                    gg, og = (g1, g2) if a else (g2, g1)
                    if og in self.robot:
                        continue
                    if og not in tgt:
                        bad = self.gname(og)
                        break
                    n = self.gname(gg)
                    key = "pad1" if "finger1_pad" in n else "pad2" if "finger2_pad" in n else "other:" + n
                    if key not in first:
                        first[key] = k
                        normal[key] = float(abs(np.array(ct.frame[:3]) @ f3))
                if k % 8 == 0 and bad is None:
                    cs = self.clearance(dd)["env"][0]
                    if cs is not None:
                        min_sweep_clear = min(min_sweep_clear, cs)
                if bad or ("pad1" in first and "pad2" in first):
                    break
            rec.update({"sweep_first_contact_step": first, "sweep_contact_with": bad, "sweep_min_clear_env_m": None if min_sweep_clear == np.inf else min_sweep_clear})
            if bad:
                rec["reason"] = "closing_sweep_contact:" + bad
            elif not ("pad1" in first and "pad2" in first):
                rec["reason"] = "no_two_pad_closure"
            elif min_sweep_clear < E0C["placement_clearance_min_m"]:
                rec["reason"] = "closing_sweep_clearance"
            else:
                asym = abs(first["pad1"] - first["pad2"]) * FINGER_OPEN / N
                gap = float(abs(dd.qpos[fq[0]]) + abs(dd.qpos[fq[1]]))
                rec.update({"L3_closure": True, "closure_gap_m": gap, "width_margin_m": GRIPPER_MAX_OPEN - gap, "closing_asymmetry_m": float(asym),
                            "pad_normal_alignment": min(normal["pad1"], normal["pad2"]),
                            "grasp_to_centroid_m": float(np.linalg.norm(np.array(c["xy"]) - np.array(tg["centroid_xy"]))),
                            "retention_plausible": bool(min(normal["pad1"], normal["pad2"]) >= E0C["retention_min_normal_alignment"]
                                                        and asym <= E0C["retention_max_asymmetry_m"])})
            res.append(rec)
        return res, {f"{a}/{r}": {"ok": v["ok"], "margin": v["margin"], "clear": v["clear"], "pos_err": v["pos_err"]} for (a, r), v in pre.items()}

    def opening(self, geo):
        """v3: the real vertical opening from collision geometry: the counter-top slab's front lip over the drawer's x range
        (it overhangs the fixture boundary used before) and the drawer front panel (inner face and top)."""
        m, d = self.m, self.d
        x0, x1 = sorted((geo["drawer"]["interior_world"]["p0"][0], geo["drawer"]["interior_world"]["px"][0]))
        lip, lip_under = None, None
        for g in self.counter_g:
            p, ext = d.geom_xpos[g], np.abs(d.geom_xmat[g].reshape(3, 3)) @ m.geom_size[g]
            if p[0] + ext[0] > x0 and p[0] - ext[0] < x1 and p[2] + ext[2] > geo["counter"]["top_z"] - 0.01:
                if lip is None or p[1] - ext[1] < lip:
                    lip, lip_under = float(p[1] - ext[1]), float(p[2] - ext[2])
        door = [g for g in self.drawer_g if self.gname(g).endswith("_door_g1")]
        dp, de = d.geom_xpos[door[0]], np.abs(d.geom_xmat[door[0]].reshape(3, 3)) @ m.geom_size[door[0]]
        return {"counter_lip_y": lip, "counter_lip_underside_z": lip_under, "fixture_boundary_y": geo["counter"]["front_y"],
                "front_panel_inner_y": float(dp[1] + de[1]), "front_panel_top_z": float(dp[2] + de[2]),
                "opening_depth_m": None if lip is None else float(lip - (dp[1] + de[1]))}

    def e0c(self):
        t0 = time.time()
        geo = self.geometry()
        op = self.opening(geo)
        geo2 = json.loads(json.dumps(geo, default=float))
        if op["counter_lip_y"] is not None:
            geo2["counter"]["front_y"] = op["counter_lip_y"]
        tg = self.tight(geo2)
        tg["fits_opening_along_y"] = bool(op["opening_depth_m"] is not None and (tg["y_max"] - tg["y_min"]) + 2 * E0C["placement_clearance_min_m"] <= op["opening_depth_m"])
        geo2["object"].update({"top_z": tg["top_z"], "bottom_z": tg["bottom_z"]})
        cands, why = self.candidates(geo2, tg)
        n_pref = len(cands)
        if len(cands) > E0C["max_candidates_stage_a"]:  # deterministic even subsample ordered by exposure
            cands = sorted(cands, key=lambda c: (c["xy"][1], c["axis"], c["depth_m"]))
            idx = np.unique(np.linspace(0, len(cands) - 1, E0C["max_candidates_stage_a"]).round().astype(int))
            cands = [cands[i] for i in idx]
        sa, pre = self.stage_a(geo2, tg, cands)  # with no candidates this still evaluates the pre-grasp level
        l3 = sorted([c for c in sa if c["L3_closure"]],
                    key=lambda c: (c["retention_plausible"], min(c["clear_env_m"] or 9, c["finger_to_floor_m"] or 9)), reverse=True)
        stage_b = []
        z = np.array([0.0, 0.0, -1.0])
        for c in l3[: E0C["stage_b_max_candidates"]]:
            f3 = np.array(c["finger_axis"])
            entry = {"candidate": {k: c[k] for k in ("xy", "axis", "depth_m", "grasp_site_z", "retention_plausible")}, "rolls": {}}
            for roll, x in (("roll_a", f3), ("roll_b", -f3)):
                Rt = np.column_stack([x, np.cross(z, x), z])
                ok, segs, ex = self.plan_check(geo2, {"xy": c["xy"], "grasp_site_z": c["grasp_site_z"]}, Rt)
                entry["rolls"][roll] = {"path_ok": bool(ok and ex["slide_fits_in_drawer"]), "extraction": ex,
                                        "first_fail": next((k for k, v in segs.items() if not v["ok"]), None),
                                        "segments": {k: {kk: v.get(kk) for kk in ("ok", "min_joint_margin_rad", "min_clear_m", "clear_pair", "contacts",
                                                                                 "object_contacts_disallowed", "max_pos_err_m", "closure")} for k, v in segs.items()}}
            entry["extraction_ok"] = any(r["path_ok"] for r in entry["rolls"].values())
            stage_b.append(entry)
            if entry["extraction_ok"]:
                break
        best = next((e for e in stage_b if e["extraction_ok"]), None)
        levels = {"L1_pre_grasp": any(v["ok"] for v in pre.values()) if pre else None,
                  "L2_placement": any(c["L2_placement"] for c in sa), "L3_closure": bool(l3),
                  "L4_retention_and_extraction": bool(best and best["candidate"]["retention_plausible"]),
                  "extraction_path_exists": bool(best)}
        reasons = dict(why)
        for c in sa:
            if c.get("reason"):
                k = c["reason"].split(":")[0]
                reasons[k] = reasons.get(k, 0) + 1
        return {"seed": self.seed, "group": self.group, "geometry": geo, "opening": op, "tight": tg, "n_candidates_after_ray_prefilter": n_pref,
                "n_candidates_stage_a": len(cands), "prefilter_rejections": why, "pre_grasp": pre, "stage_a": sa, "stage_b": stage_b,
                "levels": levels, "reason_counts": reasons, "e0c_constants": E0C, "info": self.info(), "wall_s": round(time.time() - t0, 1)}


def main():
    proto = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    g = None
    for line in sys.stdin:
        req = json.loads(line)
        try:
            if req["op"] == "init":
                g, res = GateE0c(req["seed"], req.get("group", "dish_brush")), None
            elif req["op"] == "e0":
                res = g.e0()
            elif req["op"] == "e0b":
                res = g.e0b(req["roll"])
            elif req["op"] == "e1a_plan":
                res = g.e1a_plan()
            elif req["op"] == "e0c":
                res = g.e0c()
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
