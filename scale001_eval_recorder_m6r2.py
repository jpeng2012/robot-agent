#!/usr/bin/env python3
"""SCALE001-M6-R2 cloth simulator process (ClothDojo on Newton). Runs in the ISOLATED M6 environment
(external/scale001_m6/venv), started only by the trusted driver m6_r2.py with an allowlisted environment.

The file name is deliberate, as in M6-R1: the unchanged, hash-pinned scale001_m4_simguard.py recognises a python
process whose first arguments contain "scale001_eval_recorder", and m6_guard recognises "scale001_eval_recorder_m6".

No agent, no model, no policy, no teacher, no fold. Operations:
  kin     the robot's kinematic tree, collision shapes, limits and gains read from the model, forward-kinematics
          samples computed by the simulator's own function, and the contacts present at rest. Nothing moves.
  play    one official shirt_fold initialization, then a FIXED table of absolute joint commands read from a file
          (measurement of tracking, and the reach-and-close probe). With "contract": true every block of commands is
          checked by the trusted validator (m6_cloth_safety) BEFORE it is sent, and a violation ends the run.
  serve   the episode server of the tool host: observe / execute / stop / abort as JSON lines; one episode per process.
  score   upstream's offline scorer on a saved trajectory (no GPU), with the states it read recorded.
  retain  the bounded retention of a scored trajectory and the check that the retained states give the same result.

  python scale001_eval_recorder_m6r2.py <run> <op> <out_json> <params_json>
It refuses to start unless the driver holds the cloth registration for <run>."""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import scale001_eval_recorder_m6 as E

M6, SRC, ASSETS, COND, SCENARIO = E.M6, E.SRC, E.ASSETS, E.COND, E.SCENARIO
_np = E._np
FINGER_LINKS, BASE_WORD = ("link7", "link8"), "base"
TOUCH_GAP_M = 0.001                    # a listed pair counts as touching at or below this separation (the two contact margins are 0.0004 m each)


def _labels(model, kind):
    for a in (f"{kind}_label", f"{kind}_key", f"{kind}_name"):
        v = getattr(model, a, None)
        if v is not None:
            return [str(x) for x in v]
    raise AttributeError(f"the model has no {kind} labels")


def _side(label):
    return "left" if "left" in label else "right" if "right" in label else None


def body_class(label):
    """left|right + arm|finger|base for a robot body, else None (world, table, anything not of the robot)."""
    s = _side(label)
    if s is None:
        return None
    leaf = label.rsplit("/", 1)[-1]
    return f"{s}_{'finger' if any(f in leaf for f in FINGER_LINKS) else 'base' if BASE_WORD in leaf else 'arm'}"


def contact_class(a, b):
    """Class of one rigid contact from the classes of its two bodies (None = not a robot body)."""
    if a is None and b is None:
        return "environment"
    if a is None or b is None:
        c = a or b
        return "finger_environment" if c.endswith("finger") else "base_environment" if c.endswith("base") else "arm_environment"
    if a[:4] != b[:4]:                                               # 'left' against 'righ'
        return "arm_arm"
    return "same_arm"


class Session:
    """One scene, one runtime, one official shirt_fold episode."""

    def __init__(self, garment, state_index, traj=None, backend="m6r2_diagnostic", steps=None):
        import numpy as np
        import warp as wp
        wp.init()
        from dataclasses import replace

        from clothdojo.assets import GarmentLibrary
        from clothdojo.rollout.initial_states import InitialStatePool, validate_pool_compatibility
        from clothdojo.rollout.newton import NewtonTrajectoryEpisode
        from clothdojo.rollout.render import ShirtFlattenCameraObservation
        from clothdojo.rollout.scenario import load_rollout_scenario
        from clothdojo.sim.runtime import ShirtFlattenRuntime
        from clothdojo.sim.scene import ShirtFlattenSpec, build_scene
        self.np, self.wp, self.garment, self.index = np, wp, garment, int(state_index)
        pool_path = COND / "states" / garment / "states.npz"
        pool = InitialStatePool.load(pool_path)
        self.scenario = replace(load_rollout_scenario(SCENARIO), garment_id=garment, seed=int(pool.seeds[self.index]))
        if steps is not None:
            self.scenario = replace(self.scenario, steps=int(steps))
        validate_pool_compatibility(pool, garment_path=GarmentLibrary(ASSETS).converted(garment), particle_count=pool.particle_count)
        t = time.perf_counter()
        self.scene = build_scene(ASSETS, task_name=self.scenario.task_name, spec=ShirtFlattenSpec(garment_id=garment, world_count=1), device="cuda:0", visuals=True, cloth_visual="white")
        self.runtime = ShirtFlattenRuntime(self.scene)
        self.camera = ShirtFlattenCameraObservation(self.scene, width=640, height=480)
        self.model = self.runtime.model
        self.setup_s = round(time.perf_counter() - t, 2)
        rt = self.runtime
        rt.reset()
        wi = np.asarray([self.index])
        rt.restore_particles(np.ascontiguousarray(pool.particle_q[wi]), np.ascontiguousarray(pool.particle_qd[wi]))
        cold = pool.metadata.get("cold_robot_state")
        if cold is not None:                                         # upstream's restoration (rollout/trajectory_collection.py); absent in the released fold pools
            rt.restore_rigid_state_batch(np.ascontiguousarray(np.asarray(cold["joint_q"], dtype=np.float32)[wi]), np.zeros((1, self.model.joint_dof_count), dtype=np.float32))
            rt.grasp.previous_open.assign(np.ascontiguousarray(np.asarray(cold["gripper_open_state"], dtype=np.float32)[wi]))
            for view in (self.scene.arms, self.scene.grippers):
                view.set_attribute("joint_target_q", rt.control, view.get_attribute("joint_q", rt.state_0))
        wp.synchronize_device("cuda:0")
        self.traj = Path(traj) if traj else None
        meta = {"asset_id": garment, "policy_kind": "none", "policy": {"backend": backend}, "policy_seed": 0, "cloth_visual": "white",
                "initial_state": {"pool_sha256": hashlib.sha256(pool_path.read_bytes()).hexdigest(), "index": self.index, "seed": int(pool.seeds[self.index])}}
        self.ep = NewtonTrajectoryEpisode(rt, (self.traj,), (self.scenario,), assets_root=ASSETS, observation_provider=self.camera, trajectory_metadata=(meta,), producer="scale001-m6r2",
                                          training_eligible=False, compressed=True, storage_kind="full")
        self.steps_done, self.open = 0, True
        bl = _labels(self.model, "body")
        self.body_cls = [body_class(x) for x in bl]
        self.shape_body = _np(self.model.shape_body).astype(int)
        self.contact_max, self.gap_min = {}, {}
        self.first_contact = {}
        self.nonfinite_at = None
        self.model_check = self._check_model()                      # before any step: the robot must be the frozen one
        if self.model_check:
            self.abort()
            raise RuntimeError(f"the built model differs from the frozen kinematics file: {self.model_check}")

    def _check_model(self):
        """The frozen kinematics file against this model (m6_cloth_safety.model_differences)."""
        import m6_cloth_safety as S
        import m6_r2_derive as DV
        np, m = self.np, self.model
        A = lambda name: _np(getattr(m, name))                      # noqa: E731
        arm = [0, 1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 13]
        qd = A("joint_qd_start")
        types = A("joint_type").tolist()
        dump = {"shapes": [], "body_class": self.body_cls}
        sb, st, sf = A("shape_body").astype(int), A("shape_transform"), A("shape_flags").astype(int)
        for i in range(len(sb)):
            if sf[i] & DV.COLLIDE_SHAPES and sb[i] >= 0 and self.body_cls[sb[i]] is not None and not self.body_cls[sb[i]].endswith("base"):
                c, h, _ = _local_aabb(np, m, i)
                dump["shapes"].append({"i": i, "body": int(sb[i]), "transform": st[i].tolist(), "centre": c, "half": h, "flags": int(sf[i])})
        axis = A("joint_axis")
        built = {"bodies": _labels(m, "body"), "joint_parent": A("joint_parent").tolist(), "joint_child": A("joint_child").tolist(), "joint_type": types, "joint_q": A("joint_q_start")[:len(types)].tolist(),
                 "joint_X_p": A("joint_X_p").tolist(), "joint_X_c": A("joint_X_c").tolist(),
                 "joint_axis": [axis[qd[i]].tolist() if types[i] in (S.REVOLUTE, S.PRISMATIC) else [0.0, 0.0, 0.0] for i in range(len(types))],
                 "limit_lower": A("joint_limit_lower").tolist(), "limit_upper": A("joint_limit_upper").tolist(),
                 "target_ke": A("joint_target_ke")[arm].tolist(), "target_kd": A("joint_target_kd")[arm].tolist(), "velocity_limit_rad_s": A("joint_velocity_limit")[arm].tolist(),
                 "effort_limit": A("joint_effort_limit")[arm].tolist(), "box_corners": [c.tolist() for _, c in DV.arm_boxes(dump)]}
        return S.model_differences(S.kinematics(), built)

    def _pose(self, body_q, b):
        q = body_q[b]
        x, y, z, w = q[3:]
        R = self.np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        return R, q[:3]

    def _world(self, body_q, bodies, pts):
        """Body-frame points in the world (body -1 is the world itself)."""
        np = self.np
        q = np.where((bodies >= 0)[:, None], body_q[np.maximum(bodies, 0)], np.array([0, 0, 0, 0, 0, 0, 1.0]))
        v, u, w = pts.astype(np.float64), q[:, 3:6], q[:, 6:7]
        return v + 2 * np.cross(u, np.cross(u, v) + w * v) + q[:, :3]

    # -- what the trusted host may read at every step (never sent to a capability)
    def monitor(self):
        np, rt = self.np, self.runtime
        arms = _np(self.scene.arms.get_attribute("joint_q", rt.state_0)).reshape(-1).astype(np.float64)
        grip = _np(self.scene.grippers.get_attribute("joint_q", rt.state_0)).reshape(-1).astype(np.float64)
        body_q = rt.state_0.body_q.numpy().astype(np.float64)
        finite = bool(np.isfinite(arms).all() and np.isfinite(grip).all() and np.isfinite(body_q).all() and np.isfinite(rt.state_0.particle_q.numpy()).all())
        c = rt.rigid_contacts
        n = int(_np(c.rigid_contact_count)[0])
        s0, s1 = _np(c.rigid_contact_shape0)[:n].astype(int), _np(c.rigid_contact_shape1)[:n].astype(int)
        b0, b1 = np.where(s0 >= 0, self.shape_body[s0], -1), np.where(s1 >= 0, self.shape_body[s1], -1)
        w0, w1 = self._world(body_q, b0, _np(c.rigid_contact_point0)[:n]), self._world(body_q, b1, _np(c.rigid_contact_point1)[:n])
        gap = np.einsum("ij,ij->i", _np(c.rigid_contact_normal)[:n].astype(np.float64), w1 - w0)      # the collision pipeline lists candidate pairs up to 0.2 m apart: a listed pair is NOT a contact
        counts, gaps = {}, {}
        for k in range(n):
            cls = contact_class(self.body_cls[b0[k]] if b0[k] >= 0 else None, self.body_cls[b1[k]] if b1[k] >= 0 else None)
            gaps[cls] = min(gaps.get(cls, 1e9), float(gap[k]))
            if gap[k] <= TOUCH_GAP_M:
                counts[cls] = counts.get(cls, 0) + 1
        for cls, v in counts.items():
            self.contact_max[cls] = max(self.contact_max.get(cls, 0), v)
            self.first_contact.setdefault(cls, self.steps_done)
        for cls, v in gaps.items():
            self.gap_min[cls] = min(self.gap_min.get(cls, 1e9), v)
        if not finite and self.nonfinite_at is None:
            self.nonfinite_at = self.steps_done
        return {"arms": arms, "grip": grip, "body_q": body_q, "finite": finite, "contacts": counts, "gaps": gaps,
                "attached": rt.grasp.attached.numpy()[0].astype(int), "pins": rt.grasp.pin_count.numpy()[0].astype(int)}

    def observe(self):
        return {k: v[0] for k, v in self.ep.observe().items()}

    def step(self, row):
        self.ep.step(self.np.asarray(row, dtype=self.np.float32)[None])
        self.steps_done += 1
        if self.steps_done % self.scenario.action_horizon == 0:      # the official execution-window boundary: saved states are drained to the writer
            self.ep.synchronize()

    def finish(self):
        """Close the official writer (a complete trajectory exists only at the scenario's full length)."""
        if not self.open:
            return None
        self.open = False
        if self.traj is not None and self.steps_done == self.scenario.steps:
            t = time.perf_counter()
            self.ep.synchronize()
            self.ep.close()
            out = {"dir": str(self.traj), "write_s": round(time.perf_counter() - t, 2), "bytes": sum(f.stat().st_size for f in self.traj.iterdir()), "files": {f.name: f.stat().st_size for f in sorted(self.traj.iterdir())}}
        else:
            self.ep.abort()
            out = None
        self.runtime.close()
        return out

    def abort(self):
        if self.open:
            self.open = False
            try:
                self.ep.abort()
            finally:
                self.runtime.close()


# ------------------------------------------------------------------ kin
def _local_aabb(np, model, i):
    """Axis-aligned box of collision shape i in its own frame: (centre, half extents, kind). Conservative for
    capsules and cylinders (a cube around them), exact for boxes, the vertex box for meshes."""
    scale = np.asarray(_np(model.shape_scale)[i], dtype=np.float64)
    src = model.shape_source[i] if getattr(model, "shape_source", None) is not None else None
    verts = getattr(src, "vertices", None) if src is not None else None
    if verts is not None and len(verts):
        v = np.asarray(verts, dtype=np.float64) * scale
        return ((v.max(0) + v.min(0)) / 2).tolist(), ((v.max(0) - v.min(0)) / 2).tolist(), "mesh"
    return [0.0, 0.0, 0.0], np.abs(scale).tolist(), "primitive"                 # the raw scale; interpreted by type when the kinematics file is built


def kin(p):
    import numpy as np
    s = Session(p["garment"], p.get("state_index", 0))
    try:
        import newton
        import warp as wp
        from clothdojo.sim import grasp as GR
        m, rt, scene = s.model, s.runtime, s.scene
        bl, jl = _labels(m, "body"), _labels(m, "joint")
        A = lambda name: _np(getattr(m, name))                      # noqa: E731
        out = {"garment": p["garment"], "setup_s": s.setup_s, "bodies": bl, "joints": jl, "body_class": s.body_cls,
               "joint_type": A("joint_type").tolist(), "joint_parent": A("joint_parent").tolist(), "joint_child": A("joint_child").tolist(),
               "joint_X_p": A("joint_X_p").tolist(), "joint_X_c": A("joint_X_c").tolist(), "joint_q_start": A("joint_q_start").tolist(), "joint_qd_start": A("joint_qd_start").tolist(),
               "joint_axis": A("joint_axis").tolist(), "joint_dof_dim": A("joint_dof_dim").tolist() if hasattr(m, "joint_dof_dim") else None,
               "joint_coord_count": int(m.joint_coord_count), "joint_dof_count": int(m.joint_dof_count),
               "joint_type_names": {str(int(getattr(newton.JointType, n))): n for n in dir(newton.JointType) if n.isupper()},
               "joint_limit_lower": A("joint_limit_lower").tolist(), "joint_limit_upper": A("joint_limit_upper").tolist()}
        for name in ("joint_velocity_limit", "joint_effort_limit", "joint_target_ke", "joint_target_kd", "joint_armature", "joint_friction"):
            out[name] = A(name).tolist() if hasattr(m, name) else None
        out["model_joint_attributes"] = sorted(a for a in dir(m) if a.startswith("joint_"))
        out["model_shape_attributes"] = sorted(a for a in dir(m) if a.startswith("shape_"))
        out["contacts_attributes"] = sorted(a for a in dir(rt.rigid_contacts) if "contact" in a)
        prof = scene.robot_profile
        out["profile"] = {"robot_id": prof.robot_id, "attach_frames": [{"parent_body": f.parent_body, "position": list(f.position)} for f in prof.attach_frames],
                          "gripper_closed_positions": list(prof.gripper_closed_positions), "gripper_open_positions": list(prof.gripper_open_positions),
                          "gripper_joint_margin": float(GR._GRIPPER_JOINT_MARGIN), "end_effector_body_indices": [int(i) for i in scene.end_effector_body_indices],
                          "capture_radius_m": float(GR._CAPTURE_RADIUS), "attach_openness": float(GR.ATTACH_OPENNESS_THRESHOLD), "release_openness": float(GR.RELEASE_OPENNESS_THRESHOLD)}
        out["arm_view"] = {"joint_q_shape": list(_np(scene.arms.get_attribute("joint_q", rt.state_0)).shape), "limit_lower": _np(scene.arms.get_attribute("joint_limit_lower", m)).reshape(-1).tolist(),
                           "limit_upper": _np(scene.arms.get_attribute("joint_limit_upper", m)).reshape(-1).tolist()}
        out["spec"] = {"table_position": list(rt.spec.table_position), "table_half_extents": list(rt.spec.table_half_extents), "control_fps": int(rt.spec.control_fps), "sim_substeps": int(rt.spec.sim_substeps),
                       "rigid_contact_max": int(rt.spec.rigid_contact_max), "cloth_contact_margin": float(rt.spec.cloth_contact_margin),
                       "spec_fields": {k: (v if isinstance(v, (int, float, str, bool)) else list(v) if isinstance(v, tuple) else str(v)) for k, v in __import__("dataclasses").asdict(rt.spec).items()}}
        sb, st = A("shape_body").astype(int), A("shape_transform")
        flags = A("shape_flags").astype(int)
        shapes = []
        for i in range(len(sb)):
            c, h, kind = _local_aabb(np, m, i)
            shapes.append({"i": i, "body": int(sb[i]), "transform": st[i].tolist(), "centre": c, "half": h, "kind": kind, "type": int(A("shape_type")[i]), "flags": int(flags[i]),
                           "label": _labels(m, "shape")[i] if any(hasattr(m, f"shape_{a}") for a in ("label", "key", "name")) else None})
        out["shapes"] = shapes
        out["geo_type_names"] = {n: int(getattr(newton.GeoType, n)) for n in dir(newton.GeoType) if n.isupper()} if hasattr(newton, "GeoType") else None
        out["shape_flag_names"] = {n: int(getattr(newton.ShapeFlags, n)) for n in dir(newton.ShapeFlags) if n.isupper()} if hasattr(newton, "ShapeFlags") else None
        # the state as initialized, and the simulator's own forward kinematics on sampled joint vectors (nothing moves:
        # the samples are evaluated on a scratch state object, never on the runtime's state)
        mon = s.monitor()
        q_init = rt.state_0.joint_q.numpy().astype(np.float64)
        out["initial"] = {"joint_q": q_init.tolist(), "body_q": mon["body_q"].tolist(), "touching_by_class": mon["contacts"], "smallest_separation_m_by_class": mon["gaps"], "state14": s.observe()["observation.state"].tolist()}
        n = int(_np(rt.rigid_contacts.rigid_contact_count)[0])
        s0, s1 = _np(rt.rigid_contacts.rigid_contact_shape0)[:n], _np(rt.rigid_contacts.rigid_contact_shape1)[:n]
        pairs = {}
        for a, b in zip(s0, s1):
            k = " | ".join(sorted([bl[sb[a]] if a >= 0 and sb[a] >= 0 else "world", bl[sb[b]] if b >= 0 and sb[b] >= 0 else "world"]))
            pairs[k] = pairs.get(k, 0) + 1
        out["initial"]["contact_pairs_by_body"] = pairs
        rng = np.random.default_rng(20261207)
        lo, hi = np.asarray(out["joint_limit_lower"], dtype=np.float64), np.asarray(out["joint_limit_upper"], dtype=np.float64)
        qs, bodies = [], []
        scratch = m.state()
        for k in range(int(p.get("fk_samples", 32))):
            q = q_init.copy() if k == 0 else lo + rng.random(len(lo)) * (hi - lo)
            newton.eval_fk(m, wp.array(q.astype(np.float32), dtype=wp.float32, device=m.device), wp.zeros(m.joint_dof_count, dtype=wp.float32, device=m.device), scratch)
            qs.append(q.astype(np.float32).astype(np.float64))
            bodies.append(scratch.body_q.numpy().astype(np.float64))
        q0 = rt.state_0.particle_q.numpy().astype(np.float32)
        np.savez_compressed(Path(p["out_dir"]) / f"{p['label']}_privileged.npz", fk_q=np.asarray(qs), fk_body_q=np.asarray(bodies), initial_particle_q=q0,
                            **{f"contact_{k}": _np(getattr(rt.rigid_contacts, f"rigid_contact_{k}"))[:n] for k in ("shape0", "shape1", "point0", "point1", "normal", "margin0", "margin1", "offset0", "offset1")})
        top = rt.spec.table_position[2] + rt.spec.table_half_extents[2]
        out["initial_cloth_privileged_summary"] = {"min_xyz": q0.min(0).round(4).tolist(), "max_xyz": q0.max(0).round(4).tolist(), "height_above_table_median_m": round(float(np.median(q0[:, 2]) - top), 5),
                                                   "height_above_table_max_m": round(float(q0[:, 2].max() - top), 5), "note": "trusted record only"}
        cam = s.observe()
        import cv2
        for k, v in cam.items():
            if v.dtype == np.uint8:
                cv2.imwrite(str(Path(p["out_dir"]) / f"{p['label']}_{k.split('.')[-1]}.png"), cv2.cvtColor(v, cv2.COLOR_RGB2BGR))
        return out
    finally:
        s.abort()


# ------------------------------------------------------------------ play
def play(p):
    """A fixed table of absolute commands (rows of 14) from the official initial state. The table is a file; nothing
    here computes a command from an observation."""
    save = bool(p.get("save"))
    s = Session(p["garment"], p["state_index"], traj=Path(p["out_dir"]) / f"traj_{p['label']}" if save else None, backend="m6r2_fixed_table")
    ok = False                                                       # the table is read AFTER the scene is built: reading it first was followed twice by a fault in USD's physics parser (records 004, 005)
    try:
        import numpy as np
        table = np.load(p["actions"]).astype(np.float64)
        assert table.ndim == 2 and table.shape[1] == 14 and np.isfinite(table).all(), "the command table must be finite rows of 14"
        assert hashlib.sha256(Path(p["actions"]).read_bytes()).hexdigest() == p["actions_sha256"], "the command table is not the one that was declared"
        out = {"garment": p["garment"], "state_index": p["state_index"], "rows": len(table), "setup_s": s.setup_s, "contract": bool(p.get("contract")), "ended": None, "rejected": []}
        total = s.scenario.steps if save else len(table)
        assert len(table) <= total, "the table is longer than the official episode"
        import cv2
        obs0 = s.observe()
        state0 = obs0["observation.state"].astype(np.float64)
        out["state14_initial"] = state0.round(5).tolist()
        S = contract = kinm = None
        if p.get("contract"):
            import m6_cloth_safety as S
            contract, kinm = S.contract(), S.kinematics()
            out["contract_sha256"] = contract["sha256"]
        log = {k: [] for k in ("target", "arms", "grip", "state14", "attached", "pins", "ee", "t_step")}
        classes = ("arm_arm", "arm_environment", "finger_environment", "same_arm")
        log.update({f"c_{c}": [] for c in classes})
        log.update({f"g_{c}": [] for c in classes})
        prev = state0.copy()
        attach_win = tuple(int(x) for x in p["attach_window"]) if p.get("attach_window") else None        # (side, first step, last step) in which an attachment is expected
        ee = [int(b) for b in s.scene.end_effector_body_indices]
        attach_off = [np.asarray(f.position, dtype=np.float64) for f in s.scene.robot_profile.attach_frames]
        top = s.runtime.spec.table_position[2] + s.runtime.spec.table_half_extents[2]
        log["pinned"] = []
        frames = set(int(x) for x in p.get("keyframes", []))
        stop_on = set(p.get("stop_on", []))
        block = int(s.scenario.action_horizon)
        i = 0
        while i < total and out["ended"] is None:
            rows = [table[j] if j < len(table) else prev for j in range(i, min(i + block, total))]
            if S is not None and i < len(table):
                bad = S.validate_chunk([[float(v) for v in r] for r in rows], prev.tolist(), total - i, contract, kinm)
                if bad:
                    out.update(ended="rejected_action", rejected=bad, rejected_at_step=i)      # rejected before execution: no row of the block reached the simulator
                    break
            for r in rows:
                t = time.perf_counter()
                s.step(r)
                mon = s.monitor()
                log["t_step"].append(time.perf_counter() - t)
                prev = np.asarray(r, dtype=np.float64)
                log["target"].append(prev)
                log["arms"].append(mon["arms"])
                log["grip"].append(mon["grip"])
                log["attached"].append(mon["attached"])
                log["pins"].append(mon["pins"])
                log["ee"].append(mon["body_q"][[int(b) for b in s.scene.end_effector_body_indices]].reshape(-1))
                for c in classes:
                    log[f"c_{c}"].append(mon["contacts"].get(c, 0))
                    log[f"g_{c}"].append(mon["gaps"].get(c, np.nan))
                if attach_win is not None and mon["attached"].any():
                    side, a0, a1 = attach_win
                    pins = s.runtime.grasp.pins.numpy()[0, side][: int(mon["pins"][side])]
                    if len(pins) and s.steps_done >= a0:
                        R, pos = s._pose(mon["body_q"], ee[side])
                        pq = s.runtime.state_0.particle_q.numpy()[pins].astype(np.float64)
                        log["pinned"].append([s.steps_done, float(pq[:, 2].mean() - top), float(np.linalg.norm(pq - (R @ attach_off[side] + pos), axis=1).max()), len(pins)])
                if not mon["finite"]:
                    out["ended"] = "non_finite_state"
                elif S is not None:
                    why = S.observed_stop(mon["body_q"], contract, kinm) or S.contact_stop(mon["contacts"], contract)
                    if why:
                        out.update(ended="safety_stop", detail=why)
                if "attached" in stop_on and mon["attached"].any():
                    allowed = attach_win is not None and attach_win[1] <= s.steps_done <= attach_win[2] and not mon["attached"][1 - attach_win[0]]
                    if not allowed:
                        out.update(ended="unexpected_attachment", detail=f"attached {mon['attached'].tolist()} at step {s.steps_done}")
                if out["ended"]:
                    break
                if s.steps_done in frames:
                    o = s.observe()
                    log["state14"].append(np.concatenate([[s.steps_done], o["observation.state"]]))
                    for k, v in o.items():
                        if v.dtype == np.uint8:
                            cv2.imwrite(str(Path(p["out_dir"]) / f"{p['label']}_{k.split('.')[-1]}_{s.steps_done:04d}.png"), cv2.cvtColor(v, cv2.COLOR_RGB2BGR))
            i += len(rows)
        out["steps_done"] = s.steps_done
        out["ended"] = out["ended"] or "table_complete"
        out["state14_final"] = s.observe()["observation.state"].round(5).tolist()
        out["touching_max_by_class"], out["first_touch_step_by_class"], out["smallest_separation_m_by_class"] = s.contact_max, s.first_contact, {k: round(v, 5) for k, v in s.gap_min.items()}
        att = np.asarray(log["attached"]).reshape(-1, 2)
        out["attached_steps"] = {"left": int(att[:, 0].sum()), "right": int(att[:, 1].sum())} if len(att) else None
        out["attach_events"] = [[int(k + 1), int(a[0]), int(a[1])] for k, a in enumerate(att) if k == 0 or (a != att[k - 1]).any()][:40]
        if log["pinned"]:
            pn = np.asarray(log["pinned"])
            out["pinned_particles_privileged"] = {"steps_attached_with_pins": len(pn), "first": pn[0].round(5).tolist(), "last": pn[-1].round(5).tolist(), "height_above_table_min_max_m": [round(float(pn[:, 1].min()), 5), round(float(pn[:, 1].max()), 5)],
                                                  "max_distance_from_attach_point_m": round(float(pn[:, 2].max()), 5), "columns": ["step", "mean height above table", "max distance from attach point", "pins"]}
        if len(log["pins"]):
            out["pins_max"] = np.asarray(log["pins"]).reshape(-1, 2).max(0).tolist()
        ts = np.asarray(log["t_step"])
        if len(ts) > 1:
            out["step_ms_median_with_monitor"] = round(float(np.median(ts[1:]) * 1e3), 3)
        q1 = s.runtime.state_0.particle_q.numpy().astype(np.float32)
        np.savez_compressed(Path(p["out_dir"]) / f"{p['label']}_log.npz", **{k: np.asarray(v) for k, v in log.items()}, final_particle_q=q1)
        out["trajectory"] = s.finish()
        ok = True
    finally:
        if not ok:
            s.abort()
    return out


# ------------------------------------------------------------------ retain
class _Reads:
    """A saved state array that records which states are read (the official scorer's own accesses)."""

    def __init__(self, a):
        self.a, self.read = a, set()

    def __getitem__(self, k):
        import numpy as np
        self.read.update(np.atleast_1d(np.asarray(k)).astype(int).tolist())
        return self.a[k]


class _Kept:
    """Retained states only: a read of a state that was not retained raises, so equivalence is never approximated."""

    def __init__(self, idx, values):
        self.pos = {int(i): n for n, i in enumerate(idx)}
        self.v = values

    def __getitem__(self, k):
        import numpy as np
        ks = np.atleast_1d(np.asarray(k)).astype(int)
        missing = [int(x) for x in ks if int(x) not in self.pos]
        if missing:
            raise KeyError(f"state {missing[:3]} was not retained")
        out = self.v[[self.pos[int(x)] for x in ks]]
        return out[0] if np.ndim(k) == 0 else out


def _fold_score(arrays, traj, garment):
    """Upstream's fold scoring, called exactly as score_evaluation_trajectory calls it, on the given state arrays."""
    import numpy as np
    from clothdojo.evaluation.metric import load_canonical_template
    from clothdojo.evaluation.protocol import load_evaluation_protocol
    from clothdojo.evaluation.scoring import _score_fold_trajectory
    from clothdojo.trajectory import TrajectoryReader
    protocol = load_evaluation_protocol(COND / "protocol.json")
    template = load_canonical_template(COND / "templates" / f"{garment}.npz")
    meta = TrajectoryReader(traj).manifest.metadata
    steps = np.arange(0, protocol.horizon_steps + 1, protocol.metric_stride, dtype=np.int32)
    sc = _score_fold_trajectory(arrays, template, protocol, meta, steps, assets_root=ASSETS, speed_rms_override=None)
    return sc.result.to_json_dict(), np.asarray(sc.curve), protocol


def retain(p):
    """Bounded retention of one saved trajectory and the proof that the retained states give the official result."""
    import numpy as np
    from clothdojo.evaluation.metric import load_canonical_template
    from clothdojo.evaluation.protocol import load_evaluation_protocol
    from clothdojo.evaluation.scoring import score_evaluation_trajectory
    from clothdojo.trajectory import TrajectoryReader
    traj, g, out_dir = Path(p["trajectory"]), p["garment"], Path(p["out_dir"])
    t = time.perf_counter()
    official = score_evaluation_trajectory(traj, load_canonical_template(COND / "templates" / f"{g}.npz"), load_evaluation_protocol(COND / "protocol.json"), assets_root=ASSETS)
    out = {"trajectory": str(traj), "official_scoring_s": round(time.perf_counter() - t, 2), "official_result": official.result.to_json_dict()}
    reader = TrajectoryReader(traj)
    full = reader.state_arrays(("particle_q", "particle_qd"), mmap=True)
    rq, rqd = _Reads(full["particle_q"]), _Reads(full["particle_qd"])
    res_full, curve_full, protocol = _fold_score({"particle_q": rq, "particle_qd": rqd}, traj, g)
    out["instrumented_equals_official"] = res_full == out["official_result"] and np.array_equal(curve_full, np.asarray(official.curve))
    iq, iqd = sorted(rq.read), sorted(rqd.read)
    out["states_read"] = {"particle_q": len(iq), "particle_qd": len(iqd), "of": int(reader.manifest.state_count), "particle_q_steps_not_on_metric_grid": [i for i in iq if i % protocol.metric_stride][:20]}
    keep = {"particle_q_index": np.asarray(iq, dtype=np.int32), "particle_q": np.asarray(full["particle_q"][iq]), "particle_qd_index": np.asarray(iqd, dtype=np.int32), "particle_qd": np.asarray(full["particle_qd"][iqd])}
    dst = out_dir / f"retained_{p['label']}.npz"
    np.savez_compressed(dst, **keep)
    meta = {"schema": "m6-retained-scorer-states/1", "source_manifest_sha256": hashlib.sha256((traj / "manifest.json").read_bytes()).hexdigest(), "source_states_sha256": hashlib.sha256((traj / "states.npz").read_bytes()).hexdigest(),
            "garment": g, "rule": "exactly the states the official fold scorer read from the full trajectory", "official_result": out["official_result"]}
    (out_dir / f"retained_{p['label']}.json").write_text(json.dumps(meta, indent=1) + "\n")
    z = np.load(dst)
    res_kept, curve_kept, _ = _fold_score({"particle_q": _Kept(z["particle_q_index"], z["particle_q"]), "particle_qd": _Kept(z["particle_qd_index"], z["particle_qd"])}, traj, g)
    out["retained"] = {"file": str(dst), "bytes": dst.stat().st_size, "result_equal": res_kept == out["official_result"], "curve_bitwise_equal": bool(np.array_equal(curve_kept, np.asarray(official.curve))),
                       "differences": {k: [out["official_result"].get(k), res_kept.get(k)] for k in set(out["official_result"]) | set(res_kept) if out["official_result"].get(k) != res_kept.get(k)}}
    # thinning that ignores what the scorer reads: the metric grid only (41 states), to show when it is NOT enough
    grid = np.arange(0, protocol.horizon_steps + 1, protocol.metric_stride)
    try:
        res_grid, _, _ = _fold_score({"particle_q": _Kept(grid, np.asarray(full["particle_q"][grid])), "particle_qd": _Kept(grid, np.asarray(full["particle_qd"][grid]))}, traj, g)
        out["metric_grid_only"] = {"result_equal": res_grid == out["official_result"]}
    except KeyError as e:
        out["metric_grid_only"] = {"result_equal": False, "needs": str(e)}
    if p.get("estimates") is False:
        return out
    # sizes of the lossless alternatives that keep every state
    files = {f.name: f.stat().st_size for f in traj.iterdir() if f.is_file()}
    out["sizes_bytes"] = {"full_as_saved": sum(files.values()), "files": files, "particle_q_raw": int(full["particle_q"].nbytes), "particle_qd_raw": int(full["particle_qd"].nbytes)}
    t = time.perf_counter()
    import io
    import lzma
    sub = np.asarray(full["particle_q"][:200])
    shuf = np.ascontiguousarray(sub.view(np.uint8).reshape(-1, 4).T).tobytes()
    out["lossless_estimates_first_200_states"] = {"raw": sub.nbytes, "lzma_byte_shuffled": len(lzma.compress(shuf, preset=6)), "lzma_plain": len(lzma.compress(sub.tobytes(), preset=6)),
                                                  "deflate_npz": (lambda b: (np.savez_compressed(b, q=sub), b.tell())[1])(io.BytesIO()), "s": round(time.perf_counter() - t, 1)}
    return out


# ------------------------------------------------------------------ serve
def keep_full(p, sc, od, label, traj):
    """Why the full trajectory of a scored episode is kept (empty: it is removed). Kept when asked, when the retained
    states do not reproduce the official result exactly, and for the FIRST natural success of a run directory: the
    retention rule has been checked on successes only synthetically, so the first real one stays re-readable."""
    unequal = not (sc["retained"]["result_equal"] and sc["retained"]["curve_bitwise_equal"])
    first = bool(sc["official"].get("success")) and not (Path(od) / "first_success_full_kept.json").exists()
    if first:
        (Path(od) / "first_success_full_kept.json").write_text(json.dumps({"label": label, "trajectory": str(traj), "retained": sc["retained"]}) + "\n")
    return [w for w, c in (("requested", bool(p.get("keep_full", False))), ("retained re-score not equal", unequal), ("first natural success", first)) if c]


def _scored(traj, garment, out_dir, label):
    """Official score of a complete trajectory, then the retained scorer-read states and their exact re-score."""
    r = retain({"trajectory": str(traj), "garment": garment, "out_dir": str(out_dir), "label": label, "estimates": False})
    return {"official": r["official_result"], "scoring_s": r["official_scoring_s"], "retained": {k: r["retained"][k] for k in ("file", "bytes", "result_equal", "curve_bitwise_equal")},
            "states_read": r["states_read"], "instrumented_equals_official": r["instrumented_equals_official"]}


def camera_config(s):
    """Read-only (SCALE001-M6 smoke test): the renderer's camera configuration as the policy images are made. Authored USD
    values; intrinsics MEASURED from the renderer's own per-pixel rays (a linear fit of x/-z and y/-z against the pixel
    centre); world_from_camera as the renderer last used it (its transform array) and as recomputed from the authored
    parent_from_camera and the current body pose. Nothing is stepped or changed."""
    np = s.np
    cam = s.camera
    cams = {c.name: c for c in cam.robot_profile.cameras}
    rays = cam._rays.numpy().astype(np.float64)                     # (cameras, H, W, 2 [origin, direction], 3)
    used = cam._transforms.numpy().astype(np.float64)               # (cameras, worlds, 7 [p, q xyzw])
    body_q = s.runtime.state_0.body_q.numpy().astype(np.float64)
    offset = np.asarray(s.scene.world_offsets, dtype=np.float64)[0]

    def mat(t):
        x, y, z, w = t[3:]
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        M = np.eye(4)
        M[:3, :3], M[:3, 3] = R, t[:3]
        return M
    out = {"width": cam.width, "height": cam.height, "cameras": {}}
    for k, name in enumerate(cam.camera_names):
        c, d = cams[name], rays[k, :, :, 1, :]
        u, v = d[..., 0] / -d[..., 2], d[..., 1] / -d[..., 2]
        cols, rows = np.arange(cam.width) + 0.5, np.arange(cam.height) + 0.5
        a, b = np.polyfit(cols, u[cam.height // 2], 1)
        a2, b2 = np.polyfit(rows, v[:, cam.width // 2], 1)
        fx, cx, fy, cy = 1 / a, -b / a, -1 / a2, -b2 / a2
        pred_u, pred_v = (cols[None, :] - cx) / fx, -(rows[:, None] - cy) / fy
        P = np.asarray(c.parent_from_camera, dtype=np.float64).reshape(4, 4)
        if c.parent_body:
            from clothdojo.rollout.render import _body_index
            bi = _body_index(s.model, c.parent_body, int(s.model.body_count))
            recomputed = mat(body_q[bi]) @ P
        else:
            recomputed = P.copy()
            recomputed[:3, 3] += offset
        out["cameras"][name] = {
            "usd": {"parent_body": c.parent_body, "parent_from_camera": P.tolist(), "focal_length": c.focal_length, "horizontal_aperture": c.horizontal_aperture,
                    "vertical_aperture": c.vertical_aperture, "near_clip": c.near_clip,
                    "pinhole_from_usd": {"fx": cam.width * c.focal_length / c.horizontal_aperture, "fy": cam.height * c.focal_length / c.vertical_aperture, "cx": cam.width / 2, "cy": cam.height / 2}},
            "measured_from_rays": {"fx": fx, "fy": fy, "cx": cx, "cy": cy, "max_residual": float(max(np.abs(u - pred_u).max(), np.abs(v - pred_v).max())),
                                   "ray_origin_max_abs_m": float(np.abs(rays[k, :, :, 0, :]).max())},
            "world_from_camera_used_by_renderer": mat(used[k, 0]).tolist(), "world_from_camera_recomputed": recomputed.tolist(),
            "used_vs_recomputed_max_abs": float(np.abs(mat(used[k, 0]) - recomputed).max())}
    return out


def serve(p, out):
    """The episode server of the cloth tool host: one official shirt_fold episode, JSON lines in and out.
      start                         build, restore the official initial state, check the model against the frozen file
      observe {path}                write the capability's observation (three images, 14 state values) to path
      camera                        read-only: the renderer's camera configuration (camera_config)
      execute {rows}                step each row; after every step the contract's stop rules; returns how it ended
      finish {hold}                 hold `hold` to the episode's last step (still under the stop rules), close the
                                    official writer, score officially, retain the scorer-read states
      abort                         end without a verdict
    Commands are validated by the HOST before they are sent; the server checks only what the simulator state shows."""
    import numpy as np

    import m6_cloth_safety as S
    C, K = S.contract(), S.kinematics()
    od, label = Path(p["out_dir"]), p["label"]
    traj = od / f"traj_{label}"
    s, stopped = None, None

    def reply(d):
        out.write(json.dumps(d, default=str) + "\n")
        out.flush()

    def run(rows):
        nonlocal stopped
        att = []
        for k, r in enumerate(rows):
            s.step(r)
            mon = s.monitor()
            att.append([int(x) for x in mon["attached"]])
            why = "non_finite_state" if not mon["finite"] else S.observed_stop(mon["body_q"], C, K) or S.contact_stop(mon["contacts"], C)
            if why:
                stopped = {"reason": why, "at_step": s.steps_done}
                return {"status": "stopped", "reason": why, "executed": k + 1, "steps_done": s.steps_done, "privileged": {"attached_last": att[-1], "attach_changes": _changes(att)}}
        return {"status": "completed", "executed": len(rows), "steps_done": s.steps_done, "privileged": {"attached_last": att[-1] if att else None, "attach_changes": _changes(att)}}

    for line in sys.stdin:
        m = json.loads(line)
        try:
            if m["op"] == "start":
                s = Session(p["garment"], p["state_index"], traj=traj if p.get("save", True) else None, backend="m6_cloth_host")      # collect observes once and saves nothing
                reply({"ok": True, "setup_s": s.setup_s, "model_check": s.model_check, "steps": int(s.scenario.steps)})
            elif m["op"] == "observe":
                o = s.observe()
                st = o["observation.state"].astype(np.float64)
                np.savez(m["path"], **{"images/cam_high": o["observation.images.cam_high"], "images/cam_left_wrist": o["observation.images.cam_left_wrist"],
                                       "images/cam_right_wrist": o["observation.images.cam_right_wrist"], "state": st})
                reply({"ok": True, "step": s.steps_done, "state": st.tolist(), "t": time.time()})
            elif m["op"] == "camera":                                # read-only; used by the smoke test's collection only
                reply({"ok": True, **camera_config(s)})
            elif m["op"] == "execute":
                if stopped or s.steps_done + len(m["rows"]) > s.scenario.steps:
                    reply({"ok": False, "error": "stopped earlier" if stopped else "more rows than the episode has steps"})
                    continue
                reply({"ok": True, **run([np.asarray(r, dtype=np.float64) for r in m["rows"]])})
            elif m["op"] == "finish":
                res = None if stopped else run([np.asarray(m["hold"], dtype=np.float64)] * (s.scenario.steps - s.steps_done))
                if stopped:
                    s.abort()
                    reply({"ok": True, "stopped": stopped, "official": None, "hold": res})
                else:
                    t = s.finish()
                    sc = _scored(traj, p["garment"], od, label)
                    why = keep_full(p, sc, od, label, traj)
                    if not why:
                        import shutil
                        shutil.rmtree(traj)                         # the full state was temporary: the official result and the scorer-read states are kept
                    reply({"ok": True, "stopped": None, "hold": {k: res[k] for k in ("executed", "steps_done")}, "trajectory": t, "full_state_kept": bool(why), "kept_because": why, **sc})
            elif m["op"] == "abort":
                if s is not None:
                    s.abort()
                reply({"ok": True})
                break
            else:
                reply({"ok": False, "error": f"unknown op {m['op']!r}"})
        except Exception as e:  # noqa: BLE001
            import traceback
            reply({"ok": False, "error": f"{type(e).__name__}: {e}"[:500], "traceback": traceback.format_exc()[-1500:]})
            if s is not None:
                s.abort()
            break
    return {"served": label, "steps_done": None if s is None else s.steps_done, "stopped": stopped}


def _changes(att):
    return [[k, a] for k, a in enumerate(att) if k == 0 or a != att[k - 1]][:10]


OPS = {"kin": kin, "play": play, "score": E.score, "retain": retain}

if __name__ == "__main__":
    if len(sys.argv) != 5 or sys.argv[2] not in (*OPS, "serve"):
        sys.exit("usage: scale001_eval_recorder_m6r2.py <run> <op> <out_json> <params_json>")
    import faulthandler
    faulthandler.enable()                                            # a native fault leaves the Python stack in the run's log
    run, op, dst, params = sys.argv[1], sys.argv[2], Path(sys.argv[3]), json.loads(sys.argv[4])
    E._gate(run)
    t0 = time.time()
    if op == "serve":                                                # the protocol owns the original stdout; library prints go to the log
        proto = os.fdopen(os.dup(1), "w", buffering=1)
        os.dup2(2, 1)
        res = {"op": op, "ok": True, **serve(params, proto)}
        res.update(wall_s=round(time.time() - t0, 2), host_peak_rss_mb=E._rss_mb(), pid=os.getpid())
        dst.write_text(json.dumps(res, indent=1, default=str))
        sys.exit(0)
    try:
        res = {"op": op, "ok": True, **OPS[op](params)}
    except Exception as e:  # noqa: BLE001
        import traceback
        res = {"op": op, "ok": False, "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-3000:]}
    res.update(wall_s=round(time.time() - t0, 2), host_peak_rss_mb=E._rss_mb(), pid=os.getpid())
    dst.write_text(json.dumps(res, indent=1, default=str))
    sys.exit(0 if res["ok"] else 1)
