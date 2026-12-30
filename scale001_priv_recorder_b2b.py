#!/usr/bin/env python3
"""SCALE001-M1-B2b: PRIVILEGED, EVALUATION-ONLY passive recorder (simulator side). Copy of the frozen M1-B2a recorder
(scale001_priv_recorder.py, unchanged) with ONE declared change, the contact identity fix:

  M1-B2a filtered contacts by raw entity NAME against keys that carry a '#<per_scene_id>' suffix for duplicate names,
  so contacts of the three stack_blocks_three blocks (all named 'box') were never recorded. Here every contact body is
  mapped to its key through the simulator's stable per-scene entity id (Entity.per_scene_id), the same key used for
  poses; non-task bodies (robot links, table) keep their raw names. The key -> per_scene_id map is written in the
  header and re-derived at every step; any change is counted (trailer 'identity_changes').
A second, file-level change: because one B2b process runs the same seed more than once, the per-episode file is named
priv_<task>_seed<seed>_ep<reset index in this process, 2 digits>.jsonl (M1-B2a: priv_<task>_seed<seed>.jsonl).

M1-B2a text follows.

Installed into the simulator process only (the environment server, or an offline replay). It wraps
RoboTwinEnv.reset / .step to READ simulator state after the original call returns, and returns the original result
object unchanged. It never writes simulator state, never calls check_success or any task method, never renders, and
draws no random numbers. Everything it writes goes to a separate directory (M1B2_PRIV_DIR), one file per episode:

  priv_<task>_seed<seed>.jsonl   line 0: header (scene inventory, camera intrinsics, static target attributes)
                                 line k: state after step k (step 0 = after reset)

These records are for offline labels and failure analysis only. They are not part of the runtime interface: the
server's replies to the evaluator are byte-for-byte what they would be without this module, and no policy, planner,
verifier, corrective program or generated capability may read them at run time.

Recorded per step: pose [x y z qw qx qy qz] of every non-robot, non-scenery rigid entity (task objects, targets,
fixtures); joint positions and root pose of every non-robot articulation (e.g. the switch); MEASURED robot joint
positions (all active joints, including the gripper fingers; the runtime 14-D state carries drive targets instead);
wrist-camera poses; contacts involving at least one task entity (entity names and total impulse norm); the success
flag the wrapper already computed (info['is_success']).

With M1B2_INTEGRITY=1 the digests of the python, numpy and torch RNG states are compared before and after every
recorder call, and any difference is counted and reported in the episode trailer."""
import hashlib
import json
import os
import pickle
import random
import time

import numpy as np

SCENERY = {"ground", "wall", "table"}
CHECK = os.environ.get("M1B2_INTEGRITY") == "1"


def _r(x, n=6):
    return [round(float(v), n) for v in np.asarray(x).ravel()]


def _pose(p):
    return _r(list(p.p) + list(p.q))


def _rng_digest():
    parts = [pickle.dumps(random.getstate()), pickle.dumps(np.random.get_state())]
    try:
        import torch
        parts.append(torch.get_rng_state().numpy().tobytes())
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            parts.extend(s.numpy().tobytes() for s in torch.cuda.get_rng_state_all())
    except Exception:  # noqa: BLE001
        pass
    return hashlib.sha256(b"".join(parts)).hexdigest()


class PrivRecorder:
    def __init__(self, out_dir):
        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.f = None
        self.errors = 0
        self.rng_mismatch = 0
        self.calls = 0
        self.ids = None
        self.n_resets = 0
        self.identity_changes = 0

    # -- helpers (read-only queries) --
    def _scene(self, E):
        return E.scene

    def _robot_names(self, E):
        return {E.robot.left_entity.get_name(), E.robot.right_entity.get_name()}

    def _task_entities(self, E):
        """Non-robot, non-scenery entities with a rigid body or a visible body (visual-only targets included). Keys are
        entity names, suffixed with '#<per-scene id>' when a name occurs more than once (e.g. three blocks named 'box')."""
        sel = []
        for e in self._scene(E).get_entities():
            kinds = [type(c).__name__ for c in e.get_components()]
            if e.get_name() in SCENERY or any(k in ("PhysxArticulationLinkComponent", "RenderCameraComponent") or k.endswith("LightComponent") for k in kinds):
                continue
            if any(k in ("PhysxRigidDynamicComponent", "PhysxRigidStaticComponent", "RenderBodyComponent") for k in kinds):
                sel.append(e)
        names = [e.get_name() for e in sel]
        return {(n if names.count(n) == 1 else f"{n}#{e.per_scene_id}"): e for n, e in zip(names, sel)}

    def _articulations(self, E):
        robots = self._robot_names(E)
        return [a for a in self._scene(E).get_all_articulations() if a.get_name() and a.get_name() not in robots]

    def _robot_qpos(self, E):
        res = {}
        for side, ent in (("left", E.robot.left_entity), ("right", E.robot.right_entity)):
            if side == "right" and ent is E.robot.left_entity:
                res["right"] = "same articulation as left"
                continue
            res[side] = _r(ent.get_qpos())
        return res

    def _gripper_fingers(self, E):
        res = {}
        for side in ("left", "right"):
            ent = getattr(E.robot, f"{side}_entity")
            active = ent.get_active_joints()
            q = ent.get_qpos()
            res[side] = [{"joint": j.get_name(), "type": str(j.type), "qpos": round(float(q[active.index(j)]), 6)} for (j, _m, _o) in getattr(E.robot, f"{side}_gripper")]
        return res

    def _functional_points(self, E):
        """Positions of up to four functional points per task actor (RoboTwin Actor.get_functional_point, a read-only
        transform of the actor pose by fixed model data); these are what the tasks' own check_success use."""
        res = {}
        for k, v in vars(E).items():
            if not hasattr(v, "get_functional_point") or not hasattr(v, "actor"):
                continue
            pts = []
            for i in range(4):
                try:
                    pts.append(_r(np.asarray(v.get_functional_point(i, "pose").p)))
                except Exception:  # noqa: BLE001
                    break
            if pts:
                res[k] = pts
        return res

    def _contacts(self, E, key_of_id, other_names):
        agg = {}
        for c in self._scene(E).get_contacts():
            ids = [x.entity.per_scene_id for x in c.bodies]
            if not any(i in key_of_id for i in ids) and not any(x.entity.get_name() in other_names for x in c.bodies):
                continue
            a, b = (key_of_id.get(i, x.entity.get_name()) for i, x in zip(ids, c.bodies))
            imp = sum(float(np.linalg.norm(p.impulse)) for p in c.points)
            k = tuple(sorted((a, b)))
            agg[k] = agg.get(k, 0.0) + imp
        return [[k[0], k[1], round(v, 6)] for k, v in sorted(agg.items())]

    # -- episode lifecycle --
    def on_reset(self, wrapper, seed):
        d0 = _rng_digest() if CHECK else None
        try:
            self._close()
            E = wrapper._env
            self.n_resets += 1
            path = os.path.join(self.out_dir, f"priv_{wrapper.task_name}_seed{seed}_ep{self.n_resets - 1:02d}.jsonl")
            self.f = open(path, "w")
            ents = self._task_entities(E)
            cams = {}
            for e in self._scene(E).get_entities():
                for c in e.get_components():
                    if type(c).__name__ == "RenderCameraComponent" and e.get_name() in ("head_camera", "left_camera", "right_camera"):
                        cams[e.get_name()] = {"intrinsic": _r(c.get_intrinsic_matrix()), "width": c.width, "height": c.height, "pose_at_reset": _pose(e.get_pose())}
            static, attr_ent = {}, {}
            key_of = {e.per_scene_id: k for k, e in ents.items()}
            for k, v in vars(E).items():
                inner = getattr(v, "actor", None)
                if inner is not None and hasattr(inner, "per_scene_id") and inner.per_scene_id in key_of:
                    attr_ent[k] = key_of[inner.per_scene_id]
                if any(s in k.lower() for s in ("target", "goal", "des_", "place_pose")):
                    try:
                        static[k] = _pose(v) if hasattr(v, "p") and hasattr(v, "q") else (_pose(v.get_pose()) if hasattr(v, "get_pose") else (_r(v) if isinstance(v, (list, tuple, np.ndarray)) else None))
                    except Exception:  # noqa: BLE001
                        static[k] = None
            hdr = {"kind": "header", "privileged": True, "evaluation_only": True, "task": wrapper.task_name, "seed": int(seed), "t": round(time.time(), 3),
                   "task_entities": {n: [type(c).__name__ for c in e.get_components()] for n, e in ents.items()},
                   "articulations": [{"name": a.get_name(), "dof": a.dof, "joints": [j.get_name() for j in a.get_active_joints()], "limits": [_r(j.get_limits()) for j in a.get_active_joints()],
                                      "links": [l.entity.get_name() for l in a.get_links()]} for a in self._articulations(E)],
                   "finger_links": {s: [g[0].child_link.get_name() for g in getattr(E.robot, f"{s}_gripper")] for s in ("left", "right")},
                   "robot_active_joints": [j.get_name() for j in E.robot.left_entity.get_active_joints()],
                   "entity_ids": {k: e.per_scene_id for k, e in ents.items()},
                   "cameras": cams, "static_task_attributes": static, "task_attribute_entities": attr_ent,
                   "note": "evaluation-only; never a runtime input"}
            self.ids = {k: e.per_scene_id for k, e in ents.items()}
            self.f.write(json.dumps(hdr) + "\n")
            self._write_state(wrapper, 0, None)
        except Exception as ex:  # noqa: BLE001
            self.errors += 1
            print(f"[priv] reset record error: {type(ex).__name__}: {ex}", flush=True)
        if CHECK:
            self.calls += 1
            self.rng_mismatch += int(_rng_digest() != d0)

    def _write_state(self, wrapper, step, info):
        E = wrapper._env
        ents = self._task_entities(E)
        ids = {k: e.per_scene_id for k, e in ents.items()}
        self.identity_changes += int(ids != self.ids)
        rec = {"step": step,
               "objects": {n: _pose(e.get_pose()) for n, e in ents.items()},
               "articulations": {a.get_name(): {"qpos": _r(a.get_qpos()), "root": _pose(a.get_root_pose())} for a in self._articulations(E)},
               "robot_qpos_measured": self._robot_qpos(E),
               "gripper_fingers_measured": self._gripper_fingers(E),
               "wrist_cameras": {e.get_name(): _pose(e.get_pose()) for e in self._scene(E).get_entities() if e.get_name() in ("left_camera", "right_camera")},
               "functional_points": self._functional_points(E),
               "contacts": self._contacts(E, {e.per_scene_id: k for k, e in ents.items()}, {l.entity.get_name() for a in self._articulations(E) for l in a.get_links()}),
               "is_success": None if info is None else bool(info.get("is_success"))}
        self.f.write(json.dumps(rec) + "\n")
        self.f.flush()

    def on_step(self, wrapper, info):
        d0 = _rng_digest() if CHECK else None
        try:
            if self.f is not None:
                self._write_state(wrapper, int(info.get("step", -1)), info)
        except Exception as ex:  # noqa: BLE001
            self.errors += 1
            if self.errors <= 5:
                print(f"[priv] step record error: {type(ex).__name__}: {ex}", flush=True)
        if CHECK:
            self.calls += 1
            self.rng_mismatch += int(_rng_digest() != d0)

    def _close(self):
        if self.f is not None:
            self.f.write(json.dumps({"kind": "trailer", "recorder_errors": self.errors, "identity_changes": self.identity_changes, "recorder": "scale001_priv_recorder_b2b", "integrity_check": CHECK, "rng_checked_calls": self.calls, "rng_mismatch": self.rng_mismatch}) + "\n")
            self.f.close()
            self.f = None


def install(RT, out_dir):
    """Wrap RT.RoboTwinEnv.reset/step (already-patched versions are wrapped in turn). Returns the recorder."""
    rec = PrivRecorder(out_dir)
    _reset, _step, _close = RT.RoboTwinEnv.reset, RT.RoboTwinEnv.step, RT.RoboTwinEnv.close

    def reset(self, seed=None, **kw):
        res = _reset(self, seed=seed, **kw)
        rec.on_reset(self, self.episode_index if seed is None else seed)
        return res

    def step(self, action):
        res = _step(self, action)
        rec.on_step(self, res[4])
        return res

    def close(self):
        rec._close()
        return _close(self)

    RT.RoboTwinEnv.reset, RT.RoboTwinEnv.step, RT.RoboTwinEnv.close = reset, step, close
    import atexit
    atexit.register(rec._close)
    return rec
