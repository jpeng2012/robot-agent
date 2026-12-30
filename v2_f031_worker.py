#!/usr/bin/env python3
"""F031 simulator harness (simulator environment's Python).

  python v2_f031_worker.py collect <first_seed> <n>                          paired demonstrations (one simulation, two renders)
  python v2_f031_worker.py e2_eligibility <first> <n> <out.jsonl>            expert-only pass over the frozen E2 scenes
  python v2_f031_worker.py e2_runs <first> <n> <out.jsonl> <model,model,..>  E2, objects visible and hidden
  python v2_f031_worker.py e1 <first> <n> <out.jsonl> <model,model,..>       F030's frozen scenes, conditions B and D
  python v2_f031_worker.py e4 <scene_id> <out_dir> <model,model,..>          F029's drawer scene with the F031 checkpoints

The skill loop, observation, subgoal, monitor, retention test, scripted expert and policy client are F028's code and the
pick-and-place prelude is F029's, all unchanged. This file adds the scene: robosuite Stack (the F028 table arena, robot,
controller and cameras) with a fixed pool of extra primitive objects. Objects that a scene does not use are parked on
the floor away from the table and never drawn.

Views (rendering only; the simulation does not depend on the view)
  visible   the scene's non-target objects are drawn in their colours; the table has the scene's tint
  hidden    the non-target objects are not drawn (alpha 0); default table
Privileged state is used by the harness only (goal, completion, scoring, contact and visibility records)."""
import collections
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import v2_f028_skill as K  # noqa: E402
import v2_f028_worker as W  # noqa: E402
import v2_f029_transfer as T  # noqa: E402
import v2_f029_worker as W9  # noqa: E402
import v2_f031_stage2 as P  # noqa: E402

PARK = (2.0, 2.5, 0.2)                                                  # x of the first parked object, y, spacing along x


def make_env():
    import robosuite as suite
    from robosuite.controllers import load_composite_controller_config
    from robosuite.environments.base import register_env
    from robosuite.environments.manipulation.stack import Stack
    from robosuite.models.objects import BallObject, BoxObject, CapsuleObject, CylinderObject
    cls = {"box": BoxObject, "ball": BallObject, "capsule": CapsuleObject, "cylinder": CylinderObject}

    class StackPool(Stack):
        def _load_model(self):
            super()._load_model()
            self.pool = {o["name"]: cls[o["shape"]](name=o["name"], size=o["size"], rgba=[0.5, 0.5, 0.5, 1.0]) for o in P.POOL}
            self.model.merge_objects(list(self.pool.values()))
    register_env(StackPool)
    cfg = load_composite_controller_config(controller=None, robot="PandaOmron")
    cfg.setdefault("composite_controller_specific_configs", {})["body_part_ordering"] = ["right", "right_gripper", "base", "torso"]
    return suite.make("StackPool", robots="PandaOmron", controller_configs=cfg, has_renderer=False, has_offscreen_renderer=True, use_camera_obs=False, control_freq=K.FPS,
                      horizon=10 ** 9, ignore_done=True, hard_reset=False, initialization_noise=None, seed=0)


def _quat(yaw, lying=False):
    q = np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
    if lying:                                                           # capsule: axis along z -> lying along the yaw direction
        s = np.sqrt(0.5)
        w1, x1, y1, z1 = q
        w2, x2, y2, z2 = s, 0.0, s, 0.0
        q = np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])
    return q


class Sim(W9.StackSim):
    def __init__(self):
        import mujoco
        env = make_env()
        env.reset()
        m, d = env.sim.model, env.sim.data
        self.mj, self.mm, self.dd = mujoco, m._model, d._data
        self.bind(env, [m.geom_id2name(i) for i in range(m.ngeom) if m.geom_id2name(i) and "table" in m.geom_id2name(i) and m.geom_contype[i]])
        self.models = {"A": env.cubeA, "cubeB": env.cubeB, **env.pool}
        self.bid = {k: m.body_name2id(o.root_body) for k, o in self.models.items()}
        spec = {o["name"]: o for o in P.POOL}
        self.shape = {**{k: v["shape"] for k, v in spec.items()}, "A": "box", "cubeB": "box"}
        hz = lambda o: o["size"][2] if o["shape"] == "box" else o["size"][0] if o["shape"] in ("ball", "capsule") else o["size"][1]
        self.half = {"A": np.asarray(env.cubeA.size, float), "cubeB": np.asarray(env.cubeB.size, float),
                     **{k: (np.asarray(v["size"], float) if v["shape"] == "box" else np.array([v["size"][0], v["size"][0], hz(v)])) for k, v in spec.items()}}
        self.gids = {k: [i for i in range(m.ngeom) if m.geom_bodyid[i] == b] for k, b in self.bid.items()}
        self.sids = {k: [i for i in range(m.nsite) if m.site_bodyid[i] == b] for k, b in self.bid.items()}      # robosuite gives every object a small red centre site
        self.site_rgba0 = m.site_rgba.copy()
        self.A = env.cubeA
        self.table_z = float(env.table_offset[2])
        self.R_down = d.site_xmat[self.site].reshape(3, 3).copy()
        assert self.R_down[2, 2] < -0.95
        pl, pr = (np.mean([d.geom_xpos[m.geom_name2id(g)] for g in p], axis=0) for p in self.pads)
        self.closing_angle = float(np.arctan2((pl - pr)[1], (pl - pr)[0]))
        self.table_mat = int(m.geom_matid[m.geom_name2id("table_visual")])
        self.table_rgba = m.mat_rgba[self.table_mat].copy()
        self.rgba0 = m.geom_rgba.copy()
        self.present, self.scene, self.view, self.tracking, self.alt = [], None, "visible", False, None
        self.select("A")
        self.check_base_frame()

    # ------------------------------------------------------------------------------------------------------ scene
    def select(self, which):
        self.cube_bid, self.target, self.cube_half = self.bid[which], self.models[which], self.half[which]

    def put(self, name, xy, yaw):
        self.env.sim.data.set_joint_qpos(self.models[name].joints[0], np.concatenate([[xy[0], xy[1], self.table_z + self.half[name][2]], _quat(yaw, self.shape[name] == "capsule")]))

    def set_view(self, view):
        """Rendering only: which non-target objects are drawn, and the table tint."""
        assert view in ("visible", "hidden")
        m = self.env.sim.model
        self.view = view
        for k in self.models:
            if k != "A":
                shown = view == "visible" and k in self.present
                m.geom_rgba[self.gids[k], 3] = self.rgba0[self.gids[k], 3] if shown else 0.0
                m.site_rgba[self.sids[k], 3] = self.site_rgba0[self.sids[k], 3] if shown else 0.0     # the centre site would otherwise remain as a red dot
        tint = self.scene.get("table_tint") if (self.scene and view == "visible") else None
        m.mat_rgba[self.table_mat] = self.table_rgba * np.array([*(tint or [1, 1, 1]), 1.0])

    def reset(self, scene):
        """Deterministic scene and entry state. The preludes are not part of the skill."""
        env, m = self.env, self.env.sim.model
        env.reset()
        d = env.sim.data
        self.tracking, self.scene, self.alt = False, scene, None
        nt = P.non_targets(scene)
        self.present = [o["name"] for o in nt]
        for i, k in enumerate(k for k in self.models if k != "A"):      # everything parked, then the scene's objects placed
            d.set_joint_qpos(self.models[k].joints[0], np.array([PARK[0] + PARK[2] * i, PARK[1], self.half[k][2] + 0.002, 1, 0, 0, 0]))
        self.put("A", scene["cube_xy"], scene["cube_yaw"])
        for o in nt:
            self.put(o["name"], o["xy"], o["yaw"])
            m.geom_rgba[self.gids[o["name"]], :3] = o["rgb"]
        d.qvel[:] = 0.0
        env.sim.forward()
        self.set_view(self.view)
        self.base0 = self.base_pose()
        self.select("A")
        self.subgoal = K.make_subgoal("reach_to_grasp", object_ref="cubeA")
        opened = self.open_gripper(5)
        a0 = self.pos("A")
        pre, start_ok = None, True
        if scene["entry"] == "intermediate":
            c = scene["other"]["name"]
            self.bid["B"], self.half["B"], self.models["B"] = self.bid[c], self.half[c], self.models[c]      # F029's prelude addresses the carried object as "B"
            pre = self.prelude(scene, a0)
            for k in ("bid", "half", "models"):
                getattr(self, k).pop("B")
        else:
            st, start_ok = scene["start"], False                        # F028's start-pose prelude (v2_f028_worker.Sim.reset)
            sR = K.rz(st["yaw"]) @ K.rotvec_to_mat([st["tilt"][0], st["tilt"][1], 0.0]) @ self.R_down
            for _ in range(120):
                p, R = self.eef()
                e_p, e_r = K.to_base(np.asarray(st["pos"]) - p + np.array([self.base0[0], self.base0[1], 0.0]), sR @ R.T, self.base0)
                e_r = K.mat_to_rotvec(e_r)
                if np.linalg.norm(e_p) < 0.004 and np.linalg.norm(e_r) < 0.03 and np.abs(d.qvel[self.vadr]).max() < 0.05:
                    start_ok = True
                    break
                self.step(K.track_action(e_p, e_r, -1.0))
            for _ in range(5):
                self.step(K.track_action(np.zeros(3), np.zeros(3), -1.0))
        self.select("A")
        self.cube0 = self.cube()[0]
        self.set_goal("A", scene["cube_xy"], scene["cube_yaw"], scene["grasp"])
        stop = self.monitor(False)
        moved = float(np.linalg.norm(self.cube0 - a0))
        expect = {o["name"]: np.asarray(scene["other"]["place_xy"] if (scene["other"] and o is scene["other"]) else o["xy"]) for o in nt}
        off = {k: float(np.linalg.norm(self.pos(k)[:2] - v)) for k, v in expect.items()}
        speed = max([float(np.linalg.norm(d.qvel[self._dof(k)][:3])) for k in self.present] or [0.0])
        touching = [k for k in self.present if env.check_contact(self.robot_geoms, self.models[k])]
        ok = stop is None and moved < 0.002 and opened is not None and start_ok and (pre is None or pre["ok"]) and max(off.values(), default=0.0) < T.PLACED_TOL_M and not touching     # the reported speed is recorded only: upright cylinders jitter in place on the table contact
        self.entry_pos = {k: self.pos(k) for k in self.present}
        self.touch, self.nt_grasped, self.tracking = collections.Counter(), [], True
        return {"valid": bool(ok), "entry": scene["entry"], "open_steps": opened, "start_reached": bool(start_ok), "monitor_at_entry": stop, "target_moved_before_entry_m": moved, "prelude": pre, "object_offset_m": off,
                "object_speed_max_m_s": speed, "robot_touching_at_entry": touching, "state_hash": self.state_hash(),
                "start_goal_distance_m": float(np.linalg.norm(self.goal_world[0] - self.eef()[0])), "start_goal_angle_rad": float(np.linalg.norm(K.mat_to_rotvec(self.goal_world[1] @ self.eef()[1].T)))}

    def _dof(self, name):
        a = int(self.mm.jnt_dofadr[self.mm.joint(self.models[name].joints[0]).id])
        return np.arange(a, a + 6)

    # ------------------------------------------------------------------------------------------------------ records
    def step(self, a):
        super().step(a)
        if self.tracking:
            for k in self.present:
                if self.env.check_contact(self.robot_geoms, self.models[k]):
                    self.touch[k] += 1
                if a[6] > 0 and k not in self.nt_grasped and self.env._check_grasp(gripper=self.robot.gripper["right"], object_geoms=self.models[k]):
                    self.nt_grasped.append(k)

    def observe(self, images=False):
        obs = super().observe(images)
        if images and self.alt is not None:                             # collection: the same instant in the other view
            keep = self.view
            self.set_view("hidden" if keep == "visible" else "visible")
            self.alt.append({c: np.ascontiguousarray(self.env.sim.render(camera_name=c, width=K.IMAGE_HW[1], height=K.IMAGE_HW[0])[::-1]) for c in K.CAMERAS})
            self.set_view(keep)
        return obs

    def report(self):
        """Non-target objects during the skill (and its retention test): contacts with the robot, grasps, displacement."""
        mv = {k: float(np.linalg.norm(self.pos(k) - p)) for k, p in self.entry_pos.items()}
        return {"non_target_contact_steps": dict(self.touch), "non_target_grasped": list(self.nt_grasped), "non_target_moved_m": max(mv.values(), default=0.0), "non_target_moved_by_object_m": mv}

    def visibility(self):
        """Per camera at the current state: target pixels with the objects drawn and not drawn, and the objects' pixels."""
        keep, out = self.view, {}
        seg = {}
        for v in ("visible", "hidden"):
            self.set_view(v)
            seg[v] = {c: self.env.sim.render(camera_name=c, width=K.IMAGE_HW[1], height=K.IMAGE_HW[0], segmentation=True)[::-1][..., 1] for c in K.CAMERAS}
        self.set_view(keep)
        ids = [g for k in self.present for g in self.gids[k]]
        for c in K.CAMERAS:
            tv, th = int(np.isin(seg["visible"][c], self.gids["A"]).sum()), int(np.isin(seg["hidden"][c], self.gids["A"]).sum())
            out[c] = {"target_px": tv, "target_px_without_objects": th, "occluded_fraction": float(1 - tv / th) if th else None, "object_px": int(np.isin(seg["visible"][c], ids).sum()), "object_px_hidden_view": int(np.isin(seg["hidden"][c], ids).sum())}
        return out

    def entry_state(self):
        g = self.observe()["goal"].astype(float)
        a = self.pos("A")
        dist = {k: float(np.linalg.norm(self.pos(k)[:2] - a[:2])) for k in self.present}
        return {"goal_distance_m": float(np.linalg.norm(g[1:4])), "goal_rotation_deg": float(np.degrees(np.linalg.norm(g[4:7]))), "eef_height_above_table_m": float(self.eef()[0][2] - self.table_z),
                "joint_speed_max_rad_s": float(np.abs(self.dd.qvel[self.vadr]).max()), "eef_pos_world_m": self.eef()[0].tolist(), "joint_pos_rad": self.dd.qpos[self.qadr].tolist(),
                "nearest_object_m": min(dist.values(), default=None), "object_distance_m": dist, "eef_to_nearest_object_m": min([float(np.linalg.norm(self.pos(k) - self.eef()[0])) for k in self.present], default=None)}


def accept(o, rep):
    """Why a demonstration (or an evaluation scene's expert run) is not accepted, or None."""
    if not o["success"]:
        return "expert: " + str(o["reason"])
    if rep["non_target_grasped"]:
        return "a non-target object was grasped"
    if rep["non_target_contact_steps"]:
        return "robot contact with a non-target object"
    if rep["non_target_moved_m"] > P.DISTURBED_M:
        return "a non-target object moved"
    return None


# ---------------------------------------------------------------------------------------------------------- collection
def collect(first, n):
    """Row t is the observation before action t. One simulation per scene; the images are stored once per view."""
    sim, out = Sim(), P.TRACES / "demos"
    for a in P.ARMS:
        (out / a).mkdir(parents=True, exist_ok=True)
    for seed in range(first, first + n):
        f = out / f"seed_{seed}.json"
        if f.exists():
            continue
        assert K.split_of(seed) == "train"
        scene, t0 = P.sample(seed), time.time()
        sim.set_view("visible")
        r0 = sim.reset(scene)
        meta = {"seed": seed, "split": "train", "skill": "reach_to_grasp", "task": "stage2_reach_to_grasp", "instruction": K.INSTRUCTION, "object": {"family": "cube", "id": "cubeA", "half_size_m": sim.half["A"].tolist()},
                "scene": scene, "reset": r0, "valid": r0["valid"], "stored": False, "fps": K.FPS}
        if r0["valid"]:
            meta.update({"entry_state": sim.entry_state(), "visibility": sim.visibility(), "subgoal_base": {"ee_pos": sim.subgoal["ee_pos"].tolist(), "ee_R": sim.subgoal["ee_R"].tolist()}})
            sim.alt = []
            o, rows = sim.run_skill(W.expert(sim), record=True)
            alt, sim.alt = sim.alt[:len(rows)], None
            rep = sim.report()
            why = accept(o, rep)
            S, G, A, tm = np.stack([r["state"] for r in rows]), np.stack([r["goal"] for r in rows]), np.stack([r["action"] for r in rows]), np.array([r["sim_time"] for r in rows])
            tgt = S[:, 14:17] + G[:, 1:4]
            q = {"goal_fixed_in_base_frame_max_m": float(np.abs(tgt - tgt[0]).max()), "timestep_s_min_max": [float(np.diff(tm).min()), float(np.diff(tm).max())], "frames": len(rows), "alt_frames": len(alt),
                 "views_differ": bool(any(not np.array_equal(rows[0]["images"][c], alt[0][c]) for c in K.CAMERAS)), "target_grasped_at_end": bool(o["stable_grasp"])}
            meta.update({"outcome": o, "non_targets": rep, "reject": why, "n_steps": len(rows), "quality": q, "stored": why is None})
            if why is None:
                assert q["goal_fixed_in_base_frame_max_m"] < 1e-5 and abs(q["timestep_s_min_max"][0] - 1 / K.FPS) < 1e-6 and abs(q["timestep_s_min_max"][1] - 1 / K.FPS) < 1e-6 and len(alt) == len(rows), q
                lab = sorted({r["label"] for r in rows})
                common = {"state": S, "goal": G, "action": A, "sim_time": tm, "label": np.array([lab.index(r["label"]) for r in rows], np.int8), "cube_pos": np.stack([r["cube_pos"] for r in rows])}
                np.savez_compressed(out / "treatment" / f"seed_{seed}.npz", **common, **{f"image.{c}": np.stack([r["images"][c] for r in rows]) for c in K.CAMERAS})
                np.savez_compressed(out / "control" / f"seed_{seed}.npz", **common, **{f"image.{c}": np.stack([x[c] for x in alt]) for c in K.CAMERAS})
                meta["labels"] = lab
                if seed % 10 == 0:                                      # restoration and action alignment: replay the recorded actions from a fresh reset
                    r1 = sim.reset(scene)
                    dev = 0.0                                           # the stored actions are float32: the replay is close, not bit-identical
                    for t in range(len(A)):
                        dev = max(dev, float(np.abs(sim.observe()["state"] - S[t]).max()))
                        sim.step(A[t])
                    meta["replay"] = {"reset_hash_identical": r1["state_hash"] == r0["state_hash"], "state_max_abs_deviation_under_recorded_actions": dev}
        meta["wall_s"] = time.time() - t0
        f.write_text(json.dumps(meta, indent=1, default=float))
        print(seed, scene["entry"], len(P.non_targets(scene)), "stored" if meta["stored"] else (meta.get("reject") or "invalid entry"), flush=True)


# ---------------------------------------------------------------------------------------------------------- evaluation
def _emitter(f):
    def emit(**r):
        f.write(json.dumps(r, default=float) + "\n")
        f.flush()
    return emit


def _done(out):
    return {json.loads(l)["scene"] for l in out.read_text().splitlines() if json.loads(l)["kind"] == "done"} if out.exists() else set()


def _policies(models, out, first):
    return {m: W.PolicyClient(ROOT / P.MODELS[m], str(out.parent / f"server_{m}_{first}.log")) for m in models.split(",")}


def e2_eligibility(first, n, out):
    proto, out = json.loads((P.DOCS / "protocol.json").read_text()), Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done, sim = _done(out), Sim()
    with open(out, "a") as f:
        emit = _emitter(f)
        for sc in proto["E2"]["scenes"][first:first + n]:
            if sc["id"] in done:
                continue
            base = {"scene": sc["id"], "seed": sc["seed"], "stratum": sc["stratum"]}
            sim.set_view("visible")
            r0 = sim.reset(sc)
            if not r0["valid"]:
                emit(**base, kind="eligibility", eligible=False, exclusion="prelude or entry state invalid", reset=r0)
            else:
                ent, vis = sim.entry_state(), sim.visibility()
                obs = sim.observe(images=True)
                sim.set_view("hidden")
                oh = sim.observe(images=True)
                same = bool(np.array_equal(oh["state"], obs["state"]) and np.array_equal(oh["goal"], obs["goal"]) and sim.state_hash() == r0["state_hash"])
                np.savez_compressed(out.parent / f"entry_{sc['id']}.npz", **{f"visible.{c}": v for c, v in obs["images"].items()}, **{f"hidden.{c}": v for c, v in oh["images"].items()})
                o = W9.run(sim, W.expert(sim))
                rep = sim.report()
                why = accept(o, rep)
                emit(**base, kind="eligibility", eligible=why is None, exclusion=why, reset=r0, entry=ent, visibility=vis, hidden_changes_only_images=same, expert={**o, **rep})
            emit(**base, kind="done")
            print(sc["id"], sc["stratum"], sc["entry"], r0["valid"], flush=True)


def e2_runs(first, n, out, models):
    import v2_f030_worker as W30
    proto, out = json.loads((P.DOCS / "protocol.json").read_text()), Path(out)
    el = {r["scene"]: r for f in sorted(out.parent.glob("eligibility_*.jsonl")) for r in map(json.loads, f.read_text().splitlines()) if r["kind"] == "eligibility"}
    assert all(s["id"] in el for s in proto["E2"]["scenes"]), "the eligibility pass must be complete before any policy run"
    done, sim, pols = _done(out), Sim(), _policies(models, out, first)
    with open(out, "a") as f:
        emit = _emitter(f)
        for sc in proto["E2"]["scenes"][first:first + n]:
            if sc["id"] in done or not el[sc["id"]]["eligible"]:
                continue
            base, line = {"scene": sc["id"], "seed": sc["seed"], "stratum": sc["stratum"]}, {}
            for view in proto["E2"]["views"]:
                for k, p in pols.items():
                    sim.set_view(view)
                    r = sim.reset(sc)
                    o = W30.run(sim, p, p, sc["seed"])
                    emit(**base, kind="run", view=view, model=k, restore_identical=r["state_hash"] == el[sc["id"]]["reset"]["state_hash"], **o, **sim.report())
                    line[view[0] + ":" + k] = T.outcomes(o)["reach"]
            emit(**base, kind="done")
            print(sc["id"], line, flush=True)
    for p in pols.values():
        p.close()


def e1(first, n, out, models):
    """F030's frozen scenes with F030's harness: condition B (and D) for the F031 checkpoints."""
    import v2_f030_factorial as F
    import v2_f030_worker as W30
    proto, out = json.loads((P.DOCS / "protocol.json").read_text()), Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    p30 = json.loads((F.DOCS / "protocol.json").read_text())
    el = {r["scene"]: r for r in F.load("eligibility_*.jsonl") if r["kind"] == "eligibility"}
    done, sim, pols = _done(out), W30.Sim(), _policies(models, out, first)
    with open(out, "a") as f:
        emit = _emitter(f)
        for sc in p30["scenes"][first:first + n]:
            if sc["id"] in done or not el[sc["id"]]["eligible"]:
                continue
            base, line = {"scene": sc["id"], "seed": sc["seed"]}, {}
            for cond in proto["E1"]["conditions"]:
                c = p30["conditions"][cond]
                for k, p in pols.items():
                    r = sim.enter(sc, c["settled"])
                    with sim.hidden(c["hidden"]):
                        o = W30.run(sim, p, p, sc["seed"])
                    emit(**base, kind="run", condition=cond, model=k, restore_identical=r["state_hash"] == el[sc["id"]]["entry"]["state_hash"], **o)
                    line[cond[0] + ":" + k] = T.outcomes(o)["reach"]
            emit(**base, kind="done")
            print(sc["id"], line, flush=True)
    for p in pols.values():
        p.close()


def e4(scene_id, out_dir, models):
    """F029's drawer evaluation, unchanged, pointed at the F031 checkpoints and at F031's trace directory."""
    T.CHECKPOINTS = {m: P.MODELS[m] for m in models.split(",")}
    T.TRACES = P.TRACES / "e4"
    scenes = json.loads((ROOT / "docs/v2_f029/scenes.json").read_text())
    scenes["diagnostic_subset"]["C_drawer"] = []                        # no image-zeroing runs
    f = P.TRACES / "e4" / "scenes.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(scenes))
    W9.drawer(f, scene_id, out_dir)


if __name__ == "__main__":
    cmd, a = sys.argv[1], sys.argv[2:]
    if cmd == "collect":
        collect(int(a[0]), int(a[1]))
    elif cmd == "e2_eligibility":
        e2_eligibility(int(a[0]), int(a[1]), a[2])
    elif cmd in ("e2_runs", "e1"):
        {"e2_runs": e2_runs, "e1": e1}[cmd](int(a[0]), int(a[1]), a[2], a[3])
    elif cmd == "e4":
        e4(a[0], a[1], a[2])
    else:
        sys.exit(__doc__)
