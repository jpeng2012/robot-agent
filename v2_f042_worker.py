#!/usr/bin/env python3
"""V2-F042 simulator side: F039-F041's tabletop benchmark with the obstacle made a free-standing block, the push skill
(Skill C), and three-skill episodes planned with v2_f042_bench.plan.

  python v2_f042_worker.py expert <out.jsonl> <object> <first_seed> <n>                 scripted push on sampled push goals (no policy, no rendering)
  python v2_f042_worker.py collect <out_dir> <object> <first_seed> <n>                  push demonstrations with cameras
  python v2_f042_worker.py atomic <out.jsonl> <tasks.json> [first n]                    learned push on held-out push goals
  python v2_f042_worker.py screen <out.jsonl> <object> <first_seed> <n>                 scripted search for a completing plan per scene (labels; no policy)
  python v2_f042_worker.py compose <out.jsonl> <tasks.json> [first n] [conds=a,b,...]   three-skill episodes, one per planning condition (deduplicated by plan)

Skills A and B are executed by the frozen joint_s1000 checkpoint, Skill C by push_s1000 (trained here from joint_s1000
on push demonstrations only). Privileged simulator state is read by the sensor proxy (object and block pose, exact in
this milestone), the harness (monitors, completion checks, scripted experts) and diagnostics."""
import json
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import v2_f028_skill as K  # noqa: E402
import v2_f028_worker as W  # noqa: E402
import v2_f035_skill as K35  # noqa: E402
import v2_f035_worker as X35  # noqa: E402
import v2_f036_compose as C  # noqa: E402
import v2_f036_worker as X36  # noqa: E402
import v2_f037_select as S37  # noqa: E402
import v2_f037_worker as X37  # noqa: E402
import v2_f039_bench as B  # noqa: E402
import v2_f039_worker as W39  # noqa: E402
import v2_f040_bench as F  # noqa: E402
import v2_f040_worker as W40  # noqa: E402
import v2_f041_bench as R  # noqa: E402
import v2_f042_bench as P  # noqa: E402

_yaw = X35._yaw
BLOCK_PARK = np.array([0.0, 2.0, 0.031])                                # on the floor, out of the way, until a scene places it
DOMAIN = json.loads((ROOT / "docs/v2_f039/manifests.json").read_text())["domain"]
PUSH_CKPT = ROOT / "traces/v2/train/f042_push2_s1000/checkpoints/last/pretrained_model"     # goal encoding v2 (f042_push_s1000: v1, failed the atomic test)
SPLITS = {"train": (300000, 309999), "development": (310000, 310999), "atomic": (320000, 320999), "evaluation": (330000, 339999)}


class SimPush(W40.SimP):
    """F040's simulator with the obstacle as a free body (6 cm cube, 86 g) that Skill C can push. Skills A and B see
    it exactly as before: any robot contact with it is a monitor stop. During Skill C only the gripper may touch it."""

    def __init__(self, obj="cube"):
        import robosuite.environments.manipulation.lift as L
        from robosuite.models.objects import BoxObject, CylinderObject
        spec, box0, arena0 = B.OBJECTS[obj], L.BoxObject, L.TableArena

        def make_object(name, size_min=None, size_max=None, **kw):
            if spec.get("density"):
                kw["density"] = spec["density"]
            if spec["shape"] == "box":
                return BoxObject(name=name, size=spec["half"], **kw)
            return CylinderObject(name=name, size=[spec["radius"], spec["half_h"]], **kw)

        def make_arena(*a, **kw):
            import xml.etree.ElementTree as ET
            arena = arena0(*a, **kw)
            body = ET.SubElement(arena.worldbody, "body", {"name": "f039_block", "pos": " ".join(map(str, BLOCK_PARK))})
            ET.SubElement(body, "freejoint", {"name": "f042_block_j"})
            ET.SubElement(body, "geom", {"name": "f039_block_g", "type": "box", "size": " ".join(map(str, B.BLOCK_HALF)), "rgba": W39.BLOCK_RGBA, "group": "0", "contype": "1", "conaffinity": "1", "density": str(P.BLOCK_DENSITY),
                                         "friction": "0.8 0.005 0.0001"})
            return arena

        try:
            if spec["shape"] != "cube":
                L.BoxObject = make_object
            L.TableArena = make_arena
            X37.SimD.__init__(self)
        finally:
            L.BoxObject, L.TableArena = box0, arena0
        self.obj, self.has_block = obj, True
        m = self.env.sim.model
        if spec["shape"] == "cylinder":
            self.cube_half = np.array([spec["radius"], spec["radius"], spec["half_h"]])
        self.half = B.half_extents(obj, self.cube_half)
        self.obj_gids = [m.geom_name2id(g) for g in self.env.cube.contact_geoms]
        self.finger_vadr = np.array(self.robot._ref_gripper_joint_vel_indexes["right"])
        self.block_gid, self.block_bid = m.geom_name2id("f039_block_g"), m.body_name2id("f039_block")
        j = m.joint_name2id("f042_block_j")
        self.block_qadr, self.block_vadr = int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])
        self.arm_geoms = list(self.robot.robot_model.contact_geoms)
        self.block, self.pushing, self.push = None, False, None
        self.info.update({"object": obj, "object_spec": spec, "half_extents_m": self.half.tolist(), "obstacle": "free block", "block_mass_kg": float(m.body_mass[self.block_bid])})

    # ------------------------------------------------------------------------------------------------------ block
    def _set_block(self, pose):
        d = self.env.sim.data
        if pose is None:
            p, yaw = BLOCK_PARK, 0.0
        else:
            (x, y), yaw = pose
            p = [x, y, self.table_z + B.BLOCK_HALF[2]]
        d.qpos[self.block_qadr:self.block_qadr + 7] = [p[0], p[1], p[2], np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        d.qvel[self.block_vadr:self.block_vadr + 6] = 0.0
        self.env.sim.forward()

    def block_pose(self):
        """Simulator ground truth: sensor proxy, harness and diagnostics."""
        d = self.env.sim.data
        return d.body_xpos[self.block_bid].copy(), d.body_xmat[self.block_bid].reshape(3, 3).copy()

    def _block_pose(self):
        return self.block_pose()

    def observe_block(self):
        """Sensor proxy for the block (exact in this milestone): centre and yaw."""
        p, Rb = self.block_pose()
        return {"xy": p[:2].tolist(), "yaw": _yaw(Rb), "stamp": float(self.env.sim.data.time)}

    @contextmanager
    def imagining(self, block=None, q=None):
        """Planning on a predicted state: the block at `block` ({"xy", "yaw"}) and / or the arm at joints `q`. The
        simulator's own state is restored afterwards."""
        d = self.env.sim.data
        q0, v0 = d.qpos.copy(), d.qvel.copy()
        try:
            if block is not None:
                d.qpos[self.block_qadr:self.block_qadr + 7] = [block["xy"][0], block["xy"][1], self.table_z + B.BLOCK_HALF[2], np.cos(block["yaw"] / 2), 0, 0, np.sin(block["yaw"] / 2)]
            if q is not None:
                d.qpos[self.qadr] = q
            self.env.sim.forward()
            yield
        finally:
            d.qpos[:], d.qvel[:] = q0, v0
            self.env.sim.forward()

    def monitor(self, grasped):
        stop = X37.SimD.monitor(self, grasped)                          # F028's monitor (joint margin, workspace, table contact, object disturbed)
        if stop is None and self.block is not None:
            if self.env.check_contact(self.arm_geoms if self.pushing else self.robot_geoms, ["f039_block_g"]):
                return "robot contact with the obstacle"
        return stop

    def observe(self, images=False):
        if self.subgoal["skill"] == P.PUSH_ONEHOT:                      # the block's position is fresh at every observation, as the object's is for Skill B
            self.subgoal["obj_pos"] = K.to_base(self.block_pose()[0], np.eye(3), self.base_pose())[0]
        return super().observe(images)

    # ------------------------------------------------------------------------------------------------------ Skill C
    def push_geometry(self, k, dist, block=None):
        b = self.observe_block() if block is None else block
        return P.push_goal([b["xy"][0], b["xy"][1], self.table_z + B.BLOCK_HALF[2]], b["yaw"], k, dist, self.table_z, self.R_down, self.closing_angle)

    def begin_push(self, k, dist):
        """The Skill C request from the observed block pose."""
        g, bp = self.push_geometry(k, dist), self.base_pose()
        tb = self.observe_block()
        ep, eR = K.to_base(g["start"], g["hand_R"], bp)                 # goal encoding v2: the end-effector part is the pose the stroke STARTS from (v1 used its end pose; see docs/v2_f042/amendment_1.json)
        self.subgoal = K.make_subgoal(P.PUSH_ONEHOT, ee_pos=ep, ee_R=eR, obj_pos=K.to_base(self.block_pose()[0], np.eye(3), bp)[0],
                                      region=np.append(K.to_base(np.array([g["target"][0], g["target"][1], self.table_z + B.BLOCK_HALF[2]]), np.eye(3), bp)[0], P.PUSH_REGION_RADIUS_M), object_ref="block")
        self.push = {**g, "dir_base": K.to_base(g["dir"], np.eye(3), np.array([0.0, 0.0, bp[2]]))[0], "block0": tb, "z": float(g["end"][2])}
        self.cube0 = self.cube()[0]                                     # the monitor's 'object disturbed' reference
        return self.push

    def push_check(self, k, dist, block=None):
        """Local feasibility of one push goal from the current joints: the stroke's waypoints are reachable with the
        planning joint margin, and the robot stays clear of the table and of the manipulated object."""
        g = self.push_geometry(k, dist, block)
        r = self.ik_chain(g["waypoints"], iters=S37.IK_ITERS, null=S37.IK_NULL, mass=True, tol=S37.IK_TOL)
        q, clear = None, np.inf
        for wp in g["waypoints"][1:3]:
            q = np.asarray(self.ik_chain([wp], q, iters=S37.IK_ITERS, null=S37.IK_NULL, mass=True, tol=S37.IK_TOL)["q_end"])
            m, d = self._scratch(q, 0.0, None)
            clear = min(clear, self._distance(m, d, self.robot_gids, self.table_gids + self.obj_gids))
        ok = bool(r["converged"] and r["min_joint_margin_rad"] >= B.LOCAL_MARGIN_RAD and clear >= B.CLEAR_MIN_M)
        return {"feasible": ok, "converged": r["converged"], "min_joint_margin_rad": r["min_joint_margin_rad"], "clearance_m": float(clear), "q_end": r["q_end"], "target_xy": g["target"][:2].tolist()}

    def run_push(self, controller, record=False):
        """One Skill C execution. Ends when the hand is open and lifted after the stroke, on a monitor stop, or at the
        step budget; then the harness holds still and measures the block and the object."""
        pu, rows, labels, stop, done, low = self.push, [], [], None, False, False
        b0, y0, c0 = np.asarray(pu["block0"]["xy"]), pu["block0"]["yaw"], self.cube()[0]
        self.pushing = True
        try:
            for t in range(P.MAX_STEPS_C):
                obs = self.observe(images=record or getattr(controller, "needs_images", False))
                a, lab = controller(obs, t)
                if record:
                    rows.append({"state": obs["state"], "goal": obs["goal"], "action": a.astype(np.float32), "sim_time": obs["sim_time"], "images": obs["images"], "label": lab, "block_pos": self.block_pose()[0]})
                labels.append(lab)
                self.step(a)
                stop = self.monitor(False)
                if stop:
                    break
                low |= bool(self.eef()[0][2] - pu["z"] <= P.PUSH_Z_TOL_M)        # the hand has been down at the stroke height in this execution
                if low and a[6] < 0 and float(np.abs(self.env.sim.data.qpos[self.fadr]).mean()) >= K.FINGER_OPEN_M - K.FINGER_CLOSING_MARGIN_M and self.eef()[0][2] - pu["z"] >= P.PUSH_RETREAT_DONE_M:
                    done = True
                    break
        finally:
            self.pushing = False
        p_before = self.block_pose()[0]
        if not stop:
            for _ in range(K35.STABLE_HOLD_STEPS):
                self.step(K.track_action(np.zeros(3), np.zeros(3), -1.0))
        bp, bR = self.block_pose()
        d = {"stop": stop, "steps": t + 1, "done": bool(done), "timeout": bool(not done and not stop), "dist_m": pu["dist_m"], "k": pu["k"], "final_err_m": float(np.linalg.norm(bp[:2] - pu["target"][:2])),
             "moved_m": float(np.linalg.norm(bp[:2] - b0)), "along_err_m": float((bp[:2] - pu["target"][:2]) @ pu["dir"][:2]), "yaw_change_rad": float(abs((_yaw(bR) - y0 + np.pi) % (2 * np.pi) - np.pi)),
             "block_upright": bool(bR[2, 2] >= K35.UPRIGHT_MIN), "object_move_m": float(np.linalg.norm(self.cube()[0] - c0)), "post_move_m": float(np.linalg.norm(bp - p_before)),
             "reached_stroke_height": bool(low), "labels": {l: labels.count(l) for l in dict.fromkeys(labels)}, "block_final": {"xy": bp[:2].tolist(), "yaw": _yaw(bR)}, "state_hash": self.state_hash()}
        d.update(P.push_outcome(d))
        return d, rows


def expert_c(sim):
    def ctl(obs, t):
        return P.push_action(obs["goal"], sim.push["dir_base"], obs["finger_qpos"])
    return ctl


def push_scene(seed, obj):
    """A scene for the push skill alone: F039's obstacle scene for the seed and a sampled push goal (direction, distance)."""
    scene = B.sample_scene(seed, obj, (seed // 2) % 4)
    r = np.random.default_rng([42, int(seed)])
    scene["push"] = {"k_order": r.permutation(4).tolist(), "dist_m": float(r.uniform(*P.PUSH_RANGE_M))}
    return scene


def reset_push(sim, scene):
    """Reset; the first sampled direction whose push is locally feasible. Returns the reset record with `push` (or None)."""
    r0 = W39._reset(sim, scene)
    r0["push"] = None
    if r0["valid"]:
        b, pc = sim.observe_block(), sim.cube()[0]
        for k in scene["push"]["k_order"]:
            geo = [c for c in P.push_candidates(b["xy"], b["yaw"], pc[:2]) if c["k"] == k]
            t = np.asarray(b["xy"]) + scene["push"]["dist_m"] * P.push_dir(b["yaw"], k)[:2]
            if geo[0]["local_geometry"] and np.abs(t).max() <= P.TABLE_LIMIT_M and np.linalg.norm(t - pc[:2]) >= P.BLOCK_FROM_OBJECT_M and sim.push_check(k, scene["push"]["dist_m"])["feasible"]:
                r0["push"] = {"k": int(k), "dist_m": scene["push"]["dist_m"]}
                break
    return r0


def expert(out, obj, first, n):
    sim, done = SimPush(obj), X35._append(out)
    with open(out, "a") as f:
        for seed in range(first, first + n):
            if seed in done:
                continue
            scene = push_scene(seed, obj)
            rec = {"seed": seed, "object": obj, "valid": False}
            if scene["destination"] is not None:
                r0 = reset_push(sim, scene)
                rec.update({"valid": bool(r0["valid"] and r0["push"] is not None), "reset_hash": r0["state_hash"], "push": r0["push"]})
                if rec["valid"]:
                    sim.begin_push(r0["push"]["k"], r0["push"]["dist_m"])
                    rec["expert"], _ = sim.run_push(expert_c(sim))
            f.write(json.dumps(rec, default=float) + "\n")
            f.flush()
    print("expert", obj, first, n, flush=True)


def collect(out_dir, obj, first, n):
    """Push demonstrations: row t is the observation before action t. Only successful episodes are stored."""
    sim, out = SimPush(obj), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for seed in range(first, first + n):
        f = out / f"seed_{seed}.json"
        if f.exists():
            continue
        assert SPLITS["train"][0] <= seed <= SPLITS["train"][1], f"seed {seed} is not a training seed"
        scene, t0 = push_scene(seed, obj), time.time()
        meta = {"seed": seed, "skill": P.PUSH, "skill_onehot": P.PUSH_ONEHOT, "instruction": P.INSTRUCTION_C, "object": obj, "valid": False, "stored": False, "fps": K.FPS}
        if scene["destination"] is not None:
            r0 = reset_push(sim, scene)
            meta.update({"valid": bool(r0["valid"] and r0["push"] is not None), "reset_hash": r0["state_hash"], "push": r0["push"]})
            if meta["valid"]:
                sim.begin_push(r0["push"]["k"], r0["push"]["dist_m"])
                o, rows = sim.run_push(expert_c(sim), record=True)
                meta.update({"outcome": o, "n_steps": len(rows), "stored": bool(o["success"])})
                if o["success"]:
                    lab = sorted({r["label"] for r in rows})
                    np.savez_compressed(out / f"seed_{seed}.npz", state=np.stack([r["state"] for r in rows]), goal=np.stack([r["goal"] for r in rows]), action=np.stack([r["action"] for r in rows]),
                                        sim_time=np.array([r["sim_time"] for r in rows]), label=np.array([lab.index(r["label"]) for r in rows], np.int8), block_pos=np.stack([r["block_pos"] for r in rows]),
                                        **{f"image.{c}": np.stack([r["images"][c] for r in rows]) for c in K.CAMERAS})
                    meta["labels"] = lab
        meta["wall_s"] = time.time() - t0
        f.write_text(json.dumps(meta, indent=1, default=float))
    print("collected", obj, first, n, flush=True)



# ---------------------------------------------------------------------------------------------------------- tasks
def task_scene(t):
    """Scene of a composition task: F039's scene for the seed and object; the block either beside the destination
    (F039's placement, `block_side`) or standing at `block_xy` / `block_yaw` (on or near the destination)."""
    scene = B.sample_scene(t["seed"], t["object"], t.get("block_side"))
    if t.get("destination") is not None:
        scene["destination"] = t["destination"]
    scene["block_xy"], scene["block_yaw"] = t.get("block_xy"), t.get("block_yaw")
    return scene


def sample_task(seed, obj, mode):
    """mode 'on': the block stands within 5 cm of the destination centre (the destination is obstructed); 'beside':
    F039's placement, 15 mm beside the placed object (regression scenes)."""
    t = {"id": f"{mode}_{obj}_{seed}", "seed": int(seed), "object": obj, "mode": mode, "families": DOMAIN[obj]["families"], "block_side": (seed // 2) % 4 if mode == "beside" else None}
    if mode == "on":
        dest = K35.sample_scene(seed, zone=bool(seed % 2))["destination"]
        if dest is not None:
            r = np.random.default_rng([43, int(seed)])
            rad, ang = float(r.uniform(0.0, 0.05)), float(r.uniform(-np.pi, np.pi))
            t.update({"block_xy": [dest["xy"][0] + rad * np.cos(ang), dest["xy"][1] + rad * np.sin(ang)], "block_yaw": float(r.uniform(-np.pi / 4, np.pi / 4)), "block_offset_m": rad})
    return t


def reset_task(sim, t):
    scene = task_scene(t)
    if scene["destination"] is None:
        return scene, {"valid": False, "state_hash": None, "exclusion": "no destination"}
    r0 = W39._reset(sim, scene)
    if scene["block_xy"] is not None:
        sim._set_block((scene["block_xy"], scene["block_yaw"]))
        pc = sim.cube()[0]
        sim.block = {"xy": list(scene["block_xy"]), "yaw": scene["block_yaw"], "from_object_m": float(np.hypot(scene["block_xy"][0] - pc[0], scene["block_xy"][1] - pc[1]))}
        sim.block["valid"] = bool(sim.block["from_object_m"] >= B.BLOCK_MIN_FROM_OBJECT_M and np.abs(scene["block_xy"]).max() <= P.TABLE_LIMIT_M and sim.monitor(False) is None)
        r0.update({"valid": bool(r0["valid"] and sim.block["valid"]), "block": sim.block, "state_hash": sim.state_hash()})
    r0["task_hash"] = r0["state_hash"]                                   # what the task lists store: for a block beside the destination, F039's hash, taken before the block is placed
    r0["state_hash"] = sim.state_hash()                                 # the actual state, block included (restore() compares against this)
    sim.task_scene = scene
    return scene, r0


def restore(sim, t, acts, want):
    """The state after the stepped actions `acts` of this task, by replay from its reset."""
    acts = [a.copy() for a in acts]
    reset_task(sim, t)
    for a in acts:
        sim.step(a)
    return sim.state_hash() == want


# ---------------------------------------------------------------------------------------------------------- world model
class World:
    """The planner's view of one task state: skill options with the checks their contracts name. Reads the object
    estimate (F040's proxy, exact) and the observed block pose; predictions are made by `SimPush.imagining`."""

    def __init__(self, sim, t):
        self.sim, self.t = sim, t
        self.est = sim.observe_object("L0", t["seed"], 0, 0)
        self.blk = sim.observe_block()
        self.cands = W39.task_candidates(sim, t)
        self.byid = {c["id"]: c for c in self.cands}
        self.plans, self._push = {}, None
        self.lat = {"grasp_sets_s": 0.0, "push_s": 0.0}

    def push_options(self):
        if self._push is None:
            t0, out = time.time(), []
            for c in P.push_candidates(self.blk["xy"], self.blk["yaw"], self.est.pos[:2]):
                chk = self.sim.push_check(c["k"], c["dist_m"]) if c["local_geometry"] else None
                out.append({**c, "local": bool(chk and chk["feasible"]), "check": None if chk is None else {k: chk[k] for k in ("converged", "min_joint_margin_rad", "clearance_m")},
                            "q_end": None if chk is None else chk["q_end"], "block_after": {"xy": c["target_xy"], "yaw": self.blk["yaw"]}})
            self._push, self.lat["push_s"] = out, time.time() - t0
        return self._push

    def grasp_options(self, push):
        key = None if push is None else push["id"]
        if key not in self.plans:
            t0, sim = time.time(), self.sim

            def run(cs):
                return {c["id"]: sim.plan(c, self.est, robust=False) for c in cs}
            with (sim.imagining(block=push["block_after"], q=np.asarray(push["q_end"])) if push is not None else sim.imagining()):
                pl = run(self.cands)
                if not any(p["nominal_ok"] for p in pl.values()):       # F041: the expanded set after every first-set candidate is rejected
                    ex = [c for c in R.expand(sim.obj, self.cands, self.t.get("families"), sim.cube_half) if c["supported"]]
                    self.byid.update({c["id"]: c for c in ex})
                    pl.update(run(ex))
            self.plans[key] = [{"id": i, "local": bool(p["local"]["feasible"]), "next_ok": bool(p["nominal_ok"]), "score": float(p["verdict"]["score"]), "default": i == self.cands[0]["id"], "expanded": i not in {c["id"] for c in self.cands},
                                "verdicts": p["verdict"]["verdicts"], "margins": p["verdict"]["margins"]} for i, p in pl.items()]
            self.lat["grasp_sets_s"] += time.time() - t0
        return self.plans[key]

    def record(self):
        return {"estimate": self.est.record(), "block": self.blk, "push_options": [{k: v for k, v in p.items() if k != "q_end"} for p in (self._push or [])], "grasp_options": {str(k): v for k, v in self.plans.items()}, "planning_s": self.lat}


# ---------------------------------------------------------------------------------------------------------- policies
class PushClient(X37.Client):
    """F037's client serving the push checkpoint: the request (skill id, instruction, subgoal vector) is checked before every inference."""

    def start(self, seed, skill_id=P.PUSH):
        assert skill_id == P.PUSH
        self.begin(seed)
        self.skill_id, self.task, self.sent, self.history = skill_id, P.INSTRUCTION_C, [], []

    def __call__(self, obs, t):
        if not self.queue:
            g = K35.validate_goal(obs["goal"])
            sent = [self.skill_id, self.task, K.SKILLS[int(np.argmax(g[16:]))], [int(g[i]) for i in (0, 7, 11)]]
            assert sent == [P.PUSH, P.INSTRUCTION_C, P.PUSH_ONEHOT, P.GOAL_FLAGS_C], sent
            self.sent.append(sent)
        return X35.Client.__call__(self, obs, t)


def clients(out, push=True, ab=True):
    return (W39._client("joint_s1000", out) if ab else None), (PushClient(PUSH_CKPT, str(out) + ".push.server.log") if push else None)


def exec_push(sim, ctl, opt, seed=None, n=0):
    """One push (learned if `ctl` is a client, else the scripted expert) on push option `opt`, with what the planner predicted."""
    sim.begin_push(opt["k"], opt["dist_m"])
    if seed is not None:
        ctl.start(seed)
        ctl.calls = 700 + 100 * n                                       # action-sampling seeds distinct from the other skills' and per push
    t0 = time.time()
    o, _ = sim.run_push(ctl if seed is not None else expert_c(sim))
    b = sim.observe_block()
    o.update({"option": opt["id"], "predicted_block": opt["block_after"], "observed_block": b, "prediction_error_m": float(np.linalg.norm(np.asarray(b["xy"]) - opt["block_after"]["xy"])), "wall_s": time.time() - t0})
    if seed is not None:
        o["inferences"] = ctl.calls - (700 + 100 * n)
    return o


def exec_ab(sim, pol, t, world, cid, oracle=True):
    """Learned Skill A to candidate `cid`, F040's handoff estimate and verification (recorded), learned Skill B; if the
    placement fails, the scripted Skill B from the same handoff state (replay) as an offline label."""
    c, est, seed = world.byid[cid], world.est, t["seed"]
    acts0 = list(sim.log)
    sim.begin_est(c, est)
    pol.start(seed, "reach_to_grasp")
    pol.calls = 0
    a, _ = sim.run_grasp(pol)
    a["inferences"] = pol.calls
    rec = {"id": cid, "skill_a": a}
    if a["stable_grasp"]:
        acts, gw = list(sim.log), sim.goal_world
        pol.switch("transport_and_place")
        c1 = pol.calls
        p, Rh = sim.eef()
        est_h = F.grasp_constrain(F.fuse([est, sim.observe_object("L0", seed, 0, F.OBS["handoff"], on_table=False)]), p, Rh @ sim.close_hand)
        h = sim.handoff(c, est, est_h)
        rec["handoff"] = {"nominal": h["nominal"], "verify": h["verify"]["nominal"]["action"], "failed": h["verify"]["nominal"]["failed"], "clearance_m": h["checks"]["clearance_m"], "chain": h["checks"]["chain"]}
        rec["b"] = W40._b(sim, pol, c1)
        if oracle and not rec["b"]["success"]:
            ok = restore(sim, t, acts, a["state_hash"])
            sim.goal_world = gw
            rec["oracle"] = {"restore_identical": ok}
            if ok:
                sim.begin_place()                                       # privileged request: offline label only
                o = X36.oracle(sim)
                rec["oracle"].update({"success": o["success"], "reason": o["reason"]})
    return rec


# ---------------------------------------------------------------------------------------------------------- atomic
def atomic(out, tasks, first=0, n=None):
    """Learned push on held-out push goals: [{"id", "seed", "object", "k", "dist_m", "reset_hash"}]."""
    tasks, done = json.loads(Path(tasks).read_text())[first:None if n is None else first + n], X35._append(out, "id")
    sims, (_, pc) = {}, clients(out, ab=False)
    with open(out, "a") as f:
        for t in tasks:
            if t["id"] in done:
                continue
            sim = sims[t["object"]] if t["object"] in sims else sims.setdefault(t["object"], SimPush(t["object"]))
            r0 = W39._reset(sim, B.sample_scene(t["seed"], t["object"], (t["seed"] // 2) % 4))
            rec = {"id": t["id"], "seed": t["seed"], "object": t["object"], "k": t["k"], "dist_m": t["dist_m"], "valid": bool(r0["valid"] and r0["state_hash"] == t["reset_hash"])}
            if rec["valid"]:
                chk = sim.push_check(t["k"], t["dist_m"])
                opt = {"id": t["id"], "k": t["k"], "dist_m": t["dist_m"], "block_after": {"xy": chk["target_xy"], "yaw": sim.observe_block()["yaw"]}}
                rec["push"] = exec_push(sim, pc, opt, t["seed"])
                rec["request_violations"] = 0
            f.write(json.dumps(rec, default=float) + "\n")
            f.flush()
            print(t["id"], rec.get("push", {}).get("success"), rec.get("push", {}).get("reason"), flush=True)
    pc.close()


def atomic_scan(out, obj, first, n):
    """No policy: held-out push goals (scene validity, the sampled feasible push, the scripted expert's outcome)."""
    expert(out, obj, first, n)


# ---------------------------------------------------------------------------------------------------------- screening
MAX_SCREEN_GRASPS = 4                                                   # grasp candidates tried per block position (set order, locally feasible ones)


def _scripted_ab(sim, t, world, cid, acts, h):
    """Scripted Skill A then scripted Skill B on candidate `cid` from the state after `acts` (privileged, exact)."""
    if not restore(sim, t, acts, h):
        return {"id": cid, "restore_identical": False, "complete": False}
    c = world.byid[cid]
    sim.begin_cand(c)
    a, _ = sim.run_grasp(W.expert(sim))
    rec = {"id": cid, "stable_grasp": a["stable_grasp"], "a_stop": a["stop"], "complete": False}
    if a["stable_grasp"]:
        sim.begin_place()
        o, _ = sim.run_place(X35.expert_b(sim))
        rec.update({"complete": bool(o["success"]), "b_reason": o["reason"], "b_stop": o["stop"]})
    return rec


def screen(out, obj, first, n, mode="on"):
    """Independent labels for a scene, by scripted experts only: does some [A, B] candidate complete; if not, which
    pushes (scripted) followed by which grasp candidates complete. Every tried combination is recorded."""
    sim, done = SimPush(obj), X35._append(out)
    with open(out, "a") as f:
        for seed in range(first, first + n):
            if seed in done:
                continue
            t = sample_task(seed, obj, mode)
            scene, r0 = reset_task(sim, t)
            rec = {"seed": seed, "object": obj, "task": t, "valid": bool(r0["valid"]), "reset_hash": r0["state_hash"]}
            if rec["valid"]:
                world = World(sim, t)
                h0 = sim.state_hash()
                here = [o for o in world.grasp_options(None) if o["local"]]
                rec["two_skill"] = []
                for o in here:
                    rec["two_skill"].append(_scripted_ab(sim, t, world, o["id"], [], h0))
                    if rec["two_skill"][-1]["complete"]:
                        break
                rec["two_skill_complete"] = bool(rec["two_skill"] and rec["two_skill"][-1]["complete"])
                rec["pushes"] = []
                if not rec["two_skill_complete"]:
                    restore(sim, t, [], h0)
                    world = World(sim, t)
                    for p in world.push_options():
                        pr = {"id": p["id"], "local": p["local"], "target_xy": p["target_xy"], "grasps": [], "complete": False}
                        if p["local"] and restore(sim, t, [], h0):
                            o = exec_push(sim, None, p)
                            pr["push"] = {k: o[k] for k in ("success", "reason", "final_err_m", "stop")}
                            if o["stop"] is None and o["done"]:
                                acts, h1 = list(sim.log), sim.state_hash()
                                w1 = World(sim, t)
                                for g in [x for x in w1.grasp_options(None) if x["local"]][:MAX_SCREEN_GRASPS]:
                                    pr["grasps"].append(_scripted_ab(sim, t, w1, g["id"], acts, h1))
                                    if pr["grasps"][-1]["complete"]:
                                        pr["complete"] = True
                                        break
                        rec["pushes"].append(pr)
                rec["three_skill_complete"] = bool(any(p["complete"] for p in rec["pushes"]))
            f.write(json.dumps(rec, default=float) + "\n")
            f.flush()
            print(seed, rec.get("two_skill_complete"), rec.get("three_skill_complete"), [(p["id"], p["complete"]) for p in rec.get("pushes", [])], flush=True)
    print("screen", obj, first, n, flush=True)


# ---------------------------------------------------------------------------------------------------------- composition
CONDITIONS = {"fixed": ("fixed", False), "local": ("local", False), "adjacent": ("adjacent", False), "multi": ("multi", False), "adjacent_replan": ("adjacent", True), "multi_replan": ("multi", True)}


def _continue(sim, pa, pc, t, acts, h, members, pushes, trail, results):
    """Plan the remainder for every member condition from the state after `acts`; conditions that decide alike share
    one execution. members: condition names. trail: what was executed so far (shared by the members)."""
    if not restore(sim, t, acts, h):
        for m in members:
            results[m] = {"trail": trail, "end": "harness: state not restorable", "complete": False}
        return
    world, groups, decs = World(sim, t), {}, {}
    for m in members:
        la, replan = CONDITIONS[m]
        d = P.plan(world, la, allow_push=(pushes == 0 or replan), pushes_done=pushes)
        if d["action"] == P.SELECT and d["sequence"][0] != P.PUSH and d["grasp"] is None:
            d["grasp"] = world.cands[0]["id"]
        decs[m] = d
        groups.setdefault((d["action"], d["push"], d["grasp"] if d["push"] is None else None), []).append(m)
    wrec = world.record()
    for (action, push, grasp), ms in groups.items():
        step = {"state": {"pushes_done": pushes, "block": wrec["block"]}, "decisions": {m: decs[m] for m in ms}, "world": wrec}
        if action != P.SELECT:
            for m in ms:
                results[m] = {"trail": trail + [step], "end": "abstain", "complete": False, "reason": decs[m]["reason"]}
            continue
        if not restore(sim, t, acts, h):
            for m in ms:
                results[m] = {"trail": trail + [step], "end": "harness: state not restorable", "complete": False}
            continue
        if push is not None:
            opt = next(p for p in world.push_options() if p["id"] == push)
            o = exec_push(sim, pc, opt, t["seed"], pushes)
            step["push"] = o
            if o["stop"] or not o["done"]:
                for m in ms:
                    results[m] = {"trail": trail + [step], "end": "push: monitor stop" if o["stop"] else "push: not terminated", "complete": False}
                continue
            _continue(sim, pa, pc, t, list(sim.log), sim.state_hash(), ms, pushes + 1, trail + [step], results)
        else:
            step["ab"] = exec_ab(sim, pa, t, world, grasp)
            ok = bool(step["ab"]["skill_a"]["stable_grasp"] and step["ab"]["b"]["success"])
            for m in ms:
                results[m] = {"trail": trail + [step], "end": "executed", "complete": ok}


def compose(out, tasks, first=0, n=None, conds=None):
    """Per task: every planning condition's episode (frozen policies), shared where the conditions decide alike."""
    tasks, done = json.loads(Path(tasks).read_text())[first:None if n is None else first + n], X35._append(out, "id")
    conds = list(CONDITIONS) if conds is None else conds
    sims, (pa, pc) = {}, clients(out)
    with open(out, "a") as f:
        for t in tasks:
            if t["id"] in done:
                continue
            sim = sims[t["object"]] if t["object"] in sims else sims.setdefault(t["object"], SimPush(t["object"]))
            t0 = time.time()
            scene, r0 = reset_task(sim, t)
            rec = {"id": t["id"], "seed": t["seed"], "object": t["object"], "valid": bool(r0["valid"] and r0.get("task_hash") == t["reset_hash"]), "reset_hash": r0["state_hash"], "block": r0.get("block"), "destination": scene["destination"]}
            if rec["valid"]:
                rec["conditions"] = {}
                _continue(sim, pa, pc, t, [], r0["state_hash"], conds, 0, [], rec["conditions"])
            rec["wall_s"] = time.time() - t0
            f.write(json.dumps(rec, default=float) + "\n")
            f.flush()
            print(t["id"], {m: (v["end"], v["complete"], [(s.get("push", {}).get("option"), s.get("ab", {}).get("id")) for s in v["trail"]]) for m, v in rec.get("conditions", {}).items()}, flush=True)
    pa.close()
    pc.close()


if __name__ == "__main__":
    cmd, a = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    kw = dict(x.split("=") for x in a if "=" in x)
    a = [x for x in a if "=" not in x]
    if cmd == "expert":
        expert(a[0], a[1], int(a[2]), int(a[3]))
    elif cmd == "collect":
        collect(a[0], a[1], int(a[2]), int(a[3]))
    elif cmd == "atomic":
        atomic(a[0], a[1], *map(int, a[2:4]))
    elif cmd == "screen":
        screen(a[0], a[1], int(a[2]), int(a[3]), kw.get("mode", "on"))
    elif cmd == "compose":
        compose(a[0], a[1], *map(int, a[2:4]), conds=kw["conds"].split(",") if "conds" in kw else None)
    else:
        sys.exit(__doc__)
