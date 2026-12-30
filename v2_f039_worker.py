#!/usr/bin/env python3
"""F039 simulator side (simulator environment's Python): F037's two-stage task with other rigid objects, a candidate set
of grasp goals per object, an optional fixed obstacle beside the destination, and the measurements of the transition
evaluator.

  python v2_f039_worker.py screen <object> <out.jsonl> <first_seed> <n> [block] [lazy] [dests=<k>]   scripted Skill A -> scripted Skill B on every candidate (no policy)
  python v2_f039_worker.py atomic <model> <tasks.json> <out.jsonl> [first n]         learned Skill A per candidate; learned Skill B from learned and scripted handoffs
  python v2_f039_worker.py compose <model> <tasks.json> <out.jsonl> [first n]        learned Skill A -> learned Skill B on the listed candidates, with predictions

A task is {"id", "seed", "object", "block_side", "destination"?, "candidates": [ids] | "all"}.

The object and the obstacle are put into robosuite's Lift model when the environment is built (its BoxObject and
TableArena are wrapped for the duration of the constructor); no simulator source and no earlier harness is edited.
Privileged simulator state is used by the harness only (requests, geometric checks, verdicts). The policy receives
images, the 26-D state, the instruction and the subgoal vector."""
import json
import sys
import time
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

_yaw = X35._yaw
BLOCK_PARK = np.array([0.0, 0.9, 0.2])                                  # where the obstacle waits when a scene has none (off the table, out of every camera's view of the task)
BLOCK_RGBA = "0.55 0.55 0.6 1"


class SimG(X37.SimD):
    """F037's simulator with the object of `obj` (v2_f039_bench.OBJECTS) and, with `block`, a movable fixed obstacle."""

    def __init__(self, obj="cube", block=False):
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
            body = ET.SubElement(arena.worldbody, "body", {"name": "f039_block", "mocap": "true", "pos": " ".join(map(str, BLOCK_PARK))})
            ET.SubElement(body, "geom", {"name": "f039_block_g", "type": "box", "size": " ".join(map(str, B.BLOCK_HALF)), "rgba": BLOCK_RGBA, "group": "0", "contype": "1", "conaffinity": "1"})
            return arena

        try:
            if spec["shape"] != "cube":
                L.BoxObject = make_object
            if block:
                L.TableArena = make_arena
            super().__init__()
        finally:
            L.BoxObject, L.TableArena = box0, arena0
        self.obj, self.has_block = obj, bool(block)
        m = self.env.sim.model
        if spec["shape"] == "cylinder":
            self.cube_half = np.array([spec["radius"], spec["radius"], spec["half_h"]])
        self.half = B.half_extents(obj, self.cube_half)
        self.obj_gids = [m.geom_name2id(g) for g in self.env.cube.contact_geoms]
        self.finger_vadr = np.array(self.robot._ref_gripper_joint_vel_indexes["right"])
        if block:
            self.block_gid = m.geom_name2id("f039_block_g")
            self.block_mocap = int(m.body_mocapid[m.body_name2id("f039_block")])
        self.block = None
        self.info.update({"object": obj, "object_spec": spec, "half_extents_m": self.half.tolist(), "mass_kg": float(m.body_mass[self.cube_bid]), "obstacle": bool(block)})

    # ------------------------------------------------------------------------------------------------------ scene
    def reset_task(self, scene):
        """F037's reset; then the obstacle (if the scene has one) is put beside the destination. The obstacle is fixed
        and outside Skill A's working area, so the reset state hash does not depend on it."""
        assert scene["object"] == self.obj
        self.block = None
        if self.has_block:
            self._set_block(None)
        r0 = super().reset_task(scene)
        if scene.get("block_side") is not None:
            self.place_block(scene["block_side"])
        r0["block"] = self.block
        if self.block is not None:
            r0["valid"] = bool(r0["valid"] and self.block["valid"])
        return r0

    def _set_block(self, pose):
        d = self.env.sim.data
        if pose is None:
            d.mocap_pos[self.block_mocap], d.mocap_quat[self.block_mocap] = BLOCK_PARK, [1, 0, 0, 0]
        else:
            xy, yaw = pose
            d.mocap_pos[self.block_mocap] = [xy[0], xy[1], self.table_z + B.BLOCK_HALF[2]]
            d.mocap_quat[self.block_mocap] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        self.env.sim.forward()

    def place_block(self, side, dest=None, yaw_goal=None):
        """The obstacle beside side `side` of the object as it will stand at the destination."""
        dest, yaw_goal = dest or self.dest, self.yaw_goal if yaw_goal is None else yaw_goal
        xy, yaw = B.block_pose(dest["xy"], yaw_goal, side, self.obj, self.cube_half)
        self._set_block((xy, yaw))
        pc = self.cube()[0]
        self.block = {"side": int(side), "xy": xy, "yaw": yaw, "from_object_m": float(np.hypot(xy[0] - pc[0], xy[1] - pc[1])),
                      "from_hand_m": float(np.hypot(xy[0] - self.eef()[0][0], xy[1] - self.eef()[0][1]))}
        ws = K.MONITOR["workspace_xy_m"] - B.BLOCK_HALF[0]
        self.block["valid"] = bool(self.block["from_object_m"] >= B.BLOCK_MIN_FROM_OBJECT_M and abs(xy[0]) <= ws and abs(xy[1]) <= ws and self.monitor(False) is None)
        return self.block

    def monitor(self, grasped):
        """F028's monitor; in scenes with the obstacle, robot contact with it is a stop as robot contact with the table is."""
        stop = super().monitor(grasped)
        if stop is None and getattr(self, "block", None) is not None and self.env.check_contact(self.robot_geoms, ["f039_block_g"]):
            return "robot contact with the obstacle"
        return stop

    # ------------------------------------------------------------------------------------------------------ candidates
    def candidates(self):
        return B.candidates(self.obj, self.scene["default_index"], self.scene["grasp"] if self.obj == "cube" else None, self.cube_half)

    def cand_goal(self, c):
        """World hand pose of candidate `c` at the object's CURRENT pose."""
        pc, Rc = self.cube()
        return B.pose(pc, _yaw(Rc), c, self.R_down, self.closing_angle)

    def begin_cand(self, c):
        """The Skill A request for candidate `c` from the current state (F037's begin_grasp with the candidate's pose)."""
        gp, gR = self.cand_goal(c)
        gpb, gRb = K.to_base(gp, gR, self.base_pose())
        self.cube0 = self.cube()[0]
        self.subgoal = K.make_subgoal("reach_to_grasp", ee_pos=gpb, ee_R=gRb, object_ref="cube")
        self.goal_world = (gp, gR)

    # ------------------------------------------------------------------------------------------------------ geometry
    def _scratch(self, q, finger, obj_pose):
        """Scratch simulator data with the arm at `q`, the fingers at `finger` (joint value) and the object at `obj_pose`."""
        import mujoco
        m = self.env.sim.model._model
        d = mujoco.MjData(m)
        d.qpos[:] = self.env.sim.data._data.qpos
        d.mocap_pos[:], d.mocap_quat[:] = self.env.sim.data._data.mocap_pos, self.env.sim.data._data.mocap_quat
        d.qpos[self.qadr] = q
        d.qpos[self.fadr] = np.array([finger, -finger])                 # the two finger joints mirror each other
        if obj_pose is not None:
            adr = m.jnt_qposadr[m.joint(self.cube_joint).id]
            d.qpos[adr:adr + 3] = obj_pose[0]
            mujoco.mju_mat2Quat(d.qpos[adr + 3:adr + 7], np.asarray(obj_pose[1], float).reshape(-1))
        mujoco.mj_kinematics(m, d)
        return m, d

    def _distance(self, m, d, group_a, group_b):
        import mujoco
        ft = np.zeros(6)
        return float(min(mujoco.mj_geomDistance(m, d, a, b, 0.1, ft) for a in group_a for b in group_b))

    def grasp_clearance(self, c):
        """Robot-table (and robot-obstacle) distance at the candidate's grasp pose with the fingers open (scratch data)."""
        g = self.cand_goal(c)
        r = self.ik_chain(S37.grasp_waypoints(g), iters=S37.IK_ITERS, null=S37.IK_NULL, mass=True, tol=S37.IK_TOL)
        m, d = self._scratch(np.asarray(r["q_end"]), K.FINGER_OPEN_M, None)
        env = self.table_gids + ([self.block_gid] if self.block is not None else [])
        return self._distance(m, d, self.robot_gids, env)

    def place_clearance(self, hand, release, obj_in_hand, finger, q0=None):
        """Smallest distance of the robot and the held object to the table top and the obstacle over the waypoints a
        transport_and_place request implies from the hand pose `hand` (lift, above the release pose, release pose with
        the fingers at `finger`, release pose with the fingers open), in scratch data. obj_in_hand: object pose in the
        hand frame (position, rotation). The object's distance to the table is not counted (it is set down on it)."""
        q, out = q0, []
        env_robot = self.table_gids + ([self.block_gid] if self.block is not None else [])
        env_obj = [self.block_gid] if self.block is not None else []
        wps = S37.place_waypoints(hand, release)
        for i, wp in enumerate(wps):
            r = self.ik_chain([wp], q, iters=S37.IK_ITERS, null=S37.IK_NULL, mass=True, tol=S37.IK_TOL)
            q = np.asarray(r["q_end"])
            for f in ([finger] if i < len(wps) - 1 else [finger, K.FINGER_OPEN_M]):
                m, d = self._scratch(q, f, (wp[0] + wp[1] @ obj_in_hand[0], wp[1] @ obj_in_hand[1]))
                dist = self._distance(m, d, self.robot_gids, env_robot)
                if env_obj:
                    dist = min(dist, self._distance(m, d, self.obj_gids, env_obj))
                out.append(dist)
        return float(min(out))

    def predict(self, c, dest=None, yaw_goal=None):
        """Before Skill A: the PREDICTED handoff state for candidate `c` (the hand at the candidate pose, the object
        where it rests, the fingers closed to the object's width) and the evaluator's checks for the destination.
        Uses the current observation and the candidate only - nothing from any execution."""
        g = self.cand_goal(c)
        pc, Rc = self.cube()
        rel = self.release_pose(g, dest, yaw_goal)
        grasp = self.chain([("grasp", g)])
        qg = self.ik_chain(S37.grasp_waypoints(g), iters=S37.IK_ITERS, null=S37.IK_NULL, mass=True, tol=S37.IK_TOL)["q_end"]
        place = self.chain([("place", g, rel)], q0=np.asarray(qg))
        full = {"converged": bool(grasp["converged"] and place["converged"]), "min_joint_margin_rad": float(min(grasp["min_joint_margin_rad"], place["min_joint_margin_rad"]))}
        in_hand = (g[1].T @ (pc - g[0]), g[1].T @ Rc)
        finger = B.grasp_width(self.obj, c, self.cube_half) / 2
        checks = {"chain": {k: place[k] for k in ("converged", "min_joint_margin_rad")}, "release_pos": rel[0].tolist(), "clearance_m": self.place_clearance(g, rel, in_hand, finger, q0=np.asarray(qg))}
        state = {"source": "predicted", "lever_m": B.lever_m(self.obj, c)}
        local = B.local_check(self.obj, c, grasp, self.grasp_clearance(c), self.cube_half)
        return {"state": state, "checks": checks, "local": local, "plan": full, "min_margin_joint": place["steps"][0]["min_margin_joint"]}

    def actual(self, c):
        """After Skill A (request for Skill B already built): the ACTUAL handoff state and the evaluator's checks."""
        hs = self.handoff_state()
        p, R = self.eef()
        pc, Rc = self.cube()
        in_hand = (R.T @ (pc - p), R.T @ Rc)
        d = self.env.sim.data
        finger = float(np.abs(d.qpos[self.fadr]).mean())
        cl = R @ self.close_hand
        w = np.array([-cl[1], cl[0], 0.0])
        lever = float(abs((pc - p) @ (w / max(np.linalg.norm(w), 1e-12))))
        gp, gR = self.goal_world
        off = R.T @ (pc - p) - gR.T @ (self.cube0 - gp)                 # object in the hand, relative to where the candidate pose would hold it (object as it rested at the request)
        state = {"source": "actual", "lever_m": lever, "pad_contact": hs["pad_contact"], "joint_margin_rad": hs["joint_margin_rad"], "monitor": hs["monitor"], "joint_speed_max_rad_s": hs["joint_speed_max_rad_s"],
                 "object_speed_m_s": hs["object_speed_m_s"], "in_hand_m": float(np.linalg.norm(off)), "state_finite": hs["state_finite"]}
        checks = {"chain": {k: hs["chain"][k] for k in ("converged", "min_joint_margin_rad")}, "release_pos": hs["release_pos"],
                  "clearance_m": self.place_clearance((p, R), self.goal_world_b, in_hand, finger)}
        keep = ("q", "eef_pos", "eef_yaw", "eef_tilt_rad", "object_pos", "object_yaw", "object_in_hand_m", "object_tilt_rad", "finger_m", "grasping", "robot_table_clearance_m", "state_hash")
        return {"state": state, "checks": checks, "terminal": {k: hs[k] for k in keep}, "min_margin_joint": hs["chain"]["steps"][0]["min_margin_joint"], "readiness_f037": S37.readiness(hs)["decision"] if self.obj == "cube" else None}


def initial_state(sim):
    p, R = sim.eef()
    pc, Rc = sim.cube()
    return {"q": sim.env.sim.data.qpos[sim.qadr].tolist(), "eef_pos": p.tolist(), "eef_yaw": _yaw(R), "object_pos": pc.tolist(), "object_yaw": _yaw(Rc)}


def goal_dict(pose):
    return {"pos": pose[0].tolist(), "yaw": _yaw(pose[1]), "approach": pose[1][:, 2].tolist()}


def _reset(sim, scene):
    r0 = sim.reset_task(scene)
    sim.yaw0 = _yaw(sim.cube()[1])
    return r0


def scene_for(t):
    scene = B.sample_scene(t["seed"], t["object"], t.get("block_side"))
    if t.get("destination") is not None:
        scene["destination"] = t["destination"]
    return scene


def task_candidates(sim, t):
    """The scene's candidate set, restricted to the task's supported candidate families (if it names any)."""
    cs = sim.candidates()
    return [c for c in cs if B.cell(c) in t["families"]] if t.get("families") else cs


def blind_score(sim, c, k=None):
    """The evaluator's verdict averaged over the fixed reference destinations (no task destination; no obstacle)."""
    k = B.BLIND_DESTINATIONS if k is None else k
    pc = sim.cube()[0]
    dest0, yaw0, blk = sim.dest, sim.yaw_goal, sim.block
    sim.block, ok = None, []
    for j in range(k):
        dest = K35.sample_destination(900000 + j, pc[:2], zone=bool(j % 2))
        if dest is None:
            continue
        sim.set_destination(dest, sim.yaw0 + dest["yaw"])
        p = sim.predict(c)
        ok.append(B.evaluate(p["state"], p["checks"], sim.obj, cube_half=sim.cube_half)["feasible"])
    sim.set_destination(dest0, yaw0)
    sim.block = blk
    return float(np.mean(ok)) if ok else 0.0


# ---------------------------------------------------------------------------------------------------------- scripted
def _b_record(o):
    keep = ("success", "reason", "failure_class", "stop", "steps", "stages", "grasp_lost", "released", "final_xy_err_m", "final_yaw_err_rad", "final_height_err_m", "upright", "post_release_move_m", "release_xy_err_m")
    return {k: o.get(k) for k in keep}


def scripted_candidate(sim, scene, c, dests=()):
    """Scripted Skill A on candidate `c`, the actual handoff, scripted Skill B to the scene's destination (and to each
    alternative destination, from the same handoff state restored by replay). No policy."""
    r0 = _reset(sim, scene)
    rec = {"id": c["id"], "family": c["family"], "valid": r0["valid"], "reset_hash": r0["state_hash"]}
    if not r0["valid"]:
        return rec
    rec["goal"] = goal_dict(sim.cand_goal(c))
    rec["predicted"] = sim.predict(c)
    if dests:
        rec["predicted_alt"] = []
        for dd in dests:
            if sim.block is not None:
                sim.place_block(dd["block_side"], dd["destination"], sim.yaw0 + dd["destination"]["yaw"])
            rec["predicted_alt"].append(sim.predict(c, dd["destination"], sim.yaw0 + dd["destination"]["yaw"]))
        if sim.block is not None:
            sim.place_block(scene["block_side"])
    sim.begin_cand(c)
    a, _ = sim.run_grasp(W.expert(sim))
    rec["skill_a"] = a
    if not a["stable_grasp"]:
        return rec
    acts, h, gw = list(sim.log), sim.state_hash(), sim.goal_world
    sim.begin_place()
    rec["actual"] = sim.actual(c)
    rec["skill_b"] = _b_record(sim.run_place(X35.expert_b(sim))[0])
    rec["alt"] = []
    for dd in dests:
        x = {"destination": dd["destination"], "block_side": dd.get("block_side"), "restore_identical": sim.restore(acts, h)}
        sim.goal_world = gw                                             # the reset inside restore() puts F028's scene grasp there
        if x["restore_identical"]:
            sim.set_destination(dd["destination"], sim.yaw0 + dd["destination"]["yaw"])
            if dd.get("block_side") is not None:
                sim.place_block(dd["block_side"])
            sim.begin_place()
            x["actual"] = sim.actual(c)
            x["skill_b"] = _b_record(sim.run_place(X35.expert_b(sim))[0])
        rec["alt"].append(x)
    return rec


def alt_destinations(sim, scene, k):
    """Alternative task goals for a scene that differ only in the destination. Without the obstacle: other sampled
    destinations. With it: the positions beside the other sides of the same (fixed) obstacle, same goal yaw; kept if
    inside Skill B's destination area and at least its minimum transport distance from the object. Deterministic."""
    out = []
    if sim.block is None:
        for j in range(k):
            dest = K35.sample_destination(scene["seed"] * 10 + j, scene["cube_xy"], zone=bool(j % 2))
            if dest is not None:
                out.append({"destination": dest, "block_side": None})
        return out
    bxy, pc = np.asarray(sim.block["xy"]), sim.cube()[0]
    for j in range(min(k, 3)):
        side = (scene["block_side"] + 1 + j) % 4
        n = K.rz(sim.yaw_goal + side * np.pi / 2)[:2, 0]
        xy = bxy - n * ((sim.half[0] if side % 2 == 0 else sim.half[1]) + B.BLOCK_GAP_M + B.BLOCK_HALF[0])
        inside = K35.DEST_X[0] - 0.02 <= xy[0] <= K35.DEST_X[1] + 0.02 and K35.DEST_Y[0] - 0.02 <= xy[1] <= K35.DEST_Y[1] + 0.02
        if inside and np.hypot(xy[0] - pc[0], xy[1] - pc[1]) >= K35.MIN_TRANSPORT_M:
            out.append({"destination": {**scene["destination"], "xy": xy.tolist()}, "block_side": side})
    return out


def screen(obj, out, first, n, block=False, dests=0, lazy=False):
    sim, done = SimG(obj, block), X35._append(out)
    with open(out, "a") as f:
        for seed in range(first, first + n):
            if seed in done:
                continue
            scene = B.sample_scene(seed, obj, (seed // 2) % 4 if block else None)
            rec = {"seed": seed, "object": obj, "scene": scene}
            if scene["destination"] is None:
                rec["exclusion"] = "no destination in the zone at least MIN_TRANSPORT_M from the object"
            else:
                r0 = _reset(sim, scene)
                rec.update({"valid": r0["valid"], "block": r0["block"], "reset_hash": r0["state_hash"], "initial": initial_state(sim)})
                if r0["valid"]:
                    alts = alt_destinations(sim, scene, dests)
                    rec["alt_destinations"] = alts
                    cs = sim.candidates()
                    rec["candidates"] = [scripted_candidate(sim, scene, cs[0], alts)]
                    if not (lazy and rec["candidates"][0].get("skill_b", {}).get("success")):     # lazy: the other candidates only where the default does not complete the task
                        rec["candidates"] += [scripted_candidate(sim, scene, c, alts) for c in cs[1:]]
                        if lazy:                                        # label check: the default once more
                            rec["default_repeat_identical"] = scripted_candidate(sim, scene, cs[0]).get("skill_b", {}).get("success") == rec["candidates"][0].get("skill_b", {}).get("success")
            f.write(json.dumps(rec, default=float) + "\n")
            f.flush()
    print("screen", obj, first, n, flush=True)


# ---------------------------------------------------------------------------------------------------------- policy
def _learned(sim, pol, scene, seed, c, trial=0, oracle=True):
    """Learned Skill A to candidate `c`, the actual handoff state, learned Skill B directly from it (whatever the
    evaluator says, so that the evaluator can be scored), and the scripted Skill B from the same state (restored by
    replay): the independent check that the handoff state itself allows the placement."""
    r0 = _reset(sim, scene)
    rec = {"id": c["id"], "family": c["family"], "valid": r0["valid"], "reset_hash": r0["state_hash"]}
    if not r0["valid"]:
        return rec
    rec.update({"goal": goal_dict(sim.cand_goal(c)), "initial": initial_state(sim)})
    sim.begin_cand(c)
    pol.start(seed, "reach_to_grasp")
    pol.calls = c0 = B.TRIAL_SEED_STRIDE * trial                        # action-sampling seed = scene seed x 1000 + stride x trial + inference index (F038's)
    t0 = time.time()
    a, _ = sim.run_grasp(pol)
    a.update({"inferences": pol.calls - c0, "request_violations": C.request_violations(pol.sent, "reach_to_grasp")})
    rec["skill_a"] = a
    rec["terminal_a"] = {**initial_state(sim), "grasping": sim.grasping(), "finger_m": float(np.abs(sim.env.sim.data.qpos[sim.fadr]).mean())}
    if a["stable_grasp"]:
        acts = list(sim.log)
        rec["pending_actions_discarded"] = pol.switch("transport_and_place")
        sim.begin_place()
        rec["actual"] = sim.actual(c)
        c1 = pol.calls
        o, _ = sim.run_place(pol)
        rec["b"] = {**_b_record(o), "inferences": pol.calls - c1, "request_violations": C.request_violations(pol.sent, "transport_and_place")}
        if oracle:
            rec["oracle_restore_identical"] = sim.restore(acts, a["state_hash"])
            if rec["oracle_restore_identical"]:
                sim.begin_place()
                o = X36.oracle(sim)
                rec["oracle"] = {"success": o["success"], "reason": o["reason"], "steps": o["steps"]}
    rec.update({"inference_s": float(np.sum(pol.inference_s)), "wall_s": time.time() - t0})
    act = rec.get("actual", {})
    rec["transition"] = B.transition_record(
        "reach_to_grasp", rec["goal"], rec["initial"], rec["terminal_a"], {"name": sim.obj, "half_extents_m": sim.half.tolist(), "mass_kg": sim.info["mass_kg"]},
        {"candidate": c, "pad_contact": act.get("state", {}).get("pad_contact"), "object_in_hand_m": act.get("terminal", {}).get("object_in_hand_m"), "lever_m": act.get("state", {}).get("lever_m")},
        bool(a["stable_grasp"]), None if a["stable_grasp"] else (f"monitor: {a['stop']}" if a["stop"] else "no stable grasp within the step budget"), a["stop"], "transport_and_place",
        {"destination": sim.dest, "yaw_goal": sim.yaw_goal, "block": sim.block, "release_pos": act.get("checks", {}).get("release_pos")})
    return rec


def _learned_b(sim, pol, scene, seed, c, trial=0):
    """Learned Skill B from the SCRIPTED Skill A handoff on candidate `c` (Skill B on its own, from a physically realized state)."""
    r0 = _reset(sim, scene)
    rec = {"valid": r0["valid"]}
    if not r0["valid"]:
        return rec
    sim.begin_cand(c)
    a, _ = sim.run_grasp(W.expert(sim))
    rec["scripted_a"] = {k: a[k] for k in ("stable_grasp", "stop", "steps", "at_goal", "state_hash")}
    if a["stable_grasp"]:
        pol.start(seed, "transport_and_place")
        pol.calls = c0 = B.TRIAL_SEED_STRIDE * trial
        sim.begin_place()
        rec["actual"] = sim.actual(c)
        acts = list(sim.log)
        o, _ = sim.run_place(pol)
        rec["b"] = {**_b_record(o), "inferences": pol.calls - c0, "request_violations": C.request_violations(pol.sent, "transport_and_place")}
        rec["oracle_restore_identical"] = sim.restore(acts, a["state_hash"])
        if rec["oracle_restore_identical"]:
            sim.begin_place()
            o = X36.oracle(sim)
            rec["oracle"] = {"success": o["success"], "reason": o["reason"], "steps": o["steps"]}
    return rec


def _predictions(sim, scene, cands, blind=True):
    """Reset-time predictions for every candidate (before any skill runs): local check, predicted handoff, evaluator checks."""
    out = {}
    for c in cands:
        p = sim.predict(c)
        p["verdict"] = B.evaluate(p["state"], p["checks"], sim.obj, cube_half=sim.cube_half)
        if blind:
            p["blind"] = blind_score(sim, c) if p["local"]["feasible"] else 0.0
        out[c["id"]] = p
    return out


def _client(model, out):
    import v2_f038_study as P38
    return X37.Client(ROOT / P38.CKPT[model], str(out) + ".server.log")


def atomic(model, tasks, out, first=0, n=None, trial=0):
    """Gate A measurements. Per scene and locally feasible candidate: learned Skill A; learned Skill B from the learned
    handoff and from the scripted handoff; the scripted Skill B from the learned handoff state."""
    tasks, done = json.loads(Path(tasks).read_text())[first:None if n is None else first + n], X35._append(out, "id")
    sims, pol = {}, _client(model, out)
    with open(out, "a") as f:
        for t in tasks:
            if t["id"] in done:
                continue
            key = (t["object"], t.get("block_side") is not None)
            sim = sims[key] if key in sims else sims.setdefault(key, SimG(*key))
            scene = scene_for(t)
            r0 = _reset(sim, scene)
            rec = {"id": t["id"], "seed": t["seed"], "object": t["object"], "model": model, "trial": trial, "valid": r0["valid"], "reset_hash": r0["state_hash"], "block": r0["block"], "destination": scene["destination"]}
            if r0["valid"]:
                cands = task_candidates(sim, t)
                rec["predictions"] = _predictions(sim, scene, cands, blind=False)
                rec["candidates"] = []
                for c in cands:
                    if not rec["predictions"][c["id"]]["local"]["feasible"]:
                        continue
                    x = _learned(sim, pol, scene, t["seed"], c, trial)
                    x["b_from_scripted_handoff"] = _learned_b(sim, pol, scene, t["seed"], c, trial)
                    rec["candidates"].append(x)
            f.write(json.dumps(rec, default=float) + "\n")
            f.flush()
            print(t["id"], [(x["id"], x["skill_a"]["stable_grasp"], x.get("b", {}).get("success")) for x in rec.get("candidates", [])], flush=True)
    pol.close()


def compose(model, tasks, out, first=0, n=None, trial=0):
    """Gates C and D. Per task: predictions for every candidate at reset, the candidate each condition selects
    (v2_f039_bench.select; the scripted labels in the task are passed to the oracle rule only), and the frozen policy
    on every selected candidate (or, in trial 0 only, on all locally feasible ones with "measure": "all")."""
    tasks, done = json.loads(Path(tasks).read_text())[first:None if n is None else first + n], X35._append(out, "id")
    sims, pol = {}, _client(model, out)
    with open(out, "a") as f:
        for t in tasks:
            if t["id"] in done:
                continue
            key = (t["object"], t.get("block_side") is not None)
            sim = sims[key] if key in sims else sims.setdefault(key, SimG(*key))
            scene = scene_for(t)
            r0 = _reset(sim, scene)
            rec = {"id": t["id"], "seed": t["seed"], "object": t["object"], "model": model, "trial": trial, "valid": r0["valid"], "reset_hash": r0["state_hash"], "block": r0["block"], "destination": scene["destination"]}
            if r0["valid"]:
                cands = task_candidates(sim, t)
                t0 = time.time()
                pred = _predictions(sim, scene, cands)
                rec["predictions"], rec["planning_s"] = pred, time.time() - t0
                default = cands[0]["id"]
                local = {i: p["local"] for i, p in pred.items()}
                info = {"plan_margin": {i: (p["plan"]["min_joint_margin_rad"] if p["plan"]["converged"] else -9.0) for i, p in pred.items()}, "verdicts": {i: p["verdict"] for i, p in pred.items()},
                        "blind": {i: p["blind"] for i, p in pred.items()}}
                rec["selection"] = {}
                for rule in B.SELECTORS:
                    if rule == "oracle" and t.get("scripted") is None:
                        continue
                    pick, why = B.select(rule, cands, default, local, labels=t.get("scripted") if rule == "oracle" else None, **info)
                    rec["selection"][rule] = {"candidate": pick, "reason": why}
                run = {s["candidate"] for s in rec["selection"].values()}
                if t.get("measure") == "all" and trial == 0:
                    run |= {i for i in pred if local[i]["feasible"]}
                rec["candidates"] = [_learned(sim, pol, scene, t["seed"], c, trial) for c in cands if c["id"] in run]
            f.write(json.dumps(rec, default=float) + "\n")
            f.flush()
            print(t["id"], {k: v["candidate"] for k, v in rec.get("selection", {}).items()}, [(x["id"], x.get("b", {}).get("success")) for x in rec.get("candidates", [])], flush=True)
    pol.close()


def regress(out):
    """No policy. On F037's frozen E1/E2 scenes the control cube must reproduce F037: the reset state, the two grasp
    goals, the grasp-then-place chain margins recorded in F037's manifest, and F037's face selection (rule "f037" on
    the two face candidates)."""
    sim, res = SimG("cube", None), {"sets": {}, "mismatches": []}
    man = json.loads((ROOT / "docs/v2_f037/manifests.json").read_text())
    for name in ("E1", "E2"):
        n = {"scenes": 0, "reset_identical": 0, "goals_identical": 0, "margins_identical": 0, "selection_identical": 0, "max_goal_diff_m": 0.0, "max_margin_diff_rad": 0.0}
        for e in man[name]["episodes"]:
            scene = B.sample_scene(e["seed"], "cube")
            r0 = _reset(sim, scene)
            cs = [c for c in sim.candidates() if B.cell(c) in ("yaw", "yaw/flip")][:2]
            face = {i: (e["default_face"] if j == 0 else 1 - e["default_face"]) for j, i in enumerate(c["id"] for c in cs)}
            goals = {c["id"]: sim.cand_goal(c) for c in cs}
            pred = {c["id"]: sim.predict(c) for c in cs}
            dg = max(float(np.linalg.norm(goals[i][0] - np.asarray(e["grasp_goals"][str(f)]["pos"]))) for i, f in face.items())
            dm = max(abs(pred[i]["plan"]["min_joint_margin_rad"] - e["plan_margin_rad"][str(f)]) for i, f in face.items())
            pick, _ = B.select("f037", cs, cs[0]["id"], {i: p["local"] for i, p in pred.items()}, plan_margin={i: (p["plan"]["min_joint_margin_rad"] if p["plan"]["converged"] else -9.0) for i, p in pred.items()}, verdicts=None, blind=None)
            want = S37.select_face({str(f): pred[i]["plan"] for i, f in face.items()}, e["default_face"])["face"]
            ok = [r0["state_hash"] == e["reset_hash"], dg < 1e-9, dm < 1e-9, face[pick] == want]
            for k, v in zip(("reset_identical", "goals_identical", "margins_identical", "selection_identical"), ok):
                n[k] += bool(v)
            n["scenes"] += 1
            n["max_goal_diff_m"], n["max_margin_diff_rad"] = max(n["max_goal_diff_m"], dg), max(n["max_margin_diff_rad"], dm)
            if not all(ok):
                res["mismatches"].append({"set": name, "id": e["id"], "checks": [bool(v) for v in ok], "goal_diff_m": dg, "margin_diff_rad": dm, "local": {i: p["local"] for i, p in pred.items()}})
        res["sets"][name] = n
    Path(out).write_text(json.dumps(res, indent=1, default=float) + "\n")
    print(json.dumps(res["sets"], indent=1), len(res["mismatches"]))


if __name__ == "__main__":
    cmd, a = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    kw = {k: int(v) for k, v in (x.split("=") for x in a if "=" in x)}
    flags = [x for x in a if x in ("block", "lazy")]
    a = [x for x in a if "=" not in x and x not in flags]
    if cmd == "screen":
        screen(a[0], a[1], int(a[2]), int(a[3]), "block" in flags, kw.get("dests", 0), "lazy" in flags)
    elif cmd == "regress":
        regress(a[0])
    elif cmd in ("atomic", "compose"):
        {"atomic": atomic, "compose": compose}[cmd](a[0], a[1], a[2], *map(int, a[3:5]), trial=kw.get("trial", 0))
    else:
        sys.exit(__doc__)
