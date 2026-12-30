#!/usr/bin/env python3
"""F036 simulator side (simulator environment's Python): the two-stage task reach-to-grasp -> transport-and-place on
F028's tabletop environment, with the handoff between the skills made explicit.

  python v2_f036_worker.py expert <out.jsonl> <first_seed> <n>               scripted Skill A -> scripted Skill B, both grasp faces (no policy, no rendering)
  python v2_f036_worker.py envelope <out.jsonl> <first_seed> <n>             entry states of F035's Skill B training demonstrations (re-constructed, no policy)
  python v2_f036_worker.py run <model> <episodes.json> <out.jsonl> [first n] conditions A, AH, B (C is read off B's row unless a transition is applied), oracle
  python v2_f036_worker.py conflict <model> <episodes.json> <out.jsonl> [first n]   learned Skill A to both grasp faces, readiness, oracle, learned Skill B

One episode = one F028 scene (object pose, grasp goal, arm start) plus a task goal fixed at reset: destination centre
and absolute object yaw. Skill A runs to F028's stable-grasp predicate (K.STABLE_GRASP_STEPS; the retention lift of
F028's harness is a harness motion and is NOT run). The Skill B request is then built from the state as it is.

Privileged simulator state is used by the harness only (requests, readiness, verdicts). The policy receives images,
the 26-D state, the instruction and the subgoal vector."""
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

_yaw = X35._yaw


class SimC(X35.SimB):
    def __init__(self):
        super().__init__()
        m = self.env.sim.model
        self.arm_base = self.env.sim.data.body_xpos[m.jnt_bodyid[self.robot._ref_joint_indexes[0]]].copy()    # body of arm joint 1 (the shoulder axis)
        self.close_hand = self.R_down.T @ np.array([np.cos(self.closing_angle), np.sin(self.closing_angle), 0.0])   # finger closing axis in the hand frame
        self.robot_gids = [m.geom_name2id(g) for g in self.robot_geoms]
        self.table_gids = [m.geom_name2id(g) for g in self.table_geoms]

    # ------------------------------------------------------------------------------------------------------ task
    def reset_task(self, scene):
        """F028's reset plus the task goal: destination and absolute object yaw, fixed before any skill runs."""
        r0 = self.reset(scene)
        dest = scene["destination"]
        self.rest_z, self.dest, self.yaw_goal = float(self.cube0[2]), dest, _yaw(self.cube()[1]) + dest["yaw"]
        return r0

    def run_grasp(self, controller):
        """Skill A, exactly F028's loop (v2_f028_worker.Sim.run_skill) up to its stable-grasp predicate. No retention lift.
        Returns the local outcome and the executed actions (for exact replay)."""
        stable, stop, grasp_steps, acts = False, None, 0, []
        for t in range(K.MAX_STEPS):
            a, _ = controller(self.observe(images=getattr(controller, "needs_images", False)), t)
            acts.append(np.asarray(a, float))
            self.step(a)
            grasp_steps = grasp_steps + 1 if (a[6] > 0 and self.grasping()) else 0
            stop = self.monitor(grasp_steps > 0)
            if stop:
                break
            if grasp_steps >= K.STABLE_GRASP_STEPS:
                stable = True
                break
        pos_err, rot_err = K.goal_errors(self.observe()["goal"])
        return {"steps": t + 1, "stop": stop, "stable_grasp": stable, "pos_err_m": pos_err, "rot_err_rad": rot_err,
                "at_goal": bool(pos_err <= K.GOAL_POS_TOL_M and rot_err <= K.GOAL_ROT_TOL_RAD), "state_hash": self.state_hash()}, acts

    def begin_place(self):
        """The Skill B request from the current state: F035's construction (v2_f035_worker.SimB.reset_b), with the yaw
        change taken from the task's absolute yaw goal and the object's current yaw."""
        p, R = self.eef()
        pc, Rc = self.cube()
        bp, dest = self.base_pose(), self.dest
        D = K.rz(self.yaw_goal - _yaw(Rc))
        centre = np.array([dest["xy"][0], dest["xy"][1], self.rest_z])
        gp, gR = centre + D @ (p - pc), D @ R
        gpb, gRb = K.to_base(gp, gR, bp)
        self.subgoal = K.make_subgoal("place", ee_pos=gpb, ee_R=gRb, obj_pos=K.to_base(pc, np.eye(3), bp)[0], region=np.append(K.to_base(centre, np.eye(3), bp)[0], dest["radius_m"]), object_ref="cube")
        self.goal_world_b, self.finger0 = (gp, gR), float(np.abs(self.env.sim.data.qpos[self.fadr]).mean())
        self.request = K35.SkillRequest("transport_and_place", "cube", self.subgoal, {"radius_m": dest["radius_m"], "yaw_tol_rad": K35.PLACE_YAW_TOL_RAD, "max_steps": K35.MAX_STEPS_B})
        return self.request

    def hold(self, steps):
        """The zero-motion hold of F035's grasp-state construction (tracker, zero error, gripper closed)."""
        for _ in range(steps):
            self.step(K.track_action(np.zeros(3), np.zeros(3), 1.0))

    def ik_release(self, iters=400, max_step=(0.01, 0.05), damp=1e-4):
        """Geometric check of the next goal from the current state: damped-least-squares inverse kinematics of the arm
        from its current joints to the release pose, on a scratch copy of the simulator data (nothing is stepped).
        Joint limits are not enforced; the smallest joint margin along the way is the result."""
        import mujoco
        m = self.env.sim.model._model
        d = mujoco.MjData(m)
        d.qpos[:] = self.env.sim.data._data.qpos
        gp, gR = self.goal_world_b
        jp, jr, low, who, ok = np.zeros((3, m.nv)), np.zeros((3, m.nv)), np.inf, None, False
        for _ in range(iters):
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            q = d.qpos[self.qadr]
            mar = np.minimum(q - self.jrange[:, 0], self.jrange[:, 1] - q)
            if mar.min() < low:
                low, who = float(mar.min()), int(np.argmin(mar)) + 1
            e_p, e_r = gp - d.site_xpos[self.site], K.mat_to_rotvec(gR @ d.site_xmat[self.site].reshape(3, 3).T)
            if np.linalg.norm(e_p) < 1e-4 and np.linalg.norm(e_r) < 1e-3:
                ok = True
                break
            e_p, e_r = e_p * min(1.0, max_step[0] / max(np.linalg.norm(e_p), 1e-12)), e_r * min(1.0, max_step[1] / max(np.linalg.norm(e_r), 1e-12))
            mujoco.mj_jacSite(m, d, jp, jr, self.site)
            J = np.vstack([jp[:, self.vadr], jr[:, self.vadr]])
            d.qpos[self.qadr] += J.T @ np.linalg.solve(J @ J.T + damp * np.eye(6), np.concatenate([e_p, e_r]))
        return {"converged": ok, "q_release": d.qpos[self.qadr].tolist(), "min_joint_margin_rad": low, "min_margin_joint": who}

    # ------------------------------------------------------------------------------------------------------ handoff state
    def handoff_state(self):
        """Harness measurements of the state between the skills (never a policy input)."""
        import mujoco
        env, d, m = self.env, self.env.sim.data, self.env.sim.model
        q, qv = d.qpos[self.qadr].copy(), d.qvel[self.vadr].copy()
        mar = np.minimum(q - self.jrange[:, 0], self.jrange[:, 1] - q)
        p, R = self.eef()
        pc, Rc = self.cube()
        c = Rc.T @ R @ self.close_hand                                 # closing axis in the object frame
        fromto = np.zeros(6)
        clear = min(mujoco.mj_geomDistance(m._model, d._data, a, b, 0.2, fromto) for a in self.robot_gids for b in self.table_gids)
        cv = d.get_joint_qvel(self.cube_joint)
        return {"q": q.tolist(), "joint_margin_rad": mar.tolist(), "joint_speed_max_rad_s": float(np.abs(qv).max()), "eef_pos": p.tolist(), "eef_yaw": _yaw(R),
                "eef_tilt_rad": float(np.arccos(np.clip(-R[2, 2], -1, 1))), "object_pos": pc.tolist(), "object_yaw": _yaw(Rc), "object_in_hand_m": (R.T @ (pc - p)).tolist(),
                "closing_axis_to_face_rad": float((np.arctan2(c[1], c[0]) + np.pi / 4) % (np.pi / 2) - np.pi / 4), "object_tilt_rad": float(np.arccos(np.clip(Rc[2, 2], -1, 1))),
                "object_clearance_m": float(pc[2] - self.rest_z), "object_speed_m_s": float(np.linalg.norm(cv[:3])), "object_yaw_drift_rad": float((_yaw(Rc) - (self.yaw_goal - self.dest["yaw"]) + np.pi) % (2 * np.pi) - np.pi),
                "pad_contact": [bool(env.check_contact(pad, env.cube.contact_geoms)) for pad in self.pads], "grasping": self.grasping(),
                "finger_m": float(np.abs(d.qpos[self.fadr]).mean()), "finger_speed_m_s": float(np.abs(d.qvel[np.array(self.robot._ref_gripper_joint_vel_indexes["right"])]).max()),
                "robot_table_clearance_m": float(clear), "monitor": self.monitor(True), "arm_base_xy": self.arm_base[:2].tolist(), "joint_range": self.jrange.tolist(),
                "release_pos": self.goal_world_b[0].tolist() if getattr(self, "goal_world_b", None) is not None else None,
                "release_yaw": _yaw(self.goal_world_b[1]) if getattr(self, "goal_world_b", None) is not None else None, "state_hash": self.state_hash(), "ik": self.ik_release(),
                "state_finite": bool(np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all())}


def replay(acts):
    def ctl(obs, t):
        return acts[t], "replay"
    return ctl


def traced(sim, ctl, log):
    """The controller, with the arm joint positions logged before every action (oracle diagnostics only)."""
    def f(obs, t):
        a, lab = ctl(obs, t)
        log.append((sim.env.sim.data.qpos[sim.qadr].copy(), lab))
        return a, lab
    return f


def oracle(sim):
    """Skill B feasibility from the exact current state: the frozen scripted Skill B expert (request already built)."""
    log = []
    o, _ = sim.run_place(traced(sim, X35.expert_b(sim), log))
    q = np.stack([x[0] for x in log])
    rel = next((x[0] for x in log if x[1] == "release"), None)
    return {"success": o["success"], "reason": o["reason"], "steps": o["steps"], "q_min": q.min(0).tolist(), "q_max": q.max(0).tolist(), "q_release": None if rel is None else rel.tolist()}


class Composed(X35.Client):
    """F035's client for one server across both skills. A request is the triple (skill id, instruction, subgoal
    vector); it is checked for consistency before every inference and logged. The server is stateless (one observation,
    policy.reset() per request), so the only state carried across steps is the client's queue of not-yet-executed
    actions of the current chunk; `switch` discards it."""

    def __init__(self, ckpt, log):
        super().__init__(ckpt, log, task=K.INSTRUCTION)
        self.skill_id, self.sent = "reach_to_grasp", []

    def start(self, seed, skill_id):
        self.begin(seed)
        self.skill_id, self.task, self.sent = skill_id, C.INSTRUCTIONS[skill_id], []

    def switch(self, skill_id):
        """Atomic change of the request at a skill boundary: skill id and instruction here, the subgoal by the harness
        in the same call sequence before the next observation; pending actions of the previous skill are discarded."""
        dropped = len(self.queue)
        self.interrupt()
        self.skill_id, self.task, self.sent = skill_id, C.INSTRUCTIONS[skill_id], []
        return dropped

    def __call__(self, obs, t):
        if not self.queue:
            C.validate_request(self.skill_id, self.task, obs["goal"])
            self.sent.append([self.skill_id, self.task, K.SKILLS[int(np.argmax(obs["goal"][16:]))], [int(obs["goal"][i]) for i in (0, 7, 11)]])
        return super().__call__(obs, t)


# ---------------------------------------------------------------------------------------------------------- expert passes
def _scene(seed, face=None):
    scene = K35.sample_scene(seed, zone=bool(seed % 2))               # odd seeds: destination inside F035's held-out zone
    scene["carry"] = None
    if face is not None:
        scene["grasp"]["face"] = int(face)
    return scene


def _expert_task(sim, scene):
    """Scripted Skill A, handoff state, scripted Skill B. No policy."""
    if scene["destination"] is None:
        return {"valid": False, "exclusion": "no destination in the zone at least MIN_TRANSPORT_M from the object"}
    r0 = sim.reset_task(scene)
    rec = {"valid": r0["valid"], "reset_hash": r0["state_hash"]}
    if not r0["valid"]:
        return rec
    a, _ = sim.run_grasp(W.expert(sim))
    rec["skill_a"] = a
    if a["stable_grasp"]:
        sim.begin_place()
        rec["handoff"] = sim.handoff_state()
        rec["skill_b"] = oracle(sim)
    return rec


def run_expert(out, first, n):
    sim, done = SimC(), X35._append(out)
    with open(out, "a") as f:
        for seed in range(first, first + n):
            if seed in done:
                continue
            face = K35.sample_scene(seed)["grasp"]["face"]
            rec = {"seed": seed, "face": face, "scene": _scene(seed), "sampled": _expert_task(sim, _scene(seed)), "other_face": _expert_task(sim, _scene(seed, 1 - face))}
            f.write(json.dumps(rec, default=float) + "\n")
            f.flush()
    print("expert", first, n, flush=True)


def envelope(out, first, n):
    """Entry states of F035's Skill B demonstrations, re-constructed with F035's own code (deterministic)."""
    sim, done = SimC(), X35._append(out)
    with open(out, "a") as f:
        for seed in range(first, first + n):
            if seed in done:
                continue
            r0 = sim.reset_b(K35.sample_scene(seed))
            rec = {"seed": seed, "valid": r0["valid"], "state_hash": r0.get("state_hash")}
            if r0["valid"]:
                rec["handoff"] = sim.handoff_state()
            f.write(json.dumps(rec, default=float) + "\n")
            f.flush()
    print("envelope", first, n, flush=True)


# ---------------------------------------------------------------------------------------------------------- composition
def _place(sim, pol):
    """Learned Skill B on the current request; inference counts and times are those of this skill only."""
    t0, c0, n0 = time.time(), pol.calls, len(pol.inference_s)
    o, _ = sim.run_place(pol)
    o.update({"inferences": pol.calls - c0, "inference_s": float(np.sum(pol.inference_s[n0:])), "wall_s": time.time() - t0, "requests": list(pol.sent)})
    return o


def _learned_a(sim, pol, scene, seed):
    """Learned Skill A from the reset state. Returns (reset record, local outcome, executed actions)."""
    r0 = sim.reset_task(scene)
    pol.start(seed, "reach_to_grasp")
    t0 = time.time()
    a, acts = sim.run_grasp(pol)
    a.update({"inferences": pol.calls, "inference_s": float(np.sum(pol.inference_s)), "wall_s": time.time() - t0, "requests": list(pol.sent)})
    return r0, a, acts


def _restore(sim, scene, acts, want):
    """The learned Skill A terminal state again, by replaying its executed actions from the same reset."""
    sim.reset_task(scene)
    a, _ = sim.run_grasp(replay(acts))
    return a["state_hash"] == want


def _handoff(sim, pol, scene, acts, a, rec):
    """From a learned stable grasp (current state): readiness, direct Skill B (condition B), the oracle from the same
    state, and - only if the readiness check asks for the hold - the readiness-aware branch (condition C)."""
    dropped = pol.switch("transport_and_place")
    sim.begin_place()
    hs = sim.handoff_state()
    ready = C.readiness(hs, sim.dest)
    rec.update({"handoff": hs, "readiness": ready, "pending_actions_discarded": dropped})
    rec["b"] = _place(sim, pol)
    calls_a = a["inferences"]
    rec["oracle_restore_identical"] = _restore(sim, scene, acts, a["state_hash"])
    if rec["oracle_restore_identical"]:
        sim.begin_place()
        rec["oracle"] = oracle(sim)
    if ready["decision"] == "hold":
        c = {"restore_identical": _restore(sim, scene, acts, a["state_hash"])}
        if c["restore_identical"]:
            sim.begin_place()
            sim.hold(C.HOLD_STEPS)
            pol.switch("transport_and_place")
            sim.begin_place()
            c["handoff_after_hold"] = sim.handoff_state()
            c["readiness_after_hold"] = C.readiness(c["handoff_after_hold"], sim.dest, allow_hold=False)
            if c["readiness_after_hold"]["decision"] == "ready":
                pol.calls = calls_a                                      # the action-sampling seeds continue after Skill A's, as in the direct branch
                c["skill_b"] = _place(sim, pol)
        rec["c_transition"] = c


def run(model, episodes, out, first=0, n=None):
    """Per scene: A (expert Skill A -> learned Skill B), AH (the same after F035's 5-step hold), B (learned -> learned),
    readiness at the learned handoff, the oracle from the learned handoff state, C's branch where it differs from B."""
    eps, done = json.loads(Path(episodes).read_text())[first:None if n is None else first + n], X35._append(out, "id")
    sim = SimC()
    pol = Composed(ROOT / C.CKPT[model], str(out) + ".server.log")
    with open(out, "a") as f:
        for e in eps:
            if e["id"] in done:
                continue
            scene, rec = _scene(e["seed"]), {"id": e["id"], "seed": e["seed"], "model": model}
            for cond, hold in (("a", 0), ("ah", C.HOLD_STEPS)):          # expert handoff
                r0 = sim.reset_task(scene)
                ea, _ = sim.run_grasp(W.expert(sim))
                x = {"restore_identical": bool(r0["state_hash"] == e["reset_hash"] and ea["state_hash"] == e["expert_handoff_hash"]), "hold_steps": hold}
                if x["restore_identical"]:
                    sim.hold(hold)
                    pol.start(e["seed"], "transport_and_place")
                    sim.begin_place()
                    x["handoff"] = sim.handoff_state()
                    x["readiness"] = C.readiness(x["handoff"], sim.dest)
                    x["skill_b"] = _place(sim, pol)
                rec[cond] = x
            r0, a, acts = _learned_a(sim, pol, scene, e["seed"])
            rec.update({"reset_identical": bool(r0["state_hash"] == e["reset_hash"]), "skill_a": a})
            if rec["reset_identical"] and a["stable_grasp"]:
                _handoff(sim, pol, scene, acts, a, rec)
            f.write(json.dumps(rec, default=float) + "\n")
            f.flush()
            print(e["id"], a["stable_grasp"], rec.get("b", {}).get("success"), rec.get("readiness", {}).get("decision"), flush=True)
    pol.close()


def conflict(model, episodes, out, first=0, n=None):
    """Predefined conflict subset: the same scene and task goal with each of the two grasp faces as Skill A's goal."""
    eps, done = json.loads(Path(episodes).read_text())[first:None if n is None else first + n], X35._append(out, "id")
    sim = SimC()
    pol = Composed(ROOT / C.CKPT[model], str(out) + ".server.log")
    with open(out, "a") as f:
        for e in eps:
            if e["id"] in done:
                continue
            scene, rec = _scene(e["seed"], e["face"]), {"id": e["id"], "seed": e["seed"], "face": e["face"], "expert_feasible": e["expert_feasible"], "model": model}
            r0, a, acts = _learned_a(sim, pol, scene, e["seed"])
            rec.update({"reset_identical": bool(r0["state_hash"] == e["reset_hash"]), "skill_a": a})
            if rec["reset_identical"] and a["stable_grasp"]:
                _handoff(sim, pol, scene, acts, a, rec)
            f.write(json.dumps(rec, default=float) + "\n")
            f.flush()
            print(e["id"], a["stable_grasp"], rec.get("b", {}).get("success"), rec.get("readiness", {}).get("decision"), flush=True)
    pol.close()


if __name__ == "__main__":
    cmd, a = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    if cmd == "expert":
        run_expert(a[0], int(a[1]), int(a[2]))
    elif cmd == "envelope":
        envelope(a[0], int(a[1]), int(a[2]))
    elif cmd == "run":
        run(a[0], a[1], a[2], *map(int, a[3:5]))
    elif cmd == "conflict":
        conflict(a[0], a[1], a[2], *map(int, a[3:5]))
    else:
        sys.exit(__doc__)
