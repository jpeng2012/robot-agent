#!/usr/bin/env python3
"""F037 simulator side (simulator environment's Python): downstream-aware choice of Skill A's grasp goal and recovery by
re-grasp, on F036's two-stage task (reach-to-grasp -> transport-and-place, F028's tabletop environment).

  python v2_f037_worker.py screen <out.jsonl> <first_seed> <n>               scripted expert, both grasp faces, geometric checks, scripted recovery (no policy)
  python v2_f037_worker.py run <model> <episodes.json> <out.jsonl> [first n] every condition of one scene set, one frozen F035 model

Candidate grasp goals of a scene: F028's grasp for the seed on each of the two cube face pairs (the scene's sampled
face is the predefined default). Nothing else differs between candidates.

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
import v2_f036_worker as X36  # noqa: E402
import v2_f037_select as S  # noqa: E402

_yaw = X35._yaw


class SimD(X36.SimC):
    """F036's simulator with every stepped action logged (exact restoration of any intermediate state by replay), the
    geometric chain check, and re-targeting of Skill A at the object's current pose."""

    def __init__(self):
        super().__init__()
        self.q_ref = np.asarray(self.robot.part_controllers["right"].initial_joint, float).copy()      # the controller's null-space reference posture

    def reset_task(self, scene):
        r0 = super().reset_task(scene)
        self.log, self.scene = [], scene
        return r0

    def step(self, a):
        if getattr(self, "log", None) is not None:
            self.log.append(np.asarray(a, float).copy())
        super().step(a)

    def restore(self, acts, want):
        """The state after the stepped actions `acts` of an episode of this scene, by replay from the same reset; True if its hash is `want`."""
        acts = [a.copy() for a in acts]
        self.reset_task(self.scene)
        for a in acts:
            self.step(a)
        return self.state_hash() == want

    # ------------------------------------------------------------------------------------------------------ goals
    def grasp_goal(self, face):
        """F028's grasp pose for the scene's grasp parameters on `face`, at the object's CURRENT pose (world frame)."""
        pc, Rc = self.cube()
        return K.grasp_pose(pc, _yaw(Rc), {**self.scene["grasp"], "face": int(face)}, self.R_down, self.closing_angle)

    def begin_grasp(self, face):
        """The Skill A request for `face` from the current state (the object where it now rests)."""
        gp, gR = self.grasp_goal(face)
        gpb, gRb = K.to_base(gp, gR, self.base_pose())
        self.cube0 = self.cube()[0]                                    # the monitor's 'object disturbed before the grasp' refers to this pose
        self.subgoal = K.make_subgoal("reach_to_grasp", ee_pos=gpb, ee_R=gRb, object_ref="cube")
        self.goal_world = (gp, gR)

    def set_destination(self, dest, yaw_goal):
        self.dest, self.yaw_goal = dest, float(yaw_goal)

    def release_pose(self, hand=None, dest=None, yaw_goal=None):
        """Hand pose that puts the object at a destination with an absolute yaw, for the object held as it is now
        (`hand` None) or as it would be held at the hand pose `hand` with the object where it now rests."""
        p, R = self.eef() if hand is None else hand
        pc, Rc = self.cube()
        dest, yaw_goal = dest or self.dest, self.yaw_goal if yaw_goal is None else yaw_goal
        D = K.rz(yaw_goal - _yaw(Rc))
        return np.array([dest["xy"][0], dest["xy"][1], self.rest_z]) + D @ (p - pc), D @ R

    # ------------------------------------------------------------------------------------------------------ geometric check
    def ik_chain(self, waypoints, q0=None, iters=400, max_step=(0.01, 0.05), damp=1e-4, null=None, mass=False, tol=(1e-4, 1e-3)):
        """F036's damped-least-squares inverse kinematics (v2_f036_worker.SimC.ik_release) through a list of hand poses,
        on a scratch copy of the simulator data. Joint limits are not enforced; returns the smallest joint margin
        met on the way, the joint it belongs to, and the final joints. With `mass` and `null` the redundant arm is
        resolved as the robot's operational-space controller resolves it (inertia-weighted pseudo-inverse, null-space
        pull to the controller's reference posture), which is what makes the predicted joints match the executed ones."""
        import mujoco
        m = self.env.sim.model._model
        d = mujoco.MjData(m)
        d.qpos[:] = self.env.sim.data._data.qpos
        if q0 is not None:
            d.qpos[self.qadr] = q0
        jp, jr, low, who, ok, M = np.zeros((3, m.nv)), np.zeros((3, m.nv)), np.inf, None, True, np.zeros((m.nv, m.nv))
        for gp, gR in waypoints:
            conv = False
            for _ in range(iters):
                mujoco.mj_kinematics(m, d)
                mujoco.mj_comPos(m, d)
                q = d.qpos[self.qadr]
                mar = np.minimum(q - self.jrange[:, 0], self.jrange[:, 1] - q)
                if mar.min() < low:
                    low, who = float(mar.min()), int(np.argmin(mar)) + 1
                e_p, e_r = gp - d.site_xpos[self.site], K.mat_to_rotvec(gR @ d.site_xmat[self.site].reshape(3, 3).T)
                conv = bool(np.linalg.norm(e_p) < tol[0] and np.linalg.norm(e_r) < tol[1])
                if conv and not null:
                    break                                               # with a null-space term every waypoint gets all iterations (the posture settles)
                e_p, e_r = e_p * min(1.0, max_step[0] / max(np.linalg.norm(e_p), 1e-12)), e_r * min(1.0, max_step[1] / max(np.linalg.norm(e_r), 1e-12))
                mujoco.mj_jacSite(m, d, jp, jr, self.site)
                J = np.vstack([jp[:, self.vadr], jr[:, self.vadr]])
                if mass:                                                # the operational-space controller's (inertia-weighted) pseudo-inverse
                    mujoco.mj_crb(m, d)
                    mujoco.mj_fullM(m, M, d.qM)
                    Mi = np.linalg.inv(M[np.ix_(self.vadr, self.vadr)])
                    Jp = Mi @ J.T @ np.linalg.inv(J @ Mi @ J.T + damp * np.eye(6))
                else:
                    Jp = J.T @ np.linalg.inv(J @ J.T + damp * np.eye(6))
                dq = Jp @ np.concatenate([e_p, e_r])
                if null:                                                # redundancy resolved toward the controller's reference posture
                    dq += (np.eye(len(self.qadr)) - Jp @ J) @ (null * (self.q_ref - d.qpos[self.qadr]))
                d.qpos[self.qadr] += dq
            ok &= conv
        return {"converged": bool(ok), "q_end": d.qpos[self.qadr].tolist(), "min_joint_margin_rad": low, "min_margin_joint": who}

    def chain(self, steps, q0=None):
        """Geometric check of a sequence of skill goals from the current joints (or q0). steps: [("grasp", hand pose) |
        ("place", hand pose at the start, release pose)]. Each skill is represented by the waypoints its request
        implies (S.grasp_waypoints, S.place_waypoints). Returns per-skill and overall smallest joint margins."""
        out, q = [], q0
        for s in steps:
            wp = S.grasp_waypoints(s[1]) if s[0] == "grasp" else S.place_waypoints(s[1], s[2])
            r = self.ik_chain(wp, q, iters=S.IK_ITERS, null=S.IK_NULL, mass=True, tol=S.IK_TOL)
            out.append({"skill": s[0], "converged": r["converged"], "min_joint_margin_rad": r["min_joint_margin_rad"], "min_margin_joint": r["min_margin_joint"]})
            q = np.asarray(r["q_end"])
        return {"steps": out, "converged": bool(all(o["converged"] for o in out)), "min_joint_margin_rad": float(min(o["min_joint_margin_rad"] for o in out))}

    def plan_face(self, face, dest=None, yaw_goal=None):
        """Before any grasp: the chain check for grasping on `face` and then placing at the destination."""
        g = self.grasp_goal(face)
        return self.chain([("grasp", g), ("place", g, self.release_pose(g, dest, yaw_goal))])

    def handoff_state(self):
        hs = super().handoff_state()
        hs["chain"] = self.chain([("place", self.eef(), self.goal_world_b)])
        return hs


def slow(ctl, scale=0.5):
    """An alternate valid setting of a scripted controller: the same law with the arm command scaled down."""
    def f(obs, t):
        a, lab = ctl(obs, t)
        a = a.copy()
        a[:6] *= scale
        return a, lab
    return f


# ---------------------------------------------------------------------------------------------------------- screening
def _expert_face(sim, scene, face, alt_setting=False):
    """Scripted Skill A on `face`, the handoff state, scripted Skill B. No policy."""
    r0 = sim.reset_task(scene)
    rec = {"valid": r0["valid"], "reset_hash": r0["state_hash"], "face": int(face)}
    if not r0["valid"]:
        return rec
    rec["plan"] = sim.plan_face(face)
    g = sim.grasp_goal(face)
    rec["grasp_goal"] = {"pos": g[0].tolist(), "yaw": _yaw(g[1])}
    sim.begin_grasp(face)
    a, _ = sim.run_grasp(W.expert(sim))
    rec["skill_a"] = a
    if a["stable_grasp"]:
        acts, h = list(sim.log), sim.state_hash()
        sim.begin_place()
        rec["handoff"] = sim.handoff_state()
        rec["skill_b"] = X36.oracle(sim)
        if alt_setting:                                                 # the same check with the alternate controller setting, from the same state
            rec["alt_restore_identical"] = sim.restore(acts, h)
            sim.begin_place()
            o, _ = sim.run_place(slow(X35.expert_b(sim)))
            rec["skill_b_alt_setting"] = {"success": o["success"], "reason": o["reason"], "steps": o["steps"]}
    return rec


def _stage_options(sim):
    """Candidate corrective transitions from the current (held) state, each with the chain check of: place at a
    staging point without turning the object -> grasp on a candidate face there -> place at the final destination."""
    pc, Rc = sim.cube()
    hand, opts = sim.eef(), []
    D = K.rz(sim.yaw_goal - _yaw(Rc))
    for xy in S.staging_points(pc[:2], sim.dest["xy"]):
        st = {"xy": xy, "yaw": 0.0, "radius_m": K35.REGION_RADIUS_M}
        rel = sim.release_pose(hand, st, _yaw(Rc))
        shift = np.array([xy[0] - pc[0], xy[1] - pc[1], sim.rest_z - pc[2]])
        for face in (0, 1):
            gp, gR = sim.grasp_goal(face)
            g2 = (gp + shift, gR)                                      # the object keeps its orientation at the staging point
            rel2 = (np.array([sim.dest["xy"][0], sim.dest["xy"][1], sim.rest_z]) + D @ (g2[0] - (pc + shift)), D @ g2[1])
            c = sim.chain([("place", hand, rel), ("grasp", g2), ("place", g2, rel2)])
            opts.append({"staging": st, "face": face, "chain_min_joint_margin_rad": c["min_joint_margin_rad"], "converged": c["converged"]})
    return opts


def recover(sim, ctl_a, ctl_b, final, on_switch=lambda skill: None, readiness=None):
    """The corrective transition from a held object (current state): Skill B to a staging point, Skill A on
    the chosen face, then (readiness permitting) Skill B to the final destination. Controllers are given; nothing is
    restored or repositioned in between. Returns the record of every stage that ran."""
    dest, yaw_goal = final
    opts = _stage_options(sim)
    pick = S.choose_staging(opts)
    rec = {"options": opts, "staging": pick}
    if pick is None:
        rec["ended"] = "transition_not_feasible"
        return rec
    yaw_now = _yaw(sim.cube()[1])
    sim.set_destination(pick["staging"], yaw_now)
    on_switch("transport_and_place")
    sim.begin_place()
    rec["stage"], _ = sim.run_place(ctl_b)
    rec["stage"].pop("final_state", None)
    sim.set_destination(dest, yaw_goal)
    if not rec["stage"]["success"]:
        rec["ended"] = "staging_failed"
        return rec
    on_switch("reach_to_grasp")
    sim.begin_grasp(pick["face"])
    rec["regrasp"], _ = sim.run_grasp(ctl_a)
    if not rec["regrasp"]["stable_grasp"]:
        rec["ended"] = "regrasp_failed"
        return rec
    rec["_acts"], rec["regrasp_hash"] = list(sim.log), sim.state_hash()
    on_switch("transport_and_place")
    sim.begin_place()
    rec["handoff"] = sim.handoff_state()
    if readiness is not None:
        rec["readiness"] = readiness(rec["handoff"])
        if rec["readiness"]["decision"] != "ready":
            rec["ended"] = "not_ready_after_regrasp"
            return rec
    rec["final"], _ = sim.run_place(ctl_b)
    rec["final"].pop("final_state", None)
    rec["ended"] = "complete" if rec["final"]["success"] else "final_placement_failed"
    return rec


def _expert_recovery(sim, scene, face):
    """Scripted reference for the transition: scripted Skill A on `face`, then the corrective sequence with scripted skills."""
    r0 = sim.reset_task(scene)
    final = (sim.dest, sim.yaw_goal)
    sim.begin_grasp(face)
    a, _ = sim.run_grasp(W.expert(sim))
    if not (r0["valid"] and a["stable_grasp"]):
        return {"ended": "no_grasp"}
    rec = recover(sim, W.expert(sim), X35.expert_b(sim), final)
    rec.pop("_acts", None)
    return rec


def screen(out, first, n):
    sim, done = SimD(), X35._append(out)
    with open(out, "a") as f:
        for seed in range(first, first + n):
            if seed in done:
                continue
            scene = X36._scene(seed)
            rec = {"seed": seed, "default_face": scene["grasp"]["face"], "scene": scene}
            if scene["destination"] is None:
                rec["exclusion"] = "no destination in the zone at least MIN_TRANSPORT_M from the object"
            else:
                rec["faces"] = {str(face): _expert_face(sim, scene, face) for face in (0, 1)}
                ok = {k: bool(v.get("valid") and v["skill_a"]["stable_grasp"]) for k, v in rec["faces"].items()}
                fe = {k: bool(ok[k] and rec["faces"][k]["skill_b"]["success"]) for k in ok}
                if all(ok.values()) and fe["0"] != fe["1"]:               # a conflict candidate: label checks and the scripted recovery reference
                    rec["faces_alt_setting"] = {str(face): {k: v for k, v in _expert_face(sim, scene, face, alt_setting=True).items() if k in ("alt_restore_identical", "skill_b_alt_setting")} for face in (0, 1)}
                    rec["repeat_identical"] = all(_expert_face(sim, scene, face)["skill_b"]["success"] == fe[str(face)] for face in (0, 1))
                    bad = next(int(k) for k in fe if not fe[k])
                    rec["expert_recovery_from_infeasible_face"] = _expert_recovery(sim, scene, bad)
            f.write(json.dumps(rec, default=float) + "\n")
            f.flush()
    print("screen", first, n, flush=True)


# ---------------------------------------------------------------------------------------------------------- policy runs
class Client(X36.Composed):
    """F036's client, keeping the requests of every skill invocation of an episode (the log is otherwise cleared at each switch)."""
    history = []

    def start(self, seed, skill_id):
        super().start(seed, skill_id)
        self.history = []

    def switch(self, skill_id):
        if self.sent:
            self.history.append([self.skill_id, list(self.sent)])
        return super().switch(skill_id)

    def archive(self):
        return self.history + ([[self.skill_id, list(self.sent)]] if self.sent else [])


def _place(sim, pol):
    o = X36._place(sim, pol)
    o.pop("final_state", None)
    return o


def _episode(sim, pol, scene, seed, face, ready):
    """Learned Skill A on `face`, the handoff state and readiness decision, learned Skill B directly from that state
    (run whatever the decision, so that the decision can be scored), and the scripted oracle from the same state."""
    r0 = sim.reset_task(scene)
    rec = {"face": int(face), "reset_hash": r0["state_hash"]}
    sim.begin_grasp(face)
    pol.start(seed, "reach_to_grasp")
    t0 = time.time()
    a, _ = sim.run_grasp(pol)
    a.update({"inferences": pol.calls, "inference_s": float(np.sum(pol.inference_s)), "wall_s": time.time() - t0, "requests": list(pol.sent)})
    rec["skill_a"] = a
    if not a["stable_grasp"]:
        return rec
    rec["_acts"] = list(sim.log)
    rec["pending_actions_discarded"] = pol.switch("transport_and_place")
    sim.begin_place()
    rec["handoff"] = sim.handoff_state()
    rec["readiness"] = ready(rec["handoff"])
    rec["calls_after_a"] = pol.calls
    rec["b"] = _place(sim, pol)
    rec["oracle_restore_identical"] = sim.restore(rec["_acts"], a["state_hash"])
    if rec["oracle_restore_identical"]:
        sim.begin_place()
        rec["oracle"] = X36.oracle(sim)
    return rec


def run(model, episodes, out, first=0, n=None):
    """Per scene: the default-face episode (conditions A and direct composition), the selection decision made at reset,
    the other-face episode where the protocol asks for it (condition B and the measurement of both candidates), and
    the corrective transition from the default-face handoff when it is not ready (condition C)."""
    eps, done = json.loads(Path(episodes).read_text())[first:None if n is None else first + n], X35._append(out, "id")
    sim, env = SimD(), S.envelope()
    pol = Client(ROOT / S.CKPT[model], str(out) + ".server.log")
    ready = lambda hs: S.readiness(hs, env=env)                         # noqa: E731

    def on_switch(skill):
        pol.switch(skill)

    with open(out, "a") as f:
        for e in eps:
            if e["id"] in done:
                continue
            scene, d = X36._scene(e["seed"]), e["default_face"]
            r0 = sim.reset_task(scene)
            rec = {"id": e["id"], "seed": e["seed"], "model": model, "default_face": d, "reset_identical": bool(r0["state_hash"] == e["reset_hash"])}
            if rec["reset_identical"]:
                plans = {str(face): sim.plan_face(face) for face in (0, 1)}
                rec["selection"] = {"plans": plans, **S.select_face(plans, d)}
                rec["default"] = _episode(sim, pol, scene, e["seed"], d, ready)
                if e["both_faces"] or rec["selection"]["face"] != d:
                    rec["other"] = _episode(sim, pol, scene, e["seed"], 1 - d, ready)
                x = rec["default"]
                if x["skill_a"]["stable_grasp"] and x["readiness"]["decision"] != "ready":
                    c = {"restore_identical": sim.restore(x["_acts"], x["skill_a"]["state_hash"])}
                    if c["restore_identical"]:
                        final = (sim.dest, sim.yaw_goal)
                        pol.switch("transport_and_place")
                        pol.history = []
                        pol.calls = x["calls_after_a"]                   # the action-sampling seeds continue after Skill A's
                        c0, n0, t0 = pol.calls, len(pol.inference_s), time.time()
                        c.update(recover(sim, pol, pol, final, on_switch, ready))
                        c["requests"] = pol.archive()
                        c.update({"inferences": pol.calls - c0, "inference_s": float(np.sum(pol.inference_s[n0:])), "wall_s": time.time() - t0})
                        if c.get("ended") in ("complete", "final_placement_failed"):
                            c["oracle_restore_identical"] = sim.restore(c["_acts"], c["regrasp_hash"])
                            if c["oracle_restore_identical"]:
                                sim.begin_place()
                                c["oracle"] = X36.oracle(sim)
                    rec["recovery"] = c
            for x in (rec.get("default"), rec.get("other"), rec.get("recovery")):
                if x:
                    x.pop("_acts", None)                                # replay buffers are not part of the record
            f.write(json.dumps(rec, default=float) + "\n")
            f.flush()
            print(e["id"], rec.get("selection", {}).get("face"), rec.get("default", {}).get("b", {}).get("success"), rec.get("other", {}).get("b", {}).get("success"), rec.get("recovery", {}).get("ended"), flush=True)
    pol.close()


if __name__ == "__main__":
    cmd, a = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    if cmd == "screen":
        screen(a[0], int(a[1]), int(a[2]))
    elif cmd == "run":
        run(a[0], a[1], a[2], *map(int, a[3:5]))
    else:
        sys.exit(__doc__)
