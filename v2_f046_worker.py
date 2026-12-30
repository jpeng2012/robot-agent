#!/usr/bin/env python3
"""V2-F046 simulator side: other RoboCasa object shapes and three-object tasks on F045's kitchen-counter setup.
(V1 has unrelated files named f046*; this milestone is v2_f046_*.)

  python v2_f046_worker.py probe <object>                                   asset geometry at rest (no policy)
  python v2_f046_worker.py atomic <out.jsonl> <object> <first> <n> [expert]  one object: scripted reference, and (unless `expert`) frozen joint_s1000
  python v2_f046_worker.py scan <out.jsonl> <set> <first> <n> <kind>         three-object tasks with scripted outcomes of every condition's plan (no policy)
  python v2_f046_worker.py compose <out.jsonl> <tasks.json> [first n]        three-object episodes with the frozen policy, one per planning condition

F045's CounterSim (robot placement, raised torso, training-table frame, monitor) is imported unchanged. Objects are
RoboCasa lightwheel assets added to the V1 scene class's model table for this process only. Grasp goals are F039's
object-relative candidates (v2_f039_bench.candidates / pose) and F041's expanded set, on a box or cylinder fitted to
each asset's bounding box. SmolVLA is frozen; nothing is trained. Object poses are read exactly."""
import itertools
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
import v2_f037_select as S37  # noqa: E402
import v2_f039_bench as B  # noqa: E402
import v2_f041_bench as R  # noqa: E402
import v2_f045_worker as Wk  # noqa: E402

_yaw = X35._yaw
V1C = Wk.V1C
NEW = {"shaker": ("lightwheel/salt_and_pepper_shaker/PepperShaker001/model.xml", "cylinder"), "mustard": ("lightwheel/mustard/Mustard001/model.xml", "box"),
       "cinnamon": ("lightwheel/cinnamon/Cinnamon001/model.xml", "cylinder"), "marshmallow": ("lightwheel/marshmallow/Marshmallow001/model.xml", "cylinder"),
       "cookie_dough": ("lightwheel/cookie_dough_ball/CookieDoughBall001/model.xml", "cylinder")}
for _k, (_path, _shape) in NEW.items():                                 # this process only: the V1 scene class reads its models from this table
    V1C.MODELS["f046_" + _k] = _path
    Wk.ASSETS[_k] = "f046_" + _k
SHAPE = {**{k: v[1] for k, v in NEW.items()}, **{k: "box" for k in Wk.OBJECTS}}
SPLITS = {"development": (420000, 420999), "atomic": (430000, 430999), "composition": (432000, 439999)}
OFFICIAL_HORIZON = 750
IK_TOL = (0.003, 0.01)                                                  # pose tolerance of the planning kinematics on the counter (m, rad); F037: (0.0005, 0.002)


class MultiSim(Wk.CounterSim):
    """F045's simulator with per-object geometry and F039's grasp candidates."""

    def __init__(self, objects):
        super().__init__(objects[0], objects[1:])
        self.half = {}
        for o in objects:
            s = np.asarray(self.env.objects[self.names[o]].size, float)
            self.half[o] = s / 2
            key = "f046:" + o
            B.OBJECTS[key] = ({"shape": "cylinder", "radius": float(max(s[0], s[1]) / 2), "half_h": float(s[2] / 2), "split": "f046"} if SHAPE[o] == "cylinder"
                              else {"shape": "box", "half": (s / 2).tolist(), "split": "f046"})

    def key(self, o=None):
        return "f046:" + (o or self.obj)

    def radius(self, o):
        h = self.half[o]
        return float(max(h[0], h[1]) if SHAPE[o] == "cylinder" else np.hypot(h[0], h[1]))

    def cands(self, o=None, expanded=False):
        o = o or self.obj
        cs = B.candidates(self.key(o), 0)
        return cs + (R.expand(self.key(o), cs) if expanded else [])

    def cand_goal(self, c, o=None):
        pc, Rc = self.pose_of(o or self.obj)
        return B.pose(pc, _yaw(Rc), c, self.R_down, self.closing_angle)

    def begin_cand(self, c):
        gp, gR = self.cand_goal(c)
        gpb, gRb = K.to_base(gp, gR, self.base_pose())
        self.cube0 = self.cube()[0]
        self.subgoal = K.make_subgoal("reach_to_grasp", ee_pos=gpb, ee_R=gRb, object_ref="cube")
        self.goal_world = (gp, gR)

    def activate(self, o):
        everything = [self.obj] + self.others
        self.obj, self.others = o, [x for x in everything if x != o]
        self.env.cube = self.env.objects[self.names[o]]
        self.cube_bid, self.cube_joint = self.bids[o], self.joints[o]
        self.cube_half = self.half[o]
        self.cube0 = self.cube()[0]
        self.others0 = {x: self.pose_of(x)[0] for x in self.others}
        self.rest_z = float(self.cube0[2])

    def chain_margin(self, c, dest=None, yaw_goal=None):
        """Smallest joint margin over the waypoints of the grasp alone (dest None) or of the grasp followed by the
        placement: F037's chain check (same waypoints and inverse kinematics). The kinematics' convergence tolerance is
        IK_TOL here: in the kitchen the controller's reference posture is far from the working posture, and the
        null-space pull leaves a pose residual of 1-2 mm that F037's 0.5 mm tolerance counts as a failure. -1 if a
        waypoint is not reached within the tolerance."""
        g = self.cand_goal(c)
        r = self.ik_chain(S37.grasp_waypoints(g), iters=S37.IK_ITERS, null=S37.IK_NULL, mass=True, tol=IK_TOL)
        ok, low = r["converged"], r["min_joint_margin_rad"]
        if dest is not None:
            r2 = self.ik_chain(S37.place_waypoints(g, self.release_pose(g, dest, yaw_goal)), np.asarray(r["q_end"]), iters=S37.IK_ITERS, null=S37.IK_NULL, mass=True, tol=IK_TOL)
            ok, low = ok and r2["converged"], min(low, r2["min_joint_margin_rad"])
        return float(low) if ok else -1.0


def scene_for(seed, obj):
    scene = Wk.scene_for(seed, obj)
    scene["reset_seed"] = int(seed)
    return scene


def run_one(sim, scene, c, ctl_a, ctl_b, switch=None):
    """Reset, grasp candidate `c`, place. Steps are counted from the end of the reset prelude."""
    r0 = sim.reset_task(scene)
    rec = {"valid": bool(r0["valid"]), "candidate": c["id"], "reset_hash": r0["state_hash"]}
    if not rec["valid"]:
        return rec
    sim.begin_cand(c)
    a, _ = sim.run_grasp(ctl_a(sim))
    rec.update({"skill_a": a, "steps": a["steps"]})
    if a["stable_grasp"]:
        if switch is not None:
            switch()
        sim.begin_place()
        b, _ = sim.run_place(ctl_b(sim))
        rec["skill_b"] = {k: b[k] for k in ("success", "reason", "stop", "steps", "final_xy_err_m", "final_yaw_err_rad", "final_height_err_m", "upright")}
        rec["steps"] += b["steps"] + K35.STABLE_HOLD_STEPS
    rec["complete"] = bool(a["stable_grasp"] and rec.get("skill_b", {}).get("success"))
    rec["stop"] = a["stop"] or (rec.get("skill_b") or {}).get("stop")
    return rec


def select_candidate(sim, scene):
    """The grasp candidate for a single-object task: the default if its grasp-then-place chain keeps the planning
    margin, else the first candidate (first set, then F041's expanded set) that does. Also the coverage record."""
    sim.reset_task(scene)
    cs = sim.cands(expanded=True)
    m = {c["id"]: sim.chain_margin(c, sim.dest, sim.yaw_goal) for c in cs}
    ok = [c for c in cs if m[c["id"]] >= S37.CHAIN_MARGIN_RAD]
    return (ok[0] if ok else None), {"candidates": len(cs), "first_set": len(sim.cands()), "passing": len(ok), "default_passes": bool(m[cs[0]["id"]] >= S37.CHAIN_MARGIN_RAD), "margins": m}


def atomic(out, obj, first, n, expert_only=False):
    """Per scene: candidate selection (geometry only), the scripted experts on the selected candidate, then the frozen
    policy (learned grasp then learned place; scripted grasp then learned place)."""
    sim, done = MultiSim([obj]), X35._append(out)
    pol = None
    if not expert_only:
        import v2_f039_worker as W39
        pol = W39._client("joint_s1000", out)
    with open(out, "a") as f:
        for seed in range(first, first + n):
            if seed in done:
                continue
            scene = scene_for(seed, obj)
            rec = {"seed": seed, "object": obj, "valid": False, "half_m": sim.half[obj].tolist()}
            if scene["destination"] is not None:
                c, cov = select_candidate(sim, scene)
                rec["coverage"] = {k: v for k, v in cov.items() if k != "margins"}
                if c is None:
                    rec.update({"valid": True, "no_candidate": True})
                else:
                    rec["expert"] = run_one(sim, scene, c, W.expert, X35.expert_b)
                    rec["valid"] = rec["expert"]["valid"]
                    if rec["valid"] and pol is not None:
                        def ctl_a(s):
                            pol.start(seed, "reach_to_grasp")
                            return pol
                        rec["learned"] = run_one(sim, scene, c, ctl_a, lambda s: pol, switch=lambda: pol.switch("transport_and_place"))

                        def ctl_b(s):
                            pol.start(seed, "transport_and_place")
                            return pol
                        rec["learned_b_from_expert_grasp"] = run_one(sim, scene, c, W.expert, ctl_b)
            f.write(json.dumps(rec, default=float) + "\n")
            f.flush()
            print(seed, obj, rec["valid"], rec.get("coverage"), {k: (rec[k].get("complete"), (rec[k].get("skill_a") or {}).get("stable_grasp"), rec[k].get("stop"), (rec[k].get("skill_b") or {}).get("reason"), rec[k].get("steps"))
                                                                 for k in ("expert", "learned", "learned_b_from_expert_grasp") if k in rec}, flush=True)
    if pol is not None:
        pol.close()


# ---------------------------------------------------------------------------------------------------------- three objects
KINDS = ["independent", "blocker", "chain", "near"]
CONDITIONS = ["fixed", "local", "blocker_rule", "transition", "transition_replan"]
FINGER_REACH_M, HAND_HALF_M, BODY_GAP_M = 0.058, 0.030, 0.010          # open finger's outer reach along the closing axis; hand half-width across it; gap between object bodies
OCCUPIED_M = 0.09                                                       # blocker_rule only: a destination counts as occupied by an object this close (V1's clearance, as in F045)
MAX_RETRIES, MAX_PLAN_S = 1, 60.0
BOX = (K.CUBE_X, K.CUBE_Y)


def task3(seed, objects, kind):
    """Three objects with start poses and destinations in F035's workspace. The given order is objects[0], [1], [2].
      independent  every destination clear of every other object's start
      blocker      object 0's destination lies on object 1's start (within 3 cm)
      chain        0's destination on 1's start, and 1's destination on 2's start
      near         0's destination 5.5-8 cm from another object's start: close enough that the hand's closing axis matters
    Starts and destinations are otherwise at least 10 cm apart. None if no layout is found."""
    r = np.random.default_rng([46, int(seed), KINDS.index(kind)])
    far = lambda a, b, m: np.linalg.norm(np.asarray(a) - np.asarray(b)) >= m     # noqa: E731
    pt = lambda: np.array([r.uniform(*BOX[0]), r.uniform(*BOX[1])])              # noqa: E731
    inside = lambda p: BOX[0][0] <= p[0] <= BOX[0][1] and BOX[1][0] <= p[1] <= BOX[1][1]     # noqa: E731
    near = lambda c, lo, hi: c + r.uniform(lo, hi) * np.array([np.cos(a := r.uniform(-np.pi, np.pi)), np.sin(a)])     # noqa: E731
    for _ in range(3000):
        s = [pt() for _ in range(3)]
        if not all(far(s[i], s[j], 0.10) for i in range(3) for j in range(i)):
            continue
        d = [pt() for _ in range(3)]
        if kind in ("blocker", "chain"):
            d[0] = near(s[1], 0.0, 0.03)
        if kind == "chain":
            d[1] = near(s[2], 0.0, 0.03)
        if kind == "near":
            d[0] = near(s[int(r.integers(1, 3))], 0.055, 0.08)
        if not all(inside(x) for x in d) or not all(far(d[i], d[j], 0.10) for i in range(3) for j in range(i)) or not all(far(d[i], s[i], K35.MIN_TRANSPORT_M) for i in range(3)):
            continue
        special = {(0, 1)} if kind == "blocker" else {(0, 1), (1, 2)} if kind == "chain" else {(0, 1), (0, 2)} if kind == "near" else set()
        if not all(far(d[i], s[j], 0.10) for i in range(3) for j in range(3) if i != j and (i, j) not in special):
            continue
        if kind == "near" and not (min(np.linalg.norm(d[0] - s[1]), np.linalg.norm(d[0] - s[2])) <= 0.08 and far(d[0], s[1], 0.055) and far(d[0], s[2], 0.055)):
            continue
        base = Wk.scene_for(seed, objects[0])
        return {"id": f"{kind}_{seed}", "seed": int(seed), "kind": kind, "objects": list(objects), "start": [x.tolist() for x in s], "yaw": [float(r.uniform(-np.pi / 4, np.pi / 4)) for _ in range(3)],
                "dest": [{"xy": x.tolist(), "yaw": float(r.uniform(-K35.DEST_YAW, K35.DEST_YAW)), "radius_m": K35.REGION_RADIUS_M} for x in d], "arm_start": base["start"], "grasp": base["grasp"]}
    return None


def reset3(sim, t):
    objs = t["objects"]
    if sim.obj != objs[0]:
        sim.activate(objs[0])
    scene = {"cube_xy": t["start"][0], "cube_yaw": t["yaw"][0], "start": t["arm_start"], "grasp": t["grasp"], "destination": t["dest"][0], "object": objs[0], "reset_seed": t["seed"],
             "others": {objs[i]: (t["start"][i], t["yaw"][i]) for i in (1, 2)}}
    r0 = sim.reset_task(scene)
    goals = [{"dest": t["dest"][i], "yaw_goal": _yaw(sim.pose_of(objs[i])[1]) + t["dest"][i]["yaw"]} for i in range(3)]
    return r0, goals


class Planner:
    """Order and grasp candidates for the objects still to move, from the observed scene. No dependency pattern is
    named anywhere: a sequence is accepted when, for each move in turn, some grasp candidate of that object
      (g) can close on the object where it stands without the open hand reaching another object,
      (p) can open at the destination without the hand or the object reaching another object as the scene will then be,
      (k) keeps the planning joint margin over the grasp-then-place chain (F037's check).
    The hand is a rectangle around the grasp point: FINGER_REACH_M along the closing axis, HAND_HALF_M across it."""

    def __init__(self, sim, t, goals):
        self.sim, self.t, self.goals, self.objs = sim, t, goals, t["objects"]
        self.cache, self.t0 = {}, time.time()

    def pos(self):
        return [self.sim.pose_of(o)[0][:2].copy() for o in self.objs]

    def _clear(self, i, centre, u, where, others):
        s = self.sim
        v = np.array([-u[1], u[0]])
        for j in others:
            d = where[j] - centre
            rn = s.radius(self.objs[j])
            if np.linalg.norm(d) < s.radius(self.objs[i]) + rn + BODY_GAP_M:
                return False
            if abs(d @ u) < FINGER_REACH_M + rn and abs(d @ v) < HAND_HALF_M + rn:
                return False
        return True

    def cand_info(self, i):
        """Per candidate of object i at its current pose: closing axis at the grasp and at the release, chain margins. Cached."""
        if i not in self.cache:
            s, o, g = self.sim, self.objs[i], self.goals[i]
            s.activate(o)
            s.set_destination(g["dest"], g["yaw_goal"])
            out = []
            for c in s.cands(expanded=True):
                gp, gR = s.cand_goal(c)
                u = (gR @ s.close_hand)[:2]
                D = K.rz(g["yaw_goal"] - _yaw(s.pose_of(o)[1]))
                u2 = (D @ gR @ s.close_hand)[:2]
                out.append({"c": c, "u": u / np.linalg.norm(u), "u2": u2 / np.linalg.norm(u2), "grasp_margin": None, "chain_margin": None})
            self.cache[i] = out
        return self.cache[i]

    def margin(self, i, x, full):
        key = "chain_margin" if full else "grasp_margin"
        if x[key] is None:
            s, g = self.sim, self.goals[i]
            s.activate(self.objs[i])
            s.set_destination(g["dest"], g["yaw_goal"])
            x[key] = s.chain_margin(x["c"], g["dest"], g["yaw_goal"]) if full else s.chain_margin(x["c"])
        return x[key]

    def pick(self, i, where, remaining, rule):
        """First candidate of object i acceptable under `rule` with the other objects at `where`."""
        others = [j for j in range(3) if j != i]
        dest = np.asarray(self.goals[i]["dest"]["xy"])
        for x in self.cand_info(i):
            if rule == "fixed":
                return x
            if not self._clear(i, where[i], x["u"], where, others):
                continue
            if rule == "local":
                if self.margin(i, x, False) >= S37.CHAIN_MARGIN_RAD:
                    return x
                continue
            if not self._clear(i, dest, x["u2"], where, others):
                continue
            if self.margin(i, x, True) >= S37.CHAIN_MARGIN_RAD:
                return x
        return None

    def plan(self, cond, todo):
        todo, where = list(todo), self.pos()
        if cond == "fixed":
            return {"action": "SELECT", "order": todo, "cands": {i: self.pick(i, where, todo, "fixed")["c"]["id"] for i in todo}}
        if cond == "local":                                             # greedy: the first object, in the given order, that can be grasped now
            for i in todo:
                x = self.pick(i, where, todo, "local")
                if x is not None:
                    return {"action": "SELECT", "order": [i], "cands": {i: x["c"]["id"]}, "greedy": True}
            return {"action": "ABSTAIN", "order": None, "cands": None, "reason": "no object can be grasped now"}
        if cond == "blocker_rule":                                      # diagnostic baseline: a hand-written ordering rule, default grasps
            order, pending = [], list(todo)
            while pending:
                i, seen = pending[0], set()
                while True:
                    occ = next((j for j in pending if j != i and j not in seen and np.linalg.norm(np.asarray(self.goals[i]["dest"]["xy"]) - where[j]) < OCCUPIED_M), None)
                    if occ is None:
                        break
                    seen.add(i)
                    i = occ
                order.append(i)
                pending.remove(i)
                where[i] = np.asarray(self.goals[i]["dest"]["xy"])
            return {"action": "SELECT", "order": order, "cands": {i: self.cand_info(i)[0]["c"]["id"] for i in order}}
        examined = 0
        for order in itertools.permutations(todo):
            if time.time() - self.t0 > MAX_PLAN_S:
                return {"action": "ABSTAIN", "order": None, "cands": None, "reason": "planning time budget", "orders_examined": examined}
            examined += 1
            w, cands = [p.copy() for p in where], {}
            for i in order:
                x = self.pick(i, w, order, "transition")
                if x is None:
                    break
                cands[i] = x["c"]["id"]
                w[i] = np.asarray(self.goals[i]["dest"]["xy"])
            if len(cands) == len(order):
                return {"action": "SELECT", "order": list(order), "cands": cands, "orders_examined": examined}
        return {"action": "ABSTAIN", "order": None, "cands": None, "reason": "no order passes the grasp, placement and chain checks", "orders_examined": examined}


def move(sim, t, goals, i, cid, ctl_a, ctl_b, switch=None):
    o = t["objects"][i]
    sim.activate(o)
    sim.set_destination(goals[i]["dest"], goals[i]["yaw_goal"])
    c = next(c for c in sim.cands(expanded=True) if c["id"] == cid)
    sim.begin_cand(c)
    a, _ = sim.run_grasp(ctl_a(sim, i))
    rec = {"object": i, "name": o, "candidate": cid, "skill_a": {k: a[k] for k in ("steps", "stop", "stable_grasp", "pos_err_m")}, "steps": a["steps"], "complete": False}
    if a["stable_grasp"]:
        if switch is not None:
            switch()
        sim.begin_place()
        b, _ = sim.run_place(ctl_b(sim, i))
        rec["skill_b"] = {x: b[x] for x in ("success", "reason", "stop", "steps", "final_xy_err_m", "final_yaw_err_rad", "upright")}
        rec["steps"] += b["steps"] + K35.STABLE_HOLD_STEPS
        rec["complete"] = bool(b["success"])
    rec["stop"] = a["stop"] or (rec.get("skill_b") or {}).get("stop")
    return rec


def run3(sim, t, cond, ctl_a, ctl_b, switch=None):
    """One three-object episode under one planning condition. The scene is observed after every move. `local` plans
    one move at a time; transition_replan plans the remaining objects once more after a failed (not stopped) move."""
    r0, goals = reset3(sim, t)
    rec = {"valid": bool(r0["valid"]), "condition": cond, "reset_hash": r0["state_hash"], "moves": [], "plans": [], "steps": 0, "complete": False, "retries": 0}
    if not rec["valid"]:
        return rec
    P = Planner(sim, t, goals)
    base = "transition" if cond == "transition_replan" else cond
    todo, queue, cands = [0, 1, 2], [], {}
    t0 = time.time()
    while todo:
        if not queue:
            P.cache, P.t0 = {}, time.time()
            plan = P.plan(base, todo)
            rec["plans"].append(plan)
            if plan["action"] != "SELECT":
                rec["end"] = "abstain"
                break
            queue, cands = list(plan["order"]), plan["cands"]
        rec.setdefault("planning_s", time.time() - t0)
        i = queue.pop(0)
        m = move(sim, t, goals, i, cands[i], ctl_a, ctl_b, switch)
        rec["moves"].append(m)
        rec["steps"] += m["steps"]
        if m["complete"]:
            todo.remove(i)
            continue
        if m["stop"] or cond != "transition_replan" or rec["retries"] >= MAX_RETRIES or sim.grasping():
            rec["end"] = "monitor stop" if m["stop"] else "move failed"
            break
        rec["retries"] += 1
        queue = []                                                      # observe and plan the remaining objects again
    else:
        rec["complete"], rec["end"] = True, "complete"
    rec["order"] = [m["object"] for m in rec["moves"]]
    rec["within_official_horizon"] = bool(rec["complete"] and rec["steps"] <= OFFICIAL_HORIZON)
    return rec


E3 = (lambda s, i: W.expert(s)), (lambda s, i: X35.expert_b(s))


def scan3(out, objects, first, n, kind):
    """No policy. Three-object tasks for the seeds with the scripted experts' outcome of every condition's plan, and,
    as the feasibility label, of the six orders with first-candidate grasps (stopping at the first that completes)."""
    sim, done = MultiSim(list(objects)), X35._append(out)
    with open(out, "a") as f:
        for seed in range(first, first + n):
            if seed in done:
                continue
            t = task3(seed, list(objects), kind)
            rec = {"seed": seed, "kind": kind, "valid": False, "task": t}
            if t is not None:
                r0, _ = reset3(sim, t)
                rec["valid"], rec["reset_hash"] = bool(r0["valid"]), r0["state_hash"]
                if rec["valid"]:
                    rec["scripted"] = {}
                    for cond in ("fixed", "local", "blocker_rule", "transition"):
                        e = run3(sim, t, cond, *E3)
                        rec["scripted"][cond] = {k: e.get(k) for k in ("complete", "end", "steps", "order", "within_official_horizon")}
                        rec["scripted"][cond]["plan"] = e["plans"][0] if e["plans"] else None
                    rec["feasible_by_search"] = bool(any(v["complete"] for v in rec["scripted"].values()))
                    if not rec["feasible_by_search"]:
                        for order in itertools.permutations(range(3)):
                            r1, goals = reset3(sim, t)
                            ok = True
                            for i in order:
                                ok = move(sim, t, goals, i, sim.cands(t["objects"][i])[0]["id"], *E3)["complete"]
                                if not ok:
                                    break
                            if ok:
                                rec["feasible_by_search"], rec["search_order"] = True, list(order)
                                break
            f.write(json.dumps(rec, default=float) + "\n")
            f.flush()
            print(seed, kind, rec["valid"], {k: (v["complete"], v["order"], v["end"]) for k, v in rec.get("scripted", {}).items()}, rec.get("feasible_by_search"), flush=True)


def compose(out, tasks, first=0, n=None, conds=None):
    """Three-object episodes with the frozen policy, one per planning condition; conditions that produce the same plan
    share an episode (transition_replan runs its own only when transition's episode ended in a failed move)."""
    import v2_f039_worker as W39
    tasks, done = json.loads(Path(tasks).read_text())[first:None if n is None else first + n], X35._append(out, "id")
    conds = list(CONDITIONS) if conds is None else conds
    pol, sims = W39._client("joint_s1000", out), {}
    cnt = {"n": 0, "seed": 0}

    def ctl_a(s, i):
        cnt["n"] += 1
        pol.start(cnt["seed"] + cnt["n"], "reach_to_grasp")
        return pol
    with open(out, "a") as f:
        for t in tasks:
            if t["id"] in done:
                continue
            key = tuple(t["objects"])
            sim = sims[key] if key in sims else sims.setdefault(key, MultiSim(list(key)))
            rec, cache, h0 = {"id": t["id"], "seed": t["seed"], "kind": t["kind"], "variant": t.get("variant"), "conditions": {}}, {}, None
            for cond in conds:
                cnt["n"], cnt["seed"] = 0, t["seed"] * 100
                sig = None
                if cond != "local":                                     # the whole plan is known before the first move: an identical plan has been executed already
                    r0, goals = reset3(sim, t)
                    if r0["valid"]:
                        pl = Planner(sim, t, goals).plan("transition" if cond == "transition_replan" else cond, [0, 1, 2])
                        sig = (pl["action"], tuple(pl["order"] or ()), tuple(sorted((pl["cands"] or {}).items())))
                        if sig in cache and not (cond == "transition_replan" and cache[sig].get("end") == "move failed"):
                            rec["conditions"][cond] = {**cache[sig], "condition": cond, "shared_episode": True}
                            continue
                e = run3(sim, t, cond, ctl_a, lambda s, i: pol, switch=lambda: pol.switch("transport_and_place"))
                h0 = h0 or e["reset_hash"]
                e["reset_identical"] = bool(e["reset_hash"] == h0)
                rec["conditions"][cond] = e
                if sig is not None:
                    cache.setdefault(sig, e)
            f.write(json.dumps(rec, default=float) + "\n")
            f.flush()
            print(t["id"], {c: (v.get("end"), v.get("complete"), v.get("steps"), v.get("order")) for c, v in rec["conditions"].items()}, flush=True)
    pol.close()


def probe(obj):
    sim = MultiSim([obj])
    r0 = sim.reset_task(scene_for(SPLITS["development"][0], obj))
    pc, Rc = sim.cube()
    m, d = sim.env.sim.model, sim.env.sim.data
    lo, hi = np.full(3, 9.0), np.full(3, -9.0)
    for g in sim.ogeoms[obj]:
        i = m.geom_name2id(g)
        p, ext = sim._to_skill(d.geom_xpos[i]), np.abs(sim.Rt @ d.geom_xmat[i].reshape(3, 3)) @ m.geom_size[i]
        lo, hi = np.minimum(lo, p - ext), np.maximum(hi, p + ext)
    print(json.dumps({"object": obj, "valid": r0["valid"], "size_attr_m": (2 * sim.half[obj]).tolist(), "body_z_above_table": float(pc[2] - 0.8), "upright": float(Rc[2, 2]), "collision_aabb_m": (hi - lo).tolist(),
                      "aabb_centre_minus_body": ((hi + lo) / 2 - pc).tolist(), "mass_kg": float(m.body_subtreemass[sim.bids[obj]]), "candidates": [c["id"] for c in sim.cands(expanded=True)]}, default=float))


if __name__ == "__main__":
    cmd, a = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    if cmd == "probe":
        probe(a[0])
    elif cmd == "atomic":
        atomic(a[0], a[1], int(a[2]), int(a[3]), expert_only="expert" in a[4:])
    elif cmd == "scan":
        scan3(a[0], a[1].split(","), int(a[2]), int(a[3]), a[4])
    elif cmd == "compose":
        kw = dict(x.split("=") for x in a if "=" in x)
        a = [x for x in a if "=" not in x]
        compose(a[0], a[1], *map(int, a[2:4]), conds=kw["conds"].split(",") if "conds" in kw else None)
    else:
        sys.exit(__doc__)
