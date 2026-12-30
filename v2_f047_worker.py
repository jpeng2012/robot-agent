#!/usr/bin/env python3
"""V2-F047 simulator side: three-object counter tasks that need a temporary placement, and a multi-step planner over
intermediate object configurations. (V1 has unrelated files named f047*; this milestone is v2_f047_*.)

  python v2_f047_worker.py scan <out.jsonl> <kind> <first> <n> [plan]      tasks with every condition's plan and its scripted outcome (no policy; `plan`: plans only)
  python v2_f047_worker.py compose <out.jsonl> <tasks.json> [first n] [conds=a,b]   episodes with the frozen joint_s1000, one per planning condition

F046's simulator (v2_f046_worker.MultiSim on F045's counter setup, monitor and command range) is imported unchanged.
The frozen policy executes both skills; nothing is trained. Object poses are read exactly. Planning uses the observed
object poses, the grasp candidates (F039, F041), the hand model of F046 and F037's kinematic chain check; it never rolls
the simulator forward."""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import v2_f046_worker as M  # noqa: E402

K, K35, S37, B, W, X35, Wk = M.K, M.K35, M.S37, M.B, M.W, M.X35, M.Wk
_yaw = M._yaw
OBJECTS = ["cookie_dough", "ice_cube_m", "ice_cube_l"]
KINDS = ["swap", "cycle", "crowded", "overlap", "stay_conflict", "no_area"]
BUFFER_KINDS, INFEASIBLE_KINDS = ["swap", "cycle", "crowded"], ["overlap", "stay_conflict", "no_area"]
CONDITIONS = ["fixed", "blocker_rule", "buffer_rule", "multistep", "multistep_replan"]
SPLITS = {"development": (440000, 440999), "heldout": (442000, 449999)}
OFFICIAL_HORIZON = M.OFFICIAL_HORIZON
PRED_STEPS_PER_MOVE = 180                                               # planning estimate of one pick-and-place (F046: the longest three-move episodes took 547-563 steps)
MAX_MOVES = OFFICIAL_HORIZON // PRED_STEPS_PER_MOVE                     # 4: sequences predicted to end after the official horizon are not considered
MAX_RETRIES, MAX_PLAN_S, MAX_NODES = 1, 60.0, 4000
BUFFER_X, BUFFER_Y = np.linspace(-0.04, 0.10, 3), np.linspace(-0.15, 0.15, 7)     # temporary placements: a fixed grid inside Skill B's destination area
BOX = M.BOX
SATISFIED_M, SATISFIED_YAW = K35.REGION_RADIUS_M, K35.PLACE_YAW_TOL_RAD  # Skill B's own completion tolerances


# ------------------------------------------------------------------------------------------------------------- tasks
def task(seed, kind, objects=OBJECTS):
    """Three objects (given order 0, 1, 2) with start poses and destinations in F035's workspace. A destination "on" a
    start is within 3 cm of it.
      swap           0's destination on 1's start and 1's on 0's; object 2 stays where it is (even seeds) or has a free destination (odd seeds)
      cycle          0's destination on 1's start, 1's on 2's, 2's on 0's
      crowded        a swap with object 2 moving, starts at least 8 cm apart, object 2's start 8-11 cm from 0's and its destination 8-11 cm from 1's start
      overlap        infeasible: 0's and 1's destinations are within 3 cm of each other
      stay_conflict  infeasible: 0's destination is on object 2, which must stay where it is
      no_area        infeasible: a swap with the allowed area for placements reduced to a 4 cm square around 0's start
    Unless stated, starts and destinations are at least 10 cm apart and every move is at least 8 cm. None if no layout is found."""
    r = np.random.default_rng([47, int(seed), KINDS.index(kind)])
    far = lambda a, b, m: np.linalg.norm(np.asarray(a) - np.asarray(b)) >= m     # noqa: E731
    pt = lambda: np.array([r.uniform(*BOX[0]), r.uniform(*BOX[1])])              # noqa: E731
    inside = lambda p: BOX[0][0] <= p[0] <= BOX[0][1] and BOX[1][0] <= p[1] <= BOX[1][1]     # noqa: E731

    def near(c, lo, hi):
        a = r.uniform(-np.pi, np.pi)
        return np.asarray(c) + r.uniform(lo, hi) * np.array([np.cos(a), np.sin(a)])
    sep = 0.08 if kind == "crowded" else 0.10
    for _ in range(6000):
        s = [pt() for _ in range(3)]
        if kind == "crowded":
            s[2] = near(s[0], 0.08, 0.11)
        if not all(inside(x) for x in s) or not all(far(s[i], s[j], sep) for i in range(3) for j in range(i)):
            continue
        d, stay, on = [pt() for _ in range(3)], [False] * 3, set()
        if kind in ("swap", "crowded", "no_area"):
            d[0], d[1], on = near(s[1], 0.0, 0.03), near(s[0], 0.0, 0.03), {(0, 1), (1, 0)}
            if kind == "crowded":
                d[2] = near(s[1], 0.08, 0.11)
            elif seed % 2 == 0 or kind == "no_area":
                stay[2] = True
        elif kind == "cycle":
            d[0], d[1], d[2], on = near(s[1], 0.0, 0.03), near(s[2], 0.0, 0.03), near(s[0], 0.0, 0.03), {(0, 1), (1, 2), (2, 0)}
        elif kind == "overlap":
            d[1] = near(d[0], 0.0, 0.03)
        elif kind == "stay_conflict":
            d[0], stay[2], on = near(s[2], 0.0, 0.03), True, {(0, 2)}
        for i in range(3):
            if stay[i]:
                d[i] = s[i].copy()
        mv = [i for i in range(3) if not stay[i]]
        if not all(inside(x) for x in d) or not all(far(d[i], s[i], K35.MIN_TRANSPORT_M) for i in mv):
            continue
        if not all(far(d[i], d[j], sep) for i in range(3) for j in range(i) if not (kind == "overlap" and {i, j} == {0, 1}) and not (kind == "stay_conflict" and {i, j} == {0, 2})):
            continue
        if not all(far(d[i], s[j], sep) for i in range(3) for j in range(3) if i != j and (i, j) not in on):
            continue
        base = Wk.scene_for(seed, objects[0])
        t = {"id": f"{kind}_{seed}", "seed": int(seed), "kind": kind, "objects": list(objects), "start": [x.tolist() for x in s], "yaw": [float(r.uniform(-np.pi / 4, np.pi / 4)) for _ in range(3)],
             "dest": [{"xy": d[i].tolist(), "yaw": 0.0 if stay[i] else float(r.uniform(-K35.DEST_YAW, K35.DEST_YAW)), "radius_m": K35.REGION_RADIUS_M} for i in range(3)], "stay": stay,
             "arm_start": base["start"], "grasp": base["grasp"]}
        if kind == "no_area":
            t["area"] = [[s[0][0] - 0.02, s[0][0] + 0.02], [s[0][1] - 0.02, s[0][1] + 0.02]]
        return t
    return None


# ------------------------------------------------------------------------------------------------------- prediction
class Model:
    """What the planner knows: object poses as observed, each object's footprint radius and grasp candidates, the goals,
    the allowed area. A state is ((x, y, yaw), ...) per object. A move puts one object at a target (x, y, yaw); its
    predicted effect is that object at the target and nothing else changed. A move is predicted feasible when some
    grasp candidate
      (g) closes on the object where it stands with the open hand clear of the other objects,
      (p) opens at the target with the hand and the object clear of the other objects,
      (k) keeps the planning joint margin over the grasp-then-place chain (F037's check, F046's tolerance),
    and the carry is at least Skill B's minimum transport distance. No simulator rollout is used."""

    def __init__(self, sim, t, goals):
        self.sim, self.t, self.objs, self.n = sim, t, t["objects"], len(t["objects"])
        self.rad = [sim.radius(o) for o in self.objs]
        self.rest_z = [float(sim.pose_of(o)[0][2]) for o in self.objs]
        self.cands = [sim.cands(o, expanded=True) for o in self.objs]
        self.goal = [(float(g["dest"]["xy"][0]), float(g["dest"]["xy"][1]), float(g["yaw_goal"])) for g in goals]
        a = t.get("area") or [list(BOX[0]), list(BOX[1])]
        self.buffers = [(float(x), float(y)) for x in BUFFER_X for y in BUFFER_Y if a[0][0] <= x <= a[0][1] and a[1][0] <= y <= a[1][1]]
        self.ik, self.nodes, self.ik_calls, self.t0 = {}, 0, 0, time.time()

    def observe(self):
        out = []
        for o in self.objs:
            p, R = self.sim.pose_of(o)
            out.append((float(p[0]), float(p[1]), float(_yaw(R))))
        return tuple(out)

    def satisfied(self, i, st):
        g = self.goal[i]
        dy = (st[i][2] - g[2] + np.pi) % (2 * np.pi) - np.pi
        return bool(np.hypot(st[i][0] - g[0], st[i][1] - g[1]) <= SATISFIED_M and abs(dy) <= SATISFIED_YAW)

    def unsat(self, st):
        return [i for i in range(self.n) if not self.satisfied(i, st)]

    def _hand(self, i, pose, c):
        gp, gR = B.pose(np.array([pose[0], pose[1], self.rest_z[i]]), pose[2], c, self.sim.R_down, self.sim.closing_angle)
        return gp, gR

    def body_clear(self, i, xy, st):
        return all(np.hypot(xy[0] - st[j][0], xy[1] - st[j][1]) >= self.rad[i] + self.rad[j] + M.BODY_GAP_M for j in range(self.n) if j != i)

    def clear(self, i, centre, u, st):
        """F046's hand model: object body and the open hand's rectangle (closing axis u) clear of every other object."""
        v, centre = np.array([-u[1], u[0]]), np.asarray(centre[:2])
        for j in range(self.n):
            if j == i:
                continue
            d = np.asarray(st[j][:2]) - centre
            if np.linalg.norm(d) < self.rad[i] + self.rad[j] + M.BODY_GAP_M:
                return False
            if abs(d @ u) < M.FINGER_REACH_M + self.rad[j] and abs(d @ v) < M.HAND_HALF_M + self.rad[j]:
                return False
        return True

    def margin(self, i, src, tgt, c):
        key = (i, tuple(np.round(src, 4)), tuple(np.round(tgt, 4)), c["id"])
        if key not in self.ik:
            self.ik_calls += 1
            g = self._hand(i, src, c)
            r = self.sim.ik_chain(S37.grasp_waypoints(g), iters=S37.IK_ITERS, null=S37.IK_NULL, mass=True, tol=M.IK_TOL)
            D = K.rz(tgt[2] - src[2])
            rel = (np.array([tgt[0], tgt[1], self.rest_z[i]]) + D @ (g[0] - np.array([src[0], src[1], self.rest_z[i]])), D @ g[1])
            r2 = self.sim.ik_chain(S37.place_waypoints(g, rel), np.asarray(r["q_end"]), iters=S37.IK_ITERS, null=S37.IK_NULL, mass=True, tol=M.IK_TOL)
            self.ik[key] = float(min(r["min_joint_margin_rad"], r2["min_joint_margin_rad"])) if r["converged"] and r2["converged"] else -1.0
        return self.ik[key]

    def option(self, i, st, tgt, checked=True):
        """Id of the first grasp candidate with which moving object i from where it is in `st` to `tgt` is predicted
        feasible; None if there is none. Unchecked (the fixed and blocker-first conditions): the default candidate."""
        if not checked:
            return self.cands[i][0]["id"]
        self.nodes += 1
        src = st[i]
        if np.hypot(tgt[0] - src[0], tgt[1] - src[1]) < K35.MIN_TRANSPORT_M:
            return None
        D = K.rz(tgt[2] - src[2])
        for c in self.cands[i]:
            _, gR = self._hand(i, src, c)
            u = (gR @ self.sim.close_hand)[:2]
            u = u / np.linalg.norm(u)
            u2 = (D @ np.array([u[0], u[1], 0.0]))[:2]
            if self.clear(i, src, u, st) and self.clear(i, tgt, u2, st) and self.margin(i, src, tgt, c) >= S37.CHAIN_MARGIN_RAD:
                return c["id"]
        return None

    def apply(self, st, i, tgt):
        return tuple(tuple(tgt) if j == i else st[j] for j in range(self.n))

    def budget(self):
        if time.time() - self.t0 > MAX_PLAN_S or self.nodes > MAX_NODES:
            raise TimeoutError

    def near_first(self, i, st):
        return sorted(self.buffers, key=lambda b: np.hypot(b[0] - st[i][0], b[1] - st[i][1]))


def _step(i, tgt, cid, buffer):
    return {"object": int(i), "target": [float(x) for x in tgt], "candidate": cid, "buffer": bool(buffer)}


# ----------------------------------------------------------------------------------------------------------- planners
def plan_direct(m, st, rule):
    """fixed: given order, direct destinations. blocker_rule: F046's hand-written rule (an object standing within 9 cm
    of a destination is moved first). Default grasp candidates, nothing checked, no temporary placement."""
    pending, order, where = m.unsat(st), [], [np.asarray(s[:2]) for s in st]
    if rule == "fixed":
        order = list(pending)
    while rule == "blocker_rule" and pending:
        i, seen = pending[0], set()
        while True:
            occ = next((j for j in pending if j != i and j not in seen and np.linalg.norm(np.asarray(m.goal[i][:2]) - where[j]) < M.OCCUPIED_M), None)
            if occ is None:
                break
            seen.add(i)
            i = occ
        order.append(i)
        pending.remove(i)
        where[i] = np.asarray(m.goal[i][:2])
    return {"action": "SELECT", "steps": [_step(i, m.goal[i], m.option(i, st, m.goal[i], checked=False), False) for i in order]}


def plan_buffer_rule(m, st, max_moves, naive=False):
    """Hand-written resolution with a temporary placement. Repeatedly: take the first object not at its goal and follow
    "its destination is occupied by" (9 cm, F046's rule) to the object that has to move first. If that leads round in a
    circle, the first object of the circle (given order) goes to the nearest temporary placement that is valid in the
    scene as it then stands: body clear of every object, at least 9 cm from every goal position still to be filled (so
    that by the rule's own test it occupies none of them), and the move itself predicted feasible. Every move is checked as the planner checks a move; the sequence is checked once, in the
    order the rule produces it, and the rule abstains if any of its moves is not feasible. No alternative is searched.
    `naive` (diagnostic, never executed): the temporary placement only has to be valid when it is made - the goal
    positions still to be filled are not avoided."""
    steps = []
    try:
        while True:
            pend = m.unsat(st)
            if not pend:
                return {"action": "SELECT", "steps": steps}
            if len(steps) >= max_moves:
                return {"action": "ABSTAIN", "steps": None, "reason": "the rule's sequence is longer than the horizon allows"}
            m.budget()
            i, seen, buf = pend[0], [], None
            while True:
                occ = next((j for j in pend if j != i and np.hypot(m.goal[i][0] - st[j][0], m.goal[i][1] - st[j][1]) < M.OCCUPIED_M), None)
                if occ is None:                                         # an object already at its goal is not asked to move: the move check below decides
                    break
                if occ in seen or occ == i:
                    buf = min(seen[seen.index(occ):] + [i]) if occ in seen else i
                    break
                seen.append(i)
                i = occ
            if buf is None:
                tgt, cid = m.goal[i], m.option(i, st, m.goal[i])
            else:
                i, tgt, cid = buf, None, None
                for b in m.near_first(i, st):
                    if m.body_clear(i, b, st) and (naive or all(np.hypot(b[0] - m.goal[j][0], b[1] - m.goal[j][1]) >= M.OCCUPIED_M for j in pend)):
                        cid = m.option(i, st, (b[0], b[1], st[i][2]))
                        if cid is not None:
                            tgt = (b[0], b[1], st[i][2])
                            break
            if cid is None:
                return {"action": "ABSTAIN", "steps": None, "reason": "no valid temporary placement" if buf is not None else "a move of the rule's sequence is not feasible"}
            steps.append(_step(i, tgt, cid, buf is not None))
            st = m.apply(st, i, tgt)
    except TimeoutError:
        return {"action": "ABSTAIN", "steps": None, "reason": "planning budget"}


def plan_multistep(m, st, max_moves):
    """General search over intermediate configurations. An action moves any object to its goal or to a temporary
    placement of the grid; a sequence is accepted when every move is predicted feasible in the configuration the
    earlier moves produce and every object ends at its goal. Shortest sequences first (iterative deepening up to
    `max_moves`), direct moves before temporary ones, temporary placements nearest first. No dependency pattern is named.
    Before searching, the goal configuration itself is checked: every object at its goal, bodies clear of each other."""
    def dfs(st, left, last):
        pend = m.unsat(st)
        if not pend:
            return []
        if len(pend) > left:
            return None
        m.budget()
        for i in pend + [j for j in range(m.n) if j not in pend]:
            if i == last:
                continue
            targets = [(m.goal[i], False)] if i in pend else []
            if len(pend) + (0 if i in pend else 1) <= left - 1:         # a temporary placement leaves this object still to be placed
                targets += [((b[0], b[1], st[i][2]), True) for b in m.near_first(i, st)]
            for tgt, buf in targets:
                cid = m.option(i, st, tgt)
                if cid is None:
                    continue
                rest = dfs(m.apply(st, i, tgt), left - 1, i)
                if rest is not None:
                    return [_step(i, tgt, cid, buf)] + rest
        return None
    goal_state = tuple(m.goal)
    if not all(m.body_clear(i, m.goal[i], goal_state) for i in range(m.n)):
        return {"action": "ABSTAIN", "steps": None, "reason": "the goal configuration is not physically possible (objects would overlap)"}
    try:
        for depth in range(len(m.unsat(st)), max_moves + 1):
            steps = dfs(st, depth, None)
            if steps is not None:
                return {"action": "SELECT", "steps": steps}
        return {"action": "ABSTAIN", "steps": None, "reason": "no feasible sequence within the move bound"}
    except TimeoutError:
        return {"action": "ABSTAIN", "steps": None, "reason": "planning budget"}


def make_plan(m, cond, st, max_moves=MAX_MOVES):
    m.nodes, m.t0, k0 = 0, time.time(), m.ik_calls
    p = (plan_direct(m, st, cond) if cond in ("fixed", "blocker_rule") else plan_buffer_rule(m, st, max_moves, cond == "buffer_naive") if cond in ("buffer_rule", "buffer_naive") else plan_multistep(m, st, max_moves))
    p.update({"nodes": m.nodes, "ik_calls": m.ik_calls - k0, "planning_s": time.time() - m.t0, "max_moves": int(max_moves)})
    return p


def signature(p):
    return (p["action"], tuple((s["object"], tuple(np.round(s["target"], 4)), s["candidate"]) for s in (p["steps"] or [])))


def dead_ends(m, st):
    """For the label of a task: of the first moves that put an object not at its goal on a temporary placement and are
    predicted feasible now, how many have no continuation within the move bound (planner's model, no rollout)."""
    out = {"valid_now": 0, "dead": 0}
    try:
        for i in m.unsat(st):
            for b in m.buffers:
                tgt = (b[0], b[1], st[i][2])
                m.nodes, m.t0 = 0, time.time()
                if m.option(i, st, tgt) is None:
                    continue
                out["valid_now"] += 1
                out["dead"] += plan_multistep(m, m.apply(st, i, tgt), MAX_MOVES - 1)["action"] != "SELECT"
    except TimeoutError:
        out["budget"] = True
    return out


# ----------------------------------------------------------------------------------------------------------- execution
def run(sim, t, cond, ctl_a, ctl_b, switch=None, plan_only=False):
    """One episode under one planning condition. After every move the scene is observed. The checked conditions
    (buffer_rule, multistep, multistep_replan) verify the next move against the observed scene before making it and
    take the first grasp candidate that passes there.
    multistep_replan plans once more, from the observed scene and with the moves the horizon still allows, after a
    failed (not stopped) move or a failed verification. `complete` needs every goal met in the observed final scene."""
    r0, goals = M.reset3(sim, t)
    rec = {"valid": bool(r0["valid"]), "condition": cond, "reset_hash": r0["state_hash"], "moves": [], "plans": [], "steps": 0, "complete": False, "retries": 0}
    if not rec["valid"]:
        return rec
    m = Model(sim, t, goals)
    base, checked = ("multistep" if cond == "multistep_replan" else cond), cond not in ("fixed", "blocker_rule")
    plan = make_plan(m, base, m.observe())
    rec["plans"].append(plan)
    rec["planning_s"] = plan["planning_s"]
    if plan_only:
        return rec
    queue = list(plan["steps"] or [])
    if plan["action"] != "SELECT":
        rec["end"] = "abstain"
    while queue and "end" not in rec:
        s, st, why = queue.pop(0), m.observe(), None
        cid = m.option(s["object"], st, s["target"]) if checked and rec["moves"] else s["candidate"]     # the grasp candidate is chosen again on the observed pose
        if cid is None:
            why = "next move not feasible in the observed scene"
        else:
            i, tgt = s["object"], s["target"]
            mv = M.move(sim, t, {i: {"dest": {"xy": tgt[:2], "yaw": float(tgt[2] - st[i][2]), "radius_m": K35.REGION_RADIUS_M}, "yaw_goal": tgt[2]}}, i, cid, ctl_a, ctl_b, switch)
            mv["buffer"] = s["buffer"]
            rec["moves"].append(mv)
            rec["steps"] += mv["steps"]
            if mv["complete"]:
                continue
            if mv["stop"]:
                rec["end"] = "monitor stop"
                break
            why = "move failed"
        if cond != "multistep_replan" or rec["retries"] >= MAX_RETRIES or sim.grasping():
            rec["end"] = why
            break
        rec["retries"] += 1
        plan = make_plan(m, base, m.observe(), max(0, min(MAX_MOVES - len(rec["moves"]), (OFFICIAL_HORIZON - rec["steps"]) // PRED_STEPS_PER_MOVE)))
        plan["replan_after"] = why
        rec["plans"].append(plan)
        if plan["action"] != "SELECT":
            rec["end"] = "abstain after replanning"
            break
        queue = list(plan["steps"])
    st = m.observe()
    rec["goals_met"] = [m.satisfied(i, st) for i in range(m.n)]
    if "end" not in rec:
        rec["end"] = "complete" if all(rec["goals_met"]) else "plan executed, goals not met"
    rec["complete"] = bool(rec["end"] == "complete")
    rec["within_official_horizon"] = bool(rec["complete"] and rec["steps"] <= OFFICIAL_HORIZON)
    return rec


E3 = M.E3


def scan(out, kind, first, n, plan_only=False):
    """No policy. Tasks for the seeds with every condition's plan and, unless `plan_only`, its outcome under the
    scripted experts; for the kinds that need a temporary placement, the dead-end count of first temporary placements."""
    sim, done = M.MultiSim(list(OBJECTS)), X35._append(out)
    with open(out, "a") as f:
        for seed in range(first, first + n):
            if seed in done:
                continue
            t = task(seed, kind)
            rec = {"seed": seed, "kind": kind, "valid": False, "task": t}
            if t is not None:
                r0, goals = M.reset3(sim, t)
                rec["valid"], rec["reset_hash"] = bool(r0["valid"]), r0["state_hash"]
                if rec["valid"]:
                    if kind in BUFFER_KINDS:
                        m = Model(sim, t, goals)
                        rec["dead_ends"] = dead_ends(m, m.observe())
                        rec["naive_buffer_plan"] = make_plan(m, "buffer_naive", m.observe())
                    rec["scripted"], cache = {}, {}
                    for cond in ("fixed", "blocker_rule", "buffer_rule", "multistep"):
                        r1, goals = M.reset3(sim, t)
                        m = Model(sim, t, goals)
                        p = make_plan(m, cond, m.observe())
                        sig = signature(p)
                        if sig not in cache:
                            cache[sig] = run(sim, t, cond, *E3, plan_only=plan_only or p["action"] != "SELECT")
                        e = cache[sig]
                        rec["scripted"][cond] = {**{k: e.get(k) for k in ("complete", "end", "steps", "within_official_horizon", "goals_met")}, "plan": p,
                                                 "moves": [{k: mv.get(k) for k in ("object", "buffer", "complete", "stop", "steps")} | {"reason": (mv.get("skill_b") or {}).get("reason")} for mv in e.get("moves", [])]}
            f.write(json.dumps(rec, default=float) + "\n")
            f.flush()
            print(seed, kind, rec["valid"], rec.get("dead_ends"), {k: (v["plan"].get("reason") or v["plan"]["action"], [(s["object"], int(s["buffer"])) for s in v["plan"]["steps"] or []], v["end"], v["steps"], round(v["plan"]["planning_s"], 1))
                                                                   for k, v in rec.get("scripted", {}).items()}, flush=True)


def compose(out, tasks, first=0, n=None, conds=None):
    """Episodes with the frozen policy, one per planning condition; conditions whose whole plan is identical share an
    episode (multistep_replan runs its own when multistep's episode ended in something a replan could follow)."""
    import v2_f039_worker as W39
    tasks, done = json.loads(Path(tasks).read_text())[first:None if n is None else first + n], X35._append(out, "id")
    conds = list(CONDITIONS) if conds is None else conds
    pol, sim = W39._client("joint_s1000", out), M.MultiSim(list(OBJECTS))
    cnt = {"n": 0, "seed": 0}

    def ctl_a(s, i):
        cnt["n"] += 1
        pol.start(cnt["seed"] + cnt["n"], "reach_to_grasp")
        return pol
    with open(out, "a") as f:
        for t in tasks:
            if t["id"] in done:
                continue
            assert t["objects"] == OBJECTS
            rec, cache, h0 = {"id": t["id"], "seed": t["seed"], "kind": t["kind"], "variant": t.get("variant"), "conditions": {}}, {}, None
            for cond in conds:
                cnt["n"], cnt["seed"] = 0, t["seed"] * 100
                r0, goals = M.reset3(sim, t)
                if r0["valid"]:
                    m = Model(sim, t, goals)
                    sig = signature(make_plan(m, "multistep" if cond == "multistep_replan" else cond, m.observe()))
                    if sig in cache and not (cond == "multistep_replan" and cache[sig].get("end") in ("move failed", "next move not feasible in the observed scene")):
                        rec["conditions"][cond] = {**cache[sig], "condition": cond, "shared_episode": True}
                        continue
                e = run(sim, t, cond, ctl_a, lambda s, i: pol, switch=lambda: pol.switch("transport_and_place"))
                h0 = h0 or e["reset_hash"]
                e["reset_identical"] = bool(e["reset_hash"] == h0)
                rec["conditions"][cond] = e
                if r0["valid"]:
                    cache.setdefault(sig, e)
            f.write(json.dumps(rec, default=float) + "\n")
            f.flush()
            print(t["id"], {c: (v.get("end"), v.get("steps"), [(mv["object"], int(mv["buffer"])) for mv in v.get("moves", [])]) for c, v in rec["conditions"].items()}, flush=True)
    pol.close()


if __name__ == "__main__":
    cmd, a = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    if cmd == "scan":
        scan(a[0], a[1], int(a[2]), int(a[3]), plan_only="plan" in a[4:])
    elif cmd == "compose":
        kw = dict(x.split("=") for x in a if "=" in x)
        a = [x for x in a if "=" not in x]
        compose(a[0], a[1], *map(int, a[2:4]), conds=kw["conds"].split(",") if "conds" in kw else None)
    else:
        sys.exit(__doc__)
