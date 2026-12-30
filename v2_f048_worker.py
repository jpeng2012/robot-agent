#!/usr/bin/env python3
"""V2-F048 simulator side: planning that allows for imperfect placements, and planning on estimated object poses, on
F047's counter tasks. (V1 has unrelated files named f048*; this milestone is v2_f048_*.)

  python v2_f048_worker.py gen <tasks.json> <first> <per_kind>                       F047 task layouts (swap, cycle, crowded) for seeds first + 100 k + i
  python v2_f048_worker.py compose <out.jsonl> <tasks.json> <first> <n> [methods=a,b] [level=L0] [expert]
                                                                                   episodes with the frozen joint_s1000 (or the scripted experts), one per planning method

F047's planner, move check and hand-written rule (v2_f047_worker) and F046's simulator are imported unchanged; the
frozen policy executes both skills; nothing is trained. Two kinds of error are kept apart:
  execution   commanded placement target against the pose the object actually comes to rest at (calibration file)
  perception  estimated against actual current object pose (F040's controlled sensor proxy and noise levels)
Online decisions read object poses only through Observer; simulator ground truth is read by the sensor proxy, the
safety monitor and the harness's outcome records."""
import json
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import v2_f040_bench as F40  # noqa: E402
import v2_f041_bench as R41  # noqa: E402
import v2_f047_worker as F  # noqa: E402

M, K, K35, S37, X35 = F.M, F.K, F.K35, F.S37, F.X35
_yaw = M._yaw
OBJECTS, KINDS = F.OBJECTS, F.BUFFER_KINDS
METHODS = ["nominal", "tolerance", "empirical", "empirical_replan"]
LEVELS = F40.LEVELS                                                     # L0 exact; L1 2 mm / 2 deg; L2 5 mm / 5 deg; L3 10 mm / 10 deg (standard deviations, truncated at 2 sigma)
SPLITS = {"development": (450000, 450999), "heldout": (452000, 459999)}
N_MC, K_PLANS, SCORE_BUDGET_S = 16, 8, 40.0                             # samples per candidate sequence; candidate sequences scored; time after which no further sequence is scored
CALIBRATION = ROOT / "docs" / "v2_f048" / "calibration.json"
MAX_MOVES, MAX_RETRIES, OFFICIAL_HORIZON, PRED_STEPS_PER_MOVE = F.MAX_MOVES, F.MAX_RETRIES, F.OFFICIAL_HORIZON, F.PRED_STEPS_PER_MOVE


def calibration():
    return json.loads(CALIBRATION.read_text()) if CALIBRATION.exists() else None


# ------------------------------------------------------------------------------------------------------- perception
class EstSim(M.MultiSim):
    """F046's simulator with a belief: inside `believing(o, pos, R)` the pose of object o that request construction
    reads is the given one. Nothing is stepped inside it, so the monitor always reads the true scene."""
    _belief = {}

    def pose_of(self, o):
        b = self._belief.get(o)
        return (b[0].copy(), b[1].copy()) if b is not None else super().pose_of(o)

    def true_pose(self, o):
        """Simulator ground truth. Sensor proxy, monitor reference and outcome records only."""
        return M.MultiSim.pose_of(self, o)

    @contextmanager
    def believing(self, o, pos, R):
        assert not self._belief
        self._belief = {o: (np.asarray(pos, float), np.asarray(R, float))}
        try:
            yield
        finally:
            self._belief = {}


class Observer:
    """The one online reader of object poses: F040's sensor proxy (true pose plus level noise, truncated), one fresh
    observation of every object per call. A box with a square footprint is reported up to a quarter turn (F041's
    symmetry order 4) and resolved to the branch nearest the object's goal yaw; the cylinder's yaw is passed through
    (the harness scores it). Resting heights and footprints are known geometry."""

    def __init__(self, sim, t, level, realization=0):
        self.sim, self.t, self.level, self.real, self.n = sim, t, level, realization, 0
        self.rest_z = [float(sim.true_pose(o)[0][2]) for o in t["objects"]]     # read once at reset: a geometric constant of each object on this counter
        self.goal_yaw = [float(t["yaw"][i] + t["dest"][i]["yaw"]) for i in range(len(t["objects"]))]
        self.sigma = LEVELS[level]
        self.period = []
        for o in t["objects"]:
            order = R41.symmetry_order(M.SHAPE[o], sim.half[o])
            self.period.append(2 * np.pi / order if order else None)

    def _resolve(self, j, yaw, near):
        p = self.period[j]
        if p is None:
            return float(yaw)
        reported = (yaw + p / 2) % p - p / 2                            # what an estimator can tell: the yaw up to the footprint's symmetry
        return F40.nearest_branch(reported, near, p)

    def _est(self, j, obs_index, on_table):
        o = self.t["objects"][j]
        pc, Rc = self.sim.true_pose(o)
        return F40.proxy_estimate(pc, _yaw(Rc), self.sim.key(o), self.level, self.t["seed"] * 10 + j, self.real, obs_index, self.sim.env.sim.data.time, on_table_z=self.rest_z[j] if on_table else None)

    def __call__(self):
        k, self.n = self.n, self.n + 1
        out = []
        for j in range(len(self.t["objects"])):
            e = self._est(j, k, True)
            out.append((float(e.pos[0]), float(e.pos[1]), self._resolve(j, e.yaw, self.goal_yaw[j])))
        return tuple(out)

    def in_hand(self, j, hand_pos, closing_world, yaw_before):
        """The held object's pose: an observation off the table, constrained along the closing axis by the hand (F040)."""
        e = self._est(j, 1000 + self.n, False)
        if self.level != "L0":
            e = F40.grasp_constrain(e, hand_pos, closing_world)
        return np.asarray(e.pos, float), self._resolve(j, e.yaw, yaw_before)


# ------------------------------------------------------------------------------------------------------- prediction
class UModel(F.Model):
    """F047's prediction model reading the scene through an Observer. A state entry is (x, y, yaw, placed): `placed`
    marks an object whose position is a planned placement and therefore carries execution error. `margin_m` > 0 (the
    tolerance-aware method) widens every clearance by that much per placed object involved."""

    def __init__(self, sim, t, obs, margin_m=0.0):
        self.sim, self.t, self.objs, self.n, self.obs, self.margin_m = sim, t, t["objects"], len(t["objects"]), obs, float(margin_m)
        self.rad = [sim.radius(o) for o in self.objs]
        self.rest_z = list(obs.rest_z)
        self.cands = [sim.cands(o, expanded=True) for o in self.objs]
        self.goal = [(float(t["dest"][i]["xy"][0]), float(t["dest"][i]["xy"][1]), obs.goal_yaw[i]) for i in range(self.n)]
        a = t.get("area") or [list(F.BOX[0]), list(F.BOX[1])]
        self.buffers = [(float(x), float(y)) for x in F.BUFFER_X for y in F.BUFFER_Y if a[0][0] <= x <= a[0][1] and a[1][0] <= y <= a[1][1]]
        self.ik, self.nodes, self.ik_calls, self.t0, self.why = {}, 0, 0, time.time(), None

    def observe(self):
        return tuple((x, y, yaw, 0) for x, y, yaw in self.obs())

    def truth(self):
        """Harness only: the true scene, for the outcome record."""
        out = []
        for o in self.objs:
            p, R = self.sim.true_pose(o)
            out.append((float(p[0]), float(p[1]), float(_yaw(R)), 0))
        return tuple(out)

    def apply(self, st, i, tgt):
        return tuple((float(tgt[0]), float(tgt[1]), float(tgt[2]), 1) if j == i else st[j] for j in range(self.n))

    def clear(self, i, centre, u, st):
        v, c = np.array([-u[1], u[0]]), np.asarray(centre[:2], float)
        own = centre[3] if len(centre) > 3 else 0
        for j in range(self.n):
            if j == i:
                continue
            d = np.asarray(st[j][:2]) - c
            extra = self.margin_m * (own + st[j][3])
            if np.linalg.norm(d) < self.rad[i] + self.rad[j] + M.BODY_GAP_M + extra:
                return False
            if abs(d @ u) < M.FINGER_REACH_M + self.rad[j] + extra and abs(d @ v) < M.HAND_HALF_M + self.rad[j] + extra:
                return False
        return True

    def diagnose(self, i, st, tgt):
        """Why no candidate passes (for the record of a refused move): how many candidates fail each check first."""
        src, out = st[i], {"transport": 0, "grasp_clearance": 0, "placement_clearance": 0, "joint_margin": 0, "candidates": len(self.cands[i])}
        if np.hypot(tgt[0] - src[0], tgt[1] - src[1]) < K35.MIN_TRANSPORT_M:
            out["transport"] = 1
            return out
        D = K.rz(tgt[2] - src[2])
        for c in self.cands[i]:
            _, gR = self._hand(i, src, c)
            u = (gR @ self.sim.close_hand)[:2]
            u = u / np.linalg.norm(u)
            u2 = (D @ np.array([u[0], u[1], 0.0]))[:2]
            out["grasp_clearance" if not self.clear(i, src, u, st) else "placement_clearance" if not self.clear(i, tgt, u2, st) else "joint_margin"] += 1
        return out


# ----------------------------------------------------------------------------------------------------------- planners
def enumerate_plans(m, st, max_moves, k):
    """F047's search (same actions, same order, same move check), continued past the first sequence: up to k
    sequences of the shortest length that has any."""
    found = []

    def dfs(st, left, last, prefix):
        pend = m.unsat(st)
        if not pend:
            found.append(prefix)
            return
        if len(pend) > left:
            return
        m.budget()
        for i in pend + [j for j in range(m.n) if j not in pend]:
            if i == last:
                continue
            targets = [(m.goal[i], False)] if i in pend else []
            if len(pend) + (0 if i in pend else 1) <= left - 1:
                targets += [((b[0], b[1], st[i][2]), True) for b in m.near_first(i, st)]
            for tgt, buf in targets:
                cid = m.option(i, st, tgt)
                if cid is None:
                    continue
                dfs(m.apply(st, i, tgt), left - 1, i, prefix + [F._step(i, tgt, cid, buf)])
                if len(found) >= k:
                    return
    goal_state = tuple((*g, 0) for g in m.goal)
    if not all(m.body_clear(i, m.goal[i], goal_state) for i in range(m.n)):
        return [], "the goal configuration is not physically possible (objects would overlap)"
    try:
        for depth in range(len(m.unsat(st)), max_moves + 1):
            dfs(st, depth, None, [])
            if found:
                return found, None
        return [], "no feasible sequence within the move bound"
    except TimeoutError:
        return found, None if found else "planning budget"


def survival(m, st, steps, cal, key=0, n=N_MC):
    """Estimated probability that a sequence can be carried through: n sampled worlds. In each, every observed object
    is displaced by a perception error of the observer's level (none at L0), and every placement comes to rest at its
    target plus an execution error drawn from the calibration set (plus the perception error of the in-hand estimate).
    A sample survives when, at every move, the executor's own check (F047's move check on the scene as it then is)
    finds a grasp candidate. Samples are a fixed stream; no true pose is read."""
    r = np.random.default_rng([48, int(key)])
    ex, (sx, syaw) = np.asarray(cal["samples"], float), m.obs.sigma
    perc = lambda: np.array([sx, sx, syaw]) * F40._unit(r, 3)           # noqa: E731
    ok = 0
    for _ in range(n):
        world = [tuple(np.asarray(s[:3]) + perc()) + (0,) for s in st]
        alive = True
        for s in steps:
            i, tgt = s["object"], s["target"]
            if m.option(i, tuple(world), tgt) is None:
                alive = False
                break
            e = ex[r.integers(len(ex))] + perc()
            world[i] = (tgt[0] + e[0], tgt[1] + e[1], tgt[2] + e[2], 0)
        ok += alive
    return ok / n


def make_plan(m, method, st, max_moves=MAX_MOVES, cal=None):
    """nominal    F047's multi-step plan, unchanged (the first sequence the search finds)
    tolerance  the same search with every clearance widened by the calibrated placement-error bound per placed object
    empirical  the first K_PLANS sequences of the search, scored by `survival` in the search's order until one scores
               1; the highest score wins, the earlier sequence on a tie. It abstains only where nominal abstains."""
    m.nodes, m.t0, k0, t0 = 0, time.time(), m.ik_calls, time.time()
    base = "empirical" if method == "empirical_replan" else method
    m.margin_m = float(cal["bound_xy_m"]) if base == "tolerance" else 0.0
    if base in ("nominal", "tolerance"):
        p = F.plan_multistep(m, st, max_moves)
    else:
        plans, reason = enumerate_plans(m, st, max_moves, K_PLANS)
        if not plans:
            p = {"action": "ABSTAIN", "steps": None, "reason": reason}
        else:
            scores = []
            for q in plans:
                if scores and time.time() - t0 > SCORE_BUDGET_S:
                    break
                scores.append(survival(m, st, q, cal, key=m.t["seed"]))
                if scores[-1] >= 1.0:                                   # nothing later can beat it, and ties go to the earlier sequence
                    break
            best = int(np.argmax(scores))                               # argmax returns the first of equal scores
            p = {"action": "SELECT", "steps": plans[best], "scores": scores, "chosen": best, "sequences": len(plans)}
    p.update({"nodes": m.nodes, "ik_calls": m.ik_calls - k0, "planning_s": time.time() - t0, "max_moves": int(max_moves), "method": base})
    return p


# ----------------------------------------------------------------------------------------------------------- execution
def move(sim, m, i, est, tgt, cid, ctl_a, ctl_b, switch=None):
    """One pick-and-place of object i, believed to be at `est`, to `tgt`. Both skill requests are built from estimated
    poses; the record's errors are measured on the true scene afterwards (harness)."""
    o = m.objs[i]
    sim.activate(o)
    sim.set_destination({"xy": [float(tgt[0]), float(tgt[1])], "yaw": float(tgt[2] - est[2]), "radius_m": K35.REGION_RADIUS_M}, float(tgt[2]))
    c = next(c for c in sim.cands(expanded=True) if c["id"] == cid)
    with sim.believing(o, [est[0], est[1], m.rest_z[i]], K.rz(est[2])):
        sim.begin_cand(c)
    sim.cube0 = sim.true_pose(o)[0]                                     # harness: the monitor's 'object disturbed before the grasp' reference
    a, _ = sim.run_grasp(ctl_a(sim, i))
    rec = {"object": i, "name": o, "candidate": cid, "skill_a": {k: a[k] for k in ("steps", "stop", "stable_grasp", "pos_err_m")}, "steps": a["steps"], "complete": False}
    if a["stable_grasp"]:
        if switch is not None:
            switch()
        p, R = sim.eef()
        pos, yaw = m.obs.in_hand(i, p, R @ sim.close_hand, est[2])
        with sim.believing(o, pos, K.rz(yaw)):
            sim.begin_place()
        b, _ = sim.run_place(ctl_b(sim, i))
        rec["skill_b"] = {x: b[x] for x in ("success", "reason", "stop", "steps", "final_xy_err_m", "final_yaw_err_rad", "upright")}
        rec["steps"] += b["steps"] + K35.STABLE_HOLD_STEPS
        rec["complete"] = bool(b["success"])
        tp, tR = sim.true_pose(o)
        rec["achieved_minus_target"] = [float(tp[0] - tgt[0]), float(tp[1] - tgt[1]), float((_yaw(tR) - tgt[2] + np.pi) % (2 * np.pi) - np.pi)]
    rec["stop"] = a["stop"] or (rec.get("skill_b") or {}).get("stop")
    return rec


def run(sim, t, method, level, ctl_a, ctl_b, switch=None, cal=None, first_plan=None):
    """One episode under one planning method and observation level. F047's checked execution: the scene is observed
    before every move after the first, the move is verified on that observation and its grasp candidate chosen there;
    `empirical_replan` plans once more after a failed (not stopped) move or a refused one. `complete` needs every goal
    met in the TRUE final scene (harness)."""
    r0, _ = M.reset3(sim, t)
    rec = {"valid": bool(r0["valid"]), "method": method, "level": level, "reset_hash": r0["state_hash"], "moves": [], "plans": [], "steps": 0, "complete": False, "retries": 0, "refusals": []}
    if not rec["valid"]:
        return rec
    m = UModel(sim, t, Observer(sim, t, level))
    st = m.observe()
    plan = first_plan or make_plan(m, method, st, cal=cal)              # first_plan: this method's plan from the same reset and observation, already computed
    rec["plans"].append(plan)
    rec["perception_error_at_plan"] = [[float(a - b) for a, b in zip(e[:3], g[:3])] for e, g in zip(st, m.truth())]
    queue = list(plan["steps"] or [])
    if plan["action"] != "SELECT":
        rec["end"] = "abstain"
    while queue and "end" not in rec:
        s, why = queue.pop(0), None
        if rec["moves"]:
            st = m.observe()
        m.margin_m = 0.0                                                # the executor's check is the nominal one for every method
        cid = m.option(s["object"], st, s["target"]) if rec["moves"] else s["candidate"]
        if cid is None:
            why = "next move not feasible in the observed scene"
            rec["refusals"].append({"after_moves": len(rec["moves"]), "object": s["object"], "buffer": s["buffer"], "checks": m.diagnose(s["object"], st, s["target"])})
        else:
            mv = move(sim, m, s["object"], st[s["object"]], s["target"], cid, ctl_a, ctl_b, switch)
            mv["buffer"] = s["buffer"]
            rec["moves"].append(mv)
            rec["steps"] += mv["steps"]
            if mv["complete"]:
                continue
            if mv["stop"]:
                rec["end"] = "monitor stop"
                break
            why = "move failed"
        if method != "empirical_replan" or rec["retries"] >= MAX_RETRIES or sim.grasping():
            rec["end"] = why
            break
        rec["retries"] += 1
        st = m.observe()
        plan = make_plan(m, method, st, max(0, min(MAX_MOVES - len(rec["moves"]), (OFFICIAL_HORIZON - rec["steps"]) // PRED_STEPS_PER_MOVE)), cal=cal)
        plan["replan_after"] = why
        rec["plans"].append(plan)
        if plan["action"] != "SELECT":
            rec["end"] = "abstain after replanning"
            break
        queue = list(plan["steps"])
    truth = m.truth()
    rec["goals_met"] = [m.satisfied(i, truth) for i in range(m.n)]
    if "end" not in rec:
        rec["end"] = "complete" if all(rec["goals_met"]) else "plan executed, goals not met"
    rec["complete"] = bool(rec["end"] == "complete")
    rec["within_official_horizon"] = bool(rec["complete"] and rec["steps"] <= OFFICIAL_HORIZON)
    return rec


def compose(out, tasks, first=0, n=None, methods=None, level="L0", expert=False):
    """One episode per planning method; methods whose first plan is identical share an episode (empirical_replan runs
    its own when empirical's episode ended in something a replan could follow). The observation stream of a task does
    not depend on the method."""
    tasks, done = json.loads(Path(tasks).read_text())[first:None if n is None else first + n], X35._append(out, "id")
    methods, cal = list(METHODS) if methods is None else methods, calibration()
    sim, pol = EstSim(list(OBJECTS)), None
    cnt = {"n": 0, "seed": 0}
    if expert:
        ctl_a, ctl_b, switch = F.E3[0], F.E3[1], None
    else:
        import v2_f039_worker as W39
        pol = W39._client("joint_s1000", out)

        def ctl_a(s, i):
            cnt["n"] += 1
            pol.start(cnt["seed"] + cnt["n"], "reach_to_grasp")
            return pol
        ctl_b, switch = (lambda s, i: pol), (lambda: pol.switch("transport_and_place"))
    with open(out, "a") as f:
        for t in tasks:
            if t["id"] in done:
                continue
            rec, cache, h0 = {"id": t["id"], "seed": t["seed"], "kind": t["kind"], "level": level, "methods": {}}, {}, None
            for method in methods:
                cnt["n"], cnt["seed"] = 0, t["seed"] * 100
                r0, _ = M.reset3(sim, t)
                sig = p = None
                if r0["valid"]:
                    m = UModel(sim, t, Observer(sim, t, level))
                    p = make_plan(m, method, m.observe(), cal=cal)
                    sig = F.signature(p)
                    if sig in cache and not (method == "empirical_replan" and cache[sig].get("end") in ("move failed", "next move not feasible in the observed scene")):
                        rec["methods"][method] = {**cache[sig], "method": method, "shared_episode": True, "plans": [p] + cache[sig]["plans"][1:]}
                        continue
                e = run(sim, t, method, level, ctl_a, ctl_b, switch, cal=cal, first_plan=p)
                h0 = h0 or e["reset_hash"]
                e["reset_identical"] = bool(e["reset_hash"] == h0)
                rec["methods"][method] = e
                if sig is not None:
                    cache.setdefault(sig, e)
            f.write(json.dumps(rec, default=float) + "\n")
            f.flush()
            print(t["id"], level, {k: (v.get("end"), v.get("steps"), [(mv["object"], int(mv["buffer"])) for mv in v.get("moves", [])], (v["plans"][0].get("scores") or [None])[:4] if v.get("plans") else None, v.get("refusals"))
                                   for k, v in rec["methods"].items()}, flush=True)
    if pol is not None:
        pol.close()


def gen(out, first, per_kind):
    ts = [t for k, kind in enumerate(KINDS) for t in (F.task(first + 100 * k + i, kind) for i in range(per_kind)) if t is not None]
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(ts, indent=1) + "\n")
    print(len(ts), "tasks")


if __name__ == "__main__":
    cmd, a = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    if cmd == "gen":
        gen(a[0], int(a[1]), int(a[2]))
    elif cmd == "compose":
        kw = dict(x.split("=") for x in a if "=" in x)
        a = [x for x in a if "=" not in x]
        compose(a[0], a[1], int(a[2]), int(a[3]), methods=kw["methods"].split(",") if "methods" in kw else None, level=kw.get("level", "L0"), expert="expert" in a[4:])
    else:
        sys.exit(__doc__)
