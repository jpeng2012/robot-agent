#!/usr/bin/env python3
"""V2-F060 simulator side: DIAGNOSTIC ONLY. Nothing here is a controller. (V1 has unrelated files named f060*.)

  python v2_f060_worker.py diagnose <out.jsonl> <episodes.json> <first> <n> [rollouts=0]

`episodes.json`: [{"task": {...}, "level": "clean" | "nominal", "source": "<run>"}]. For each entry the UNCHANGED F059
episode (v2_f059_worker.run, condition `safe@<level>`, the frozen joint_s1000) is run once more. While it runs, read-only
taps copy, at every decision of the episode (a plan, a replan, an accepted move, a refused move):
  the state the controller decided on, the planner's obstacles, the true poses, and the simulator state.
The taps do not change a value the episode reads. After the episode has returned, each decision is examined on its copy:

  A  estimated state      the episode's own model and state (must reproduce the recorded decision: `consistent`)
  B1 oracle poses         the episode's own model (estimated sizes, estimated obstacles, same candidates and constraints)
                          with only the task objects' poses replaced by the true ones
  B2 oracle scene         F052's harness model of the true scene (true poses, true sizes, the true extra object)
  B3 oracle sizes         that harness model (true sizes, true extra object) on the ESTIMATED poses: with B1, the two
                          halves of the difference between A and B2
  C  reference            (terminal planning failures) the scripted experts execute, in the simulator, from the exact
                          simulator state of the decision: the refused move with every grasp candidate in turn, and
                          the sequences the planner returns on the true scene. Independent of the planner's geometric
                          model: an execution either completes without a monitor stop or it does not.
  completeness            (terminal failures with no plan on the true scene) the SAME search with one setting changed
                          at a time (move bound, grid of temporary placements, body gap, joint margin, minimum carry);
                          a sequence found this way counts only if the scripted experts execute it.
  propagation             (refused moves) the refused move checked on the states of a chain: as planned; the true
                          scene at the plan with the planned placements; the same with each moved object where its
                          move actually left it; the true scene now (after any harness event or disturbance); the
                          estimate now.
Ground truth is used for these records only; the episode never receives it."""
import contextlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import v2_f059_worker as W59  # noqa: E402

W58 = W59.W58
W57, W55, F52, H, G, K, M = W58.W57, W58.W55, W58.F52, W58.H, W58.G, W58.K, W58.M
S37, K35 = G.S37, H.K35
OFFICIAL_HORIZON = W57.OFFICIAL_HORIZON
DISTURBED_M = 0.010                                                     # reference: another object moved by more than this during an execution is reported
FINE_X, FINE_Y = np.linspace(-0.04, 0.10, 5), np.linspace(-0.15, 0.15, 13)     # completeness: F047's grid of temporary placements at half the spacing
VARIANTS = {                                                            # completeness: one setting of the same search changed at a time
    "moves_4": {"max_moves": "max"},                                   # F047's bound of four moves from here, whatever was already spent
    "fine_grid": {"grid": True},
    "body_gap_0": {"gap": 0.0},
    "joint_margin_0": {"margin": 0.0},
    "min_carry_2cm": {"carry": 0.02},
    "all": {"max_moves": "max", "grid": True, "gap": 0.0, "margin": 0.0, "carry": 0.02},
}
MAX_SEQUENCES = 3                                                       # reference: at most this many distinct sequences are executed per decision


def _f(x):
    return [float(v) for v in x]


def _state(sim):
    return np.array(sim.env.sim.get_state().flatten(), float)


def _put(sim, flat):
    sim.env.sim.set_state_from_flattened(np.asarray(flat, float))
    sim.env.sim.forward()


def _truth(sim, t):
    out = []
    for o in t["objects"]:
        p, R = sim.true_pose(o)
        out.append([float(p[0]), float(p[1]), float(G._yaw(R))])
    d = None
    if t.get("distractor"):
        o = t["distractor"]["object"]
        p, h = sim.true_pose(o)[0], sim.half[o]
        d = [float(p[0]), float(p[1]), float(np.hypot(h[0], h[1]))]
    return out, d


class Tap:
    """Read-only copies of what the episode decided on. `points` in the order of the decisions."""

    def __init__(self, sim, t):
        self.sim, self.t, self.points, self.m, self.in_plan, self.last, self.queue, self.origin = sim, t, [], None, False, None, [], None

    def point(self, kind, m, **kw):
        truth, extra = _truth(self.sim, self.t)
        p = {"kind": kind, "truth": truth, "true_extra": extra, "obstacles": [_f(o) for o in getattr(m._f052, "obstacles", [])], "sim": _state(self.sim), "origin": self.origin, **kw}
        self.points.append(p)
        return p

    @contextlib.contextmanager
    def installed(self):
        plan0, option0, diagnose0, move0, tap = G.make_plan, G.UModel.option, G.UModel.diagnose, H.move, self

        def make_plan(m, cond, st, max_moves=G.MAX_MOVES):
            if isinstance(m.obs, G.Observer):                           # the harness's model of the true scene: not a decision of the episode
                return plan0(m, cond, st, max_moves=max_moves)
            tap.m, tap.in_plan = m, True
            try:
                p = plan0(m, cond, st, max_moves=max_moves)
            finally:
                tap.in_plan = False
            pt = tap.point("plan", m, st=[_f(s) for s in st], max_moves=int(max_moves), action=p["action"], reason=p.get("reason"), steps=json.loads(json.dumps(p["steps"])), nodes=p["nodes"],
                           remaining=json.loads(json.dumps(tap.queue)))
            if p["action"] == "SELECT":
                tap.queue, tap.origin = json.loads(json.dumps(p["steps"])), len(tap.points) - 1
                pt["origin"] = tap.origin
            return p

        def option(self, i, st, tgt, checked=True):
            r = option0(self, i, st, tgt, checked)
            if self is tap.m and not tap.in_plan:
                tap.last = (int(i), [_f(s) for s in st], _f(tgt), r)
            return r

        def diagnose(self, i, st, tgt):
            r = diagnose0(self, i, st, tgt)
            if self is tap.m:
                st_l = [_f(s) for s in st]
                if not (tap.points and tap.points[-1]["kind"] == "refusal" and tap.points[-1]["st"] == st_l):
                    tap.point("refusal", self, object=int(i), st=st_l, target=_f(tgt), checks=r, remaining=json.loads(json.dumps(tap.queue)))
            return r

        def move(sim, m, i, est, tgt, cid, *a, **kw):
            if m is not tap.m:
                return move0(sim, m, i, est, tgt, cid, *a, **kw)
            st = tap.last[1] if tap.last and tap.last[0] == i and tap.last[3] == cid and np.allclose(tap.last[2], tgt) else tap.points[tap.origin]["st"]
            pt = tap.point("move", m, object=int(i), st=st, target=_f(tgt), candidate=cid, remaining=json.loads(json.dumps(tap.queue)))
            if tap.queue and tap.queue[0]["object"] == i:
                tap.queue.pop(0)
            mv = move0(sim, m, i, est, tgt, cid, *a, **kw)
            pt["truth_after"], pt["true_extra_after"] = _truth(sim, tap.t)
            pt["outcome"] = {k: mv.get(k) for k in ("complete", "grasped", "stop", "xy_err_m", "achieved_minus_intended", "steps")}
            return mv
        G.make_plan, G.UModel.option, G.UModel.diagnose, H.move = make_plan, option, diagnose, move
        try:
            yield self
        finally:
            G.make_plan, G.UModel.option, G.UModel.diagnose, H.move = plan0, option0, diagnose0, move0


# ------------------------------------------------------------------------------------------------- the planner's test
def _pair(d, u, v, ri, rj):
    body = float(np.linalg.norm(d)) - (ri + rj + M.BODY_GAP_M)
    hand = max(abs(float(d @ u)) - (M.FINGER_REACH_M + rj), abs(float(d @ v)) - (M.HAND_HALF_M + rj))
    return body, hand


def clear_slack(m, i, centre, u, st):
    """The planner's clearance test as a distance: >= 0 exactly when `m.clear` passes. Also which neighbour and which
    part (body or hand) is nearest to failing."""
    v, c, best = np.array([-u[1], u[0]]), np.asarray(centre[:2], float), (np.inf, None, None)
    for j in range(m.n):
        if j != i:
            b, h = _pair(np.asarray(st[j][:2]) - c, u, v, m.rad[i], m.rad[j])
            for s, part in ((b, "body"), (h, "hand")):
                if s < best[0]:
                    best = (s, m.objs[j], part)
    for x, y, r in getattr(m._f052, "obstacles", []):
        b, h = _pair(np.array([x, y]) - c, u, v, m.rad[i], r)
        for s, part in ((b, "body"), (h, "hand")):
            if s < best[0]:
                best = (s, "extra", part)
    return best


def move_slack(m, i, st, tgt, joint=True):
    """Every check of `m.option` for moving object i to tgt, per grasp candidate, as margins (metres, radians)."""
    src = st[i]
    out = {"carry_m": float(np.hypot(tgt[0] - src[0], tgt[1] - src[1]) - K35.MIN_TRANSPORT_M), "candidates": []}
    D = K.rz(tgt[2] - src[2])
    for c in m.cands[i]:
        _, gR = m._hand(i, src, c)
        u = (gR @ m.sim.close_hand)[:2]
        u = u / np.linalg.norm(u)
        u2 = (D @ np.array([u[0], u[1], 0.0]))[:2]
        g, p = clear_slack(m, i, src, u, st), clear_slack(m, i, tgt, u2, st)
        e = {"id": c["id"], "grasp_m": float(g[0]), "grasp_by": [g[1], g[2]], "place_m": float(p[0]), "place_by": [p[1], p[2]]}
        if joint:
            e["joint_rad"] = float(m.margin(i, src, tgt, c) - S37.CHAIN_MARGIN_RAD)
        out["candidates"].append(e)
    ok = [min(e["grasp_m"], e["place_m"]) for e in out["candidates"] if not joint or e["joint_rad"] >= 0]
    out["geometry_m"] = float(max(ok)) if ok else None                  # the best candidate's worst clearance among those the joints allow
    out["geometry_any_m"] = float(max(min(e["grasp_m"], e["place_m"]) for e in out["candidates"])) if out["candidates"] else None
    out["feasible"] = bool(out["carry_m"] >= 0 and ok and max(ok) >= 0)
    return out


def _with_flags(truth, st):
    return tuple((x, y, yaw, int(s[3]) if len(s) > 3 else 0) for (x, y, yaw), s in zip(truth, st))


def _apply(st, steps):
    st = [tuple(s) for s in st]
    for s in steps:
        st[s["object"]] = (float(s["target"][0]), float(s["target"][1]), float(s["target"][2]), 1)
    return tuple(st)


def _plan(m, st, max_moves):
    if max_moves < 1:
        return {"action": "ABSTAIN", "reason": "no move left in the horizon", "steps": None, "max_moves": int(max_moves)}
    p = G.make_plan(m, "nominal", st, max_moves=max_moves)
    return {k: p.get(k) for k in ("action", "reason", "steps", "nodes", "max_moves")}


def _continues(m, st, queue):
    """Would the rest of the current plan pass the planner's test from `st`, each move on the state the earlier ones predict?"""
    st = tuple(tuple(s) for s in st)
    for k, s in enumerate(queue):
        if m.option(s["object"], st, tuple(s["target"])) is None:
            return {"feasible": False, "fails_at": k}
        st = m.apply(st, s["object"], tuple(s["target"]))
    return {"feasible": True, "fails_at": None}


@contextlib.contextmanager
def _setting(hm, v):
    old = (M.BODY_GAP_M, S37.CHAIN_MARGIN_RAD, K35.MIN_TRANSPORT_M, hm.buffers)
    try:
        if "gap" in v:
            M.BODY_GAP_M = v["gap"]
        if "margin" in v:
            S37.CHAIN_MARGIN_RAD = v["margin"]
        if "carry" in v:
            K35.MIN_TRANSPORT_M = v["carry"]
        if v.get("grid"):
            a = hm.t.get("area") or [list(G.F.BOX[0]), list(G.F.BOX[1])]
            hm.buffers = [(float(x), float(y)) for x in FINE_X for y in FINE_Y if a[0][0] <= x <= a[0][1] and a[1][0] <= y <= a[1][1]]
        yield
    finally:
        M.BODY_GAP_M, S37.CHAIN_MARGIN_RAD, K35.MIN_TRANSPORT_M, hm.buffers = old


def _true_model(sim, t, extra=None):
    """F052's harness model of the true scene (F52._on_truth's construction); `extra`: the extra object as it stood at another time."""
    sim.set_geometry(None)
    hm = G.UModel(sim, t, G.Observer(sim, t, "L0"))
    F52._obstacles(hm, sim, t, None)
    if extra is not None:
        hm._f052.obstacles = [tuple(extra)]
    return hm


# ---------------------------------------------------------------------------------------------------------- reference
def execute_move(sim, t, flat, i, tgt, cid, ctl):
    """Reference: the scripted experts carry object i to tgt with candidate `cid` from simulator state `flat`, on true poses."""
    _put(sim, flat)
    hm = _true_model(sim, t)
    before, _ = _truth(sim, t)
    try:
        mv = H.move(sim, hm, i, hm.truth()[i], tuple(tgt), cid, ctl[0], ctl[1], None, mode="propagate", level="L0")
    except Exception as e:                                              # e.g. the kinematics of this candidate do not converge
        return {"candidate": cid, "error": repr(e)[:200], "ok": False}
    after, _ = _truth(sim, t)
    shift = max([float(np.hypot(after[j][0] - before[j][0], after[j][1] - before[j][1])) for j in range(len(before)) if j != i] or [0.0])
    return {"candidate": cid, "complete": bool(mv["complete"]), "grasped": bool(mv["grasped"]), "stop": mv["stop"], "xy_err_m": mv.get("xy_err_m"), "steps": int(mv["steps"]), "others_moved_m": shift,
            "ok": bool(mv["complete"] and not mv["stop"]), "clean": bool(mv["complete"] and not mv["stop"] and shift <= DISTURBED_M)}


def execute_sequence(sim, t, flat, steps, ctl, setting):
    """Reference: the scripted experts execute `steps` from `flat`. As the oracle condition of the episode: before each
    move the true scene is read and the move is checked on it (under the same `setting` the sequence was found with).
    No harness event is injected."""
    _put(sim, flat)
    out = {"moves": [], "steps": 0, "end": None}
    for s in steps:
        hm = _true_model(sim, t)
        i, tgt = s["object"], tuple(s["target"])
        with _setting(hm, setting):
            cid = hm.option(i, hm.truth(), tgt)
        if cid is None:
            out["end"] = "refused on the true scene"
            break
        try:
            mv = H.move(sim, hm, i, hm.truth()[i], tgt, cid, ctl[0], ctl[1], None, mode="propagate", level="L0")
        except Exception as e:
            out["end"] = "error: " + repr(e)[:160]
            break
        out["moves"].append({"object": i, "candidate": cid, "complete": bool(mv["complete"]), "grasped": bool(mv["grasped"]), "stop": mv["stop"], "xy_err_m": mv.get("xy_err_m"), "steps": int(mv["steps"])})
        out["steps"] += int(mv["steps"])
        if mv["stop"] or not mv["grasped"]:
            out["end"] = "monitor stop" if mv["stop"] else "no grasp"
            break
    hm = _true_model(sim, t)
    truth = hm.truth()
    out["goals_met"] = [bool(hm.satisfied(j, truth)) for j in range(hm.n)]
    out["end"] = out["end"] or ("complete" if all(out["goals_met"]) else "executed, goals not met")
    out["complete"] = bool(out["end"] == "complete")
    return out


# ----------------------------------------------------------------------------------------------------------- analysis
def analyse(sim, t, tap, rec, ctl, rollouts=True):
    m, pts, out = tap.m, tap.points, []
    terminal = len(pts) - 1 if pts and rec.get("end") in ("abstain", "next move not feasible in the observed scene") else None
    steps_at, done = [], 0
    for p in pts:                                                       # steps spent when the decision was taken (overview steps are in the episode record)
        steps_at.append(done)
        if p["kind"] == "move":
            done += int((p.get("outcome") or {}).get("steps") or 0)
    for k, p in enumerate(pts):
        d = {key: p[key] for key in p if key != "sim"}
        d["index"], d["terminal"], d["move_steps_before"] = k, bool(k == terminal), steps_at[k]
        _put(sim, p["sim"])
        m._f052.obstacles = [tuple(o) for o in p["obstacles"]]
        st = tuple(tuple(s) for s in p["st"])
        st_t = _with_flags(p["truth"], st)
        if p["kind"] == "plan":
            a = _plan(m, st, p["max_moves"])
            d["A"] = {"action": a["action"], "reason": a.get("reason")}
            d["consistent"] = bool(a["action"] == p["action"] and G.F.signature({"action": a["action"], "steps": a["steps"]}) == G.F.signature({"action": p["action"], "steps": p["steps"]}))
            b1 = _plan(m, st_t, p["max_moves"])
            d["B1"] = {**b1, "same_sequence": bool(G.F.signature(b1) == G.F.signature(p))}
            hm = _true_model(sim, t)
            b2 = _plan(hm, hm.truth(), p["max_moves"])
            d["B2"] = {**b2, "same_sequence": bool(G.F.signature(b2) == G.F.signature(p))}
            b3 = _plan(hm, st, p["max_moves"])
            d["B3"] = {**b3, "same_sequence": bool(G.F.signature(b3) == G.F.signature(p))}
            if p["action"] != "SELECT":
                d["goal_configuration_clear"] = {"A": bool(all(m.body_clear(i, m.goal[i], tuple(m.goal)) for i in range(m.n))), "B2": bool(all(hm.body_clear(i, hm.goal[i], tuple(hm.goal)) for i in range(hm.n)))}
                d["direct_moves"] = {"A": [move_slack(m, i, st, m.goal[i]) for i in m.unsat(st)], "B1": [move_slack(m, i, st_t, m.goal[i]) for i in m.unsat(st_t)], "B2": [move_slack(hm, i, hm.truth(), hm.goal[i]) for i in hm.unsat(hm.truth())]}
                d["unsatisfied"] = {"A": m.unsat(st), "B1": m.unsat(st_t), "B2": hm.unsat(hm.truth())}
        else:
            i, tgt = p["object"], tuple(p["target"])
            a = move_slack(m, i, st, tgt)
            cid = m.option(i, st, tgt)
            d["A"] = {"option": cid, **a}
            d["consistent"] = bool((cid is None) == (p["kind"] == "refusal")) and bool((cid is not None) == a["feasible"])
            d["B1"] = {"option": m.option(i, st_t, tgt), **move_slack(m, i, st_t, tgt)}
            hm = _true_model(sim, t)
            d["B2"] = {"option": hm.option(i, hm.truth(), tgt), **move_slack(hm, i, hm.truth(), tgt)}
            d["B3"] = {"option": hm.option(i, st, tgt), **move_slack(hm, i, st, tgt)}
            d["pose_error"] = [{"xy_m": float(np.hypot(st[j][0] - p["truth"][j][0], st[j][1] - p["truth"][j][1])), "yaw_rad": float(abs((st[j][2] - p["truth"][j][2] + np.pi) % (2 * np.pi) - np.pi))} for j in range(m.n)]
            d["radius"] = {"A": _f(m.rad), "B2": _f(hm.rad)}
        if p["kind"] == "refusal":
            first = not any(q["kind"] == "refusal" for q in pts[:k])
            spent = int(rec["plans"][-1]["replan"]["steps"]) if first and rec["plans"] and "replan" in rec["plans"][-1] else int(rec["steps"])     # a refusal after the one replan ends the episode
            left = int(min(G.MAX_MOVES, (OFFICIAL_HORIZON - spent) // G.PRED_STEPS_PER_MOVE))
            d["moves_left"] = left
            d["replan"] = {"A": _plan(m, st, left), "B1": _plan(m, st_t, left), "B2": _plan(hm, hm.truth(), left), "B3": _plan(hm, st, left)}
            d["rest_of_plan"] = {"A": _continues(m, st, p["remaining"]), "B1": _continues(m, st_t, p["remaining"]), "B2": _continues(hm, hm.truth(), p["remaining"])}
            d["chain"] = _chain(sim, t, m, pts, k, p)
        if k == terminal:
            hm = _true_model(sim, t)
            left = d["moves_left"] if p["kind"] == "refusal" else p["max_moves"]
            base = d["replan"]["B2"] if p["kind"] == "refusal" else d["B2"]
            found, d["completeness"] = [("as deployed", {}, base)] if base["action"] == "SELECT" else [], {}
            if base["action"] != "SELECT":
                for name, v in VARIANTS.items():
                    _put(sim, p["sim"])
                    with _setting(hm, v):
                        r = _plan(hm, hm.truth(), G.MAX_MOVES if v.get("max_moves") == "max" else left)
                    d["completeness"][name] = r
                    if r["action"] == "SELECT":
                        found.append((name, v, r))
            if rollouts:
                d["reference"] = {"sequences": [], "move": None}
                seen = set()
                for name, v, r in found:
                    sig = G.F.signature(r)
                    if sig in seen or len(seen) >= MAX_SEQUENCES:
                        continue
                    seen.add(sig)
                    d["reference"]["sequences"].append({"found_with": name, "planned_moves": len(r["steps"]), **execute_sequence(sim, t, p["sim"], r["steps"], ctl, v)})
                if p["kind"] == "refusal":
                    tries = [execute_move(sim, t, p["sim"], p["object"], p["target"], c["id"], ctl) for c in hm.cands[p["object"]]]     # every candidate: the planner's test on the true scene is compared candidate by candidate
                    again = execute_move(sim, t, p["sim"], p["object"], p["target"], tries[0]["candidate"], ctl)
                    d["reference"]["move"] = {"tries": tries, "ok": bool(any(x["ok"] for x in tries)), "clean": bool(any(x.get("clean") for x in tries)),
                                              "repeatable": bool(again.get("ok") == tries[0].get("ok") and again.get("steps") == tries[0].get("steps"))}     # the same execution from the same copied state
                _put(sim, p["sim"])
        out.append(d)
    return out


def _chain(sim, t, m, pts, k, p):
    """The refused move on the states of the chain of the module text. `origin`: the plan the move belongs to."""
    i, tgt, o = p["object"], tuple(p["target"]), pts[p["origin"]]
    made = [q for q in pts[p["origin"]:k] if q["kind"] == "move"]
    placed = [{"object": q["object"], "target": q["target"]} for q in made]
    out = {"moves_made_since_the_plan": len(made)}
    m._f052.obstacles = [tuple(x) for x in o["obstacles"]]
    out["as_planned"] = m.option(i, _apply(tuple(tuple(s) for s in o["st"]), placed), tgt) is not None
    m._f052.obstacles = [tuple(x) for x in p["obstacles"]]
    hm = _true_model(sim, t, o["true_extra"])
    out["true_initial_with_planned_placements"] = hm.option(i, _apply(tuple((x, y, yaw, 0) for x, y, yaw in o["truth"]), placed), tgt) is not None
    if made:
        st = [tuple(x) + (0,) for x in o["truth"]]
        for q in made:                                                  # each moved object where its move actually left it; everything else as it truly stood at the plan
            st[q["object"]] = tuple(q["truth_after"][q["object"]]) + (0,)
        out["true_initial_with_actual_placements"] = hm.option(i, tuple(st), tgt) is not None
        out["placement_error_m"] = [float(np.hypot(q["truth_after"][q["object"]][0] - q["target"][0], q["truth_after"][q["object"]][1] - q["target"][1])) for q in made]
        out["moved_since_by_m"] = [float(np.hypot(p["truth"][j][0] - made[-1]["truth_after"][j][0], p["truth"][j][1] - made[-1]["truth_after"][j][1])) for j in range(m.n)]
    hm = _true_model(sim, t)
    out["true_now"] = hm.option(i, hm.truth(), tgt) is not None
    out["estimate_now"] = False
    return out


def diagnose(out, episodes, first, n, rollouts=True):
    eps, done, sims = json.loads(Path(episodes).read_text())[first:first + n], H.X35._append(out, "key"), {}
    ctl_a, ctl_b, switch, pol = H._controllers(out, False)
    sa, sb, _, _ = H._controllers(out, True)
    with open(out, "a") as f:
        for e in eps:
            t, key = e["task"], f"{e['task']['id']}@{e['level']}"
            if key in done:
                continue
            sim = W55._sim_for(t, sims)
            ctl_a.seed = t["seed"] * 100
            ctl_a.cnt["n"] = 0
            tap = Tap(sim, t)
            with tap.installed():
                rec = W59.run(sim, t, f"safe@{e['level']}", ctl_a, ctl_b, switch)
            t0 = time.time()
            pts = analyse(sim, t, tap, rec, (sa, sb), rollouts) if tap.m is not None else []
            f.write(json.dumps({"key": key, "id": t["id"], "seed": t["seed"], "kind": t["kind"], "set": t.get("set"), "level": e["level"], "source": e.get("source"), "episode": rec, "points": pts,
                                "diagnostic_s": time.time() - t0}, default=float) + "\n")
            f.flush()
            print(key, rec.get("end"), rec.get("steps"), len(rec.get("moves", [])), [(p["kind"], p.get("consistent")) for p in pts], round(time.time() - t0), flush=True)
    if pol is not None:
        pol.close()


if __name__ == "__main__":
    import v2_f052_study  # noqa: F401  (registers the perturbation settings)
    cmd, a = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    kw = dict(x.split("=", 1) for x in a if "=" in x)
    a = [x for x in a if "=" not in x]
    if cmd == "diagnose":
        diagnose(a[0], a[1], int(a[2]), int(a[3]), rollouts=kw.get("rollouts", "1") == "1")
    else:
        sys.exit(__doc__)
