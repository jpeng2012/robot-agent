"""ATT3-P1b host planning: a validated intervention output applied to the DEPLOYED planning model (CPU; numpy through
the model; never the simulator state or truth).

  view_from_model    the agent-facing view (p1b_interface) from the deployed model at a decision
  extend_candidates  generated candidates (built with the deployed generator's constructor) and an order
  search             the deployed planner's search (F047 `plan_multistep`) and B1's partial search (`p1a_plan`), with
                     the extra targets added after the deployed ones; with no extras both are the deployed searches
                     (equivalence tests in tests/test_m10_att3_p1b.py)
  check_queue        an explicit queue, move by move, with the deployed move check
  decide             one decision: declined, queue, full search, then (if asked) partial search
  snapshot / model_from_snapshot / plan_check
                     the agent's `plan_check` tool: the deployed UModel and obstacle overlay rebuilt from a snapshot
                     exported at the capture (estimate only); the joint margin is read from the snapshot's kinematics
                     cache and otherwise reported NOT VERIFIED (the host has no kinematics model; decision D11)
Every move is accepted only through the model's own `option` (clearance, body gap, joint margin, carry), unchanged."""
import copy
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
for p in (ROOT, HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import p1b_interface as I  # noqa: E402

FULL, PARTIAL, QUEUE, DECLINED = "full", "partial", "queue", "declined"


# ------------------------------------------------------------------ view
def _geometry(bench, key):
    o = bench.OBJECTS[key]
    h = [float(x) for x in bench.half_extents(key)]
    return o["shape"], h


def view_from_model(m, st, left, steps_spent, site, refused=None, bench=None, geometry=None):
    """The decision view. `geometry`: {object name: (shape, half extents)} (tests); else the deployed generator's
    table at the simulator's current key (the estimated geometry in perception conditions)."""
    assert site in I.SITES
    objs = []
    for i, o in enumerate(m.objs):
        if geometry is not None:
            shape, half = geometry[o]
        else:
            shape, half = _geometry(bench, m.sim.key(o))
        objs.append({"index": i, "name": o, "shape": "cylinder" if shape == "cylinder" else "box", "half_m": [float(x) for x in half],
                     "radius_m": float(m.rad[i]), "pose": [float(x) for x in st[i][:3]], "placed": int(st[i][3]) if len(st[i]) > 3 else 0,
                     "goal": [float(x) for x in m.goal[i]], "satisfied_on_estimate": bool(m.satisfied(i, st)),
                     "candidates": [{"id": c["id"], "family": c.get("family"), "axis_deg": round(math.degrees(c["axis"]), 6), "flip": int(c["flip"]),
                                     "offset_m": float(c["offset_m"]), "height_m": float(c["height_m"]), "tilt_deg": round(math.degrees(c["tilt_rad"]), 6)} for c in m.cands[i]]})
    v = {"schema": I.VIEW_SCHEMA, "site": site, "frame": I.FRAME, "objects": objs,
         "obstacles": [[float(x) for x in ob] for ob in getattr(getattr(m, "_f052", None), "obstacles", [])],
         "area": m.t.get("area") if isinstance(getattr(m, "t", None), dict) else None, "buffers": [[float(b[0]), float(b[1])] for b in m.buffers],
         "moves_left": int(left), "steps_spent": int(steps_spent),
         "refused": None if refused is None else {"object": int(refused[0]), "target": [float(x) for x in refused[1]]},
         "check_constants": dict(I.CHECK_CONSTANTS),
         "envelope": {"skill_a_height_m": list(I.SKILL_A_HEIGHT_M), "skill_a_tilt_deg": 12.0, "goal_radius_m": I.REGION_RADIUS_M,
                      "goal_yaw_tol_deg": 15.0, "buffer_yaw_change_deg": 30.0, "offsets": "not allowed"}}
    I.assert_runtime_only(v, "view")
    return I.seal(v)


# ------------------------------------------------------------------ candidates
PHYS_TOL = 1e-9


def physical(c):
    """The physical grasp tuple of a candidate (what planning, the joint cache and dispatch depend on)."""
    return (round(float(c["axis"]), 9), int(c["flip"]), round(float(c["offset_m"]), 9), round(float(c["height_m"]), 9), round(float(c["tilt_rad"]), 9))


def build_candidates(bench, specs, existing):
    """Generated candidates per object index, built with the deployed generator's constructor (`_cand`), offset 0,
    marked `p1b`. Identity is exact (remediation R-13): a generated candidate whose id equals an existing or another
    generated candidate's id is skipped only if its physical tuple is identical (it IS that candidate); an id shared by
    two different physical tuples raises InterfaceError (refused, never silently merged)."""
    out, have = {}, {i: {c["id"]: physical(c) for c in cs} for i, cs in existing.items()}
    for s in specs:
        c = bench._cand("tilt" if abs(s["tilt_deg"]) > 0 else "yaw", math.radians(s["axis_deg"]), s["flip"], 0.0, s["height_m"], math.radians(s["tilt_deg"]))
        c["p1b"] = True
        seen = have.setdefault(s["object"], {})
        if c["id"] in seen:
            if any(abs(a - b) > PHYS_TOL for a, b in zip(seen[c["id"]], physical(c))):
                raise I.InterfaceError(f"candidate id {c['id']} of object {s['object']} would name two different physical grasps")
            continue
        seen[c["id"]] = physical(c)
        out.setdefault(s["object"], []).append(c)
    return out


def extend_candidates(lists, extra, order):
    """New lists: `order` first (existing ids, in that order), then the other existing ones in their order, then the
    generated ones. The deployed lists are not modified."""
    out = []
    for i, cs in enumerate(lists):
        first = order.get(str(i), [])
        by = {c["id"]: c for c in cs}
        out.append([by[k] for k in first] + [c for c in cs if c["id"] not in first] + [dict(c) for c in extra.get(i, [])])
    return out


# ------------------------------------------------------------------ search (the deployed search with extra targets)
def _step(i, tgt, cid, buffer):
    return {"object": int(i), "target": [float(x) for x in tgt], "candidate": cid, "buffer": bool(buffer)}


def _extra(targets):
    goals, bufs = {}, {}
    for t in targets:
        (goals if t["kind"] == "goal" else bufs).setdefault(t["object"], []).append((t["x"], t["y"], t["yaw"]))
    return goals, bufs


def yaw_ok(m, y0, st, i, tgt, buf):
    """Skill B's yaw envelope for one move of a SEQUENCE: the requested yaw change from the predicted state is at most
    30 deg for a temporary placement, and for a goal move at most max(30 deg, the deployed goal move's change from the
    decision pose y0). Every deployed move passes (buffers keep the yaw; a goal move from the decision yaw is the
    deployed one), so the deployed searches are unchanged."""
    ch = abs(I.wrap(float(tgt[2]) - float(st[i][2])))
    lim = I.DEST_YAW_RAD if buf else max(I.DEST_YAW_RAD, abs(I.wrap(float(m.goal[i][2]) - float(y0[i]))))
    return ch <= lim + I.EPS


def _moves(m, st, i, pend, buffers_ok, goals, bufs, y0):
    out = ([(m.goal[i], False)] + [(g, False) for g in goals.get(i, [])]) if i in pend else []
    if buffers_ok:
        out += [((b[0], b[1], st[i][2]), True) for b in m.near_first(i, st)] + [(b, True) for b in bufs.get(i, [])]
    return [(t, b) for t, b in out if yaw_ok(m, y0, st, i, t, b)]


def satisfied_set(m, st):
    return frozenset(i for i in range(m.n) if m.satisfied(i, st))


def full_search(m, st, max_moves, targets=()):
    """F047 `plan_multistep` with the extra targets after the deployed ones (same order otherwise)."""
    goals, bufs = _extra(targets)
    y0 = [s[2] for s in st]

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
            for tgt, buf in _moves(m, st, i, pend, len(pend) + (0 if i in pend else 1) <= left - 1, goals, bufs, y0):
                cid = m.option(i, st, tgt)
                if cid is None:
                    continue
                rest = dfs(m.apply(st, i, tgt), left - 1, i)
                if rest is not None:
                    return [_step(i, tgt, cid, buf)] + rest
        return None
    if not goals:                                                       # the deployed pre-check (only with the deployed goals)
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


def partial_search(m, st, max_moves, targets=()):
    """B1's partial search (p1a_plan.partial_search) with the extra targets after the deployed ones."""
    goals, bufs = _extra(targets)
    y0 = [s[2] for s in st]
    s0 = satisfied_set(m, st)
    best = {"key": None, "steps": None}
    info = {"budget_stop": False, "leaves": 0}

    def consider(steps, stf, parked):
        if parked or not steps:
            return
        sat = satisfied_set(m, stf)
        if not s0 <= sat or len(sat) <= len(s0):
            return
        info["leaves"] += 1
        k = (len(sat), -len(steps))
        if best["key"] is None or k > best["key"]:
            best.update(key=k, steps=list(steps))

    def dfs(st, left, last, steps, parked):
        consider(steps, st, parked)
        if left <= 0:
            return
        m.budget()
        pend = list(m.unsat(st))
        for i in pend + [j for j in range(m.n) if j not in pend]:
            if i == last:
                continue
            for tgt, buf in _moves(m, st, i, pend, left >= 2, goals, bufs, y0):
                cid = m.option(i, st, tgt)
                if cid is None:
                    continue
                p2 = (parked | {i}) if buf else (parked - {i})
                if len(p2) > left - 1:
                    continue
                dfs(m.apply(st, i, tgt), left - 1, i, steps + [_step(i, tgt, cid, buf)], p2)
    try:
        for depth in range(1, int(max_moves) + 1):
            dfs(st, depth, None, [], frozenset())
    except TimeoutError:
        info["budget_stop"] = True
    return best["steps"], {**info, "satisfied_before": sorted(s0), "satisfied_after": None if best["key"] is None else best["key"][0]}


def check_queue(m, st, queue):
    """An explicit queue: every move must pass the deployed move check in the state the earlier moves predict; the
    end state must keep every goal satisfied at the decision, add one, and leave no object on a temporary placement."""
    s0, steps, parked, y0 = satisfied_set(m, st), [], set(), [s[2] for s in st]
    for k, q in enumerate(queue):
        i, tgt, buf = q["object"], (q["x"], q["y"], q["yaw"]), q["kind"] == "buffer"
        if not yaw_ok(m, y0, st, i, tgt, buf):
            return {"action": "ABSTAIN", "steps": None, "reason": f"queue move {k} needs a yaw change outside Skill B's envelope from the predicted state"}
        m.budget()
        cid = m.option(i, st, tgt)
        if cid is None:
            diag = m.diagnose(i, st, tgt) if hasattr(m, "diagnose") else None
            return {"action": "ABSTAIN", "steps": None, "reason": f"queue move {k} is not feasible on the estimate", "checks": diag}
        steps.append(_step(i, tgt, cid, buf))
        st = m.apply(st, i, tgt)
        parked = (parked | {i}) if buf else (parked - {i})
    sat = satisfied_set(m, st)
    if parked:
        return {"action": "ABSTAIN", "steps": None, "reason": "the queue leaves an object on a temporary placement"}
    if not s0 <= sat:
        return {"action": "ABSTAIN", "steps": None, "reason": "the queue would leave a goal satisfied at the decision unsatisfied"}
    if len(sat) <= len(s0):
        return {"action": "ABSTAIN", "steps": None, "reason": "the queue adds no goal"}
    return {"action": "SELECT", "steps": steps}


def _end(m, st, steps):
    for s in steps or []:
        st = m.apply(st, s["object"], tuple(s["target"]))
    return st


def decide(m, st, left, out):
    """The decision for a validated output on the model `m` (its candidate lists already extended by the caller).
    Returns a make_plan-shaped dict with a `p1b` record."""
    m.nodes, m.t0, k0, t0 = 0, time.time(), m.ik_calls, time.time()
    info = {"mode": None, "partial_requested": bool(out["partial"]), "extra_targets": len(out["targets"]), "queue": out["queue"] is not None}
    if not out["apply"]:
        plan, info["mode"] = {"action": "ABSTAIN", "steps": None, "reason": "the artifact declined (apply=false)"}, DECLINED
    elif left < 1:
        plan, info["mode"] = {"action": "ABSTAIN", "steps": None, "reason": "no move left in the horizon"}, None
    elif out["queue"] is not None:
        try:
            plan = check_queue(m, st, out["queue"])
        except TimeoutError:
            plan = {"action": "ABSTAIN", "steps": None, "reason": "planning budget"}
        info["mode"] = QUEUE
    else:
        plan = full_search(m, st, left, out["targets"])
        info["mode"] = FULL
        if plan["action"] != "SELECT" and out["partial"]:
            m.nodes, m.t0 = 0, time.time()
            steps, si = partial_search(m, st, left, out["targets"])
            info["search"], info["mode"] = si, PARTIAL
            plan = {"action": "SELECT", "steps": steps, "reason": None} if steps else \
                {"action": "ABSTAIN", "steps": None, "reason": "no partial sequence adds a goal without undoing one", "full_reason": plan.get("reason")}
    if plan["action"] == "SELECT":
        stf = _end(m, st, plan["steps"])
        info["predicted_satisfied_after"] = sorted(satisfied_set(m, stf))
        info["predicted_complete"] = len(info["predicted_satisfied_after"]) == m.n
        info["moves_left_after"] = int(left - len(plan["steps"]))
    plan.update({"nodes": m.nodes, "ik_calls": m.ik_calls - k0, "planning_s": time.time() - t0, "max_moves": int(left), "p1b": info})
    return plan


# ------------------------------------------------------------------ plan_check (the agent's tool; CPU, no simulator)
def snapshot(m, view):
    """What plan_check needs, exported at the capture from the deployed model (estimate only, no truth):
    the view, the model's inputs and its kinematics cache at the decision."""
    sim = m.sim
    return {"view": view, "objs": list(m.objs), "rad": [float(r) for r in m.rad], "rest_z": [float(z) for z in m.rest_z],
            "goal": [[float(x) for x in g] for g in m.goal], "area": m.t.get("area"), "dest": [{"xy": [g[0], g[1]]} for g in m.goal],
            "cands": [[dict(c) for c in cs] for cs in m.cands], "obstacles": [list(map(float, o)) for o in getattr(m._f052, "obstacles", [])],
            "R_down": [[float(x) for x in row] for row in sim.R_down], "closing_angle": float(sim.closing_angle),
            "close_hand": [float(x) for x in sim.close_hand],
            "ik": [[k[0], [float(x) for x in k[1]], [float(x) for x in k[2]], k[3], float(v)] for k, v in m.ik.items()]}


class SnapshotSim:
    """Only what the deployed UModel reads from its simulator, from the snapshot. `ik_chain` has no kinematics model:
    a call means the margin is not in the cache; it is counted and treated as passing, and plan_check reports it."""

    def __init__(self, snap):
        import numpy as np
        self.s, self.unverified = snap, 0
        self.R_down, self.closing_angle, self.close_hand = np.asarray(snap["R_down"]), snap["closing_angle"], np.asarray(snap["close_hand"])
        self._c = {o: snap["cands"][i] for i, o in enumerate(snap["objs"])}
        self._r = dict(zip(snap["objs"], snap["rad"]))

    def radius(self, o):
        return self._r[o]

    def cands(self, o, expanded=True):
        return [dict(c) for c in self._c[o]]

    def ik_chain(self, *a, **kw):
        self.unverified += 1
        return {"converged": True, "min_joint_margin_rad": float("inf"), "q_end": [0.0] * 7}


class SnapshotObserver:
    def __init__(self, snap):
        self.rest_z, self.goal_yaw = list(snap["rest_z"]), [g[2] for g in snap["goal"]]
        self.obstacles = [tuple(o) for o in snap["obstacles"]]
        self._st = [tuple(o["pose"]) for o in snap["view"]["objects"]]

    def __call__(self):
        return list(self._st)


def model_from_snapshot(snap, G, F52):
    """The deployed UModel and the deployed obstacle overlay (F052 `_obstacles`) on the snapshot, kinematics cache
    preloaded."""
    import numpy as np
    sim, vo = SnapshotSim(snap), SnapshotObserver(snap)
    t = {"objects": list(snap["objs"]), "dest": snap["dest"], **({"area": snap["area"]} if snap.get("area") else {})}
    m = G.UModel(sim, t, vo)
    F52._obstacles(m, sim, t, vo)
    for i, src, tgt, cid, v in snap["ik"]:
        m.ik[(i, tuple(np.round(src, 4)), tuple(np.round(tgt, 4)), cid)] = v
    return m


def plan_check(snap, output, bench, G, F52):
    """Validate an output against the snapshot's view and plan it with the deployed model. Returns a record for the
    agent: the decision, the deployed refusal counts for an infeasible queue move, and how many joint-margin
    evaluations were not verifiable on the host."""
    view = snap["view"]
    try:
        out = I.validate_output(view, output)
    except I.InterfaceError as e:
        return {"valid": False, "interface_error": str(e)}
    m = model_from_snapshot(snap, G, F52)
    existing = {i: cs for i, cs in enumerate(m.cands)}
    try:
        extra = build_candidates(bench, out["candidates"], existing)
    except I.InterfaceError as e:
        return {"valid": False, "interface_error": str(e)}
    m.cands = extend_candidates(m.cands, extra, out["candidate_order"])
    m.sim._c.update({o: m.cands[i] for i, o in enumerate(m.objs)})
    st = tuple(tuple(o["pose"]) + (o["placed"],) for o in view["objects"])
    p = decide(m, st, view["moves_left"], out)
    return {"valid": True, "action": p["action"], "reason": p.get("reason"), "steps": p.get("steps"), "checks": p.get("checks"), "p1b": p["p1b"],
            "nodes": p["nodes"], "generated_candidates": {str(i): [c["id"] for c in cs] for i, cs in extra.items()},
            "joint_margin_unverified_evaluations": int(m.sim.unverified // 2),
            "note": ("joint margin NOT verified on the host for these evaluations (treated as passing here); the matched execution "
                     "applies the deployed joint-margin check") if m.sim.unverified else "every joint margin used came from the capture's kinematics cache"}
