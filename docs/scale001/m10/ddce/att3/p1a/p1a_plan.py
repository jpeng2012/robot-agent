"""ATT3-P1a classical intervention generation: the B1 and B3 planning pieces (pure; CPU-tested with fake models).

B1  partial-satisfaction replan. The deployed planner (F047 `plan_multistep`, via `make_plan(m, "nominal", ...)`) is
    all-or-nothing: it returns a sequence only if EVERY goal is predicted satisfied at its end, otherwise it abstains.
    B1 first asks exactly that planner (a full plan always wins); only if it abstains, B1 searches the same action
    space (each move: an object to its goal or to a temporary placement of the same grid; the same move check
    `m.option`; the same "not the same object twice in a row" rule) for the sequence, within the same move bound,
    that maximizes, lexicographically:
      1. preservation: every goal predicted satisfied at the decision state is still predicted satisfied at the end
         (a hard constraint: plans that undo a goal are never returned);
      2. no temporary leftovers: no object ends on a temporary placement (hard constraint: a move whose only effect
         is to rearrange is not progress);
      3. the number of goals predicted satisfied at the end (must exceed the decision state's: otherwise ABSTAIN);
      4. fewer moves (lower execution cost); then the search order (deterministic).
    Everything is predicted on the decision estimate through the planner's own model; no simulator state is read.
    The search deepens iteratively (sequences of 1, 2, ... moves, as F047's) and is bounded by the model's own budget (`m.budget()`: 60 s or 4000 nodes); a budget stop returns the
    best sequence found so far, recorded as such.
    Record per plan: mode (full | partial | none), predicted goals before and after, moves left after the plan, and the
    dead-end check: whether any object still away from its goal has a direct move predicted feasible afterwards.

B3  expanded grasp candidates (a small fixed set, appended AFTER the existing ones, so the existing order and every
    existing decision is unchanged wherever an existing candidate passes):
      cylinder footprints  closing axes half-way between the existing 30-degree set (15, 45, ..., 165 degrees), both
                           hand yaws, centred, mid height, vertical approach: the same family F041 expanded for
                           cylinders ("no preferred axis"); object yaw already varies continuously, so these world
                           hand yaws are inside the executed distribution.
      box footprints       the approach tilted by +-5 degrees about each spannable closing axis (centred, mid height):
                           inside the executed +-10 degree family and F028's +-12 degree training range.
    No new closing axis exists for boxes (both spannable axes are already candidates): the planner's clearance test
    depends only on the closing axis, so for boxes B3 can change only the joint-margin check.
    The hand geometry, finger reach, clearance and joint-margin constants, the transport minimum and every executor
    check are unchanged; the candidates go through the same `m.option` and the same dispatch-time revalidation."""
import math
import time

B3_CYL_AXES_DEG = (15.0, 45.0, 75.0, 105.0, 135.0, 165.0)
B3_BOX_TILT_DEG = (5.0, -5.0)
FULL, PARTIAL, NONE = "full", "partial", "none"


# ------------------------------------------------------------------ B3
def extra_candidates(B, key, existing):
    """The B3 candidates of one object (`key`: its F039 table key), ids not already present, in a fixed order."""
    o, h = B.OBJECTS[key], B.half_extents(key)
    mid = B._mid_height(h)
    have = {c["id"] for c in existing}
    if o["shape"] == "cylinder":
        if 2 * h[0] > B.MAX_GRASP_WIDTH_M:
            return []
        out = [B._cand("yaw", math.radians(a), f, 0.0, mid) for f in (0, 1) for a in B3_CYL_AXES_DEG]
    else:
        out = [B._cand("tilt", a, 0, 0.0, mid, math.radians(t)) for a in B.axes(key) for t in B3_BOX_TILT_DEG]
    res = []
    for c in out:
        if c["id"] not in have:
            c["b3"] = True
            res.append(c)
            have.add(c["id"])
    return res


# ------------------------------------------------------------------ B1
def _step(i, tgt, cid, buffer):
    return {"object": int(i), "target": [float(x) for x in tgt], "candidate": cid, "buffer": bool(buffer)}


def satisfied_set(m, st):
    return frozenset(i for i in range(m.n) if m.satisfied(i, st))


def dead_end(m, st, left):
    """After a plan: objects still away from their goals, and whether any of them has a direct move predicted feasible
    within the moves left (planner's model, no rollout)."""
    pend = list(m.unsat(st))
    feasible = [i for i in pend if left >= 1 and m.option(i, st, m.goal[i]) is not None] if pend else []
    return {"pending": pend, "moves_left": int(left), "direct_feasible": feasible, "dead_end": bool(pend) and not feasible}


def partial_search(m, st, max_moves):
    """The best partial sequence (see the module docstring); (steps, info)."""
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
            targets = [(m.goal[i], False)] if i in pend else []
            if left >= 2:                                               # a temporary placement must be followed by its object's goal move
                targets += [((b[0], b[1], st[i][2]), True) for b in m.near_first(i, st)]
            for tgt, buf in targets:
                cid = m.option(i, st, tgt)
                if cid is None:
                    continue
                p2 = (parked | {i}) if buf else (parked - {i})
                if len(p2) > left - 1:                                  # each parked object still needs its own move
                    continue
                dfs(m.apply(st, i, tgt), left - 1, i, steps + [_step(i, tgt, cid, buf)], p2)

    try:
        for depth in range(1, int(max_moves) + 1):                      # shortest sequences first, as F047's search
            dfs(st, depth, None, [], frozenset())
    except TimeoutError:
        info["budget_stop"] = True
    return best["steps"], {**info, "satisfied_before": sorted(s0), "satisfied_after": None if best["key"] is None else best["key"][0]}


def plan_b1(G, m, st, max_moves):
    """B1: the deployed planner first; if it abstains, the best partial sequence. Returns a make_plan-shaped dict."""
    full = G.make_plan(m, "nominal", st, max_moves=max_moves)
    if full.get("action") == "SELECT":
        steps = full["steps"]
        stf = st
        for s in steps:
            stf = m.apply(stf, s["object"], tuple(s["target"]))
        return {**full, "b1": {"mode": FULL, "deployed_reason": None, "after": dead_end(m, stf, max_moves - len(steps))}}
    m.nodes, m.t0, k0, t0 = 0, time.time(), m.ik_calls, time.time()
    steps, info = partial_search(m, st, max_moves)
    out = {"nodes": m.nodes, "ik_calls": m.ik_calls - k0, "planning_s": time.time() - t0, "max_moves": int(max_moves)}
    if not steps:
        return {**out, "action": "ABSTAIN", "steps": None, "reason": "no partial sequence adds a goal without undoing one",
                "b1": {"mode": NONE, "deployed_reason": full.get("reason"), "search": info}}
    stf = st
    for s in steps:
        stf = m.apply(stf, s["object"], tuple(s["target"]))
    return {**out, "action": "SELECT", "steps": steps, "reason": None,
            "b1": {"mode": PARTIAL, "deployed_reason": full.get("reason"), "search": info, "predicted_satisfied_after": sorted(satisfied_set(m, stf)),
                   "after": dead_end(m, stf, max_moves - len(steps))}}
