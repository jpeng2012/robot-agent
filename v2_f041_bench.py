#!/usr/bin/env python3
"""F041 (numpy only): recovery from abstention and symmetry-aware pose handling on top of F039 / F040.

  expand            a small deterministic second set of object-relative grasp candidates
  hard_check        hard safety requirements of one planned candidate, defined independently of the evaluator's margins
  recover           the recovery conditions' outcome from plans (public outcomes stay SELECT | ABSTAIN | REQUEST_REOBSERVATION)
  yaw_hypotheses    the symmetry-equivalent yaws an estimator cannot tell apart; resolve() against the task

Nothing here reads a simulator. F039's candidates, local check and evaluator and F040's estimate and decision are used
unchanged."""
import numpy as np

import v2_f028_skill as K
import v2_f035_skill as K35
import v2_f039_bench as B
import v2_f040_bench as F

# ------------------------------------------------------------------------------------------------------------ budgets
MAX_OBSERVATIONS = F.MAX_OBSERVATIONS                                   # the first observation and at most two reobservations
MAX_EXPANDED = 12                                                       # added candidates per scene, one expansion per scene
MAX_AGE_S = 1.0                                                         # an estimate older than this (simulator time) is stale: no physical action is planned on it
CONDITIONS = ["nominal", "reobserve", "expand", "combined", "cond_fallback", "f039_fallback"]
ADOPTABLE = ["reobserve", "expand", "combined"]                         # cond_fallback: evaluation only; f039_fallback: diagnostic reference only

# ------------------------------------------------------------------------------------------------------------ hard safety
# Set from development screening (scripted expert, exact state; docs/v2_f041/development.json) and the monitor, not from
# the evaluator's planning margins (4 mm, 0.08 rad):
HARD_CLEAR_M = 0.002                                                    # predicted robot / held-object distance to the table and the obstacle
HARD_JOINT_MARGIN_RAD = K.MONITOR["joint_margin_rad"]                   # the execution monitor's own joint-limit stop
FALLBACK_MAX_SIGMA_M = HARD_CLEAR_M                                     # conditional fallback only when the estimate's sigma does not exceed the hard clearance


def hard_check(plan, est, now):
    """Hard safety requirements of one planned candidate. `plan`: v2_f040_worker.SimP.plan output (F039's local check
    and evaluator on the estimate). Independent of whether the evaluator accepts the candidate."""
    m = plan["verdict"]["margins"]
    checks = {"estimate_valid": bool(est.valid), "estimate_fresh": bool(now - est.stamp <= MAX_AGE_S),
              "local": bool(plan["local"]["feasible"]),                 # width, pad on the object, palm and table clearance, reachable grasp
              "joint_margin": bool(m["kinematic"] >= HARD_JOINT_MARGIN_RAD / B.LOCAL_MARGIN_RAD - 1.0 - 1e-9),     # chain converged, release inside the workspace, margin >= the monitor's
              "clearance": bool(m["clearance"] >= HARD_CLEAR_M / B.CLEAR_MIN_M - 1.0 - 1e-9)}
    return {"ok": bool(all(checks.values())), "checks": checks}


# ------------------------------------------------------------------------------------------------------------ expansion
def expand(obj, cands, families=None, cube_half=None):
    """The second candidate set of a scene, generated only when every first-set candidate is rejected.
      cylinder  the closing axes half-way between the first set's (30, 90, 150 degrees), both hand yaws: a cylinder has
                no preferred axis, so these are the same grasp family at other world hand yaws
      box       the first set's offset, height and tilt variations, moved from the default closing axis to the other
                spannable axis (both axes are default in some scenes, so every variation was executed in F039's Gate A)
    Each carries `supported`: its family cell is in the object's validated set (`families`; None: all). Unsupported
    candidates are listed for the record and never eligible. At most MAX_EXPANDED."""
    o, h = B.OBJECTS[obj], B.half_extents(obj, cube_half)
    mid = B._mid_height(h)
    have = {c["id"] for c in cands}
    out = []
    if o["shape"] == "cylinder":
        step = np.radians(B.CYL_AXES_DEG[1] - B.CYL_AXES_DEG[0]) / 2
        out = [B._cand("yaw", np.radians(a) + step, f, 0.0, mid) for f in (0, 1) for a in B.CYL_AXES_DEG]
    else:
        d = cands[0]["axis"]
        for a in [x for x in B.axes(obj, cube_half) if abs(x - d) > 1e-9]:
            along = h[1] if abs(a) < 1e-9 else h[0]
            off = B.OFFSET_FRACTION * (along - B.PAD_HALF_M)
            if off >= B.MIN_OFFSET_M:
                out += [B._cand("offset", a, 0, s * off, mid) for s in (1, -1)]
            high = h[2] - B.MIN_PAD_BELOW_TOP_M - B.PAD_HALF_M
            if high - mid >= 0.008:
                out.append(B._cand("height", a, 0, 0.0, high))
            out += [B._cand("tilt", a, 0, 0.0, mid, s * B.TILT_RAD) for s in (1, -1)]
    out = [c for c in out if c["id"] not in have][:MAX_EXPANDED]
    for c in out:
        c["expanded"] = True
        c["supported"] = bool(families is None or B.cell(c) in families)
    return out


# ------------------------------------------------------------------------------------------------------------ recovery
STALE = "stale state estimate"
NO_EXPANDED = "no candidate is feasible, first or expanded set"
NO_FALLBACK = "no rejected candidate is eligible for the conditional fallback"
AMBIGUOUS = "object orientation is ambiguous under its symmetry and the hypotheses imply different actions"


def _nominal(cands, plans, est, now, default=None):
    """F040's nominal decision over `cands`, with the freshness requirement."""
    if est.valid and now - est.stamp > MAX_AGE_S:
        return {"action": F.ABSTAIN, "candidate": None, "reason": STALE}
    if not cands:
        return {"action": F.ABSTAIN, "candidate": None, "reason": F.NO_NOMINAL}
    return F.decide("nominal", cands, default, {c["id"]: plans[c["id"]]["nominal_ok"] for c in cands} if est.valid else {}, {c["id"]: plans[c["id"]]["verdict"]["score"] for c in cands} if est.valid else {}, valid=est.valid)


def fallback_eligible(plan, est, now, supported=True):
    """Conditional fallback (evaluation only): a rejected candidate may be executed when it passes every hard check,
    the evaluator's kinematic verdict (the joint margin is not relaxed), belongs to the validated domain, and the
    estimate's stated uncertainty does not exceed the hard clearance. Only the clearance planning margin is relaxed."""
    return bool(hard_check(plan, est, now)["ok"] and plan["verdict"]["verdicts"]["kinematic"] and supported and est.sigma_xy <= FALLBACK_MAX_SIGMA_M + 1e-12)


def recover(condition, cands, at, expanded, now):
    """Outcome of one condition for one scene.
      cands     first candidate set (the default first)
      at(n)     -> (estimate from n fused observations, {candidate id: plan} for cands) ; n <= MAX_OBSERVATIONS
      expanded  (n) -> (expanded candidates, {id: plan}) on the estimate from n observations; called at most once
      now       () -> current time, for the freshness requirement
    Returns {"action", "candidate", "reason", "n_obs", "stage", "trail", "requests", "expanded"}: the public outcome
    is `action` (SELECT | ABSTAIN); every REQUEST_REOBSERVATION issued on the way is in `trail`."""
    default = cands[0]["id"]
    ids = [c["id"] for c in cands]

    def base(n):
        est, plans = at(n)
        return est, plans, _nominal(cands, plans, est, now(), default)

    def done(d, n, stage, trail=(), exp=None):
        return {**d, "n_obs": n, "stage": stage, "trail": list(trail), "requests": len(trail), "expanded": exp}

    n, trail = 1, []
    est, plans, d = base(1)
    if condition == "nominal" or d["action"] == F.SELECT:
        return done(d, 1, "first")
    if condition == "f039_fallback":                                    # diagnostic reference: F039's unconditional best-score execution
        if not est.valid or d["reason"] == STALE:
            return done(d, 1, "first")
        pick, _ = B.select("transition", cands, default, {i: plans[i]["local"] for i in ids}, verdicts={i: plans[i]["verdict"] for i in ids})
        return done({"action": F.SELECT, "candidate": pick, "reason": "none accepted; best score (F039 fallback)"}, 1, "f039_fallback")
    if condition == "cond_fallback":
        ok = [c["id"] for c in cands if est.valid and fallback_eligible(plans[c["id"]], est, now())]
        if not ok:
            return done({"action": F.ABSTAIN, "candidate": None, "reason": NO_FALLBACK if est.valid and d["reason"] != STALE else d["reason"]}, 1, "cond_fallback")
        pick = max(ok, key=lambda i: (plans[i]["verdict"]["score"], -ids.index(i)))
        return done({"action": F.SELECT, "candidate": pick, "reason": "conditional fallback: hard checks pass, clearance planning margin relaxed"}, 1, "cond_fallback")
    stage = "first"
    if condition in ("reobserve", "combined"):
        # a fresh observation can change the outcome only if the estimate is uncertain, invalid or stale
        while d["action"] != F.SELECT and n < MAX_OBSERVATIONS and (not est.valid or d["reason"] == STALE or est.sigma_xy > 0 or est.sigma_yaw > 0):
            trail.append({"action": F.REOBSERVE, "candidate": None, "reason": d["reason"], "n_obs": n})
            n += 1
            est, plans, d = base(n)
            stage = "reobserve"
        if condition == "reobserve" or d["action"] == F.SELECT or not est.valid or d["reason"] == STALE:
            return done(d, n, stage, trail)
    if not est.valid or d["reason"] == STALE:
        return done(d, n, stage, trail)
    ex, xplans = expanded(n)
    info = {"generated": len(ex), "supported": int(sum(c["supported"] for c in ex)), "accepted": [c["id"] for c in ex if c["supported"] and xplans[c["id"]]["nominal_ok"]]}
    d2 = _nominal([c for c in ex if c["supported"]], xplans, est, now())
    if d2["action"] == F.SELECT:
        return done({**d2, "reason": "expanded candidate accepted"}, n, "expand", trail, info)
    return done({"action": F.ABSTAIN, "candidate": None, "reason": NO_EXPANDED}, n, "expand", trail, info)


# ------------------------------------------------------------------------------------------------------------ symmetry
SYM_SIDE_TOL_M = 0.005                                                  # footprint sides closer than this cannot be told apart by the camera estimator (its largest development position error: 5.2 mm)
TURN_TOL_RAD = np.radians(5.0)                                          # slack on the task's largest object turn when testing a hypothesis against the goal yaw
SAME_GRASP_M, SAME_GRASP_RAD = 0.001, np.radians(1.0)                   # two world hand goals closer than this are one physical grasp


def symmetry_order(shape, half, side_tol=SYM_SIDE_TOL_M):
    """How many yaws of an upright object's footprint an estimator cannot tell apart: 0 = every yaw (a circle), 4 = a
    square or a rectangle whose sides differ by less than the estimator resolves, 2 = a rectangle."""
    if shape == "cylinder":
        return 0
    return 4 if abs(half[0] - half[1]) < side_tol else 2


def yaw_hypotheses(yaw, order):
    """The equivalence class of a fitted yaw: [yaw] = {yaw + 2 pi k / order}. A circle has no yaw to estimate (None)."""
    return [None] if order == 0 else [float(yaw + 2 * np.pi * k / order) for k in range(order)]


def _wrap(a):
    return float((a + np.pi) % (2 * np.pi) - np.pi)


def distinct_grasps(goal_sets):
    """goal_sets: per hypothesis, the world hand goals [(pos, R)] of its candidates. Returns the number of distinct
    physical grasps over all hypotheses, the number in each, and whether every hypothesis yields the same set."""
    def same(a, b):
        return np.linalg.norm(a[0] - b[0]) <= SAME_GRASP_M and np.linalg.norm(K.mat_to_rotvec(a[1] @ b[1].T)) <= SAME_GRASP_RAD
    uniq, member = [], []
    for gs in goal_sets:
        idx = set()
        for g in gs:
            j = next((k for k, u in enumerate(uniq) if same(u, g)), None)
            if j is None:
                uniq.append(g)
                j = len(uniq) - 1
            idx.add(j)
        member.append(idx)
    return {"distinct": len(uniq), "per_hypothesis": [len(m) for m in member], "same_set": bool(all(m == member[0] for m in member))}


def resolve(hyps, yaw_goal, max_turn=K35.DEST_YAW, tol=TURN_TOL_RAD):
    """Which yaw hypotheses are consistent with the task: the task turns the object by at most `max_turn` to reach the
    goal yaw (max_turn None: the planner is not told, so every hypothesis is consistent). A circle needs no resolution:
    its yaw is taken as the goal yaw (no turn). Returns the consistent hypotheses and the outcome:
      "resolved"   exactly one: it is used, and recorded as resolved by the task and not by the image
      "ambiguous"  more than one: they turn the object by different amounts, so the Skill B request differs
      "invalid"    none: the fit contradicts the task"""
    if hyps == [None]:
        return {"outcome": "resolved", "consistent": [float(yaw_goal)], "turns": [0.0], "by": "no yaw (circular footprint)"}
    turns = [_wrap(yaw_goal - h) for h in hyps]
    keep = [i for i, t in enumerate(turns) if max_turn is None or abs(t) <= max_turn + tol]
    cons = [float(yaw_goal - turns[i]) for i in keep]                   # each on the branch next to the goal yaw
    out = "resolved" if len(keep) == 1 else "ambiguous" if keep else "invalid"
    return {"outcome": out, "consistent": cons, "turns": [turns[i] for i in keep], "by": "single hypothesis" if len(hyps) == 1 else "task turn limit" if max_turn is not None else "none"}
