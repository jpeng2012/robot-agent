"""ATT3-P1a outcome accounting (pure; CPU). Inputs: refusal records written by the pilot worker (runs per branch and
repeat from `p1a_branch.phases`) or synthetic ones in tests. Nothing here runs the simulator.

Per run, D2's `d2_outcome.vector` (status, safety, completion, goal fraction, undone goals, cost) on the authoritative
harness goal predicate (`d2_outcome.goals`: position within REGION_RADIUS_M AND yaw within PLACE_YAW_TOL_RAD of
start yaw + destination yaw, no symmetry folding; the same predicate the deployed loop's `goals_met` uses). Position-
only progress (`goals_end_xy`) is reported separately and never earns completion credit.

P1a ordering (the user's priority; differs from D2's key, which ranked progress before preservation):
  1. safety eligibility, 2. full completion, 3. preservation (fewer goals satisfied at S and lost at the endpoint),
  4. net verified progress (goal fraction at the endpoint), 5. execution cost (reported; ties only, never "better").
A move that leaves the scene as it was earns nothing: progress is evaluated at the endpoint only.

Arm outcome at a refusal (for arm-vs-arm comparisons): the arm's own run where it executed, else the matched C0 run
(the robot ends where C0 ends). A = the existing library as a fixed rule: C1 if it has a plan, else C2, else C0."""
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
P2B = HERE.parents[1] / "att2" / "p2b"
for p in (HERE.parents[5], HERE.parents[1] / "att2", HERE.parents[1] / "att2" / "p2", P2B, HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import d2_outcome as O  # noqa: E402  (frozen D2 code, imported unchanged)

REPEATS = (1, 2, 3)
ARMS = ("C1", "C2", "B1", "B3", "B13")
NEW = ("B1", "B3", "B13")
LIBRARY = ("C1", "C2")
COMPARISONS = (("B1", "A"), ("B3", "A"), ("B13", "A"), ("B13", "B1"), ("B13", "B3"))


# ------------------------------------------------------------------ goals
def goals_xy(task, truth):
    """Position-only goal check (reported separately; no completion credit): xy within the harness radius."""
    import v2_f047_worker as F
    g = O.goal_poses(task)
    return [bool(((truth[o][0] - g[i][0]) ** 2 + (truth[o][1] - g[i][1]) ** 2) ** 0.5 <= F.SATISFIED_M) for i, o in enumerate(task["objects"])]


class GoalRecorder:
    """Env goal function: the authoritative predicate (returned), plus the position-only one kept in `last_xy`."""

    def __init__(self, goal_fn=O.goals, xy_fn=goals_xy):
        self.goal_fn, self.xy_fn, self.last_xy = goal_fn, xy_fn, None

    def __call__(self, task, truth):
        self.last_xy = self.xy_fn(task, truth)
        return self.goal_fn(task, truth)


# ------------------------------------------------------------------ one run
def vector(run):
    v = O.vector(run)
    if v["status"] == "executed" and run.get("goals_end_xy") is not None:
        xy = list(run["goals_end_xy"])
        v["progress_xy"] = sum(xy) / len(xy)
    return v


def c0_vector(run):
    v = vector(run)
    return v if v["status"] in ("uncertain", "executed") else {**v, "status": "uncertain", "why": f"C0 {v['status']}"}


def key(v):
    return (v["safe"], v["complete"], -v["undone"], round(v["progress"], 9))


def compare(v, w):
    if v["status"] != "executed" or w["status"] != "executed":
        return "uncertain"
    a, b = key(v), key(w)
    return "better" if a > b else ("worse" if a < b else "equal")


def category(runs, c0_runs):
    """D2's category logic (d2_outcome.category) under the P1a ordering. Returns (category, detail)."""
    reps = sorted(set(runs) | set(c0_runs))
    vs = {r: vector(runs[r]) if r in runs else {"status": "uncertain", "why": "missing repeat"} for r in reps}
    cs = {r: (vector(c0_runs[r]) if c0_runs[r].get("not_run") else c0_vector(c0_runs[r])) if r in c0_runs else {"status": "uncertain", "why": "missing C0 repeat"} for r in reps}
    st = Counter(v["status"] for v in vs.values())
    detail = {"statuses": dict(st), "compare": {}, "delta": {}}
    if st["not_run"] or any(c["status"] == "not_run" for c in cs.values()):
        return "incomplete", {**detail, "why": "a matched group was not run (budget reserve); not matched evidence"}
    if st["uncertain"]:
        return "uncertain", {**detail, "why": "an infrastructure, restore or missing run"}
    if set(st) == {"not_available"}:
        return "not_available", detail
    if set(st) <= {"not_available", "not_executable"} and st["not_executable"]:
        if st["not_available"]:
            return "uncertain", {**detail, "why": "availability differs between repeats"}
        return "not_executable", {**detail, "why": sorted({str(v.get("why")) for v in vs.values()})}
    if set(st) != {"executed"}:
        return "uncertain", {**detail, "why": "executed in some repeats only"}
    if any(c["status"] != "executed" for c in cs.values()):
        return "uncertain", {**detail, "why": "the matched C0 run is uncertain"}
    cmp = {r: compare(vs[r], cs[r]) for r in reps}
    detail.update({"compare": cmp, "delta": {r: O.delta(vs[r], cs[r]) for r in reps}, "cost": {r: vs[r]["cost"] for r in reps},
                   "complete": {r: vs[r]["complete"] for r in reps}, "undone": {r: vs[r]["undone"] for r in reps},
                   "delta_xy": {r: (vs[r].get("progress_xy", 0.0) - cs[r].get("progress_xy", 0.0)) if "progress_xy" in vs[r] and "progress_xy" in cs[r] else None for r in reps}})
    if any(not vs[r]["safe"] for r in reps):
        return "unsafe", detail
    s = set(cmp.values())
    if s == {"better"}:
        return "effective", detail
    if s == {"worse"}:
        return "harmful", detail
    if s == {"equal"}:
        return "no_effect", detail
    return "uncertain", {**detail, "why": "repeats disagree"}


def recovery(cat, det):
    """Full recovery: effective and complete in every repeat. Partial: effective, not complete in every repeat, and in
    every repeat more verified goals than C0 and none lost. Anything else effective (e.g. against an unsafe C0) is
    'other'."""
    if cat != "effective":
        return None
    if all(det.get("complete", {}).values()):
        return "full"
    if all(d is not None and d[0] > 0 for d in det.get("delta", {}).values()) and not any(det.get("undone", {}).values()):
        return "partial"
    return "other"


# ------------------------------------------------------------------ arm outcome at a refusal (fallback to C0)
def arm_vector(rec, b, r):
    c0 = rec["runs"]["C0"][r]
    if b == "A":
        b = next((x for x in LIBRARY if ((rec["runs"][x][r].get("decision") or {}).get("available"))), "C0")
    if b == "C0":
        return c0_vector(c0), "C0"
    run = rec["runs"][b][r]
    v = vector(run)
    if v["status"] in ("not_available", "not_executable"):
        return c0_vector(c0), "C0"
    return v, b


def versus(rec, x, y):
    """Per repeat compare(arm x, arm y) with C0 fallback; 'better' / 'worse' / 'equal' when all repeats agree."""
    cmp = {}
    for r in REPEATS:
        if rec["runs"]["C0"][r].get("not_run"):
            return {"verdict": "incomplete"}
        (vx, ax), (vy, ay) = arm_vector(rec, x, r), arm_vector(rec, y, r)
        cmp[r] = {"compare": compare(vx, vy), "x_arm": ax, "y_arm": ay}
    s = {c["compare"] for c in cmp.values()}
    return {"verdict": s.pop() if len(s) == 1 else "mixed", "repeats": cmp}


# ------------------------------------------------------------------ generation diagnostics
def plan_sig(run):
    d = (run or {}).get("decision") or {}
    if run and run.get("branch") == "C0":
        return (d.get("plan") or {}).get("queue_signature")
    return (d.get("plan") or {}).get("signature") if d.get("available") else None


def novelty(rec, b, r):
    """'new' if the arm's plan differs from every library plan (C0's queue, C1, C2) of the same repeat, 'duplicate'
    if it equals one, None without a plan. For B13 also whether it differs from B1's and B3's."""
    s = plan_sig(rec["runs"][b][r])
    if s is None:
        return None
    lib = {plan_sig(rec["runs"][x][r]) for x in ("C0",) + LIBRARY} - {None}
    out = {"vs_library": "duplicate" if s in lib else "new"}
    if b == "B13":
        out["vs_B1_B3"] = "duplicate" if s in {plan_sig(rec["runs"][x][r]) for x in ("B1", "B3")} else "new"
    return out


def reselection(run):
    """Planned against dispatched candidates, from the decision's plan and the run's moves (any branch)."""
    steps = (((run or {}).get("decision") or {}).get("plan") or {}).get("steps") or []
    out = []
    for s, mv in zip(steps, (run or {}).get("moves") or []):
        if mv.get("object") != s["object"]:
            break
        out.append({"same": s["candidate"] == mv.get("candidate"), "complete": bool(mv.get("complete")), "stop": bool(mv.get("stop"))})
    return out


# ------------------------------------------------------------------ one refusal, all arms
def refusal(rec):
    c0 = rec["runs"]["C0"]
    arms = {}
    for b in ARMS:
        if b in rec.get("aliases", {}):
            c, det = category(rec["runs"][b], c0)                       # an alias carries its original's outcome
            arms[b] = {"category": c, "identical_to": rec["aliases"][b], **det}
        else:
            c, det = category(rec["runs"][b], c0)
            arms[b] = {"category": c, **det}
        arms[b]["recovery"] = recovery(arms[b]["category"], arms[b])
        runs = [rec["runs"][b][r] for r in REPEATS if not rec["runs"][b][r].get("not_run")]
        arms[b]["novelty"] = {r: novelty(rec, b, r) for r in REPEATS if not rec["runs"][b][r].get("not_run")}
        arms[b]["planning_s"] = [((x.get("decision") or {}).get("planning_s")) for x in runs
                                 if b not in NEW or str((x.get("decision") or {}).get("decision_from", "")).startswith("computed")]   # reused decisions once
        arms[b]["reselection"] = [y for x in runs if x.get("executed") and not x.get("alias_of") for y in reselection(x)]
        if b in ("B1", "B13"):
            arms[b]["b1"] = [{"mode": ((x.get("decision") or {}).get("b1") or {}).get("mode"),
                              "after": ((x.get("decision") or {}).get("b1") or {}).get("after"),
                              "budget_stop": (((x.get("decision") or {}).get("b1") or {}).get("search") or {}).get("budget_stop"),
                              "steps_left_at_end": None if x.get("steps") is None else 750 - int(x["steps"]),
                              "goals_lost": vector(x).get("undone")} for x in runs]
    lib_eff = any(arms[b]["category"] == "effective" for b in LIBRARY)
    return {"key": rec["key"], "task": rec["task"], "arms": arms, "library_effective": lib_eff,
            "recovered_beyond_library": sorted(b for b in NEW if arms[b]["category"] == "effective" and not lib_eff),
            "versus": {f"{x} vs {y}": versus(rec, x, y) for x, y in COMPARISONS},
            "complete": not any(run.get("not_run") for x in rec["runs"].values() for run in x.values())}


def summary(recs, strata=None):
    """Arm-level aggregates over complete refusals; `strata` (key -> {name: value}, offline privileged labels) splits
    the arm categories by stratum."""
    summ = [refusal(r) for r in recs]
    done = [s for s in summ if s["complete"]]
    out = {"n_refusals": len(done), "n_tasks": len({s["task"] for s in done}), "incomplete": [s["key"] for s in summ if not s["complete"]], "arms": {}}
    for b in ARMS:
        cats = Counter(s["arms"][b]["category"] for s in done)
        rec = Counter(s["arms"][b]["recovery"] for s in done if s["arms"][b]["recovery"])
        nov = Counter((v or {}).get("vs_library") for s in done for v in s["arms"][b]["novelty"].values() if v)
        rs = [x for s in done for x in s["arms"][b]["reselection"]]
        ds = [d for s in done for d in s["arms"][b].get("delta", {}).values() if d is not None]
        ps = [p for s in done for p in s["arms"][b]["planning_s"] if p is not None]
        out["arms"][b] = {"categories": dict(cats), "available": sum(c != "not_available" for c in [s["arms"][b]["category"] for s in done]),
                          "safe_in_all_repeats": sum(c in ("effective", "no_effect", "harmful") for c in [s["arms"][b]["category"] for s in done]),
                          "full_recovery": rec.get("full", 0), "partial_recovery": rec.get("partial", 0), "other_effective": rec.get("other", 0),
                          "regressions": sum(any(v == "worse" for v in s["arms"][b].get("compare", {}).values()) or any((u or 0) > 0 for u in s["arms"][b].get("undone", {}).values()) for s in done),
                          "mean_delta_progress": sum(d[0] for d in ds) / len(ds) if ds else None,
                          "plans_vs_library": dict(nov), "planning_s_max": max(ps) if ps else None, "planning_s_median": sorted(ps)[len(ps) // 2] if ps else None,
                          "moves_dispatched": len(rs), "reselected": sum(not x["same"] for x in rs),
                          "reselected_completed": sum(x["complete"] for x in rs if not x["same"]), "kept_completed": sum(x["complete"] for x in rs if x["same"])}
    out["recovered_beyond_library"] = {b: sum(b in s["recovered_beyond_library"] for s in done) for b in NEW}
    out["versus"] = {f"{x} vs {y}": dict(Counter(s["versus"][f"{x} vs {y}"]["verdict"] for s in done)) for x, y in COMPARISONS}
    if strata:
        out["strata"] = {}
        for name in sorted({k for v in strata.values() for k in v}):
            out["strata"][name] = {str(val): {b: dict(Counter(s["arms"][b]["category"] for s in done if str(strata.get(s["key"], {}).get(name)) == str(val))) for b in ARMS}
                                   for val in sorted({str(v.get(name)) for v in strata.values()})}
    out["refusals"] = summ
    return out
