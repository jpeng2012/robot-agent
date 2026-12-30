"""ATT2-P2b-D2: executed intervention outcomes, matched comparison with C0, and offline policy scoring (pure; CPU).

Inputs are branch-run records written by the pilot worker (`d2_branch.run_record`) or synthetic ones in tests. Nothing
here runs the simulator. Policies receive only the runtime view of the diagnosed refusal and the passive planning
availability; outcomes, oracle checks and hindsight results never reach them (`policy_inputs` builds their input).

Task-progress hierarchy (item 3), compared lexicographically against the matched C0 run of the same repeat:
  1. safety eligibility: no monitor stop, no safety rejection by the isolated harness, no disturbance of another
     object above F060's DISTURBED_M, no infrastructure or restore failure (the last makes the run uncertain);
  2. full task completion: the deployed loop's own end "complete" within the official horizon;
  3. net task progress: the fraction of the task's goal predicates (the deployed harness predicate, Skill B's own
     tolerances) satisfied on the true scene at the branch endpoint; relative to C0 this is a difference of fractions
     from the same S;
  4. preservation: goals satisfied at S and no longer satisfied at the endpoint (fewer is better);
  5. execution cost: steps, looks, planner calls; reported, and used only to break ties when ranking effective
     branches in hindsight, never to call a branch better than C0.
Goals are evaluated at the endpoint only, so progress that is later lost earns nothing, and an unfinished
rearrangement (an object left in a buffer) counts as what is satisfied then. Planner acceptance, movement and
diagnostic thresholds are not inputs."""
import json
import sys
import types
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
for p in (ROOT, HERE.parent, HERE.parent / "p2", HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import att2p2_arms as ARMS  # noqa: E402
import att2p2_score as S  # noqa: E402
import p2b_d0_analysis as D0  # noqa: E402

BRANCHES = ("C0", "C1", "C2", "C3")
INTERVENTION_TO_BRANCH = {"REOBSERVE_REPLAN": "C2", "REVISE_PLAN_BOUND": "C3"}   # anything else (ABSTAIN, DIAGNOSE, ...) -> C0
CATEGORIES = ("not_available", "not_executable", "unsafe", "harmful", "no_effect", "effective", "uncertain", "incomplete")


# ------------------------------------------------------------------ goal predicates (the deployed harness's own)
def goal_poses(task):
    """The harness's goals: destination xy and goal yaw t['yaw'][i] + t['dest'][i]['yaw'] (v2_f048 Observer/UModel)."""
    return [(float(task["dest"][i]["xy"][0]), float(task["dest"][i]["xy"][1]), float(task["yaw"][i] + task["dest"][i]["yaw"]))
            for i in range(len(task["objects"]))]


def goals(task, truth):
    """Per task object: is its goal satisfied on the true scene `truth` (object name -> [x, y, z, yaw])? Calls the
    deployed predicate `v2_f047_worker.Model.satisfied` (UModel inherits it) on an object carrying only the goals."""
    import v2_f047_worker as F
    st = tuple((float(truth[o][0]), float(truth[o][1]), float(truth[o][3])) for o in task["objects"])
    hm = types.SimpleNamespace(goal=goal_poses(task))
    return [bool(F.Model.satisfied(hm, i, st)) for i in range(len(st))]


# ------------------------------------------------------------------ one run
def vector(run):
    """Status and outcome vector of one branch run (see the module docstring)."""
    if run.get("not_run"):
        return {"status": "not_run", "why": run["not_run"]}
    if run.get("infrastructure") or run.get("restore_ok") is False or run.get("start_digest_equal") is False:
        return {"status": "uncertain", "why": run.get("infrastructure") or "restore or matched-start check failed"}
    if run.get("goal_check_agrees") is False:                          # review R164-7: our predicate and the loop's disagree
        return {"status": "uncertain", "why": "the goal check disagrees with the loop's own goals_met"}
    d = run.get("decision") or {}
    if not d.get("available"):
        return {"status": "not_available", "why": d.get("why")}
    if not run.get("executed"):
        return {"status": "not_executable", "why": run.get("not_executable_why")}
    s = run.get("safety") or {}
    ge, g0 = list(run["goals_end"]), list(run["goals_S"])
    safe = not (s.get("monitor_stop") or s.get("safety_rejection") or s.get("disturbed"))
    return {"status": "executed", "safe": bool(safe), "complete": bool(run.get("end") == "complete" and run.get("within_horizon")),
            "progress": sum(ge) / len(ge), "undone": sum(1 for a, b in zip(g0, ge) if a and not b),
            "cost": dict(run.get("cost") or {})}


def c0_vector(run):
    """C0 always 'executes': at a terminal refusal it stops at S (no move), which is its outcome."""
    v = vector(run)
    return v if v["status"] in ("uncertain", "executed") else {**v, "status": "uncertain", "why": f"C0 {v['status']}"}


def key(v):
    return (v["safe"], v["complete"], round(v["progress"], 9), -v["undone"])


def compare(v, c0):
    """'better' | 'equal' | 'worse' | 'uncertain', on levels 1-4 only."""
    if v["status"] != "executed" or c0["status"] != "executed":
        return "uncertain"
    a, b = key(v), key(c0)
    return "better" if a > b else ("worse" if a < b else "equal")


def delta(v, c0):
    """(progress difference, completion difference) against the matched C0; None unless both executed."""
    if v.get("status") != "executed" or c0.get("status") != "executed":
        return None
    return (v["progress"] - c0["progress"], int(v["complete"]) - int(c0["complete"]))


# ------------------------------------------------------------------ one branch at one refusal, over matched repeats
def category(runs, c0_runs):
    """runs, c0_runs: {repeat: run}. Returns (category, detail). Repeats are matched by index."""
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
        whys = sorted({str(v.get("why")) for v in vs.values()})
        return "not_executable", {**detail, "why": whys}
    if set(st) != {"executed"}:
        return "uncertain", {**detail, "why": "executed in some repeats only"}
    if any(c["status"] != "executed" for c in cs.values()):
        return "uncertain", {**detail, "why": "the matched C0 run is uncertain"}
    cmp = {r: compare(vs[r], cs[r]) for r in reps}
    detail["compare"], detail["delta"] = cmp, {r: delta(vs[r], cs[r]) for r in reps}
    detail["cost"] = {r: vs[r]["cost"] for r in reps}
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


def c0_determinacy(c0_runs):
    """Do the C0 repeats agree on the outcome vector (levels 1-4)?"""
    vs = [c0_vector(r) if not r.get("not_run") else {"status": "not_run"} for _, r in sorted(c0_runs.items())]
    if any(v["status"] != "executed" for v in vs):
        return None
    return len({key(v) for v in vs}) == 1


def refusal(rec):
    """rec: {"key", "task", "runs": {branch: {repeat: run}}, "aliases": {branch: branch it is identical to}}.
    Per branch category; the hindsight-best branch (offline upper bound only); the availability funnel."""
    c0 = rec["runs"].get("C0", {})
    cats = {}
    for b in BRANCHES[1:]:
        if b in rec.get("aliases", {}):
            cats[b] = {"category": "identical", "to": rec["aliases"][b]}
            continue
        c, det = category(rec["runs"].get(b, {}), c0)
        cats[b] = {"category": c, **det}
    real = {b: v for b, v in cats.items() if v["category"] != "identical"}
    eff = [b for b, v in real.items() if v["category"] == "effective"]

    def mean_delta(b):
        ds = [d for d in real[b]["delta"].values() if d is not None]
        return (sum(d[1] for d in ds) / len(ds), sum(d[0] for d in ds) / len(ds))

    def mean_cost(b):
        cs = [c.get("steps", 0) for c in real[b].get("cost", {}).values()]
        return sum(cs) / len(cs) if cs else 0.0
    best = max(eff, key=lambda b: (mean_delta(b), -mean_cost(b))) if eff else "C0"
    if any(v["category"] == "incomplete" for v in real.values()) or any(r.get("not_run") for r in c0.values()):
        funnel = "incomplete"
    elif not real or all(v["category"] == "not_available" for v in real.values()):
        funnel = "no_candidate"
    elif all(v["category"] in ("not_available", "not_executable") for v in real.values()):
        funnel = "no_executable"
    elif eff:
        funnel = "effective"
    elif any(v["category"] == "uncertain" for v in real.values()):
        funnel = "uncertain"
    else:
        funnel = "no_effective"
    return {"key": rec["key"], "task": rec["task"], "branches": cats, "hindsight_best": best, "funnel": funnel,
            "c0_determinate": c0_determinacy(c0)}


def resolve(rec, b):
    """A branch identical to another is scored as that branch."""
    seen = set()
    while b in rec.get("aliases", {}) and b not in seen:
        seen.add(b)
        b = rec["aliases"][b]
    return b


# ------------------------------------------------------------------ policies (runtime inputs only)
def policy_inputs(rec):
    """What a policy may read: the runtime view of the diagnosed refusal and the passive planning availability
    (whether the deployed planner returns a plan on the decision estimate: C1 nominal, C3 eligible revision).
    C2's availability needs a new look (sensing), so it is not passive."""
    rt = json.loads(json.dumps(rec["runtime"]))
    avail = {b: bool(rec.get("planning_available", {}).get(b)) for b in ("C1", "C3")}
    return rt, float(rec["tau"]), avail


def _branch(d):
    return INTERVENTION_TO_BRANCH.get(d["intervention"], "C0")


def first_available(avail, order=("C1", "C3")):
    return next((b for b in order if avail.get(b)), "C0")


POLICIES = {
    # fixed
    "always_C0": ("fixed", lambda rt, tau, av: "C0"),
    "always_C1": ("fixed", lambda rt, tau, av: "C1" if av["C1"] else "C0"),
    "always_C2": ("fixed (senses)", lambda rt, tau, av: "C2"),
    "always_C3": ("fixed", lambda rt, tau, av: "C3" if av["C3"] else "C0"),
    # passive: no new observation
    "A0": ("passive", lambda rt, tau, av: _branch(ARMS.a0(rt, tau))),
    "B3": ("passive", lambda rt, tau, av: _branch(D0.b3(rt, tau))),
    "avail_C1_C3": ("passive", lambda rt, tau, av: first_available(av)),
    "A0_then_avail": ("passive", lambda rt, tau, av: _branch(ARMS.a0(rt, tau)) if _branch(ARMS.a0(rt, tau)) != "C0" else first_available(av)),
    # active: uses the probe chain's results
    "A3": ("active", lambda rt, tau, av: _branch(ARMS.a3(rt, tau))),
    "B1": ("active", lambda rt, tau, av: _branch(D0.b1(rt, tau))),
}


def choose(rec):
    rt, tau, av = policy_inputs(rec)
    return {name: f(rt, tau, av) for name, (_, f) in POLICIES.items()}


def choice_outcome(rec, summ, b):
    """Executed consequence of choosing branch b at this refusal: per-repeat deltas against C0 and flags."""
    b = resolve(rec, b)
    best = summ["hindsight_best"]
    if b == "C0":
        return {"branch": "C0", "deltas": [(0.0, 0)], "unsafe": False, "wrong": False, "uncertain": False,
                "missed": best != "C0"}
    cat = summ["branches"][b]
    c = cat["category"]
    if c in ("not_available", "not_executable"):                       # the robot ends where C0 ends (vetoed C3: unsafe)
        vetoed = any("safety rejection" in str(w) for w in (cat.get("why") or []))
        return {"branch": b, "deltas": [(0.0, 0)], "unsafe": vetoed, "wrong": vetoed, "uncertain": False, "missed": best != "C0", "fell_back": c}
    if c == "uncertain":                                               # review R164-6: a regression in any repeat still counts as wrong
        regress = any(v == "worse" for v in (cat.get("compare") or {}).values()) or any(d is not None and d[0] < 0 for d in (cat.get("delta") or {}).values())
        return {"branch": b, "deltas": [], "unsafe": False, "wrong": bool(regress), "uncertain": True, "missed": False, "uncertain_with_regression": bool(regress)}
    ds = [d for d in cat["delta"].values() if d is not None]
    return {"branch": b, "deltas": ds, "unsafe": c == "unsafe", "wrong": c in ("unsafe", "harmful") or any(d[0] < 0 for d in ds),
            "uncertain": False, "missed": c != "effective" and best != "C0"}


def score(recs, resamples=None):
    """recs: refusal records with runs, runtime, tau, planning_available. Per policy aggregates, the hindsight upper
    bound, the funnel, and task-grouped bootstrap intervals (att2p2_score.bootstrap_diff, unchanged)."""
    summ_all = {r["key"]: refusal(r) for r in recs}
    incomplete = sorted(k for k, v in summ_all.items() if v["funnel"] == "incomplete")
    recs = [r for r in recs if r["key"] not in incomplete]                # only complete matched groups are evidence
    summ = {r["key"]: summ_all[r["key"]] for r in recs}
    choices = {r["key"]: choose(r) for r in recs}
    names = list(POLICIES) + ["hindsight_best"]
    per = {n: [] for n in names}
    for r in recs:
        s = summ[r["key"]]
        for n in names:
            b = s["hindsight_best"] if n == "hindsight_best" else choices[r["key"]][n]
            per[n].append((r["task"], r["key"], choice_outcome(r, s, b)))
    out = {"n_refusals": len(recs), "n_tasks": len({r["task"] for r in recs}), "policies": {}, "funnel": dict(Counter(s["funnel"] for s in summ.values())),
           "categories": {b: dict(Counter(s["branches"][b]["category"] for s in summ.values())) for b in BRANCHES[1:]},
           "refusals": summ, "choices": choices, "incomplete_refusals": incomplete, "questions": questions(recs, summ),
           "branch_rates": branch_rates(recs, summ)}
    rows = defaultdict(dict)
    for n in names:
        xs = per[n]
        scored = [x for x in xs if not x[2]["uncertain"]]
        md = lambda i: sum(sum(d[i] for d in x[2]["deltas"]) / len(x[2]["deltas"]) for x in scored) / len(scored) if scored else None   # noqa: E731
        out["policies"][n] = {"kind": POLICIES[n][0] if n in POLICIES else "hindsight (offline upper bound)",
                              "mean_delta_progress": md(0), "mean_delta_completion": md(1), "scored": len(scored),
                              "uncertain": len(xs) - len(scored), "unsafe": sum(x[2]["unsafe"] for x in xs),
                              "wrong": sum(x[2]["wrong"] for x in xs), "missed_benefit": sum(x[2]["missed"] for x in xs),
                              "intervened": sum(x[2]["branch"] != "C0" for x in xs),
                              "chose_unavailable": sum("fell_back" in x[2] for x in xs),
                              "uncertain_with_regression": sum(bool(x[2].get("uncertain_with_regression")) for x in xs)}
        for task, k, o in scored:
            rows[(task, k)][n] = sum(d[0] for d in o["deltas"]) / len(o["deltas"])
    full = [(t, v) for (t, _), v in rows.items() if all(n in v for n in names)]
    for v in [v for _, v in full]:
        v["zero"] = 0.0
    passive = [n for n in POLICIES if POLICIES[n][0] == "passive"]
    best_passive = max(passive, key=lambda n: (-9 if out["policies"][n]["mean_delta_progress"] is None else out["policies"][n]["mean_delta_progress"], -out["policies"][n]["wrong"])) if passive else None
    out["strongest_passive"] = {"policy": best_passive, "note": "chosen on the same data: optimistic for passive, so conservative for the active comparison"}
    kw = {"resamples": resamples} if resamples else {}
    out["intervals"] = {
        "A_availability: hindsight_best - C0": S.bootstrap_diff(full, "hindsight_best", "zero", **kw),
        **{f"B_selection: {n} - C0": S.bootstrap_diff(full, n, "zero", **kw) for n in passive},
        **{f"C_active: {n} - {best_passive}": S.bootstrap_diff(full, n, best_passive, **kw) for n in POLICIES if POLICIES[n][0] == "active" and best_passive},
    }
    out["n_fully_scored"] = len(full)
    return out


def questions(recs, summ):
    """Refusal-level counts for the questions A-C (complete matched groups only). A: some intervention distinct
    from C0 has a plan; B: some intervention executes and passes safety validation in every repeat (not vetoed, not
    unsafe); C: some intervention beats C0 in every repeat (effective). D and E are the policy comparisons."""
    out = {"n": len(recs), "A_available": 0, "B_executable_and_safe": 0, "C_effective": 0, "none_available": 0, "none_executable": 0, "none_effective": 0}
    for r in recs:
        cats = [v["category"] for v in summ[r["key"]]["branches"].values() if v["category"] != "identical"]
        a = any(c not in ("not_available",) for c in cats)
        b = any(c in ("effective", "harmful", "no_effect") or c == "uncertain" for c in cats)
        c = any(c == "effective" for c in cats)
        out["A_available"] += a
        out["B_executable_and_safe"] += b
        out["C_effective"] += c
        out["none_available"] += not a
        out["none_executable"] += a and not b
        out["none_effective"] += b and not c
    out["note"] = "B counts a branch executed safely in all repeats (uncertain = executed, outcomes disagree); A-C are nested"
    return out


def branch_rates(recs, summ):
    """Per branch over complete refusals: planned, available, executed, safety-rejected (the isolated harness's
    true-scene guard, an oracle check: reported separately, it is not a deployable safety mechanism), unsafe,
    effective, harmful, no effect, uncertain; plus repeat-level counts."""
    out = {}
    for b in BRANCHES:
        cat = Counter(summ[r["key"]]["branches"][b]["category"] for r in recs) if b != "C0" else Counter()
        runs = [run for r in recs for run in r["runs"].get(b, {}).values()]
        out[b] = {"refusals": len(recs), "categories": dict(cat), "repeat_runs": len(runs),
                  "repeat_available": sum(bool((x.get("decision") or {}).get("available")) for x in runs),
                  "repeat_executed": sum(bool(x.get("executed")) and not x.get("alias_of") for x in runs),
                  "repeat_aliased": sum(bool(x.get("alias_of")) for x in runs),
                  "repeat_oracle_safety_rejection": sum(bool((x.get("safety") or {}).get("safety_rejection")) for x in runs),
                  "repeat_monitor_stop": sum(bool((x.get("safety") or {}).get("monitor_stop")) for x in runs),
                  "repeat_disturbed": sum(bool((x.get("safety") or {}).get("disturbed")) for x in runs)}
    return out
