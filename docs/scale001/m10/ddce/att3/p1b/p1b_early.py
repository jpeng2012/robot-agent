"""ATT3-P1b earlier-intervention episodes (decision D15). One full deployed episode per arm and repeat, from the
task's original initial scene, with the initial-plan hook (p1b_branch.initial_plan_hook) replacing only the
episode's first nominal plan. Dependencies are injected, so the same code runs on the D2 fake world (tests) and on
the real backend (p1b_pilot.early_worker).

Seeding (D15): three predetermined repeat seeds per task, identical for every competing arm of the task:
  repeat 1   the deployed seeding of the archived development episode: controller seed = task seed x 100, its
             counter reset, numpy's and Python's global generators (and torch's if loaded) = task seed
             (a4_run worker / p1a_pilot.worker)
  repeat r   d2_branch.rep_seed(task seed, r) = task seed x 1000 + 950 + r, applied by d2_branch.seed_all to the
  (2, 3)     global generators and every controller's seed attribute, the counter reset
Controlled: the task and its initial scene (a fresh simulator per episode, built from the task by the deployed
builder and reset by the deployed loop), the global generators, the controllers' seeds and counters.
NOT controlled (stated): renderer state (d2_branch.seed_all: "rendering is not controlled by any seed"), physics
nondeterminism from threading or floating-point order if any, and wall-clock-dependent planner budgets (a planner
timeout may end a search at a different node count).
Equivalence check per task: (a) the physical state at the first plan has ONE digest across every arm and repeat (the
initial scene is preserved); (b) within a repeat, every arm reaches the first plan with the same digest of the
physical state and the estimate (matched start), else that repeat is not compared (p1b_rounds.early_summary);
(c) C0e repeat 1 is compared with the archived development episode (end, steps, moves, refusals): reported, an
integrity link to the archive, not a gate on the comparisons.
Same-state verification vs repetitions: the refusal-site arms restore ONE captured state S and repeat the
continuation (same-state intervention verification); these arms are independent full-episode repetitions in which
the episode before the first plan is re-run, so their starts are equal by seeding, not by restoration."""
import hashlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE.parent / "p1a", HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import p1a_branch as PB  # noqa: E402
import p1b_branch as GB  # noqa: E402

BR = PB.BR
REPEATS = (1, 2, 3)


def repeat_seed(task_seed, r):
    """The seed specification of repeat r (D15)."""
    r = int(r)
    return {"repeat": r, "globals": int(task_seed), "controller": int(task_seed) * 100} if r == 1 else \
        {"repeat": r, "globals": BR.rep_seed(task_seed, r), "controller": BR.rep_seed(task_seed, r)}


def apply_seed(spec, ctls, seed_globals):
    """Set the repeat's seeds on the global generators and every controller with a `seed` (counters reset)."""
    seed_globals(spec["globals"])
    for c in ctls:
        if hasattr(c, "seed"):
            c.seed = spec["controller"]
        if isinstance(getattr(c, "cnt", None), dict):
            c.cnt["n"] = 0


def _sha(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, default=str).encode()).hexdigest()


def episode(W59, G, make_sim, task, level, make_ctls, decide, spec, seed_globals, physics_digest, end_goals, refusal_errors=()):
    """One arm-repeat episode. Returns the row (start digests, hook record, episode outcome)."""
    sim = make_sim()
    ctls = make_ctls()
    apply_seed(spec, ctls, seed_globals)
    seen = {}

    def digest(m, st):
        seen["physics"] = physics_digest(sim)
        seen["estimate"] = _sha([[round(float(v), 9) for v in s[:3]] for s in st])
        return _sha([seen["physics"], seen["estimate"]])
    t0, ep, stop = time.time(), None, None
    with GB.initial_plan_hook(G, decide, digest=digest) as h:
        try:
            ep = W59.run(sim, task, f"safe@{level}", *ctls)
        except refusal_errors as x:                                      # a safety stop or an authorization refusal
            stop = f"{type(x).__name__}: {x}"[:300]
    row = {"repeat": spec["repeat"], "seed": spec, "start_digest": h["start_digest"], "physics_at_first_plan": seen.get("physics"),
           "estimate_at_first_plan": seen.get("estimate"), "hook_fired": h["fired"], "hook_used": h["used"], "planning_s": h["planning_s"],
           "decision": h["decision"], "p1b": h.get("p1b"), "seconds": round(time.time() - t0, 3)}
    if ep is None:
        row["episode"] = {"safety_stop": stop}
        return row
    g = end_goals(sim, task)
    row["episode"] = {"end": ep.get("end"), "steps": ep.get("steps"), "goals_met": list(ep.get("goals_met") or []),
                      "within_official_horizon": ep.get("within_official_horizon", True), "goal_check_agrees": [bool(x) for x in g] == [bool(x) for x in ep.get("goals_met") or []],
                      "moves": [{k: mv.get(k) for k in ("object", "candidate", "steps", "grasped", "stop")} for mv in ep.get("moves") or []],
                      "refusals": [{k: r.get(k) for k in ("after_moves", "object")} for r in ep.get("refusals") or []],
                      "plans": [{k: p.get(k) for k in ("action", "reason", "method")} for p in ep.get("plans") or []],
                      "planning_s": h["planning_s"], "hook_used": h["used"]}
    return row


def scene_check(rows):
    """(a) one physical digest at the first plan across every arm and repeat; (b) per repeat, one start digest."""
    phys = {r.get("physics_at_first_plan") for r in rows}            # a missing digest is unmatched, never skipped (F15)
    per = {}
    for r in rows:
        per.setdefault(r["repeat"], set()).add(r.get("start_digest"))
    return {"initial_scene_preserved": len(phys) == 1 and None not in phys,
            "matched_start_per_repeat": {k: len(v) == 1 and None not in v for k, v in sorted(per.items())}}


def archive_link(c0e_rep1, archived_episode):
    """C0e repeat 1 against the archived development episode of the same task (reported)."""
    if not c0e_rep1 or not archived_episode:
        return {"compared": False}
    e = c0e_rep1.get("episode") or {}
    keys = {"end": (e.get("end"), archived_episode.get("end")), "steps": (e.get("steps"), archived_episode.get("steps")),
            "moves": (len(e.get("moves") or []), len(archived_episode.get("moves") or [])),
            "refusals": (len(e.get("refusals") or []), len(archived_episode.get("refusals") or []))}
    return {"compared": True, "equal": all(a == b for a, b in keys.values()), "fields": keys}
