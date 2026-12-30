#!/usr/bin/env python3
"""V2-F060: why no feasible plan is constructed or executed, particularly under pose uncertainty. DIAGNOSTIC ONLY: no
controller, planner, observer, threshold or task is changed and nothing here is a candidate for adoption.

  python v2_f060_study.py episodes     # the planning-failure episodes of F059's recorded fresh-seed runs to examine
  python v2_f060_study.py freeze       # docs/v2_f060/protocol.json (definitions, before any diagnostic episode)
  python v2_f060_study.py summary      # docs/v2_f060/summary.json

Two kinds of evidence, never mixed in one count:
  RECORDED   F059's frozen fresh-seed runs (traces/v2/f059/compose/{f1r1,f2r1,f1r2}; docs/v2_f059/results.tar.gz):
             conditions `fixed` (F057, the official baseline) and `safe` (F059). Nothing is rerun for these.
  DIAGNOSTIC new episodes of the unchanged F059 controller on the same tasks (v2_f060_worker.diagnose), with read-only
             copies of every decision's state. Closed-loop episodes are not bit-reproducible, so a diagnostic episode
             is another draw of the same task and level, not the recorded episode."""
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "docs" / "v2_f060"
TRACES = ROOT / "traces" / "v2" / "f060"
F059 = ROOT / "traces" / "v2" / "f059"
RUNS = {"f1r1": "f1", "f2r1": "f2", "f1r2": "f1"}                       # recorded run -> task block
DIAGNOSED = ["f1r1", "f2r1"]                                            # one diagnostic episode per task and level: the tasks of these runs (all 217)
SETS, LEVELS = ["distinct", "similar", "twin"], ["clean", "nominal"]
BASE, CANDIDATE = "fixed", "safe"                                       # F057 (official baseline), F059 (experimental candidate)
HORIZON = 750
REFUSED, NO_PLAN = "next move not feasible in the observed scene", "abstain"
PRIMARY = ["no state at the first look", "no initial plan", "refused move", "no state at a later look", "manipulation stopped", "placement", "over the horizon"]
PLANNING = PRIMARY[1:3]
ORIGINS = ["plan held only in the estimate (pose or size error at the plan)", "placement or execution error of an earlier move", "scene changed after the plan (harness event or disturbance)",
           "estimate at the refusing look (pose or size error)", "inconsistent"]
MECHANISMS = ["pose error: the deployed planner succeeds with the true poses", "size or obstacle estimate: the deployed planner succeeds only on the full true scene", "move bound: a sequence exists within four moves but not within the moves left",
              "temporary placements: a sequence exists on the finer grid", "conservative constraint: a sequence exists with one constraint relaxed", "combination: a sequence exists only with all settings relaxed",
              "no sequence found by any setting"]
NEAR_M = [0.002, 0.005, 0.010]                                          # feasibility boundary: clearance margins within these distances of zero


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _jsonl(pattern):
    out = []
    for f in sorted(ROOT.glob(pattern)):
        out += [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
    return out


def recorded(run):
    """{task id: {'set', 'kind', 'seed', condition: episode}} of a recorded run: resolvable sets, valid under every condition."""
    by = {}
    for s in SETS:
        for r in _jsonl(f"traces/v2/f059/compose/{run}/{s}_[0-9].jsonl"):
            if all(e.get("valid") for e in r["conditions"].values()):
                by[r["id"]] = {"set": r["set"], "kind": r["kind"], "seed": r["seed"], **r["conditions"]}
    return by


def done(e):
    return bool(e.get("complete") and e["steps"] <= HORIZON)


# ----------------------------------------------------------------------------------------------- recorded: taxonomy
def primary(e):
    """Primary category (one of PRIMARY) of an episode that did not complete within the horizon: the event that ended
    it. None if it completed. From the episode's own record."""
    if done(e):
        return None
    end = e.get("end")
    if end == "complete":
        return PRIMARY[6]
    if end == NO_PLAN:
        return PRIMARY[1]
    if end == REFUSED:
        return PRIMARY[2]
    if end == "perception abstain":
        return PRIMARY[0] if not e["moves"] and not e["plans"] else PRIMARY[3]
    if end in ("monitor stop", "no grasp"):
        return PRIMARY[4]
    return PRIMARY[5]


def _both_twins(e):
    return bool((e.get("event") or {}).get("look_alikes_both_displaced"))


def secondary(e, cond):
    """Contributing factors and sub-category of a not-completed episode (recorded facts only)."""
    p, out = primary(e), {}
    looks = e["looks"].get(cond, [])
    out["moves"], out["steps"], out["event_before"] = len(e["moves"]), int(e["steps"]), bool(e.get("event"))
    out["replan"] = None if not e.get("replans") else ("sequence found" if e["plans"][-1]["action"] == "SELECT" else "no sequence")
    if p == PRIMARY[1]:
        out["reason"] = e["plans"][0].get("reason")
        out["planner_on_true_scene"] = "plan" if e.get("harness_plan_on_truth") == "SELECT" else "none"
    if p == PRIMARY[2]:
        rf = e["refusals"][-1]
        out["after_moves"] = int(rf["after_moves"])
        out["stage"] = "after 1 move" if rf["after_moves"] <= 1 else "after 2 or 3 moves"
        out["planner_test_on_true_scene"] = "passes" if rf["harness_move_check_on_truth"] else "fails"
        c = rf["checks"]
        out["first_failing_check"] = max(("transport", "grasp_clearance", "placement_clearance", "joint_margin"), key=lambda k: c[k])
        out["checks"] = c
    if p in (PRIMARY[0], PRIMARY[3]):
        out["must_remain_abstention"] = _both_twins(e)                  # both identical cubes displaced: identity cannot be observed
        out["last_look"] = [o.get("status") for o in (looks[-1].get("objects") or [])] if looks else []
        out["overview_taken"] = bool(looks and looks[-1].get("after_overview"))
    if p == PRIMARY[4]:
        out["stop"] = (e["moves"][-1].get("stop") if e["moves"] else None) or ("no grasp" if e.get("end") == "no grasp" else "stop during the move to the overview pose")
        out["no_grasp"] = bool(e.get("end") == "no grasp")
    if p == PRIMARY[5]:
        out["goals_not_met"] = [i for i, g in enumerate(e.get("goals_met") or []) if not g]
        last = {}
        for mv in e["moves"]:
            last[mv["object"]] = mv
        out["own_move_out_of_tolerance"] = [i for i in out["goals_not_met"] if i in last and not last[i].get("complete")]
        out["moved_after_its_move"] = [i for i in out["goals_not_met"] if i in last and last[i].get("complete")]
        out["never_moved"] = [i for i in out["goals_not_met"] if i not in last]
    errs = [o["xy_m"] for o in (looks[-1].get("error") or []) if o.get("xy_m") is not None] if looks else []
    out["last_look_xy_error_m"] = [float(x) for x in errs]
    return out


def taxonomy():
    """RECORDED: primary categories of every not-completed episode of `fixed` and `safe`, by level, with paired task ids."""
    out = {"runs": list(RUNS), "episodes_per_level": 0, "by": {}, "tasks": {}}
    rows = {run: recorded(run) for run in RUNS}
    out["episodes_per_level"] = int(sum(len(v) for v in rows.values()))
    out["tasks_distinct"] = len(set().union(*[set(v) for v in rows.values()]))
    for lv in LEVELS:
        for c in (BASE, CANDIDATE):
            cd, cnt, sub, ids = f"{c}@{lv}", Counter(), {p: Counter() for p in PRIMARY}, {p: [] for p in PRIMARY}
            for run, by in rows.items():
                for i, r in by.items():
                    p = primary(r[cd])
                    if p is None:
                        continue
                    s = secondary(r[cd], cd)
                    cnt[p] += 1
                    ids[p].append(f"{i}/{run}")
                    key = {PRIMARY[0]: lambda: "identity unobservable" if s["must_remain_abstention"] else "other",
                           PRIMARY[1]: lambda: f"planner on the true scene: {s['planner_on_true_scene']}; {s['reason']}",
                           PRIMARY[2]: lambda: f"{s['stage']}; planner's test on the true scene {s['planner_test_on_true_scene']}; {'after the event' if s['event_before'] else 'no event'}" + ("; replan: " + s["replan"] if s["replan"] else ""),
                           PRIMARY[3]: lambda: ("identity unobservable" if s["must_remain_abstention"] else "other") + f"; after {s['moves']} move(s)",
                           PRIMARY[4]: lambda: "no grasp" if s["no_grasp"] else str(s["stop"]),
                           PRIMARY[5]: lambda: "own move out of tolerance" if s["own_move_out_of_tolerance"] else "moved after its move" if s["moved_after_its_move"] else "never moved",
                           PRIMARY[6]: lambda: "completed after the horizon"}[p]()
                    sub[p][key] += 1
            n = out["episodes_per_level"]
            out["by"][cd] = {"complete": n - int(sum(cnt.values())), "not_completed": int(sum(cnt.values())),
                             "primary": {p: {"episodes": int(cnt[p]), "share_of_failures": round(cnt[p] / max(1, sum(cnt.values())), 3), "points_if_all_recovered": round(100.0 * cnt[p] / n, 1), "sub": dict(sub[p].most_common())} for p in PRIMARY}}
            out["tasks"][cd] = ids
    return out


# ------------------------------------------------------------------------------------------------ diagnostic episodes
def selection():
    """Tasks of the DIAGNOSED runs whose recorded `fixed` or `safe` episode at a level ended without a plan or at a
    refused move, or whose `safe` episode replanned. One diagnostic episode (`safe`) per such task and level."""
    tasks, eps = {}, []
    for b in ("f1", "f2"):
        for s in SETS:
            for t in json.loads((F059 / "tasks" / b / f"{s}.json").read_text()):
                tasks[t["id"]] = t
    for run in DIAGNOSED:
        by = recorded(run)
        for lv in LEVELS:
            for i in sorted(by):
                f, x = by[i][f"{BASE}@{lv}"], by[i][f"{CANDIDATE}@{lv}"]
                if primary(f) in PLANNING or primary(x) in PLANNING or x.get("replans"):
                    eps.append({"task": tasks[i], "level": lv, "source": run, "recorded": {BASE: primary(f) or "complete", CANDIDATE: primary(x) or "complete", "replans": int(x.get("replans") or 0)}})
    return eps


def episodes():
    eps = selection()
    TRACES.mkdir(parents=True, exist_ok=True)
    (TRACES / "episodes.json").write_text(json.dumps(eps) + "\n")
    c = Counter((e["level"], e["source"]) for e in eps)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "episodes.json").write_text(json.dumps({"episodes": len(eps), "by_level_and_run": {f"{k[0]}/{k[1]}": v for k, v in sorted(c.items())}, "sha256": sha(TRACES / "episodes.json"),
                                                   "list": [{"id": e["task"]["id"], "level": e["level"], "source": e["source"], "recorded": e["recorded"]} for e in eps]}, indent=1) + "\n")
    print(len(eps), dict(c))


def protocol():
    import v2_f060_worker as W
    return {"feature": "V2-F060", "kind": "diagnostic only: no controller, planner, observer, threshold, task or frozen file is changed; nothing is a candidate for adoption; F057 stays the official baseline",
            "question": "why does the agent fail to construct or execute a feasible plan, particularly under pose uncertainty, and how much completion could at most be recovered by resolving each cause?",
            "recorded": {"source": "F059's frozen fresh-seed runs, traces/v2/f059/compose/{f1r1,f2r1,f1r2} (docs/v2_f059/results.tar.gz, sha256 " + sha(ROOT / "docs" / "v2_f059" / "results.tar.gz") + ")",
                         "conditions": {BASE: "F057, the official baseline", CANDIDATE: "F059, experimental candidate"}, "unit": "episode (task, level, run); 217 tasks, 304 episodes per level and condition",
                         "primary_categories": PRIMARY, "primary_rule": "the event that ended the episode, read from its record (v2_f060_study.primary); mutually exclusive; sub-categories and contributing factors by v2_f060_study.secondary",
                         "limits": "the recorded rows hold the planner's test of a refused move on the true scene, the count of candidates failing each check, and every look's pose error, but not the estimated or the true state, no replan on "
                                   "the true scene, and no check independent of the planner's model"},
            "diagnostic": {"why_new_episodes": "the states the controller decided on were not stored; mid-episode states depend on the policy's execution and cannot be rebuilt from the records",
                           "selection": "tasks of runs " + ", ".join(DIAGNOSED) + " (all 217 fresh resolvable tasks, one run each) whose recorded `fixed` or `safe` episode at a level ended without a plan or at a refused move, or whose "
                                        "`safe` episode replanned; one new `safe` episode per such task and level (F059's episode equals F057's up to the first refused move, so it contains F057's failure point)",
                           "episodes": json.loads((OUT / "episodes.json").read_text())["episodes"], "episodes_sha256": sha(TRACES / "episodes.json"),
                           "worker": W.__doc__, "worker_sha256": sha(ROOT / "v2_f060_worker.py"),
                           "not_the_recorded_episode": "a diagnostic episode is another draw; it may end differently from the recorded one. Counts from diagnostic episodes are reported as such and never added to recorded counts",
                           "controller_unchanged": "v2_f059_worker.run is called unchanged; the taps copy values and return the originals; ground truth is read for the records only"},
            "feasibility": {"A": "estimated state: the episode's own model and state", "B1": "oracle poses: the episode's model with only the task objects' poses replaced by the true ones (estimated sizes, obstacles, candidates and constraints kept)",
                            "B2": "oracle scene: F052's harness model of the true scene (true poses, sizes and extra object); this is what the recorded `harness_*` fields used",
                            "B3": "oracle sizes: that harness model (true sizes and extra object) on the estimated poses; with B1 it separates pose error from size and obstacle error",
                            "C": "reference, independent of the planner's geometric model: the scripted experts execute in the simulator from the copied simulator state. A move is reference-feasible if at least one grasp candidate "
                                 "completes it without a monitor stop (`ok`); `clean` also requires that no other object moved more than " + str(W.DISTURBED_M) + " m. A sequence is reference-feasible if its execution meets every goal",
                            "confusion": "refused terminal moves: A against C. Accepted moves have no scripted reference: their outcome under the POLICY is reported separately and is not called reference feasibility",
                            "margins": "v2_f060_worker.move_slack: the planner's own clearance and joint tests as distances; `geometry_m` >= 0 and `carry_m` >= 0 exactly when the planner accepts",
                            "near_boundary_m": NEAR_M},
            "oracle_ablation": {"1": "estimated state (as deployed)", "2": "oracle poses (B1), deployed planner and settings: the refused move, the rest of the plan, and a plan or replan within the same move bound",
                                "3": "oracle scene (B2), the same", "claim": "planning-level only. A plan on true poses is not a completed task; execution-level evidence is the scripted reference (C), which is not the policy and injects no harness event"},
            "completeness": {"when": "terminal planning failures for which the deployed planner finds no sequence on the true scene", "variants": W.VARIANTS, "fine_grid": [list(map(float, W.FINE_X)), list(map(float, W.FINE_Y))],
                             "rule": "the same search with one setting changed at a time; a sequence found counts as a feasible alternative only if the scripted experts execute it to every goal (at most " + str(W.MAX_SEQUENCES) + " distinct sequences per decision)",
                             "mechanisms": MECHANISMS, "mechanism_rule": "first that applies, in this order; `conservative constraint` names the constraint",
                             "not_examined": "grasp-candidate generation is used as deployed (no denser candidate set exists); object-on-object placements and regrasps are outside the action set"},
            "propagation": {"chain": ["as planned (the plan's state with its planned placements, the plan's obstacles)", "the true scene at the plan with the planned placements", "the same with each moved object where its move actually left it",
                                      "the true scene now", "the estimate now (the refusal)"],
                            "origins": ORIGINS, "origin_rule": "the first link of the chain on which the planner's test of the refused move fails: link 2 -> origin 1, link 3 -> origin 2, link 4 -> origin 3, link 5 only -> origin 4; link 1 failing -> inconsistent"},
            "bounds": {"theoretical": "every recorded failure of a category recovered: episodes / 304 per level, in points", "planning": "share of DIAGNOSTIC terminal planning failures with a demonstrated alternative plan, by evidence level (B1, B2, variant)",
                       "execution": "share with a sequence the scripted experts completed, and within the steps left in the horizon; scripted experts are not the policy: this is not a measured closed-loop gain",
                       "no_end_to_end_claim": "no intervention is run; no completion gain is claimed"},
            "integrity": "F057, F058 and F059 commits, findings, frozen files and task lists are not modified; earlier manifests are re-hashed at the end"}


def freeze():
    p = OUT / "protocol.json"
    if p.exists():
        sys.exit(f"{p} exists: the protocol is frozen")
    p.write_text(json.dumps(protocol(), indent=1, default=float) + "\n")
    print("frozen", sha(p))


# ------------------------------------------------------------------------------------------------ diagnostic: summary
def diag():
    return _jsonl("traces/v2/f060/diag/d_[0-9].jsonl")


def _q(v):
    v = [float(x) for x in v if x is not None]
    if not v:
        return {"n": 0}
    return {"n": len(v), "median": float(np.median(v)), "p25": float(np.percentile(v, 25)), "p75": float(np.percentile(v, 75)), "p90": float(np.percentile(v, 90)), "max": float(max(v)), "min": float(min(v))}


def _mm(d):
    return {k: (round(1000 * x, 2) if k != "n" else x) for k, x in d.items()}


def _first_refusal(r):
    return next((p for p in r["points"] if p["kind"] == "refusal"), None)


def _terminal(r):
    return next((p for p in r["points"] if p["terminal"]), None)


def _stage(p):
    made = sum(q["kind"] == "move" for q in p["_before"])
    return "after 1 move" if made <= 1 else "after 2 or 3 moves"


def _rows():
    rows = diag()
    for r in rows:
        for k, p in enumerate(r["points"]):
            p["_before"] = r["points"][:k]
            p["_key"] = r["key"]
    return rows


def origin(p):
    """ORIGINS: the first link of the chain on which the planner's test of the refused move fails."""
    c = p["chain"]
    if not c["as_planned"]:
        return ORIGINS[4]
    if not c["true_initial_with_planned_placements"]:
        return ORIGINS[0]
    if c.get("true_initial_with_actual_placements") is False:
        return ORIGINS[1]
    if not c["true_now"]:
        return ORIGINS[2]
    return ORIGINS[3]


def factor(p, key="option"):
    """For a decision the estimate refused and the true scene allows: which half of the difference is enough?"""
    ok = lambda x: (p[x][key] is not None) if key == "option" else (p["replan"][x]["action"] == "SELECT")     # noqa: E731
    b1, b3 = ok("B1"), ok("B3")
    return "true poses alone are enough" if b1 and not b3 else "true sizes and obstacle alone are enough" if b3 and not b1 else "either alone is enough" if b1 and b3 else "both are needed"


def _blocking(side):
    """Of a move the planner's test rejects: what the best candidate fails on (the nearest-to-passing candidate)."""
    if side["carry_m"] < 0:
        return "minimum carry distance"
    best = max(side["candidates"], key=lambda e: min(e["grasp_m"], e["place_m"], 0 if e.get("joint_rad", 0) >= 0 else -1))
    if min(best["grasp_m"], best["place_m"]) >= 0:
        return "joint margin"
    w = "grasp" if best["grasp_m"] <= best["place_m"] else "place"
    by = best[w + "_by"]
    return f"{w} clearance: {by[1]} against {'the extra object' if by[0] == 'extra' else 'a task object'}"


def mechanism(p):
    """MECHANISMS for a terminal planning failure, first that applies; and the evidence behind it."""
    plan = (lambda x: p["replan"][x]) if p["kind"] == "refusal" else (lambda x: p[x])
    if plan("B1")["action"] == "SELECT":
        return MECHANISMS[0], "B1"
    if plan("B2")["action"] == "SELECT":
        return MECHANISMS[1], "B2"
    c = p.get("completeness") or {}
    hit = [k for k, v in c.items() if v["action"] == "SELECT"]
    if "moves_4" in hit:
        return MECHANISMS[2], "moves_4"
    if "fine_grid" in hit:
        return MECHANISMS[3], "fine_grid"
    one = [k for k in ("body_gap_0", "joint_margin_0", "min_carry_2cm") if k in hit]
    if one:
        return MECHANISMS[4], "+".join(one)
    if "all" in hit:
        return MECHANISMS[5], "all"
    return MECHANISMS[6], None


def _reference(p):
    ref = p.get("reference") or {}
    seqs = ref.get("sequences") or []
    return {"sequence_found": bool(seqs), "sequence_completed": bool(any(s["complete"] for s in seqs)),
            "completed_steps": min([s["steps"] for s in seqs if s["complete"]] or [None], key=lambda x: x if x is not None else 1e9),
            "sequence_ends": [s["end"] for s in seqs], "move_ok": (ref.get("move") or {}).get("ok"), "move_clean": (ref.get("move") or {}).get("clean")}


def _spent(r, p):
    return int(r["episode"]["steps"]) if p["terminal"] else int(p["move_steps_before"])


def summary():
    rows = _rows()
    eps = {f"{e['task']['id']}@{e['level']}": e for e in json.loads((TRACES / "episodes.json").read_text())}
    out = {"feature": "V2-F060", "protocol_sha256": sha(OUT / "protocol.json"), "recorded": taxonomy()}
    out["recorded"]["accepted_moves_under_the_policy"] = _accepted_recorded()
    out["recorded"]["refusal_pose_error_mm"] = _recorded_errors()
    # ---- the diagnostic episodes
    cons = [bool(p.get("consistent")) for r in rows for p in r["points"]]
    rep = Counter()
    for r in rows:
        rec = eps[r["key"]]["recorded"]
        rep[(rec[CANDIDATE], primary(r["episode"]) or "complete")] += 1
    out["diagnostic"] = {"episodes": len(rows), "selected": len(eps), "by_level": dict(Counter(r["level"] for r in rows)), "decisions": len(cons), "decisions_reproduced_from_the_copy": int(sum(cons)),
                         "ends": {lv: dict(Counter(primary(r["episode"]) or "complete" for r in rows if r["level"] == lv)) for lv in LEVELS},
                         "recorded_safe_end_vs_diagnostic_end": {f"{a} -> {b}": v for (a, b), v in sorted(rep.items(), key=lambda x: -x[1])},
                         "same_end_as_the_recorded_safe_episode": int(sum(v for (a, b), v in rep.items() if a == b)),
                         "reference_repeatable": dict(Counter(str(((p.get("reference") or {}).get("move") or {}).get("repeatable")) for r in rows for p in r["points"] if p["terminal"] and p["kind"] == "refusal"))}
    table = []
    for r in rows:
        e, fr, tm = r["episode"], _first_refusal(r), _terminal(r)
        row = {"key": r["key"], "id": r["id"], "set": r["set"], "kind": r["kind"], "level": r["level"], "source": r["source"], "end": primary(e) or "complete", "moves": len(e["moves"]), "steps": int(e["steps"]),
               "event": (e.get("event") or {}).get("kind"), "replans": int(e.get("replans") or 0)}
        p0 = r["points"][0] if r["points"] else None
        if p0 is not None and p0["kind"] == "plan":
            row["initial_plan"] = {x: p0[x]["action"] for x in ("A", "B1", "B3", "B2")}
            row["initial_plan"]["same_sequence_on_the_true_scene"] = p0["B2"].get("same_sequence")     # the worker's flag: also compares the yaw of the targets, which follows the state, so it is False whenever poses differ; not used
            if p0["action"] == "SELECT":
                order = lambda q: [(x["object"], bool(x.get("buffer")), round(x["target"][0], 4), round(x["target"][1], 4)) for x in q["steps"]]     # noqa: E731
                row["initial_plan"]["same_moves"] = {x: (bool(order(p0[x]) == order(p0)) if p0[x]["action"] == "SELECT" else None) for x in ("B1", "B3", "B2")}
                row["initial_plan"]["same_moves_and_grasps"] = {x: (bool(order(p0[x]) == order(p0) and [y["candidate"] for y in p0[x]["steps"]] == [y["candidate"] for y in p0["steps"]]) if p0[x]["action"] == "SELECT" else None) for x in ("B1", "B3", "B2")}
            if p0["action"] != "SELECT":
                row["initial_plan"]["reason"] = p0["reason"]
                row["initial_plan"]["goal_configuration_clear"] = p0.get("goal_configuration_clear")
        if fr is not None:
            row["first_refusal"] = {"stage": _stage(fr), "after_event": bool(e.get("event")), "origin": origin(fr), "chain": {k: v for k, v in fr["chain"].items()},
                                    "move": {x: fr[x]["option"] is not None for x in ("A", "B1", "B3", "B2")}, "blocking": {x: (None if fr[x]["feasible"] else _blocking(fr[x])) for x in ("A", "B2")},
                                    "margin_m": {x: fr[x]["geometry_any_m"] for x in ("A", "B1", "B3", "B2")}, "carry_m": fr["A"]["carry_m"],
                                    "rest_of_plan": {x: fr["rest_of_plan"][x]["feasible"] for x in ("A", "B1", "B2")}, "replan": {x: fr["replan"][x]["action"] == "SELECT" for x in ("A", "B1", "B3", "B2")},
                                    "moves_left": fr["moves_left"], "xy_error_m": [x["xy_m"] for x in fr["pose_error"]], "object_xy_error_m": fr["pose_error"][fr["object"]]["xy_m"], "yaw_error_rad": [x["yaw_rad"] for x in fr["pose_error"]],
                                    "radius_error_m": [a - b for a, b in zip(fr["radius"]["A"], fr["radius"]["B2"])]}
        if tm is not None:
            mech, ev = mechanism(tm)
            row["terminal"] = {"kind": "no initial plan" if tm["kind"] == "plan" else "refused move", "mechanism": mech, "evidence": ev, "completeness": {k: v["action"] == "SELECT" for k, v in (tm.get("completeness") or {}).items()},
                               "reference": _reference(tm), "steps_spent": _spent(r, tm)}
            lk = e["looks"].get(f"{CANDIDATE}@{r['level']}", [])
            row["terminal"]["object_states_at_the_last_look"] = [o.get("status") for o in (lk[-1].get("objects") or [])] if lk else []
            ref = row["terminal"]["reference"]
            row["terminal"]["completed_within_the_horizon"] = bool(ref["sequence_completed"] and row["terminal"]["steps_spent"] + ref["completed_steps"] <= HORIZON)
            if tm["kind"] == "refusal":
                row["terminal"]["move"] = {x: tm[x]["option"] is not None for x in ("A", "B1", "B3", "B2")}
                row["terminal"]["origin"], row["terminal"]["stage"] = origin(tm), _stage(tm)
        table.append(row)
    out["episodes"] = table
    out["feasibility"] = _feasibility(rows)
    out["oracle_ablation"] = _oracle(rows, table)
    out["completeness"] = _completeness(rows, table)
    out["propagation"] = _propagation(rows, table)
    out["recoverability"] = _recoverability(out, table)
    out["supplement"] = _supplement(rows, table, out)
    for r in rows:
        for p in r["points"]:
            p.pop("_before", None)
            p.pop("_key", None)
    (OUT / "summary.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps({k: out[k] for k in ("diagnostic", "feasibility", "oracle_ablation", "completeness", "propagation", "recoverability", "supplement")}, indent=1, default=float))


def _accepted_recorded():
    """RECORDED: every move the estimate accepted, and what the POLICY then did (not a reference: the policy can fail a feasible move)."""
    out = {}
    for lv in LEVELS:
        for c in (BASE, CANDIDATE):
            n = Counter()
            for run in RUNS:
                for r in recorded(run).values():
                    for mv in r[f"{c}@{lv}"]["moves"]:
                        n["accepted"] += 1
                        n["monitor stop" if mv.get("stop") else "no grasp" if not mv.get("grasped") else "placed within tolerance" if mv.get("complete") else "placed out of tolerance"] += 1
            out[f"{c}@{lv}"] = dict(n)
    return out


def _recorded_errors():
    """RECORDED: position error (mm) of the task objects at the look that refused, by the planner's test on the true scene."""
    out = {}
    for lv in LEVELS:
        v = {"passes": [], "fails": []}
        for run in RUNS:
            for r in recorded(run).values():
                e = r[f"{BASE}@{lv}"]
                if primary(e) == PRIMARY[2]:
                    s = secondary(e, f"{BASE}@{lv}")
                    v[s["planner_test_on_true_scene"]] += s["last_look_xy_error_m"]
        out[lv] = {k: _mm(_q(x)) for k, x in v.items()}
    return out


def _feasibility(rows):
    out = {}
    for lv in LEVELS + ["both"]:
        rs = [r for r in rows if lv == "both" or r["level"] == lv]
        ref = [p for r in rs for p in r["points"] if p["kind"] == "refusal" and p["terminal"]]
        non = [p for r in rs for p in r["points"] if p["kind"] == "refusal" and not p["terminal"]]
        mvs = [p for r in rs for p in r["points"] if p["kind"] == "move"]
        fi = [p for p in ref if p["reference"]["move"]["ok"]]
        ti = [p for p in ref if not p["reference"]["move"]["ok"]]
        cand = Counter()
        for p in ref:
            by = {c["id"]: bool(min(c["grasp_m"], c["place_m"]) >= 0 and c["joint_rad"] >= 0) for c in p["B2"]["candidates"]}
            for x in p["reference"]["move"]["tries"]:
                cand[("planner on the true scene accepts" if by.get(x["candidate"]) else "planner on the true scene rejects", "reference executes" if x["ok"] else "reference fails")] += 1
        acc = Counter()
        for p in mvs:
            o = p.get("outcome") or {}
            res = "monitor stop" if o.get("stop") else "no grasp" if not o.get("grasped") else "placed within tolerance" if o.get("complete") else "placed out of tolerance"
            acc[("true scene: planner accepts" if p["B2"]["option"] is not None else "true scene: planner rejects", res)] += 1

        def desc(ps):
            return {"n": len(ps), "object_xy_error_mm": _mm(_q([p["pose_error"][p["object"]]["xy_m"] for p in ps])), "largest_xy_error_mm": _mm(_q([max(x["xy_m"] for x in p["pose_error"]) for p in ps])),
                    "yaw_error_rad": _q([p["pose_error"][p["object"]]["yaw_rad"] for p in ps]), "estimated_margin_mm": _mm(_q([p["A"]["geometry_any_m"] for p in ps])), "true_scene_margin_mm": _mm(_q([p["B2"]["geometry_any_m"] for p in ps])),
                    "estimate_within_of_the_boundary": {f"{int(1000 * d)} mm": int(sum(abs(p["A"]["geometry_any_m"]) <= d for p in ps)) for d in NEAR_M},
                    "planner_on_true_scene_accepts": int(sum(p["B2"]["option"] is not None for p in ps)), "blocking_check_in_the_estimate": dict(Counter(_blocking(p["A"]) for p in ps)),
                    "blocking_check_on_the_true_scene": dict(Counter(_blocking(p["B2"]) for p in ps if not p["B2"]["feasible"])),
                    "which_half_is_enough": dict(Counter(factor(p) for p in ps if p["B2"]["option"] is not None))}
        out[lv] = {"refused_moves_with_a_reference": len(ref),
                   "confusion_estimate_vs_reference": {"false infeasibility (estimate refuses, reference executes)": len(fi), "true infeasibility (estimate refuses, reference fails with every candidate)": len(ti),
                                                       "of the false: executed without disturbing another object": int(sum(bool(p["reference"]["move"]["clean"]) for p in fi))},
                   "insufficient_information": {"refused moves followed by a replanned sequence (no reference run)": len(non), "of those the planner's test on the true scene accepts": int(sum(p["B2"]["option"] is not None for p in non))},
                   "false_infeasibility": desc(fi), "true_infeasibility": desc(ti),
                   "planner_on_true_scene_vs_reference": {"refused moves": {"planner accepts, reference executes": int(sum(p["B2"]["option"] is not None for p in fi)), "planner rejects, reference executes": int(sum(p["B2"]["option"] is None for p in fi)),
                                                                            "planner accepts, reference fails": int(sum(p["B2"]["option"] is not None for p in ti)), "planner rejects, reference fails": int(sum(p["B2"]["option"] is None for p in ti))},
                                                          "per_candidate": {f"{a}; {b}": v for (a, b), v in sorted(cand.items())}},
                   "accepted_moves_under_the_policy": {"n": len(mvs), "by_planner_test_on_the_true_scene_and_outcome": {f"{a}; {b}": v for (a, b), v in sorted(acc.items())},
                                                       "estimated_margin_mm": _mm(_q([p["A"]["geometry_m"] for p in mvs])),
                                                       "note": "outcome under the policy, in episodes selected for a planning failure: not a reference and not a rate for all episodes"}}
    return out


def _oracle(rows, table):
    out = {}
    for lv in LEVELS:
        tb = [x for x in table if x["level"] == lv]
        ini = [x for x in tb if x.get("initial_plan") and x["initial_plan"]["A"] != "SELECT"]
        planned = [x for x in tb if x.get("initial_plan") and x["initial_plan"]["A"] == "SELECT"]
        fr = [x["first_refusal"] for x in tb if "first_refusal" in x]

        def effect(f):
            return {"refused move passes": int(sum(x["move"][f] for x in fr)), "rest of the plan passes": int(sum(x["rest_of_plan"][f] for x in fr)) if f != "B3" else None,
                    "replan finds a sequence": int(sum(x["replan"][f] for x in fr)), "move passes or replan finds a sequence": int(sum(x["move"][f] or x["replan"][f] for x in fr)),
                    "neither": int(sum(not (x["move"][f] or x["replan"][f]) for x in fr))}
        out[lv] = {"no_initial_plan": {"episodes": len(ini), "plan with true poses only (B1)": int(sum(x["initial_plan"]["B1"] == "SELECT" for x in ini)), "plan with true sizes and obstacle only (B3)": int(sum(x["initial_plan"]["B3"] == "SELECT" for x in ini)),
                                       "plan on the full true scene (B2)": int(sum(x["initial_plan"]["B2"] == "SELECT" for x in ini)), "reasons": dict(Counter(x["initial_plan"]["reason"] for x in ini)),
                                       "goal_configuration_clear_in_the_estimate": int(sum(bool((x["initial_plan"].get("goal_configuration_clear") or {}).get("A")) for x in ini))},
                   "initial_plan_found": {"episodes": len(planned), "the true scene gives other moves (objects, order or xy targets)": {x: int(sum(v["initial_plan"]["same_moves"][x] is False for v in planned)) for x in ("B1", "B3", "B2")},
                                          "the true scene gives the same moves with another grasp candidate": {x: int(sum(v["initial_plan"]["same_moves"][x] is True and not v["initial_plan"]["same_moves_and_grasps"][x] for v in planned)) for x in ("B1", "B3", "B2")},
                                          "the true scene gives no plan": int(sum(x["initial_plan"]["B2"] != "SELECT" for x in planned))},
                   "first_refused_move": {"episodes": len(fr), "1 estimated state (as deployed)": effect("A"), "2 oracle poses (B1)": effect("B1"), "oracle sizes and obstacle (B3)": effect("B3"), "3 oracle scene (B2)": effect("B2"),
                                          "by_stage": {s: {"episodes": int(sum(x["stage"] == s for x in fr)), **{f: int(sum((x["move"][f] or x["replan"][f]) for x in fr if x["stage"] == s)) for f in ("A", "B1", "B3", "B2")}} for s in ("after 1 move", "after 2 or 3 moves")}}}
    out["claim"] = "planning-level only: a sequence from the planner on true poses is not a completed task"
    return out


def _completeness(rows, table):
    out = {}
    for lv in LEVELS:
        tm = [x for x in table if x["level"] == lv and "terminal" in x]
        none = [x for x in tm if x["terminal"]["evidence"] not in ("B1", "B2")]
        out[lv] = {"terminal_planning_failures": len(tm), "mechanism": {m: int(sum(x["terminal"]["mechanism"] == m for x in tm)) for m in MECHANISMS},
                   "no_sequence_on_the_true_scene_as_deployed": len(none), "variants_finding_a_sequence": {v: int(sum(x["terminal"]["completeness"].get(v, False) for x in none)) for v in ("moves_4", "fine_grid", "body_gap_0", "joint_margin_0", "min_carry_2cm", "all")},
                   "conservative_constraint_named": dict(Counter(x["terminal"]["evidence"] for x in none if x["terminal"]["mechanism"] == MECHANISMS[4])),
                   "of_those_with_a_variant_sequence_the_reference_completed": int(sum(x["terminal"]["reference"]["sequence_completed"] for x in none if x["terminal"]["evidence"])),
                   "no_sequence_by_any_setting": {"episodes": int(sum(x["terminal"]["evidence"] is None for x in none)), "refused move executed by the reference anyway": int(sum(bool(x["terminal"]["reference"]["move_ok"]) for x in none if x["terminal"]["evidence"] is None)),
                                                  "ids": [x["key"] for x in none if x["terminal"]["evidence"] is None]}}
    return out


def _propagation(rows, table):
    out = {}
    for lv in LEVELS:
        fr = [x["first_refusal"] for x in table if x["level"] == lv and "first_refusal" in x]
        out[lv] = {"first_refusals": len(fr), "origin": {o: int(sum(x["origin"] == o for x in fr)) for o in ORIGINS},
                   "by_stage": {s: {"refusals": int(sum(x["stage"] == s for x in fr)), **{o: int(sum(x["origin"] == o and x["stage"] == s for x in fr)) for o in ORIGINS}} for s in ("after 1 move", "after 2 or 3 moves")},
                   "after_the_harness_event": int(sum(x["after_event"] for x in fr)),
                   "placement_error_of_earlier_moves_mm": _mm(_q([v for x in fr for v in x["chain"].get("placement_error_m", [])])),
                   "objects_moved_since_the_last_move_mm": _mm(_q([max(x["chain"].get("moved_since_by_m", [0])) for x in fr])),
                   "margin_of_the_estimate_mm_by_origin": {o: _mm(_q([x["margin_m"]["A"] for x in fr if x["origin"] == o])) for o in ORIGINS},
                   "object_xy_error_mm_by_origin": {o: _mm(_q([x["object_xy_error_m"] for x in fr if x["origin"] == o])) for o in ORIGINS},
                   "alternative_by_origin": {o: {"refusals": int(sum(x["origin"] == o for x in fr)), "replan as deployed": int(sum(x["replan"]["A"] for x in fr if x["origin"] == o)),
                                                 "move or replan on the true scene": int(sum((x["move"]["B2"] or x["replan"]["B2"]) for x in fr if x["origin"] == o))} for o in ORIGINS}}
    return out


def _recoverability(out, table):
    """Per level: the diagnostic planning failures by what would have been needed, and the bounds of the protocol."""
    res, n = {}, out["recorded"]["episodes_per_level"]
    for lv in LEVELS:
        tb = [x for x in table if x["level"] == lv]
        base = out["recorded"]["by"][f"{BASE}@{lv}"]["primary"]
        ini = [x for x in tb if x.get("initial_plan") and x["initial_plan"]["A"] != "SELECT"]
        fr = [x for x in tb if "first_refusal" in x]
        tm = [x for x in tb if "terminal" in x]

        def share(k, m):
            return None if not m else round(k / m, 3)
        cats = {}
        for name, sel, rec_n in (("no initial plan", ini, base[PRIMARY[1]]["episodes"]), ("refused move (F057 ends here)", fr, base[PRIMARY[2]]["episodes"])):
            if name.startswith("no initial"):
                pose = int(sum(x["initial_plan"]["B1"] == "SELECT" for x in sel))
                scene = int(sum(x["initial_plan"]["B2"] == "SELECT" for x in sel))
                dep = 0
            else:
                pose = int(sum(x["first_refusal"]["move"]["B1"] or x["first_refusal"]["replan"]["B1"] for x in sel))
                scene = int(sum(x["first_refusal"]["move"]["B2"] or x["first_refusal"]["replan"]["B2"] for x in sel))
                dep = int(sum(x["first_refusal"]["replan"]["A"] for x in sel))
            term = [x for x in sel if "terminal" in x]
            cats[name] = {"recorded_episodes_F057": rec_n, "theoretical_bound_points": round(100.0 * rec_n / n, 1), "diagnostic_episodes": len(sel),
                          "alternative_as_deployed_replan": dep, "alternative_with_true_poses": pose, "alternative_on_the_true_scene": scene,
                          "share_with_true_poses": share(pose, len(sel)), "share_on_the_true_scene": share(scene, len(sel)),
                          "planning_bound_points_true_poses": None if not sel else round(100.0 * rec_n / n * pose / len(sel), 1), "planning_bound_points_true_scene": None if not sel else round(100.0 * rec_n / n * scene / len(sel), 1),
                          "terminal_in_the_diagnostic_episode": len(term), "terminal_with_any_sequence_found": int(sum(x["terminal"]["reference"]["sequence_found"] for x in term)),
                          "terminal_reference_completed": int(sum(x["terminal"]["reference"]["sequence_completed"] for x in term)), "terminal_reference_completed_within_the_horizon": int(sum(x["terminal"]["completed_within_the_horizon"] for x in term)),
                          "terminal_limited_by_search_or_constraints": int(sum(x["terminal"]["evidence"] not in ("B1", "B2", None) for x in term)), "terminal_no_sequence_by_any_setting": int(sum(x["terminal"]["evidence"] is None for x in term))}
        for p in (PRIMARY[0], PRIMARY[3], PRIMARY[4], PRIMARY[5], PRIMARY[6]):
            sub = base[p]["sub"]
            keep = int(sum(v for k, v in sub.items() if k.startswith("identity unobservable")))
            cats[p] = {"recorded_episodes_F057": base[p]["episodes"], "theoretical_bound_points": round(100.0 * (base[p]["episodes"] - keep) / n, 1), "must_remain_safety_abstentions": keep, "sub": sub,
                       "diagnostic_episodes": 0, "note": "not a planning failure: recorded facts only, no planning-level or execution-level evidence in F060"}
        res[lv] = {"episodes": n, "F057_complete": out["recorded"]["by"][f"{BASE}@{lv}"]["complete"], "F057_not_completed": out["recorded"]["by"][f"{BASE}@{lv}"]["not_completed"], "categories": cats,
                   "terminal_mechanisms": {m: {"episodes": int(sum(x["terminal"]["mechanism"] == m for x in tm)), "reference_completed": int(sum(x["terminal"]["reference"]["sequence_completed"] for x in tm if x["terminal"]["mechanism"] == m)),
                                               "within_the_horizon": int(sum(x["terminal"]["completed_within_the_horizon"] for x in tm if x["terminal"]["mechanism"] == m))} for m in MECHANISMS}}
    res["reading"] = ("theoretical_bound_points: every recorded F057 failure of the category recovered. planning_bound_points: the recorded count times the share of DIAGNOSTIC episodes of that category with a demonstrated alternative "
                      "(an estimate: the diagnostic episodes are other draws of the same tasks). reference_completed: scripted experts, no harness event, not the policy: not a measured closed-loop gain")
    return res


def _supplement(rows, table, summ):
    """Descriptive statistics added after the first reading of the results (after the freeze; no definition of the protocol is changed)."""
    out = {"note": "added after the results were first read: descriptive only"}
    # 1. the size estimate at the decisions: estimated minus true radius per object
    out["radius_estimate_minus_true_mm"] = {lv: _mm(_q([a - b for r in rows if r["level"] == lv for p in r["points"] if "radius" in p for a, b in zip(p["radius"]["A"], p["radius"]["B2"])])) for lv in LEVELS}
    # 2. first refusals the frozen chain could not attribute: the worker records a refusal AFTER the replan it triggered, so when
    #    that replan selects a sequence the chain was computed against the replan and not against the plan the move belonged to
    un = Counter()
    for r in rows:
        pts = r["points"]
        for k, p in enumerate(pts):
            if p["kind"] == "refusal" and not p["chain"]["as_planned"]:
                plans = [j for j in range(k) if pts[j]["kind"] == "plan"]
                o = pts[plans[-2]]
                moved = {q["object"] for q in pts[plans[-2]:k] if q["kind"] == "move"}
                d = max(float(np.hypot(p["truth"][j][0] - o["truth"][j][0], p["truth"][j][1] - o["truth"][j][1])) for j in range(len(p["truth"])) if j not in moved)
                un[(r["level"], "the replan's plan precedes the refusal record" if pts[k - 1]["kind"] == "plan" and pts[k - 1]["action"] == "SELECT" else "other",
                    "an object the episode did not move was displaced by more than 10 mm since the original plan" if d > 0.010 else "no such displacement",
                    "planner's test on the true scene " + ("passes" if p["chain"]["true_now"] else "fails"))] += 1
    out["first_refusals_not_attributed_by_the_chain"] = [{"level": k[0], "cause": k[1], "scene": k[2], "true_scene": k[3], "refusals": v} for k, v in sorted(un.items())]
    # 3. the reference of the refused move: robustness
    ref = [p["reference"]["move"] for r in rows for p in r["points"] if p["terminal"] and p["kind"] == "refusal"]
    out["reference_move"] = {"refused_moves": len(ref), "executed_with_at_least_one_candidate": int(sum(x["ok"] for x in ref)), "executed_with_at_least_two_candidates": int(sum(sum(t["ok"] for t in x["tries"]) >= 2 for x in ref)),
                             "repeat_of_the_first_candidate": {"same outcome and steps": int(sum(x["repeatable"] for x in ref)), "differs": int(sum(not x["repeatable"] for x in ref))},
                             "largest_displacement_of_another_object_in_an_executed_try_mm": round(1000 * max([t["others_moved_m"] for x in ref for t in x["tries"] if t["ok"]] or [0.0]), 2),
                             "stops_of_the_failed_tries": dict(Counter(re.sub(r" \(.*\)", "", str(t.get("stop"))) for x in ref for t in x["tries"] if not t["ok"]))}
    # 4. terminal mechanisms across task kinds and sets
    tm = [x for x in table if "terminal" in x]
    out["terminal_mechanism_by_kind"] = {lv: {m: dict(Counter(x["kind"] for x in tm if x["level"] == lv and x["terminal"]["mechanism"] == m)) for m in MECHANISMS} for lv in LEVELS}
    out["terminal_mechanism_by_set"] = {lv: {m: dict(Counter(x["set"] for x in tm if x["level"] == lv and x["terminal"]["mechanism"] == m)) for m in MECHANISMS} for lv in LEVELS}
    # 5. terminal failures by where they occur and what would have been needed (reference completed within the horizon)
    by = {}
    for lv in LEVELS:
        by[lv] = {}
        for kind in ("no initial plan", "refused move"):
            sel = [x for x in tm if x["level"] == lv and x["terminal"]["kind"] == kind]
            by[lv][kind] = {"terminal_failures": len(sel), **{m: {"episodes": int(sum(x["terminal"]["mechanism"] == m for x in sel)), "reference_completed_within_the_horizon": int(sum(x["terminal"]["completed_within_the_horizon"] for x in sel if x["terminal"]["mechanism"] == m))}
                                                              for m in MECHANISMS if any(x["terminal"]["mechanism"] == m for x in sel)}}
    out["terminal_by_kind_of_failure"] = by
    # 6. bounds relative to the controller the diagnostic episodes ran (F059, `safe`): recorded failures of the category times the share of
    #    the diagnostic terminal failures of that kind with the named evidence. Estimates: other draws; scripted reference; no harness event
    n, bounds = summ["recorded"]["episodes_per_level"], {}
    for lv in LEVELS:
        rec = summ["recorded"]["by"][f"{CANDIDATE}@{lv}"]["primary"]
        bounds[lv] = {}
        for kind, cat in (("no initial plan", PRIMARY[1]), ("refused move", PRIMARY[2])):
            sel = [x for x in tm if x["level"] == lv and x["terminal"]["kind"] == kind]
            k = rec[cat]["episodes"]

            def pts(f):
                c = int(sum(f(x) for x in sel))
                return {"diagnostic": c, "of": len(sel), "recorded_episodes_scaled": round(k * c / len(sel), 1) if sel else None, "points": round(100.0 * k * c / len(sel) / n, 1) if sel else None}
            hz = lambda x: x["terminal"]["completed_within_the_horizon"]     # noqa: E731
            mech = lambda x: x["terminal"]["mechanism"]                       # noqa: E731
            bounds[lv][kind] = {"recorded_F059_failures": k, "theoretical_points": round(100.0 * k / n, 1),
                                "a sequence exists by some setting": pts(lambda x: x["terminal"]["reference"]["sequence_found"]),
                                "true state is enough for the deployed planner (poses, or poses sizes and obstacle)": pts(lambda x: mech(x) in MECHANISMS[:2]),
                                "... and the reference completed it within the horizon": pts(lambda x: mech(x) in MECHANISMS[:2] and hz(x)),
                                "true poses alone, reference completed within the horizon": pts(lambda x: mech(x) == MECHANISMS[0] and hz(x)),
                                "needs true sizes or obstacle, reference completed within the horizon": pts(lambda x: mech(x) == MECHANISMS[1] and hz(x)),
                                "move bound, reference completed within the horizon": pts(lambda x: mech(x) == MECHANISMS[2] and hz(x)),
                                "any setting, reference completed within the horizon": pts(hz)}
    out["bounds_relative_to_F059"] = bounds
    out["radius_estimate_minus_true_mm_at_the_first_refusal"] = {lv: {m: _mm(_q([e for x in tm if x["level"] == lv and x["terminal"]["mechanism"] == m and "first_refusal" in x for e in x["first_refusal"]["radius_error_m"]])) for m in MECHANISMS[:3]} for lv in LEVELS}
    return out


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "episodes":
        episodes()
    elif cmd == "freeze":
        freeze()
    elif cmd == "taxonomy":
        print(json.dumps(taxonomy()["by"], indent=1))
    elif cmd == "summary":
        summary()
    else:
        sys.exit(__doc__)
