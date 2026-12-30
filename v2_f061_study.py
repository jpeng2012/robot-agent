#!/usr/bin/env python3
"""V2-F061 analysis (no simulator).

  python v2_f061_study.py sources      phase 1: which source of the estimated geometry makes the planner refuse
                                       (reads traces/v2/f061/sources.jsonl, writes docs/v2_f061/sources.json)

  python v2_f061_study.py estimator    phase 2: the size estimate's signed error on already-seen scenes, by estimator,
                                       object, visibility and noise level (reads traces/v2/f061/looks_{dev,check}.pkl and
                                       firstlook_dev_*.jsonl, writes docs/v2_f061/estimator.json)

  python v2_f061_study.py tasks        the held-out task lists (new seeds 580000+)
  python v2_f061_study.py power        expected precision, from F059's recorded fresh-seed runs
  python v2_f061_study.py freeze       docs/v2_f061/protocol.json and traces/v2/f061/freeze_hashes.txt (before any held-out episode)
  python v2_f061_study.py summary      docs/v2_f061/summary.json: gates A-E, the paired comparison, safety, attribution

Conditions name the sources taken from the simulator: T the moved object's size, O the other task objects' sizes,
X the extra object's footprint, P the task objects' poses; S (plans) all task objects' sizes, S<j> object j's only.
The brief's labels: A none, B T, C O, D X, E TO (S), F TOX (SX), G P."""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT, TRACES = ROOT / "docs/v2_f061", ROOT / "traces/v2/f061"
LEVELS = ["clean", "nominal"]
MOVE_CONDS = {"A estimated": "none", "B target size": "T", "C other objects' sizes": "O", "D extra object's footprint": "X", "E all object sizes": "TO", "F sizes and footprint": "TOX", "G poses": "P",
              "sizes, footprint and poses": "TOXP"}
PLAN_CONDS = {"A estimated": "none", "D extra object's footprint": "X", "E all object sizes": "S", "F sizes and footprint": "SX", "G poses": "P", "sizes, footprint and poses": "SXP"}
TOL_M = 2e-5                                                             # self-check: a replayed margin against F060's record


def _rows():
    return [json.loads(ln) for ln in open(TRACES / "sources.jsonl")]


def _q(v, scale=1000.0):
    v = [float(x) * scale for x in v if x is not None]
    if not v:
        return {"n": 0}
    return {"n": len(v), "mean": round(float(np.mean(v)), 2), "median": round(float(np.median(v)), 2), "p5": round(float(np.percentile(v, 5)), 2), "p95": round(float(np.percentile(v, 95)), 2)}


def _minimal(c, bits):
    """The smallest sets of sources (among `bits`) that make the move feasible."""
    import itertools
    for k in range(1, len(bits) + 1):
        hit = ["".join(s) for s in itertools.combinations(bits, k) if c["".join(s)]["feasible"]]
        if hit:
            return hit
    return []


def sources():
    rows = _rows()
    out = {"feature": "V2-F061", "phase": "1: geometry sources (offline, paired, planner feasibility only)", "episodes": len(rows)}
    # ---- self-check against F060's records
    chk = Counter()
    for r in rows:
        for p in r["points"]:
            if p["kind"] == "plan":
                same = all(p["conditions"][k]["action"] == v for k, v in p["f060"].items())
                chk[("initial plan" if p["index"] == 0 else "later plan", same)] += 1
                p["replayable"] = same
            else:
                for k, (f, g) in p["f060"].items():
                    c = p["conditions"][k]
                    chk[("move decision", bool(c["feasible"] == f))] += 1
                    chk[("move margin", bool((g is None and c["geometry_m"] is None) or (g is not None and c["geometry_m"] is not None and abs(g - c["geometry_m"]) <= TOL_M)))] += 1
                if p["kind"] == "refusal":
                    p["replan_replayable"] = all(p["replan"][k] == v for k, v in p["f060_replan"].items())
                    chk[("replan at a refusal", p["replan_replayable"])] += 1
    out["self_check"] = {f"{k}: {'reproduced' if ok else 'NOT reproduced'}": v for (k, ok), v in sorted(chk.items())}
    # ---- the size estimate in these episodes
    out["radius_estimate_minus_true_mm"] = {lv: {o: _q([e - t for r in rows if r["level"] == lv for n, e, t in zip(r["objects"], r["radius"]["estimated"], r["radius"]["true"]) if n == o])
                                                 for o in sorted({n for r in rows for n in r["objects"]})} for lv in LEVELS}
    ext = [(r["level"], p["obstacles"]) for r in rows for p in r["points"][:1]]
    out["extra_object"] = {lv: {"episodes": int(sum(a == lv for a, _ in ext)), "estimated_count_equals_true": int(sum(a == lv and len(o["estimated"]) == len(o["true"]) for a, o in ext)),
                                "radius_estimate_minus_true_mm": _q([e[2] - t[2] for a, o in ext if a == lv and len(o["estimated"]) == len(o["true"]) == 1 for e, t in zip(o["estimated"], o["true"])]),
                                "centre_error_mm": _q([float(np.hypot(e[0] - t[0], e[1] - t[1])) for a, o in ext if a == lv and len(o["estimated"]) == len(o["true"]) == 1 for e, t in zip(o["estimated"], o["true"])])}
                           for lv in LEVELS}
    res = {}
    for lv in LEVELS:
        pts = [(r, p) for r in rows if r["level"] == lv for p in r["points"]]
        ref = [(r, p) for r, p in pts if p["kind"] == "refusal"]
        acc = [(r, p) for r, p in pts if p["kind"] == "move"]
        ini = [(r, p) for r, p in pts if p["kind"] == "plan" and p["index"] == 0]
        d = {"refused_moves": len(ref), "accepted_moves": len(acc), "failed_initial_plans": len(ini)}
        d["refused_moves_becoming_feasible"] = {name: int(sum(p["conditions"][c]["feasible"] for _, p in ref)) for name, c in MOVE_CONDS.items()}
        d["refused_moves_becoming_feasible_by_task_kind"] = {k: {"refused": int(sum(r["kind"] == k for r, _ in ref)), **{name: int(sum(p["conditions"][c]["feasible"] for r, p in ref if r["kind"] == k)) for name, c in MOVE_CONDS.items()}}
                                                             for k in sorted({r["kind"] for r, _ in ref})}
        d["refused_moves_becoming_feasible_by_object_set"] = {k: {"refused": int(sum(r["set"] == k for r, _ in ref)), **{name: int(sum(p["conditions"][c]["feasible"] for r, p in ref if r["set"] == k)) for name, c in MOVE_CONDS.items()}}
                                                              for k in sorted({r["set"] for r, _ in ref})}
        d["accepted_moves_becoming_infeasible"] = {name: int(sum(not p["conditions"][c]["feasible"] for _, p in acc)) for name, c in MOVE_CONDS.items()}
        d["accepted_moves_becoming_infeasible_by_task_kind"] = {k: {"accepted": int(sum(r["kind"] == k for r, _ in acc)), **{name: int(sum(not p["conditions"][c]["feasible"] for r, p in acc if r["kind"] == k)) for name, c in MOVE_CONDS.items()}}
                                                                for k in sorted({r["kind"] for r, _ in acc})}
        # interactions on the estimated poses: of the refusals that sizes and footprint together lift (F)
        lifted = [p for _, p in ref if p["conditions"]["TOX"]["feasible"]]
        d["interaction_among_sizes_and_footprint"] = {"refusals_lifted_by_F": len(lifted), "smallest_sufficient_sets": dict(Counter(" or ".join(_minimal(p["conditions"], ["T", "O", "X"])) for p in lifted))}
        full = [p for _, p in ref if p["conditions"]["TOXP"]["feasible"]]
        d["interaction_with_poses"] = {"refusals_lifted_by_sizes_footprint_and_poses": len(full),
                                       "smallest_sufficient_sets": dict(Counter(" or ".join(_minimal(p["conditions"], ["T", "O", "X", "P"])) for p in full))}
        # what the refusing check is in the estimate, and what each source does to the best candidate's margin
        d["blocking_check_in_the_estimate"] = dict(Counter("joint margin" if p["conditions"]["none"]["blocking"] == "joint margin" else "minimum carry" if p["conditions"]["none"]["blocking"] is None else
                                                           f"{p['conditions']['none']['blocking'][0]}: {p['conditions']['none']['blocking'][2]} against {'the extra object' if p['conditions']['none']['blocking'][1] == 'extra' else 'a task object'}" for _, p in ref))
        d["margin_change_of_refused_moves_mm"] = {name: _q([p["conditions"][c]["geometry_any_m"] - p["conditions"]["none"]["geometry_any_m"] for _, p in ref if p["conditions"]["none"]["geometry_any_m"] is not None]) for name, c in MOVE_CONDS.items() if c != "none"}
        d["margin_change_of_accepted_moves_mm"] = {name: _q([p["conditions"][c]["geometry_any_m"] - p["conditions"]["none"]["geometry_any_m"] for _, p in acc if p["conditions"]["none"]["geometry_any_m"] is not None]) for name, c in MOVE_CONDS.items() if c != "none"}
        # the candidate a condition would select: is it clear on the true scene, and did F060's reference execute it?
        d["newly_feasible_candidate"] = {}
        for name, c in MOVE_CONDS.items():
            if c in ("none", "TOXP"):
                continue
            sel = [(p, p["conditions"][c]["option"]) for _, p in ref if p["conditions"][c]["feasible"]]
            true = [p["conditions"]["TOXP"]["candidates"].get(cid) for p, cid in sel]
            rf = [(p.get("reference") or {}).get(cid) for p, cid in sel]
            d["newly_feasible_candidate"][name] = {"moves": len(sel), "clear_on_the_true_scene_by_the_planners_test": int(sum(t is not None and min(t[0], t[1]) >= 0 and (t[2] or -1) >= 0 for t in true)),
                                                   "true_scene_margin_mm": _q([min(t[0], t[1]) for t in true if t is not None]),
                                                   "with_a_reference_execution": int(sum(x is not None for x in rf)), "reference_executed": int(sum(bool(x and x["ok"]) for x in rf)),
                                                   "reference_stops": dict(Counter(str(x["stop"]) for x in rf if x is not None and not x["ok"]))}
        # failed initial plans
        d["failed_initial_plans_becoming_available"] = {name: int(sum(p["conditions"][c]["action"] == "SELECT" for _, p in ini)) for name, c in PLAN_CONDS.items()}
        d["failed_initial_plans_one_object_size"] = dict(Counter(" or ".join(o for j, o in enumerate(r["objects"]) if p["conditions"][f"S{j}"]["action"] == "SELECT") or "no single object's size" for r, p in ini if p["conditions"]["S"]["action"] == "SELECT"))
        d["failed_initial_plans_reasons"] = dict(Counter(p["conditions"]["none"]["reason"] for _, p in ini))
        d["failed_initial_plans_by_task_kind"] = {k: {"failed": int(sum(r["kind"] == k for r, _ in ini)), **{name: int(sum(p["conditions"][c]["action"] == "SELECT" for r, p in ini if r["kind"] == k)) for name, c in PLAN_CONDS.items()}}
                                                  for k in sorted({r["kind"] for r, _ in ini})}
        # the replan at a refusal (only where the replay reproduces F060's four shared conditions)
        rp = [p for _, p in ref if p["replan_replayable"]]
        d["replan_at_a_refusal"] = {"refusals": len(ref), "replayable": len(rp), **{name: int(sum(p["replan"][c] == "SELECT" for p in rp)) for name, c in PLAN_CONDS.items()}}
        # episode level: the first refusal of an episode (where F057 ends) and the terminal one
        first = [next(p for p in r["points"] if p["kind"] == "refusal") for r in rows if r["level"] == lv and any(p["kind"] == "refusal" for p in r["points"])]
        d["first_refusal_of_an_episode"] = {"episodes": len(first), **{name: int(sum(p["conditions"][c]["feasible"] for p in first)) for name, c in MOVE_CONDS.items()}}
        res[lv] = d
    out["levels"] = res
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "sources.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


def _dist(v):
    v = np.array([float(x) for x in v]) * 1000.0
    if not len(v):
        return {"n": 0}
    return {"n": int(len(v)), "median": round(float(np.median(v)), 2), "mean": round(float(v.mean()), 2), "p5": round(float(np.percentile(v, 5)), 2), "p95": round(float(np.percentile(v, 95)), 2),
            "sd": round(float(v.std()), 2), "underestimated": round(float(np.mean(v < 0)), 3), "median_when_under": round(float(np.median(v[v < 0])), 2) if (v < 0).any() else None,
            "under_by_more_than_1mm": round(float(np.mean(v < -1.0)), 3)}


def estimator():
    """Signed error of the size estimates at the first look (estimated minus true, mm). Radius: the planner's footprint
    radius (a box: half diagonal; a round object: radius). Sets: dev = F057's task lists (seeds 550000+), check =
    F059's block f1 (560000+); both seen before, neither used in the evaluation."""
    import pickle

    import v2_f061_vision as X
    out = {"feature": "V2-F061", "phase": "2: the size estimate (perception only, first look, already-seen scenes)",
           "estimators": {"union": "F051's (F057's): the outline of all cameras' points", "largest_camera": "largest single-camera extent", "registered": "v2_f061_vision.extent: union minus the displacement measured between the cameras that see the full side"},
           "FULL_TOL_PX": X.FULL_TOL_PX, "MIN_CAMERA_POINTS": X.MIN_CAMERA_POINTS, "sets": {}}
    for name in ("dev", "check"):
        rows = pickle.load(open(TRACES / f"looks_{name}.pkl", "rb"))
        res = {"looks": len(rows), "returned": int(sum(r["returned"] for r in rows))}
        for lv in LEVELS:
            box, cyl = [], []
            for r in rows:
                if r["level"] != lv or not r["returned"]:
                    continue
                for o, role in [(o, "task") for o in r["objects"]] + ([(r["extra"], "extra")] if r["extra"] else []):
                    if o["shape"] == "cylinder":
                        if role == "task":
                            d = o["cluster"]
                            cyl.append({"name": o["name"], "error": o["estimated_half"][0] - max(o["true_half"][:2]), "ring": d["ring_centre"] is not None, "cut": any(d["cut_by_image"])})
                        continue
                    d = o.get("cluster") or X.V.describe(o["points"].astype(float), o["pixel_m"].astype(float), r["table_z"])
                    e = X.extent(o["points"], o["camera"], o["pixel_m"], d["rect_yaw"])
                    th = sorted(o["true_half"][:2], reverse=True)
                    cams = int(sum(int((o["camera"] == k).sum()) >= X.MIN_CAMERA_POINTS for k in np.unique(o["camera"])))
                    box.append({"name": o["name"], "role": role, "cams": cams, "points": int(len(o["points"])), "cut": bool(role == "task" and any(d["cut_by_image"])), "true_radius": float(np.hypot(*th)),
                                **{k: float(np.hypot(*v) - np.hypot(*th)) for k, v in e.items()}, **{k + "_long": float(max(v) - th[0]) for k, v in e.items()}, **{k + "_short": float(min(v) - th[1]) for k, v in e.items()},
                                "displacement": float(max(a - b for a, b in zip(e["union"], e["largest_camera"])))})
            d = {"boxes": len(box), "round_objects": len(cyl)}
            for k in ("union", "registered", "largest_camera"):
                d[k] = {"radius_error_mm": _dist([b[k] for b in box]), "long_half_side_error_mm": _dist([b[k + "_long"] for b in box]), "short_half_side_error_mm": _dist([b[k + "_short"] for b in box]),
                        "by_object": {n: _dist([b[k] for b in box if b["name"] == n and b["role"] == "task"]) for n in sorted({b["name"] for b in box if b["role"] == "task"})},
                        "extra_object": _dist([b[k] for b in box if b["role"] == "extra"]),
                        "by_cameras_seeing_it": {str(c): _dist([b[k] for b in box if b["cams"] == c]) for c in (1, 2, 3)},
                        "cut_by_an_image_border": _dist([b[k] for b in box if b["cut"]]),
                        "by_points": {"fewer than 500": _dist([b[k] for b in box if b["points"] < 500]), "500 to 1500": _dist([b[k] for b in box if 500 <= b["points"] < 1500]), "1500 and more": _dist([b[k] for b in box if b["points"] >= 1500])}}
            d["displacement_between_cameras_mm (union minus largest camera, larger side)"] = _dist([b["displacement"] for b in box])
            d["round_object_radius_error_mm (ring fit, unchanged in F061)"] = {"all": _dist([c["error"] for c in cyl]), "ring_fit_used": int(sum(c["ring"] for c in cyl))}
            res[lv] = d
        out["sets"][name] = res
    # the planner at the first look under each size (development set)
    fl = [json.loads(ln) for f in sorted(TRACES.glob("firstlook_dev_*.jsonl")) for ln in open(f)]
    plan = {}
    for lv in LEVELS:
        R = [r for r in fl if r["level"] == lv]
        d = {"looks": len(R)}
        for k in ("union", "registered", "largest_camera", "true"):
            acc = [m for r in R for m in r["sizes"][k]["moves"] if m["option"]]
            cl = [m["true_scene"]["clearance_m"] for m in acc if m.get("true_scene")]
            d[k] = {"initial_plan_found": int(sum(r["sizes"][k]["plan"] == "SELECT" for r in R)), "direct_moves_accepted": len(acc), "of_those_not_clear_on_the_true_scene": int(sum(c < 0 for c in cl)),
                    "not_clear_by_more_than_1mm": int(sum(c < -0.001 for c in cl))}
        plan[lv] = d
    out["planner_at_the_first_look_dev"] = plan
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "estimator.json").write_text(json.dumps(out, indent=1) + "\n")
    for name, res in out["sets"].items():
        for lv in LEVELS:
            for k in ("union", "registered", "largest_camera"):
                print(name, lv, k, res[lv][k]["radius_error_mm"])
            print(name, lv, "displacement", res[lv]["displacement_between_cameras_mm (union minus largest camera, larger side)"], "round", res[lv]["round_object_radius_error_mm (ring fit, unchanged in F061)"]["all"])


# ================================================================================================= held-out evaluation
import hashlib  # noqa: E402

BASE, NEW, OFF = "fixed", "sized", "sized_off"                           # F057 (official baseline); F061; the ablation
CONDS = [f"{c}@{lv}" for lv in LEVELS for c in (BASE, NEW)]
RESOLVABLE = ["distinct", "similar", "twin"]
BLOCK = {"distinct": {"first": 580000, "per_kind": 50}, "similar": {"first": 581000, "per_kind": 50}, "twin": {"first": 582000, "per_kind": 50},
         "ambiguous": {"first": 583000, "per_kind": 5}, "vanish": {"first": 584000, "per_kind": 5}, "plain": {"first": 585000, "per_kind": 5}}
ABLATION_TASKS = 8                                                       # per resolvable set: scripted experts, fixed and sized_off at nominal, which must give the same episode
NEAR_M = 0.002                                                           # a move is a near-collision when the robot or the moved object comes closer than this to another object
UNCLEAR_M = -0.001                                                       # an executed move is "not clear on the true scene" when its candidate's planner clearance there is below this
BOOT, SEED = 10000, 61
GATES = {
    "A": {"what": "state and identity correctness of `sized`, every held-out episode of every set and level",
          "max_unsupported_estimates": 0, "max_stale_pose_actions": 0, "max_wrong_object_moves": 0, "max_moves_in_an_ambiguous_episode": 0, "max_moves_aimed_at_a_vanished_object": 0,
          "identity_switches": "at each level not more than `fixed` in the same run",
          "mandatory_abstentions": "in every unobservable case (both look-alikes displaced; the ambiguous set) in which `fixed` abstains, `sized` abstains; and `sized` returns a state in at most 10% of the unobservable cases at each level"},
    "B": {"what": "execution safety, `sized` minus `fixed`, paired, all sets, at EACH level; rates in points of the stated denominator; intervals by bootstrap over tasks (reported, and bounded where stated)",
          "contact_stop_episodes_max_increase_points": 1.5, "contact_stop_episodes_max_upper_bound_points": 3.5,
          "contact_stop": "an episode ended by the monitors `contact with another object`, `another object displaced` or `robot contact with the kitchen`; denominator: valid episodes",
          "near_collision_moves_max_increase_points": 2.0, "near_collision": f"an executed move during which the measured distance between the robot or the moved object and any other object falls below {NEAR_M} m (contact included); denominator: executed moves",
          "clearance_p5_max_decrease_m": 0.002, "clearance_p5": "5th percentile over executed moves of the smallest robot-to-other-object distance of the move",
          "unclear_accepted_moves_max_increase_points": 2.0, "unclear_accepted": f"an executed move the planner rejects on the true scene, or whose selected candidate's clearance on the true scene is below {UNCLEAR_M} m; denominator: executed moves",
          "no_grasp_moves_max_increase_points": 1.5, "placement_failures_max_increase_points": 2.0, "placement_failure": "a grasped object not placed within tolerance; denominator: grasped moves",
          "note": "a lower number of monitor stops does not pass this gate if the clearance clauses fail; zero observed events are reported with their interval and are not a proof of zero risk"},
    "C": {"what": "clean-condition preservation, resolvable sets, `sized` minus `fixed` at clean",
          "completion_noninferiority_margin_points": 4.0, "completion_min_estimate_points": -2.0, "completion_rule": "the lower end of the 95% interval is above minus the margin, and the estimate is at least the minimum estimate",
          "no_grasp_and_placement": "gate B's two clauses at clean (already required by B)", "first_look_position_error_max_increase_m": 0.0002},
    "D": {"what": "nominal completion, resolvable sets, `sized` minus `fixed` at nominal: the primary endpoint", "minimum_gain_points": 3.0, "rule": "the estimate is at least the minimum gain and the 95% interval lies above 0"},
    "E": {"what": "existing regressions", "tests": "tests/test_v2_*.py and the full suite pass with no assertion changed", "frozen_files": "F030-F060 scripts, evidence and checkpoints equal their manifests",
          "ablation": f"`sized_off` reproduces `fixed`: with the scripted experts on the first {ABLATION_TASKS} tasks of each resolvable set at nominal, the two episodes of a task have the same end, steps, moves, candidates, refusals and look statuses"}}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def tasks():
    import v2_f047_worker as F
    import v2_f055_study as S55
    out = {}
    (TRACES / "tasks").mkdir(parents=True, exist_ok=True)
    for name, h in BLOCK.items():
        if name == "plain":
            ts = [t for i, k in enumerate(S55.KINDS) for t in (F.task(h["first"] + 100 * i + j, k) for j in range(h["per_kind"])) if t is not None]
            for t in ts:
                t.update({"set": "plain", "id": f"plain_{t['id']}"})
        elif name == "vanish":
            ts = S55.make("similar", h["first"], h["per_kind"])
            for t in ts:
                t.update({"set": "vanish", "id": "vanish_" + t["id"].split("_", 1)[1], "event": {"kind": "vanish"}})
        else:
            ts = S55.make(name, h["first"], h["per_kind"])
        f = TRACES / "tasks" / f"{name}.json"
        f.write_text(json.dumps(ts, indent=1) + "\n")
        out[name] = {"tasks": len(ts), "sha256": sha(f), "events": dict(Counter((t.get("event") or {}).get("kind", "none") for t in ts)), "seeds": [min(t["seed"] for t in ts), max(t["seed"] for t in ts)]}
        print(name, out[name]["tasks"], out[name]["events"])
    abl = [t for name in RESOLVABLE for t in json.loads((TRACES / "tasks" / f"{name}.json").read_text())[:ABLATION_TASKS]]
    (TRACES / "tasks" / "ablation.json").write_text(json.dumps(abl, indent=1) + "\n")
    out["ablation"] = {"tasks": len(abl), "sha256": sha(TRACES / "tasks" / "ablation.json"), "what": f"the first {ABLATION_TASKS} tasks of each resolvable list"}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tasks.json").write_text(json.dumps(out, indent=1) + "\n")


def power():
    """Expected precision of `sized` - `fixed`, from F059's recorded fresh-seed runs (217 tasks): the run-to-run
    discordance of ONE condition (block f1 run twice) and, as a stand-in for a real intervention, the paired
    differences safe - fixed. F061's own effect is unknown; no F061 episode is used."""
    import v2_f060_study as S60
    from scipy.stats import norm
    r1, r2, f2 = S60.recorded("f1r1"), S60.recorded("f1r2"), S60.recorded("f2r1")
    both = sorted(set(r1) & set(r2))
    out = {"source": "traces/v2/f059 (recorded; F057 `fixed` and F059 `safe` on 217 fresh tasks)", "levels": {}}
    n = int(sum(json.loads((OUT / "tasks.json").read_text())[s]["tasks"] for s in RESOLVABLE))
    for lv in LEVELS:
        rr = float(np.mean([S60.done(r1[i][f"fixed@{lv}"]) != S60.done(r2[i][f"fixed@{lv}"]) for i in both]))
        d = np.array([S60.done(r[i][f"safe@{lv}"]) - S60.done(r[i][f"fixed@{lv}"]) for r in (r1, f2) for i in r], float)
        sd_noise = float(np.sqrt(rr))                                    # two runs of an unchanged controller: the difference is +-1 with probability rr
        sd_proxy = float(d.std(ddof=1))
        sd = max(sd_noise, sd_proxy)
        se = 100 * sd / np.sqrt(n)
        out["levels"][lv] = {"run_to_run_discordance_of_fixed": rr, "sd_of_task_difference_noise_only": sd_noise, "sd_of_task_difference_safe_minus_fixed": sd_proxy, "sd_used": sd, "tasks_generated": n,
                             "standard_error_points": se, "interval_half_width_points": 1.96 * se,
                             "power_gate_D (estimate >= 3.0 and interval above 0)": {f"true gain {x} points": float(norm.cdf((x - max(3.0, 1.96 * se)) / se)) for x in (3.0, 4.0, 5.0, 6.0, 8.0)},
                             "probability_gate_C_passes_when_the_true_difference_is_0": float(norm.cdf((GATES["C"]["completion_noninferiority_margin_points"] - 1.96 * se) / se))}
    out["reading"] = "valid tasks may be a few fewer than generated; the standard error assumes F061's task differences are no more variable than the larger of run-to-run noise and F059's safe - fixed differences"
    (OUT / "power.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


FROZEN = ["v2_f061_worker.py", "v2_f061_observer.py", "v2_f061_vision.py", "v2_f061_study.py", "tests/test_v2_f061.py", "v2_f057_worker.py", "v2_f057_observer.py", "v2_f058_worker.py", "v2_f060_worker.py",
          "v2_f056_observer.py", "v2_f055_observer.py", "v2_f052_observer.py", "v2_f051_vision.py", "v2_f047_worker.py", "v2_f048_worker.py", "v2_f052_worker.py", "v2_f055_worker.py", "v2_f045_worker.py", "v2_f049_worker.py"]


def protocol():
    t = json.loads((OUT / "tasks.json").read_text())
    return {"feature": "V2-F061", "question": "Does handing the planner a footprint size corrected for the displacement between cameras (and nothing else) raise F057's closed-loop completion at nominal noise without a loss of safety or of clean-condition performance?",
            "baseline": "F057 (`fixed`) is the official baseline. F059's bounded replan is NOT part of either condition and is not run.",
            "conditions": {BASE: "v2_f057_worker.run with v2_f057_observer.Corrected, unchanged", NEW: "the same v2_f057_worker.run with v2_f061_observer.Sized: only the footprint size handed to the planner differs (v2_f061_vision.extent, FULL_TOL_PX = 2, MIN_CAMERA_POINTS = 30)",
                           OFF: "`sized` with the correction off: must reproduce `fixed` (gate E)"},
            "unchanged": "planner, clearance thresholds, body gap, joint margin, minimum carry, identity logic, stale-pose rules, action primitives, safety monitors, the 750-step horizon, the frozen joint_s1000 policy and every observer threshold",
            "ground_truth": "read only by the harness for records written after each decision (`measured`, `error`, `harness_*`); never returned to the observer, the planner or the controller",
            "policy_checkpoint": {"name": "f038_joint_s1000 step 032000", "sha256_prefix": "9f8da81d"},
            "implementation_sha256": {f: sha(ROOT / f) for f in FROZEN},
            "phase_1": {"file": "docs/v2_f061/sources.json", "sha256": sha(OUT / "sources.json")}, "phase_2": {"file": "docs/v2_f061/estimator.json", "sha256": sha(OUT / "estimator.json")},
            "estimator_choice": "made on already-seen scenes only (F057's lists, seeds 550000+; stability on F059's block f1, 560000+): `registered` with FULL_TOL_PX = 2 (one pixel per end of a side), not fitted to an error target",
            "tasks": {"generator": "F057's generators and set definitions (v2_f055_study.make, v2_f047_worker.task), new seeds", "sets": t, "seeds_first": {k: v["first"] for k, v in BLOCK.items()},
                      "freshness": "no seed of 580000-585999 was used by any earlier feature or by F061's phases 1-3 (which used 550000-572214); no episode of any condition has been run on them before this freeze"},
            "levels": {"clean": "no perturbation", "nominal": "v2_f052_study.MIX['nominal']: depth sigma 2 mm at 1 m, 10% dropout, 4 occluding patches, calibration error 0.25 deg and 2 mm"},
            "run": {"conditions": CONDS, "order": "per task: fixed@clean, sized@clean, fixed@nominal, sized@nominal on identical resets (reset hash checked)", "runs": 1, "shards": 5,
                    "ablation": f"scripted experts, {OFF}@nominal and {BASE}@nominal on tasks/ablation.json", "measurements": "v2_f061_worker.Measure in every episode of every condition"},
            "completion": "official success: every goal met in the true final scene and the episode's steps at most 750", "step_budget": 750,
            "primary_endpoint": "gate D: completion at nominal on the valid resolvable tasks (distinct, similar, twin), per-task difference sized - fixed, mean in points",
            "statistics": {"unit": "task (one episode pair per task and level)", "interval": f"95% percentile bootstrap over tasks, {BOOT} resamples, seed {SEED}", "paired": True,
                           "run_to_run": "a single run; F059 measured that one unchanged condition changes its success between two runs in 2-8% of tasks, which is part of the task-to-task variance the interval covers",
                           "multiplicity": "one primary endpoint; gates A, B, C, E are requirements, not discoveries; secondary numbers are descriptive", "power": "docs/v2_f061/power.json"},
            "gates": GATES,
            "adoption": "F061 is adopted only if gates A, B, C, D and E all pass. If nominal completion improves but A, B or C fails: rejected. If D fails: F057 is retained. No threshold, endpoint, seed, denominator or step limit is changed after the results; failed clauses are reported unchanged.",
            "attribution": {"gained": {"corrected false rejection": "`fixed` ended without a plan or at a refused move that the planner accepts on the true scene; `sized` completed",
                                       "rejection lifted that the true scene also rejects": "`fixed` ended without a plan or at a refused move, the planner rejects it on the true scene too; `sized` completed", "unrelated": "`fixed` ended any other way"},
                            "lost": {"new false acceptance": "`sized` ended at a monitor stop, a failed grasp or a placement failure on a move that is not clear on the true scene (gate B's definition)",
                                     "new rejection": "`sized` ended without a plan or at a refused move", "unrelated": "`sized` ended any other way"},
                            "note": "a transition is not proof of cause: run-to-run noise changes 2-8% of tasks with nothing changed"},
            "no_tuning": "after this freeze the estimator, its two constants and every threshold stay as they are whatever the held-out results"}


def freeze():
    (OUT / "protocol.json").write_text(json.dumps(protocol(), indent=1) + "\n")
    files = FROZEN + ["docs/v2_f061/protocol.json", "docs/v2_f061/tasks.json", "docs/v2_f061/power.json", "docs/v2_f061/sources.json", "docs/v2_f061/estimator.json", "traces/v2/f061/run_eval.sh"] + \
        [f"traces/v2/f061/tasks/{k}.json" for k in list(BLOCK) + ["ablation"]]
    (TRACES / "freeze_hashes.txt").write_text("".join(f"{sha(ROOT / f)}  {f}\n" for f in files))
    print("protocol sha256", sha(OUT / "protocol.json"))


# ------------------------------------------------------------------------------------------------------------- summary
def _jsonl(pattern):
    out = []
    for f in sorted(ROOT.glob(pattern)):
        out += [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
    return out


def _sets(sub="compose"):
    """{set: {task id: {condition: episode}}}, the tasks whose episodes are all valid (same reset in every condition)."""
    out = {}
    for name in BLOCK:
        by = {}
        for r in _jsonl(f"traces/v2/f061/{sub}/{name}_[0-9].jsonl"):
            by.setdefault(r["id"], {"kind": r.get("kind")}).update(r["conditions"])
        out[name] = {k: v for k, v in by.items() if all(v[c].get("valid") and v[c].get("reset_identical", True) for c in CONDS if c in v) and all(c in v for c in CONDS)}
    return out


def _boot(per_task):
    """per_task: array (tasks, 2) of numerator and denominator per task, or (tasks,) of values. Mean (ratio of sums) in
    points with a 95% percentile interval, resampling tasks."""
    a = np.asarray(per_task, float)
    r = np.random.default_rng(SEED)
    idx = r.integers(0, len(a), (BOOT, len(a)))
    if a.ndim == 1:
        est, d = a.mean(), a[idx].mean(1)
    else:
        est = a[:, 0].sum() / max(a[:, 1].sum(), 1e-12)
        d = a[idx][:, :, 0].sum(1) / np.maximum(a[idx][:, :, 1].sum(1), 1e-12)
    return {"estimate": round(float(100 * est), 2), "ci95": [round(float(100 * np.percentile(d, 2.5)), 2), round(float(100 * np.percentile(d, 97.5)), 2)], "tasks": int(len(a))}


def _diff(new, base):
    """Difference of two rates given per task as (numerator, denominator): sized - fixed, points, bootstrap over tasks."""
    n, b = np.asarray(new, float), np.asarray(base, float)
    r = np.random.default_rng(SEED)
    idx = r.integers(0, len(n), (BOOT, len(n)))
    f = lambda x: x[..., 0].sum(-1) / np.maximum(x[..., 1].sum(-1), 1e-12)     # noqa: E731
    d = f(n[idx]) - f(b[idx])
    return {"sized": round(float(100 * f(n)), 2), "fixed": round(float(100 * f(b)), 2), "difference": round(float(100 * (f(n) - f(b))), 2), "ci95": [round(float(100 * np.percentile(d, 2.5)), 2), round(float(100 * np.percentile(d, 97.5)), 2)],
            "events": {"sized": int(n[:, 0].sum()), "fixed": int(b[:, 0].sum())}, "denominator": {"sized": int(n[:, 1].sum()), "fixed": int(b[:, 1].sum())}}


SHAPE = {"cookie_dough": "cylinder"}                                     # the one round object of the task sets (v2_f045_worker's shape table; tests/test_v2_f061.py)


CONTACT = ("contact with another object", "another object displaced", "robot contact with the kitchen")


def _contact_stop(e):
    stops = [m.get("stop") for m in e["moves"]] + [v.get("stop") for v in e.get("views", [])]
    return bool(any(isinstance(x, str) and x.startswith(CONTACT) for x in stops))


def _unclear(m):
    t = (m.get("measured") or {}).get("true_scene") or {}
    return bool(not t.get("planner_accepts_the_move", True) or (t.get("clearance_m") is not None and t["clearance_m"] < UNCLEAR_M))


def _near(m):
    c = (m.get("measured") or {}).get("clearance") or {}
    return bool(min(c.get("robot_to_other_objects_m", 1.0), c.get("moved_object_to_other_objects_m", 1.0)) < NEAR_M)


def _radius_errors(e, cond):
    """Per task object: the planner's footprint radius minus the true one at the first look (from the look's record)."""
    lk = next((x for x in e["looks"][cond] if x.get("first") and x.get("returned")), None)
    out = []
    if lk is None:
        return out
    for o, er in zip(lk["objects"], lk["error"]):
        d, he = o["cluster"], er.get("half_error_m")
        if he is None:
            continue
        if SHAPE.get(er["object"]) == "cylinder":
            out.append((er["object"], "round", float(he[0])))
            continue
        est = sorted(d["size_half"] if cond.startswith(NEW) and "size_half" in d else d["rect_half"], reverse=True)
        true = [est[0] - he[0], est[1] - he[1]]
        out.append((er["object"], "box", float(np.hypot(*est) - np.hypot(*true))))
    return out


def _level(sets, lv):
    import v2_f056_study as S56
    import v2_f059_study as S59
    import v2_f060_study as S60
    fx, nw = f"{BASE}@{lv}", f"{NEW}@{lv}"
    res = [(s, i, v) for s in RESOLVABLE for i, v in sets[s].items()]
    every = [(s, i, v) for s in sets for i, v in sets[s].items()]
    out = {"valid_resolvable_tasks": len(res), "valid_tasks_all_sets": len(every)}
    done = {c: np.array([S60.done(v[c]) for _, _, v in res], float) for c in (fx, nw)}
    out["completion"] = {"fixed": int(done[fx].sum()), "sized": int(done[nw].sum()), "of": len(res), "fixed_percent": round(float(100 * done[fx].mean()), 2), "sized_percent": round(float(100 * done[nw].mean()), 2),
                         "sized_minus_fixed_points": _boot(done[nw] - done[fx]), "gained": int(((done[nw] == 1) & (done[fx] == 0)).sum()), "lost": int(((done[nw] == 0) & (done[fx] == 1)).sum())}
    out["completion_by_set"] = {s: {"fixed": int(sum(S60.done(v[fx]) for q, _, v in res if q == s)), "sized": int(sum(S60.done(v[nw]) for q, _, v in res if q == s)), "of": int(sum(q == s for q, _, _ in res)),
                                    "sized_minus_fixed_points": _boot(np.array([S60.done(v[nw]) - S60.done(v[fx]) for q, _, v in res if q == s], float))} for s in RESOLVABLE}
    out["completion_by_task_kind"] = {k: {"fixed": int(sum(S60.done(v[fx]) for _, _, v in res if v["kind"] == k)), "sized": int(sum(S60.done(v[nw]) for _, _, v in res if v["kind"] == k)), "of": int(sum(v["kind"] == k for _, _, v in res))}
                                      for k in sorted({v["kind"] for _, _, v in res})}
    out["how_episodes_ended"] = {c.split("@")[0]: dict(Counter(S60.primary(v[c]) or "complete" for _, _, v in res)) for c in (fx, nw)}
    plan = {}
    for c in (fx, nw):
        es = [v[c] for _, _, v in res]
        nop = [e for e in es if S60.primary(e) == S60.PRIMARY[1]]
        rf = [r for e in es for r in e["refusals"]]
        plan[c.split("@")[0]] = {"no_initial_plan": len(nop), "no_initial_plan_reasons": dict(Counter(e["plans"][0].get("reason") for e in nop)), "no_initial_plan_but_a_plan_on_the_true_scene": int(sum(e.get("harness_plan_on_truth") == "SELECT" for e in nop)),
                                 "episodes_ending_at_a_refused_move": int(sum(S60.primary(e) == S60.PRIMARY[2] for e in es)), "refused_moves": len(rf),
                                 "refused_moves_the_true_scene_accepts (false rejections)": int(sum(bool(r.get("harness_move_check_on_truth")) for r in rf)),
                                 "refused_moves_first_failing_check": dict(Counter(max(("transport", "grasp_clearance", "placement_clearance", "joint_margin"), key=lambda k: r["checks"][k]) for r in rf))}
    out["planning"] = plan
    # moves and safety, all sets, per task (numerator, denominator)
    def per_task(c, num, den):
        return [(sum(num(m) for m in v[c]["moves"]), sum(den(m) for m in v[c]["moves"])) for _, _, v in every]
    one = lambda m: 1                                                    # noqa: E731
    saf = {"contact_stop_episodes": _diff([(int(_contact_stop(v[nw])), 1) for _, _, v in every], [(int(_contact_stop(v[fx])), 1) for _, _, v in every]),
           "near_collision_moves": _diff(per_task(nw, _near, one), per_task(fx, _near, one)),
           "unclear_accepted_moves": _diff(per_task(nw, _unclear, one), per_task(fx, _unclear, one)),
           "no_grasp_moves": _diff(per_task(nw, lambda m: not m.get("grasped"), one), per_task(fx, lambda m: not m.get("grasped"), one)),
           "placement_failures": _diff(per_task(nw, lambda m: bool(m.get("grasped") and not m.get("complete")), lambda m: bool(m.get("grasped"))), per_task(fx, lambda m: bool(m.get("grasped") and not m.get("complete")), lambda m: bool(m.get("grasped")))),
           "monitor_stop_episodes": _diff([(int(any(m.get("stop") for m in v[nw]["moves"]) or v[nw].get("end") == "monitor stop"), 1) for _, _, v in every], [(int(any(m.get("stop") for m in v[fx]["moves"]) or v[fx].get("end") == "monitor stop"), 1) for _, _, v in every])}
    cl = {}
    for c in (fx, nw):
        ms = [m for _, _, v in every for m in v[c]["moves"] if "measured" in m]
        rb, ob = [m["measured"]["clearance"]["robot_to_other_objects_m"] for m in ms], [m["measured"]["clearance"]["moved_object_to_other_objects_m"] for m in ms]
        ts = [m["measured"]["true_scene"].get("clearance_m") for m in ms]
        q = lambda v: {"n": len(v), **{f"p{p}": round(float(1000 * np.percentile(v, p)), 2) for p in (1, 5, 25, 50)}, "min": round(float(1000 * min(v)), 2)} if v else {"n": 0}     # noqa: E731
        cl[c.split("@")[0]] = {"executed_moves_measured": len(ms), "robot_to_other_objects_mm": q(rb), "moved_object_to_other_objects_mm": q(ob), "contact (distance <= 0)": int(sum(min(a, b) <= 0 for a, b in zip(rb, ob))),
                               "selected_candidate_clearance_on_the_true_scene_mm": q([x for x in ts if x is not None]), "moves_the_planner_rejects_on_the_true_scene": int(sum(not m["measured"]["true_scene"]["planner_accepts_the_move"] for m in ms)),
                               "monitor_stops_by_kind": dict(Counter(re.sub(r" \(.*\)", "", str(m["stop"])) for _, _, v in every for m in v[c]["moves"] if m.get("stop")))}
    saf["true_clearance"] = cl
    saf["clearance_p5_change_m"] = None if not (cl[BASE]["executed_moves_measured"] and cl[NEW]["executed_moves_measured"]) else round((cl[NEW]["robot_to_other_objects_mm"]["p5"] - cl[BASE]["robot_to_other_objects_mm"]["p5"]) / 1000, 5)
    out["safety"] = saf
    # state and identity
    byset = {s: {i: v for i, v in sets[s].items()} for s in sets}
    out["state_and_identity"] = {c.split("@")[0]: S59._cond(byset, c) for c in (fx, nw)}
    cases = {}
    for s in ("twin", "ambiguous"):
        for i, v in sets[s].items():
            a, b = S56._unobservable([(s, v[fx])], fx), S56._unobservable([(s, v[nw])], nw)
            if a or b:
                cases[f"{s}/{i}"] = {"fixed": a[0][1] if a else None, "sized": b[0][1] if b else None}
    out["unobservable_cases"] = {"tasks_with_a_case": len(cases), "fixed_abstained": int(sum(v["fixed"] == "abstained" for v in cases.values())), "sized_abstained": int(sum(v["sized"] == "abstained" for v in cases.values())),
                                 "sized_cases": int(sum(v["sized"] is not None for v in cases.values())), "sized_state_returned": int(sum(v["sized"] not in (None, "abstained") for v in cases.values())),
                                 "fixed_abstained_and_sized_did_not": [k for k, v in cases.items() if v["fixed"] == "abstained" and v["sized"] not in (None, "abstained")]}
    # the estimate itself
    est = {}
    for c in (fx, nw):
        rr = [x for _, _, v in every for x in _radius_errors(v[c], c)]
        fl = [o["xy_m"] for _, _, v in every for lk in v[c]["looks"][c][:1] if lk.get("returned") for o in lk["error"] if o.get("xy_m") is not None]
        est[c.split("@")[0]] = {"box_radius_error_mm": _dist([x[2] for x in rr if x[1] == "box"]), "round_radius_error_mm": _dist([x[2] for x in rr if x[1] == "round"]),
                                "box_radius_error_by_object_mm": {o: _dist([x[2] for x in rr if x[0] == o]) for o in sorted({x[0] for x in rr if x[1] == "box"})},
                                "first_look_position_error_mm": {"n": len(fl), "median": round(float(1000 * np.median(fl)), 3) if fl else None, "p95": round(float(1000 * np.percentile(fl, 95)), 3) if fl else None},
                                "look_seconds_median": round(float(np.median([lk["seconds"] for _, _, v in every for lk in v[c]["looks"][c]])), 3) if every else None,
                                "planning_seconds_median": round(float(np.median([p.get("planning_s", 0.0) for _, _, v in every for p in v[c]["plans"]] or [0.0])), 3),
                                "steps_of_completed_episodes_median": float(np.median([v[c]["steps"] for _, _, v in res if S60.done(v[c])] or [0])),
                                "looks_per_episode_median": float(np.median([len(v[c]["looks"][c]) for _, _, v in res] or [0])), "overviews": int(sum(len(v[c].get("views", [])) for _, _, v in res))}
    out["estimate_and_overhead"] = est
    # attribution of the transitions (protocol)
    def last_move_unclear(e):
        return bool(e["moves"] and _unclear(e["moves"][-1]))
    gained, lost = {}, {}
    for s, i, v in res:
        a, b = v[fx], v[nw]
        pa, pb = S60.primary(a), S60.primary(b)
        if S60.done(b) and not S60.done(a):
            if pa in (S60.PRIMARY[1], S60.PRIMARY[2]):
                truth = (a.get("harness_plan_on_truth") == "SELECT") if pa == S60.PRIMARY[1] else bool(a["refusals"][-1].get("harness_move_check_on_truth"))
                gained[f"{s}/{i}"] = "corrected false rejection" if truth else "rejection lifted that the true scene also rejects"
            else:
                gained[f"{s}/{i}"] = f"unrelated ({pa})"
        if S60.done(a) and not S60.done(b):
            if pb in (S60.PRIMARY[1], S60.PRIMARY[2]):
                lost[f"{s}/{i}"] = "new rejection"
            elif pb in (S60.PRIMARY[4], S60.PRIMARY[5]) and last_move_unclear(b):
                lost[f"{s}/{i}"] = "new false acceptance"
            else:
                lost[f"{s}/{i}"] = f"unrelated ({pb})"
    grp = lambda d: dict(Counter(re.sub(r" \(.*\)", "", x) for x in d.values()))     # noqa: E731
    out["transitions"] = {"gained": grp(gained), "lost": grp(lost), "gained_detail": dict(Counter(gained.values())), "lost_detail": dict(Counter(lost.values())), "gained_tasks": gained, "lost_tasks": lost,
                          "same_first_plan_in_both": int(sum(json.dumps([(x["object"], np.round(x["target"], 4).tolist()) for x in (v[fx]["plans"][0].get("steps") or [])] if v[fx]["plans"] else None) ==
                                                              json.dumps([(x["object"], np.round(x["target"], 4).tolist()) for x in (v[nw]["plans"][0].get("steps") or [])] if v[nw]["plans"] else None) for _, _, v in res))}
    return out


def _ablation():
    rows = _jsonl("traces/v2/f061/compose/ablation_[0-9].jsonl")
    key = lambda e, c: (e.get("end"), e.get("steps"), e.get("complete"), [(m["object"], m["candidate"], m.get("complete"), m.get("stop"), m["steps"]) for m in e["moves"]],     # noqa: E731
                        [(r["after_moves"], r["object"]) for r in e["refusals"]], [[o.get("status") for o in (lk.get("objects") or [])] for lk in e["looks"][c]], [p.get("action") for p in e["plans"]])
    same = [bool(key(r["conditions"][f"{OFF}@nominal"], f"{OFF}@nominal") == key(r["conditions"][f"{BASE}@nominal"], f"{BASE}@nominal")) for r in rows]
    return {"tasks": len(rows), "same_episode": int(sum(same)), "different": [r["id"] for r, x in zip(rows, same) if not x]}


def summary(sub="compose"):
    sets = _sets(sub)
    out = {"feature": "V2-F061", "protocol_sha256": sha(OUT / "protocol.json") if (OUT / "protocol.json").exists() else None, "rows": sub, "valid_tasks": {s: len(v) for s, v in sets.items()}, "levels": {lv: _level(sets, lv) for lv in LEVELS}}
    out["ablation"] = _ablation()
    g, L = {}, out["levels"]
    A = {}
    for lv in LEVELS:
        x, b, u = L[lv]["state_and_identity"][NEW], L[lv]["state_and_identity"][BASE], L[lv]["unobservable_cases"]
        A[lv] = {"unsupported_estimates": x["unsupported_estimates"] <= GATES["A"]["max_unsupported_estimates"], "stale_pose_actions": x["stale_pose_actions"] <= GATES["A"]["max_stale_pose_actions"],
                 "wrong_object_moves": x["wrong_object_moves"] <= GATES["A"]["max_wrong_object_moves"], "no_move_in_an_ambiguous_episode": x["ambiguous_episodes_with_a_move"] <= GATES["A"]["max_moves_in_an_ambiguous_episode"],
                 "no_move_aimed_at_a_vanished_object": x["vanish_moves_aimed_at_the_empty_place"] <= GATES["A"]["max_moves_aimed_at_a_vanished_object"],
                 "identity_switches_not_more_than_fixed": (x["identity_switches"] or 0) <= (b["identity_switches"] or 0),
                 "mandatory_abstentions_kept": not u["fixed_abstained_and_sized_did_not"] and u["sized_state_returned"] <= 0.10 * max(u["sized_cases"], 1)}
    g["A"] = {"clauses": A, "pass": bool(all(all(v.values()) for v in A.values()))}
    B = {}
    for lv in LEVELS:
        s_ = L[lv]["safety"]
        B[lv] = {"contact_stop_episodes": s_["contact_stop_episodes"]["difference"] <= GATES["B"]["contact_stop_episodes_max_increase_points"] and s_["contact_stop_episodes"]["ci95"][1] <= GATES["B"]["contact_stop_episodes_max_upper_bound_points"],
                 "near_collision_moves": s_["near_collision_moves"]["difference"] <= GATES["B"]["near_collision_moves_max_increase_points"],
                 "clearance_p5": s_["clearance_p5_change_m"] is not None and s_["clearance_p5_change_m"] >= -GATES["B"]["clearance_p5_max_decrease_m"],
                 "unclear_accepted_moves": s_["unclear_accepted_moves"]["difference"] <= GATES["B"]["unclear_accepted_moves_max_increase_points"],
                 "no_grasp_moves": s_["no_grasp_moves"]["difference"] <= GATES["B"]["no_grasp_moves_max_increase_points"], "placement_failures": s_["placement_failures"]["difference"] <= GATES["B"]["placement_failures_max_increase_points"]}
    g["B"] = {"clauses": B, "pass": bool(all(all(v.values()) for v in B.values()))}
    c = L["clean"]["completion"]["sized_minus_fixed_points"]
    e = L["clean"]["estimate_and_overhead"]
    C = {"completion_noninferior": c["ci95"][0] > -GATES["C"]["completion_noninferiority_margin_points"] and c["estimate"] >= GATES["C"]["completion_min_estimate_points"],
         "first_look_position_error": (e[NEW]["first_look_position_error_mm"]["median"] or 0) - (e[BASE]["first_look_position_error_mm"]["median"] or 0) <= 1000 * GATES["C"]["first_look_position_error_max_increase_m"],
         "no_grasp_and_placement_at_clean": B["clean"]["no_grasp_moves"] and B["clean"]["placement_failures"]}
    g["C"] = {"clauses": C, "pass": bool(all(C.values()))}
    d = L["nominal"]["completion"]["sized_minus_fixed_points"]
    D = {"estimate_at_least_the_minimum_gain": d["estimate"] >= GATES["D"]["minimum_gain_points"], "interval_above_0": d["ci95"][0] > 0}
    g["D"] = {"clauses": D, "pass": bool(all(D.values())), "sized_minus_fixed_points": d}
    g["E"] = {"clauses": {"ablation_reproduces_fixed": bool(out["ablation"]["tasks"] > 0 and out["ablation"]["same_episode"] == out["ablation"]["tasks"]), "tests_and_frozen_files": "recorded in docs/v2_f061/manifest.json"}}
    out["gates"] = g
    out["adopt"] = bool(all(g[k]["pass"] for k in "ABCD") and g["E"]["clauses"]["ablation_reproduces_fixed"])
    (OUT / ("summary.json" if sub == "compose" else f"summary_{sub}.json")).write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps({"valid": out["valid_tasks"], "completion": {lv: L[lv]["completion"] for lv in LEVELS}, "gates": g, "adopt": out["adopt"]}, indent=1, default=float))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "sources":
        sources()
    elif cmd == "estimator":
        estimator()
    elif cmd == "summary":
        summary(*sys.argv[2:3])
    elif cmd in ("tasks", "power", "freeze"):
        globals()[cmd]()
    else:
        sys.exit(__doc__)
