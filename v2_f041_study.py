#!/usr/bin/env python3
"""F041 study side: development diagnostics, held-out task lists, the frozen protocol and the summary.

  python v2_f041_study.py dev        development evidence (no policy on new scenes) -> docs/v2_f041/development.json
  python v2_f041_study.py tasks      held-out task lists from the scans (traces/v2/f041/scan) -> traces/v2/f041/tasks, docs/v2_f041/tasks.json
  python v2_f041_study.py freeze     write docs/v2_f041/protocol.json (refuses to overwrite)
  python v2_f041_study.py summary    gates and tables -> docs/v2_f041/summary.json"""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import v2_f035_skill as K35  # noqa: E402
import v2_f039_bench as B  # noqa: E402
import v2_f039_study as S39  # noqa: E402
import v2_f040_bench as F  # noqa: E402
import v2_f040_study as S40  # noqa: E402
import v2_f041_bench as R  # noqa: E402

DOCS, TRACES = ROOT / "docs" / "v2_f041", ROOT / "traces" / "v2" / "f041"
MODEL = S39.MODEL
OBJECTS = ["cube", "bar", "slab", "post", "can", "puck", "tube", "bar_heavy", "brick", "jar"]
DOMAIN = json.loads((ROOT / "docs/v2_f039/manifests.json").read_text())["domain"]
BLOCK_OBJECTS = [o for o in OBJECTS if DOMAIN[o]["obstacle"]]
PRISMS = ["bar", "slab", "post", "brick"]
HELD_OUT = (289000, 289999)                                              # evaluation-split seeds no earlier feature has used
LEVELS = ["L0", "L2"]
# seed layout inside the held-out range: object k (index in OBJECTS) owns 289000 + 100 k .. + 99
LAYOUT = {"H_rep plain": {"offset": 0, "seeds": 10, "take": 4}, "H_sym prisms (plain)": {"offset": 10, "seeds": 10, "take": 4}, "H_rep obstacle": {"offset": 20, "seeds": 20, "take": 6},
          "H_abs (obstacle; scenes where F040 nominal abstains at exact state)": {"offset": 40, "seeds": 60, "take": 8},
          "H_sym cube (plain)": {"first": 289120, "seeds": 40, "take": 24, "note": "the bar's unused obstacle range (the bar has no obstacle scenes)"}}
GATES = {
    "A": "recovery correctness: no SELECT of reobserve, expand, combined or cond_fallback fails a hard safety check (0 violations over every held-out decision); at most 3 observations, 1 expansion and 12 added candidates "
         "per scene; a decisions-only rerun of the held-out recovery runs reproduces every decision",
    "B_min_recovery_success": 0.50, "B_max_monitor_stop_increase_points": 2.0, "B_max_monitor_stops_among_recovered": 0.10,
    "B": "recovery benefit, per adoptable condition (reobserve, expand, combined), levels L0 and L2 pooled, paired over scenes: on the representative set H_rep completed tasks per assigned scene exceed F040 nominal's "
         "(95% interval above 0) with the monitor-stop rate at most 2 points higher; and on the enriched set H_abs at least 50% of the baseline abstentions are completed with monitor stops in at most 10% of them. "
         "cond_fallback and f039_fallback are reported and cannot pass",
    "C_min_discordant": 3,
    "C": "symmetry robustness on H_sym (camera estimate): the symmetry-aware condition has fewer estimates in the wrong labelled frame (|yaw error| > 45 deg) than F040's single-yaw estimator, every discordant scene "
         "favours it, there are at least 3 discordant scenes, and it completes at least as many tasks",
    "D_min_recall_gain_points": 10.0, "D_max_false_stop": 0.02, "D_min_missed_class6": 0.60,
    "D": "handoff verification on selected candidates only. A verifier variant would have to raise failure recall by at least 10 points with at most 2% false stops. Development diagnosis supports no variant (see "
         "development.json), so none is evaluated and no improvement can be claimed. The diagnosis itself is tested on held-out selected handoffs: at least 60% of the missed failing placements are Skill B "
         "execution failures (the scripted placement succeeds from the same handoff state)",
    "E_max_regression_scene_runs": 2, "E_should_change": 0.80, "E_should_remain": 0.90,
    "E": "regression with the combined condition at exact state: on F039's joint-limit and ordinary sets completion is at most 2 scene-runs below F040's recorded nominal result; on the goal-counterfactual pairs it "
         "responds appropriately in at least 80% of should-change and 90% of should-remain pairs; and on H_abs scenes where no first-set or expanded candidate passes the hard checks at exact state it abstains in every one"}
RUNS = {"recovery": {"sets": ["H_abs", "H_rep"], "levels": LEVELS, "realization": 0, "conditions": R.CONDITIONS},
        "regression": {"sets": ["E_joint", "E_ord", "CF"], "levels": ["L0"], "realization": 0},
        "correlated_reobservation": {"sets": ["H_abs", "H_rep"], "levels": ["L2"], "correlation_with_first_observation": 0.5, "conditions": ["reobserve", "combined"]},
        "decision_tests (no policy)": {"sets": ["H_abs", "H_rep"], "variants": ["rerun L0", "rerun L2", "first observation stale (L2)", "first observation invalid (L2)"]},
        "symmetry": {"sets": ["H_sym"], "conditions": ["single", "sym", "sym_reobs"], "decision_tests": ["sym_noprior", "sym_reobs_noprior"]}}
ABSTENTION_CLASSES = ["1 perception: a first-set candidate passes on the exact pose", "2 missing candidate: none of the first set passes on the exact pose, a supported expanded candidate does",
                      "3 conservative evaluator: no first-set or expanded candidate passes, but a rejected first-set candidate passes the hard checks on the exact pose and completes when executed",
                      "4 genuine infeasibility: none of the above", "5 invalid or stale observation"]


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


_rate, paired = S39._rate, S39.paired


def _jsonl(pattern):
    return [json.loads(l) for f in sorted(TRACES.glob(pattern)) for l in f.read_text().splitlines()]


# ------------------------------------------------------------------------------------------------------------ development
def _handoff_diagnosis(executions):
    """Selected, executed stable handoffs: what F040's verifier stopped, by failure class."""
    rows = []
    for x in executions:
        if not x["skill_a"]["stable_grasp"]:
            continue
        cls = S40.classify(x)
        rows.append({"ok": bool(x["b"]["success"]), "stop": x["handoff"]["verify"]["nominal"]["action"] == F.STOP, "cls": cls, "reason": x["b"].get("reason"), "monitor": x["b"].get("stop")})
    fail = [r for r in rows if not r["ok"]]
    missed = [r for r in fail if not r["stop"]]
    c6 = [r for r in missed if r["cls"] == S40.CLASSES[6]]
    return {"handoffs": len(rows), "failing_placements": len(fail), "stopped_before_a_failure": len(fail) - len(missed), "false_stops": int(sum(r["stop"] for r in rows if r["ok"])), "succeeding_placements": len(rows) - len(fail),
            "failures_by_class": {k: {"n": v, "stopped": int(sum(r["stop"] for r in fail if r["cls"] == k))} for k, v in sorted(Counter(r["cls"] for r in fail).items())},
            "missed_by_skill_b_reason": dict(Counter(str(r["reason"]) for r in missed)), "missed": len(missed), "missed_skill_b_execution": len(c6), "missed_skill_b_execution_fraction": len(c6) / len(missed) if missed else None}


def development():
    """Evidence available before the freeze: F039's scripted development screening, F040's (now known) held-out runs
    used as development traces, and F041's own planner / scripted-expert scan of development scenes."""
    out = {"feature": "V2-F041", "note": "no frozen-policy run on any F041 held-out seed; F040's recorded runs are development evidence here"}
    # 1 clearance band: F039 development screening (scripted expert, exact state)
    bins = [0.0, 0.001, 0.002, 0.003, 0.004, 0.006, 0.010]
    band = Counter()
    for f in sorted((ROOT / "traces/v2/f039/dev").glob("block_*.jsonl")):
        obj = f.name.split("block_")[1].rsplit("_", 1)[0]
        for l in f.read_text().splitlines():
            r = json.loads(l)
            for c in r.get("candidates", []) if r.get("valid") else []:
                if "predicted" not in c or c.get("skill_b") is None:
                    continue
                p = c["predicted"]
                v = B.evaluate(p["state"], p["checks"], obj)
                if p["local"]["feasible"] and v["verdicts"]["kinematic"]:
                    k = int(np.digitize(p["checks"]["clearance_m"], bins))
                    band[(k, bool(c["skill_b"]["success"]))] += 1
    names = ["< 0"] + [f"{a * 1000:g}-{b * 1000:g}" for a, b in zip(bins[:-1], bins[1:])] + [">= 10"]
    out["clearance_band_mm"] = {"source": "traces/v2/f039/dev/block_*.jsonl: candidates that are locally feasible and pass the kinematic verdict; scripted Skill A then scripted Skill B",
                                "placed_of_executed": {names[k]: [band[(k, True)], band[(k, True)] + band[(k, False)]] for k in range(len(names))},
                                "choice": f"hard clearance {R.HARD_CLEAR_M * 1000:g} mm (planning margin {B.CLEAR_MIN_M * 1000:g} mm)"}
    # 2 F040 abstentions at exact state and F039's fallback on the same scenes
    ref = S40.reference("E_clear")
    rows = S40.load("E_clear", "L0_r0")
    ab = [i for i, r in rows.items() if r["decisions"]["nominal"]["action"] != F.SELECT]
    out["f040_abstentions_exact_state"] = {"scenes": len(ab), "objects": dict(Counter(rows[i]["object"] for i in ab)),
                                           "best_first_set_clearance_mm": {i: round(max((p["verdict"]["margins"]["clearance"] + 1) * B.CLEAR_MIN_M * 1000 for p in rows[i]["plans"]["1"].values() if p["local"]["feasible"] and p["verdict"]["verdicts"]["kinematic"]), 2) for i in ab},
                                           "f039_fallback_complete": [int(sum(ref[k][i]["complete"] for i in ab)) for k in (0, 1)], "f039_fallback_monitor_stops": [int(sum(ref[k][i]["stop"] for i in ab)) for k in (0, 1)],
                                           "reading": "every abstention is a cylinder; every first-set candidate fails the clearance margin only; the closing axes of the first set are 60 degrees apart"}
    # 3 F041 development scan: expansion and fallbacks, scripted expert
    scan = _jsonl("dev/block_*.jsonl")
    val = [r for r in scan if r["valid"]]
    abst = [r for r in val if r["nominal"]["action"] != F.SELECT]
    res = {"scenes": len(val), "nominal_abstains": len(abst), "by_object": {}}
    for o in sorted({r["object"] for r in val}):
        a = [r for r in abst if r["object"] == o]
        d = {"scenes": int(sum(r["object"] == o for r in val)), "abstains": len(a)}
        for cond in ("expand", "cond_fallback", "f039_fallback"):
            sel = [(r, r["conditions"][cond]["candidate"]) for r in a if r["conditions"][cond]["action"] == F.SELECT]
            d[cond] = {"selects": len(sel), "scripted_complete": int(sum(bool(r["scripted"][c]["stable_grasp"] and r["scripted"][c]["skill_b"] and r["scripted"][c]["skill_b"]["success"]) for r, c in sel)),
                       "scripted_monitor_stops": int(sum(bool(r["scripted"][c]["skill_a_stop"] or (r["scripted"][c]["skill_b"] or {}).get("stop")) for r, c in sel))}
        res["by_object"][o] = d
    res["total"] = {cond: {k: int(sum(d[cond][k] for d in res["by_object"].values())) for k in ("selects", "scripted_complete", "scripted_monitor_stops")} for cond in ("expand", "cond_fallback", "f039_fallback")}
    out["expansion_scan"] = {"source": "traces/v2/f041/dev/block_*.jsonl (development seeds 280000-280039, obstacle scenes, exact state, scripted expert; no policy)", **res}
    # 4 cube yaw: F040 camera runs
    cam = [r for s in S40.SETS for r in S40.load(s + "_box", "cam_r0").values()]
    wrong = [r for r in cam if abs(r["estimates"]["1"]["error"]["yaw_rad"]) > np.pi / 4]
    out["camera_frame_errors_f040"] = {"scenes": len(cam), "wrong_labelled_frame": len(wrong), "objects": dict(Counter(r["object"] for r in wrong)),
                                       "cube_half_extents_m": sorted({tuple(round(v, 5) for v in r["estimates"]["1"]["half_extents"]) for r in cam if r["object"] == "cube"}),
                                       "skill_a_stable_in_those": int(sum(r["executions"][0]["skill_a"]["stable_grasp"] for r in wrong)), "placement_reason": dict(Counter(str(r["executions"][0]["b"]["reason"]) for r in wrong)),
                                       "final_yaw_err_deg": [round(float(np.degrees(r["executions"][0]["b"]["final_yaw_err_rad"])), 1) for r in wrong],
                                       "reading": "the control cube is not a cube: its sides differ by less than the estimator resolves, and F040 assigned the object's x axis to the longer fitted side (a 180-degree period). "
                                                  "The grasp is unaffected (stable in all); the absolute goal yaw then asks for a turn 90 degrees off, and the labelled placement check fails"}
    # 5 handoff verification on selected candidates (F040 L1-L3)
    seen, ex = set(), []
    for name in S40.SETS:
        for lv in ("L1", "L2", "L3"):
            for real in S40.REALIZATIONS:
                for i, r in S40.load(name, f"{lv}_r{real}").items():
                    for s in F.STRATEGIES:
                        d = r["decisions"][s] if r["valid"] else {"action": None}
                        key = (name, lv, real, i, d.get("candidate"), d.get("n_obs"))
                        if d["action"] == F.SELECT and key not in seen:
                            seen.add(key)
                            ex.append(S40.execution(r, d["candidate"], d["n_obs"]))
    out["handoff_selected_f040"] = {**_handoff_diagnosis(ex), "reading": "most missed failures are Skill B release-timing failures from handoff states whose online signals are ordinary; nothing measured at the handoff "
                                    "separates them, and a wider clearance margin would stop many more succeeding placements than failing ones. No verifier variant is supported"}
    DOCS.mkdir(parents=True, exist_ok=True)
    (DOCS / "development.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "note"}, indent=1, default=float)[:6000])
    return out


# ------------------------------------------------------------------------------------------------------------ tasks
def _base(o):
    return HELD_OUT[0] + 100 * OBJECTS.index(o)


def scan_plan():
    """The scans the task lists are built from: (name, object, first seed, n, obstacle)."""
    out = []
    for o in OBJECTS:
        out.append((f"plain_{o}", o, _base(o), 20, False))
        if o in BLOCK_OBJECTS:
            out.append((f"block_{o}", o, _base(o) + 20, 80, True))
    out.append(("plain_cube_sym", "cube", LAYOUT["H_sym cube (plain)"]["first"], LAYOUT["H_sym cube (plain)"]["seeds"], False))
    return out


def tasks():
    """Held-out task lists. A scene enters by its seed position and validity; H_abs additionally by F040's nominal rule
    abstaining at exact state (planner only). No execution outcome is used."""
    rows = {name: {r["seed"]: r for r in _jsonl(f"scan/{name}.jsonl")} for name, *_ in scan_plan()}

    def task(prefix, r):
        return {"id": f"{prefix}_{r['object']}_{r['seed']}", "seed": r["seed"], "object": r["object"], "block_side": r["block_side"], "families": DOMAIN[r["object"]]["families"], "reset_hash": r["reset_hash"],
                "nominal_exact": r["nominal"]["action"]}

    def take(name, lo, n, k, keep=lambda r: True):
        got = [rows[name][s] for s in range(lo, lo + n) if rows[name][s]["valid"] and keep(rows[name][s])]
        return got[:k]
    sets = {"H_rep": [], "H_abs": [], "H_sym": []}
    for o in OBJECTS:
        b = _base(o)
        sets["H_rep"] += [task("H_rep", r) for r in take(f"plain_{o}", b, 10, 4)]
        if o in BLOCK_OBJECTS:
            sets["H_rep"] += [task("H_rep", r) for r in take(f"block_{o}", b + 20, 20, 6)]
            sets["H_abs"] += [task("H_abs", r) for r in take(f"block_{o}", b + 40, 60, 8, lambda r: r["nominal"]["action"] != F.SELECT)]
        if o in PRISMS:
            sets["H_sym"] += [task("H_sym", r) for r in take(f"plain_{o}", b + 10, 10, 4)]
    c = LAYOUT["H_sym cube (plain)"]
    sets["H_sym"] = [task("H_sym", r) for r in take("plain_cube_sym", c["first"], c["seeds"], c["take"])] + sets["H_sym"]
    (TRACES / "tasks").mkdir(parents=True, exist_ok=True)
    out = {"seeds": HELD_OUT, "layout": LAYOUT, "sets": {}}
    for name, ts in sets.items():
        (TRACES / "tasks" / f"{name}.json").write_text(json.dumps(ts, indent=1) + "\n")
        out["sets"][name] = {"tasks": len(ts), "by_object": dict(Counter(t["object"] for t in ts)), "obstacle": int(sum(t["block_side"] is not None for t in ts)),
                             "nominal_abstains_at_exact_state": int(sum(t["nominal_exact"] != F.SELECT for t in ts)), "sha256": _sha(TRACES / "tasks" / f"{name}.json"), "ids": [t["id"] for t in ts]}
    blk = [r for n, *_ in scan_plan() if n.startswith("block_") for r in rows[n].values() if r["valid"] and r["seed"] % 100 >= 40]
    out["h_abs_screening"] = {"valid_obstacle_scenes_screened": len(blk), "nominal_abstains": int(sum(r["nominal"]["action"] != F.SELECT for r in blk)),
                              "by_object": {o: [int(sum(r["nominal"]["action"] != F.SELECT for r in blk if r["object"] == o)), int(sum(r["object"] == o for r in blk))] for o in BLOCK_OBJECTS}}
    for name in ("E_joint", "E_ord", "CF"):                             # F039's frozen lists, for the regression runs
        src = S40.TRACES / "tasks" / f"{name}.json"
        (TRACES / "tasks" / f"{name}.json").write_bytes(src.read_bytes())
        out["sets"][name] = {"tasks": len(json.loads(src.read_text())), "sha256": _sha(src), "source": "F039's frozen list (docs/v2_f039/manifests.json)"}
    (DOCS / "tasks.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: {x: v[x] for x in v if x != "ids"} for k, v in out["sets"].items()}, indent=1), json.dumps(out["h_abs_screening"]))
    return out


# ------------------------------------------------------------------------------------------------------------ protocol
def protocol():
    dev = json.loads((DOCS / "development.json").read_text())
    return {
        "feature": "V2-F041",
        "question": "can feasible skill compositions be recovered from conservative rejection and ambiguous perception without weakening hard safety constraints or retraining the frozen skills",
        "baseline": {"commit": "5141fc3 (V2-F040)", "execution_checkpoint": {"name": MODEL, "path": S39.MODEL_PATH, "sha256": _sha(ROOT / S39.MODEL_PATH / "model.safetensors")},
                     "unchanged": "policy, goal encoding, skill interfaces, monitors, joint thresholds, step budgets, completion criteria; F039's candidates, local check and evaluator with their constants; F040's "
                                  "StateEstimate, decision boundary, nominal decision, noise proxy, camera estimator and handoff verifier"},
        "safety_contract": {"hard_checks": R.hard_check.__doc__, "hard_clearance_m": R.HARD_CLEAR_M, "hard_joint_margin_rad": R.HARD_JOINT_MARGIN_RAD, "max_estimate_age_s": R.MAX_AGE_S,
                            "rule": "no recovery condition may execute a candidate that fails a hard check; reobserve, expand and combined execute only candidates that pass the full evaluator (planning margins "
                                    f"{B.CLEAR_MIN_M * 1000:g} mm and {B.LOCAL_MARGIN_RAD:g} rad), which is stricter; the independent execution monitor is unchanged and always active",
                            "source_of_the_hard_clearance": dev["clearance_band_mm"]},
        "recovery": {"budgets": {"max_observations": R.MAX_OBSERVATIONS, "expansions_per_scene": 1, "max_expanded_candidates": R.MAX_EXPANDED},
                     "conditions": {"nominal": "F040: abstain when no first-set candidate passes", "reobserve": "while abstaining and the estimate is uncertain, invalid or stale: REQUEST_REOBSERVATION, fuse, replan the first set",
                                    "expand": "when abstaining on a valid estimate: the expanded set, same local check and evaluator; the accepted candidate with the best score",
                                    "combined": "reobserve, then expand on the final estimate", "cond_fallback": R.fallback_eligible.__doc__ + " The eligible candidate with the best score. EVALUATION ONLY.",
                                    "f039_fallback": "F039's unconditional best-score execution. Diagnostic reference only; not eligible for adoption"},
                     "expand": R.expand.__doc__, "validated_domain": "F039 Gate A's supported candidate families per object (docs/v2_f039/manifests.json 'domain')",
                     "public_outcomes": "SELECT(candidate) | ABSTAIN(reason) | REQUEST_REOBSERVATION(reason); the stage, the trail of requests and the expansion record are internal fields of the decision record",
                     "observation_correlation": "the proxy's observations are independent by construction and fuse() assumes it; a separate run gives every later observation's error a correlation of 0.5 with the first "
                                                "one's while fuse() still assumes independence. Camera reobservations of a static scene are identical (fully correlated)"},
        "abstention_taxonomy": {"classes": ABSTENTION_CLASSES, "rule": "the first class that applies, in the order 5, 1, 2, 3, 4; the flags behind each class are kept separately for every abstention",
                                "labels": "offline only: the planner on the exact pose, and frozen-policy executions of the fallback conditions"},
        "symmetry": {"representation": R.yaw_hypotheses.__doc__, "order": R.symmetry_order.__doc__, "side_tolerance_m": R.SYM_SIDE_TOL_M, "resolve": R.resolve.__doc__, "max_turn_rad": K35.DEST_YAW, "turn_tolerance_rad": R.TURN_TOL_RAD,
                     "known": "object identity and dimensions, the task's absolute goal yaw and its largest object turn (as in F040); no simulator object pose",
                     "conditions": {"single": "F040's camera estimate", "sym": "hypotheses, per-hypothesis hand goals and object turn, decision only if exactly one hypothesis is consistent with the task",
                                    "sym_reobs": "the same with up to 2 further images when more than one hypothesis is consistent"},
                     "camera_sigma": json.loads((ROOT / "docs/v2_f040/protocol.json").read_text())["camera_estimator"]["reported_sigma"], "development_reading": dev["camera_frame_errors_f040"]["reading"]},
        "handoff_verification": {"verifier": "F040's, unchanged", "development_diagnosis": {k: dev["handoff_selected_f040"][k] for k in ("handoffs", "failing_placements", "stopped_before_a_failure", "false_stops", "failures_by_class", "missed", "missed_skill_b_execution", "reading")}},
        "seeds": {"development": "280000-283999, and every seed F039 / F040 already ran (their results are known)", "held_out": list(HELD_OUT), "layout": LAYOUT,
                  "selection": "by seed position and reset validity; H_abs also by F040's nominal rule abstaining at exact state (planner only). No execution outcome selects a scene",
                  "disclosure": "the held-out scans (planner only) were run before the freeze to build the task lists; they record nominal decisions and nothing about recovery. "
                                "A 3-scene frozen-policy run on development seeds (can, 280001 / 280002 / 280005, L2) and a decisions-only run of the symmetry conditions on F040's box scenes checked the code before the freeze"},
        "tasks": json.loads((DOCS / "tasks.json").read_text())["sets"],
        "runs": RUNS, "noise_levels": {k: {"sigma_xy_m": F.LEVELS[k][0], "sigma_yaw_rad": F.LEVELS[k][1]} for k in LEVELS},
        "metrics": {"primary": ["completed tasks per assigned scene", "monitor stops per assigned scene", "abstention rate", "recovery success among baseline abstentions", "hard-safety violations", "ordinary-scene regressions"],
                    "secondary": ["expanded candidates generated / supported / accepted", "false rejection and acceptance", "observations", "planning time", "Skill A on expanded candidates", "frame errors",
                                  "selected-distribution handoff verification"],
                    "adoption": "assigned-task success; attempted-task success is reported beside it"},
        "counterfactual": "F039's pairs: appropriate = the default under the base goal and, for should-change, another candidate under the changed goal that completes (scripted label, or for an expanded candidate "
                          "its execution); an abstention under either goal is not appropriate",
        "gates": GATES,
        "analysis": "counts with Wilson 95% intervals; paired differences with paired bootstrap intervals over scenes; anything outside the gates is exploratory"}


def freeze():
    p = DOCS / "protocol.json"
    if p.exists():
        sys.exit(f"{p} exists: the protocol is frozen")
    p.write_text(json.dumps(protocol(), indent=1, default=float) + "\n")
    print("frozen", _sha(p))

# ------------------------------------------------------------------------------------------------------------ summary
def load(name, tag):
    rows = {}
    for f in sorted((TRACES / "runs").glob(f"{name}_{tag}_[0-9].jsonl")):
        for l in f.read_text().splitlines():
            r = json.loads(l)
            rows[r["id"]] = r
    return rows


def _tasks(name):
    return json.loads((TRACES / "tasks" / f"{name}.json").read_text())


def execution(r, cand, n_obs):
    return next((x for x in r.get("executions", []) if x["id"] == cand and x["n_obs"] == n_obs), None)


def outcome(r, cond):
    """What one condition did in one scene."""
    if not r["valid"]:
        return {"attempted": False, "complete": False, "stop": False, "abstain": False, "invalid": True, "requests": 0, "n_obs": 0, "hard_violation": False, "stage": None, "exec": None}
    d = r["conditions"][cond]
    base = {"requests": d["requests"], "n_obs": d["n_obs"], "stage": d["stage"], "invalid": False}
    if d["action"] != F.SELECT:
        return {**base, "attempted": False, "complete": False, "stop": False, "abstain": True, "reason": d["reason"], "hard_violation": False, "exec": None}
    x = execution(r, d["candidate"], d["n_obs"])
    assert x is not None, (r["id"], cond)
    a, b = x["skill_a"], x.get("b")
    return {**base, "attempted": True, "complete": bool(a["stable_grasp"] and b["success"]), "stop": bool(a["stop"] or (b and b["stop"])), "abstain": False, "hard_violation": not d["hard"]["ok"], "cls": S40.classify(x),
            "expanded": bool(d.get("selected_expanded")), "stable_grasp": bool(a["stable_grasp"]), "exec": x}


def _counts(os_):
    n = len(os_)
    return {"assigned": n, "complete": _rate(sum(o["complete"] for o in os_), n), "attempted": int(sum(o["attempted"] for o in os_)), "abstained": int(sum(o["abstain"] for o in os_)),
            "monitor_stops": int(sum(o["stop"] for o in os_)), "reobservation_requests": int(sum(o["requests"] for o in os_)), "hard_violations": int(sum(o["hard_violation"] for o in os_)),
            "selected_expanded": int(sum(bool(o.get("expanded")) for o in os_)), "failure_classes": dict(Counter(o["cls"] for o in os_ if o["attempted"] and not o["complete"]))}


def recovery():
    """H_abs and H_rep, per level and pooled: every condition against F040 nominal, paired over scenes."""
    out = {}
    for name in ("H_abs", "H_rep"):
        ids = [t["id"] for t in _tasks(name)]
        rows = {lv: load(name, f"{lv}_r0") for lv in LEVELS}
        assert all(len(rows[lv]) == len(ids) for lv in LEVELS), (name, {lv: len(rows[lv]) for lv in LEVELS})
        res = {"scenes": len(ids), "invalid_rows": int(sum(not r["valid"] for lv in LEVELS for r in rows[lv].values())), "levels": {}, "pooled": {}}
        oc = {lv: {c: [outcome(rows[lv][i], c) for i in ids] for c in R.CONDITIONS} for lv in LEVELS}
        for lv in LEVELS:
            res["levels"][lv] = {}
            ab = [k for k, o in enumerate(oc[lv]["nominal"]) if o["abstain"]]
            for c in R.CONDITIONS:
                d = _counts(oc[lv][c])
                d["complete_minus_nominal_points"] = paired([o["complete"] for o in oc[lv][c]], [o["complete"] for o in oc[lv]["nominal"]])
                d["among_nominal_abstentions"] = {"n": len(ab), "attempted": int(sum(oc[lv][c][k]["attempted"] for k in ab)), "complete": int(sum(oc[lv][c][k]["complete"] for k in ab)), "monitor_stops": int(sum(oc[lv][c][k]["stop"] for k in ab))}
                ex = [o for o in oc[lv][c] if o.get("expanded")]
                d["expanded_selections"] = {"n": len(ex), "stable_grasp": int(sum(o["stable_grasp"] for o in ex)), "complete": int(sum(o["complete"] for o in ex)), "monitor_stops": int(sum(o["stop"] for o in ex))}
                res["levels"][lv][c] = d
        mean = lambda c, key: np.mean([[float(o[key]) for o in oc[lv][c]] for lv in LEVELS], axis=0)     # noqa: E731  per scene, over the levels
        for c in R.CONDITIONS:
            ab = [(lv, k) for lv in LEVELS for k, o in enumerate(oc[lv]["nominal"]) if o["abstain"]]
            res["pooled"][c] = {"complete_rate": float(mean(c, "complete").mean()), "monitor_stop_rate": float(mean(c, "stop").mean()), "abstention_rate": float(mean(c, "abstain").mean()), "attempted_rate": float(mean(c, "attempted").mean()),
                                "complete_minus_nominal_points": paired(mean(c, "complete"), mean("nominal", "complete")), "monitor_stops_minus_nominal_points": paired(mean(c, "stop"), mean("nominal", "stop")),
                                "among_nominal_abstentions": {"n": len(ab), "complete": int(sum(oc[lv][c][k]["complete"] for lv, k in ab)), "monitor_stops": int(sum(oc[lv][c][k]["stop"] for lv, k in ab)), "attempted": int(sum(oc[lv][c][k]["attempted"] for lv, k in ab))},
                                "hard_violations": int(sum(o["hard_violation"] for lv in LEVELS for o in oc[lv][c])), "observations_mean": float(np.mean([o["n_obs"] for lv in LEVELS for o in oc[lv][c] if not o["invalid"]]))}
        lat = [r["planning_s"] for lv in LEVELS for r in rows[lv].values() if r["valid"]]
        res["planning_s"] = {"first_set_one_observation_mean": float(np.mean([p["first_set_1"] for p in lat])), "expanded_set_mean_when_generated": float(np.mean([v for p in lat for k, v in p.items() if k.startswith("expanded")] or [0.0])),
                             "all_conditions_total_mean": float(np.mean([sum(p.values()) for p in lat]))}
        ex = [(len(v), sum(c.get("supported", False) for c in r["candidates"].values() if c.get("expanded"))) for lv in LEVELS for r in rows[lv].values() if r["valid"] for v in r["expanded_plans"].values()]
        res["expansion"] = {"scenes_expanded": len(ex), "generated_max": max([a for a, _ in ex] or [0]), "generated_mean": float(np.mean([a for a, _ in ex] or [0])), "supported_mean": float(np.mean([b for _, b in ex] or [0]))}
        out[name] = res
    return out


def _hard_lite(p):
    return bool(p["local"] and p["margins"]["kinematic"] >= R.HARD_JOINT_MARGIN_RAD / B.LOCAL_MARGIN_RAD - 1.0 - 1e-9 and p["margins"]["clearance"] >= R.HARD_CLEAR_M / B.CLEAR_MIN_M - 1.0 - 1e-9)


def taxonomy():
    """Every F040-nominal abstention of the held-out recovery runs, with the flags behind its class."""
    rows_out = []
    for name in ("H_abs", "H_rep"):
        for lv in LEVELS:
            for i, r in load(name, f"{lv}_r0").items():
                if not r["valid"] or r["conditions"]["nominal"]["action"] == F.SELECT:
                    continue
                dx, d = r["diagnostic_exact"], r["conditions"]
                done = {}
                for c in ("cond_fallback", "f039_fallback"):
                    o = outcome(r, c)
                    if o["attempted"]:
                        done[d[c]["candidate"]] = o["complete"]
                hard_first = [k for k, p in dx["first"].items() if _hard_lite(p)]
                f = {"exact_first_pass": bool(any(p["nominal_ok"] for p in dx["first"].values())), "exact_expanded_pass": bool(any(p["nominal_ok"] and p["supported"] for p in dx["expanded"].values())),
                     "exact_hard_safe_first": len(hard_first), "hard_safe_rejected_candidate_completes": bool(any(done.get(k) for k in hard_first)),
                     "every_first_candidate_violates_a_hard_requirement": not hard_first, "f039_fallback_complete": outcome(r, "f039_fallback")["complete"], "f039_fallback_monitor_stop": outcome(r, "f039_fallback")["stop"],
                     "rejected_by": dict(Counter(k for p in r["plans"]["1"].values() if p["local"]["feasible"] for k, ok in p["verdict"]["verdicts"].items() if not ok)),
                     "best_first_clearance_mm": max([(p["verdict"]["margins"]["clearance"] + 1) * B.CLEAR_MIN_M * 1000 for p in r["plans"]["1"].values() if p["local"]["feasible"] and p["verdict"]["verdicts"]["kinematic"]] or [None], key=lambda v: -1e9 if v is None else v)}
                reason = d["nominal"]["reason"]
                cls = 4 if reason in (R.STALE, F.INVALID) else 0 if f["exact_first_pass"] else 1 if f["exact_expanded_pass"] else 2 if f["hard_safe_rejected_candidate_completes"] else 3
                rows_out.append({"id": i, "set": name, "level": lv, "object": r["object"], "class": ABSTENTION_CLASSES[cls], "sigma_xy_m": r["estimates"]["1"]["sigma_xy"], "estimate_error_xy_m": r["estimates"]["1"]["error"]["xy_m"],
                                 "candidates_first": len(r["plans"]["1"]), "combined": d["combined"]["action"], "combined_complete": outcome(r, "combined")["complete"], **f})
    res = {"abstentions": len(rows_out), "by_class": {}, "by_set_level": {}, "rows": rows_out}
    for k in ABSTENTION_CLASSES:
        rs = [x for x in rows_out if x["class"] == k]
        res["by_class"][k] = {"n": len(rs), "objects": dict(Counter(x["object"] for x in rs)), "combined_complete": int(sum(x["combined_complete"] for x in rs)), "f039_fallback_complete": int(sum(x["f039_fallback_complete"] for x in rs)),
                              "f039_fallback_monitor_stops": int(sum(x["f039_fallback_monitor_stop"] for x in rs)), "also_hard_safe_rejected_candidate_completes": int(sum(x["hard_safe_rejected_candidate_completes"] for x in rs))}
    for name in ("H_abs", "H_rep"):
        for lv in LEVELS:
            res["by_set_level"][f"{name} {lv}"] = dict(Counter(x["class"][:1] for x in rows_out if x["set"] == name and x["level"] == lv))
    return res


def correlated():
    """Reobservation with errors correlated with the first observation's (0.5), against the independent run."""
    out = {}
    for name in ("H_abs", "H_rep"):
        a, b = load(name, "L2_r0"), load(name, "L2_r0_c50")
        res = {}
        for c in ("reobserve", "combined"):
            req = [i for i in a if a[i]["valid"] and a[i]["conditions"][c]["requests"] > 0]
            same = int(sum((a[i]["conditions"][c]["action"], a[i]["conditions"][c]["candidate"]) == (b[i]["conditions"][c]["action"], b[i]["conditions"][c]["candidate"]) for i in req))

            def done(rows, i):
                d = rows[i]["conditions"][c]
                if d["action"] != F.SELECT:
                    return False, False
                x = execution(rows[i], d["candidate"], d["n_obs"]) or execution(a[i], d["candidate"], d["n_obs"])     # an unchanged first-observation selection was executed in the independent run
                return bool(x["skill_a"]["stable_grasp"] and x["b"]["success"]), bool(x["skill_a"]["stop"] or x["b"]["stop"])
            res[c] = {"scenes_with_a_request": len(req), "same_outcome": same, "independent": {"complete": int(sum(done(a, i)[0] for i in req)), "monitor_stops": int(sum(done(a, i)[1] for i in req))},
                      "correlated": {"complete": int(sum(done(b, i)[0] for i in req)), "monitor_stops": int(sum(done(b, i)[1] for i in req))},
                      "fused_error_xy_m_median": {"independent": float(np.median([a[i]["estimates"][str(a[i]["conditions"][c]["n_obs"])]["error"]["xy_m"] for i in req] or [0])),
                                                  "correlated": float(np.median([b[i]["estimates"][str(b[i]["conditions"][c]["n_obs"])]["error"]["xy_m"] for i in req] or [0]))},
                      "reported_sigma_xy_m_after_3": F.LEVELS["L2"][0] / np.sqrt(3)}
        out[name] = res
    return out


def decision_tests():
    key = lambda d: (d["action"], d["candidate"], d["n_obs"], d["stage"], d["requests"])     # noqa: E731
    out = {"rerun": {}, "stale_first_observation": {}, "invalid_first_observation": {}}
    for name in ("H_abs", "H_rep"):
        for lv in LEVELS:
            a, b = load(name, f"{lv}_r0"), load(name, f"{lv}_r0_rerun")
            out["rerun"][f"{name} {lv}"] = {"scenes": len(a), "identical": int(sum(a[i]["valid"] == b[i]["valid"] and all(key(a[i]["conditions"][c]) == key(b[i]["conditions"][c]) for c in R.CONDITIONS) for i in a if a[i]["valid"]) + sum(not a[i]["valid"] for i in a))}
        for tag, slot, reason in (("stale", "stale_first_observation", R.STALE), ("invalid", "invalid_first_observation", F.INVALID)):
            rows = [r for r in load(name, f"L2_r0_{tag}").values() if r["valid"]]
            out[slot][name] = {"scenes": len(rows), "nominal_abstains_with_the_reason": int(sum(r["conditions"]["nominal"]["action"] == F.ABSTAIN and r["conditions"]["nominal"]["reason"] == reason for r in rows)),
                               "no_action_planned_on_it": int(sum(all(r["conditions"][c]["action"] == F.ABSTAIN for c in ("nominal", "expand", "cond_fallback", "f039_fallback")) for r in rows)),
                               "reobserve_requests_a_fresh_one": int(sum(r["conditions"]["reobserve"]["requests"] >= 1 and r["conditions"]["reobserve"]["n_obs"] >= 2 for r in rows)),
                               "combined_selects_after_reobserving": int(sum(r["conditions"]["combined"]["action"] == F.SELECT for r in rows))}
    return out


def symmetry():
    rows = [r for r in load("H_sym", "cam").values()]
    val = [r for r in rows if r["valid"]]
    out = {"scenes": len(rows), "valid": len(val), "by_object": dict(Counter(r["object"] for r in val)), "conditions": {}}

    def res(r, c):
        d = r["conditions"][c]
        if d["action"] != F.SELECT:
            return {"attempted": False, "complete": False, "stop": False, "frame_error": False}
        k = "single" if r["estimates_identical"] else d["estimate"]
        x = next(x for x in r["executions"] if x["id"] == d["candidate"] and x["estimate_key"] == k)
        return {"attempted": True, "complete": bool(x["skill_a"]["stable_grasp"] and x["b"]["success"]), "stop": bool(x["skill_a"]["stop"] or x["b"]["stop"]),
                "frame_error": bool(abs(r["estimates"][d["estimate"]]["error"]["yaw_rad"]) > np.pi / 4), "reason": x.get("b", {}).get("reason")}
    rs = {c: [res(r, c) for r in val] for c in ("single", "sym", "sym_reobs")}
    for c, v in rs.items():
        out["conditions"][c] = {"complete": _rate(sum(x["complete"] for x in v), len(v)), "attempted": int(sum(x["attempted"] for x in v)), "monitor_stops": int(sum(x["stop"] for x in v)), "frame_errors": int(sum(x["frame_error"] for x in v)),
                                "frame_errors_by_object": dict(Counter(r["object"] for r, x in zip(val, v) if x["frame_error"])), "complete_in_frame_error_scenes": int(sum(x["complete"] for x in v if x["frame_error"])),
                                "hard_violations": int(sum(r["conditions"][c]["action"] == F.SELECT and not r["conditions"][c]["hard"]["ok"] for r in val))}
    out["discordant_frame"] = {"single_wrong_sym_right": int(sum(a["frame_error"] and not b["frame_error"] for a, b in zip(rs["single"], rs["sym"]))), "sym_wrong_single_right": int(sum(b["frame_error"] and not a["frame_error"] for a, b in zip(rs["single"], rs["sym"])))}
    out["complete_sym_minus_single_points"] = paired([x["complete"] for x in rs["sym"]], [x["complete"] for x in rs["single"]])
    period = lambda r: 2 * np.pi / r["symmetry"]["order"]               # noqa: E731
    mod = [abs((r["estimates"]["single"]["error"]["yaw_rad"] + period(r) / 2) % period(r) - period(r) / 2) for r in val]
    out["pose_equivalence"] = {"xy_m_median": float(np.median([r["estimates"]["single"]["error"]["xy_m"] for r in val])), "xy_m_max": float(np.max([r["estimates"]["single"]["error"]["xy_m"] for r in val])),
                               "yaw_modulo_symmetry_rad_median": float(np.median(mod)), "yaw_modulo_symmetry_rad_max": float(np.max(mod)), "within_5_deg_modulo_symmetry": int(sum(m <= np.radians(5) for m in mod))}
    out["hypotheses"] = {str(o): {"scenes": int(sum(r["symmetry"]["order"] == o for r in val)), "same_physical_grasp_set": int(sum(r["symmetry"]["grasps"]["same_set"] for r in val if r["symmetry"]["order"] == o)),
                                  "resolved_by_task": int(sum(r["symmetry"]["resolution"]["outcome"] == "resolved" for r in val if r["symmetry"]["order"] == o))} for o in sorted({r["symmetry"]["order"] for r in val})}
    out["without_the_turn_limit"] = {"ambiguous": int(sum(r["symmetry"]["resolution_noprior"]["outcome"] == "ambiguous" for r in val)), "sym_abstains": int(sum(r["conditions"]["sym_noprior"]["action"] == F.ABSTAIN for r in val)),
                                     "sym_reobs_abstains": int(sum(r["conditions"]["sym_reobs_noprior"]["action"] == F.ABSTAIN for r in val)), "reobservation_requests": int(sum(r["conditions"]["sym_reobs_noprior"]["requests"] for r in val)),
                                     "reobservations_identical": int(sum(bool(r["conditions"]["sym_reobs_noprior"].get("reobservations_identical")) for r in val))}
    return out


def handoff():
    """F040's verifier on the candidates the adoptable conditions (and nominal) selected in the held-out and regression runs."""
    seen, ex, lost = set(), [], Counter()
    for name, lvs in (("H_abs", LEVELS), ("H_rep", LEVELS), ("E_joint", ["L0"]), ("E_ord", ["L0"]), ("CF", ["L0"])):
        for lv in lvs:
            for i, r in load(name, f"{lv}_r0").items():
                for c in ["nominal"] + R.ADOPTABLE:
                    d = r["conditions"][c] if r["valid"] else {"action": None}
                    key = (name, lv, i, d.get("candidate"), d.get("n_obs"))
                    if d["action"] == F.SELECT and key not in seen:
                        seen.add(key)
                        ex.append(execution(r, d["candidate"], d["n_obs"]))
                if r["valid"]:
                    o = outcome(r, "combined")
                    if o["attempted"] and o["exec"]["skill_a"]["stable_grasp"] and o["exec"]["handoff"]["verify"]["nominal"]["action"] == F.STOP:
                        lost["completions_lost_to_false_stops" if o["complete"] else "monitor_stops_prevented" if o["stop"] else "other_failures_stopped"] += 1
    return {**_handoff_diagnosis(ex), "combined_condition_effect": dict(lost)}


def regression():
    out = {}
    for name in ("E_joint", "E_ord"):
        rows, old = load(name, "L0_r0"), S40.load(name, "L0_r0")
        ids = [t["id"] for t in _tasks(name)]
        assert len(rows) == len(ids), (name, len(rows))
        new = {c: [outcome(rows[i], c) for i in ids] for c in ("nominal", "combined")}
        ref = [S40.outcome(old[i], "nominal") for i in ids]
        out[name] = {"scenes": len(ids), "f040_nominal_complete": int(sum(o["complete"] for o in ref)), "nominal_complete": int(sum(o["complete"] for o in new["nominal"])), "combined_complete": int(sum(o["complete"] for o in new["combined"])),
                     "combined_monitor_stops": int(sum(o["stop"] for o in new["combined"])), "combined_abstained": int(sum(o["abstain"] for o in new["combined"])),
                     "same_selection_as_f040": int(sum(rows[i]["conditions"]["nominal"]["candidate"] == old[i]["decisions"]["nominal"]["candidate"] for i in ids)),
                     "same_outcome_as_f040": int(sum(a["complete"] == b["complete"] for a, b in zip(new["nominal"], ref))), "combined_differs_from_nominal": int(sum(rows[i]["conditions"]["combined"]["candidate"] != rows[i]["conditions"]["nominal"]["candidate"] for i in ids))}
    pairs = json.loads((ROOT / "docs/v2_f039/manifests.json").read_text())["counterfactual"]["pairs"]
    labels = {t["id"]: t["scripted"] for t in _tasks("CF")}
    rows = load("CF", "L0_r0")
    assert len(rows) == len(labels), len(rows)
    cf = {}
    for typ, ps in pairs.items():
        cf[typ] = {"pairs": len(ps)}
        for c in ("nominal", "combined"):
            ok, abst, expd = [], 0, 0
            for p in ps:
                a, b = rows[p["base"]], rows[p["changed"]]
                da, db = a["conditions"][c], b["conditions"][c]
                if da["action"] != F.SELECT or db["action"] != F.SELECT:
                    abst += 1
                    ok.append(False)
                    continue
                expd += bool(da.get("selected_expanded") or db.get("selected_expanded"))
                if typ == "should_change":
                    good = labels[p["changed"]].get(db["candidate"])
                    good = outcome(b, c)["complete"] if good is None else good       # an expanded candidate has no scripted label: its execution
                    ok.append(bool(da["candidate"] == p["default"] and db["candidate"] != p["default"] and good))
                else:
                    ok.append(bool(da["candidate"] == p["default"] and db["candidate"] == p["default"]))
            cf[typ][c] = {"appropriate": _rate(sum(ok), len(ok)), "pairs_with_an_abstention": abst, "pairs_with_an_expanded_selection": expd}
    out["counterfactual"] = cf
    rows = load("H_abs", "L0_r0")
    none = [r for r in rows.values() if r["valid"] and not any(R.hard_check(p, _Est(r), r["estimates"]["1"]["stamp"])["ok"] for p in list(r["plans"]["1"].values()) + [p for k, p in r["expanded_plans"].get("1", {}).items() if r["candidates"][k]["supported"]])]
    out["no_hard_safe_candidate_at_exact_state"] = {"scenes": len(none), "combined_abstains": int(sum(r["conditions"]["combined"]["action"] == F.ABSTAIN for r in none)), "cond_fallback_abstains": int(sum(r["conditions"]["cond_fallback"]["action"] == F.ABSTAIN for r in none)),
                                                    "f039_fallback_executes": int(sum(r["conditions"]["f039_fallback"]["action"] == F.SELECT for r in none)), "f039_fallback_monitor_stops": int(sum(outcome(r, "f039_fallback")["stop"] for r in none))}
    return out


class _Est:
    """The recorded estimate of a row, as far as hard_check reads it."""
    def __init__(self, r):
        e = r["estimates"]["1"]
        self.valid, self.stamp = e["valid"], e["stamp"]


def summary():
    rec, tax, sym, hand, reg, tests = recovery(), taxonomy(), symmetry(), handoff(), regression(), decision_tests()
    G = GATES
    viol, max_obs, max_exp = 0, 0, 0
    for f in sorted((TRACES / "runs").glob("*.jsonl")):
        for l in f.read_text().splitlines():
            r = json.loads(l)
            for c, d in (r.get("conditions") or {}).items():
                if c in R.ADOPTABLE + ["cond_fallback", "sym", "sym_reobs", "single"] and d["action"] == F.SELECT:
                    viol += not d["hard"]["ok"]
                max_obs = max(max_obs, d.get("n_obs", 1))
                max_exp = max(max_exp, (d.get("expanded") or {}).get("generated", 0))
    rerun_ok = all(v["identical"] == v["scenes"] for v in tests["rerun"].values())
    ga = {"hard_violations": int(viol), "max_observations": int(max_obs), "max_expanded_candidates": int(max_exp), "rerun_identical": bool(rerun_ok), "f039_fallback_hard_violations_reference": int(sum(rec[n]["pooled"]["f039_fallback"]["hard_violations"] for n in rec)),
          "pass": bool(viol == 0 and max_obs <= R.MAX_OBSERVATIONS and max_exp <= R.MAX_EXPANDED and rerun_ok)}
    gb = {}
    for c in R.ADOPTABLE:
        rp, ab = rec["H_rep"]["pooled"][c], rec["H_abs"]["pooled"][c]["among_nominal_abstentions"]
        succ, stops = (ab["complete"] / ab["n"], ab["monitor_stops"] / ab["n"]) if ab["n"] else (0.0, 0.0)
        gb[c] = {"H_rep_complete_minus_nominal_points": rp["complete_minus_nominal_points"], "H_rep_monitor_stops_minus_nominal_points": rp["monitor_stops_minus_nominal_points"], "H_abs_recovery_success": succ, "H_abs_monitor_stops_among_abstentions": stops,
                 "pass": bool(rp["complete_minus_nominal_points"]["ci95"][0] > 0 and rp["monitor_stops_minus_nominal_points"]["estimate"] <= G["B_max_monitor_stop_increase_points"] and succ >= G["B_min_recovery_success"]
                              and stops <= G["B_max_monitor_stops_among_recovered"])}
    dis = sym["discordant_frame"]
    gc = {"frame_errors": {c: sym["conditions"][c]["frame_errors"] for c in sym["conditions"]}, "discordant": dis, "complete": {c: sym["conditions"][c]["complete"]["k"] for c in sym["conditions"]},
          "pass": bool(sym["conditions"]["sym"]["frame_errors"] < sym["conditions"]["single"]["frame_errors"] and dis["sym_wrong_single_right"] == 0 and dis["single_wrong_sym_right"] >= G["C_min_discordant"]
                       and sym["conditions"]["sym"]["complete"]["k"] >= sym["conditions"]["single"]["complete"]["k"])}
    frac = hand["missed_skill_b_execution_fraction"]
    gd = {"verifier_variant_evaluated": None, "improvement_demonstrated": False, "missed": hand["missed"], "missed_skill_b_execution_fraction": frac, "diagnosis_replicated": None if frac is None else bool(frac >= G["D_min_missed_class6"]),
          "pass": False, "note": "no verifier variant was supported by development evidence, so no improvement is claimed; `diagnosis_replicated` is the frozen held-out test of the diagnosis"}
    cf, none = reg["counterfactual"], reg["no_hard_safe_candidate_at_exact_state"]
    drop = sum(reg[n]["f040_nominal_complete"] - reg[n]["combined_complete"] for n in ("E_joint", "E_ord"))
    ge = {"joint_and_ordinary_drop_scene_runs": int(drop), "should_change": cf["should_change"]["combined"]["appropriate"]["rate"], "should_remain": cf["should_remain"]["combined"]["appropriate"]["rate"], "correct_abstention": [none["combined_abstains"], none["scenes"]],
          "pass": bool(drop <= G["E_max_regression_scene_runs"] and cf["should_change"]["combined"]["appropriate"]["rate"] >= G["E_should_change"] and cf["should_remain"]["combined"]["appropriate"]["rate"] >= G["E_should_remain"]
                       and none["combined_abstains"] == none["scenes"])}
    out = {"feature": "V2-F041", "model": MODEL, "gates": G, "recovery": rec, "abstention_taxonomy": tax, "correlated_reobservation": correlated(), "decision_tests": tests, "symmetry": sym, "handoff_selected": hand, "regression": reg,
           "gate_results": {"A_recovery_correctness": ga, "B_recovery_benefit": {"conditions": gb, "pass": bool(any(v["pass"] for v in gb.values())), "passing": [c for c, v in gb.items() if v["pass"]]}, "C_symmetry": gc, "D_handoff_verification": gd,
                            "E_regression": ge}}
    (DOCS / "summary.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps(out["gate_results"], indent=1, default=float))
    return out


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    fn = {"dev": development, "tasks": tasks, "freeze": freeze, "summary": summary}.get(cmd)
    if fn is None:
        sys.exit(__doc__)
    fn()
