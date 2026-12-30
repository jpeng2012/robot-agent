#!/usr/bin/env python3
"""F040 study side: frozen protocol, task lists, development measurements and the summary of the estimated-state runs.

  python v2_f040_study.py dev        development measurements (no policy): leak check and camera error -> docs/v2_f040/development.json
  python v2_f040_study.py tasks      F039's held-out task lists copied for F040, with the box-object subset for the camera runs
  python v2_f040_study.py freeze     write docs/v2_f040/protocol.json (refuses to overwrite)
  python v2_f040_study.py summary    gates and tables -> docs/v2_f040/summary.json"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import v2_f028_skill as K  # noqa: E402
import v2_f035_skill as K35  # noqa: E402
import v2_f039_bench as B  # noqa: E402
import v2_f039_study as S39  # noqa: E402
import v2_f040_bench as F  # noqa: E402

DOCS, TRACES = ROOT / "docs" / "v2_f040", ROOT / "traces" / "v2" / "f040"
MODEL = S39.MODEL
SETS = ["E_joint", "E_clear", "E_ord"]
REALIZATIONS = [0, 1]
BOX_OBJECTS = ["cube", "bar", "slab", "post", "brick"]                    # objects whose yaw the camera estimator can observe (up to symmetry)
DEV_OBJECTS = ["cube", "bar", "slab", "post", "can", "puck", "tube", "bar_heavy"]
CAMERA_SIGMA_FLOOR = (0.0005, np.radians(0.5))
GATES = {"A": "leak check: every decision of the estimate path identical when the true object is moved under a fixed estimate, in every scene; the privileged path changes in every scene (negative control)",
         "B_envelope_max_drop_points": 10.0,
         "B": "quantification: nominal minus privileged completion per level and set (paired over scenes); the envelope is the highest level up to which the drop is at most 10 points on every set",
         "C_levels": ["L2", "L3"], "C_max_completion_drop_points": 5.0, "C_min_ordinary_coverage_L1": 0.90, "C_max_planning_s": 10.0,
         "C": "an uncertainty-aware strategy (conservative, sampled, sampled_reobs) improves on nominal at L2 or L3, pooled over the three sets and paired over scene-realizations: completion higher (95% interval above 0), "
              "or monitor-stop rate lower (interval below 0) with completion at most 5 points lower; and it attempts at least 90% of the ordinary scenes at L1 and plans in at most 10 s per scene on average",
         "D_min_failure_recall": 0.30, "D_max_false_stop": 0.10,
         "D": "handoff verification, over every executed stable handoff at L1-L3: STOP on at least 30% of the placements that then fail, and on at most 10% of those that succeed (either verifier)",
         "E_level": "L1", "E_should_change": 0.80, "E_should_remain": 0.90,
         "E": "counterfactual pairs at L1 with the noise realization held fixed within a pair: the nominal or the sampled strategy responds appropriately in at least 80% of should-change and 90% of should-remain pairs "
              "(an abstention under either goal counts as not appropriate)"}
RUNS = {"main": {"sets": SETS, "levels": list(F.LEVELS), "realizations": REALIZATIONS, "flags": "stale on every run; every locally feasible candidate executed at L2 realization 0"},
        "counterfactual": {"sets": ["CF"], "levels": list(F.LEVELS), "realizations": [0]},
        "calibration": {"sets": SETS, "levels": ["L2"], "realizations": [0], "reported_sigma_over_true": [0.5, 2.0]},
        "camera": {"sets": [s + "_box" for s in SETS], "realizations": [0], "objects": BOX_OBJECTS}}


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _rate(k, n):
    return S39._rate(k, n)


def _jsonl(pattern):
    return [json.loads(l) for f in sorted(TRACES.glob(pattern)) for l in f.read_text().splitlines()]


# ------------------------------------------------------------------------------------------------------------ development
def development():
    """Leak check (Gate A) and camera estimator error, development seeds, no policy. The camera's reported sigma is
    the per-axis RMS error measured here."""
    leaks = [json.loads(f.read_text()) for f in sorted((TRACES / "leak").glob("*.json"))]
    cam = [r for r in _jsonl("camera/dev_*.jsonl") if r["valid"]]
    ok = [r for r in cam if r["estimate_valid"]]
    ex, ey = np.array([r["error"]["dx_m"] for r in ok]), np.array([r["error"]["dy_m"] for r in ok])
    yaw = np.array([r["error"]["yaw_mod_symmetry_rad"] for r in ok if r["error"]["yaw_mod_symmetry_rad"] is not None])
    sig = (max(float(np.sqrt((ex ** 2 + ey ** 2).mean() / 2)), CAMERA_SIGMA_FLOOR[0]), max(float(np.sqrt((yaw ** 2).mean())), CAMERA_SIGMA_FLOOR[1]))
    by = {}
    for o in DEV_OBJECTS:
        rs = [r for r in ok if r["object"] == o]
        xy = np.array([r["error"]["xy_m"] for r in rs])
        yw = np.array([abs(r["error"]["yaw_mod_symmetry_rad"]) for r in rs if r["error"]["yaw_mod_symmetry_rad"] is not None])
        by[o] = {"scenes": len(rs), "xy_m_median": float(np.median(xy)), "xy_m_p95": float(np.percentile(xy, 95)), "xy_m_max": float(xy.max()),
                 "yaw_rad_median": float(np.median(yw)) if len(yw) else None, "yaw_rad_max": float(yw.max()) if len(yw) else None}
    out = {"feature": "V2-F040", "seeds": "development (280000-283999); no policy",
           "gate_A_leak": {"configurations": len(leaks), "scenes": int(sum(x["scenes"] for x in leaks)), "identical": int(sum(x["identical"] for x in leaks)), "control_changed": int(sum(x["control_changed"] for x in leaks)),
                           "pass": bool(leaks and all(x["scenes"] > 0 and x["identical"] == x["scenes"] == x["control_changed"] for x in leaks)), "by_configuration": [{k: x[k] for k in ("object", "obstacle", "scenes", "identical", "control_changed")} for x in leaks]},
           "camera": {"scenes": len(cam), "valid_estimates": len(ok), "by_object": by, "reported_sigma": {"xy_m": sig[0], "yaw_rad": sig[1]},
                      "note": "ground-truth segmentation; yaw error modulo the footprint symmetry; cylinders have no observable yaw"},
           "policy_smoke_test": "4 development scenes at L2 (dev seeds 280001; cube, can, post, puck with the obstacle) were run with the frozen policy to exercise the code before the freeze; nothing was tuned on them"}
    DOCS.mkdir(parents=True, exist_ok=True)
    (DOCS / "development.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("gate_A_leak",)}, indent=1)[:1500])
    print(json.dumps(out["camera"], indent=1))


def tasks():
    """F039's frozen held-out task lists, unchanged, and their box-object subsets."""
    src, dst, out = S39.TRACES / "tasks", TRACES / "tasks", {}
    dst.mkdir(parents=True, exist_ok=True)
    for name in SETS + ["CF"]:
        ts = json.loads((src / f"{name}.json").read_text())
        (dst / f"{name}.json").write_text(json.dumps(ts, indent=1) + "\n")
        out[name] = {"tasks": len(ts), "f039_sha256": _sha(src / f"{name}.json")}
        if name != "CF":
            box = [t for t in ts if t["object"] in BOX_OBJECTS]
            (dst / f"{name}_box.json").write_text(json.dumps(box, indent=1) + "\n")
            out[name + "_box"] = {"tasks": len(box)}
    DOCS.mkdir(parents=True, exist_ok=True)
    (DOCS / "tasks.json").write_text(json.dumps(out, indent=1) + "\n")
    print(out)


# ------------------------------------------------------------------------------------------------------------ protocol
def protocol():
    dev = json.loads((DOCS / "development.json").read_text())
    return {"feature": "V2-F040", "question": "can frozen goal-conditioned skills remain composable when intermediate goals and transition feasibility are inferred from uncertain object-state estimates instead of privileged simulator pose",
            "baseline": {"commit": "307412a (V2-F039)", "execution_checkpoint": {"name": MODEL, "path": S39.MODEL_PATH, "sha256": json.loads((ROOT / "docs/v2_f038/manifest.json").read_text())["joint_models_sha256"][MODEL]},
                         "unchanged": "policy, goal encoding, skill interfaces, instructions, monitors, step budgets, completion criteria; F039's objects, candidates, local check, evaluator and its constants",
                         "reference_condition": "F039's privileged-state transition rule: its recorded runs on the same scenes (traces/v2/f039/runs, trials 0 and 1 = the action-sampling seeds of realizations 0 and 1)"},
            "perception_boundary": {"estimate": F.StateEstimate.__doc__, "fields": list(F.StateEstimate.__dataclass_fields__),
                                    "estimated_path": "Skill A goal, predicted handoff state, local check, F039 evaluator, uncertainty evaluation, selection outcome, Skill B request, handoff verification",
                                    "privileged_only_in": ["the sensor proxy (true pose + noise; its output is the estimate)", "the harness: monitors, stable-grasp predicate, success checks, scripted oracle (unchanged from F028-F039)",
                                                           "diagnostics written for offline scoring"],
                                    "known_without_estimation": ["table height", "obstacle pose and size", "object identity and dimensions", "the robot's joints and fingers", "pad contact",
                                                                 "the task goal: destination position and absolute goal yaw", "the object is upright (no roll or pitch is estimated)"]},
            "uncertainty_proxy": {"model": "T_hat = T (+) eps; eps: independent truncated Gaussian on x, y and yaw (truncated at TRUNC sigma); on the table the height comes from known geometry; off the table the height has Z_SIGMA_FACTOR x sigma",
                                  "levels": {k: {"sigma_xy_m": v[0], "sigma_yaw_rad": v[1]} for k, v in F.LEVELS.items()}, "trunc": F.TRUNC, "z_sigma_factor": F.Z_SIGMA_FACTOR,
                                  "level_rationale": "from the task geometry, before any run: pad half-width 8 mm, Skill A goal tolerance 10 mm / 10 deg, obstacle gap 15 mm, destination radius 20 mm, placement yaw tolerance 15 deg. "
                                                     "L1 is small against all of them; at L2 the 2-sigma error equals the pad half-width and the goal tolerance; at L3 it equals the destination radius and exceeds the obstacle gap",
                                  "pairing": "unit errors are drawn per (scene seed, realization, observation index) and scaled by the level: identical for every strategy, a scaled copy across levels, identical for both goals of a counterfactual pair",
                                  "observation_indices": F.OBS, "reported_uncertainty": "the true sigma (calibrated), except in the calibration runs"},
            "camera_estimator": {"definition": "depth images of the birdview, agentview and sideview cameras (480 x 480), object pixels from the simulator's segmentation rendering (privileged annotation), top-face points fitted with the known footprint",
                                 "fit": F.fit_top.__doc__, "yaw_branch": F.nearest_branch.__doc__, "constants": {"top_band_m": F.TOP_BAND_M, "min_points": F.CAMERA_MIN_POINTS},
                                 "reported_sigma": dev["camera"]["reported_sigma"], "sigma_source": "per-axis RMS error on development scenes (docs/v2_f040/development.json)",
                                 "closed_loop_scope": "box objects only (the frozen success check scores a cylinder's unobservable yaw); at the handoff the held object is hidden by the hand, so the reset estimate with the grasp constraint is used",
                                 "deferred": "learned or estimated segmentation; cylinders in closed loop; in-hand pose estimation from images"},
            "strategies": {"names": F.STRATEGIES, "decide": F.decide.__doc__, "plausible_pose": "see v2_f040_worker.SimP.plan", "grasp_tolerance": F.grasp_ok.__doc__,
                           "constants": {"n_samples": F.N_SAMPLES, "tau": F.TAU, "max_observations": F.MAX_OBSERVATIONS, "finger_clear_m": F.FINGER_CLEAR_M, "cyl_along_fraction": F.CYL_ALONG_FRACTION, "finger_open_m": K.FINGER_OPEN_M,
                                         "destination_radius_m": K35.REGION_RADIUS_M, "place_yaw_tol_rad": K35.PLACE_YAW_TOL_RAD, "clearance_min_m": B.CLEAR_MIN_M},
                           "outcomes": [F.SELECT, F.ABSTAIN, F.REOBSERVE], "abstain_reasons": [F.NO_NOMINAL, F.NO_ROBUST, F.INVALID],
                           "no_fallback": "an empty accepted set is never executed; F039's 'none accepted; best score' fallback exists only in the privileged reference rows",
                           "reobservation": "a further independent observation fused by inverse variance; requested only when a candidate passes nominally but none passes under the uncertainty, at most MAX_OBSERVATIONS in total",
                           "not_calibrated": "the sampled fraction is a geometric feasibility fraction under the stated error model, not a probability of execution success"},
            "handoff": {"estimate": "a fresh observation (same level, independent error) fused with the estimate Skill A was planned on, then corrected by the grasp constraint", "grasp_constraint": F.grasp_constrain.__doc__,
                        "verify": F.verify.__doc__, "verifiers": ["nominal", "sampled"], "finger_width_tol_m": F.FINGER_WIDTH_TOL_M,
                        "scoring": "Skill B is executed whatever the verifier says; the decision is scored against that execution",
                        "ablation": "from the same handoff state (restored by replay): Skill B on a request made from the reset estimate alone (no handoff observation, no grasp constraint), for the nominal strategy's selection"},
            "runs": RUNS, "scenes": "F039's frozen held-out task lists (docs/v2_f039/manifests.json): E_joint 21, E_clear 40, E_ord 40 scenes, 77 counterfactual tasks (21 should-change and 20 should-remain pairs)",
            "seeds": {"development": "280000-283999 (leak check, camera sigma, code smoke test)", "evaluation": "F039's evaluation and counterfactual seeds; no F040 constant was set on them",
                      "disclosure": "F039's results on these scenes are known; F040's constants come from task geometry and development seeds only"},
            "metrics": {"primary": ["complete task (stable grasp and placement success; an abstention is not complete)", "monitor stops per scene-run", "candidate false acceptance and false rejection (L2 realization 0, every locally feasible candidate executed)",
                                    "coverage: scenes attempted", "abstentions and reobservation requests"],
                        "secondary": ["pose and goal error", "Skill A stable grasp", "Skill B from verified handoffs", "planning time", "steps"],
                        "offline_sensitivity": "at L2 realization 0, from the stored plans and the executed candidates (no further rollouts): tau 0.6 and 0.9, yaw-family candidates only, clearance margin 8 mm (nominal)",
                        "failure_classes": CLASSES},
            "gates": GATES, "analysis": "counts with Wilson 95% intervals; paired differences with paired bootstrap intervals over scenes (realizations averaged within a scene); anything outside the gates is exploratory"}


CLASSES = ["0 abstained: no candidate feasible under the nominal estimate", "1 abstained: no candidate passes under the stated uncertainty", "2 Skill A: no stable grasp, goal displaced by the estimate (>= 5 mm or 5 deg)",
           "3 Skill A: no stable grasp, goal accurate (atomic)", "4 transition selection: the handoff state does not allow the placement (scripted placement fails too)",
           "5 perception at the handoff: placement off target with the request displaced by the estimate (>= 10 mm or 7.5 deg)", "6 Skill B execution failure", "7 harness: invalid or not restorable"]


def freeze():
    f = DOCS / "protocol.json"
    assert not f.exists(), "the protocol is frozen"
    f.write_text(json.dumps(protocol(), indent=1, default=float) + "\n")
    print("frozen", f, _sha(f))


# ------------------------------------------------------------------------------------------------------------ summary
def load(name, tag):
    """{task id: row} of one run (tasks x level x realization [x variant])."""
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


def _displaced(e, pos, rot):
    return bool(e is not None and (e.get("xy_m", e.get("pos_m", 0.0)) >= pos or abs(e.get("yaw_rad", e.get("rot_rad", 0.0))) >= rot))


def classify(x):
    """Failure class of one execution (None: complete)."""
    if not x["valid"] or x.get("oracle_restore_identical") is False:
        return CLASSES[7]
    if not x["skill_a"]["stable_grasp"]:
        return CLASSES[2] if _displaced(x["goal_error"], 0.005, np.radians(5.0)) else CLASSES[3]
    if x["b"]["success"]:
        return None
    if not x.get("oracle", {}).get("success"):
        return CLASSES[4]
    off = (x["b"].get("final_xy_err_m") or 0.0) > K35.REGION_RADIUS_M or (x["b"].get("final_yaw_err_rad") or 0.0) > K35.PLACE_YAW_TOL_RAD
    return CLASSES[5] if off and _displaced(x["handoff_truth"]["used_error"], 0.010, np.radians(7.5)) else CLASSES[6]


def outcome(r, strategy, verifier=None):
    """What one strategy did in one scene-run. verifier: None (Skill B always runs) or "nominal" / "sampled" (a STOP at
    the handoff ends the episode there)."""
    if not r["valid"]:
        return {"attempted": False, "complete": False, "stop": False, "cls": CLASSES[7], "requests": 0, "steps": 0, "candidate": None}
    d = r["decisions"][strategy]
    if d["action"] != F.SELECT:
        return {"attempted": False, "complete": False, "stop": False, "cls": CLASSES[0] if d["reason"] != F.NO_ROBUST else CLASSES[1], "requests": d["requests"], "steps": 0, "candidate": None}
    x = execution(r, d["candidate"], d["n_obs"])
    assert x is not None, (r["id"], strategy)
    a, b = x["skill_a"], x.get("b")
    halted = bool(verifier and a["stable_grasp"] and x["handoff"]["verify"][verifier]["action"] == F.STOP)
    done = bool(a["stable_grasp"] and b["success"] and not halted)
    return {"attempted": True, "complete": done, "stop": bool(a["stop"] or (b and b["stop"] and not halted)), "cls": "handoff verification stop" if halted else classify(x), "requests": d["requests"],
            "steps": a["steps"] + (b["steps"] if b and not halted else 0), "candidate": d["candidate"], "halted": halted, "exec": x}


def reference(name):
    """F039's privileged transition rule on the same scenes: per realization (= F039 trial), per task id."""
    _, rows = S39._load(name)
    out = {}
    for real in REALIZATIONS:
        out[real] = {}
        for i, r in rows[real].items():
            x = r["by_id"][r["selection"]["transition"]["candidate"]]
            out[real][i] = {"attempted": True, "complete": S39.complete(x), "stop": bool(x["skill_a"]["stop"] or x.get("b", {}).get("stop")), "fallback": r["selection"]["transition"]["reason"].startswith("none accepted"),
                            "candidate": r["selection"]["transition"]["candidate"]}
    return out


def _scene_mean(vals):
    """vals[realization][i] -> per-scene mean over realizations."""
    return np.mean(np.asarray(vals, float), axis=0)


def summarize_main():
    out, per = {}, {}                                                   # per[(level, set, strategy)] = {"complete": [r][scene], "stop": ...}
    for name in SETS:
        ts, ref = _tasks(name), reference(name)
        per[("ref", name)] = {k: [[float(ref[r][t["id"]][k]) for t in ts] for r in REALIZATIONS] for k in ("complete", "stop")}
        out[name] = {"scenes": len(ts), "privileged": {"complete": _rate(int(np.sum(per[("ref", name)]["complete"])), len(ts) * len(REALIZATIONS)), "monitor_stops": int(np.sum(per[("ref", name)]["stop"])),
                                                       "fallback_selections": int(sum(ref[r][t["id"]]["fallback"] for r in REALIZATIONS for t in ts)),
                                                       "fallback_complete": int(sum(ref[r][t["id"]]["fallback"] and ref[r][t["id"]]["complete"] for r in REALIZATIONS for t in ts))}, "levels": {}}
        for lv in F.LEVELS:
            rows = [load(name, f"{lv}_r{r}") for r in REALIZATIONS]
            assert all(len(x) == len(ts) for x in rows), (name, lv, [len(x) for x in rows])
            res = {}
            for s in F.STRATEGIES:
                o = [[outcome(rows[r][t["id"]], s) for t in ts] for r in REALIZATIONS]
                flat = [x for y in o for x in y]
                per[(lv, name, s)] = {k: [[float(x[k]) for x in y] for y in o] for k in ("complete", "stop", "attempted")}
                cls = {}
                for x in flat:
                    if x["cls"]:
                        cls[x["cls"]] = cls.get(x["cls"], 0) + 1
                att = [x for x in flat if x["attempted"]]
                res[s] = {"complete": _rate(sum(x["complete"] for x in flat), len(flat)), "attempted": _rate(len(att), len(flat)), "complete_of_attempted": _rate(sum(x["complete"] for x in att), len(att)),
                          "monitor_stops": int(sum(x["stop"] for x in flat)), "reobservation_requests": int(sum(x["requests"] for x in flat)), "scene_runs_with_a_request": int(sum(x["requests"] > 0 for x in flat)),
                          "failure_classes": cls, "steps_mean_attempted": float(np.mean([x["steps"] for x in att])) if att else None,
                          "nominal_minus_privileged_points" if s == "nominal" else "minus_nominal_points":
                              S39.paired(_scene_mean(per[(lv, name, s)]["complete"]), _scene_mean(per[("ref", name)]["complete"] if s == "nominal" else per[(lv, name, "nominal")]["complete"]))}
                for v in ("nominal", "sampled"):
                    ov = [outcome(rows[r][t["id"]], s, v) for r in REALIZATIONS for t in ts]
                    res[s][f"with_{v}_verifier"] = {"complete": int(sum(x["complete"] for x in ov)), "monitor_stops": int(sum(x["stop"] for x in ov)), "handoff_stops": int(sum(x.get("halted", False) for x in ov))}
            plan = [x["planning_s"] for r in REALIZATIONS for x in rows[r].values() if x["valid"]]
            err = [x["estimates"]["1"]["error"] for r in REALIZATIONS for x in rows[r].values() if x["valid"]]
            res["planning_s_first_observation_mean"] = float(np.mean([p["1"] for p in plan]))
            res["planning_s_total_mean"] = float(np.mean([sum(p.values()) for p in plan]))
            res["estimate_error"] = {"xy_m_median": float(np.median([e["xy_m"] for e in err])), "xy_m_max": float(np.max([e["xy_m"] for e in err])), "yaw_rad_median": float(np.median(np.abs([e["yaw_rad"] for e in err])))}
            out[name]["levels"][lv] = res
    pooled = {}
    cat = lambda key, k: np.concatenate([_scene_mean(per[key(n)][k]) for n in SETS])   # noqa: E731
    for lv in F.LEVELS:
        pooled[lv] = {"nominal_minus_privileged_points": S39.paired(cat(lambda n: (lv, n, "nominal"), "complete"), cat(lambda n: ("ref", n), "complete"))}
        for s in F.STRATEGIES:
            c, st, at = (cat(lambda n: (lv, n, s), k) for k in ("complete", "stop", "attempted"))
            pooled[lv][s] = {"complete_rate": float(c.mean()), "monitor_stop_rate": float(st.mean()), "attempted_rate": float(at.mean()),
                             "complete_minus_nominal_points": S39.paired(c, cat(lambda n: (lv, n, "nominal"), "complete")), "monitor_stops_minus_nominal_points": S39.paired(st, cat(lambda n: (lv, n, "nominal"), "stop"))}
    return out, pooled


def candidate_level():
    """L2, realization 0: every candidate locally feasible on the estimate was executed. Each strategy's acceptance of a
    candidate against what the frozen policy then did with it, and against F039's scripted label for the true pose."""
    out = {}
    for name in SETS:
        ts, rows = _tasks(name), load(name, "L2_r0")
        pairs = {k: [] for k in ("nominal", "conservative", "sampled")}
        lab = {k: [] for k in pairs}
        for t in ts:
            r = rows[t["id"]]
            if not r["valid"]:
                continue
            for x in r["executions"]:
                if x["n_obs"] != 1:
                    continue
                p = r["plans"]["1"][x["id"]]
                acc = {"nominal": p["nominal_ok"], "conservative": bool(p["nominal_ok"] and p["region_ok"]), "sampled": bool(p["nominal_ok"] and p["p"] >= F.TAU - 1e-9)}
                done = bool(x["skill_a"]["stable_grasp"] and x["b"]["success"])
                for k in pairs:
                    pairs[k].append((acc[k], done))
                    if x["id"] in t["scripted"]:
                        lab[k].append((acc[k], bool(t["scripted"][x["id"]])))
        out[name] = {"candidates": len(pairs["nominal"]), "completed": int(sum(y for _, y in pairs["nominal"])), "vs_execution": {k: S39.confusion(v) for k, v in pairs.items()}, "vs_scripted_label_true_pose": {k: S39.confusion(v) for k, v in lab.items()}}
    tot = {k: S39.confusion([(True, True)] * sum(out[n]["vs_execution"][k]["accepted_success"] for n in SETS) + [(True, False)] * sum(out[n]["vs_execution"][k]["accepted_failure"] for n in SETS)
                            + [(False, True)] * sum(out[n]["vs_execution"][k]["rejected_success"] for n in SETS) + [(False, False)] * sum(out[n]["vs_execution"][k]["rejected_failure"] for n in SETS)) for k in ("nominal", "conservative", "sampled")}
    out["pooled_vs_execution"] = tot
    return out


def sensitivity():
    """L2, realization 0, no further rollouts: the selection recomputed from the stored plans under one changed
    setting, scored with the executed candidates (every locally feasible one was executed)."""
    variants = {"baseline": {}, "tau_0.6": {"tau": 0.6}, "tau_0.9": {"tau": 0.9}, "yaw_family_only": {"yaw_only": True}, "clearance_margin_8mm": {"clear": 1.0}}
    out = {}
    for vn, v in variants.items():
        res = {}
        for name in SETS:
            ts, rows = _tasks(name), load(name, "L2_r0")
            cnt = {s: {"complete": 0, "attempted": 0, "monitor_stops": 0, "not_executed": 0} for s in ("nominal", "sampled")}
            for t in ts:
                r = rows[t["id"]]
                if not r["valid"]:
                    continue
                pl = r["plans"]["1"]
                ids = [i for i in pl if not v.get("yaw_only") or _is_yaw(i, list(pl))]
                cands = [{"id": i} for i in ids]
                nom = {i: bool(pl[i]["nominal_ok"] and (pl[i]["verdict"]["margins"]["clearance"] >= v["clear"] if "clear" in v else True)) for i in ids}
                for s in cnt:
                    d = F.decide(s, cands, ids[0], nom, {i: pl[i]["verdict"]["score"] for i in ids}, {i: pl[i]["region_ok"] for i in ids}, {i: pl[i]["p"] for i in ids}, tau=v.get("tau", F.TAU))
                    if d["action"] != F.SELECT:
                        continue
                    x = execution(r, d["candidate"], 1)
                    cnt[s]["attempted"] += 1
                    if x is None:
                        cnt[s]["not_executed"] += 1
                        continue
                    cnt[s]["complete"] += bool(x["skill_a"]["stable_grasp"] and x["b"]["success"])
                    cnt[s]["monitor_stops"] += bool(x["skill_a"]["stop"] or x.get("b", {}).get("stop"))
            res[name] = {"scenes": len(ts), **cnt}
        out[vn] = res
    return out


def _is_yaw(i, ids):
    """Yaw-family candidates share the default's offset, height and tilt (identifier suffix)."""
    return i.split("_", 2)[2] == ids[0].split("_", 2)[2]


def handoff():
    """Gate D. Every executed stable handoff of the main runs: the verifier's decision against the Skill B execution
    that followed; the request errors of the alternative handoff estimates; the stale-request ablation."""
    out = {"by_level": {}}
    pool, pool_sel = {v: [] for v in ("nominal", "sampled")}, {v: [] for v in ("nominal", "sampled")}
    for lv in F.LEVELS:
        xs, st, sel = [], [], []
        for name in SETS:
            for r in REALIZATIONS:
                rows = load(name, f"{lv}_r{r}")
                for row in rows.values():
                    nom = row.get("decisions", {}).get("nominal", {})
                    for x in row.get("executions", []):
                        if x["skill_a"]["stable_grasp"] and "b" in x:
                            xs.append(x)
                            sel.append(any(d["action"] == F.SELECT and d["candidate"] == x["id"] and d["n_obs"] == x["n_obs"] for d in row["decisions"].values()))
                            if "stale" in x and "b" in x["stale"] and x["id"] == nom.get("candidate") and x["n_obs"] == 1:
                                st.append((bool(x["b"]["success"]), bool(x["stale"]["b"]["success"]), x))
        res = {"handoffs": len(xs), "skill_b_success": _rate(sum(x["b"]["success"] for x in xs), len(xs))}
        for v in pool:
            pairs = [(x["handoff"]["verify"][v]["action"] == F.CONTINUE, bool(x["b"]["success"])) for x in xs]
            c = S39.confusion(pairs)
            failed = {}
            for x in xs:
                for k in x["handoff"]["verify"][v]["failed"]:
                    failed[k] = failed.get(k, 0) + 1
            res[v] = {"stops": c["rejected_success"] + c["rejected_failure"], "stops_before_a_failure": c["rejected_failure"], "stops_before_a_success": c["rejected_success"], "failures": c["accepted_failure"] + c["rejected_failure"],
                      "failure_recall": 1 - c["false_acceptance_rate"] if c["false_acceptance_rate"] is not None else None, "false_stop_rate": c["false_rejection_rate"], "failed_checks": failed}
            cs = S39.confusion([p for p, k in zip(pairs, sel) if k])
            res[v]["selected_candidates_only"] = {"handoffs": cs["n"], "failures": cs["accepted_failure"] + cs["rejected_failure"], "stops_before_a_failure": cs["rejected_failure"], "stops_before_a_success": cs["rejected_success"]}
            if lv != "L0":
                pool[v] += pairs
                pool_sel[v] += [p for p, k in zip(pairs, sel) if k]
        med = lambda k: float(np.median([x["handoff_truth"][k]["xy_m"] for x in xs if k in x["handoff_truth"]])) if xs else None   # noqa: E731
        res["request_error_xy_m_median"] = {k: med(k + "_error") for k in ("used", "stale", "stale_constrained", "fresh", "fresh_constrained")}
        res["stale_ablation"] = {"handoffs": len(st), "skill_b_with_handoff_estimate": int(sum(a for a, _, _ in st)), "skill_b_with_reset_estimate_only": int(sum(b for _, b, _ in st)),
                                 "difference_points": S39.paired([a for a, _, _ in st], [b for _, b, _ in st]),
                                 "final_xy_err_m_median": {"handoff_estimate": float(np.median([x["b"]["final_xy_err_m"] for _, _, x in st])) if st else None,
                                                           "reset_estimate_only": float(np.median([x["stale"]["b"]["final_xy_err_m"] for _, _, x in st])) if st else None}}
        out["by_level"][lv] = res
    out["gate_pool_L1_L3"] = {}
    for v, pairs in pool.items():
        c = S39.confusion(pairs)
        out["gate_pool_L1_L3"][v] = {"handoffs": c["n"], "failures": c["accepted_failure"] + c["rejected_failure"], "failure_recall": 1 - c["false_acceptance_rate"], "false_stop_rate": c["false_rejection_rate"]}
        cs = S39.confusion(pool_sel[v])
        out.setdefault("selected_candidates_only_L1_L3", {})[v] = {"handoffs": cs["n"], "failures": cs["accepted_failure"] + cs["rejected_failure"], "stops_before_a_failure": cs["rejected_failure"], "stops_before_a_success": cs["rejected_success"],
                                                                   "note": "not a gate: the gate pool includes the candidates executed only for measurement at L2 realization 0, most of which the selection had already rejected"}
    return out


def counterfactual():
    pairs = json.loads((ROOT / "docs/v2_f039/manifests.json").read_text())["counterfactual"]["pairs"]
    labels = {t["id"]: t["scripted"] for t in _tasks("CF")}
    out = {}
    for lv in F.LEVELS:
        rows = load("CF", f"{lv}_r0")
        assert len(rows) == len(labels), (lv, len(rows))
        res = {}
        for typ, ps in pairs.items():
            res[typ] = {"pairs": len(ps)}
            for s in ("nominal", "conservative", "sampled", "sampled_reobs"):
                ok, done, abst, same_est = [], [0, 0], 0, 0
                for p in ps:
                    a, b = rows[p["base"]], rows[p["changed"]]
                    da, db = a["decisions"][s], b["decisions"][s]
                    same_est += a["estimates"]["1"]["pos"] == b["estimates"]["1"]["pos"]
                    if da["action"] != F.SELECT or db["action"] != F.SELECT:
                        abst += 1
                        ok.append(False)
                    elif typ == "should_change":
                        ok.append(bool(da["candidate"] == p["default"] and db["candidate"] != p["default"] and labels[p["changed"]].get(db["candidate"])))
                    else:
                        ok.append(bool(da["candidate"] == p["default"] and db["candidate"] == p["default"]))
                    for j, (r, d) in enumerate(((a, da), (b, db))):
                        done[j] += bool(d["action"] == F.SELECT and outcome(r, s)["complete"])
                res[typ][s] = {"appropriate": _rate(sum(ok), len(ok)), "pairs_with_an_abstention": abst, "executed_complete_base": done[0], "executed_complete_changed": done[1], "same_estimate_within_pair": same_est}
        out[lv] = res
    return out


def calibration():
    out = {}
    for tag, label in (("L2_r0", "calibrated"), ("L2_r0_s50", "reported sigma 0.5 x true"), ("L2_r0_s200", "reported sigma 2 x true")):
        res = {}
        for s in F.STRATEGIES:
            o = [outcome(r, s) for name in SETS for r in load(name, tag).values()]
            res[s] = {"scene_runs": len(o), "complete": int(sum(x["complete"] for x in o)), "attempted": int(sum(x["attempted"] for x in o)), "monitor_stops": int(sum(x["stop"] for x in o)), "reobservation_requests": int(sum(x["requests"] for x in o))}
        out[label] = res
    return out


def camera():
    out = {"by_set": {}}
    errs = []
    for name in SETS:
        ts, rows, ref = _tasks(name + "_box"), load(name + "_box", "cam_r0"), reference(name)[0]
        assert len(rows) == len(ts), (name, len(rows))
        res = {"scenes": len(ts), "privileged": int(sum(ref[t["id"]]["complete"] for t in ts)), "proxy_L0_nominal": int(sum(outcome(load(name, "L0_r0")[t["id"]], "nominal")["complete"] for t in ts)),
               "proxy_L1_nominal": int(sum(outcome(load(name, "L1_r0")[t["id"]], "nominal")["complete"] for t in ts))}
        for s in ("nominal", "conservative", "sampled"):
            o = [outcome(rows[t["id"]], s) for t in ts]
            res[s] = {"complete": int(sum(x["complete"] for x in o)), "attempted": int(sum(x["attempted"] for x in o)), "monitor_stops": int(sum(x["stop"] for x in o))}
        errs += [r["estimates"]["1"]["error"] for r in rows.values() if r["valid"]]
        res["invalid_estimates"] = int(sum(r["valid"] and not r["estimates"]["1"]["valid"] for r in rows.values()))
        out["by_set"][name] = res
    per = np.pi / 2
    out["estimate_error"] = {"scenes": len(errs), "xy_m_median": float(np.median([e["xy_m"] for e in errs])), "xy_m_p95": float(np.percentile([e["xy_m"] for e in errs], 95)), "xy_m_max": float(np.max([e["xy_m"] for e in errs])),
                             "yaw_rad_median_abs": float(np.median(np.abs([e["yaw_rad"] for e in errs]))), "yaw_rad_max_abs": float(np.max(np.abs([e["yaw_rad"] for e in errs]))),
                             "yaw_branch_errors": int(sum(abs(e["yaw_rad"]) > per / 2 - 1e-6 for e in errs)), "comparable_level": "below L1 (2 mm, 2 deg)"}
    return out


def atomic():
    """Secondary: Skill A under goal error, over every execution of the main runs."""
    out = {}
    for lv in F.LEVELS:
        xs = [x for name in SETS for r in REALIZATIONS for row in load(name, f"{lv}_r{r}").values() for x in row.get("executions", []) if x["n_obs"] == 1]
        out[lv] = {"executions": len(xs), "stable_grasp": _rate(sum(x["skill_a"]["stable_grasp"] for x in xs), len(xs)), "goal_error_m_median": float(np.median([x["goal_error"]["pos_m"] for x in xs])),
                   "goal_error_m_max": float(np.max([x["goal_error"]["pos_m"] for x in xs])), "skill_a_stops": S39.C._stops([x["skill_a"]["stop"] for x in xs if x["skill_a"]["stop"]]),
                   "skill_b_from_stable_handoffs": _rate(sum(x["b"]["success"] for x in xs if "b" in x), sum("b" in x for x in xs)),
                   "skill_b_where_scripted_placement_succeeds": _rate(sum(x["b"]["success"] for x in xs if "b" in x and x.get("oracle", {}).get("success")), sum("b" in x and bool(x.get("oracle", {}).get("success")) for x in xs))}
    return out


def representative():
    out = {}
    for lv in ("L2", "L3"):
        for name in SETS:
            rows = load(name, f"{lv}_r0")
            for t in _tasks(name):
                r = rows[t["id"]]
                for s in F.STRATEGIES:
                    o = outcome(r, s)
                    k = o["cls"] or "complete"
                    if k in out:
                        continue
                    x = o.get("exec")
                    out[k] = {"trace": f"traces/v2/f040/runs/{name}_{lv}_r0_*.jsonl", "task": t["id"], "strategy": s, "level": lv, "decision": {a: r["decisions"][s][a] for a in ("action", "candidate", "reason", "n_obs")} if r["valid"] else None,
                              "estimate_error": r["estimates"]["1"]["error"] if r["valid"] else None,
                              "execution": None if x is None else {"goal_error": x["goal_error"], "skill_a": {a: x["skill_a"][a] for a in ("stable_grasp", "stop", "steps")},
                                                                   "handoff_request_error": x.get("handoff_truth", {}).get("used_error"), "verify": {v: x["handoff"]["verify"][v]["action"] for v in ("nominal", "sampled")} if "handoff" in x else None,
                                                                   "skill_b": {a: x["b"][a] for a in ("success", "reason", "final_xy_err_m", "final_yaw_err_rad")} if "b" in x else None, "scripted_placement_from_the_same_state": x.get("oracle", {}).get("success")}}
    return out


def summary():
    dev = json.loads((DOCS / "development.json").read_text())
    main, pooled = summarize_main()
    out = {"feature": "V2-F040", "model": MODEL, "gates": GATES, "sets": main, "pooled": pooled, "candidate_level_L2": candidate_level(), "sensitivity_L2": sensitivity(), "handoff": handoff(), "counterfactual": counterfactual(),
           "calibration_L2": calibration(), "camera": camera(), "atomic": atomic(), "representative_traces": representative()}
    G, lv_names = GATES, list(F.LEVELS)
    drop = {lv: {n: main[n]["levels"][lv]["nominal"]["nominal_minus_privileged_points"]["estimate"] for n in SETS} for lv in lv_names}
    env = None
    for lv in lv_names:
        if all(d >= -G["B_envelope_max_drop_points"] for d in drop[lv].values()):
            env = lv
        else:
            break
    best = {lv: max(F.STRATEGIES, key=lambda s: pooled[lv][s]["complete_rate"]) for lv in lv_names}
    env_best = None
    for lv in lv_names:
        b = best[lv]
        if all(100 * (main[n]["levels"][lv][b]["complete"]["rate"] - main[n]["privileged"]["complete"]["rate"]) >= -G["B_envelope_max_drop_points"] for n in SETS):
            env_best = lv
        else:
            break
    gc = {}
    for s in F.STRATEGIES[1:]:
        cov = main["E_ord"]["levels"]["L1"][s]["attempted"]["rate"]
        lat = float(np.mean([main[n]["levels"][lv]["planning_s_total_mean" if s.endswith("_reobs") else "planning_s_first_observation_mean"] for n in SETS for lv in lv_names]))
        at = {}
        for lv in G["C_levels"]:
            c, m = pooled[lv][s]["complete_minus_nominal_points"], pooled[lv][s]["monitor_stops_minus_nominal_points"]
            at[lv] = {"complete_minus_nominal": c, "monitor_stops_minus_nominal": m, "improves": bool(c["ci95"][0] > 0 or (m["ci95"][1] < 0 and c["estimate"] >= -G["C_max_completion_drop_points"]))}
        gc[s] = {"levels": at, "ordinary_coverage_L1": cov, "planning_s_mean": lat,
                 "pass": bool(any(x["improves"] for x in at.values()) and cov >= G["C_min_ordinary_coverage_L1"] and lat <= G["C_max_planning_s"])}
    hp = out["handoff"]["gate_pool_L1_L3"]
    gd = {v: bool(hp[v]["failure_recall"] >= G["D_min_failure_recall"] and hp[v]["false_stop_rate"] <= G["D_max_false_stop"]) for v in hp}
    cf = out["counterfactual"][G["E_level"]]
    ge = {s: bool(cf["should_change"][s]["appropriate"]["rate"] >= G["E_should_change"] and cf["should_remain"][s]["appropriate"]["rate"] >= G["E_should_remain"]) for s in ("nominal", "sampled")}
    out["gate_results"] = {"A_perception_boundary": dev["gate_A_leak"]["pass"],
                           "B_robustness": {"nominal_minus_privileged_points": drop, "nominal_envelope": env, "best_strategy_by_level": best, "best_strategy_envelope": env_best, "pass": True},
                           "C_uncertainty_aware": {"strategies": gc, "pass": bool(any(x["pass"] for x in gc.values())), "passing": [s for s, x in gc.items() if x["pass"]]},
                           "D_handoff_verification": {"pool": hp, "verifiers": gd, "pass": bool(any(gd.values()))},
                           "E_counterfactual": {"level": G["E_level"], "strategies": ge, "pass": bool(any(ge.values()))}}
    viol = sum(x["skill_a"]["request_violations"] + x.get("b", {}).get("request_violations", 0) + x.get("stale", {}).get("b", {}).get("request_violations", 0) for f in (TRACES / "runs").glob("*.jsonl") for l in f.read_text().splitlines()
               for x in json.loads(l).get("executions", []))
    out["request_violations"] = int(viol)
    (DOCS / "summary.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    for n in SETS:
        print(n, "privileged", main[n]["privileged"]["complete"]["k"], {lv: {s: f"{main[n]['levels'][lv][s]['complete']['k']}/{main[n]['levels'][lv][s]['attempted']['k']}" for s in F.STRATEGIES} for lv in lv_names})
    print(json.dumps(out["gate_results"], indent=1, default=float))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    fn = {"dev": development, "tasks": tasks, "freeze": freeze, "summary": summary}.get(cmd)
    if not callable(fn):
        sys.exit(__doc__)
    fn()
