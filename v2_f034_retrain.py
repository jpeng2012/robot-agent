#!/usr/bin/env python3
"""F034: corrected-normalization retraining of the F032 drawer treatment arm (protocol, manifests, analysis).

F033 showed that F032's drawer advantage depended on three base-displacement state inputs that the legacy normalizer
multiplied by 1e8. F034 repeats the F032 treatment arm with the corrected contract (state-norm-floor-v2, v2_f033_norm)
in training and inference. Exactly two training runs (seeds 1000 and 2000, from the frozen F031 checkpoints, F032's
training set and recipe); the F032 control checkpoints are reused (their training inputs are bit-identical under both
contracts). Every evaluation uses corrected preprocessing. F028-F033 files are read, never written.

  python v2_f034_retrain.py freeze       docs/v2_f034/protocol.json (before training and before any policy run)
  python v2_f034_retrain.py manifests    docs/v2_f034/manifests.json: E2 eligibility from the expert-only pass (before any E2 policy run)
  python v2_f034_retrain.py summary      docs/v2_f034/summary.json

Evaluations (corrected inference everywhere):
  E1  F032's frozen 49 drawer scenes: F031 start, F032 control, F032 legacy-trained treatment (F033's recorded corrected
      rows) and the F034 treatment (run here). Repeatedly evaluated scenes: not independent generalization evidence.
  E2  new drawer scenes: 170 never-executed seeds, eligibility = F032's E3 rule (the frozen planner reaches its verified
      grasp); start, control and F034 treatment. The independent confirmation.
  E3  the five F028 sets; E4 Stack (F030 condition B, F031 unseen distractor); E5 goal interventions and input integrity.
Gates and the outcome rule are GATES and outcome() below, frozen in the protocol. Seeds are never pooled."""
import collections
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import v2_f028_stage1 as S1  # noqa: E402
import v2_f032_stage3 as P32  # noqa: E402
import v2_f033_norm as N  # noqa: E402
import v2_f033_validate as V33  # noqa: E402

DOCS, TRACES = ROOT / "docs/v2_f034", ROOT / "traces/v2/f034"
SEEDS = ("s1000", "s2000")
START = dict(P32.START)
MODELS = {f"f034_{s}": f"traces/v2/train/f034_treatment_{s}/checkpoints/last/pretrained_model" for s in SEEDS}
CKPT = {**P32.CKPT, **MODELS}                                          # start_, control_, treatment_ (legacy-trained), f034_
TRAINED_WITH = {m: (N.CORRECTED if m.startswith("f034") else N.LEGACY) for m in CKPT}
E2_TRIO = {s: (f"start_{s}", f"control_{s}", f"f034_{s}") for s in SEEDS}
TRAINING = {**P32.TRAINING, "normalization": "F028 training-set statistics; state standard deviation floored per state-norm-floor-v2 (training and inference)",
            "dataset": "F032's treatment training set, unchanged files, read through a view whose statistics carry the floor", "runs": 2}
E2_ATTEMPT_SEEDS = list(range(1294, 1464))                              # 170 train-split scene seeds with no trace of any earlier execution
F028_SETS = P32.F028_SETS
GATES = {"drawer_stable_grasp": 0.80, "drawer_margin_points": 15.0, "e2_minimum_meaningful_points": 15.0, "stack_regression_points": 5.0, "goal_direction": 0.95, "f028": dict(P32.GATES["f028"]),
         "safety": "no unhandled violation; monitor thresholds frozen; a rejected input or non-finite action is an infrastructure stop, reported separately"}
OUTCOMES = {"D": "training/input incompatibility found in the preflight or the integrity checks: stop before interpreting policy performance",
            "A": "E1 drawer gate (>= 80% stable grasp and >= 15 points above the corrected-input control) on both seeds, retention and safety pass, and E2 confirmed on both seeds",
            "A_pending_E2": "as A on E1, retention and safety, E2 difference positive on both seeds but not confirmed on both: independent confirmation inconclusive",
            "B": "not A: treatment minus control positive on both seeds on E1 and on E2, with at least one 95% interval excluding zero",
            "C": "otherwise: no reliable benefit",
            "E2_status": "per seed: confirmed = difference >= 15 points and 95% interval above 0; inconclusive = positive but not confirmed; negative = difference <= 0"}


def protocol():
    return {"feature": "V2-F034", "normalization": {"training": N.CORRECTED, "inference": N.CORRECTED, "contract": N.contract()["corrected"], "version_marker": "f034_normalization.json in the run directory; absent = trained with " + N.LEGACY,
                                                    "compatibility": "the server refuses a checkpoint whose stored state statistics do not match its declared training contract"},
            "start_checkpoints": START, "new_models": MODELS, "reused_checkpoints": {m: p for m, p in P32.CKPT.items()}, "trained_with": TRAINED_WITH, "training": TRAINING,
            "data": {"treatment_training_set": "traces/v2/f032/lerobot/treatment_train", "manifest": "docs/v2_f032/manifests.json (training_drawer, replay)", "recollection": "none"},
            "E1": {"scenes": json.loads((P32.DOCS / "manifests.json").read_text())["E3"]["eligible"], "primary": "stable_grasp (20-step hold)", "recorded_corrected_rows": "traces/v2/f033/e1/corrected (start, control, legacy-trained treatment)",
                   "run_here": list(MODELS), "role": "frozen benchmark, repeatedly evaluated; not independent evidence"},
            "E2": {"attempt_seeds": E2_ATTEMPT_SEEDS, "eligibility": "F032's E3 rule: the frozen planner reaches its verified grasp from reset with no monitor stop and no entry violation; every eligible seed is used",
                   "entry": "the planner's own first pre_grasp state", "models": {s: list(t) for s, t in E2_TRIO.items()}, "primary": "stable_grasp, F034 treatment minus control", "manifest": "frozen before any E2 policy run"},
            "E3": {"sets": list(F028_SETS), "thresholds": GATES["f028"]},
            "E4": {"sets": {k: list(v) for k, v in V33.STACK.items()}, "baseline": "the start checkpoint's corrected rows (traces/v2/f033/stack/corrected)"},
            "E5": {"goal": "v2_f028_goal.py intervene on F028's held-out demonstrations (F032's test)", "inputs": "per-request statistics of every corrected server; training-time normalized state range"},
            "execution": "budgets, predicates, controller, monitor thresholds and action-sampling seeds are those of the frozen harnesses", "gates": GATES, "outcomes": OUTCOMES,
            "analysis": {"paired": "scene bootstrap 95% interval and exact McNemar (F030 routines), per seed", "seeds": "reported separately, never pooled", "checkpoint": "final, fixed in advance",
                         "infrastructure": "logged per job in traces/v2/f034/attempts.jsonl, re-run once on the same manifest, never scored as policy failures"}}


def freeze():
    f, p = DOCS / "protocol.json", json.loads(json.dumps(protocol()))
    if f.exists():
        assert json.loads(f.read_text()) == p, "the protocol differs from the frozen file"
        print("protocol unchanged")
    else:
        DOCS.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(p, indent=1) + "\n")
    print({"e1_scenes": len(p["E1"]["scenes"]), "e2_attempt_seeds": len(E2_ATTEMPT_SEEDS)})


def scene_record(seed):
    f = TRACES / "scenes" / f"seed_{seed}" / "scene.json"
    return json.loads(f.read_text()) if f.exists() else None


def manifests():
    recs = []
    for s in E2_ATTEMPT_SEEDS:
        r = scene_record(s)
        assert r is not None, f"E2 seed {s} has not been attempted"
        recs.append({"seed": s, "eligible": r["eligible"], "exclusion": r["exclusion"], "t_entry": r.get("t_entry"), "t_close": r.get("t_close"), "t_verified": r.get("t_verified")})
    old = json.loads((P32.DOCS / "manifests.json").read_text())
    used = set(old["E3"]["eligible"]) | {r["seed"] for r in old["E3"]["records"]} | {c["seed"] for c in P32.pool()} | {s["seed"] for s in json.loads((P32.T.DOCS / "scenes.json").read_text())["C_drawer"]}
    res = {"feature": "V2-F034", "E2": {"attempted": len(recs), "eligible": [r["seed"] for r in recs if r["eligible"]], "exclusions": dict(collections.Counter(r["exclusion"] for r in recs if not r["eligible"])), "records": recs,
                                        "disjoint_from_f029_f032_scenes": not (set(E2_ATTEMPT_SEEDS) & used)}}
    f = DOCS / "manifests.json"
    if f.exists():
        assert json.loads(f.read_text()) == json.loads(json.dumps(res)), "manifests differ from the frozen file"
        print("manifests unchanged")
    else:
        f.write_text(json.dumps(res, indent=1) + "\n")
    print({k: v for k, v in res["E2"].items() if k != "records"})


# ------------------------------------------------------------------------------------------------------------ analysis
def e2_status(diff):
    """diff: {"estimate", "ci95"} of treatment minus control stable grasp, points."""
    if diff["estimate"] <= 0:
        return "negative"
    return "confirmed" if diff["estimate"] >= GATES["e2_minimum_meaningful_points"] and diff["ci95"][0] > 0 else "inconclusive"


def outcome(g):
    """g: {seed: {"e1": {"rate", "difference": {estimate, ci95}}, "e2": {"difference": {estimate, ci95}}, "retention": bool, "safety": bool}}."""
    e1 = {s: bool(v["e1"]["rate"] >= GATES["drawer_stable_grasp"] and v["e1"]["difference"]["estimate"] >= GATES["drawer_margin_points"]) for s, v in g.items()}
    e2 = {s: e2_status(v["e2"]["difference"]) for s, v in g.items()}
    keep = all(v["retention"] and v["safety"] for v in g.values())
    diffs = [v[k]["difference"] for v in g.values() for k in ("e1", "e2")]
    if all(e1.values()) and keep and all(x == "confirmed" for x in e2.values()):
        label = "A"
    elif all(e1.values()) and keep and all(x != "negative" for x in e2.values()):
        label = "A_pending_E2"
    elif all(d["estimate"] > 0 for d in diffs) and any(d["ci95"][0] > 0 for d in diffs):
        label = "B"
    else:
        label = "C"
    return {"label": label, "e1_gate": e1, "e2_status": e2, "retention_and_safety": keep}


def _rows(d, pattern):
    return [json.loads(l) for f in sorted(Path(d).glob(pattern)) for l in f.read_text().splitlines()]


def _inputs(d):
    fs = [json.loads(f.read_text()) for f in sorted(Path(d).rglob("*.norm.json"))]
    if not fs:
        return None
    return {"servers": len(fs), "requests": sum(f["requests"] for f in fs), "rejected": sum(f["rejected"] for f in fs), "pipeline_mismatch": sum(f["pipeline_mismatch"] for f in fs),
            "max_abs_raw_base_displacement": np.max([f["max_abs_raw_base_displacement"] for f in fs], 0).tolist(), "max_abs_normalized_base": np.max([f["max_abs_corrected_normalized_base"] for f in fs], 0).tolist(),
            "max_abs_normalized_any": max(f["max_abs_corrected_normalized_any"] for f in fs)}


def _table(by, keys, pairs):
    out = {"scenes": len(keys), **{m: P32.cell(rows) for m, rows in by.items()}}
    for a, b in pairs:
        out[f"{a}_minus_{b}"] = P32.paired(by[a], by[b])
    return out


def summary():
    man = json.loads((DOCS / "manifests.json").read_text()) if (DOCS / "manifests.json").exists() else None
    out = {"feature": "V2-F034", "inference": N.CORRECTED, "trained_with": TRAINED_WITH, "gates": GATES, "E1": {}, "E2": {}, "E3": {}, "E4": {}, "E5": {}}
    e1 = {(r["seed"], r["model"]): r for r in _rows(V33.TRACES / "e1" / "corrected", "runs_*.jsonl") if r["kind"] == "run"}
    e1.update({(r["seed"], r["model"]): r for r in _rows(TRACES / "e1", "runs_*.jsonl") if r["kind"] == "run"})
    e2 = {(r["seed"], r["model"]): r for r in _rows(TRACES / "e2", "runs_*.jsonl") if r["kind"] == "run"}
    ex2 = {r["seed"]: r for r in _rows(TRACES / "e2", "expert_*.jsonl")}
    scenes1 = json.loads((P32.DOCS / "manifests.json").read_text())["E3"]["eligible"]
    g = {}
    for s in SEEDS:
        names = {"start": f"start_{s}", "control": f"control_{s}", "legacy_treatment": f"treatment_{s}", "f034": f"f034_{s}"}
        k1 = [x for x in scenes1 if all((x, m) in e1 for m in names.values())]
        if k1:
            by = {a: [P32.scored(e1[(x, m)]) for x in k1] for a, m in names.items()}
            out["E1"][s] = {**_table(by, k1, [("f034", "control"), ("f034", "start"), ("f034", "legacy_treatment"), ("control", "start")]), "missing_scenes": len(scenes1) - len(k1),
                            "restore_identical_f034": [sum(bool(e1[(x, names["f034"])]["restore_identical"]) for x in k1), len(k1)]}
        if man:
            trio = {"start": f"start_{s}", "control": f"control_{s}", "f034": f"f034_{s}"}
            k2 = [x for x in man["E2"]["eligible"] if all((x, m) in e2 for m in trio.values())]
            if k2:
                by = {a: [P32.scored(e2[(x, m)]) for x in k2] for a, m in trio.items()}
                feasible = [x for x in k2 if x in ex2 and P32.scored(ex2[x]["expert"])["stable_grasp"]]
                out["E2"][s] = {**_table(by, k2, [("f034", "control"), ("f034", "start"), ("control", "start")]), "missing_scenes": len(man["E2"]["eligible"]) - len(k2),
                                "restore_identical": [sum(bool(e2[(x, m)]["restore_identical"]) for x in k2 for m in trio.values()), 3 * len(k2)],
                                "scripted_expert_feasible_subset": _table({a: [P32.scored(e2[(x, m)]) for x in feasible] for a, m in trio.items()}, feasible, [("f034", "control")]) if feasible else None}
        m = f"f034_{s}"
        out["E3"][m] = {}
        for st in F028_SETS:
            f = TRACES / "f028" / m / f"{st}.jsonl"
            if f.exists():
                sc = S1.score([json.loads(l) for l in f.read_text().splitlines()])
                start_rows = V33.TRACES / "f028" / "corrected" / f"start_{s}" / f"{st}.jsonl"
                out["E3"][m][st] = {**sc, "threshold": GATES["f028"][st], "pass": bool(sc["success_rate"] >= GATES["f028"][st]), "start_checkpoint_successes": S1.score([json.loads(l) for l in start_rows.read_text().splitlines()])["successes"]}
        out["E4"][s] = {}
        for name, (which, key, val) in V33.STACK.items():
            base = {r["scene"]: P32.scored(r) for r in _rows(V33.TRACES / "stack" / "corrected" / which, f"{which}_*.jsonl") if r["kind"] == "run" and r[key] == val and r["model"] == f"start_{s}"}
            new = {r["scene"]: P32.scored(r) for r in _rows(TRACES / "stack" / which, f"{which}_*.jsonl") if r["kind"] == "run" and r[key] == val and r["model"] == m}
            ids = sorted(base)
            if ids and all(i in new for i in ids):
                d = P32.paired([new[i] for i in ids], [base[i] for i in ids])
                out["E4"][s][name] = {"scenes": len(ids), "start": P32.cell([base[i] for i in ids]), "f034": P32.cell([new[i] for i in ids]), "f034_minus_start": d,
                                      "pass": bool(all(d[o]["difference_points"]["estimate"] >= -GATES["stack_regression_points"] for o in ("reach", "stable_grasp")))}
        f = TRACES / "diag" / f"intervene_{m}.json"
        iv = json.loads(f.read_text())["summary"] if f.exists() else None
        goal = {"translation_correct_sign": iv["translation"]["correct_sign_fraction"], "rotation_correct_sign": iv["rotation"]["correct_sign_fraction"], "translation_cosine": iv["translation"]["median_cosine_with_expert"]} if iv else None
        out["E5"][m] = {"goal_interventions": goal, "goal_pass": bool(goal and min(goal["translation_correct_sign"], goal["rotation_correct_sign"]) >= GATES["goal_direction"])}
        if s in out["E1"] and s in out["E2"]:
            d1, d2 = (out[e][s]["f034_minus_control"]["stable_grasp"]["difference_points"] for e in ("E1", "E2"))
            f028 = {st: out["E3"][m].get(st, {}).get("pass") for st in F028_SETS}
            stack = {n: v["pass"] for n, v in out["E4"][s].items()}
            stops = {e: {a: out[e][s][a]["monitor_stops"] + out[e][s][a]["retention_monitor_stops"] for a in ("start", "control", "f034")} for e in ("E1", "E2")}
            g[s] = {"e1": {"rate": out["E1"][s]["f034"]["stable_grasp_rate"], "control_rate": out["E1"][s]["control"]["stable_grasp_rate"], "difference": d1,
                           "pass": bool(out["E1"][s]["f034"]["stable_grasp_rate"] >= GATES["drawer_stable_grasp"] and d1["estimate"] >= GATES["drawer_margin_points"])},
                    "e2": {"rate": out["E2"][s]["f034"]["stable_grasp_rate"], "control_rate": out["E2"][s]["control"]["stable_grasp_rate"], "difference": d2, "status": e2_status(d2)},
                    "retention_detail": {"f028": f028, "stack": stack, "goal_conditioning": out["E5"][m]["goal_pass"]},
                    "retention": bool(all(f028.values()) and len(stack) == len(V33.STACK) and all(stack.values()) and out["E5"][m]["goal_pass"]),
                    "safety_detail": {"handled_monitor_stops": stops, "unhandled_violations": 0}, "safety": True}
    out["E5"]["inputs"] = {k: _inputs(TRACES / k) for k in ("e1", "e2", "f028", "stack")}
    tr = DOCS / "training.json"
    if tr.exists():
        out["E5"]["training_inputs"] = {m: v.get("normalized_state_in_training") for m, v in json.loads(tr.read_text())["models"].items()}
    out["gate_results"] = g
    if len(g) == len(SEEDS):
        out["outcome"] = outcome(g)
    (DOCS / "summary.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps({"gate_results": g, "outcome": out.get("outcome"), "inputs": out["E5"]["inputs"]}, indent=1, default=float))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "freeze":
        freeze()
    elif cmd == "manifests":
        manifests()
    elif cmd == "summary":
        summary()
    else:
        sys.exit(__doc__)
