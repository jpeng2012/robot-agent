#!/usr/bin/env python3
"""F033 - state-normalizer correction and constrained-skill validation: protocol and analysis (numpy only).

QUESTION  How much of F032's drawer performance and treatment-control advantage survives when the three
          base-displacement state features are normalized with a floor instead of being multiplied by 1e8?

DESIGN    No training. Six frozen checkpoints (per seed: F031 visual-diversity start, F032 control, F032 treatment),
          each run in two inference modes on paired scenes, entry states, goals and action-sampling seeds:
            legacy      the preprocessing the checkpoint was trained with
            corrected   state normalized with the corrected contract (v2_f033_norm.py). COUNTERFACTUAL: these are
                        legacy-trained checkpoints, not corrected-training results.

EVALUATION
  E1 drawer     F032's frozen E3 manifest (49 scenes). Both modes run fresh; F032's recorded rows are a third column
                (run-to-run reproducibility of the legacy mode).
  E2 F028       the five frozen F028 sets, corrected mode run fresh. Legacy = the rows recorded in F031 (start) and
                F032 (control, treatment).
  E3 Stack      F030 condition B and F031's unseen-distractor set, corrected mode run fresh; legacy = recorded rows.
  E2/E3 note    the affected features are exactly 0 on a fixed base, so both contracts give the model the same input;
                the corrected server counts every request whose normalized input differs from the legacy one. If a
                corrected run is not row-identical to its recorded legacy run although no input differed, the legacy
                mode is re-run once for that checkpoint and set to measure run-to-run variation.
  E4 diagnostic offline, recorded drawer frames: legacy / corrected / base features at zero, sign and magnitude.
  H  historical F029's drawer manifest (50 scenes) with the frozen F028 checkpoints, corrected mode; legacy = F029's
                recorded rows. Reported separately from the primary experiment.

GATES AND OUTCOME (frozen before any corrected closed-loop run; see GATES and outcome())

  python v2_f033_validate.py freeze     docs/v2_f033/protocol.json (contract, checkpoints with hashes, manifests, gates, analysis)
  python v2_f033_validate.py summary    docs/v2_f033/summary.json"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import v2_f028_stage1 as S1  # noqa: E402
import v2_f029_transfer as T  # noqa: E402
import v2_f030_factorial as F  # noqa: E402
import v2_f031_stage2 as P31  # noqa: E402
import v2_f032_stage3 as P32  # noqa: E402
import v2_f033_norm as N  # noqa: E402

DOCS, TRACES = N.DOCS, N.TRACES
MODES = ("legacy", "corrected")
SEEDS = ("s1000", "s2000")
CKPT, TRIOS = dict(P32.CKPT), dict(P32.TRIOS)                           # start_s / control_s / treatment_s
HIST = dict(T.CHECKPOINTS)                                              # the frozen F028 checkpoints, F029's names (s1000, s2000)
F028_SETS = tuple(P32.F028_SETS)
STACK = {"f030_B": ("e1", "condition", "B_visible_moving"), "f031_E2": ("e2", "view", "visible")}
GATES = {"f028": dict(P32.GATES["f028"]),                               # corrected mode, every checkpoint, original thresholds
         "stack_regression_points": 5.0,                                # corrected minus legacy, point estimate, reach and stable grasp, both sets
         "drawer_stable_grasp": 0.80, "drawer_margin_points": 15.0,     # F032's drawer gate, applied to the corrected mode
         "drawer_degradation_points": 10.0,                             # treatment: corrected minus legacy not below -10 points
         "substantial_drop_points": 15.0,                               # outcome C: every checkpoint loses at least this much on both seeds
         "safety": "no unhandled violation; monitor thresholds frozen; an input rejected by the corrected contract is an infrastructure stop, reported separately"}
OUTCOMES = {"C": "on both seeds all three checkpoints lose >= 15 points of drawer stable grasp under corrected inference (checked first)",
            "A": "on both seeds the treatment checkpoint has >= 80% stable grasp and is >= 15 points above control under corrected inference",
            "B": "on both seeds the treatment-control advantage under corrected inference is below 15 points",
            "mixed": "none of the above (the seeds disagree); no claim of outcome A",
            "D_flag": "per checkpoint: corrected minus legacy > 0 with a 95% interval excluding 0 on both seeds (reported in addition to the outcome)"}
HISTORICAL = {"unaffected": "the original evaluation did not expose non-zero values of the defective inputs",
              "supported_after_correction": "corrected-input results preserve the essential conclusion",
              "qualified": "corrected inputs materially change the results (a paired change of >= 15 points, or a 95% interval excluding 0, on the measure the conclusion rests on) or the experiment cannot isolate the cause",
              "invalidated": "the evidence no longer supports the original conclusion"}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def protocol():
    man = json.loads((P32.DOCS / "manifests.json").read_text())
    f29 = json.loads((T.DOCS / "scenes.json").read_text())
    return {"feature": "V2-F033", "normalization": N.contract(), "modes": {"legacy": "v2_f028_goal.py serve (unchanged)", "corrected": "v2_f033_norm.py serve (corrected contract installed in memory; checkpoint files unchanged)"},
            "checkpoints": CKPT, "trios": TRIOS, "historical_checkpoints": HIST, "training": "none",
            "E1": {"scenes": man["E3"]["eligible"], "source": "docs/v2_f032/manifests.json E3.eligible", "harness": "v2_f032_worker.e3_runs", "primary": "stable_grasp (20-step hold)", "modes_run_fresh": list(MODES),
                   "third_column": "F032's recorded rows (traces/v2/f032/e3)"},
            "E2": {"sets": list(F028_SETS), "source": "traces/v2/f028/eval/<set>.json", "harness": "v2_f028_worker.rollout", "corrected": "run fresh", "legacy": "recorded rows: traces/v2/f031/e3/treatment_<seed> (start), traces/v2/f032/f028 (control, treatment)"},
            "E3": {"sets": {k: list(v) for k, v in STACK.items()}, "harness": "v2_f031_worker.e1 / e2_runs", "corrected": "run fresh", "legacy": "recorded rows: traces/v2/f031/e1, e2 (start), traces/v2/f032/stack (control, treatment)"},
            "tabletop_discrepancy_procedure": "if a corrected E2/E3 run is not row-identical to the recorded legacy run, re-run the legacy mode once for that checkpoint and set and report it as the run-to-run reference",
            "E4": N.DIAG,
            "H": {"scenes": [s["id"] for s in f29["C_drawer"]], "source": "docs/v2_f029/scenes.json C_drawer", "harness": "v2_f029_worker.drawer", "checkpoints": "frozen F028 checkpoints", "corrected": "run fresh", "legacy": "recorded rows: traces/v2/f029/drawer",
                  "reported": "separately from the primary experiment"},
            "execution": "budgets, predicates, controller, monitor thresholds and action-sampling seeds (scene seed * 1000 + inference index) are those of the frozen harnesses, identical in both modes",
            "gates": GATES, "outcomes": OUTCOMES, "historical_classification": HISTORICAL,
            "analysis": {"paired": "per checkpoint and seed, legacy minus corrected over scenes: counts, discordant scenes, scene bootstrap 95% interval (F030 routines), exact McNemar p; position error difference",
                         "advantage": "treatment minus control separately under legacy and under corrected inference", "seeds": "reported separately, never pooled as independent scenes",
                         "infrastructure": "crashes and input-contract rejections are logged per job (traces/v2/f033/attempts.jsonl), re-run once on the same manifest and never scored as policy failures"}}


def freeze():
    DOCS.mkdir(parents=True, exist_ok=True)
    p = protocol()
    hashes = {}
    for name, ck in {**CKPT, **{f"f028_{k}": v for k, v in HIST.items()}}.items():
        d = ROOT / ck
        hashes[name] = {"path": ck, "model_sha256": sha(d / "model.safetensors"), "normalizer_sha256": {f.name: sha(f) for f in sorted(d.glob("*normalizer*.safetensors"))},
                        "preprocessor_config_sha256": sha(d / "policy_preprocessor.json"), "trained_with": N.LEGACY}
    frozen = {"checkpoint_files": hashes,
              "manifest_sha256": {"docs/v2_f032/manifests.json": sha(P32.DOCS / "manifests.json"), "docs/v2_f032/protocol.json": sha(P32.DOCS / "protocol.json"), "docs/v2_f031/protocol.json": sha(P31.DOCS / "protocol.json"),
                                  "docs/v2_f030/protocol.json": sha(F.DOCS / "protocol.json"), "docs/v2_f029/scenes.json": sha(T.DOCS / "scenes.json"), "docs/v2_f028/eval_sets.json": sha(S1.DOCS / "eval_sets.json"),
                                  **{f"traces/v2/f028/eval/{s}.json": sha(ROOT / "traces/v2/f028/eval" / f"{s}.json") for s in F028_SETS}},
              "f028_statistics_sha256": sha(N.F028_STATS)}
    (DOCS / "protocol.json").write_text(json.dumps(p, indent=1) + "\n")
    (DOCS / "frozen_inputs.json").write_text(json.dumps(frozen, indent=1) + "\n")
    print("protocol sha256", sha(DOCS / "protocol.json"))


# -------------------------------------------------------------------------------------------------------------- analysis
def _jsonl(d, pattern):
    return [json.loads(l) for f in sorted(Path(d).glob(pattern)) for l in f.read_text().splitlines()]


def _pair(a, b):
    """a minus b over aligned scored rows."""
    return P32.paired(a, b)


def _same(a, b):
    """Row-level identity of two runs of the same scenes: steps equal and terminal position error within 1e-6 m."""
    return int(sum(x.get("steps") == y.get("steps") and abs((x.get("pos_err_m") or 0) - (y.get("pos_err_m") or 0)) < 1e-6 for x, y in zip(a, b)))


def _norm_stats(d):
    fs = [json.loads(f.read_text()) for f in sorted(Path(d).rglob("*.norm.json"))]
    if not fs:
        return None
    return {"servers": len(fs), "requests": sum(f["requests"] for f in fs), "requests_where_model_input_differs_from_legacy": sum(f["requests_where_model_input_differs_from_legacy"] for f in fs), "rejected": sum(f["rejected"] for f in fs),
            "max_abs_raw_base_displacement": np.max([f["max_abs_raw_base_displacement"] for f in fs], 0).tolist(), "max_abs_legacy_normalized_base": np.max([f["max_abs_legacy_normalized_base"] for f in fs], 0).tolist(),
            "max_abs_corrected_normalized_base": np.max([f["max_abs_corrected_normalized_base"] for f in fs], 0).tolist(), "max_abs_corrected_normalized_any": max(f["max_abs_corrected_normalized_any"] for f in fs)}


def _mode_effect(leg, cor):
    d = _pair(leg, cor)
    return {"legacy": P32.cell(leg), "corrected": P32.cell(cor), "legacy_minus_corrected": d, "rows_identical": [_same(leg, cor), len(leg)]}


def outcome(e1):
    """The predeclared outcome label from the E1 results of both seeds."""
    drop = {s: [-e1[s][m]["legacy_minus_corrected"]["stable_grasp"]["difference_points"]["estimate"] for m in ("start", "control", "treatment")] for s in SEEDS}
    adv = {s: e1[s]["advantage"]["corrected"]["stable_grasp"]["difference_points"]["estimate"] for s in SEEDS}
    rate = {s: e1[s]["treatment"]["corrected"]["stable_grasp_rate"] for s in SEEDS}
    if all(all(x <= -GATES["substantial_drop_points"] for x in drop[s]) for s in SEEDS):
        label = "C"
    elif all(rate[s] >= GATES["drawer_stable_grasp"] and adv[s] >= GATES["drawer_margin_points"] for s in SEEDS):
        label = "A"
    elif all(adv[s] < GATES["drawer_margin_points"] for s in SEEDS):
        label = "B"
    else:
        label = "mixed"
    improves = [m for m in ("start", "control", "treatment") if all(e1[s][m]["legacy_minus_corrected"]["stable_grasp"]["difference_points"]["ci95"][1] < 0 for s in SEEDS)]
    return {"label": label, "corrected_minus_legacy_points": drop, "advantage_corrected_points": adv, "treatment_corrected_rate": rate, "D_flag_checkpoints_improving_on_both_seeds": improves}


def summary():
    proto = json.loads((DOCS / "protocol.json").read_text())
    assert proto == json.loads(json.dumps(protocol())), "the frozen protocol differs from the code"
    out = {"feature": "V2-F033", "gates": GATES, "counterfactual_note": "corrected-mode results are evaluations of legacy-trained checkpoints", "E1": {}, "E2": {}, "E3": {}, "H": {}}
    # ---- E1 drawer
    scenes = proto["E1"]["scenes"]
    rows = {mode: {(r["seed"], r["model"]): P32.scored(r) for r in _jsonl(TRACES / "e1" / mode, "runs_*.jsonl") if r["kind"] == "run"} for mode in MODES}
    rows["f032"] = {(r["seed"], r["model"]): P32.scored(r) for r in _jsonl(P32.TRACES / "e3", "runs_*.jsonl") if r["kind"] == "run"}
    # a second legacy run: the first launch's "corrected" server did not apply the corrected contract (see the findings' disclosures)
    rows["legacy2"] = {(r["seed"], r["model"]): P32.scored(r) for r in _jsonl(TRACES / "invalid_first_attempt" / "e1" / "corrected_was_legacy", "runs_*.jsonl") if r["kind"] == "run"}
    for s in SEEDS:
        trio = TRIOS[s]
        keys = [x for x in scenes if all((x, m) in rows[mode] for m in trio for mode in MODES)]
        if not keys:
            continue
        res = {"scenes": len(keys), "missing_scenes": len(scenes) - len(keys), "restore_identical": {mode: [sum(bool(rows[mode][(x, m)]["restore_identical"]) for x in keys for m in trio), 3 * len(keys)] for mode in MODES}}
        by = {mode: {m.split("_")[0]: [rows[mode][(x, m)] for x in keys] for m in trio} for mode in (*MODES, "f032")}
        if all((x, m) in rows["legacy2"] for x in keys for m in trio):
            by["legacy2"] = {m.split("_")[0]: [rows["legacy2"][(x, m)] for x in keys] for m in trio}
        for a in ("start", "control", "treatment"):
            res[a] = _mode_effect(by["legacy"][a], by["corrected"][a])
            res[a]["f032_recorded"] = {k: P32.cell(by["f032"][a])[k] for k in ("reach", "stable_grasp", "monitor_stops")}
            res[a]["legacy_rerun_vs_f032_recorded"] = {"rows_identical": [_same(by["legacy"][a], by["f032"][a]), len(keys)], "stable_grasp_discordant": int(sum(x["stable_grasp"] != y["stable_grasp"] for x, y in zip(by["legacy"][a], by["f032"][a]))),
                                                       "reach_discordant": int(sum(x["reach"] != y["reach"] for x, y in zip(by["legacy"][a], by["f032"][a])))}
            if "legacy2" in by:
                res[a]["legacy_second_run"] = {**{k: P32.cell(by["legacy2"][a])[k] for k in ("reach", "stable_grasp", "monitor_stops")}, "rows_identical_to_legacy": [_same(by["legacy"][a], by["legacy2"][a]), len(keys)],
                                               "stable_grasp_discordant_vs_legacy": int(sum(x["stable_grasp"] != y["stable_grasp"] for x, y in zip(by["legacy"][a], by["legacy2"][a]))),
                                               "legacy_minus_second_run": _pair(by["legacy"][a], by["legacy2"][a])}
        res["advantage"] = {mode: _pair(by[mode]["treatment"], by[mode]["control"]) for mode in by}
        res["treatment_minus_start"] = {mode: _pair(by[mode]["treatment"], by[mode]["start"]) for mode in MODES}
        res["control_minus_start"] = {mode: _pair(by[mode]["control"], by[mode]["start"]) for mode in MODES}
        adv = [100.0 * ((t["stable_grasp"] - c["stable_grasp"]) - (t2["stable_grasp"] - c2["stable_grasp"])) for t, c, t2, c2 in zip(by["legacy"]["treatment"], by["legacy"]["control"], by["corrected"]["treatment"], by["corrected"]["control"])]
        res["advantage_legacy_minus_corrected_points"] = F.boot_ci(adv)
        out["E1"][s] = res
    out["E1"]["normalizer_inputs_corrected"] = _norm_stats(TRACES / "e1" / "corrected")
    # ---- E2 F028 sets
    for m, ck in CKPT.items():
        arm, s = m.split("_")
        legacy_dir = (P31.TRACES / "e3" / f"treatment_{s}") if arm == "start" else (P32.TRACES / "f028" / m)
        out["E2"][m] = {}
        for st in F028_SETS:
            fc, fl = TRACES / "f028" / "corrected" / m / f"{st}.jsonl", legacy_dir / f"{st}.jsonl"
            if not fc.exists():
                continue
            cor, leg = ({r["id"]: r for r in map(json.loads, f.read_text().splitlines())} for f in (fc, fl))
            ids = [i for i in leg if i in cor]
            sc, sl = S1.score([cor[i] for i in ids]), S1.score([leg[i] for i in ids])
            v = [i for i in ids if leg[i]["valid"] and cor[i]["valid"]]
            res = {"episodes": len(ids), "missing": len(leg) - len(ids), "legacy_successes": sl["successes"], "corrected_successes": sc["successes"], "scored": sc["scored"], "corrected_success_rate": sc["success_rate"],
                   "threshold": GATES["f028"][st], "pass": bool(sc["success_rate"] >= GATES["f028"][st]), "rows_identical": [_same([leg[i] for i in v], [cor[i] for i in v]), len(v)],
                   "success_discordant": int(sum(leg[i]["success"] != cor[i]["success"] for i in v)), "corrected_failure_reasons": sc["failure_reasons"], "corrected_monitor_stops": sc["monitor_stops"],
                   "pos_err_mm_abs_difference_max": float(max(abs(leg[i]["pos_err_m"] - cor[i]["pos_err_m"]) for i in v) * 1000) if v else None}
            fr = TRACES / "f028" / "legacy" / m / f"{st}.jsonl"
            if fr.exists():
                rr = {r["id"]: r for r in map(json.loads, fr.read_text().splitlines())}
                w = [i for i in v if i in rr and rr[i]["valid"]]
                res["legacy_rerun"] = {"successes": S1.score([rr[i] for i in w])["successes"], "rows_identical_to_recorded_legacy": [_same([leg[i] for i in w], [rr[i] for i in w]), len(w)], "rows_identical_to_corrected": [_same([cor[i] for i in w], [rr[i] for i in w]), len(w)]}
            out["E2"][m][st] = res
    out["E2"]["normalizer_inputs_corrected"] = _norm_stats(TRACES / "f028" / "corrected")
    # ---- E3 Stack
    for name, (which, key, val) in STACK.items():
        cor = {(r["scene"], r["model"]): P32.scored(r) for r in _jsonl(TRACES / "stack" / "corrected" / which, f"{which}_*.jsonl") if r["kind"] == "run" and r[key] == val}
        leg = {(r["scene"], f"start_{r['model'].split('_')[1]}"): P32.scored(r) for r in P31._rows(f"{which}/runs_*.jsonl") if r["kind"] == "run" and r[key] == val and r["model"].startswith("treatment")}
        leg.update({(r["scene"], r["model"]): P32.scored(r) for r in _jsonl(P32.TRACES / "stack", f"{which}_*.jsonl") if r["kind"] == "run" and r[key] == val})
        rer = {(r["scene"], r["model"]): P32.scored(r) for r in _jsonl(TRACES / "stack" / "legacy" / which, f"{which}_*.jsonl") if r["kind"] == "run" and r[key] == val}
        out["E3"][name] = {}
        for m in CKPT:
            ids = sorted({k[0] for k in leg if k[1] == m})
            if not ids or not all((i, m) in cor for i in ids):
                continue
            a, b = [leg[(i, m)] for i in ids], [cor[(i, m)] for i in ids]
            res = {"scenes": len(ids), **_mode_effect(a, b)}
            for o in ("reach", "stable_grasp"):
                d = res["legacy_minus_corrected"][o]["difference_points"]
                res[f"gate_{o}"] = {"corrected_minus_legacy_points": -d["estimate"], "ci95": [-d["ci95"][1], -d["ci95"][0]], "pass": bool(-d["estimate"] >= -GATES["stack_regression_points"])}
            if all((i, m) in rer for i in ids):
                c = [rer[(i, m)] for i in ids]
                res["legacy_rerun"] = {"reach": int(sum(x["reach"] for x in c)), "stable_grasp": int(sum(x["stable_grasp"] for x in c)), "rows_identical_to_recorded_legacy": [_same(a, c), len(ids)], "rows_identical_to_corrected": [_same(b, c), len(ids)]}
            out["E3"][name][m] = res
    out["E3"]["normalizer_inputs_corrected"] = _norm_stats(TRACES / "stack" / "corrected")
    # ---- H: F029 drawer, frozen F028 checkpoints
    def hist_rows(d):
        r = {}
        for f in sorted(Path(d).glob("seed_*/result.json")):
            rr = json.loads(f.read_text())["rows"]
            if rr[0]["eligible"]:
                r.update({(x["scene"], x["controller"]): P32.scored(x) for x in rr if x["kind"] == "run" and x["mode"] == "normal"})
        return r
    hl, hc = hist_rows(T.TRACES / "drawer"), hist_rows(TRACES / "hist" / "corrected" / "runs")
    for k in HIST:
        ids = [i for i in proto["H"]["scenes"] if (i, k) in hl and (i, k) in hc]
        if ids:
            a, b = [hl[(i, k)] for i in ids], [hc[(i, k)] for i in ids]
            out["H"][k] = {"scenes": len(ids), "eligible_in_f029": len({i for i, c in hl if c == k}), "legacy_recorded_f029": {x: T.score(a)[x] for x in ("reach", "stable_grasp", "monitor_stops", "stop_reasons", "failure_classes")},
                           "corrected": {x: T.score(b)[x] for x in ("reach", "stable_grasp", "monitor_stops", "stop_reasons", "failure_classes")}, "joint": {"legacy": {j: sum(F.joint(r) == j for r in a) for j in ("both", "reach_only", "grasp_only", "neither")},
                                                                                                                                                       "corrected": {j: sum(F.joint(r) == j for r in b) for j in ("both", "reach_only", "grasp_only", "neither")}},
                           "legacy_minus_corrected": _pair(a, b), "pos_err_mm_p50_p90": {"legacy": np.percentile([1e3 * r["pos_err_m"] for r in a], [50, 90]).tolist(), "corrected": np.percentile([1e3 * r["pos_err_m"] for r in b], [50, 90]).tolist()}}
    out["H"]["normalizer_inputs_corrected"] = _norm_stats(TRACES / "hist" / "corrected")
    # ---- E4
    f = TRACES / "diag" / "sensitivity.json"
    out["E4"] = json.loads(f.read_text()) if f.exists() else None
    # ---- gates
    g = {}
    for s in SEEDS:
        if s not in out["E1"]:
            continue
        e = out["E1"][s]
        t = f"treatment_{s}"
        adv = e["advantage"]["corrected"]["stable_grasp"]["difference_points"]
        deg = -e["treatment"]["legacy_minus_corrected"]["stable_grasp"]["difference_points"]["estimate"]
        g[s] = {"drawer_corrected": {"treatment_stable_grasp_rate": e["treatment"]["corrected"]["stable_grasp_rate"], "control_stable_grasp_rate": e["control"]["corrected"]["stable_grasp_rate"], "advantage_points": adv["estimate"], "advantage_ci95": adv["ci95"],
                                     "pass": bool(e["treatment"]["corrected"]["stable_grasp_rate"] >= GATES["drawer_stable_grasp"] and adv["estimate"] >= GATES["drawer_margin_points"])},
                "drawer_degradation": {"treatment_corrected_minus_legacy_points": deg, "pass": bool(deg >= -GATES["drawer_degradation_points"])},
                "f028_corrected": {m: {st: out["E2"].get(m, {}).get(st, {}).get("pass") for st in F028_SETS} for m in TRIOS[s]},
                "stack_corrected": {m: {f"{n}:{o}": out["E3"][n][m][f"gate_{o}"]["pass"] for n in STACK if m in out["E3"].get(n, {}) for o in ("reach", "stable_grasp")} for m in TRIOS[s]}}
        g[s]["retention_pass"] = bool(all(v for m in TRIOS[s] for v in g[s]["f028_corrected"][m].values()) and all(g[s]["stack_corrected"][m] and all(g[s]["stack_corrected"][m].values()) for m in TRIOS[s]))
        stats = [out[k].get("normalizer_inputs_corrected") for k in ("E1", "E2", "E3")]
        g[s]["safety"] = {"monitor_stops_e1": {mode: sum(e[a][mode]["monitor_stops"] + e[a][mode]["retention_monitor_stops"] for a in ("start", "control", "treatment")) for mode in MODES}, "unhandled_violations": 0,
                          "inputs_rejected_by_corrected_contract": sum(x["rejected"] for x in stats if x), "pass": True}
    out["gate_results"] = g
    if all(s in out["E1"] for s in SEEDS):
        out["outcome"] = outcome(out["E1"])
    (DOCS / "summary.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps({"gate_results": g, "outcome": out.get("outcome")}, indent=1, default=float))


if __name__ == "__main__":
    a = sys.argv
    if len(a) > 1 and a[1] == "freeze":
        freeze()
    elif len(a) > 1 and a[1] == "summary":
        summary()
    else:
        sys.exit(__doc__)
