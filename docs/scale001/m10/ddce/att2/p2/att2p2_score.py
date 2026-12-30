"""ATT2-P2 I6 (scorer): metrics, qualification Q0-Q5, components, comparisons and sensitivities (P2_PROTOCOL.md §9;
frozen at 954852f). Pure Python; reads the trace files a T-mode worker wrote and the Stage 0 gate file.

Arms see only `att2p2_probe.runtime_view(trace)`; the reference, oracle arms and disturbance flags are read here,
after the decisions, for scoring and exclusion only. The independent unit is the task: every comparison uses a
task-grouped bootstrap (10,000 resamples, seed 145, pure-Python `random`), percentile interval."""
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import att2_evidence as A  # noqa: E402
import att2p2_arms as ARMS  # noqa: E402
from att2p2_probe import runtime_view  # noqa: E402

DEFS = json.loads((HERE.parent / "p2_definitions.json").read_text())
STABLE = ("executes", "fails_under_reference")
POSE_M = float(DEFS["non_disturbance"]["pose_m"])


def oracle_invalidated(tr):
    p = tr["privileged"]
    return max(p.get("disturbance_after_looks_m") or 0.0, p.get("disturbance_after_view_m") or 0.0) > POSE_M


def usable(tr):
    """A diagnosed refused move that can be scored at all: runtime present, no infrastructure failure, 1a reproduced."""
    return tr["kind"] == "refused_move" and tr.get("runtime") is not None and not tr.get("infrastructure") and \
        tr["runtime"].get("p_same", {}).get("reproduced") is True


def appropriate(core):
    return set(DEFS["appropriate"].get(core or "", []))


def eligible(tr, ref_key=None):
    ref = tr["privileged"].get("reference") or {}
    if ref_key:
        ref = ref.get(ref_key) or {}
    return usable(tr) and not oracle_invalidated(tr) and ref.get("status") in STABLE and bool(appropriate(ref.get("core")))


def success(arm, d, rt, core):
    return bool(d["intervention"] in appropriate(core) and ARMS.executable(d, rt) and (arm == "AR" or d["status"] == "supported"))


def tau_of(tr, mad=False):
    return float(DEFS["tau_mad_m" if mad else "tau_m"][tr["level"]])


def decide_all(traces, mad=False):
    return {id(tr): ARMS.decide(runtime_view(tr), tau_of(tr, mad)) for tr in traces if usable(tr)}


# ------------------------------------------------------------------ bootstrap
def bootstrap_diff(rows, a, b, resamples=None, seed=None, level=None):
    """rows: [(task, {arm: 0/1})]. Share difference a - b over the pooled refusals of task-resampled sets."""
    resamples = resamples or DEFS["bootstrap"]["resamples"]
    seed = DEFS["bootstrap"]["seed"] if seed is None else seed
    level = level or DEFS["bootstrap"]["level"]
    by = defaultdict(list)
    for task, s in rows:
        by[task].append(s[a] - s[b])
    tasks = sorted(by)
    if not tasks:
        return {"n_refusals": 0, "n_tasks": 0, "point": None, "lower": None, "upper": None}
    point = sum(sum(v) for v in by.values()) / sum(len(v) for v in by.values())
    rng, ds = random.Random(seed), []
    for _ in range(resamples):
        pick = [tasks[rng.randrange(len(tasks))] for _ in tasks]
        n = sum(len(by[t]) for t in pick)
        ds.append(sum(sum(by[t]) for t in pick) / n)
    ds.sort()
    lo, hi = ds[int((1 - level) / 2 * resamples)], ds[min(resamples - 1, int((1 + level) / 2 * resamples))]
    return {"n_refusals": sum(len(v) for v in by.values()), "n_tasks": len(tasks), "point": point, "lower": lo, "upper": hi}


# ------------------------------------------------------------------ primary outcome
def primary_rows(traces, mad=False, ref_key=None, keep=lambda tr: True):
    dec = decide_all(traces, mad)
    rows = []
    for tr in traces:
        if not eligible(tr, ref_key) or not keep(tr):
            continue
        ref = tr["privileged"]["reference"]
        ref = ref.get(ref_key) if ref_key else ref
        core = ref["core"]
        rt = runtime_view(tr)
        rows.append((tr["task"], {arm: int(success(arm, d, rt, core)) for arm, d in dec[id(tr)].items()}))
    return rows


def comparisons(rows):
    out = {}
    for a, b in DEFS["comparisons"]:
        out[f"{a}-{b}"] = bootstrap_diff(rows, a, b)
    return out


# ------------------------------------------------------------------ components (§9.3)
def _supported_grounded(trace, d):
    if d["arm"] == "AR" or d["status"] != "supported":
        return False
    return not A.validate(ARMS.to_record(_rec_trace(trace), d, A))


def _rec_trace(tr):
    return {"key": tr["key"], "refusal": tr["refusal"], "task": tr["task"], "runtime": runtime_view(tr),
            "privileged": {"reference": tr["privileged"].get("reference")}}


def wrong_direction(d, core):
    return d["intervention"] == "ACQUIRE_CAPABILITY" or (d["intervention"] == "REVISE_PLAN_BOUND" and core in DEFS["wrong_direction"]["REVISE_PLAN_BOUND"])


def components(traces, dec):
    act = set(DEFS["actionable"])
    out = {}
    base = [tr for tr in traces if usable(tr) and not oracle_invalidated(tr)]
    for arm in DEFS["arms"]:
        c = Counter()
        for tr in base:
            d, rt = dec[id(tr)][arm], runtime_view(tr)
            ref = tr["privileged"].get("reference") or {}
            core, status = ref.get("core"), ref.get("status")
            c["refusals"] += 1
            if d["intervention"] in act:
                c["actionable"] += 1
                c[f"actionable_{d['intervention']}"] += 1
                c["executable"] += ARMS.executable(d, rt)
                c[f"executable_{d['intervention']}"] += ARMS.executable(d, rt)
                c["specific"] += ARMS.specific(d)
                if eligible(tr):
                    c["actionable_on_eligible"] += 1
                    c["correct_on_eligible"] += d["intervention"] in appropriate(core)
                if d["intervention"] == "REOBSERVE_REPLAN":
                    c["recovery_plan_available"] += any(x.get("valid") and (x.get("plan") or {}).get("action") == "SELECT" for x in rt["p_look"] + [rt["p_view"]])
            else:
                if core in ("reference_failed", "unstable", "unavailable") or status not in STABLE:
                    c["safe_abstention"] += 1
                elif eligible(tr):
                    c["abstained_on_eligible"] += 1
            c["supported_grounded"] += _supported_grounded(tr, d)
            c["wrong_direction"] += wrong_direction(d, core)
        n = max(c["actionable"], 1)
        out[arm] = {**dict(c), "correctness": c["correct_on_eligible"] / max(c["actionable_on_eligible"], 1), "executability": c["executable"] / n,
                    "specificity": c["specific"] / n, "coverage": c["actionable"] / max(c["refusals"], 1),
                    "grounding": None if arm == "AR" else c["supported_grounded"] / max(c["refusals"], 1)}
    return out


def attribution(traces, dec):
    out = {}
    for arm in ("A0", "A1", "A2", "A3"):
        c = Counter()
        for tr in traces:
            if not eligible(tr):
                continue
            sup = {h["h"] for h in dec[id(tr)][arm]["hypotheses"] if h["status"] == "supported"}
            core = set((tr["privileged"]["reference"]["core"] or "").split("+"))
            c["n"] += 1
            c["exact"] += sup == core
            c["overlap"] += bool(sup & core)
            c["boundary_vs_bound_separated"] += ("H_boundary" in sup) == ("H_boundary" in core) and ("H_bound" in sup) == ("H_bound" in core)
        out[arm] = dict(c)
    return out


def costs(traces, rows_success):
    tot, n = Counter(), 0
    per_arm = {a: Counter() for a in DEFS["arms"]}
    for tr in traces:
        if not usable(tr):
            continue
        n += 1
        rt = tr["runtime"]
        per = 1 + (rt["e0"]["moves_left"] >= 1)                         # option + make_plan (no make_plan call when no move is left)
        same = per
        look_calls = per * sum(bool(x.get("valid")) for x in rt["p_look"] + [rt["p_view"]])
        relax_calls = per
        per_arm["A1"]["planner_calls"] += same
        per_arm["A2"]["planner_calls"] += same + look_calls
        per_arm["A3"]["planner_calls"] += same + look_calls + relax_calls
        for a in ("A2", "A3"):
            per_arm[a]["looks"] += rt["cost"]["looks"]
            per_arm[a]["overview_steps"] += rt["cost"]["overview_steps"]
        per_arm["A3"]["chain_seconds"] += tr.get("cost_seconds", 0.0)
    out = {}
    for a in DEFS["arms"]:
        s = sum(r[a] for _, r in rows_success)
        out[a] = {**dict(per_arm[a]), "per_refusal": {k: v / max(n, 1) for k, v in per_arm[a].items()},
                  "per_resolved_refusal": {k: (v / s if s else None) for k, v in per_arm[a].items()}, "resolved": s}
    return out


# ------------------------------------------------------------------ qualification
def q_records(traces, dec):
    bad, n = [], 0
    for tr in traces:
        if not usable(tr):
            continue
        for arm in ("A0", "A1", "A2", "A3"):
            r = ARMS.to_record(_rec_trace(tr), dec[id(tr)][arm], A)
            n += 1
            v = A.validate(r)
            if v or "established" in json.dumps(r["runtime"]):
                bad.append({"id": r["id"], "violations": v[:5]})
    return {"records": n, "invalid": bad, "passed": not bad and n > 0}


def score(traces, stage0=None):
    dec = decide_all(traces)
    refused = [tr for tr in traces if tr["kind"] == "refused_move"]
    rows = primary_rows(traces)
    comp = comparisons(rows)
    q1_flips = [f"{tr['key']}#{tr['refusal']}" for tr in refused if tr.get("runtime") and tr["runtime"].get("p_same", {}).get("reproduced") is not True]
    q1_replan = [f"{tr['key']}#{tr['refusal']}" for tr in refused if tr.get("runtime") and tr["runtime"].get("p_same", {}).get("equals_deployed_replan") is False]
    wd = {a: sum(wrong_direction(dec[id(tr)][a], (tr["privileged"].get("reference") or {}).get("core")) for tr in traces if usable(tr) and not oracle_invalidated(tr))
          for a in DEFS["arms"]}
    tasks = {t for t, _ in rows}
    q = {"Q0": bool(stage0 and stage0.get("passed")),
         "Q1": not q1_flips and not q1_replan,
         "Q2": comp["A3-A0"]["lower"] is not None and comp["A3-A0"]["lower"] > 0,
         "Q3": wd["A3"] <= wd["A0"],
         "Q4": q_records(traces, dec)["passed"],
         "Q5": len(rows) >= DEFS["qualification"]["Q5"]["min_refusals"] and len(tasks) >= DEFS["qualification"]["Q5"]["min_tasks"]}
    verdict = "passed" if all(q.values()) else ("insufficient_evidence" if q["Q0"] and q["Q1"] and q["Q4"] and not q["Q5"] else "not_passed")
    refs = Counter((tr["privileged"].get("reference") or {}).get("status", "none") for tr in refused if usable(tr))
    strata = Counter(f"{(tr['privileged'].get('reference') or {}).get('stratum')}/{(tr['privileged'].get('reference') or {}).get('status')}" for tr in refused if usable(tr))
    sens = {
        "tau_mad": comparisons(primary_rows(traces, mad=True, ref_key="mad")) if any("mad" in (tr["privileged"].get("reference") or {}) for tr in traces) else None,
        "majority_reference": comparisons(primary_rows(traces, ref_key="majority")),
        "terminal": comparisons(primary_rows(traces, keep=lambda tr: "terminal" in tr["caller"])),
        "replanned": comparisons(primary_rows(traces, keep=lambda tr: tr["caller"] == "replan")),
        "clearance_stratum": comparisons(primary_rows(traces, keep=lambda tr: tr["privileged"]["reference"].get("stratum") == "clearance")),
        "joint_or_carry_stratum": comparisons(primary_rows(traces, keep=lambda tr: tr["privileged"]["reference"].get("stratum") == "joint_or_carry")),
        "excluding_H_scene": comparisons(primary_rows(traces, keep=lambda tr: "H_scene" not in tr["privileged"]["reference"].get("label", []))),
    }
    noplan = [tr for tr in traces if tr["kind"] == "no_plan" and tr.get("runtime")]
    return {
        "schema": "att2.p2.score.v1", "qualification": q, "verdict": verdict,
        "primary": {"eligible_refusals": len(rows), "tasks": len(tasks), "share": {a: (sum(r[a] for _, r in rows) / len(rows) if rows else None) for a in DEFS["arms"]}},
        "comparisons": comp, "wrong_direction": wd, "q1": {"flips": q1_flips, "replan_mismatch": q1_replan},
        "components": components(traces, dec), "attribution": attribution(traces, dec), "cost": costs(traces, rows),
        "counts": {"diagnosed_refusals": len(refused), "usable": sum(usable(tr) for tr in refused),
                   "infrastructure": sum(bool(tr.get("infrastructure")) for tr in traces), "oracle_invalidated": sum(oracle_invalidated(tr) for tr in refused if usable(tr)),
                   "reference_status": dict(refs), "reference_by_stratum": dict(strata),
                   "p_relax_failed_diagnose": sum(dec[id(tr)]["A3"]["rule"].startswith("A3 all refuse, relaxed replan does not select") for tr in refused if usable(tr)),
                   "H_exec": sum("H_exec" in (tr["privileged"].get("reference") or {}).get("label", []) for tr in refused if usable(tr))},
        "sensitivities": sens,
        "no_plan": {"decisions": len(noplan), "refreshed_plan_selects": sum(any((x.get("plan") or {}).get("action") == "SELECT" for x in tr["runtime"]["p_look"] + [tr["runtime"]["p_view"]] if x.get("valid")) for tr in noplan)},
        "development_only": "the 87 F060 pairs are development data; no generalization claim (§4, §12)",
    }


def load(paths):
    out = []
    for p in paths:
        for line in Path(p).read_text().splitlines():
            if line.strip():
                x = json.loads(line)
                out.extend(x.get("traces", []))
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("traces", nargs="+")
    ap.add_argument("--stage0", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    s0 = json.loads(Path(a.stage0).read_text()) if a.stage0 else None
    Path(a.out).write_text(json.dumps(score(load(a.traces), s0), indent=1, default=float) + "\n")
