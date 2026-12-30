#!/usr/bin/env python3
"""SCALE001-M2 recovery comparison analysis (declared with the frozen manifest). Scenes are the statistical unit;
policy seeds within a scene are not independent scenes.

  python scale001_m2_analyze.py <out.json>

Per (scene, policy seed) the four arms ran consecutively in one process. Validity: every arm's executed actions must
equal arm A's bitwise up to its first intervention (whole episode if it never intervened); sets that fail are
excluded from paired analysis and reported."""
import glob
import json
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, "/home/user/workspace/robot_policy/robot-agent")
import scale001_m1b2_labels as LB  # noqa: E402

S = "/home/user/workspace/robot_policy/external/scale001/out/m2"
R = "/home/user/workspace/robot_policy/robot-agent"
ARMS = "ABCD"
B = 2000


def load():
    M = json.load(open(f"{R}/docs/scale001/m2/m2_manifest.json"))
    L = json.load(open(f"{S}/ledger.json"))
    rows = []
    for b in M["batches"]:
        label = b["batch"]
        if f"{label}_rerun" in L.get("reruns", {}) and L["reruns"][f"{label}_rerun"]["completed"] == len(b["episodes"]):
            label = f"{label}_rerun"
        f = f"{S}/{label}/record/episodes.jsonl"
        if not glob.glob(f):
            continue
        for e in map(json.loads, open(f)):
            if e["closed_by"] not in ("terminated", "truncated"):
                continue
            d = f"{S}/{label}/record/ep{e['episode']:02d}_seed{e['seed']}"
            acts = np.array([s["action"] for s in map(json.loads, open(f"{d}/steps.jsonl")) if "action" in s])
            P = [json.loads(l) for l in open(f"{S}/{label}/privileged/priv_hanging_mug_seed{e['seed']}_ep{e['episode']:02d}.jsonl")]
            H, recs = P[0], [r for r in P[1:] if "step" in r]
            mug = H["task_attribute_entities"]["mug"]
            zend = recs[-1]["objects"][mug][2]
            rows.append({"scene": e["seed"], "seed_index": e["plan"]["seed_index"], "arm": e["plan"]["arm"], "policy_seed": e["plan"]["policy_seed"], "success": e["success_signal_seen"],
                         "steps": e["steps"], "predictions": e["predictions"], "wall_s": e["wall_s"], "interventions": e["interventions"], "candidates": e["trigger_candidates"],
                         "mug_off_table_at_end": bool(zend < LB.OFF_TABLE_Z), "engaged_at_end": bool(LB.relations("hanging_mug", recs[-1], H).get("engaged")), "_acts": acts,
                         "batch": label})
    return M, L, rows


def prefix_ok(x, a):
    if x["arm"] == "A":
        return True, None
    k = x["interventions"][0]["step"] if x["interventions"] else None
    n = k if k is not None else max(len(x["_acts"]), len(a["_acts"]))
    if k is None and (len(x["_acts"]) != len(a["_acts"])):
        return False, "no intervention but different length"
    if len(x["_acts"]) < n or len(a["_acts"]) < n:
        return False, "shorter than prefix"
    same = bool(np.array_equal(x["_acts"][:n], a["_acts"][:n]))
    return same, None if same else f"first difference at step {int(np.argmax(np.any(x['_acts'][:n] != a['_acts'][:n], axis=1))) + 1}"


def boot_diff(by_scene, arm, rng):
    sc = sorted(by_scene)
    diffs = []
    for _ in range(B):
        pick = rng.choice(len(sc), len(sc))
        xs = [np.mean([s[arm] for s in by_scene[sc[i]]]) - np.mean([s["A"] for s in by_scene[sc[i]]]) for i in pick]
        diffs.append(np.mean(xs))
    return [round(float(np.percentile(diffs, 2.5)), 3), round(float(np.percentile(diffs, 97.5)), 3)]


def main(out):
    M, L, rows = load()
    sets = defaultdict(dict)
    for r in rows:
        sets[(r["scene"], r["seed_index"])][r["arm"]] = r
    valid, invalid = {}, {}
    for k, v in sets.items():
        if set(v) != set(ARMS):
            invalid[f"{k}"] = "incomplete set"
            continue
        bad = {x: prefix_ok(v[x], v["A"]) for x in ARMS}
        if all(ok for ok, _ in bad.values()):
            valid[k] = v
        else:
            invalid[f"{k}"] = {x: why for x, (ok, why) in bad.items() if not ok}
    res = {"n_rows": len(rows), "sets_valid": len(valid), "sets_invalid": invalid, "per_arm": {}, "paired_vs_A": {}, "scene_level": {}, "conditional": {}, "cost": {}}
    by_scene = defaultdict(list)
    for (sc, j), v in valid.items():
        by_scene[sc].append({x: int(v[x]["success"]) for x in ARMS})
    rng = np.random.default_rng(20261202)
    for x in ARMS:
        rs = [v[x] for v in valid.values()]
        succ = [r for r in rs if r["success"]]
        iv = [r for r in rs if r["interventions"]]
        res["per_arm"][x] = {"rollouts": len(rs), "successes": len(succ), "scene_success_k_of_3": {sc: sum(s[x] for s in by_scene[sc]) for sc in sorted(by_scene)},
                             "episodes_with_intervention": len(iv), "interventions_total": sum(len(r["interventions"]) for r in rs),
                             "success_given_intervention": f"{sum(r['success'] for r in iv)}/{len(iv)}",
                             "median_steps_to_success": float(np.median([r["steps"] for r in succ])) if succ else None,
                             "failed_engagements_detected_by_oracle_log": sum(1 for r in rs for c in r["candidates"] if c["oracle"]["status"] == "violated"),
                             "mug_off_table_at_end": sum(r["mug_off_table_at_end"] for r in rs),
                             "mean_predictions": round(float(np.mean([r["predictions"] for r in rs])), 2), "mean_wall_s": round(float(np.mean([r["wall_s"] for r in rs])), 1)}
    for x in "BCD":
        t = {"A_fail_X_succ": 0, "A_succ_X_fail": 0, "both_succ": 0, "both_fail": 0}
        for v in valid.values():
            a, b = v["A"]["success"], v[x]["success"]
            t["both_succ" if a and b else "both_fail" if not a and not b else "A_fail_X_succ" if b else "A_succ_X_fail"] += 1
        diff = np.mean([np.mean([s[x] for s in by_scene[sc]]) - np.mean([s["A"] for s in by_scene[sc]]) for sc in by_scene]) if by_scene else None
        res["paired_vs_A"][x] = {**t, "scene_mean_success_difference": round(float(diff), 3) if diff is not None else None,
                                 "scene_cluster_bootstrap_ci95": boot_diff(by_scene, x, rng) if by_scene else None,
                                 "scenes_better_worse_equal": [sum(np.mean([s[x] for s in by_scene[sc]]) > np.mean([s["A"] for s in by_scene[sc]]) for sc in by_scene),
                                                               sum(np.mean([s[x] for s in by_scene[sc]]) < np.mean([s["A"] for s in by_scene[sc]]) for sc in by_scene),
                                                               sum(np.mean([s[x] for s in by_scene[sc]]) == np.mean([s["A"] for s in by_scene[sc]]) for sc in by_scene)]}
    # conditional: sets whose shared prefix contains an oracle-detected failed engagement (A's first violated candidate)
    cond = []
    for k, v in valid.items():
        fa = next((c for c in v["A"]["candidates"] if c["oracle"]["status"] == "violated"), None)
        if fa is None:
            continue
        cond.append({"set": f"{k[0]}|s{k[1]}", "first_failed_engagement_trigger_step": fa["trigger_step"], "release_step": fa["release_step"],
                     **{f"{x}_success": v[x]["success"] for x in ARMS},
                     **{f"{x}_intervened_at": [i["step"] for i in v[x]["interventions"]] for x in "BCD"},
                     **{f"{x}_later_violations": sum(1 for c in v[x]["candidates"] if c["oracle"]["status"] == "violated" and c["trigger_step"] > fa["trigger_step"]) for x in ARMS}})
    res["conditional"] = {"sets_with_failed_engagement_in_shared_prefix": len(cond),
                          **{f"{x}_success_on_these": f"{sum(c[f'{x}_success'] for c in cond)}/{len(cond)}" for x in ARMS}, "sets": cond,
                          "note": "C and D share A's prefix up to the first oracle trigger, so these are matched failure-prefix comparisons; B may have intervened earlier (blind)"}
    res["remaining_failures"] = [{"set": f"{k[0]}|s{k[1]}", "arm": x, "steps": v[x]["steps"], "interventions": v[x]["interventions"],
                                  "oracle_statuses": [(c["trigger_step"], c["oracle"]["status"], c["acted"]) for c in v[x]["candidates"]],
                                  "mug_off_table_at_end": v[x]["mug_off_table_at_end"], "engaged_at_end": v[x]["engaged_at_end"]}
                                 for k, v in sorted(valid.items()) for x in "CD" if not v[x]["success"]]
    res["rows"] = [{k: v for k, v in r.items() if k != "_acts"} for r in rows]
    json.dump(res, open(out, "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(json.dumps({k: res[k] for k in ("n_rows", "sets_valid", "sets_invalid", "per_arm", "paired_vs_A")}, indent=1, default=str))
    print(json.dumps({k: v for k, v in res["conditional"].items() if k != "sets"}, indent=1))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
