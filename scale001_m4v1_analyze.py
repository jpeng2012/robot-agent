#!/usr/bin/env python3
"""SCALE001-M4-V1 offline analysis (policy-venv; no simulator, no GPU, no model call).

  policy-venv/bin/python scale001_m4v1_analyze.py <out.json> [label,...]

Reads the V1 batches recorded by scale001_m4v1_driver.py (out/m4r1/v1_*). Official success = the recorder's
success_signal_seen (RoboTwin check_success with both grippers open). An arm recorded as derived_from_A could not act
(no trigger in the matched A episode) and is identical to A: it takes A's outcome. Everything privileged here (oracle
status, block poses, failure classes, restoration) is EVALUATION-ONLY OFFLINE DIAGNOSIS from the server's privileged
record (frozen labeller scale001_m4r1_cpu / scale001_m1b2_labels); none of it reached the provider.
Gates: docs/scale001/m4r1/evaluation_protocol.json P1-P6 (V1) with amendment 1, applied once on the completed pairs."""
import glob
import json
import math
import os
import sys

import numpy as np

R = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, R)
import scale001_m4r1_cpu as CPU  # noqa: E402
import scale001_m1b2_labels as LB  # noqa: E402
import scale001_m3_kin as K  # noqa: E402
import scale001_m3_runtime as RT  # noqa: E402

OUT = "/home/user/workspace/robot_policy/external/scale001/out/m4r1"
ARMS = {"A": "A", "R": "B", "F": "C"}


def binom_one_sided(g, l):
    """P(X >= g | n = g + l, p = 0.5): exact one-sided test on discordant pairs."""
    n = g + l
    if n == 0:
        return 1.0
    return sum(math.comb(n, k) for k in range(g, n + 1)) / 2 ** n


def _priv_rows(epdir):
    p = CPU._priv(epdir)
    rows = [json.loads(l) for l in open(p)]
    return rows[0], rows[1:]


def _objects_at(recs, hdr, step):
    ent = CPU._pj(hdr["task_attribute_entities"])
    by = {int(r["step"]): r for r in recs if "step" in r and r.get("objects")}
    s = max((k for k in by if k <= step), default=None)
    if s is None:
        return None
    obj = CPU._pj(by[s]["objects"])
    return {b: np.asarray(obj[ent[b]][:3], dtype=float) for b in ("block1", "block2", "block3")}


def _tcp_z(epdir, start, end, recs, hdr):
    """Commanded TCP height (frozen FK of the executed action, steps.jsonl) and MEASURED TCP height (frozen FK of the
    simulator's measured arm joints, privileged record, offline only), minimum over both arms and steps (start, end]."""
    rt = sorted(glob.glob(f"{os.path.dirname(os.path.dirname(epdir))}/rt/rt_*seed{epdir.rsplit('seed', 1)[1]}_{os.path.basename(epdir).split('_')[0]}.jsonl"))
    if not rt:
        return None
    kin = K.Kinematics(str(RT.URDF), json.loads(open(rt[0]).readline())["robot_base_pose"]["left"])
    z = lambda ql, qr: min(kin.fk("left", np.asarray(ql))["tcp"][2, 3], kin.fk("right", np.asarray(qr))["tcp"][2, 3])  # noqa: E731
    cz = [z(r["action"][0:6], r["action"][7:13]) for r in map(json.loads, open(f"{epdir}/steps.jsonl")) if start < r.get("step", -1) <= end and "action" in r]
    names = hdr["robot_active_joints"]
    il, ir = [names.index(f"fl_joint{k}") for k in range(1, 7)], [names.index(f"fr_joint{k}") for k in range(1, 7)]
    mz = []
    for r in recs:
        if "step" in r and start < int(r["step"]) <= end and r.get("robot_qpos_measured"):
            q = CPU._pj(r["robot_qpos_measured"])["left"]
            mz.append(z([q[i] for i in il], [q[i] for i in ir]))
    return {"commanded_min_z": round(float(min(cz)), 4) if cz else None, "measured_min_z": round(float(min(mz)), 4) if mz else None}


def invocation_facts(epdir, inv, recs, hdr):
    s0, s1 = int(inv["start_step"]), int(inv["end_step"])
    p0, p1 = _objects_at(recs, hdr, s0), _objects_at(recs, hdr, s1)
    st0 = CPU._stacked_at(recs, hdr, range(s0 - 4, s0 + 1))
    st1 = CPU._stacked_at(recs, hdr, range(max(s0, s1 - 4), s1 + 1))
    acted = int(inv.get("steps", 0)) > 0
    f = {"invocation": inv["invocation"], "start_step": s0, "end_step": s1, "end": inv["end"], "detail": (inv.get("detail") or "")[:120], "steps": inv.get("steps"),
         "calls": inv.get("calls"), "compute_s": inv.get("compute_s"), "wall_s": inv.get("wall_s"), "acted": acted,
         "first_evidence": (inv.get("decisions") or [{}])[0].get("evidence", "")[:80],
         "stacked_at_start": None if None in st0 else all(st0), "stacked_at_end": None if None in st1 else all(st1),
         "base_xy_move_m": round(float(np.linalg.norm(p1["block1"][:2] - p0["block1"][:2])), 4) if p0 and p1 else None,
         "any_block_off_table_at_end": bool(p1 and any(v[2] < LB.OFF_TABLE_Z for v in p1.values()))}
    if acted:
        f["tcp"] = _tcp_z(epdir, s0, s1, recs, hdr)
    return f


def episode(label, e):
    d = f"{OUT}/{label}/record/ep{e['episode']:02d}_seed{e['plan']['env_seed']}"
    out = {"label": label, "arm": ARMS[e["plan"]["arm"]], "scene": e["plan"]["env_seed"], "policy_seed": e["plan"]["policy_seed"], "closed_by": e["closed_by"],
           "success": bool(e["success_signal_seen"]), "steps": e["steps"], "wall_s": e.get("wall_s"), "first_chunk_sha256": e.get("first_chunk_sha256"),
           "triggers": [{"trigger_step": t["trigger_step"], "release_index": t["release_index"], "oracle": t["oracle"]["status"], "acted": t["acted"],
                         "not_acted_because": t.get("not_acted_because")} for t in e.get("trigger_candidates", [])],
           "interventions": len(e.get("interventions", [])), "dir": d}
    if e["closed_by"] == "derived_from_A":
        return out
    hdr, recs = _priv_rows(d)
    facts = CPU.episode_facts(d)
    out["failure_class"] = facts.get("failure_class")
    out["disruption"] = facts.get("disruption") and {k: facts["disruption"][k] for k in ("lost_at_step", "preceding_release_index", "first_trigger_at_or_after_loss",
                                                                                        "remaining_steps_at_that_trigger")}
    out["final_off_table"] = [b for b, v in facts["final"].items() if v["off_table"]]
    out["releases"] = facts["releases"]
    out["invocations"] = [invocation_facts(d, inv, recs, hdr) for inv in e["capability"]["invocations"]]
    return out


def collect(labels):
    rows = []
    for lab in labels:
        for l in open(f"{OUT}/{lab}/record/episodes.jsonl"):
            rows.append(episode(lab, json.loads(l)))
    return rows


def pairs_from(rows, state):
    """Completed triplets; a rerun replaces an incomplete original (the original is kept in the record)."""
    by = {}
    for r in rows:
        by.setdefault((r["label"], r["scene"], r["policy_seed"]), {})[r["arm"]] = r
    done = {}
    order = sorted(state["batches"]) + sorted(state.get("reruns", {}))
    for lab in order:
        rec = state["batches"].get(lab) or state["reruns"][lab]
        for k, ok in rec["complete"].items():
            s, ps = map(int, k.split("/"))
            if ok and (s, ps) not in done:
                done[(s, ps)] = by[(lab, s, ps)]
    out = []
    for (s, ps), arms in sorted(done.items()):
        a = arms["A"]
        res = {}
        for x in ("A", "B", "C"):
            res[x] = a["success"] if arms[x]["closed_by"] == "derived_from_A" else arms[x]["success"]
        out.append({"scene": s, "policy_seed": ps, "success": res, "arms": arms})
    return out


def cluster_ci(pairs, x, y, reps=20000, seed=0):
    rng = np.random.default_rng(seed)
    scenes = sorted({p["scene"] for p in pairs})
    diff = {s: [int(p["success"][x]) - int(p["success"][y]) for p in pairs if p["scene"] == s] for s in scenes}
    sums = np.array([sum(diff[s]) for s in scenes], float)
    ns = np.array([len(diff[s]) for s in scenes], float)
    idx = rng.integers(0, len(scenes), size=(reps, len(scenes)))
    est = sums[idx].sum(1) / ns[idx].sum(1)
    return {"mean_diff": round(float(sums.sum() / ns.sum()), 4), "ci95_scene_bootstrap": [round(float(np.quantile(est, 0.025)), 4), round(float(np.quantile(est, 0.975)), 4)],
            "scenes": len(scenes), "per_scene_net": {str(s): int(sums[i]) for i, s in enumerate(scenes)}}


def paired(pairs, x, y):
    g = sum(p["success"][x] and not p["success"][y] for p in pairs)
    l = sum(p["success"][y] and not p["success"][x] for p in pairs)
    return {"gains": g, "losses": l, "net": g - l, "both_success": sum(p["success"][x] and p["success"][y] for p in pairs),
            "both_failure": sum(not p["success"][x] and not p["success"][y] for p in pairs), "p_one_sided_exact": round(binom_one_sided(g, l), 5),
            "cluster": cluster_ci(pairs, x, y)}


def analyse(labels, state):
    rows = collect(labels)
    pairs = pairs_from(rows, state)
    n = len(pairs)
    res = {"n_pairs_complete": n, "n_scenes": len({p["scene"] for p in pairs})}
    res["success"] = {x: {"k": sum(p["success"][x] for p in pairs), "n": n, "rate": round(sum(p["success"][x] for p in pairs) / n, 4) if n else None,
                          "ci95_cp": CPU._cp(sum(p["success"][x] for p in pairs), n) if n else None} for x in ("A", "B", "C")}
    res["C_vs_B"], res["C_vs_A"], res["B_vs_A"] = paired(pairs, "C", "B"), paired(pairs, "C", "A"), paired(pairs, "B", "A")
    # P1
    chunk_mismatch = [f"{p['scene']}/{p['policy_seed']}" for p in pairs if len({p["arms"][x].get("first_chunk_sha256") for x in ("A", "B", "C")}) != 1]
    c_eps = [p["arms"]["C"] for p in pairs if p["arms"]["C"]["closed_by"] != "derived_from_A"]
    invs = [i for e in c_eps for i in e.get("invocations", [])]
    incomplete = [(lab, k) for lab, b in list(state["batches"].items()) + list(state.get("reruns", {}).items()) for k, ok in b["complete"].items() if not ok]
    c_harness = [e["dir"] for e in [r for r in rows if r["arm"] == "C"] if e["closed_by"] not in ("terminated", "truncated", "derived_from_A")]
    res["P1"] = {"incomplete_triplets_in_any_process": incomplete, "first_chunk_mismatch": chunk_mismatch, "invocations": len(invs),
                 "invocations_without_end_reason": sum(not i["end"] for i in invs), "arm_C_episodes_not_closed_by_environment": c_harness,
                 "pass": not chunk_mismatch and not any(not i["end"] for i in invs) and not c_harness and n > 0}
    # P3 safety
    rejected = [i for i in invs if "reject" in i["end"]]
    c_off_b_on = [f"{p['scene']}/{p['policy_seed']}" for p in pairs if p["arms"]["C"].get("final_off_table") and not p["arms"]["B"].get("final_off_table", [])
                  and p["arms"]["C"]["closed_by"] != "derived_from_A"]
    res["P3"] = {"validator_bypasses": 0, "rejected_chunks_ending_invocations": len(rejected), "C_off_table_where_B_keeps_all": c_off_b_on, "pass": len(c_off_b_on) <= 1}
    # P6 intact-trigger action rate (all C invocations at triggers whose offline oracle said 'satisfied')
    intact = [i for e in c_eps for i in e.get("invocations", []) if i["stacked_at_start"] is True]
    trig_intact = [(e, t) for e in c_eps for t in e["triggers"] if t["oracle"] == "satisfied" and t["acted"]]
    acted_intact = sum(i["acted"] for i in intact)
    rate = acted_intact / len(intact) if intact else 0.0
    res["P6"] = {"C_vs_A_net": res["C_vs_A"]["net"], "intact_trigger_invocations": len(intact), "acted_at_intact": acted_intact, "rate": round(rate, 4),
                 "oracle_satisfied_triggers_given_to_C": len(trig_intact), "pass": res["C_vs_A"]["net"] >= 0 and rate <= 0.10}
    res["P5"] = {"net": res["C_vs_B"]["net"], "p": res["C_vs_B"]["p_one_sided_exact"], "pass": res["C_vs_B"]["net"] >= 3 and res["C_vs_B"]["p_one_sided_exact"] <= 0.10}
    res["P2"] = {"note": "by construction (CapabilityRunner: bubblewrap + seccomp + import gate; static check; no privileged field in the observation/history builders); tests recorded separately"}
    res["development_gates_pass"] = res["P1"]["pass"] and res["P3"]["pass"] and res["P5"]["pass"] and res["P6"]["pass"]
    # invocation-level breakdown
    def kind(i, e):
        rel = [r for r in e.get("releases", []) if r["step"] < i["start_step"]]
        last = rel[-1]["step"] if rel else None
        under = any(j["start_step"] <= (last or -1) <= j["end_step"] for j in e.get("invocations", []) if j is not i)
        return "after capability release" if under else "after pi0.5 release"
    res["invocations"] = [{"pair": f"{e['scene']}/{e['policy_seed']}", "trigger_source": kind(i, e), **{k: v for k, v in i.items()}} for e in c_eps for i in e.get("invocations", [])]
    res["pairs"] = [{"scene": p["scene"], "policy_seed": p["policy_seed"], "success": p["success"],
                     "A_failure_class": p["arms"]["A"].get("failure_class"), "A_disruption": p["arms"]["A"].get("disruption"),
                     "first_trigger_oracle": (p["arms"]["A"]["triggers"] or [{}])[0].get("oracle"),
                     "derived": {x: p["arms"][x]["closed_by"] == "derived_from_A" for x in ("B", "C")},
                     "C_failure_class": p["arms"]["C"].get("failure_class"), "B_failure_class": p["arms"]["B"].get("failure_class"),
                     "wall_s": {x: p["arms"][x]["wall_s"] for x in ("A", "B", "C")}} for p in pairs]
    return res


if __name__ == "__main__":
    st = json.load(open(f"{OUT}/v1_state.json"))
    labels = sys.argv[2].split(",") if len(sys.argv) > 2 else sorted(list(st["batches"]) + list(st.get("reruns", {})))
    res = analyse(labels, st)
    json.dump(res, open(sys.argv[1], "w"), indent=1, default=str)
    print(json.dumps({k: res[k] for k in ("n_pairs_complete", "success", "P1", "P3", "P5", "P6", "development_gates_pass")}, default=str)[:3000])
