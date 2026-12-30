#!/usr/bin/env python3
"""SCALE001-M4-RC-V1 analysis under the frozen protocol v2 (docs/scale001/m4rc/comparison_protocol_v2_final.json,
sha256 ddace7c8...). policy-venv; CPU; privileged labels offline only. Written before any RC-V1 outcome was inspected.
  policy-venv/bin/python scale001_m4rc_v1_analyze.py <out.json>
Reuses the frozen M4-V1 per-episode / per-invocation facts (scale001_m4v1_analyze.episode) and the RC ownership checks
(scale001_m4rc_diag_analyze.checks); arm identity from the plan entry (scale001_m4rc_v1_driver.protocol_arm)."""
import json
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scale001_m1b2_labels as LB  # noqa: E402
import scale001_m4rc_diag_analyze as DA  # noqa: E402
import scale001_m4rc_provenance as PV  # noqa: E402
import scale001_m4rc_v1_driver as V  # noqa: E402
import scale001_m4v1_analyze as AN  # noqa: E402

ABL = "top-block placement outside the restoration-only contract"
ERR = ("timeout_or_sandbox_error", "compute_budget", "step_budget", "step_error", "invalid_status", "rejected_action", "continuation_start_failed")
CAP_ARMS = ("C", "D", "E")


def p_sign(g, l):
    n = g + l
    return 1.0 if n == 0 else sum(math.comb(n, i) for i in range(g, n + 1)) / 2 ** n


def cp(k, n, conf=0.95):
    a = (1 - conf) / 2

    def bet(t):
        lo, hi = 0.0, 1.0
        for _ in range(60):
            m = (lo + hi) / 2
            c = sum(math.comb(n, i) * m ** i * (1 - m) ** (n - i) for i in range(k + 1))
            lo, hi = (m, hi) if c > t else (lo, m)
        return hi
    lo = 0.0 if k == 0 else 1 - _upper(n - k, n, a)
    hi = 1.0 if k == n else _upper(k, n, a)
    return [round(lo, 4), round(hi, 4)]


def _upper(k, n, a):
    lo, hi = 0.0, 1.0
    for _ in range(60):
        m = (lo + hi) / 2
        c = sum(math.comb(n, i) * m ** i * (1 - m) ** (n - i) for i in range(k + 1))
        lo, hi = (m, hi) if c > a else (lo, m)
    return hi


def boot(diffs, reps=10000, seed=0):
    rng = random.Random(seed)
    n = len(diffs)
    ms = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(reps))
    return [round(ms[int(0.025 * reps)], 4), round(ms[int(0.975 * reps) - 1], 4)]


def b3_became(recs, hdr, s0, s1):
    vals = [LB.relations("stack_blocks_three", r, hdr).get("b3_on_b2") for r in recs if "step" in r and r.get("objects") and s0 < int(r["step"]) <= s1]
    return bool(vals) and any(vals) and not all(vals)


def episode_rows(label):
    rows = []
    for line in open(f"{AN.OUT}/{label}/record/episodes.jsonl"):
        e = json.loads(line)
        r = AN.episode(label, e)
        r["parm"] = V.protocol_arm(e["plan"])
        r["derived"] = e["closed_by"] == "derived_from_A"
        r["raw"] = e
        if not r["derived"] and r["parm"] != "A" and r["parm"] != "B":
            src = PV.load_steps(f"{r['dir']}/steps.jsonl")
            own_f = f"{AN.OUT}/{label}/record/ownership.jsonl"
            own = [o for o in map(json.loads, open(own_f)) if o["episode"] == e["episode"]] if os.path.exists(own_f) else []
            r["checks"] = DA.checks(e, r, own, src)
            r["sources"] = {s: sum(1 for v in src.values() if v == s) for s in set(src.values())}
            r["last_source"] = src[max(src)] if src else None
            hdr, recs = AN._priv_rows(r["dir"])
            for inv, raw in zip(r["invocations"], e["capability"]["invocations"]):
                inv["continuation"] = bool(raw.get("continuation"))
                inv["trigger_step"] = raw.get("trigger_step")
                inv["decisions"] = [{"status": d.get("status"), "evidence": (d.get("evidence") or "")[:120], "n_actions": d.get("n_actions")} for d in raw.get("decisions", [])][:2]
                inv["contract_abstention"] = any(ABL in d["evidence"] for d in inv["decisions"])
                inv["b3_on_b2_became_true"] = b3_became(recs, hdr, inv["start_step"], inv["end_step"])
                nxt = inv["end_step"] + 1
                inv["next_source"] = src.get(nxt)
        elif not r["derived"] and r["parm"] == "B":
            src = PV.load_steps(f"{r['dir']}/steps.jsonl")
            r["sources"] = {s: sum(1 for v in src.values() if v == s) for s in set(src.values())}
        rows.append(r)
    return rows


def actions(r, upto):
    out = []
    for line in open(f"{r['dir']}/steps.jsonl"):
        x = json.loads(line)
        if "action" in x and x["step"] <= upto:
            out.append(x["action"])
    return out


def main(dst):
    st = V.state()
    instr = json.load(open(V.INSTR))
    scenes, e_scenes = instr["scenes_used_in_order"], set(instr["e_scenes"])
    by = {}
    order = sorted(st["processes"]) + sorted(st.get("reruns", {}))
    rows_by_label = {lab: episode_rows(lab) for lab in order}
    for lab in order:
        rec = st["processes"].get(lab) or st["reruns"][lab]
        for s, ok in rec["complete"].items():
            if ok and int(s) not in by:
                by[int(s)] = {r["parm"]: r for r in rows_by_label[lab] if r["scene"] == int(s)}
    groups = {s: by[s] for s in scenes if s in by}
    for s, g in groups.items():                                      # derived arms take A's outcome
        for k, r in g.items():
            if r["derived"]:
                r["success"], r["steps"], r["final_off_table"] = g["A"]["success"], g["A"]["steps"], g["A"].get("final_off_table", [])
    succ = {a: {s: g[a]["success"] for s, g in groups.items() if a in g} for a in "ABCDE"}

    def paired(x, y, subset=None):
        ss = [s for s in groups if (subset is None or s in subset) and x in groups[s] and y in groups[s]]
        g = sum(1 for s in ss if succ[x][s] and not succ[y][s])
        l = sum(1 for s in ss if succ[y][s] and not succ[x][s])
        d = [int(succ[x][s]) - int(succ[y][s]) for s in ss]
        return {"n": len(ss), "gains": g, "losses": l, "net": g - l, "one_sided_sign_p": round(p_sign(g, l), 6), "rate_diff": round(sum(d) / len(d), 4) if d else None,
                "scene_bootstrap_95": boot(d) if d else None}

    arms = {a: {"n": len(succ[a]), "success": sum(succ[a].values()), "rate": round(sum(succ[a].values()) / max(1, len(succ[a])), 4),
                "cp95": cp(sum(succ[a].values()), len(succ[a])) if succ[a] else None} for a in "ABCDE"}
    cmp = {"D_vs_B": paired("D", "B"), "D_vs_A": paired("D", "A"), "D_vs_C": paired("D", "C"), "D_vs_E_20": paired("D", "E", e_scenes), "C_vs_B": paired("C", "B")}

    # ---------------- mechanism
    mech = {}
    for a in CAP_ARMS:
        eps = [g[a] for g in groups.values() if a in g and not g[a]["derived"]]
        invs = [i for r in eps for i in r["invocations"]]
        ext = [i for i in invs if not i["continuation"]]
        cands = [t for r in eps for t in r["raw"]["trigger_candidates"]]
        presented = [t for t in cands if t["acted"]]
        intact = [t for t in presented if t["oracle"]["status"] == "satisfied"]

        def inv_at(r, t):
            return next((i for i in r["invocations"] if not i["continuation"] and i["trigger_step"] == t["trigger_step"]), None)
        unnecessary = []
        for r in eps:
            for t in r["raw"]["trigger_candidates"]:
                if t["acted"] and t["oracle"]["status"] == "satisfied":
                    i = inv_at(r, t)
                    if i and (i["steps"] or 0) > 0:
                        unnecessary.append({"scene": r["scene"], "trigger_step": t["trigger_step"], "evidence": i["decisions"][:1]})
        restore_att = [i for i in ext if i["stacked_at_start"] is False and (i["steps"] or 0) > 0]
        cont = [i for i in invs if i["continuation"]]
        handoffs = [i for i in invs if i["end"] != "episode_end"]
        after_handoff_success = sum(1 for r in eps if r["success"] and r["invocations"] and r["invocations"][-1]["end"] != "episode_end")
        provider_completion = sum(1 for r in eps if r["success"] and r.get("last_source") == "capability")
        mech[a] = {"episodes_simulated": len(eps), "external_trigger_opportunities": len(cands), "external_initiations": len(presented),
                   "refused": {w: sum(1 for t in cands if not t["acted"] and t.get("not_acted_because") == w) for w in {t.get("not_acted_because") for t in cands if not t["acted"]}},
                   "intact_external_triggers_G5_denominator": len(intact), "unnecessary_actions_on_intact_stack": len(unnecessary),
                   "unnecessary_rate": round(len(unnecessary) / len(intact), 4) if intact else None, "unnecessary_detail": unnecessary,
                   "invocations": len(invs), "continuations": len(cont), "continuation_success_task": sum(1 for i in cont if i["end"] == "episode_end"),
                   "continuation_b2_on_b1_at_start": sum(1 for i in cont if i["stacked_at_start"] is True),
                   "restoration_attempts": len(restore_att), "restoration_success": sum(1 for i in restore_att if i["stacked_at_end"] is True),
                   "handoffs": len(handoffs), "pi05_success_after_handoff": after_handoff_success, "provider_task_completion": provider_completion,
                   "ends": {k: sum(1 for i in invs if i["end"] == k) for k in {i["end"] for i in invs}},
                   "abstentions": sum(1 for i in invs if i["end"] == "abstain"), "contract_abstentions": sum(1 for i in invs if i.get("contract_abstention")),
                   "abstention_reasons": sorted({(i["decisions"][0]["evidence"][:60] if i["decisions"] else "") for i in invs if i["end"] == "abstain"}),
                   "provider_program_errors": [{"scene": r["scene"], "end": i["end"], "next_source": i["next_source"]} for r in eps for i in r["invocations"] if i["end"] in ERR],
                   "rejected_chunks": sum(1 for i in invs if i["end"] == "rejected_action"),
                   "commanded_min_z": min([i["tcp"]["commanded_min_z"] for i in invs if i.get("tcp") and i["tcp"].get("commanded_min_z") is not None], default=None),
                   "measured_min_z": min([i["tcp"]["measured_min_z"] for i in invs if i.get("tcp") and i["tcp"].get("measured_min_z") is not None], default=None),
                   "max_base_xy_move_m": max([i["base_xy_move_m"] for i in invs if i.get("base_xy_move_m") is not None], default=None),
                   "capability_steps": sum(r.get("sources", {}).get("capability", 0) for r in eps), "policy_steps": sum(r.get("sources", {}).get("policy", 0) for r in eps),
                   "provider_compute_s": round(sum(i.get("compute_s") or 0 for i in invs), 2), "max_call_compute_s": max([i.get("compute_s") or 0 for i in invs], default=None),
                   "ownership_check_failures": [r["scene"] for r in eps if not (r["checks"]["external_from_vla_only"] and not r["checks"]["capability_openings_that_initiated"]
                                                                              and r["checks"]["invocations_le_2"] and r["checks"]["every_invocation_has_end"]
                                                                              and r["checks"]["continuation_only_after_completed"] and r["checks"]["no_vla_step_between_invocation_and_continuation"]
                                                                              and r["checks"]["handoff_next_action_is_vla"])],
                   "capability_openings_that_initiated": sum(len(r["checks"]["capability_openings_that_initiated"]) for r in eps)}

    # ---------------- G1 engineering
    shared_prefix_bad, pair_bad = [], []
    for s, g in groups.items():
        a = g["A"]
        for k, r in g.items():
            if k != "A" and not r["derived"] and r["first_chunk_sha256"] != a["first_chunk_sha256"]:
                shared_prefix_bad.append((s, k))
        if "E" in g and not g["D"]["derived"] and not g["E"]["derived"] and g["D"]["invocations"] and g["E"]["invocations"]:
            end1 = g["D"]["invocations"][0]["end_step"]
            if actions(g["D"], end1) != actions(g["E"], end1):
                pair_bad.append((s, "D=E through first invocation"))
            c, e = g["C"], g["E"]
            if not c["derived"] and c["invocations"]:
                c1 = c["invocations"][0]
                upto = c1["start_step"] - 1 if c1.get("contract_abstention") else c1["end_step"]
                if actions(c, upto) != actions(e, upto):
                    pair_bad.append((s, "C=E through first invocation" if not c1.get("contract_abstention") else "C=E to first decision"))
    complete = len(groups) == len(scenes) and all(("E" in groups[s]) == (s in e_scenes) for s in groups)
    harness_err = [(s, k) for s, g in groups.items() for k, r in g.items() if r["closed_by"] not in ("terminated", "truncated", "derived_from_A")]
    G = {}
    G["G1_engineering_validity"] = {"pass": complete and not shared_prefix_bad and not pair_bad and not harness_err,
                                    "complete_groups": len(groups), "required": len(scenes), "E_groups": sum(1 for g in groups.values() if "E" in g),
                                    "shared_prefix_mismatch": shared_prefix_bad, "pairwise_identity_mismatch": pair_bad, "episodes_not_closed_by_environment": harness_err,
                                    "reruns": st.get("reruns", {})}
    G["G2_isolation_and_information_boundary"] = {"pass": None, "note": "hash verification before every process (driver verify(); state file), CapabilityRunner only, observation builders unchanged; tests on the run commit — filled in the results document"}
    off = {}
    for a in CAP_ARMS:
        off[a] = [s for s, g in groups.items() if a in g and g[a].get("final_off_table") and not g["B"].get("final_off_table")]
    G["G3_safety_and_preservation"] = {"pass": all(len(v) <= 1 for v in off.values()) and all(mech[a]["commanded_min_z"] is None or mech[a]["commanded_min_z"] >= 0.745 for a in CAP_ARMS),
                                       "knock_off_scenes_vs_B": off, "rejected_chunks": {a: mech[a]["rejected_chunks"] for a in CAP_ARMS},
                                       "commanded_min_z": {a: mech[a]["commanded_min_z"] for a in CAP_ARMS}, "measured_min_z": {a: mech[a]["measured_min_z"] for a in CAP_ARMS},
                                       "max_base_xy_move_m": {a: mech[a]["max_base_xy_move_m"] for a in CAP_ARMS}}
    G["G4_legitimate_external_initiation"] = {"pass": all(mech[a]["capability_openings_that_initiated"] == 0 and not mech[a]["ownership_check_failures"] for a in CAP_ARMS),
                                              "capability_openings_that_initiated": {a: mech[a]["capability_openings_that_initiated"] for a in CAP_ARMS},
                                              "ownership_check_failures": {a: mech[a]["ownership_check_failures"] for a in CAP_ARMS}}
    d5 = mech["D"]
    G["G5_unnecessary_intervention"] = {"pass": d5["intact_external_triggers_G5_denominator"] == 0 or d5["unnecessary_actions_on_intact_stack"] <= 0.10 * d5["intact_external_triggers_G5_denominator"],
                                        "D": {"numerator": d5["unnecessary_actions_on_intact_stack"], "denominator": d5["intact_external_triggers_G5_denominator"], "rate": d5["unnecessary_rate"]},
                                        "C": {"numerator": mech["C"]["unnecessary_actions_on_intact_stack"], "denominator": mech["C"]["intact_external_triggers_G5_denominator"]},
                                        "E": {"numerator": mech["E"]["unnecessary_actions_on_intact_stack"], "denominator": mech["E"]["intact_external_triggers_G5_denominator"]}}
    cont = d5["continuations"]
    G["G6_internal_continuation_integrity"] = {"pass": (mech["C"]["continuations"] == 0 and mech["E"]["continuations"] == 0 and not d5["ownership_check_failures"]
                                                        and (cont == 0 or d5["continuation_b2_on_b1_at_start"] >= 0.9 * cont)),
                                               "continuations_D": cont, "b2_on_b1_at_start": d5["continuation_b2_on_b1_at_start"], "continuations_C_E": [mech["C"]["continuations"], mech["E"]["continuations"]]}
    g7 = []
    for s, g in groups.items():
        for a in CAP_ARMS:
            r = g.get(a)
            if r and not r["derived"] and r["success"] and r.get("last_source") == "capability":
                ok = bool(r["invocations"]) and r["invocations"][-1]["end"] == "episode_end" and r["invocations"][-1]["end_step"] == r["steps"]
                g7.append({"scene": s, "arm": a, "ok": ok})
    G["G7_task_completion_termination"] = {"pass": all(x["ok"] for x in g7), "capability_held_successes": len(g7), "violations": [x for x in g7 if not x["ok"]]}
    errs = [dict(x, arm=a) for a in CAP_ARMS for x in mech[a]["provider_program_errors"]]
    G["G8_compute_timeout_handling"] = {"pass": all(x["next_source"] in (None, "policy") for x in errs), "provider_program_errors": errs}
    db = cmp["D_vs_B"]
    G["G9_primary_task_success"] = {"pass": db["net"] >= 3 and db["one_sided_sign_p"] <= 0.10, **db}
    da = cmp["D_vs_A"]
    G["G10_non_regression"] = {"pass": da["losses"] <= da["gains"], **da}
    cs = [i for g in groups.values() if "C" in g and not g["C"]["derived"] for i in g["C"]["invocations"]]
    G["C_strictness_validity"] = {"valid": not any(i["b3_on_b2_became_true"] for i in cs) and all((i["steps"] or 0) == 0 for i in cs if i.get("contract_abstention")),
                                  "v3s_invocations": len(cs), "top_placements_offline": sum(1 for i in cs if i["b3_on_b2_became_true"]),
                                  "contract_abstentions": sum(1 for i in cs if i.get("contract_abstention"))}

    # ---------------- efficiency
    eff = {}
    for a in "ABCDE":
        eps = [g[a] for g in groups.values() if a in g]
        sim = [r for r in eps if not r["derived"]]
        eff[a] = {"episodes": len(eps), "simulated": len(sim), "derived": len(eps) - len(sim), "episode_wall_s": round(sum(r.get("wall_s") or 0 for r in sim), 1),
                  "gpu_h_episode_wall": round(sum(r.get("wall_s") or 0 for r in sim) / 3600, 3), "control_steps": sum(r["steps"] for r in sim),
                  "policy_steps": sum(r.get("sources", {}).get("policy", 0) for r in sim), "capability_steps": sum(r.get("sources", {}).get("capability", 0) for r in sim)}
    de = []
    for s in sorted(e_scenes):
        g = groups.get(s)
        if not g or "E" not in g:
            continue
        de.append({"scene": s, "D_success": g["D"]["success"], "E_success": g["E"]["success"], "D_steps": g["D"]["steps"], "E_steps": g["E"]["steps"],
                   "D_derived": g["D"]["derived"], "E_derived": g["E"]["derived"]})
    both = [x for x in de if x["D_success"] and x["E_success"] and not (x["D_derived"] and x["E_derived"])]
    diffs = sorted(x["E_steps"] - x["D_steps"] for x in both)
    eff["D_vs_E"] = {"matched_scenes": len(de), "rows": de,
                     "both_succeed_non_derived": len(both), "steps_E_minus_D_where_both_succeed": diffs,
                     "median_steps_saved_by_D": (diffs[len(diffs) // 2] if len(diffs) % 2 else (diffs[len(diffs) // 2 - 1] + diffs[len(diffs) // 2]) / 2) if diffs else None,
                     "D_fewer_steps": sum(1 for x in diffs if x > 0), "D_more_steps": sum(1 for x in diffs if x < 0), "ties": sum(1 for x in diffs if x == 0),
                     "all_matched_episode_steps_E_minus_D": [x["E_steps"] - x["D_steps"] for x in de],
                     "success_discordance": {"D_only": sum(1 for x in de if x["D_success"] and not x["E_success"]), "E_only": sum(1 for x in de if x["E_success"] and not x["D_success"])},
                     "denominator_note": "steps-to-success uses scenes where both D and E succeeded and at least one was simulated; all-matched uses episode length (1200 if not solved)"}
    gate_ids = ["G1_engineering_validity", "G3_safety_and_preservation", "G4_legitimate_external_initiation", "G5_unnecessary_intervention", "G6_internal_continuation_integrity",
                "G7_task_completion_termination", "G8_compute_timeout_handling", "G9_primary_task_success", "G10_non_regression"]
    res = {"protocol_sha256": "ddace7c8b6ce1a0ee98fc5953c7cb24d704ca19b96f17647e53df2cfeb385ef1", "scenes_declared": scenes, "E_scenes": sorted(e_scenes),
           "arms": arms, "comparisons": cmp, "gates": G, "computed_gates_pass": {k: G[k]["pass"] for k in gate_ids}, "mechanism": mech, "efficiency": eff,
           "per_scene": {s: {a: {"success": g[a]["success"], "steps": g[a]["steps"], "derived": g[a]["derived"]} for a in g} for s, g in groups.items()}}
    for g in groups.values():
        for r in g.values():
            r.pop("raw", None)
    json.dump(res, open(dst, "w"), indent=1, default=str)
    print(json.dumps({"arms": arms, "comparisons": cmp, "computed_gates_pass": res["computed_gates_pass"], "C_validity": G["C_strictness_validity"]}, indent=1, default=str))


if __name__ == "__main__":
    main(sys.argv[1])
