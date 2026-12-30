"""ATT3-P1b preparation: offline capability-gap analysis of the 15 refusals P1a left unresolved (CPU only, read-only).

Inputs (archives only; nothing is executed, no simulator, no model call):
  ../p1a/attempt2/outputs/w*_P1A.jsonl        P1a attempt-2 rows (runtime decision view e0 and probes, per-arm runs)
  ../p1a/attempt2/outputs/addendum_report.json P1a earliest-mechanism classification
  ../p0_analysis.json                          ATT3-P0 offline decomposition (privileged: true-scene checks)

Evidence levels (as in att2p2_arms): E0/E1 = what the deployed system observed or computed at run time on its own
estimate (`runtime`), including the diagnostic-only relaxed-bound replan P_relax, which is NOT deployable because it
relaxes the safety bound; E2 = privileged (simulator truth, P0 labels). E2 fields are reported in a separate block and
never feed the run-time groups.

Output: p1b_gap_analysis.json (per case, groups, overlap). Run: python p1b_gap_analysis.py
"""
import glob
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
P1A = HERE.parent / "p1a" / "attempt2" / "outputs"
TAU_M = 0.006028417526344596      # tau: the look-to-look estimate-change prior (p2_definitions.json), used as the
                                  # P_relax step on the planning-only BODY_GAP_M (0.010). It is NOT the deployed clearance.


def rows():
    out = {}
    for f in sorted(glob.glob(str(P1A / "w*_P1A.jsonl"))):
        for line in open(f):
            r = json.loads(line)
            out[r["key"]] = r
    return out


def runtime_view(r):
    """E0/E1 evidence at the refusal S (deployable inputs plus the diagnostic-only relaxed replan)."""
    rt = r["branches"]["refusal"]["runtime"]
    e0, s = rt["e0"], rt["e0"]["sensitivity"]
    b = s.get("clearance_binding") or {}
    relax_j = s.get("relax_joint_rad")
    if s.get("blocking") == ["joint_margin"]:
        check, deficit = "joint", relax_j
    else:
        check, deficit = b.get("phase"), s.get("relax_clearance_m")
    neighbour = b.get("neighbour")
    return {
        "refused_object": e0["object"], "moves_left": e0["moves_left"], "goals_S": r["branches"]["goals_S"],
        "blocking_bound": s.get("blocking"), "binding_phase": check,
        # deficit: how far the best candidate's binding check is from passing (v2_f060.clear_slack / att2_evidence).
        # part "body": shortfall against r_i + r_j + BODY_GAP_M (planning-only constant), i.e. no modelled overlap while
        # the deficit is below 10 mm; part "hand": the neighbour's circumscribed disk intrudes this far into the modelled
        # open-hand rectangle (FINGER_REACH_M, HAND_HALF_M: physical hand geometry, safety-critical in d2_margin_audit).
        "deficit": deficit, "deficit_unit": "rad" if check == "joint" else "m",
        "binding_part": b.get("part"),
        "binding_neighbour": neighbour, "neighbour_is_extra": neighbour == "extra",
        "candidates_checked": s.get("candidates"),
        "same_estimate_replan": rt["p_same"]["replan"]["action"],
        "relook_replans": [(q.get("plan") or {}).get("action") for q in rt.get("p_look") or []],
        "overview_replan": (rt.get("p_view") or {}).get("plan", {}).get("action") if (rt.get("p_view") or {}).get("valid") else "invalid",
        "relaxed_bound_replan_diagnostic_only": (rt.get("p_relax") or {}).get("plan", {}).get("action"),
    }


def arms_view(r):
    ref = r["branches"]["refusal"]["runs"]
    out = {}
    for a in ("C1", "C2", "B1", "B3", "B13"):
        runs = ref.get(a) or {}
        x = runs.get("1") or {}
        d = x.get("decision") or {}
        p = d.get("plan") or {}
        out[a] = {"action": p.get("action"), "reason": p.get("reason"),
                  "ends": sorted({runs[i]["end"] for i in runs}),
                  "goals_end": [runs[i].get("goals_end") for i in sorted(runs)],
                  "b1_after": (d.get("b1") or {}).get("after")}
    return out


def groups(rv, arms, mech):
    """Run-time (E0/E1) groups. Each is a statement about the deployed model on its own estimate."""
    g = []
    if mech == "execution failure":
        g.append("EXEC: a library plan exists; execution completes in some repeats only")
    elif rv["relaxed_bound_replan_diagnostic_only"] == "SELECT":
        g.append("MARGIN: a full plan exists on the same estimate only if the planning-only bounds are relaxed by one step (diagnostic P_relax)")
    else:
        g.append("STRUCTURAL: no full plan within the move bound even with the planning-only bounds relaxed")
    if rv["binding_phase"] == "grasp":
        g.append("GRASP-CLEARANCE")
    elif rv["binding_phase"] == "place":
        g.append("PLACE-CLEARANCE")
    elif rv["binding_phase"] == "joint":
        g.append("JOINT-MARGIN")
    if rv["binding_part"] == "hand":
        mm = rv["deficit"] * 1000
        g.append("HAND-INTRUSION" + ("-LARGE" if mm >= 10 else "-SMALL") +
                 f": the neighbour's modelled disk intrudes {mm:.1f} mm into the modelled open-hand rectangle (no constant may be relaxed)")
    elif rv["binding_part"] == "body":
        g.append(f"BODY-GAP: centre distance short of the planning-only body gap by {rv['deficit'] * 1000:.1f} mm (no modelled overlap)")
    if any(a == "SELECT" for a in rv["relook_replans"] + [rv["overview_replan"]]):
        g.append("RELOOK-CHANGES-DECISION")
    b13 = arms["B13"]
    if b13["action"] == "SELECT" and (b13["b1_after"] or {}).get("dead_end"):
        g.append("PARTIAL-DEAD-END")
    return g


def privileged_view(p0row, strata):
    """E2: offline only. Never an input to a decision or to the run-time groups above."""
    if p0row is None:
        return None
    return {"p0_label": p0row["label"], "p0_mechanism_stratum": strata["mechanism"],
            "true_scene_replan_B2": p0row["B2"]["action"], "true_scene_accepts_refused_move": p0row["truth_accepts_move"],
            "scripted_reference_executes_refused_move": p0row["reference_executes_move"],
            "slack_moves_true": p0row["slack_moves"], "buffers_admissible": p0row["buffers_admissible"],
            "est_error_m": strata["est_error_m"], "size_bias_mm": strata["size_bias_mm"],
            "note": "P0 rows come from the P2 capture of the same refusal; P1a re-captured S, so states are matched by "
                    "caller, object and moves, not identical"}


def main():
    R = rows()
    add = json.load(open(P1A / "addendum_report.json"))["earliest_limiting_mechanism"]["per_refusal"]
    p0 = {x["key"]: x for x in json.load(open(HERE.parent / "p0_analysis.json"))["part1_rows"]}
    cases = {}
    for k, r in sorted(R.items()):
        mech = add[k]["mechanism"]
        if mech is None:
            continue                      # resolved by C2 or B3/B13 in P1a
        rv, arms = runtime_view(r), arms_view(r)
        cases[k] = {"p1a_earliest_mechanism": mech, "runtime": rv, "arms": arms, "groups": groups(rv, arms, mech),
                    "privileged": privileged_view(p0.get(k), r["target"]["strata"])}
    tags = sorted({t.split(":")[0] for c in cases.values() for t in c["groups"]} |
                  {"P1A:" + c["p1a_earliest_mechanism"] for c in cases.values()})

    def has(c, t):
        return ("P1A:" + c["p1a_earliest_mechanism"]) == t or any(g.split(":")[0] == t for g in c["groups"])
    members = {t: sorted(k for k, c in cases.items() if has(c, t)) for t in tags}
    overlap = {a: {b: len(set(members[a]) & set(members[b])) for b in tags} for a in tags}
    out = {"schema": "att3.p1b.gap_analysis.v1", "tau_m": TAU_M, "n_unresolved": len(cases),
           "members": members, "overlap": overlap, "cases": cases}
    (HERE / "p1b_gap_analysis.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    for t in tags:
        print(f"{t:22s} {len(members[t]):2d}  {', '.join(m.split('@')[0].split('_', 1)[1] for m in members[t])}")


if __name__ == "__main__":
    main()
