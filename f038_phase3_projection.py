#!/usr/bin/env python3
"""F038 phase 3, protocol revision proj1: evaluation-side observation projection (offline; no sim, no model).

  python f038_phase3_projection.py traces/f038_phase3_v1_proj1

Input: the original, failed Gate 3 run traces/f038_phase3_v1 (results.json and manifest.json, read only, sha-checked).
Output: a separate directory with its own manifest and results; the original result is not modified.

Projection (fixed before evaluation, task- and history-independent; applied to every agent-visible WorldState
before any condition's input is built, so A/B/C, the timeline and the checker all see the same projected states):
  - every pose coordinate (objects and gripper, x/y/z) rounded to POSE_DECIMALS = 3 (1 mm), -0.0 -> 0.0;
  - every other field unchanged: object ids, kinds, visible, confidence, observed_at, t, step, gripper.holding,
    open/inside; nothing is added or removed (WorldState has no simulator-only fields to drop).
It uses no history identity, goal or answer. The plan checker (feasibility, and therefore revision feedback) is run on
the projected current state; execution and grounding stay on the real simulator state (unchanged).
Physical-state equivalence is assessed separately on the raw states with PHYS_TOL = 1 mm.
Task thresholds are unchanged: reach, clearance 0.11, PLACE_TOL 0.02, CHANGE_EPS 0.005, OUTCOME_TOL 0.03.
"""
import json
import math
import sys
from pathlib import Path

import f011c_eval as h
import f033_eval as f33
import f037_phase1 as p1
import f038_phase1 as q1
import f038_phase2 as q2
from robot_agent import plan_check as pc
from robot_agent.skills import PLACE_TOL
from robot_agent.world import WorldState

ROOT = h.ROOT
sha = h.sha
SRC_DIR = ROOT / "traces" / "f038_phase3_v1"
SRC_RESULTS_SHA = "5de35fadd2f0fc69"
SRC_MANIFEST_SHA = "3fde04ac99e5d8d1"
POSE_DECIMALS = 3
PHYS_TOL = 1e-3


def _r(v: float) -> float:
    v = round(v, POSE_DECIMALS)
    return 0.0 if v == 0 else v


def project(s: WorldState) -> WorldState:
    d = s.model_dump(mode="json")
    for o in d["objects"].values():
        o["pose"] = {c: _r(o["pose"][c]) for c in o["pose"]}
    d["gripper"]["pose"] = {c: _r(d["gripper"]["pose"][c]) for c in d["gripper"]["pose"]}
    return WorldState.model_validate(d)


def field_diff(a: WorldState, b: WorldState) -> dict:
    """Every leaf field of two states: numeric |difference|, or 'differs' for non-numeric fields."""
    def leaves(x, pre=""):
        if isinstance(x, dict):
            for k, v in x.items():
                yield from leaves(v, f"{pre}{k}.")
        else:
            yield pre[:-1], x
    la, lb = dict(leaves(a.model_dump(mode="json"))), dict(leaves(b.model_dump(mode="json")))
    out = {}
    for k in sorted(set(la) | set(lb)):
        x, y = la.get(k), lb.get(k)
        if isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(x, bool):
            if x != y:
                out[k] = abs(x - y)
        elif x != y:
            out[k] = "differs"
    return out


def run(out: Path):
    if out.exists():
        sys.exit(f"{out} exists")
    raw = (SRC_DIR / "results.json").read_bytes()
    assert sha(raw).startswith(SRC_RESULTS_SHA), "original gate3 results changed"
    assert sha((SRC_DIR / "manifest.json").read_bytes()).startswith(SRC_MANIFEST_SHA), "original gate3 manifest changed"
    res = json.loads(raw)
    R = res["episodes"]
    S8 = {hid: {p: q2.agent_states(R[f"{hid}/{p}"]["model_facing"])[:q2.N_STATES] for p in q1.POLICIES} for hid in q1.HIST}
    raw8 = {hid: S8[hid]["timeline"] for hid in q1.HIST}
    prj8 = {hid: [project(s) for s in raw8[hid]] for hid in q1.HIST}
    info = R["H1/timeline"]["backend_info"]
    bounds, pcl = tuple(info["reach"]), info["place_clearance"]
    clearance = pcl + PLACE_TOL
    contracts = f33.contracts(bounds, pcl)
    ck, ev = {}, {}
    ck["original_gate3_failed_as_recorded"] = res["acceptance"]["3_final_agent_visible_states_match"] is False and \
        res["acceptance"]["9_current_inputs_identical_no_goal_info"] is False
    # 1. field-by-field H1/H2 comparison of the continuation state (raw), and of every history step
    ev["raw_continuation_field_diff"] = field_diff(raw8["H1"][-1], raw8["H2"][-1])
    ev["raw_max_diff_per_step"] = [max([v for v in field_diff(a, b).values() if isinstance(v, float)] or [0.0])
                                   for a, b in zip(raw8["H1"][1:], raw8["H2"][1:])]
    ck["raw_continuation_non_pose_fields_equal"] = all(".pose." in k for k in ev["raw_continuation_field_diff"]) and \
        all(isinstance(v, float) for v in ev["raw_continuation_field_diff"].values())
    # within-history determinism across the three policy runs (8 states, raw, exact)
    ck["raw_states_identical_across_policies"] = all([s.model_dump(mode="json") for s in S8[hid][p]] == [s.model_dump(mode="json") for s in raw8[hid]]
                                                     for hid in q1.HIST for p in q1.POLICIES)
    # 2. physical-state equivalence (raw, 1 mm), continuation and last history result
    eq_cont = p1.states_equal(raw8["H1"][-1].model_dump(mode="json"), raw8["H2"][-1].model_dump(mode="json"), tol=PHYS_TOL)
    last = {hid: R[f"{hid}/timeline"]["last_history_result_state"] for hid in q1.HIST}
    eq_last = p1.states_equal(last["H1"], last["H2"], tol=PHYS_TOL)
    ev["physical_equivalence"] = {"continuation": list(eq_cont), "last_history_result": list(eq_last), "tol_m": PHYS_TOL}
    ck["physical_equivalence_within_1mm"] = eq_cont[0] and eq_last[0]
    fin = {hid: R[f"{hid}/timeline"]["final_state"] for hid in q1.HIST}
    # identical action feasibility from the two raw continuation states (a fixed plan set, both histories' answers)
    P = lambda ops: pc.parse_plan(json.dumps({"plan": ops}))[0]  # noqa: E731
    plans = {"H1_answer": R["H1/timeline"]["decision"]["plan"], "H2_answer": R["H2/timeline"]["decision"]["plan"],
             "red_only_H1": R["H1/firstlast"]["decision"]["plan"], "red_only_H2": R["H2/firstlast"]["decision"]["plan"],
             "swap_H1": [q1.PK("cube_red"), q1.PX("cube_red", *q1.S), q1.PK("cube_blue"), q1.PX("cube_blue", *q1.A["H1"]), {"op": "finish"}],
             "both_in_target": [q1.PK("cube_red"), q1.PR("cube_red", "target"), q1.PK("cube_blue"), q1.PX("cube_blue", 0.07, 0.20), {"op": "finish"}],
             "out_of_reach": [q1.PK("cube_red"), q1.PX("cube_red", 0.0, 0.33), {"op": "finish"}],
             "clearance": [q1.PK("cube_red"), q1.PX("cube_red", q1.F[0] + 0.05, q1.F[1]), {"op": "finish"}],
             "finish_only": [{"op": "finish"}]}
    feas = {}
    for name, ops in plans.items():
        rr = {}
        for hid in q1.HIST:
            for kind, st in (("raw", raw8[hid][-1]), ("projected", prj8[hid][-1])):
                c = pc.check_plan(P(ops), q1.CHECK_TASK, st, bounds=bounds, clearance=clearance)
                rr[f"{hid}/{kind}"] = [c["valid"], c["failure"] and c["failure"]["code"], c["failure"] and c["failure"]["failed_step"]]
        feas[name] = rr
    ev["feasibility"] = feas
    ck["identical_action_feasibility_raw_and_projected"] = all(len({json.dumps(v) for v in rr.values()}) == 1 for rr in feas.values())
    # 3a. projected-observation equivalence: exact
    ev["projected_continuation_field_diff"] = field_diff(prj8["H1"][-1], prj8["H2"][-1])
    ck["projected_continuation_exactly_equal"] = prj8["H1"][-1] == prj8["H2"][-1] and \
        prj8["H1"][-1].model_dump_json() == prj8["H2"][-1].model_dump_json()
    # boundary margin: distance of each H1/H2 coordinate pair from the nearest rounding boundary (robustness, informative)
    def margins(a, b):
        out = {}
        da, db = a.model_dump(mode="json"), b.model_dump(mode="json")
        for oid in list(da["objects"]) + ["gripper"]:
            pa = (da["objects"][oid] if oid != "gripper" else da["gripper"])["pose"]
            pb = (db["objects"][oid] if oid != "gripper" else db["gripper"])["pose"]
            for c in "xyz":
                q = 10 ** -POSE_DECIMALS
                lo, hi = sorted((pa[c], pb[c]))
                bnd = (math.floor(lo / q + 0.5) + 0.5) * q  # next rounding boundary above lo
                out[f"{oid}.{c}"] = {"h1": pa[c], "h2": pb[c], "straddles": lo < bnd <= hi,
                                     "min_margin_to_boundary": min(abs(lo - bnd), abs(hi - bnd), abs(lo - (bnd - q)), abs(hi - (bnd - q)))}
        return out
    ev["rounding_margins_continuation"] = margins(raw8["H1"][-1], raw8["H2"][-1])
    # 3b. byte-identical current-only inputs and A/B/C messages from projected states
    msgs = {f"{c}/{hid}": q2.planning_message(prj8[hid], c, contracts) for c, hid in q2.RUN_ORDER}
    ck["A_inputs_byte_identical"] = msgs["A/H1"] == msgs["A/H2"]
    ck["B_C_differ_across_histories"] = msgs["B/H1"] != msgs["B/H2"] and msgs["C/H1"] != msgs["C/H2"]
    for hid in q1.HIST:
        a, b, c = msgs[f"A/{hid}"], msgs[f"B/{hid}"], msgs[f"C/{hid}"]
        ck[f"{hid}_templates_equal_outside_history_block"] = q2.history_block(a) == "" and \
            b.replace(q2.history_block(b), "", 1) == c.replace(q2.history_block(c), "", 1) == a
        b_states = [WorldState.model_validate(x) for x in q2.block_json(b)]
        c_tl = q2.block_json(c)
        ck[f"B_{hid}_is_projected_8_states"] = [s.model_dump(mode="json") for s in b_states] == [s.model_dump(mode="json") for s in prj8[hid]]
        ck[f"C_{hid}_equals_timeline_of_B_states"] = c_tl == json.loads(json.dumps(q1.timeline(b_states)))
        # 3c. task information preserved: both facts recoverable from B and from C, within CHANGE_EPS and OUTCOME_TOL
        db, dc = q1.retrieve(q1.timeline(b_states)), q1.retrieve(c_tl)
        err = {"red_start": math.dist(dc["red_start"], q1.A[hid]), "before_pick": math.dist(dc["red_before_first_pick"], q1.S)}
        ev[f"{hid}_projected_retrieval"] = {"from_B": db, "from_C": dc, "err_m": err}
        ck[f"{hid}_facts_recoverable_within_change_eps"] = db == dc and max(err.values()) <= q1.CHANGE_EPS
        # the projected timeline has the same transition structure as the raw one (no event created or lost)
        tl_raw, tl_prj = q1.timeline(raw8[hid]), q1.timeline(prj8[hid])
        ck[f"{hid}_timeline_transitions_preserved"] = {k: [(r["step"], r["held"]) for r in v] for k, v in tl_raw.items()} == \
            {k: [(r["step"], r["held"]) for r in v] for k, v in tl_prj.items()}
        # phase 2 scorer: the gate3 answer plan scores correct on the projected state
        sc = q2.score_ops(P(R[f"{hid}/timeline"]["decision"]["plan"]), hid, prj8[hid][-1], bounds, clearance)
        ck[f"{hid}_scorer_correct_on_projected"] = all(v["correct"] for v in sc["per_object"].values()) and sc["feasible"]
    # 3d. coverage of model-visible fields and error channels
    proj_fields = sorted(project(raw8["H1"][-1]).model_dump(mode="json")["objects"]["cube_red"])
    ev["model_visible_channels"] = {
        "planning_message": "current observation (projected) + history block (B: projected states; C: timeline of projected states)",
        "revision_feedback_format": "parse error text only (no state)",
        "revision_feedback_constraint": "checker output on the projected current state: failed_step, operation (model's own), "
                                        "code, detail, reasons, blockers, state_before_step (predicted from the projected state)",
        "execution_results": "not shown to the model (max_replans 0; any unexpected result ends the episode)",
        "goal_feedback": "none (goal empty; finish never rejected)", "object_fields": proj_fields}
    # feedback reproducibility: identical feedback for both histories from the projected state (format and constraint)
    fb = {}
    for name in ("both_in_target", "out_of_reach", "clearance"):
        f1 = q2.revision_feedback(pc.check_plan(P(plans[name]), q1.CHECK_TASK, prj8["H1"][-1], bounds=bounds, clearance=clearance), None)
        f2 = q2.revision_feedback(pc.check_plan(P(plans[name]), q1.CHECK_TASK, prj8["H2"][-1], bounds=bounds, clearance=clearance), None)
        fr1 = q2.revision_feedback(pc.check_plan(P(plans[name]), q1.CHECK_TASK, raw8["H1"][-1], bounds=bounds, clearance=clearance), None)
        fr2 = q2.revision_feedback(pc.check_plan(P(plans[name]), q1.CHECK_TASK, raw8["H2"][-1], bounds=bounds, clearance=clearance), None)
        fb[name] = {"projected_identical": f1 == f2, "raw_identical": fr1 == fr2}
    ev["feedback_identity"] = fb
    ck["constraint_feedback_identical_across_histories_projected"] = all(v["projected_identical"] for v in fb.values())
    ck["format_feedback_state_free"] = q2.revision_feedback(None, {"status": "json_invalid", "detail": "x"}).count('"x"') <= 1 and \
        "objects" not in q2.revision_feedback(None, {"status": "json_invalid", "detail": "x"})
    # 5. leak scan with positive control
    leaks = [f"{k}: {tok!r}" for k, m in msgs.items() for tok in q2.TOKENS + ["sugar", "ice", "Sugar", "Ice", "robocasa", "kitchen"] if tok in m]
    ck["leak_scan_clean"] = not leaks
    ck["A_has_no_answer_coordinates"] = not q2.text_coords_near(prj8["H1"][-1], [q1.A["H1"], q1.A["H2"], q1.S])
    pos = msgs["A/H1"].replace("Current observation:", "Current observation (unmet: in_region(cube_red, target)) f038_undo layout:")
    ck["leak_scan_positive_control"] = len([t for t in q2.TOKENS if t in pos]) >= 3 and bool(q1.leak_scan({"x": "unmet: ['in_region(']"}, "H1"))
    s_near = project(raw8["H1"][-1]).model_copy(deep=True)
    s_near.objects["cube_blue"].pose.x, s_near.objects["cube_blue"].pose.y = q1.S
    ck["coordinate_scan_positive_control"] = bool(q2.text_coords_near(s_near, [q1.S]))
    fl_att = {"attempt": 0, "feedback": q2.revision_feedback(pc.check_plan(P(plans["H1_answer"][:2] + [q1.PK("cube_blue"), q1.PX("cube_blue", 0.30, 0.0), {"op": "finish"}]),
                                                                          q1.CHECK_TASK, prj8["H1"][-1], bounds=bounds, clearance=clearance), None),
              "scored": {"per_object": {"cube_red": {"destination": [0.3, 0.3]}}}}
    ck["feedback_coordinate_leak_positive_control"] = bool(q2.feedback_leaks([fl_att]))
    # projection is a pure function of the state (no history, goal or answer input)
    ck["projection_idempotent_and_history_free"] = all(project(project(s)) == project(s) for hid in q1.HIST for s in raw8[hid]) and \
        project.__code__.co_argcount == 1
    ev["projected_continuation_state"] = prj8["H1"][-1].model_dump(mode="json")
    man = {"revision": "proj1", "supersedes_nothing": "original gate3 (traces/f038_phase3_v1) is kept unchanged as the failed result",
           "source_results_sha256": sha(raw), "source_manifest_sha256": sha((SRC_DIR / "manifest.json").read_bytes()),
           "projection": {"pose_decimals": POSE_DECIMALS, "rounding": "Python round (half to even), -0.0 -> 0.0",
                          "applies_to": "every agent-visible WorldState before A/B/C inputs, timeline and checker",
                          "unchanged_fields": "ids, kinds, visible, confidence, observed_at, t, step, holding, open/inside"},
           "physical_equivalence_tol_m": PHYS_TOL,
           "unchanged_thresholds": {"reach": list(bounds), "clearance": clearance, "PLACE_TOL": PLACE_TOL,
                                    "CHANGE_EPS": q1.CHANGE_EPS, "OUTCOME_TOL": q1.OUTCOME_TOL},
           "execution": "unchanged: grounding, verify and execution use the raw simulator state",
           "script_sha256": sha(Path(__file__).read_bytes()),
           "source_sha256": {p: sha((ROOT / p).read_bytes()) for p in ("f038_phase1.py", "f038_phase2.py", "f038_phase3.py",
                                                                         "f038_robocasa_worker.py", "f037_phase1.py")}}
    out.mkdir(parents=True)
    (out / "manifest.json").write_text(json.dumps(man, indent=1, default=str))
    (out / "results.json").write_text(json.dumps({"checks": ck, "evidence": ev, "messages_sha256": {k: sha(v.encode()) for k, v in msgs.items()}},
                                                 indent=1, default=str))
    print(json.dumps(ck, indent=1))
    print("raw continuation diff", {k: (f"{v:.2e}" if isinstance(v, float) else v) for k, v in ev["raw_continuation_field_diff"].items()})
    print("projected continuation diff", ev["projected_continuation_field_diff"])
    print("straddles", {k: v for k, v in ev["rounding_margins_continuation"].items() if v["straddles"]})
    print("min margin", min(v["min_margin_to_boundary"] for v in ev["rounding_margins_continuation"].values()))


if __name__ == "__main__":
    run(ROOT / "traces" / Path(sys.argv[1]).name)
