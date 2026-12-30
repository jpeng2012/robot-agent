#!/usr/bin/env python3
"""V2-F043: practical household manipulation in RoboCasa (measuring cup: open drawer -> countertop). Protocol, the
held-out run of the frozen scripted pipeline, and its summary. (V1 has unrelated files named f043_*; this is v2_f043_*.)

  uv run python v2_f043_study.py freeze               write docs/v2_f043/protocol.json (refuses to overwrite)
  uv run python v2_f043_study.py expert <seed>        ONE attempt of the frozen V1 pipeline on a held-out seed, real physics, recorded
  uv run python v2_f043_study.py summary              docs/v2_f043/summary.json

The scripted pipeline is the frozen V1 complete-task planner (v1_task_worker.py) run through the V2 recorder
(v2_collect_worker.py), exactly as V2-F004 ran it; both are imported unchanged and their pinned hashes are checked."""
import hashlib
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DOCS, TRACES = ROOT / "docs" / "v2_f043", ROOT / "traces" / "v2" / "f043"
HELD_OUT = (2100, 2199)                                                  # first half of V2's test split: never run by any earlier feature; evaluation only, never training data
OFFICIAL_HORIZON = 750                                                  # RoboCasa's horizon for the task; the frozen pipeline's configuration allows 1,050 (a separate, declared budget)
GATES = {
    "A1_min_extracted_of_attempted": 0.80, "A1_min_extracted_scenes": 20,
    "A1": "Level 1 feasibility (drawer open: grasp and extract): the frozen scripted pipeline completes the extraction in at least 80% of the held-out scenes it attempts (starts moving in) and in at least 20 of the 100 assigned scenes",
    "A2_min_native_of_extracted": 0.60,
    "A2": "Level 2 feasibility (extract and place): RoboCasa's native success check holds in at least 60% of the scenes in which the extraction completed",
    "A": "Gate A passes if A1 passes. A2 decides whether a Level 2 learned composition may be attempted in this milestone: if A2 fails, placement is reported as the blocker and no placement skill is trained",
    "B_min_success": 0.80,
    "B": "atomic reliability, per learned skill required by the highest level whose expert gate passed: success on at least 80% of held-out skill-entry states from which the scripted expert succeeds, with its terminal-effect check "
         "(the skill's own completion predicate, harness-side) and no unhandled safety violation. A skill that has no learned checkpoint and is not trained in this milestone fails Gate B by default",
    "C": "practical composition: only if every required skill passes Gate B; at least one learned multi-skill sequence reaches the level's success predicate on held-out scenes",
    "D": "transition-planning benefit: only if Gate C is reached and genuine handoff conflicts exist in the task; no conflict is constructed for this gate",
    "E": "safety and regression: no monitor or safety-contract change; V2 tests pass; F035-F042 checkpoint and F037-F042 evidence hashes equal their manifests",
    "rule": "gates are evaluated in order; when a prerequisite fails the milestone reports the blocker and the later gates are recorded as not evaluated"}
FAILURES = ["1 environment or reset infeasibility (the pipeline declines before moving: no grasp or approach, no extraction plan, predicted unstable)", "2 perception or object-state estimation", "3 intermediate-goal generation",
            "4 skill-initiation failure (base retreat not recovered)", "5 atomic skill execution (monitor stop or incomplete stage during grasp, extraction or placement)",
            "6 transition incompatibility (extraction complete, placement handover declined)", "7 monitor-triggered stop", "8 incorrect task completion verification"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def protocol():
    prior = json.loads((ROOT / "docs/v2_f004/collection.json").read_text())["summary"]
    return {
        "feature": "V2-F043", "naming": "V1 has unrelated files f043_*; this milestone is v2_f043_* and docs/v2_f043",
        "question": "can the goal-conditioned skill framework support a practical RoboCasa task with atomic skills reliable enough for composition experiments",
        "task": {"environment": "RoboCasa PickPlaceDrawerToCounter, layout 1, style 1, PandaOmron, measuring cup, drawer open at reset (about 0.30 m); 20 Hz; unchanged from V1 / V2-F004",
                 "versions": "RoboCasa 3443cdf3, robosuite 1.5.2, MuJoCo 3.3.1; nothing upgraded", "levels": {"1": "drawer open: grasp and extract the cup", "2": "extract and place on the counter (native success check)",
                                                                                                       "3": "open the drawer first (stretch; not attempted unless Levels 1 and 2 are reliable)"},
                 "success": {"level_1": "the frozen extraction checkpoints all pass (v1_task_worker handover: extraction_complete)", "level_2": "environment _check_success on the 20 verification steps and the final state (frozen)"}},
        "prior_evidence_development": {"source": "docs/v2_f004/collection.json: the same frozen pipeline, real physics, 391 training-split scenes", "attempts": prior["attempts"], "extraction_complete": prior["extraction_complete"]["count"],
                                       "native_success": prior["complete_task_success_not_the_target"], "outcomes": prior["outcome_distribution"],
                                       "reading": "the pipeline declines about two thirds of scenes before moving; where it moves it usually extracts; placement is declined or stopped in most extracted scenes"},
        "expert_run": {"seeds": list(HELD_OUT), "why_these": "first half of V2's test split; no earlier feature ran them; used for evaluation only", "attempts_per_seed": 1, "pipeline": "frozen V1 planner through v2_collect_worker.Collect (unchanged)",
                       "config": json.loads((ROOT / "docs/v1_task/registrations/reg_registration.json").read_text())["config_common"], "image_size": 256,
                       "budget": f"the frozen configuration (total horizon 1,050 steps, 260 reserved for placement); results are also reported against the official {OFFICIAL_HORIZON}-step horizon. No budget is changed",
                       "monitors": "the frozen V1 monitors and stop rules, unchanged"},
        "stage_record": ["start state", "target and achieved hand pose", "object state", "contacts and stops", "tracking error", "joint margin", "steps", "outcome and reason (from the frozen pipeline's trace and result)"],
        "privileged": "the scripted pipeline plans on simulator object and fixture geometry (privileged). Learned skills receive images, the 26-D state, the instruction and the 24-D goal; their goals come from the planner",
        "failure_classes": FAILURES, "gates": GATES,
        "analysis": "counts with Wilson 95% intervals; unconditional (per assigned scene) and conditional (per attempted, per extracted) rates"}


def freeze():
    DOCS.mkdir(parents=True, exist_ok=True)
    p = DOCS / "protocol.json"
    if p.exists():
        sys.exit(f"{p} exists: the protocol is frozen")
    p.write_text(json.dumps(protocol(), indent=1) + "\n")
    print("frozen", sha(p))


def expert(seed):
    """One recorded attempt of the frozen pipeline, as v2_collect.py runs it, on a held-out (test-split) seed."""
    import v1_task
    assert HELD_OUT[0] <= seed <= HELD_OUT[1], "not a held-out seed of this milestone"
    rel = f"traces/v2/f043/expert/seed_{seed}"
    out = ROOT / rel
    reg = json.loads((ROOT / "docs/v1_task/registrations/reg_registration.json").read_text())
    pinned = {**v1_task.frozen(), "v1_task_worker.py": reg["sha256"]["v1_task_worker.py"]}
    bad = [p for p, h in pinned.items() if sha(ROOT / p) != h]
    if bad or (out / "collection.json").exists():
        sys.exit(f"refused: frozen mismatch {bad}, attempt exists {(out / 'collection.json').exists()}")
    out.mkdir(parents=True, exist_ok=True)
    v1_task.WORKER = ROOT / "v2_collect_worker.py"
    cfg = {**reg["config_common"], "out_dir": rel, "grasp_dir": f"{rel}/grasps", "episode_id": f"f043_expert_seed{seed}", "width": 256, "height": 256}
    t0 = time.time()
    r = v1_task.call(seed, "collect", cfg, out / "v1_trace.json", out / "worker.log")
    r["wall_s"] = round(time.time() - t0, 1)
    r["frozen_v1_verified"] = True
    (out / "collection.json").write_text(json.dumps(r, indent=1, default=str))
    print("F043 expert", seed, r.get("n_steps"), json.dumps((r.get("outcome") or {}).get("label")), str(r.get("error", ""))[-600:])

def _wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def _rate(k, n):
    return {"k": int(k), "n": int(n), "rate": (k / n if n else None), "ci95": _wilson(k, n)}


PHASE_STAGE = {"transit": "approach", "pre_grasp": "approach", "descend": "approach", "close": "grasp", "verify": "grasp", "lift_off": "extract", "lift_off_settle": "extract", "level": "extract", "reorient": "extract",
               "withdraw": "extract", "withdraw_lift": "extract", "lift": "extract", "cp_lift": "extract", "cp_extraction": "extract", "carry": "place", "carry_settle": "place", "clear": "place", "place_lower": "place",
               "place_settle": "place", "release": "place", "settle": "place"}


def _stages(trace):
    """Per stage of one executed episode, from the frozen pipeline's own step trace: steps, start and final hand pose,
    final commanded pose, tracking error (commanded vs achieved, time-aligned), joint margin, clearances, contacts."""
    out = {}
    for x in trace:
        s = PHASE_STAGE.get(x["phase"], "other")
        d = out.setdefault(s, {"steps": 0, "phases": [], "start_eef": x["eef"], "pos_err_max_m": 0.0, "te_max_m": 0.0, "rot_err_max_rad": 0.0, "joint_margin_min_rad": 9.0, "arm_clear_min_m": 9.0, "cup_clear_min_m": 9.0,
                                   "robot_fixture_contact_steps": 0, "progress_per_commanded": []})
        d["steps"] += 1
        if x["phase"] not in d["phases"]:
            d["phases"].append(x["phase"])
        d["end_eef"], d["end_cmd"] = x["eef"], x["cmd_pos"]
        d["pos_err_max_m"] = max(d["pos_err_max_m"], x.get("pos_err_m") or 0.0)
        d["te_max_m"] = max(d["te_max_m"], x.get("te_m") or 0.0)
        d["rot_err_max_rad"] = max(d["rot_err_max_rad"], x.get("rot_err_rad") or 0.0)
        d["joint_margin_min_rad"] = min(d["joint_margin_min_rad"], min(x["joint_margins"]))
        d["arm_clear_min_m"] = min(d["arm_clear_min_m"], x["arm_clear_m"])
        if s != "approach" and x.get("cup_clear_m") is not None and x.get("pads"):
            d["cup_clear_min_m"] = min(d["cup_clear_min_m"], x["cup_clear_m"])
        d["robot_fixture_contact_steps"] += bool(x.get("robot_fixture_contacts"))
    for s, d in out.items():
        d["final_pos_err_m"] = float(sum((a - b) ** 2 for a, b in zip(d["end_eef"], d["end_cmd"])) ** 0.5)
        d.pop("progress_per_commanded")
        if d["cup_clear_min_m"] == 9.0:
            d["cup_clear_min_m"] = None
    # measured motion per commanded motion: the achieved hand displacement of each step against the commanded delta
    num = den = 0.0
    for a, b in zip(trace, trace[1:]):
        c = sum(v * v for v in a["action_dpos"]) ** 0.5
        if c > 1e-4:
            num += sum((p - q) ** 2 for p, q in zip(b["eef"], a["eef"])) ** 0.5
            den += c
    return out, (num / den if den else None)


def summary():
    rows = []
    for seed in range(HELD_OUT[0], HELD_OUT[1] + 1):
        f = TRACES / "expert" / f"seed_{seed}" / "collection.json"
        if not f.exists():
            rows.append({"seed": seed, "missing": True})
            continue
        r = json.loads(f.read_text())
        v, oc = r.get("v1_result") or {}, r.get("outcome") or {}
        ho, st = v.get("handover") or {}, v.get("steps") or {}
        row = {"seed": seed, "missing": False, "error": r.get("error"), "n_steps": r.get("n_steps") or 0, "label": oc.get("label"), "failure_stage": oc.get("failure_stage"), "attempted": bool(r.get("n_steps")),
               "extraction_complete": bool(oc.get("extraction_complete")), "native_success": bool(oc.get("success")), "stop": oc.get("stop"), "stages_flags": oc.get("stages"), "placement_declined": ho.get("declined"),
               "placement_started": ho.get("placement_started"), "steps": {k: st.get(k) for k in ("retreat_and_settle", "extraction", "placement", "total")}, "within_official_750": st.get("within_official_750"),
               "remaining_steps_at_handover": ho.get("remaining_steps"), "placement_candidates": [{k: c.get(k) for k in ("dx_m", "ok", "reason", "min_cup_clear_m", "min_arm_clear_m", "min_joint_margin_rad")} for c in (ho.get("clearance_plan") or {}).get("candidates", [])],
               "wall_s": r.get("wall_s")}
        tf = TRACES / "expert" / f"seed_{seed}" / "v1_trace.json"
        if row["attempted"] and tf.exists():
            tr = json.loads(tf.read_text()).get("extraction_trace") or []
            if tr:
                row["stage_record"], row["achieved_per_commanded_motion"] = _stages(tr)
        rows.append(row)
    done = [r for r in rows if not r["missing"] and not r.get("error")]
    att = [r for r in done if r["attempted"]]
    ext = [r for r in done if r["extraction_complete"]]
    nat = [r for r in done if r["native_success"]]

    def cls(r):
        if r["native_success"]:
            return None
        if not r["attempted"]:
            return FAILURES[0]
        if r["failure_stage"] == "retreat":
            return FAILURES[3]
        if r["extraction_complete"] and not r["placement_started"]:
            return FAILURES[5]
        return FAILURES[4]
    agg = lambda rs, stage, key, f: (f([r["stage_record"][stage][key] for r in rs if stage in r.get("stage_record", {}) and r["stage_record"][stage][key] is not None] or [float("nan")]))     # noqa: E731
    med = lambda v: sorted(v)[len(v) // 2]                              # noqa: E731
    stages = {s: {"episodes": int(sum(s in r.get("stage_record", {}) for r in att)), "steps_median": agg(att, s, "steps", med), "steps_max": agg(att, s, "steps", max), "tracking_error_max_m": agg(att, s, "te_max_m", max),
                  "final_pos_err_m_median": agg(att, s, "final_pos_err_m", med), "rot_err_max_rad": agg(att, s, "rot_err_max_rad", max), "joint_margin_min_rad": agg(att, s, "joint_margin_min_rad", min),
                  "arm_clear_min_m": agg(att, s, "arm_clear_min_m", min), "cup_clear_min_m": agg(att, s, "cup_clear_min_m", min), "robot_fixture_contact_steps": agg(att, s, "robot_fixture_contact_steps", sum)}
              for s in ("approach", "grasp", "extract", "place")}
    apc = [r["achieved_per_commanded_motion"] for r in att if r.get("achieved_per_commanded_motion")]
    G = GATES
    a1 = bool(att and len(ext) / len(att) >= G["A1_min_extracted_of_attempted"] and len(ext) >= G["A1_min_extracted_scenes"])
    a2 = bool(ext and len(nat) / len(ext) >= G["A2_min_native_of_extracted"])
    decl = Counter(str(r["placement_declined"])[:60] for r in ext if not r["placement_started"])
    out = {"feature": "V2-F043", "expert": {
        "assigned": len(rows), "missing_or_error": len(rows) - len(done), "attempted": len(att), "declined_before_moving": dict(Counter(r["label"] for r in done if not r["attempted"])),
        "extraction_complete": _rate(len(ext), len(done)), "extraction_of_attempted": _rate(len(ext), len(att)), "native_success": _rate(len(nat), len(done)), "native_of_extracted": _rate(len(nat), len(ext)),
        "extraction_within_750_steps": int(sum(1 for r in ext if (r["steps"]["retreat_and_settle"] or 0) + (r["steps"]["extraction"] or 0) <= OFFICIAL_HORIZON)),
        "native_within_750_steps": int(sum(bool(r["within_official_750"]) for r in nat)), "total_steps_of_successes": sorted(r["steps"]["total"] for r in nat),
        "outcomes": dict(Counter(r["label"] for r in done)), "failure_classes": dict(Counter(cls(r) for r in done if cls(r))), "placement_not_started_reasons": dict(decl),
        "stops": dict(Counter(f"{(r['stop'] or {}).get('phase')}: {str((r['stop'] or {}).get('reason'))[:50]}" for r in done if r["stop"])),
        "stage_record": stages, "achieved_per_commanded_motion_median": med(apc) if apc else None, "wall_s_mean": sum(r["wall_s"] or 0 for r in done) / max(len(done), 1)},
        "gate_results": {"A1_level_1": {"extracted_of_attempted": len(ext) / len(att) if att else None, "extracted_scenes": len(ext), "pass": a1}, "A2_level_2": {"native_of_extracted": len(nat) / len(ext) if ext else None, "pass": a2},
                         "A": {"pass": a1}},
        "rows": rows}
    (DOCS / "summary.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps({k: v for k, v in out["expert"].items()}, indent=1, default=float))
    print(json.dumps(out["gate_results"], indent=1))
    return out


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "freeze":
        freeze()
    elif cmd == "expert":
        expert(int(sys.argv[2]))
    elif cmd == "summary":
        summary()
    else:
        sys.exit(__doc__)
