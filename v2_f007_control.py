#!/usr/bin/env python3
"""F007: equal-pass training control for the 108-demonstration SmolVLA extraction policy. Summary and classification
against the thresholds predeclared in F006. Evaluation itself is the frozen F006 routine:

  <training env python>  v2_f006_scaling.py eval 108 <checkpoint> docs/v2_f007/open_loop_108_<steps>.json
  <simulator env python> v2_f007_control.py summary docs/v2_f007/summary.json

Reads recorded evaluation results only; runs no simulation and no training."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
IN_SAMPLE_MAX, HELD_OUT_BUDGET_MAX, REFERENCE, BAND = 0.14, 0.317, 0.352, 0.10      # predeclared in docs/robot_agent_v2_f006_findings.md


def classify(in_sample, held_out):
    """Predeclared F006 rule on approach error (arm error over the training action standard deviation)."""
    fit = in_sample <= IN_SAMPLE_MAX
    change = (held_out - REFERENCE) / REFERENCE
    if not fit:
        label = "not fitting adequately"
    elif held_out <= HELD_OUT_BUDGET_MAX:
        label = "budget-limited"
    elif abs(change) <= BAND:
        label = "generalization-limited"
    else:
        label = "mixed: fits in-sample, held-out error outside both predeclared ranges"
    return {"in_sample_approach_error": in_sample, "held_out_approach_error": held_out, "generalization_gap": held_out - in_sample, "in_sample_fits": fit, "held_out_change_from_0.352": change, "classification": label,
            "thresholds": {"in_sample_max": IN_SAMPLE_MAX, "held_out_budget_limited_max": HELD_OUT_BUDGET_MAX, "held_out_reference": REFERENCE, "generalization_limited_band": BAND}}


def row(m):
    ph = m["by_phase_executed_positions"]
    g = m["gripper"]
    return {"arm_error_executed": m["policy"]["executed_positions_0_9"]["arm_error_over_std"], "arm_error_all_positions": m["policy"]["all_positions"]["arm_error_over_std"],
            "by_phase": {k: v["arm_error_over_std"] for k, v in ph.items()}, "displacement_error_mm_10_steps": m["commanded_displacement_error"]["over_10_steps"]["translation_error_mm"]["mean"],
            "rotation_error_mrad_10_steps": m["commanded_displacement_error"]["over_10_steps"]["rotation_error_mrad"]["mean"], "gripper_sign_accuracy_near_switch": g["sign_accuracy_within_10_steps_of_an_expert_switch"],
            "gripper_switch_abs_timing_error_steps": g["predicted_switch_minus_expert_steps"]["abs_mean"], "gripper_switch_within_3_steps": [g["predicted_switch_minus_expert_steps"]["within_3_steps"], g["chunks_with_an_expert_switch"]],
            "gripper_switch_missed": g["switch_missed_or_wrong_start"], "mode_false_base_rate_executed": m["mode"]["false_base_activation_rate_executed_positions"],
            "hold_previous_arm_error_executed": m["baseline_hold_previous_action"]["executed_positions_0_9"]["arm_error_over_std"], "hold_previous_approach": ph["approach"]["hold_previous_arm_error_over_std"],
            "near_transitions": m["near_transitions"]["policy_arm_error_over_std"]}


def summary(out):
    runs = {"108 demos, 20,000 steps (frozen F004)": ROOT / "docs/v2_f006/open_loop_108.json", "54 demos, 20,000 steps (F006)": ROOT / "docs/v2_f006/open_loop_54.json"}
    for p in sorted((ROOT / "docs/v2_f007").glob("open_loop_108_*.json")):
        runs[f"108 demos, {int(p.stem.split('_')[-1]):,} steps (F007 run)"] = p
    tab = {}
    for name, p in runs.items():
        R = json.loads(p.read_text())["sets"]
        tab[name] = {s: row(R[s]) for s in ("held_out_val", "in_sample_27", "outside_54")}
        tab[name]["approach"] = {"held_out": R["held_out_val"]["by_phase_executed_positions"]["approach"]["arm_error_over_std"], "in_sample": R["in_sample_27"]["by_phase_executed_positions"]["approach"]["arm_error_over_std"]}
        tab[name]["approach"]["gap"] = tab[name]["approach"]["held_out"] - tab[name]["approach"]["in_sample"]
    final = next(k for k in tab if "40,000 steps" in k)
    res = {"feature": "V2-F007", "decision": classify(tab[final]["approach"]["in_sample"], tab[final]["approach"]["held_out"]), "decided_on": final, "runs": tab}
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps({"decision": res["decision"], "approach": {k: v["approach"] for k, v in tab.items()}}, indent=1))


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "summary":
        summary(sys.argv[2])
    else:
        sys.exit(__doc__)
