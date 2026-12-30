#!/usr/bin/env python3
"""V2-F043 skill contracts for the RoboCasa drawer-to-counter task, in F042's SkillContract form. Declarative only: the
monitors and predicates they name are the frozen ones (v2_dataset.RolloutMonitor / ExtractionEvaluator for learned
rollouts; the V1 pipeline's own stop rules for the scripted expert). Nothing here changes a monitor or a threshold.

Each contract adds two fields to F042's: `allowed_contacts` (what the active skill may touch, in which phase) and
`status` (what evidence exists for a learned version of the skill)."""
from dataclasses import dataclass

import v2_dataset as DS
import v2_f042_bench as P

L = DS.MONITOR_LIMITS


@dataclass(frozen=True)
class DrawerSkill:
    contract: P.SkillContract
    allowed_contacts: tuple
    observable_completion: tuple
    status: str


def _c(skill_id, onehot, goal, pre, eff, term, fail, safety, steps):
    return P.SkillContract(skill_id, onehot, "(per skill)", "see status", goal, pre, eff, term, fail, safety, steps)


HARD = (f"joint margin >= {L['joint_margin_rad']} rad", f"arm clearance to fixtures >= {L['arm_clear_m']} m", f"base drift <= {L['base_drift_m']} m", "no robot contact with any fixture")
SKILLS = {
    "open_drawer": DrawerSkill(
        _c("open_drawer", "articulate", {"opening_m": "requested drawer opening"}, ("hand empty", "handle reachable from the base pose"), ("drawer open by the requested distance", "hand empty and clear of the handle"),
           ("opening within tolerance, hand released and retreated",), ("handle lost", "joint or tracking stop", "opening not reached in the budget"), HARD[:1] + ("contact only with the designated handle",), 750),
        ("gripper pads and fingers with the designated drawer handle, while pulling",), ("drawer joint position (privileged in simulation; needs a perception estimate at deployment)",),
        "not learned. V1-F041 has a scripted OpenDrawer skill in a different task class; not validated in this task. Level 3 only"),
    "reach_and_grasp": DrawerSkill(
        _c("reach_and_grasp", "reach_to_grasp", {"hand_pose": "6-D grasp pose on the cup handle (from the planner)"}, ("hand empty", "cup at rest in the open drawer", "pre-grasp pose reached"),
           ("both pads on the cup with the gripper closed", "cup not yet lifted"), ("stable closure for 10 steps, then a 20-step hold",), ("cup moved > 5 mm before the grasp", "no stable closure in 200 steps", "monitor stop"),
           HARD + (f"cup not displaced more than {L['cup_disturb_m']} m before the grasp",), 200),
        ("gripper pads with the cup, in the closing phase",), ("finger opening and pad contact (proprioception, contact); hand pose against the goal",),
        "learned and validated on held-out skill-entry states by earlier milestones: frozen joint_s1000 43/49 and 43/48 stable grasps (docs/v2_f038), F035 checkpoints 43/49 and 45/48"),
    "extract_object": DrawerSkill(
        _c("extract_object", "transport", {"waypoints": "hand poses of the planner's lift-off, levelling, withdraw and lift"}, ("cup held with both pads", "grasp reference recorded"),
           ("cup at least 0.20 m above its resting height", "cup clear of every fixture by the limit", "arm at rest"),
           (f"cup rise >= {DS.EXTRACTION_GOAL['cup_rise_m']} m, clearance >= {DS.EXTRACTION_GOAL['cup_clear_m']} m and joint speed <= {DS.EXTRACTION_GOAL['joint_speed_rad_s']} rad/s for {DS.EXTRACTION_GOAL['hold_steps']} steps",),
           ("in-hand slip", "pad contact lost", "carried-cup clearance below the limit", "tracking or joint stop"),
           HARD + (f"once carried: cup clearance >= {L['cup_clear_m']} m", f"in-hand slip <= {L['slip_m']} m / {L['slip_rad']} rad", f"pad contact not lost for {L['pad_loss_steps']} steps"), 550),
        ("gripper pads with the cup", "the cup with the drawer bottom until lift-off only; no cup contact with the drawer front or the cabinet afterwards"), ("hand pose against each waypoint; pad contact; finger opening",),
        "no validated learned skill. Earlier attempts: F017 3/12, F019 1/12, F022 handoff gate 4/12, F025 learned residual 2/8 against the planner's 8/8"),
    "transport_and_place": DrawerSkill(
        _c("transport_and_place", "place", {"destination_xy": "on the counter", "lateral_offset_m": "chosen by the clearance-aware placement rule"}, ("extraction complete", "placement step reserve available", "a lateral offset passes the clearance prediction"),
           ("cup resting on the counter", "hand open and retreated", "native task success"), ("released, withdrawn, native success check true over the verification steps",),
           ("no lateral offset passes", "step reserve exhausted", "in-hand slip during carry or lowering", "cup tipped or disturbed at release"), HARD + ("cup clearance during carry", "in-hand slip limits"), 300),
        ("gripper pads with the cup until release", "the cup with the counter top at set-down"), ("finger opening; hand height above the counter; native success check (privileged in simulation)",),
        "no learned skill in this environment (the tabletop Skill B was never run here). The scripted placement is itself the weak stage (this milestone, Gate A2)"),
}
LEVELS = {1: ["reach_and_grasp", "extract_object"], 2: ["reach_and_grasp", "extract_object", "transport_and_place"], 3: ["open_drawer", "reach_and_grasp", "extract_object", "transport_and_place"]}
