#!/usr/bin/env python3
"""F035 shared contracts for the second skill of the shared goal-conditioned policy (numpy only; imported by the
simulator worker, the training code and the tests). Nothing in v2_f028_skill.py is changed: the policy contract, the
24-D subgoal vector, the action layout and the reach_to_grasp criteria are F028's.

SKILL INTERFACE (harness side; the same two types for every skill)
  SkillRequest(skill_id, target_object, goal, constraints)   goal: a v2_f028_skill subgoal (make_subgoal)
  SkillResult(success, final_state, failure_reason, metrics)
  The harness owns the request, the completion criteria, the safety monitor and the verdict. The policy receives the
  active skill and subgoal only through the 24-D subgoal vector (and the instruction string).

SKILL B = transport-and-place ("place" in the subgoal's skill one-hot): from a stable grasp, carry the object to a
destination on the support surface, set it down, release and retreat.
  goal vector for Skill B (all parts relative to the current end-effector pose, base frame, as for every skill)
    ee      valid: the end-effector RELEASE pose - the hand pose that puts the grasped object at the destination,
            computed by the harness from the observation at the request (current hand-object offset, destination,
            requested yaw change, support height)
    object  valid: the referenced object's current position (fresh at every observation)
    region  valid: destination centre and tolerance radius
    skill   one-hot "place"
  Reach-to-grasp requests are unchanged (ee valid, object and region absent, one-hot "reach_to_grasp").

GOAL NORMALIZATION CONTRACT goal-norm-floor-v1 (general, applied to every skill)
  The goal pathway z-scores the subgoal vector with F028 training statistics. Sixteen components were constant in all
  earlier data (validity flags, object, region, skill one-hot), so their stored standard deviation is 1e-6 and any
  other value would enter the network multiplied by 1e6 - the defect class F033 found in the state. The contract floors
  the standard deviation per component (GOAL_STD_FLOOR). For every earlier request the floored components equal their
  mean, so the network input is unchanged bit-for-bit; only requests that use the new components differ."""
import dataclasses

import numpy as np

import v2_f028_skill as K

GOAL_LEGACY, GOAL_FLOORED = "goal-norm-legacy-v1", "goal-norm-floor-v1"
# per-component floor of the goal standard deviation: flags and one-hots 1, relative positions 0.1 m, radius 0.05 m;
# the six end-effector components keep F028's statistics (floor 0)
GOAL_STD_FLOOR = np.array([1.0] + [0.0] * 6 + [1.0, 0.1, 0.1, 0.1] + [1.0, 0.1, 0.1, 0.1, 0.05] + [1.0] * 8)
assert GOAL_STD_FLOOR.shape == (K.GOAL_DIM,)

SKILL_IDS = {"reach_to_grasp": "reach_to_grasp", "transport_and_place": "place"}      # request skill_id -> one-hot name
INSTRUCTION_B = "place the red cube at the target location"

# ----------------------------------------------------------------------------------------------- Skill B distribution
DEST_X, DEST_Y = K.CUBE_X, K.CUBE_Y                                     # destinations: the table area F028's objects occupy
HELDOUT_ZONE = ((0.04, 0.12), (0.02, 0.12))                             # destination zone never used in training (x range, y range)
MIN_TRANSPORT_M = 0.08
DEST_YAW = np.radians(30.0)                                             # requested object yaw change, uniform in +-
REGION_RADIUS_M = 0.02
CARRY_PROB, CARRY_LIFT_M, CARRY_SHIFT_M = 0.5, (0.01, 0.06), 0.03       # start variation: the hand already carrying the object
SPLITS = {"expert_validation": (200000, 200999), "train": (210000, 219999), "heldout_scene": (220000, 229999), "heldout_destination": (230000, 239999),
          "responsiveness": (240000, 249999), "offline_heldout": (250000, 250999)}

# Completion criteria of Skill B (harness; fixed before any policy rollout)
PLACE_YAW_TOL_RAD, PLACE_HEIGHT_TOL_M, UPRIGHT_MIN = np.radians(15.0), 0.005, 0.98
LIFT_MIN_M = 0.01                                                       # the object counts as carried once it is this far above its support height
RELEASE_MAX_HEIGHT_M = 0.01                                             # opening the hand with the object higher than this is a premature release
RETREAT_DONE_M = 0.04                                                   # hand this far above the release pose, gripper open: the skill ends
STABLE_HOLD_STEPS, STABLE_MOVE_M = 10, 0.002                            # post-release stability check
WRONG_PLACE_M = 0.05                                                    # deliberate release further than this from the destination: wrong destination
MAX_STEPS_B = 300                                                       # skill time budget (15 s)

# Scripted expert (memoryless feedback law)
PRE_M, LIFT_CLEAR_M, RETREAT_M, PLACE_POS_TOL_M, PLACE_ROT_TOL_RAD, OPENING_M = K.PREGRASP_M, 0.03, 0.08, 0.004, 0.05, 0.002

FAILURES = ["1 transport path or motion failure", "2 object slip or grasp loss", "3 incorrect destination", "4 placement alignment error", "5 premature or delayed release",
            "6 unstable final placement", "7 safety stop", "8 simulator or interface defect"]


@dataclasses.dataclass
class SkillRequest:
    skill_id: str                                                       # key of SKILL_IDS
    target_object: str
    goal: dict                                                          # v2_f028_skill.make_subgoal(...)
    constraints: dict                                                   # completion tolerances and the step budget (harness only; never a policy input)


@dataclasses.dataclass
class SkillResult:
    success: bool
    final_state: dict                                                   # harness world state at the end (robot, object, grasp/contact)
    failure_reason: str | None
    metrics: dict


def split_of(seed):
    for name, (a, b) in SPLITS.items():
        if a <= seed <= b:
            return name
    return K.split_of(seed)


def goal_std(std):
    """Standard deviation the goal pathway divides by under goal-norm-floor-v1 (float32, as stored in the model)."""
    return np.maximum(np.maximum(np.asarray(std, np.float32), np.float32(1e-6)), GOAL_STD_FLOOR.astype(np.float32))


def validate_goal(g):
    """Requests that cannot be a subgoal vector are rejected, not passed to the model."""
    g = np.asarray(g, float)
    if g.shape != (K.GOAL_DIM,) or not np.isfinite(g).all():
        raise ValueError("goal vector: wrong dimension or non-finite")
    if not all(v in (0.0, 1.0) for v in g[[0, 7, 11]]) or sorted(g[16:].tolist()) != [0.0] * 7 + [1.0]:
        raise ValueError("goal vector: validity flags or skill one-hot malformed")
    if np.abs(g[[1, 2, 3, 8, 9, 10, 12, 13, 14]]).max() > 2.0 or np.abs(g[4:7]).max() > np.pi + 1e-6 or not 0.0 <= g[15] <= 0.5:
        raise ValueError("goal vector: geometry out of range")
    return g


def in_zone(xy):
    return bool(HELDOUT_ZONE[0][0] <= xy[0] <= HELDOUT_ZONE[0][1] and HELDOUT_ZONE[1][0] <= xy[1] <= HELDOUT_ZONE[1][1])


def sample_destination(seed, cube_xy, zone=False):
    """Destination for a seed: table position (inside the held-out zone, or outside it), at least MIN_TRANSPORT_M from
    the object's resting position, and a requested yaw change. None if the zone has no such point for this object."""
    r = np.random.default_rng([35, int(seed)])
    lo, hi = (HELDOUT_ZONE[0], HELDOUT_ZONE[1]) if zone else (DEST_X, DEST_Y)
    for _ in range(1000):
        xy = [float(r.uniform(*lo)), float(r.uniform(*hi))]
        if in_zone(xy) == zone and np.linalg.norm(np.asarray(xy) - np.asarray(cube_xy)) >= MIN_TRANSPORT_M:
            return {"seed": int(seed), "xy": xy, "yaw": float(r.uniform(-DEST_YAW, DEST_YAW)), "radius_m": REGION_RADIUS_M}
    return None                                                         # the object rests where no point of the zone is far enough away


def sample_scene(seed, zone=None, dest_seed=None):
    """Skill B scene: F028's scene for the seed (object pose, expert grasp parameters, arm start), a start variation
    (the hand at the grasp, or already carrying the object) and a destination. `zone`: destination inside the held-out
    zone (default: by the seed's split). `dest_seed` replaces only the destination (several destinations from one grasp)."""
    scene = K.sample_scene(seed)
    r = np.random.default_rng([34, int(seed)])
    carry = bool(r.uniform() < CARRY_PROB)
    scene["carry"] = {"lift_m": float(r.uniform(*CARRY_LIFT_M)), "shift_m": [float(r.uniform(-CARRY_SHIFT_M, CARRY_SHIFT_M)), float(r.uniform(-CARRY_SHIFT_M, CARRY_SHIFT_M))]} if carry else None
    zone = split_of(seed) == "heldout_destination" if zone is None else zone
    scene["destination"] = sample_destination(seed if dest_seed is None else dest_seed, scene["cube_xy"], zone)
    return scene


# ------------------------------------------------------------------------------------------------------------- expert
def place_action(g, approach_axis, finger_qpos, joint_vel, finger0):
    """Scripted transport-and-place expert: a memoryless feedback law of the subgoal vector, the release pose's approach
    axis (base frame), the observed finger joints, and the finger opening at the request (`finger0`).
      retreat    fingers open -> straight back along the approach axis, gripper open
      release    at the release pose with the arm settled, or the fingers already opening -> open, hold the pose
      lift       holding, low, and not yet over the destination -> straight up
      transport  holding, lateral or orientation error above the tolerance -> to the pre-place point above the release pose
      descend    otherwise -> to the release pose"""
    rel_p, rel_r, a = np.asarray(g[1:4], float), np.asarray(g[4:7], float), np.asarray(approach_axis, float)
    f = float(np.abs(finger_qpos).mean())
    along = float(rel_p @ a)
    perp = rel_p - along * a
    if f >= K.FINGER_OPEN_M - K.FINGER_CLOSING_MARGIN_M:
        return K._action(K._arm((along - RETREAT_M) * a, np.zeros(3)), -1.0), "retreat"
    if f > finger0 + OPENING_M or (np.linalg.norm(rel_p) < PLACE_POS_TOL_M and np.linalg.norm(rel_r) < PLACE_ROT_TOL_RAD and np.abs(joint_vel).max() < K.SETTLED_RAD_S):
        return K._action(K._arm(rel_p, rel_r, cap=K.DESCEND_CMD), -1.0), "release"
    w = float(np.clip((PRE_M - along) / K.DESCENT_BLEND_M, 0.0, 1.0))
    lat, ang = K.LATERAL_TOL_M + w * (K.DESCENT_LATERAL_TOL_M - K.LATERAL_TOL_M), K.ALIGN_TOL_RAD + w * (K.DESCENT_ALIGN_TOL_RAD - K.ALIGN_TOL_RAD)
    if np.linalg.norm(perp) > lat or np.linalg.norm(rel_r) > ang:
        if along < LIFT_CLEAR_M and np.linalg.norm(perp) > K.DESCENT_LATERAL_TOL_M:
            return K._action(K._arm((along - PRE_M) * a, np.zeros(3)), 1.0), "lift"
        return K._action(K._arm(perp + (along - PRE_M) * a, rel_r), 1.0), "transport"
    return K._action(K._arm(rel_p, rel_r, cap=K.DESCEND_CMD), 1.0), "descend"


# ------------------------------------------------------------------------------------------------------------- outcome
def place_outcome(d):
    """Verdict of one transport-and-place execution from harness measurements (the policy never sees it). Stages are
    judged independently; `success` needs all of them. d: defect, stop, lifted, reached_region_grasped, grasp_lost,
    released, release_height_m, release_xy_err_m, timeout, final_xy_err_m, final_yaw_err_rad, final_height_err_m,
    upright, hand_clear, post_release_move_m, radius_m."""
    r = d["radius_m"]
    placed = bool(d.get("released") and d["final_xy_err_m"] <= r and d["final_yaw_err_rad"] <= PLACE_YAW_TOL_RAD and d["final_height_err_m"] <= PLACE_HEIGHT_TOL_M and d["upright"])
    stages = {"transport": bool(d.get("lifted") and d.get("reached_region_grasped")), "placement": placed, "release": bool(d.get("released") and d.get("hand_clear")),
              "stable": bool(placed and d["post_release_move_m"] <= STABLE_MOVE_M)}
    ok = bool(not d.get("defect") and not d.get("stop") and all(stages.values()))
    if ok:
        cls = None
    elif d.get("defect"):
        cls = FAILURES[7]
    elif d.get("stop"):
        cls = FAILURES[6]
    elif d.get("grasp_lost"):
        cls = FAILURES[1]
    elif not d.get("released"):
        cls = FAILURES[4] if d.get("reached_region_grasped") else FAILURES[0]         # at the destination but never let go: delayed release
    elif d["release_height_m"] > RELEASE_MAX_HEIGHT_M:
        cls = FAILURES[4]
    elif d["release_xy_err_m"] > WRONG_PLACE_M:
        cls = FAILURES[2]
    elif d["release_xy_err_m"] > r or (d["final_xy_err_m"] <= r and d["final_yaw_err_rad"] > PLACE_YAW_TOL_RAD and d["post_release_move_m"] <= STABLE_MOVE_M):
        cls = FAILURES[3]
    elif not stages["release"]:
        cls = FAILURES[4]                                               # opened but the hand never cleared the object within the budget
    else:
        cls = FAILURES[5]
    return {"success": ok, "stages": stages, "failure_class": cls, "reason": None if ok else (f"monitor: {d['stop']}" if d.get("stop") else cls)}
