#!/usr/bin/env python3
"""F028 shared contracts for the goal-conditioned skill policy (numpy only; imported by the simulator worker, the
training code and the tests).

POLICY CONTRACT (one shared policy for every skill)
  inputs   images    three RGB cameras, 256 x 256, the frame rendered at observation time t
           state     26-D proprioception in the robot base frame (v2_dataset.base_frame_state), observation time t
           history   optional; N_OBS_STEPS = 1 in F028. Contract for later use: frames t-k..t, padded at an episode or
                     skill start by repeating the first observation (never by a later one)
           language  instruction string
           subgoal   GOAL_DIM-D vector (goal_vector), recomputed from the observation of time t
           context   active skill as a one-hot inside the subgoal vector
  output   CHUNK future environment actions a[t : t + CHUNK] in the V2 12-D layout (v2_dataset.ACTION_LAYOUT); the first
           EXEC_CHUNK are executed before the next inference. No controller or task logic inside the policy.

SUBGOAL (task independent; the harness owns the skill identifier and the completion criteria)
  ee_pose       desired end-effector (grip site) pose in the robot base frame, or None
  object        position of the referenced object in the base frame, or None        (not provided to the policy in F028)
  region        centre and radius of a target region in the base frame, or None    (not used in F028)
  skill         one of SKILLS
Every geometric part enters the policy RELATIVE to the current end-effector pose and with a validity flag, so that
parts can be absent and so that the same vector serves reaching, transport and placement skills.

FRAMES  base frame = robot base (x, y, yaw); heights are world heights (as the 26-D state). Positions in metres.
        Relative rotation = rotation vector of R_goal R_eef^T (left-multiplied, base-frame axes, radians, angle in
        [0, pi]) - the same convention as the arm's operational-space rotation command.
ACTION  arm 0-5: operational-space delta in the base frame, +-1 = 0.05 m / 0.5 rad per step; gripper 6: -1 open,
        +1 close; base 7-9 and torso 10: zero in this skill; mode 11: -1 (arm control). Control rate 20 Hz."""
import numpy as np

import v2_dataset as DS

FPS, CHUNK, EXEC_CHUNK, N_OBS_STEPS = 20, 50, 10, 1
ACTION_LAYOUT = DS.ACTION_LAYOUT
ARM_SCALE = DS.ARM_OUTPUT_MAX                                           # 0.05 m, 0.5 rad per unit of arm action
SKILLS = ["reach_to_grasp", "transport", "place", "articulate", "release", "reserved_5", "reserved_6", "reserved_7"]
GOAL_NAMES = (["ee_valid", "ee_dx", "ee_dy", "ee_dz", "ee_rx", "ee_ry", "ee_rz", "obj_valid", "obj_dx", "obj_dy", "obj_dz",
               "region_valid", "region_dx", "region_dy", "region_dz", "region_radius"] + [f"skill_{s}" for s in SKILLS])
GOAL_DIM = len(GOAL_NAMES)                                              # 24
INSTRUCTION = "grasp the red cube at the target pose"
CAMERAS = {"agentview": "observation.images.camera1", "sideview": "observation.images.camera2", "robot0_eye_in_hand": "observation.images.camera3"}
IMAGE_HW = (256, 256)

# Completion criteria of reach_to_grasp (kept by the harness, not by the policy). Fixed before any policy rollout.
GOAL_POS_TOL_M, GOAL_ROT_TOL_RAD = 0.010, np.radians(10.0)              # end-effector pose at stable closure vs the subgoal
STABLE_GRASP_STEPS = 10                                                 # both pads on the object, gripper commanded closed
RETENTION_LIFT_M, RETENTION_MIN_RISE_M, RETENTION_HOLD_STEPS = 0.06, 0.04, 10   # harness retention test after the skill
SLIP_M = 0.010                                                          # object motion in the hand during the test (frozen V1 value)
MAX_STEPS = 200                                                         # skill time budget (10 s)
# Harness safety monitor (new environment; the joint margin is the frozen V1 value).
MONITOR = {"joint_margin_rad": DS.ROLLOUT_LIMITS["joint_margin_rad"], "workspace_xy_m": 0.45, "workspace_z_m": (0.80, 1.35), "object_disturbed_m": 0.05}

# Scene distribution (table frame = world; table top at z = 0.8)
CUBE_X, CUBE_Y = (-0.06, 0.12), (-0.18, 0.18)
START_X, START_Y, START_Z = (-0.12, 0.10), (-0.20, 0.20), (0.93, 1.12)
START_YAW, START_TILT = np.radians(50.0), np.radians(10.0)
GRASP_OFFSET_M, GRASP_HEIGHT_M, GRASP_TILT = 0.012, (0.002, 0.012), np.radians(12.0)
SPLITS = {"expert_validation": (100000, 100999), "train": (110000, 119999), "heldout_goal": (120000, 129999), "heldout_start": (130000, 139999)}

# Scripted expert (a feedback law of the current observation and the subgoal only)
PREGRASP_M, GAIN, MAX_CMD, DESCEND_CMD = 0.07, 2.0, 0.6, 0.2
SETTLED_RAD_S = 0.10                                                    # arm joint speed below which the gripper may start closing
LATERAL_TOL_M, ALIGN_TOL_RAD, CLOSE_POS_TOL_M, CLOSE_ROT_TOL_RAD = 0.003, 0.03, 0.004, 0.05      # to start the descent from the pre-grasp height
DESCENT_LATERAL_TOL_M, DESCENT_ALIGN_TOL_RAD, DESCENT_BLEND_M = 0.012, 0.08, 0.008               # reached DESCENT_BLEND_M below the pre-grasp height
FINGER_OPEN_M, FINGER_CLOSING_MARGIN_M = 0.04, 0.003                    # finger joint at rest when open; below (open - margin): closing


def split_of(seed):
    for name, (a, b) in SPLITS.items():
        if a <= seed <= b:
            return name
    return "unassigned"


# ------------------------------------------------------------------------------------------------------------- rotations
def rotvec_to_mat(r):
    r = np.asarray(r, float)
    th = np.linalg.norm(r)
    if th < 1e-12:
        return np.eye(3)
    k = r / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def mat_to_rotvec(R):
    R = np.asarray(R, float)
    c = np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)
    th = np.arccos(c)
    if th < 1e-9:
        return np.zeros(3)
    if np.pi - th < 1e-6:                                               # near pi: axis from the symmetric part
        A = (R + np.eye(3)) / 2
        k = np.sqrt(np.clip(np.diag(A), 0, None))
        i = int(np.argmax(k))
        k = A[i] / k[i]
        return th * k / np.linalg.norm(k)
    return th * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(th))


def rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def to_base(p_world, R_world, base_pose):
    """World pose -> the base frame of the 26-D state (x, y in the base frame, z the world height)."""
    Rb = rz(base_pose[2])
    p = np.asarray(p_world, float) - np.array([base_pose[0], base_pose[1], 0.0])
    return Rb.T @ p, Rb.T @ np.asarray(R_world, float)


# ------------------------------------------------------------------------------------------------------------- subgoal
def make_subgoal(skill, ee_pos=None, ee_R=None, obj_pos=None, region=None, object_ref=None):
    """Subgoal in the base frame. Completion criteria are NOT part of it: they belong to the harness."""
    assert skill in SKILLS and (ee_pos is None) == (ee_R is None)
    return {"skill": skill, "object_ref": object_ref, "ee_pos": None if ee_pos is None else np.asarray(ee_pos, float), "ee_R": None if ee_R is None else np.asarray(ee_R, float),
            "obj_pos": None if obj_pos is None else np.asarray(obj_pos, float), "region": None if region is None else np.asarray(region, float)}


def goal_vector(subgoal, eef_pos, eef_R):
    """The policy's subgoal input at one observation: every part relative to the CURRENT end-effector pose (base frame)."""
    g = np.zeros(GOAL_DIM, np.float32)
    eef_pos, eef_R = np.asarray(eef_pos, float), np.asarray(eef_R, float)
    if subgoal["ee_pos"] is not None:
        g[0] = 1.0
        g[1:4] = subgoal["ee_pos"] - eef_pos
        g[4:7] = mat_to_rotvec(subgoal["ee_R"] @ eef_R.T)
    if subgoal["obj_pos"] is not None:
        g[7] = 1.0
        g[8:11] = subgoal["obj_pos"] - eef_pos
    if subgoal["region"] is not None:
        g[11] = 1.0
        g[12:15] = subgoal["region"][:3] - eef_pos
        g[15] = subgoal["region"][3]
    g[16 + SKILLS.index(subgoal["skill"])] = 1.0
    return g


def goal_errors(g):
    """Position (m) and rotation (rad) distance to the end-effector subgoal from a goal vector."""
    return float(np.linalg.norm(g[1:4])), float(np.linalg.norm(g[4:7]))


# ------------------------------------------------------------------------------------------------------------- scenes
def sample_scene(seed, start_seed=None):
    """Scene parameters for a seed: object pose, grasp goal parameters and the arm's start pose. `start_seed` replaces
    only the start pose (held-out starts on a known scene and goal)."""
    r = np.random.default_rng([28, int(seed)])
    scene = {"seed": int(seed), "cube_xy": [float(r.uniform(*CUBE_X)), float(r.uniform(*CUBE_Y))], "cube_yaw": float(r.uniform(-np.pi, np.pi)),
             "grasp": {"face": int(r.integers(0, 2)), "offset_m": float(r.uniform(-GRASP_OFFSET_M, GRASP_OFFSET_M)), "height_m": float(r.uniform(*GRASP_HEIGHT_M)), "tilt_rad": float(r.uniform(-GRASP_TILT, GRASP_TILT))}}
    s = np.random.default_rng([29, int(seed if start_seed is None else start_seed)])
    scene["start"] = {"seed": int(seed if start_seed is None else start_seed), "pos": [float(s.uniform(*START_X)), float(s.uniform(*START_Y)), float(s.uniform(*START_Z))],
                      "yaw": float(s.uniform(-START_YAW, START_YAW)), "tilt": [float(s.uniform(-START_TILT, START_TILT)), float(s.uniform(-START_TILT, START_TILT))]}
    return scene


def grasp_pose(cube_pos, cube_yaw, grasp, R_down, closing_axis_angle):
    """World grasp pose (grip-site position and orientation) for a cube resting on the table.
    R_down: the grip-site orientation pointing straight down at the reference yaw; closing_axis_angle: the world angle
    of the finger closing axis at R_down. The closing axis is aligned with a cube face normal (face 0 or 1); of the two
    equivalent hand yaws (the gripper is symmetric) the one nearer the reference is used. `offset_m` shifts the grasp
    along the horizontal direction perpendicular to the closing axis, `height_m` vertically, and `tilt_rad` tips the
    approach direction about the closing axis."""
    want = cube_yaw + grasp["face"] * np.pi / 2
    d = (want - closing_axis_angle + np.pi / 2) % np.pi - np.pi / 2    # hand yaw change in (-90, 90] degrees
    R = rz(d) @ np.asarray(R_down, float)
    c = np.array([np.cos(closing_axis_angle + d), np.sin(closing_axis_angle + d), 0.0])
    w = np.array([-c[1], c[0], 0.0])
    R = rotvec_to_mat(grasp["tilt_rad"] * c) @ R
    p = np.asarray(cube_pos, float) + grasp["offset_m"] * w + np.array([0, 0, grasp["height_m"]])
    return p, R


# ------------------------------------------------------------------------------------------------------------- controllers
def _arm(e_pos, e_rot, gain=GAIN, cap=MAX_CMD):
    return np.concatenate([np.clip(gain * np.asarray(e_pos) / ARM_SCALE[0], -cap, cap), np.clip(gain * np.asarray(e_rot) / ARM_SCALE[3], -cap, cap)])


def _action(arm, grip):
    a = np.zeros(12)
    a[:6], a[6], a[11] = arm, grip, -1.0
    return a


def expert_action(g, approach_axis, finger_qpos, joint_vel):
    """Scripted reach-to-grasp expert: a memoryless feedback law of the subgoal vector, the goal's approach axis (third
    column of the goal orientation, base frame) and the observed finger joints.
      align    lateral or orientation error above the tolerance -> go to the pre-grasp point, PREGRASP_M back along the
               approach axis. The tolerance is tight at the pre-grasp height and looser once the descent is under way
               (a function of the remaining distance along the approach axis, so no memory is needed)
      descend  otherwise -> go to the goal
      close    within the closing tolerance with the arm settled, or the fingers have already started closing ->
               close, and keep servoing to the goal pose"""
    rel_p, rel_r, a = np.asarray(g[1:4], float), np.asarray(g[4:7], float), np.asarray(approach_axis, float)
    closing = float(np.abs(finger_qpos).mean()) < FINGER_OPEN_M - FINGER_CLOSING_MARGIN_M
    if closing or (np.linalg.norm(rel_p) < CLOSE_POS_TOL_M and np.linalg.norm(rel_r) < CLOSE_ROT_TOL_RAD and np.abs(joint_vel).max() < SETTLED_RAD_S):
        return _action(_arm(rel_p, rel_r, cap=DESCEND_CMD), 1.0), "close"
    along = float(rel_p @ a)
    perp = rel_p - along * a
    w = float(np.clip((PREGRASP_M - along) / DESCENT_BLEND_M, 0.0, 1.0))
    lat, ang = LATERAL_TOL_M + w * (DESCENT_LATERAL_TOL_M - LATERAL_TOL_M), ALIGN_TOL_RAD + w * (DESCENT_ALIGN_TOL_RAD - ALIGN_TOL_RAD)
    if np.linalg.norm(perp) > lat or np.linalg.norm(rel_r) > ang:
        return _action(_arm(perp + (along - PREGRASP_M) * a, rel_r), -1.0), "align"
    return _action(_arm(rel_p, rel_r, cap=DESCEND_CMD), -1.0), "descend"


def servo_action(g, finger_qpos, joint_vel):
    """Deterministic baseline without a pre-grasp: servo straight to the goal pose, close when there."""
    rel_p, rel_r = np.asarray(g[1:4], float), np.asarray(g[4:7], float)
    closing = float(np.abs(finger_qpos).mean()) < FINGER_OPEN_M - FINGER_CLOSING_MARGIN_M
    if closing or (np.linalg.norm(rel_p) < CLOSE_POS_TOL_M and np.linalg.norm(rel_r) < CLOSE_ROT_TOL_RAD and np.abs(joint_vel).max() < SETTLED_RAD_S):
        return _action(_arm(rel_p, rel_r, cap=DESCEND_CMD), 1.0), "close"
    return _action(_arm(rel_p, rel_r), -1.0), "servo"


def track_action(e_pos, e_rot, grip):
    """Pose tracker used by the harness outside the skill (start-pose prelude, retention lift)."""
    return _action(_arm(e_pos, e_rot), grip)


# ------------------------------------------------------------------------------------------------------------- outcome
def skill_outcome(d):
    """Structured outcome of one reach_to_grasp execution from harness measurements (the harness's verdict; the policy
    never sees it). d: stop (None or a monitor reason), stable_grasp, pos_err_m, rot_err_rad (at stable closure),
    retained, rise_m, slip_m."""
    if d.get("stop"):
        return {"success": False, "reason": f"monitor: {d['stop']}"}
    if not d.get("stable_grasp"):
        return {"success": False, "reason": "no stable grasp within the step budget"}
    if d["pos_err_m"] > GOAL_POS_TOL_M or d["rot_err_rad"] > GOAL_ROT_TOL_RAD:
        return {"success": False, "reason": "grasped away from the subgoal pose"}
    if not d.get("retained") or d["rise_m"] < RETENTION_MIN_RISE_M:
        return {"success": False, "reason": "grasp not retained in the lift test"}
    if d["slip_m"] > SLIP_M:
        return {"success": False, "reason": "object slipped in the hand during the lift test"}
    return {"success": True, "reason": None}


def wilson(k, n, z=1.96):
    """95% Wilson score interval for k successes in n independent episodes."""
    if n == 0:
        return (None, None)
    p = k / n
    c, h = (p + z * z / (2 * n)) / (1 + z * z / n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (float(max(0.0, c - h)), float(min(1.0, c + h)))
