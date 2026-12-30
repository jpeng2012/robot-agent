#!/usr/bin/env python3
"""F039: generalized skill-transition benchmark for the frozen goal-conditioned skills (evaluation only; numpy only).
Objects, candidate intermediate goals, the transition record, the transition evaluator and the selection rules.

SEPARATION (each part is measured on its own)
  skill execution        the frozen policy executes one request (reach_to_grasp to a candidate hand pose; transport_and_place)
  intermediate goals     candidates(): a small reproducible set of object-relative 6-D hand poses per object, each with a
                         stable id; local_check() filters them with geometry only
  transition evaluation  evaluate(): from a transition state (predicted before Skill A, or actual after it) and the next
                         skill's goal, whether the next skill is expected to succeed, with one verdict per mechanism

Nothing in F028-F038 is changed. The policy contract, the 24-D subgoal vector, the completion criteria, the monitor
thresholds and the step budgets are those of F028/F035."""
import numpy as np

import v2_f028_skill as K
import v2_f035_skill as K35

# ------------------------------------------------------------------------------------------------------------ objects
# half sizes in metres. box: (x, y, z); cylinder: radius and half height, axis vertical. `density` kg/m3 (robosuite's
# default is 1000). The cube is F028's object, built by the unmodified environment (regression control).
OBJECTS = {
    "cube": {"shape": "cube", "split": "control"},
    "bar": {"shape": "box", "half": [0.045, 0.018, 0.020], "split": "development"},
    "slab": {"shape": "box", "half": [0.030, 0.020, 0.015], "split": "development"},
    "post": {"shape": "box", "half": [0.018, 0.018, 0.035], "split": "development"},
    "can": {"shape": "cylinder", "radius": 0.020, "half_h": 0.020, "split": "development"},
    "puck": {"shape": "cylinder", "radius": 0.028, "half_h": 0.018, "split": "development"},
    "tube": {"shape": "cylinder", "radius": 0.016, "half_h": 0.035, "split": "development"},
    "bar_heavy": {"shape": "box", "half": [0.045, 0.018, 0.020], "density": 8000, "split": "development"},
    "brick": {"shape": "box", "half": [0.038, 0.016, 0.024], "split": "heldout"},
    "jar": {"shape": "cylinder", "radius": 0.024, "half_h": 0.028, "split": "heldout"},
    "brick_heavy": {"shape": "box", "half": [0.038, 0.016, 0.024], "density": 8000, "split": "heldout"},
}
CUBE_HALF = 0.021                                                       # nominal; the control cube's size is read from the simulator


def half_extents(obj, cube_half=None):
    o = OBJECTS[obj]
    if o["shape"] == "cube":
        return np.asarray(cube_half if cube_half is not None else [CUBE_HALF] * 3, float)
    return np.asarray(o["half"] if o["shape"] == "box" else [o["radius"], o["radius"], o["half_h"]], float)


def mass(obj, cube_half=None):
    o, h = OBJECTS[obj], half_extents(obj, cube_half)
    vol = 8 * h.prod() if o["shape"] != "cylinder" else 2 * np.pi * h[0] ** 2 * h[2]
    return float(o.get("density", 1000) * vol)


# ------------------------------------------------------------------------------------------------------------ candidates
MAX_GRASP_WIDTH_M = 0.070                                               # object width across the closing axis the open hand (0.080 m) takes with 5 mm a side
PAD_HALF_M = 0.008                                                      # finger pad: 16 mm x 16 mm
MIN_SITE_HEIGHT_M = 0.022                                               # grip site above the table (F028's lowest trained grasp: 0.023 m)
MIN_PAD_BELOW_TOP_M = 0.008                                             # the grip site at least this far below the object's top face (the pad reaches 12 mm above the site)
MAX_TOP_ABOVE_SITE_M = 0.035                                            # object top above the grip site; the palm is about 0.05 m above it (F028's largest trained value: 0.019 m)
HEIGHT_MID_M = 0.006                                                    # default grasp height above the object centre (middle of F028's range)
TILT_RAD = np.radians(10.0)                                             # approach tilt variation (F028's training range is +-12 degrees)
OFFSET_FRACTION = 0.6                                                   # off-centre grasps: this fraction of the free half length
MIN_OFFSET_M = 0.010
CYL_AXES_DEG = (0.0, 60.0, 120.0)
LOCAL_MARGIN_RAD = 0.08                                                 # joint margin the grasp's own waypoints must keep (F037's chain margin)


def cand_id(c):
    return f"a{int(round(np.degrees(c['axis']))):03d}_f{c['flip']}_o{int(round(c['offset_m'] * 1000)):+03d}_h{int(round(c['height_m'] * 1000)):+03d}_t{int(round(np.degrees(c['tilt_rad']))):+03d}"


def cell(c):
    """Candidate family as used for coverage: the flipped hand yaw is its own cell."""
    return c["family"] + ("/flip" if c["flip"] else "")


def _cand(family, axis, flip=0, offset=0.0, height=HEIGHT_MID_M, tilt=0.0):
    c = {"family": family, "axis": float(axis), "flip": int(flip), "offset_m": float(offset), "height_m": float(height), "tilt_rad": float(tilt)}
    c["id"] = cand_id(c)
    return c


def _mid_height(h):
    """Grasp height above the object centre: F028's mid value, raised for flat objects (grip site clear of the table)
    and for tall ones (object top within the palm clearance)."""
    return float(max(HEIGHT_MID_M, MIN_SITE_HEIGHT_M - h[2], h[2] - MAX_TOP_ABOVE_SITE_M))


def axes(obj, cube_half=None):
    """Closing-axis directions in the object frame (radians about the vertical) that the hand can span."""
    o, h = OBJECTS[obj], half_extents(obj, cube_half)
    if o["shape"] == "cylinder":
        return [float(np.radians(a)) for a in CYL_AXES_DEG] if 2 * h[0] <= MAX_GRASP_WIDTH_M else []
    return [float(a) for a, w in ((0.0, h[0]), (np.pi / 2, h[1])) if 2 * w <= MAX_GRASP_WIDTH_M]


def candidates(obj, default_index=0, cube_grasp=None, cube_half=None):
    """The candidate intermediate goals of one object, as object-relative hand poses (see pose()).
    families
      yaw     every spannable closing axis x the two equivalent hand yaws (the gripper is symmetric; `flip` is the one
              further from the hand's reference yaw), centred, mid height, vertical approach
      offset  on the default axis: the grasp shifted along the object (boxes with free length)
      height  on the default axis: a high grasp (tall objects)
      tilt    on the default axis: the approach tipped about the closing axis
    The first candidate is the default (the scene's axis choice `default_index`, flip 0).
    For the control cube `cube_grasp` (F028's scene grasp parameters) replaces the centred mid-height pose in the yaw
    family, so that the default and its 90-degree alternative are exactly F037's two candidates."""
    o, h = OBJECTS[obj], half_extents(obj, cube_half)
    ax = axes(obj, cube_half)
    if not ax:
        return []
    mid = _mid_height(h)
    base = {"offset": 0.0, "height": mid, "tilt": 0.0}
    if cube_grasp is not None:
        assert o["shape"] == "cube"
        base = {"offset": cube_grasp["offset_m"], "height": cube_grasp["height_m"], "tilt": cube_grasp["tilt_rad"]}
        default_index = cube_grasp["face"]
    order = ax[default_index % len(ax):] + ax[:default_index % len(ax)]
    out = [_cand("yaw", a, f, **base) for f in (0, 1) for a in order]
    out.sort(key=lambda c: (c["flip"], order.index(c["axis"])))
    d = order[0]
    if o["shape"] != "cylinder":
        along = h[1] if abs(d) < 1e-9 else h[0]                         # half length perpendicular to the closing axis
        off = OFFSET_FRACTION * (along - PAD_HALF_M)
        if off >= MIN_OFFSET_M:
            out += [_cand("offset", d, 0, s * off, mid) for s in (1, -1)]
    high = h[2] - MIN_PAD_BELOW_TOP_M - PAD_HALF_M
    if high - mid >= 0.008:
        out.append(_cand("height", d, 0, 0.0, high))
    out += [_cand("tilt", d, 0, 0.0, mid, s * TILT_RAD) for s in (1, -1)]
    ids = [c["id"] for c in out]
    assert len(set(ids)) == len(ids), ids
    return out


def pose(obj_pos, obj_yaw, c, R_down, closing_axis_angle):
    """World hand pose (grip-site position, orientation) of candidate `c` for an object at (obj_pos, obj_yaw).
    F028's construction (v2_f028_skill.grasp_pose) with the closing axis at any object-frame angle and the choice of
    hand yaw made explicit: flip 0 is the equivalent hand yaw nearer the reference (F028's), flip 1 the other."""
    want = obj_yaw + c["axis"]
    d = (want - closing_axis_angle + np.pi / 2) % np.pi - np.pi / 2
    if c["flip"]:
        d = d - np.pi if d > 0 else d + np.pi
    R = K.rz(d) @ np.asarray(R_down, float)
    cl = np.array([np.cos(closing_axis_angle + d), np.sin(closing_axis_angle + d), 0.0])
    if c["flip"]:
        cl = -cl                                                        # offsets and tilts are object-relative: the same for both hand yaws
    w = np.array([-cl[1], cl[0], 0.0])
    R = K.rotvec_to_mat(c["tilt_rad"] * cl) @ R
    return np.asarray(obj_pos, float) + c["offset_m"] * w + np.array([0, 0, c["height_m"]]), R


def grasp_width(obj, c, cube_half=None):
    """Object width across the closing axis at the candidate (metres)."""
    o, h = OBJECTS[obj], half_extents(obj, cube_half)
    if o["shape"] == "cylinder":
        return float(2 * h[0])
    return float(2 * (h[0] if abs(np.cos(c["axis"])) > 0.5 else h[1]))


def lever_m(obj, c):
    """Horizontal distance from the pad line to the object's centre of mass."""
    return float(abs(c["offset_m"]))


def local_check(obj, c, plan_grasp, table_clear_m, cube_half=None):
    """Immediate (Skill A only) geometric feasibility of a candidate. plan_grasp: the chain check of the grasp's own
    waypoints from the current joints; table_clear_m: robot-table distance at the grasp pose with the fingers open."""
    h = half_extents(obj, cube_half)
    checks = {"width": grasp_width(obj, c, cube_half) <= MAX_GRASP_WIDTH_M,
              "site_height": h[2] + c["height_m"] >= MIN_SITE_HEIGHT_M - 1e-9,
              "pad_on_object": h[2] - c["height_m"] >= MIN_PAD_BELOW_TOP_M - 1e-9 and abs(c["offset_m"]) <= (max(h[0], h[1]) - PAD_HALF_M) + 1e-9,
              "palm_clear": h[2] - c["height_m"] <= MAX_TOP_ABOVE_SITE_M + 1e-9,
              "reachable": bool(plan_grasp["converged"] and plan_grasp["min_joint_margin_rad"] >= LOCAL_MARGIN_RAD),
              "table_clear": table_clear_m >= CLEAR_MIN_M}
    return {"feasible": bool(all(checks.values())), "checks": {k: bool(v) for k, v in checks.items()}, "grasp_margin_rad": plan_grasp["min_joint_margin_rad"], "table_clear_m": float(table_clear_m)}


# ------------------------------------------------------------------------------------------------------------ scenes
SPLITS = {"development": (280000, 283999), "atomic": (284000, 284999), "evaluation": (285000, 289999), "counterfactual": (290000, 291999)}
BLOCK_HALF = np.array([0.030, 0.030, 0.030])                            # the fixed obstacle of the clearance scenes
BLOCK_GAP_M = 0.015                                                     # free distance between the placed object and the block
BLOCK_MIN_FROM_OBJECT_M = 0.11                                          # block centre to the object's resting position (Skill A is not affected)


def split_of(seed):
    for name, (a, b) in SPLITS.items():
        if a <= seed <= b:
            return name
    return K35.split_of(seed)


def sample_scene(seed, obj, block=None):
    """F036's scene for the seed (object pose, arm start, destination and yaw change; odd seeds use F035's held-out
    destination zone), the object, and the default candidate's axis index. `block`: None, or the side index (0-3) of the
    placed object the obstacle stands beside."""
    scene = K35.sample_scene(seed, zone=bool(seed % 2))
    scene["carry"] = None
    scene["object"] = obj
    scene["default_index"] = int(scene["grasp"]["face"])
    scene["block_side"] = None if block is None else int(block)
    return scene


def block_pose(dest_xy, yaw_goal, side, obj, cube_half=None):
    """Obstacle centre and yaw: beside the placed object's side `side` (0: +x face, 1: +y, 2: -x, 3: -y of the object at
    its goal yaw), BLOCK_GAP_M away, aligned with the placed object."""
    h = half_extents(obj, cube_half)
    n = K.rz(yaw_goal + side * np.pi / 2)[:2, 0]
    ext = h[0] if side % 2 == 0 else h[1]
    return (np.asarray(dest_xy, float) + n * (ext + BLOCK_GAP_M + BLOCK_HALF[0])).tolist(), float(yaw_goal)


# ------------------------------------------------------------------------------------------------------------ transition
MECHANISMS = ["initiation", "kinematic", "clearance"]
CLEAR_MIN_M = 0.004                                                     # smallest robot / held-object distance to the table top or the obstacle (development scenes, scripted experts only)
SETTLED = {"joint_speed_max_rad_s": 0.30, "object_speed_m_s": 0.05}
IN_HAND_MAX_M = 0.030                                                   # object centre, relative to where the candidate pose would hold it
# Not a mechanism of the evaluator: load (gravity torque of an off-centre grasp). Development screening produced no
# retention failure (1.04 kg bar, 22 mm lever), so no threshold could be set from evidence; the torque is recorded only.


def transition_record(skill, goal, initial, terminal, obj, grasp, success, reason, monitor, next_skill, next_goal):
    """One executed (or predicted) skill and what follows it. Plain data; the evaluator's only input together with the
    geometric checks made for `terminal` and `next_goal`."""
    return {"skill": skill, "goal": goal, "initial": initial, "terminal": terminal, "object": obj, "grasp": grasp, "success": success, "reason": reason, "monitor": monitor,
            "next_skill": next_skill, "next_goal": next_goal}


def evaluate(state, checks, obj, mechanisms=MECHANISMS, cube_half=None):
    """F(s_A_end, Skill B, g_B): is transport-and-place expected to succeed from `state` for the goal the checks were
    made for? Deterministic and geometric; no label, no rollout outcome.
      state   {"source": "predicted" | "actual", "lever_m", and for an actual state: pad_contact, joint_margin_rad,
               monitor, joint_speed_max_rad_s, object_speed_m_s, in_hand_m, state_finite}
      checks  {"chain": F037's chain check of the place waypoints from the state's joints, "release_pos", "clearance_m":
               smallest distance of the robot and the held object to the table top and the obstacle over the place
               waypoints (fingers as they hold the object, and open at the release pose)}
    Returns a verdict per mechanism, the overall verdict and a score (the smallest normalized margin; > 0 = feasible).
    A predicted state has no initiation check: nothing has been executed yet."""
    v, m = {}, {}
    if state["source"] == "actual":
        init = {"grasp_contact": bool(all(state["pad_contact"])), "joint_margin": bool(min(state["joint_margin_rad"]) >= K.MONITOR["joint_margin_rad"]), "monitor_clear": state["monitor"] is None,
                "settled": bool(state["joint_speed_max_rad_s"] <= SETTLED["joint_speed_max_rad_s"] and state["object_speed_m_s"] <= SETTLED["object_speed_m_s"]),
                "object_in_hand": bool(state["in_hand_m"] <= IN_HAND_MAX_M), "state_consistent": bool(state["state_finite"])}
        v["initiation"], m["initiation"] = bool(all(init.values())), 1.0 if all(init.values()) else -1.0
    else:
        init = None
        v["initiation"], m["initiation"] = True, 1.0
    ch, rp = checks["chain"], checks["release_pos"]
    ws = K.MONITOR["workspace_xy_m"], K.MONITOR["workspace_z_m"]
    inside = bool(abs(rp[0]) <= ws[0] and abs(rp[1]) <= ws[0] and ws[1][0] <= rp[2] <= ws[1][1])
    v["kinematic"] = bool(ch["converged"] and inside and ch["min_joint_margin_rad"] >= LOCAL_MARGIN_RAD)
    m["kinematic"] = float(np.clip(ch["min_joint_margin_rad"] / LOCAL_MARGIN_RAD - 1.0, -1.0, 10.0)) if (ch["converged"] and inside) else -1.0
    v["clearance"] = bool(checks["clearance_m"] >= CLEAR_MIN_M)
    m["clearance"] = float(np.clip(checks["clearance_m"] / CLEAR_MIN_M - 1.0, -1.0, 10.0))
    used = [k for k in MECHANISMS if k in mechanisms]
    failed = [k for k in used if not v[k]]
    return {"feasible": not failed, "failed": failed, "verdicts": v, "margins": m, "score": float(min(m[k] for k in used)), "initiation_checks": init,
            "load_torque_nm": float(mass(obj, cube_half) * 9.81 * state["lever_m"]), "source": state["source"]}


# ------------------------------------------------------------------------------------------------------------ selection
TRIAL_SEED_STRIDE = 500                                                 # F038's: action-sampling seed = scene seed x 1000 + stride x trial + inference index
BLIND_DESTINATIONS = 8                                                  # reference destinations of the goal-blind evaluator
SELECTORS = ["direct", "local", "f037", "transition", "goal_blind", "oracle"]


def select(rule, cands, default, local, plan_margin=None, verdicts=None, blind=None, labels=None):
    """The intermediate goal each condition executes. All rules keep the default when their own criterion accepts it
    (F037's convention), so conditions differ only where their information differs.
      direct      the default candidate
      local       immediate grasp feasibility only (local[id]: local_check); the default if feasible, else the feasible
                  candidate with the largest grasp margin
      f037        F037's rule on the whole candidate set: grasp-then-place chain margin >= 0.08 rad (plan_margin[id])
      transition  the transition evaluator on the predicted handoff state (verdicts[id]: evaluate())
      goal_blind  the same evaluator without the task's destination: the mean verdict over a fixed set of reference
                  destinations (blind[id] in [0, 1]); the default if it is at least as good as every other
      oracle      diagnostic: independently established scripted rollout outcomes (labels[id])
    Candidates that are not locally feasible are never selected unless none is."""
    ids = [c["id"] for c in cands]
    ok = [i for i in ids if local[i]["feasible"]] or ids

    def pick(feasible, score):
        if default in ok and feasible(default):
            return default, "default accepted"
        good = [i for i in ok if feasible(i)]
        if good:
            return max(good, key=lambda i: (score(i), -ids.index(i))), "alternative accepted"
        return max(ok, key=lambda i: (score(i), -ids.index(i))), "none accepted; best score"

    if rule == "direct":
        return default, "default"
    if rule == "local":
        return pick(lambda i: local[i]["feasible"], lambda i: local[i]["grasp_margin_rad"])
    if rule == "f037":
        return pick(lambda i: plan_margin[i] >= LOCAL_MARGIN_RAD, lambda i: plan_margin[i])
    if rule == "transition":
        return pick(lambda i: verdicts[i]["feasible"], lambda i: verdicts[i]["score"])
    if rule == "goal_blind":
        best = max(blind[i] for i in ok)
        return pick(lambda i: blind[i] >= best - 1e-9, lambda i: blind[i])
    if rule == "oracle":
        return pick(lambda i: bool(labels[i]), lambda i: float(bool(labels[i])))
    raise ValueError(rule)
