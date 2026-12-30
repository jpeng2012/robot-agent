#!/usr/bin/env python3
"""V2-F042 (numpy only): a third skill (push an obstruction), a skill contract shared by the three skills, and a small
bounded planner over skill sequences. (V1 has unrelated files named f042_*; everything here is v2_f042_*.)

  Skill C = push: with the fingers closed, move a free-standing block along one of its face normals by a requested
            distance, then lift the hand and open it.
  SkillContract        goal schema, preconditions, expected effects, termination and failure conditions of one skill
  push_candidates      parameterized push goals for a block
  plan                 bounded enumeration over [A, B] and [C, A, B] with a chosen look-ahead (local | adjacent | multi)

Nothing here reads a simulator. F028-F041 modules are imported unchanged."""
from dataclasses import dataclass, field

import numpy as np

import v2_f028_skill as K
import v2_f035_skill as K35
import v2_f039_bench as B
import v2_f040_bench as F
import v2_f041_bench as R

# ------------------------------------------------------------------------------------------------------------ Skill C
PUSH, PUSH_ONEHOT = "push", "reserved_5"                                # request skill id; its slot in F028's 8-wide skill one-hot (the file is frozen: the slot keeps its name)
INSTRUCTION_C = "push the grey block to the target location"
GOAL_FLAGS_C = [1, 1, 1]                                                # end-effector (hand pose at the START of the stroke, behind the block), object (the block, fresh at every observation), region (block target)
BLOCK_HALF_M = float(B.BLOCK_HALF[0])
PUSH_HEIGHT_M = 0.030                                                   # grip site above the table during the stroke (the block's centre height)
CONTACT_M = 0.010                                                       # grip site to the block face when the closed fingers touch it
STANDOFF_M = 0.030                                                      # the hand comes down this far behind the block face
SAFE_HEIGHT_M = 0.110                                                   # grip site above the table when crossing over the block (block top 0.06 m)
RETREAT_M = 0.080                                                       # lift after the stroke
PUSH_DISTANCES_M = (0.04, 0.07)                                         # planner candidates
PUSH_RANGE_M = (0.03, 0.09)                                             # trained range
PUSH_REGION_RADIUS_M = 0.015
MAX_STEPS_C = 300
# completion criteria (harness; fixed before any policy rollout)
PUSH_POS_TOL_M = 0.020                                                  # block centre to its target at the end
PUSH_YAW_TOL_RAD = np.radians(15.0)                                     # block yaw change
PUSH_RETREAT_DONE_M = 0.06                                              # hand this far above the stroke height with the fingers open: the skill ends
PUSH_OBJECT_MOVE_M = 0.005                                              # the manipulated object must not be moved by the push
# scripted expert (memoryless feedback law)
PUSH_DONE_TOL_M, PUSH_SETTLE_TOL_M, PUSH_LAT_TOL_M, PUSH_Z_TOL_M, PUSH_PRE_TOL_M, PUSH_CMD = 0.004, 0.010, 0.012, 0.015, 0.012, 0.5
PUSH_LEAD_M, PUSH_BACKOFF_M = 0.02, 0.008
BLOCK_DENSITY = 400                                                     # kg/m3: an 86 g block (a 0.216 kg one needs more force than the stroke's position gain gives)
# scene limits for a push goal
TABLE_LIMIT_M = 0.33                                                    # block centre stays this far inside the 0.8 m table
BLOCK_FROM_OBJECT_M = B.BLOCK_MIN_FROM_OBJECT_M                         # block centre to the manipulated object, before and after
HAND_FROM_OBJECT_M = 0.09                                               # the hand's descent point to the manipulated object
FAILURES_C = ["1 approach or stroke not completed", "2 block short of or past the target", "3 block turned", "4 manipulated object disturbed", "5 hand not retreated or not open", "6 block not at rest",
              "7 safety stop", "8 simulator or interface defect"]


def push_dir(block_yaw, k):
    """World unit vector of push direction k (0-3): the block's face normals, counter-clockwise from its x axis."""
    a = block_yaw + k * np.pi / 2
    return np.array([np.cos(a), np.sin(a), 0.0])


def push_goal(block_pos, block_yaw, k, dist, table_z, R_down, closing_angle):
    """Geometry of one push request. The hand's closing axis is set across the push direction (the two closed fingers
    form the pushing face); of the two equivalent hand yaws the one nearer the reference is used."""
    d = push_dir(block_yaw, k)
    target = np.asarray(block_pos, float) + dist * d
    want = np.arctan2(d[1], d[0]) + np.pi / 2
    dy = (want - closing_angle + np.pi / 2) % np.pi - np.pi / 2
    Rh = K.rz(dy) @ np.asarray(R_down, float)
    z = table_z + PUSH_HEIGHT_M
    start = np.array([block_pos[0], block_pos[1], z]) - (BLOCK_HALF_M + STANDOFF_M) * d
    end = np.array([target[0], target[1], z]) - (BLOCK_HALF_M + CONTACT_M) * d
    up = np.array([0.0, 0.0, SAFE_HEIGHT_M - PUSH_HEIGHT_M])
    return {"k": int(k), "dist_m": float(dist), "dir": d, "target": target, "hand_R": Rh, "start": start, "end": end,
            "waypoints": [(start + up, Rh), (start, Rh), (end, Rh), (end + np.array([0.0, 0.0, RETREAT_M]), Rh)]}


def push_action(g, d_base, finger_qpos):
    """Scripted push expert: a memoryless feedback law of the subgoal vector, the push direction (base frame, a constant
    of the request) and the observed fingers.
      backoff  the block is at its target and the hand still on its face -> a few millimetres back, at the stroke height
      retreat  the block is at its target -> straight up, fingers open
      push     the hand is low, behind the block's rear face and on the push line -> along the push direction
      descend  the hand is over the descent point -> down to the stroke height
      transit  the hand is at the safe height -> to above the descent point, turning to the stroke orientation
      rise     otherwise -> straight up to the safe height
    The gripper is commanded closed until the block is at its target."""
    rel_p, rel_r = np.asarray(g[1:4], float), np.asarray(g[4:7], float)
    e_blk, e_tgt, d = np.asarray(g[8:11], float), np.asarray(g[12:15], float), np.asarray(d_base, float)
    r = float((e_tgt - e_blk)[:2] @ d[:2])                              # distance still to push, along the push direction
    hz = -float(rel_p[2])                                               # hand above the stroke height
    safe = SAFE_HEIGHT_M - PUSH_HEIGHT_M
    s = float(-e_blk[:2] @ d[:2])                                       # hand along the push line, from the block centre
    if r <= PUSH_DONE_TOL_M or (r <= PUSH_SETTLE_TOL_M and (hz > PUSH_Z_TOL_M or s < -(BLOCK_HALF_M + CONTACT_M + 0.004))):
        if hz <= PUSH_Z_TOL_M and s > -(BLOCK_HALF_M + CONTACT_M + PUSH_BACKOFF_M):
            return K._action(K._arm(np.array([-0.03 * d[0], -0.03 * d[1], -hz]), np.zeros(3), cap=K.DESCEND_CMD), 1.0), "backoff"     # off the block face before lifting, so that the lift does not drag it
        return K._action(K._arm(np.array([0.0, 0.0, RETREAT_M - hz]), np.zeros(3)), -1.0), "retreat"
    line = -e_tgt[:2] - float(-e_tgt[:2] @ d[:2]) * d[:2]               # hand off the line through the target along the push direction
    pre = e_blk[:2] - (BLOCK_HALF_M + STANDOFF_M) * d[:2]               # hand -> descent point
    aligned = np.linalg.norm(rel_r) <= K.DESCENT_ALIGN_TOL_RAD
    if s <= -BLOCK_HALF_M + 0.002 and np.linalg.norm(-e_blk[:2] - s * d[:2]) <= PUSH_LAT_TOL_M and hz <= PUSH_Z_TOL_M and aligned:
        step = (r + PUSH_LEAD_M) * d[:2] - line                         # the hand leads the block: the position gain turns the lead into the pushing force
        return K._action(K._arm(np.array([step[0], step[1], -hz]), rel_r, cap=PUSH_CMD), 1.0), "push"
    if np.linalg.norm(pre) <= (PUSH_PRE_TOL_M if hz < safe - 0.01 else K.LATERAL_TOL_M) and aligned:
        return K._action(K._arm(np.array([pre[0], pre[1], -hz]), rel_r, cap=K.DESCEND_CMD), 1.0), "descend"
    if hz >= safe - 0.01:
        return K._action(K._arm(np.array([pre[0], pre[1], safe - hz]), rel_r), 1.0), "transit"
    return K._action(K._arm(np.array([0.0, 0.0, safe - hz]), np.zeros(3)), 1.0), "rise"


def push_outcome(d):
    """Verdict of one push from harness measurements (the policy never sees it). d: defect, stop, done, final_err_m,
    yaw_change_rad, object_move_m, post_move_m, block_upright."""
    stages = {"reached": bool(d["final_err_m"] <= PUSH_POS_TOL_M), "square": bool(d["yaw_change_rad"] <= PUSH_YAW_TOL_RAD and d["block_upright"]), "object_untouched": bool(d["object_move_m"] <= PUSH_OBJECT_MOVE_M),
              "retreated": bool(d["done"]), "at_rest": bool(d["post_move_m"] <= K35.STABLE_MOVE_M)}
    ok = bool(not d.get("defect") and not d.get("stop") and all(stages.values()))
    cls = None if ok else FAILURES_C[7] if d.get("defect") else FAILURES_C[6] if d.get("stop") else FAILURES_C[3] if not stages["object_untouched"] else FAILURES_C[2] if not stages["square"] else \
        (FAILURES_C[0] if d["moved_m"] < 0.5 * d["dist_m"] else FAILURES_C[1]) if not stages["reached"] else FAILURES_C[4] if not stages["retreated"] else FAILURES_C[5]
    return {"success": ok, "stages": stages, "failure_class": cls, "reason": None if ok else (f"monitor: {d['stop']}" if d.get("stop") else cls)}


def push_candidates(block_xy, block_yaw, object_xy, dest_xy=None):
    """Push goals for a block: its 4 face normals x PUSH_DISTANCES_M, kept if the block stays on the table and away from
    the manipulated object and the hand's descent point is clear of the object. Local geometry only: no destination
    enters unless `dest_xy` is given, in which case the candidates are ordered by how far they take the block from it
    (ordering only; nothing is filtered)."""
    out = []
    for k in range(4):
        d = push_dir(block_yaw, k)[:2]
        for dist in PUSH_DISTANCES_M:
            t = np.asarray(block_xy, float) + dist * d
            start = np.asarray(block_xy, float) - (BLOCK_HALF_M + STANDOFF_M) * d
            ok = bool(np.abs(t).max() <= TABLE_LIMIT_M and np.linalg.norm(t - object_xy) >= BLOCK_FROM_OBJECT_M and np.linalg.norm(start - object_xy) >= HAND_FROM_OBJECT_M)
            out.append({"id": f"push_k{k}_d{int(round(dist * 1000)):03d}", "k": k, "dist_m": float(dist), "target_xy": t.tolist(), "local_geometry": ok})
    if dest_xy is not None:
        out.sort(key=lambda c: -float(np.linalg.norm(np.asarray(c["target_xy"]) - dest_xy)))
    return out


# ------------------------------------------------------------------------------------------------------------ contract
@dataclass(frozen=True)
class SkillContract:
    """What the planner may know about a skill. Predicates are names evaluated on a planning state by the planner's
    world model (v2_f042_worker.World); the continuous quantities behind them stay available in the check record."""
    skill_id: str
    onehot: str
    instruction: str
    checkpoint: str                                                     # which frozen checkpoint executes it
    goal_schema: dict
    preconditions: tuple                                                # required of the state the skill starts from
    expected_effects: tuple                                             # what the predicted terminal state asserts
    termination: tuple
    failure_conditions: tuple
    safety: tuple
    max_steps: int
    budget: dict = field(default_factory=dict)


CONTRACTS = {
    "reach_to_grasp": SkillContract(
        "reach_to_grasp", "reach_to_grasp", K.INSTRUCTION, "joint_s1000",
        {"hand_pose": "6-D grasp pose of a candidate (v2_f039_bench.candidates / v2_f041_bench.expand), object-relative"},
        ("hand_empty", "object_resting", "estimate_valid_and_fresh", "candidate_locally_feasible", "approach_clear_of_block"),
        ("object_held_as_candidate", "hand_at_grasp_pose", "block_unmoved"),
        ("stable grasp: both pads on the object for 10 steps",), ("monitor stop", "no stable grasp within the budget"),
        ("joint margin >= 0.05 rad", "no robot contact with the table or the block", "object not displaced before the grasp"), K.MAX_STEPS),
    "transport_and_place": SkillContract(
        "transport_and_place", "place", K35.INSTRUCTION_B, "joint_s1000",
        {"destination_xy": "m", "goal_yaw": "absolute object yaw", "radius_m": K35.REGION_RADIUS_M},
        ("object_held", "handoff_settled", "place_chain_feasible", "place_clear_of_block"),
        ("object_at_destination", "hand_empty", "hand_retreated"),
        ("released, hand open and 4 cm above the release pose",), ("monitor stop", "grasp lost", "premature or delayed release", "placement outside tolerance"),
        ("joint margin >= 0.05 rad", "no robot contact with the table or the block"), K35.MAX_STEPS_B),
    PUSH: SkillContract(
        PUSH, PUSH_ONEHOT, INSTRUCTION_C, "push2_s1000",
        {"direction": "one of the block's 4 face normals", "distance_m": list(PUSH_RANGE_M), "radius_m": PUSH_REGION_RADIUS_M},
        ("hand_empty", "block_resting", "push_locally_feasible"),
        ("block_at_target", "object_unmoved", "hand_empty", "hand_above_stroke_end"),
        ("after the hand has been at the stroke height: hand open and 6 cm above it",), ("monitor stop", "block short, past or turned", "manipulated object disturbed", "hand not retreated"),
        ("joint margin >= 0.05 rad", "no robot contact with the table", "only the gripper may touch the block", "manipulated object not displaced"), MAX_STEPS_C)}
SEQUENCES = [["reach_to_grasp", "transport_and_place"], [PUSH, "reach_to_grasp", "transport_and_place"]]


# ------------------------------------------------------------------------------------------------------------ planner
LOOKAHEADS = ["fixed", "local", "adjacent", "multi"]
MAX_PLANNED_PUSHES = 8                                                  # push goals examined per plan
MAX_REPLANS = 1                                                         # replans per episode after a skill ends away from its predicted effect
REPLAN_BLOCK_M = 0.010                                                  # block further than this from its predicted position: the remaining plan is recomputed
NO_PLAN = "no skill sequence passes the checks"
SELECT, ABSTAIN = F.SELECT, F.ABSTAIN


def plan(world, lookahead, allow_push=True, pushes_done=0):
    """Bounded enumeration over the skill sequences from the current planning state.
      world      v2_f042_worker.World: grasp_options(block) -> [{"id", "local", "next_ok", "score"}] for the block
                 where it is or at a predicted position; push_options() -> [{"id", "local", "target_xy", ...}]
      lookahead  fixed     the predefined sequence with default goals (first push candidate, default grasp), unchecked
                 local     each skill's own preconditions only (push locally feasible; grasp locally feasible)
                 adjacent  each skill and the one that follows it: a push must leave a locally feasible grasp
                           (C -> A); a grasp must pass the transition evaluator for the placement (A -> B) - but A -> B
                           is not examined while the push is being chosen
                 multi     the whole remaining sequence: a push is chosen only if some grasp at the predicted block
                           position passes A -> B
    The shortest passing sequence is preferred ([A, B] before [C, A, B]) by every look-ahead that checks anything;
    within a sequence the first passing push candidate in the world's order and the best-scoring grasp.
    Returns {"action", "sequence", "push", "grasp", "reason", "examined"}."""
    def pick(opts, key):
        ok = [o for o in opts if o[key]]
        if not ok:
            return None
        return ok[0] if ok[0]["default"] else max(ok, key=lambda o: (o["score"], -opts.index(o)))

    ex = {"grasp_sets": 0, "pushes": 0}
    here = world.grasp_options(None)
    ex["grasp_sets"] += 1
    pushes = world.push_options()[:MAX_PLANNED_PUSHES] if allow_push and pushes_done < 1 + MAX_REPLANS else []
    if lookahead == "fixed":
        if pushes_done == 0 and pushes:
            return {"action": SELECT, "sequence": SEQUENCES[1], "push": pushes[0]["id"], "grasp": None, "reason": "predefined sequence, default goals", "examined": ex}
        return {"action": SELECT, "sequence": SEQUENCES[0], "push": None, "grasp": here[0]["id"], "reason": "predefined sequence, default goals", "examined": ex}
    key = "local" if lookahead == "local" else "next_ok"
    g = pick(here, key)
    if g is not None and (lookahead != "local" or pushes_done > 0 or not pushes):
        return {"action": SELECT, "sequence": SEQUENCES[0], "push": None, "grasp": g["id"], "reason": "grasp accepted", "examined": ex}
    if lookahead == "local":                                            # no downstream check tells it whether a push is needed: the longer predefined sequence, each goal locally feasible
        p = next((p for p in pushes if p["local"]), None)
        if pushes_done == 0 and p is not None:
            return {"action": SELECT, "sequence": SEQUENCES[1], "push": p["id"], "grasp": None, "reason": "first locally feasible push", "examined": ex}
        return {"action": SELECT if g else ABSTAIN, "sequence": SEQUENCES[0] if g else None, "push": None, "grasp": g and g["id"], "reason": "grasp locally feasible" if g else NO_PLAN, "examined": ex}
    for p in pushes:
        ex["pushes"] += 1
        if not p["local"]:
            continue
        after = world.grasp_options(p)
        ex["grasp_sets"] += 1
        g2 = pick(after, "local" if lookahead == "adjacent" else "next_ok")
        if g2 is not None:
            return {"action": SELECT, "sequence": SEQUENCES[1], "push": p["id"], "grasp": g2["id"] if lookahead == "multi" else None,
                    "reason": "push leaves a locally feasible grasp" if lookahead == "adjacent" else "push leaves a grasp that passes the placement check", "examined": ex}
    return {"action": ABSTAIN, "sequence": None, "push": None, "grasp": None, "reason": NO_PLAN, "examined": ex}
