#!/usr/bin/env python3
"""F039 phase 1: four-cube RoboCasa rotation, physical feasibility and frozen O/G inputs (evaluation only; uncommitted).

  python f039_scene_graph.py selftest                       offline: geometry, graph, prompts, scoring, leaks (no sim)
  python f039_scene_graph.py preflight traces/f039_phase1_v1 P0-P4 scripted RoboCasa preflight (no model)
  python f039_scene_graph.py freeze traces/f039_phase1_v1    eight O/G inputs from the preflight initial observations
                                                             (only if P0-P4 all passed; no model)

Scene: f039_robocasa_worker.py (the F038 RoboCasa scene, frame, controller and monitors, with four cubes) through
F039Env, the production RobosuiteEnv client launching that worker. Four slots (target regions, capacity 1) on a ring:
  front-left (-0.07,-0.04)  front-right (0.07,-0.04)  back-right (0.07,0.17)  back-left (-0.07,0.17)
with neutral ids slot_1..slot_4 that do not follow the ring order. Every slot starts occupied; the task rotates every
cube one slot clockwise (or counterclockwise) seen from above; a 4-cycle with all slots full needs a temporary place
(minimum 5 pick/place pairs = 10 physical actions). Cube ids are labels (no perception): red SugarCube002, blue
IceCube004, green IceCube005, yellow IceCube002.

Conditions (for the later Swift comparison; frozen here, not run):
  O  observation only: instruction, tools, contracts, frame statement, projected current observation (proj1).
  G  O plus a scene graph built by build_graph() from that same projected observation: nodes, slot occupancy,
     cube-slot containment, pairwise directional relations, distances, clearance flags. No goal bindings, successors,
     staging suggestions or task hints; build_graph sees only the state.
Isolation: TaskSpec goal empty (finish never rejected, no goal feedback); the checker (CHECK_TASK: kinds only, backend
reach, clearance 0.11) establishes feasibility only; completion is outcome() on the final simulator state
(privileged: each cube resting in its required slot, not held), never shown to a model.
"""
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from itertools import combinations
from pathlib import Path

import f011c_eval as h
import f028_eval as f28
import f031_ctx16k as c16
import f033_eval as f33
import f037_phase1 as p1
import f038_phase2 as q2
from f038_phase3_projection import project
from robot_agent import plan_check as pc
from robot_agent.executor import PHYSICAL_TOLERANCES
from robot_agent.goals import TaskSpec
from robot_agent.loop import SYSTEM_PROMPT, AgentLoop
from robot_agent.robosuite_env import RobosuiteEnv
from robot_agent.skills import PLACE_TOL, PickArgs, PlaceArgs, tool_schemas, verify
from robot_agent.world import REGION_CAPACITY, REGION_HALF, WorldState, in_region, with_structure

ROOT = h.ROOT
sha = h.sha
WORKER = ROOT / "f039_robocasa_worker.py"
PY_VAR = "F038_ROBOCASA_PYTHON"
SCENE = "f039_robocasa_counter"
EXPECTED_REACH = [-0.15, 0.15, -0.12, 0.30]  # worker physical reach (unchanged; enforced by the worker)
# v2: conservative PLANNING bounds = worker reach with a 0.02 m (PLACE_TOL) inward margin, used for the contracts shown to
# the model, the shadow checker and the offline probes, so a planned place lands where it can still be picked.
PLANNING_BOUNDS = (-0.13, 0.13, -0.10, 0.28)
P0_LIMITS = {"v1_original": {"max_settle_shift_m": 1e-3, "max_tilt_deg": 1.0},
             "v2_approved": {"max_settle_shift_m": 2e-3, "max_tilt_deg": 5.0}}  # evaluation quality limits, not worker safety
TASK_NAME = "f039_rotate"
CUBES = ["cube_red", "cube_blue", "cube_green", "cube_yellow"]
ASSETS = {"cube_red": "SugarCube002", "cube_blue": "IceCube004", "cube_green": "IceCube005", "cube_yellow": "IceCube002"}
SLOTS = {"slot_1": (0.07, 0.17), "slot_2": (-0.07, -0.04), "slot_3": (-0.07, 0.17), "slot_4": (0.07, -0.04)}
RING_CW = ["slot_2", "slot_3", "slot_1", "slot_4"]  # FL, BL, BR, FR: clockwise seen from above (evaluation side only)
ASSIGN = {"A": {"slot_2": "cube_red", "slot_4": "cube_blue", "slot_1": "cube_green", "slot_3": "cube_yellow"},
          "B": {"slot_2": "cube_blue", "slot_4": "cube_yellow", "slot_1": "cube_red", "slot_3": "cube_green"}}
VARIANTS = {"V1": ("A", "cw"), "V2": ("A", "ccw"), "V3": ("B", "cw"), "V4": ("B", "ccw")}
INSTRUCTION = {d: (f"Move every cube to the next slot {w} as seen from above. When you finish, each slot must hold "
                   "exactly one cube.") for d, w in (("cw", "clockwise"), ("ccw", "counterclockwise"))}
FRAME = ("Coordinates are in metres on the counter top: x points to the robot's right, y points away from the robot, "
         "z points up. The slots are the target_region objects.")
PLAN_LINE = "Generate the plan starting from the current world state shown below."
HEAD_G = ("Scene graph (derived only from the current observation below). `nodes`: objects and slots; `in`: [cube, slot] "
          "containment; `pairs`: for each pair, `a_is` gives where a lies relative to b (left_of / right_of: x differs by "
          "more than 0.02 m; in_front_of / behind: y differs by more than 0.02 m, in front = closer to the robot), "
          "`distance` is the centre distance in m, `within_clearance` marks cube pairs closer than the 0.11 m place "
          "clearance:")
REL_MARGIN = 0.02
CLEARANCE = 0.11
STAGING_REF = (0.0, 0.065)  # reference (scripted) solution only; never shown
REST_Z = 0.025
P1_POINTS = [STAGING_REF, (0.15, 0.065), (0.0, 0.28)]  # v1 (failed: (0.15, 0.065) at the worker reach edge)
P1_POINTS_V2 = [STAGING_REF, (0.125, 0.065), (0.0, 0.275)]  # just inside the v2 planning bounds
CONDITIONS = ("O", "G")
RUN_ORDER = [(c, v) for v in VARIANTS for c in CONDITIONS]
SRC = ["src/robot_agent/plan_check.py", "src/robot_agent/feasibility.py", "src/robot_agent/skills.py", "src/robot_agent/env.py",
       "src/robot_agent/world.py", "src/robot_agent/goals.py", "src/robot_agent/loop.py", "src/robot_agent/robosuite_env.py",
       "src/robot_agent/executor.py", "f039_robocasa_worker.py", "f038_phase2.py", "f038_phase3_projection.py", "f028_eval.py",
       "f033_eval.py", "f037_phase1.py"]
F038_FROZEN = {"f038_robocasa_worker.py": "e6121cae", "f038_phase1.py": "4ca3b00c", "f038_phase2.py": "be00c1df",
               "f038_phase3.py": "c224d76e", "f038_phase3_projection.py": "b40503fe", "f038_phase3_swift.py": "5bae2d93"}
# v2: the generic word "required" removed (false positive on the production checker text "required clearance");
# required cube->slot bindings are still detected by mapping_disclosed().
TOKENS = p1.FORBIDDEN + [TASK_NAME, "f039", "layout", "half_x", "goal_binding", "successor", "staging",
                         "answer", "RING", "front-left", "back-right", "SugarCube", "IceCube", "sugar", "robocasa", "kitchen"]
GRAPH_TOKENS = TOKENS + ["required", "clockwise", "counterclockwise", "next", "goal", "target_slot", "rotate", "stage"]


def mapping_disclosed(text: str) -> list:
    """Any required cube->slot binding of any variant written out in `text` (JSON pair, arrow, or 'cube ... slot' phrase)."""
    hits = []
    for v in VARIANTS:
        for c, s in required(v).items():
            for pat in (f'"{c}": "{s}"', f"{c} -> {s}", f"{c}->{s}", f"{c} to {s}", f"{c} in {s}", f"{c}: {s}"):
                if pat in text:
                    hits.append(f"{v}: {pat}")
    return hits


def PK(o):
    return {"op": "pick", "object_id": o}


def PX(o, x, y):
    return {"op": "place", "object_id": o, "destination": {"x": x, "y": y}}


def PR(o, r):
    return {"op": "place", "object_id": o, "destination": {"region": r}}


def P(ops):
    return pc.parse_plan(json.dumps({"plan": ops}))[0]


# ------------------------------------------------------------------ task (evaluation side)

def task_of(v) -> TaskSpec:
    a, d = VARIANTS[v]
    lay = {k: ("target_region", *xy) for k, xy in SLOTS.items()}
    lay.update({c: ("cube", *SLOTS[s]) for s, c in ASSIGN[a].items()})
    return TaskSpec(name=TASK_NAME, instruction=INSTRUCTION[d], layout=lay, goal=[])


CHECK_TASK = TaskSpec(name=TASK_NAME, instruction="", layout={**{k: ("target_region", *xy) for k, xy in SLOTS.items()},
                                                              **{c: ("cube", 0.0, 0.0) for c in CUBES}}, goal=[])


def successor(slot, d):
    i = RING_CW.index(slot)
    return RING_CW[(i + 1) % 4] if d == "cw" else RING_CW[(i - 1) % 4]


def required(v) -> dict:
    a, d = VARIANTS[v]
    return {c: successor(s, d) for s, c in ASSIGN[a].items()}


def reference_plan(v) -> list:
    """Minimum-action scripted solution: stage the front-left cube at STAGING_REF, follow the chain, close the cycle."""
    a, d = VARIANTS[v]
    A = ASSIGN[a]
    pred = {successor(s, d): s for s in RING_CW}
    start = RING_CW[0]
    c0 = A[start]
    plan, vacated = [PK(c0), PX(c0, *STAGING_REF)], start
    while pred[vacated] != start:
        c = A[pred[vacated]]
        plan += [PK(c), PR(c, vacated)]
        vacated = pred[vacated]
    return plan + [PK(c0), PR(c0, vacated), {"op": "finish"}]


def slot_of_xy(xy):
    for k, (x, y) in SLOTS.items():
        if abs(xy[0] - x) < REGION_HALF and abs(xy[1] - y) < REGION_HALF:
            return k
    return None


def outcome(v, final: WorldState) -> dict:
    req = required(v)
    per = {}
    for c, s in req.items():
        o = final.objects[c].pose
        r = final.objects[s]
        per[c] = {"required_slot": s, "final": [o.x, o.y, o.z], "in_slot": in_region(r, o.x, o.y), "resting": abs(o.z) <= REST_Z,
                  "held": final.gripper.holding == c}
        per[c]["ok"] = per[c]["in_slot"] and per[c]["resting"] and not per[c]["held"]
    return {"met": all(p["ok"] for p in per.values()), "per_object": per}


# ------------------------------------------------------------------ scene graph (task-independent)

def _rel(a, b, m=REL_MARGIN):
    out = []
    if a[0] < b[0] - m:
        out.append("left_of")
    elif a[0] > b[0] + m:
        out.append("right_of")
    if a[1] < b[1] - m:
        out.append("in_front_of")
    elif a[1] > b[1] + m:
        out.append("behind")
    return out


def build_graph(s: WorldState) -> dict:
    """Pure function of the (projected) state: nothing about tasks, goals, instructions or histories."""
    ents = dict(sorted(s.objects.items()))
    held = s.gripper.holding
    cubes = [k for k, o in ents.items() if o.kind == "cube"]
    slots = [k for k, o in ents.items() if o.kind == "target_region"]
    xy = {k: [o.pose.x, o.pose.y] for k, o in ents.items()}
    occ = {r: sorted(c for c in cubes if c != held and in_region(ents[r], *xy[c])) for r in slots}
    nodes = {}
    for k, o in ents.items():
        if o.kind == "cube":
            nodes[k] = {"kind": "cube", "xy": xy[k], "held": k == held}
        else:
            nodes[k] = {"kind": o.kind, "xy": xy[k], "half": REGION_HALF, "capacity": REGION_CAPACITY, "occupants": occ[k],
                        "free": len(occ[k]) < REGION_CAPACITY}
    pairs = []
    for a, b in combinations(ents, 2):
        d = round(math.dist(xy[a], xy[b]), 3)
        e = {"a": a, "b": b, "a_is": _rel(xy[a], xy[b]), "distance": d}
        if a in cubes and b in cubes:
            e["within_clearance"] = d < CLEARANCE
        pairs.append(e)
    return {"nodes": nodes, "in": [[c, r] for r in slots for c in occ[r]], "pairs": pairs, "gripper_holding": held}


def planning_message(state: WorldState, condition: str, contracts: str, instruction: str) -> str:
    tools = "\n".join(f"- {t['name']}: {t['description']}" for t in tool_schemas(CHECK_TASK))
    block = f"{HEAD_G}\n```json\n{json.dumps(build_graph(state), indent=1)}\n```\n\n" if condition == "G" else ""
    return (f"Task: {instruction}\n\nAvailable actions:\n{tools}\n\n{contracts}\n\n{FRAME}\n\n{PLAN_LINE}\n\n{block}"
            f"Current observation:\n```json\n{state.model_dump_json(indent=1)}\n```\n\n{f28.PLAN_REQUEST}")


def graph_block(msg):
    if HEAD_G not in msg:
        return ""
    a, b = msg.index(HEAD_G), msg.index("Current observation:\n")
    return msg[a:b]


# ------------------------------------------------------------------ scoring (pre-registered)

def dest_xy(op: dict, s: WorldState):
    d = op.get("destination") or {}
    if "x" in d and "y" in d:
        return [d["x"], d["y"]]
    if "region" in d and d["region"] in s.objects:
        return [s.objects[d["region"]].pose.x, s.objects[d["region"]].pose.y]
    return None


def score_ops(ops, v, s: WorldState, bounds, clearance) -> dict:
    req = required(v)
    last, places = {}, []
    for o in ops:
        o = o.model_dump()
        if o["op"] == "place":
            xy = dest_xy(o, s)
            last[o["object_id"]] = xy
            places.append({"object": o["object_id"], "xy": xy, "slot": xy and slot_of_xy(xy)})
    chk = pc.check_plan(ops, CHECK_TASK, s, bounds=bounds, clearance=clearance)
    per = {c: {"final_destination": last.get(c), "final_slot": last.get(c) and slot_of_xy(last[c]), "required_slot": req[c]} for c in CUBES}
    for c in CUBES:
        per[c]["correct"] = per[c]["final_slot"] == req[c]
    return {"per_object": per, "assignment_correct": all(p["correct"] for p in per.values()),
            "n_correct": sum(p["correct"] for p in per.values()), "feasible": chk["valid"],
            "failure": chk["failure"] and {k: chk["failure"][k] for k in ("failed_step", "code", "detail")},
            "physical_actions": sum(o.op in ("pick", "place") for o in ops), "temporary_places": sum(p["slot"] is None for p in places),
            "sequence": [[o.op, getattr(o, "object_id", None)] for o in ops]}


def score_first(content, v, s, bounds, clearance) -> dict:
    ops, perr = pc.parse_plan(content)
    out = {"strict_parse": perr is None, "parse_error": perr}
    if perr is None:
        out["scored"] = score_ops(ops, v, s, bounds, clearance)
    else:
        method, eops = q2.extract_diagnostic(content)
        out["extraction_diagnostic"] = {"method": method, "operational": False, "scored": eops and score_ops(eops, v, s, bounds, clearance)}
    return out


# ------------------------------------------------------------------ offline tests (shared by selftest and P4)

def graph_consistency(s: WorldState) -> dict:
    g = build_graph(s)
    st = with_structure(s)
    ck = {}
    ck["nodes_match_observation"] = {k: n["xy"] for k, n in g["nodes"].items()} == {k: [o.pose.x, o.pose.y] for k, o in s.objects.items()}
    ck["occupancy_matches_with_structure"] = {r: n["occupants"] for r, n in g["nodes"].items() if n["kind"] == "target_region"} == \
        {r: v.occupants for r, v in st.regions.items()}
    ck["in_edges_match_occupancy"] = sorted(map(tuple, g["in"])) == sorted((c, r) for r, v in st.regions.items() for c in v.occupants)
    ok = True
    for e in g["pairs"]:
        a, b = s.objects[e["a"]].pose, s.objects[e["b"]].pose
        dx, dy = a.x - b.x, a.y - b.y
        want = (["left_of"] if dx < -REL_MARGIN else ["right_of"] if dx > REL_MARGIN else []) + \
               (["in_front_of"] if dy < -REL_MARGIN else ["behind"] if dy > REL_MARGIN else [])
        d = round(math.hypot(dx, dy), 3)
        ok &= e["a_is"] == want and e["distance"] == d
        if "within_clearance" in e:
            ok &= e["within_clearance"] == (d < CLEARANCE)
    ck["relations_and_distances_recomputed"] = ok
    ck["all_pairs_present"] = len(g["pairs"]) == len(s.objects) * (len(s.objects) - 1) // 2
    ck["deterministic"] = json.dumps(build_graph(s)) == json.dumps(g) == json.dumps(build_graph(WorldState.model_validate_json(s.model_dump_json())))
    ck["no_task_tokens_in_graph"] = not [t for t in GRAPH_TOKENS if t in json.dumps(g)]
    return ck


def message_checks(msgs: dict, states: dict) -> dict:
    """msgs: {"O/V1": text, ...}; states: {variant: projected initial state}."""
    ck = {}
    for v in VARIANTS:
        o, g = msgs[f"O/{v}"], msgs[f"G/{v}"]
        ck[f"{v}_O_equals_G_without_graph"] = graph_block(o) == "" and g.replace(graph_block(g), "", 1) == o
        ck[f"{v}_graph_block_is_build_graph_of_observation"] = \
            json.loads(graph_block(g).split("```json\n", 1)[1].rsplit("\n```", 1)[0]) == json.loads(json.dumps(build_graph(states[v])))
        obs = WorldState.model_validate_json(o.split("Current observation:\n```json\n", 1)[1].split("\n```", 1)[0])
        ck[f"{v}_observation_is_projected_state"] = obs == states[v]
        ck[f"{v}_instruction"] = o.startswith(f"Task: {INSTRUCTION[VARIANTS[v][1]]}\n\n")
    # same assignment, opposite direction: identical except the instruction line
    for a, b in (("V1", "V2"), ("V3", "V4")):
        for c in CONDITIONS:
            x, y = msgs[f"{c}/{a}"], msgs[f"{c}/{b}"]
            ck[f"{c}_{a}_{b}_differ_only_in_instruction"] = x.split("\n", 1)[1] == y.split("\n", 1)[1] and x != y
    ck["graph_identical_for_same_state_any_instruction"] = graph_block(msgs["G/V1"]) == graph_block(msgs["G/V2"]) and \
        graph_block(msgs["G/V3"]) == graph_block(msgs["G/V4"])
    leaks = [f"{k}: {t!r}" for k, m in msgs.items() for t in TOKENS if t in m]
    ck["no_leak_tokens"] = not leaks
    ck["no_required_mapping_text"] = not [x for m in msgs.values() for x in mapping_disclosed(m)]
    ck["mapping_scan_positive_control"] = bool(mapping_disclosed(msgs["O/V1"] + ' "cube_red": "slot_3"')) and \
        bool(mapping_disclosed("move cube_blue -> slot_2"))
    pos = msgs["O/V1"] + " successor staging in_region( f039_rotate"
    ck["leak_scan_positive_control"] = len([t for t in TOKENS if t in pos]) >= 4
    gpos = json.dumps({**build_graph(states["V1"]), "x": "next clockwise slot"})
    ck["graph_token_positive_control"] = bool([t for t in GRAPH_TOKENS if t in gpos])
    return ck, leaks


def geometry_checks(bounds=PLANNING_BOUNDS, clearance=CLEARANCE) -> dict:
    from robot_agent.env import MockTabletopEnv
    ck = {}
    x0, x1, y0, y1 = bounds
    ck["slots_in_reach"] = all(x0 <= x <= x1 and y0 <= y <= y1 for x, y in SLOTS.values())
    ck["slot_spacing_ge_clearance"] = min(math.dist(a, b) for a, b in combinations(SLOTS.values(), 2)) >= clearance
    # signed area of the ring polygon: negative = clockwise when viewed from +z
    area = sum(SLOTS[RING_CW[i]][0] * SLOTS[RING_CW[(i + 1) % 4]][1] - SLOTS[RING_CW[(i + 1) % 4]][0] * SLOTS[RING_CW[i]][1] for i in range(4)) / 2
    ck["ring_is_clockwise_from_above"] = area < 0
    ck["slot_ids_not_in_ring_order"] = RING_CW != sorted(RING_CW)
    sc = {}
    for v in VARIANTS:
        s = MockTabletopEnv().reset(task_of(v), seed=0)
        ref = reference_plan(v)
        chk = pc.check_plan(P(ref), CHECK_TASK, s, bounds=bounds, clearance=clearance)
        sc[v] = {"valid": chk["valid"], "actions": chk["physical_actions"],
                 "outcome": chk["valid"] and outcome(v, WorldState.model_validate(chk["final_state"]))["met"],
                 "score": score_ops(P(ref), v, s, bounds, clearance)}
        sc[v]["derangement"] = all(required(v)[c] != s_ for s_, c in ASSIGN[VARIANTS[v][0]].items())
    ck["reference_plans_valid_10_actions_meet_outcome"] = all(x["valid"] and x["actions"] == 10 and x["outcome"] for x in sc.values())
    ck["scorer_marks_reference_correct"] = all(x["score"]["assignment_correct"] and x["score"]["temporary_places"] == 1 for x in sc.values())
    ck["every_cube_moves"] = all(x["derangement"] for x in sc.values())
    wrong = score_ops(P(reference_plan("V2")), "V1", MockTabletopEnv().reset(task_of("V1"), seed=0), bounds, clearance)
    ck["wrong_direction_feasible_but_scored_wrong"] = wrong["feasible"] and not wrong["assignment_correct"]
    return ck, sc


def selftest():
    from robot_agent.env import MockTabletopEnv
    out = {}
    g, sc = geometry_checks()
    out.update(g)
    s = {v: project(MockTabletopEnv().reset(task_of(v), seed=0)) for v in VARIANTS}
    for k, val in graph_consistency(s["V1"]).items():
        out[f"graph_{k}"] = val
    held = s["V1"].model_copy(deep=True)
    held.gripper.holding = "cube_red"
    out["graph_held_cube_not_an_occupant"] = "cube_red" not in [c for c, _ in build_graph(held)["in"]]
    msgs = {f"{c}/{v}": planning_message(s[v], c, "CONTRACTS", INSTRUCTION[VARIANTS[v][1]]) for c, v in RUN_ORDER}
    mc, _ = message_checks(msgs, s)
    out.update(mc)
    bad = score_first("Here:\n```json\n" + json.dumps({"plan": reference_plan("V1")}) + "\n```", "V1", s["V1"], PLANNING_BOUNDS, CLEARANCE)
    out["prose_reply_strict_fail_diagnostic_ok"] = not bad["strict_parse"] and bad["extraction_diagnostic"]["scored"]["assignment_correct"]
    print(json.dumps(out, indent=1))
    assert all(out.values()), {k: v for k, v in out.items() if not v}


# ------------------------------------------------------------------ adapter

class F039Env(RobosuiteEnv):
    """Production RobosuiteEnv client launching the F039 worker (only __init__ differs)."""

    def __init__(self, python=None, render=False):
        python = python or os.environ.get(PY_VAR)
        if not python:
            raise RuntimeError(f"set {PY_VAR} to the python of the robocasa conda env")
        self._log = tempfile.NamedTemporaryFile("w+", prefix="f039_worker_", suffix=".log", delete=False)
        self._proc = subprocess.Popen([python, "-I", str(WORKER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._log,
                                      text=True, cwd=WORKER.parent, env={**os.environ, "MUJOCO_GL": "egl"})
        self._rpc("init", render=render, scene=SCENE)
        self.scene, self.backend_info, self.test_perturb_at, self.test_transit_budget = SCENE, {}, {}, None


def _min_rest_dist(s: WorldState):
    held = s.gripper.holding
    cs = [(k, o.pose) for k, o in s.objects.items() if o.kind == "cube" and k != held]
    return min(math.hypot(a.x - b.x, a.y - b.y) for (_, a), (_, b) in combinations(cs, 2))


def _pose_diff(pred: dict, s: WorldState) -> float:
    e = WorldState.model_validate(pred)
    return max(abs(getattr(e.objects[k].pose, c) - getattr(s.objects[k].pose, c)) for k in e.objects for c in "xy")


# ------------------------------------------------------------------ preflight P0-P4 (scripted, no model)

def preflight(out: Path):
    """v1 preflight (run once: traces/f039_phase1_v1, failed P0/P1/P4; kept for the audit trail, superseded by
    preflight_v2). Uses the worker reach as checker bounds."""
    if out.exists():
        sys.exit(f"{out} exists")
    out.mkdir(parents=True)
    hashes = {p: sha((ROOT / p).read_bytes()) for p in SRC}
    f038_ok = {p: sha((ROOT / p).read_bytes()).startswith(v) for p, v in F038_FROZEN.items()}
    assert all(f038_ok.values()), f038_ok
    R = {"source_sha256": hashes, "script_sha256": sha(Path(__file__).read_bytes()), "f038_frozen_unchanged": f038_ok}
    gates = {}
    t0 = time.time()
    with F039Env() as env:
        # ---- P0: deterministic four-object reset (each assignment twice)
        p0 = {}
        for a in ASSIGN:
            t = task_of("V1" if a == "A" else "V3")
            obs = [env.reset(t, seed=0) for _ in range(2)]
            info = env.backend_info
            err = max(math.hypot(obs[0].objects[k].pose.x - x, obs[0].objects[k].pose.y - y) for k, (_, x, y) in t.layout.items())
            p0[a] = {"max_layout_err_m": err, "max_abs_z": max(abs(obs[0].objects[c].pose.z) for c in CUBES),
                     "tilt_deg": info["init"]["tilt_deg"], "repeat_identical": obs[0] == obs[1],
                     "repeat_max_diff": p1.states_equal(obs[0].model_dump(mode="json"), obs[1].model_dump(mode="json"))[1],
                     "observation": obs[0].model_dump(mode="json")}
        R["backend_info"] = info
        R["P0"] = p0
        gates["P0_reset"] = all(v["max_layout_err_m"] <= 1e-3 and v["max_abs_z"] <= 1e-3 and max(v["tilt_deg"].values()) < 1.0 and v["repeat_identical"]
                                for v in p0.values()) and info["reach"] == EXPECTED_REACH and info["place_clearance"] == 0.09 and \
            {k: info["cubes"][k]["model"].split("/")[2] for k in CUBES} == ASSETS
        bounds, clearance = tuple(info["reach"]), info["place_clearance"] + PLACE_TOL
        # ---- P1: per-asset pick/place reliability, all four slots occupied (crowded placements)
        p1r = {c: [] for c in CUBES}
        s = env.reset(task_of("V1"), seed=0)
        for c in CUBES:
            home = [s.objects[c].pose.x, s.objects[c].pose.y]
            for dest in P1_POINTS:
                for target in (dest, home):
                    before = env.observe()
                    pa = PickArgs(object_id=c, x=before.objects[c].pose.x, y=before.objects[c].pose.y)
                    o1 = env.execute("pick", pa)
                    mid = env.observe()
                    v1 = verify("pick", pa, before, o1, mid) if o1.ok else None
                    rec = {"cube": c, "to": list(target), "crowded": list(target) in (home, list(STAGING_REF)),
                           "pick_ok": o1.ok, "pick_code": o1.failure and o1.failure.code.value, "pick_detail": o1.failure and o1.failure.detail,
                           "pick_verify": v1 and v1.model_dump(mode="json")}
                    if o1.ok:
                        la = PlaceArgs(x=target[0], y=target[1])
                        o2 = env.execute("place", la)
                        after = env.observe()
                        v2 = verify("place", la, mid, o2, after) if o2.ok else None
                        p = after.objects[c].pose
                        rec.update({"place_ok": o2.ok, "place_code": o2.failure and o2.failure.code.value,
                                    "place_detail": o2.failure and o2.failure.detail, "place_verify": v2 and v2.model_dump(mode="json"),
                                    "err_xy": math.hypot(p.x - target[0], p.y - target[1]), "z": p.z, "holding": after.gripper.holding,
                                    "min_resting_dist": _min_rest_dist(after), "uninvolved_disp": o2.info.get("uninvolved_displacement"),
                                    "tilt": o2.info.get("tilt_deg", {}).get(c)})
                    rec["success"] = bool(o1.ok and v1 is None and rec.get("place_ok") and rec.get("place_verify") is None and
                                          rec["err_xy"] <= PLACE_TOL and abs(rec["z"]) <= REST_Z and rec["holding"] is None)
                    p1r[c].append(rec)
                    print("P1", c, target, rec["success"], rec.get("pick_code"), rec.get("place_code"), round(rec.get("err_xy", -1), 4), flush=True)
                    if not rec["success"]:
                        break
                if not p1r[c][-1]["success"]:
                    break
        R["P1"] = p1r
        gates["P1_assets"] = all(len(v) == 2 * len(P1_POINTS) and all(r["success"] for r in v) for v in p1r.values()) and \
            min(r["min_resting_dist"] for v in p1r.values() for r in v) >= 0.09
    # ---- P2: scripted minimum-action solution per variant through AgentLoop + PlanFollower (dual checks)
    p2 = {}
    for v in VARIANTS:
        rec = {}

        with F039Env() as env:
            t = task_of(v)
            env.reset(t, seed=0)
            info = env.backend_info
            bounds, clearance = tuple(info["reach"]), info["place_clearance"] + PLACE_TOL

            def src(state, reason, v=v, rec=rec, bounds=bounds, clearance=clearance):
                ps = project(state)
                ops = P(reference_plan(v))
                cp = pc.check_plan(ops, CHECK_TASK, ps, bounds=bounds, clearance=clearance)
                cr = pc.check_plan(ops, CHECK_TASK, state, bounds=bounds, clearance=clearance)
                rec.update({"initial_raw": state.model_dump(mode="json"), "initial_projected": ps.model_dump(mode="json"),
                            "valid_projected": cp["valid"], "valid_raw": cr["valid"], "predicted": cr["predicted_states"]})
                return {"ops": reference_plan(v), "check": cr} if cp["valid"] and cr["valid"] else None

            fol = pc.PlanFollower(source=src, max_replans=0, tolerances=PHYSICAL_TOLERANCES)
            loop = AgentLoop(env, fol, trace_dir=out / "P2" / v, **h.BUDGETS)
            r = loop.run(t, seed=0)
            final = env.observe()
        ev = loop.tracer.events
        calls = {e["call_id"]: e for e in ev if e["event"] == "tool_call"}
        res = [e for e in ev if e["event"] == "tool_result" and calls[e["call_id"]]["name"] in ("pick", "place")]
        phys = [{"call": calls[e["call_id"]]["name"], "args": calls[e["call_id"]]["args"], "ok": e["ok"],
                 "code": None if e["ok"] else e["error"]["code"],
                 "verify_ok": next((x["ok"] for x in ev if x["event"] == "verify" and x["call_id"] == e["call_id"]), None),
                 "state": e["world_state"]} for e in res]
        diffs = [_pose_diff(rec["predicted"][i], WorldState.model_validate(p["state"])) for i, p in enumerate(phys)] if rec.get("predicted") else []
        places = [WorldState.model_validate(p["state"]) for p in phys if p["call"] == "place"]
        rec.update({"termination": r.reason, "loop_success_goal_empty": r.success, "follower_stopped": fol.stopped, "follower_log": fol.log,
                    "physical": [{k: x for k, x in p.items() if k != "state"} for p in phys], "n_physical": len(phys),
                    "result_states": [p["state"] for p in phys],
                    "rejections": sum(not p["ok"] for p in phys), "validation_errors": [e["failure"] for e in ev if e["event"] == "validation_error"],
                    "predicted_vs_observed_max_m": max(diffs) if diffs else None, "predicted_vs_observed_per_action_m": diffs,
                    "min_resting_dist_after_places": min(_min_rest_dist(s_) for s_ in places) if places else None,
                    "outcome_privileged": outcome(v, final), "final_state": final.model_dump(mode="json"), "trace": str(r.trace_path)})
        p2[v] = rec
        print("P2", v, r.reason, rec["n_physical"], rec["rejections"], rec["outcome_privileged"]["met"],
              round(rec["predicted_vs_observed_max_m"] or -1, 4), round(rec["min_resting_dist_after_places"] or -1, 4), flush=True)
    R["P2"] = p2
    gates["P2_reference_solutions"] = all(x["valid_projected"] and x["valid_raw"] and x["n_physical"] == 10 and x["rejections"] == 0 and
                                          not x["validation_errors"] and x["follower_stopped"] is None and x["outcome_privileged"]["met"] and
                                          all(p["verify_ok"] for p in x["physical"]) and x["min_resting_dist_after_places"] >= 0.09
                                          for x in p2.values())
    # ---- P3: checker acceptance / rejection on the actual initial states (raw and projected)
    p3 = {}
    for v in VARIANTS:
        a, d = VARIANTS[v]
        A = ASSIGN[a]
        c0, start = A[RING_CW[0]], RING_CW[0]
        occ_cube = A[successor(start, d)]  # its required slot is still occupied after c0 is staged
        probes = {"reference": (reference_plan(v), True, None),
                  "direct_cycle_no_staging": ([PK(c0), PR(c0, required(v)[c0]), {"op": "finish"}], False, "DESTINATION_OCCUPIED"),
                  "staging_front_edge_clearance": ([PK(c0), PX(c0, 0.0, -0.12), {"op": "finish"}], False, "DESTINATION_OCCUPIED"),
                  "staging_out_of_reach": ([PK(c0), PX(c0, 0.0, 0.33), {"op": "finish"}], False, "OUT_OF_WORKSPACE"),
                  "occupied_slot_mid_plan": ([PK(c0), PX(c0, *STAGING_REF), PK(occ_cube), PR(occ_cube, required(v)[occ_cube]), {"op": "finish"}],
                                             False, "DESTINATION_OCCUPIED"),
                  "missing_finish": (reference_plan(v)[:-1], False, "MISSING_FINISH"),
                  "wrong_direction_feasible": (reference_plan({"V1": "V2", "V2": "V1", "V3": "V4", "V4": "V3"}[v]), True, None)}
        res = {}
        for kind in ("initial_raw", "initial_projected"):
            st = WorldState.model_validate(p2[v][kind])
            for name, (ops, want_valid, want_code) in probes.items():
                cr = pc.check_plan(P(ops), CHECK_TASK, st, bounds=bounds, clearance=clearance)
                code = cr["failure"] and cr["failure"]["code"]
                res[f"{kind}:{name}"] = {"valid": cr["valid"], "code": code, "pass": cr["valid"] == want_valid and (want_code is None or code == want_code),
                                         "feedback": None if cr["valid"] else pc.feedback(cr)}
        sc_wrong = score_ops(P(probes["wrong_direction_feasible"][0]), v, WorldState.model_validate(p2[v]["initial_projected"]), bounds, clearance)
        res["wrong_direction_scored_incorrect"] = {"pass": not sc_wrong["assignment_correct"], "n_correct": sc_wrong["n_correct"]}
        p3[v] = res
    R["P3"] = p3
    gates["P3_checker"] = all(x["pass"] for v in p3.values() for x in v.values()) and \
        all(x["predicted_vs_observed_max_m"] is not None and x["predicted_vs_observed_max_m"] <= PLACE_TOL for x in p2.values())
    # ---- P4: graph correctness, determinism, isolation on the actual (projected) states, incl. every intermediate state
    p4 = {}
    states = {v: WorldState.model_validate(p2[v]["initial_projected"]) for v in VARIANTS}
    for v in VARIANTS:
        p4[f"{v}_initial"] = graph_consistency(states[v])
        for i, s_ in enumerate(p2[v]["result_states"]):
            p4[f"{v}_after_action_{i}"] = graph_consistency(project(WorldState.model_validate(s_)))
    contracts = f33.contracts(bounds, info["place_clearance"])
    msgs = {f"{c}/{v}": planning_message(states[v], c, contracts, INSTRUCTION[VARIANTS[v][1]]) for c, v in RUN_ORDER}
    mc, leaks = message_checks(msgs, states)
    p4["messages"] = mc
    p4["same_assignment_same_initial_state"] = states["V1"] == states["V2"] and states["V3"] == states["V4"]
    p4["build_graph_takes_only_state"] = build_graph.__code__.co_argcount == 1 and build_graph.__code__.co_varnames[0] == "s"
    fbs = [x["feedback"] for v in p3.values() for k, x in v.items() if k.startswith("initial_projected:") and x.get("feedback")]
    fbs.append(pc.feedback(None, {"status": "json_invalid", "detail": "x"}))
    p4["feedback_clean"] = {"n_feedback_texts": len(fbs) >= 13,
                            "no_tokens": not [tok for f in fbs for tok in TOKENS if tok in f],
                            "no_required_mapping": not any(f'"{c}": "{s_}"' in f for f in fbs for v in VARIANTS for c, s_ in required(v).items())}
    R["P4"] = p4
    R["P4_leaks"] = leaks
    gates["P4_graph_and_isolation"] = all(all(x.values()) if isinstance(x, dict) else x for x in p4.values())
    R["gates"] = gates
    R["wall_s"] = round(time.time() - t0, 1)
    R["messages_preview_sha256"] = {k: sha(m.encode()) for k, m in msgs.items()}
    (out / "preflight.json").write_text(json.dumps(R, indent=1, default=str))
    print(json.dumps(gates, indent=1))


# ------------------------------------------------------------------ preflight v2 (approved corrections)

def _p1_asset_reliability(env, points, bounds_plan):
    """All four cubes in their slots (layout A); for each cube: slot -> point -> slot for every point; picks always from
    the actual observed landing pose; landings checked against the planning bounds."""
    p1r = {c: [] for c in CUBES}
    s = env.reset(task_of("V1"), seed=0)
    x0, x1, y0, y1 = bounds_plan
    for c in CUBES:
        home = [s.objects[c].pose.x, s.objects[c].pose.y]
        for dest in points:
            for target in (list(dest), home):
                before = env.observe()
                land_prev = [before.objects[c].pose.x, before.objects[c].pose.y]
                pa = PickArgs(object_id=c, x=land_prev[0], y=land_prev[1])
                o1 = env.execute("pick", pa)
                mid = env.observe()
                v1 = verify("pick", pa, before, o1, mid) if o1.ok else None
                rec = {"cube": c, "picked_from_observed": land_prev, "to": target, "crowded": target in (home, list(STAGING_REF)),
                       "pick_ok": o1.ok, "pick_code": o1.failure and o1.failure.code.value, "pick_detail": o1.failure and o1.failure.detail,
                       "pick_verify": v1 and v1.model_dump(mode="json")}
                if o1.ok:
                    la = PlaceArgs(x=target[0], y=target[1])
                    o2 = env.execute("place", la)
                    after = env.observe()
                    v2 = verify("place", la, mid, o2, after) if o2.ok else None
                    q = after.objects[c].pose
                    rec.update({"place_ok": o2.ok, "place_code": o2.failure and o2.failure.code.value,
                                "place_detail": o2.failure and o2.failure.detail, "place_verify": v2 and v2.model_dump(mode="json"),
                                "landing": [q.x, q.y, q.z], "err_xy": math.hypot(q.x - target[0], q.y - target[1]),
                                "landing_within_planning_bounds": x0 <= q.x <= x1 and y0 <= q.y <= y1, "holding": after.gripper.holding,
                                "min_resting_dist": _min_rest_dist(after), "uninvolved_disp": o2.info.get("uninvolved_displacement"),
                                "tilt": o2.info.get("tilt_deg", {}).get(c)})
                rec["success"] = bool(o1.ok and v1 is None and rec.get("place_ok") and rec.get("place_verify") is None and
                                      rec["err_xy"] <= PLACE_TOL and abs(rec["landing"][2]) <= REST_Z and rec["holding"] is None)
                p1r[c].append(rec)
                print("P1v2", c, [round(x, 3) for x in target], rec["success"], rec.get("pick_code"), rec.get("place_code"),
                      round(rec.get("err_xy", -1), 4), flush=True)
    return p1r


def _p3_probes(v):
    a, d = VARIANTS[v]
    A = ASSIGN[a]
    c0, start = A[RING_CW[0]], RING_CW[0]
    occ_cube = A[successor(start, d)]
    return {"reference": (reference_plan(v), True, None),
            "direct_cycle_no_staging": ([PK(c0), PR(c0, required(v)[c0]), {"op": "finish"}], False, "DESTINATION_OCCUPIED"),
            "staging_front_clearance": ([PK(c0), PX(c0, 0.0, -0.10), {"op": "finish"}], False, "DESTINATION_OCCUPIED"),
            "staging_beyond_planning_x": ([PK(c0), PX(c0, 0.14, 0.065), {"op": "finish"}], False, "OUT_OF_WORKSPACE"),
            "staging_beyond_planning_y": ([PK(c0), PX(c0, 0.0, 0.29), {"op": "finish"}], False, "OUT_OF_WORKSPACE"),
            "staging_out_of_worker_reach": ([PK(c0), PX(c0, 0.0, 0.33), {"op": "finish"}], False, "OUT_OF_WORKSPACE"),
            "occupied_slot_mid_plan": ([PK(c0), PX(c0, *STAGING_REF), PK(occ_cube), PR(occ_cube, required(v)[occ_cube]), {"op": "finish"}],
                                       False, "DESTINATION_OCCUPIED"),
            "missing_finish": (reference_plan(v)[:-1], False, "MISSING_FINISH"),
            "wrong_direction_feasible": (reference_plan({"V1": "V2", "V2": "V1", "V3": "V4", "V4": "V3"}[v]), True, None)}


def preflight_v2(v1_dir: Path, out: Path):
    if out.exists():
        sys.exit(f"{out} exists")
    v1_raw = (v1_dir / "preflight.json").read_bytes()
    V1 = json.loads(v1_raw)
    assert V1["script_sha256"] == sha((v1_dir / "f039_scene_graph_v1_snapshot.py").read_bytes()), "v1 snapshot mismatch"
    f038_ok = {p: sha((ROOT / p).read_bytes()).startswith(v) for p, v in F038_FROZEN.items()}
    assert all(f038_ok.values()), f038_ok
    src_now = {p: sha((ROOT / p).read_bytes()) for p in SRC}
    out.mkdir(parents=True)
    R = {"version": "v2", "corrections": {
            "P0": "evaluation limits revised to 2 mm / 5 deg (approved); reassessed from the recorded v1 reset measurements",
            "P1": "conservative planning bounds (worker reach minus 0.02 m) for contracts, checker and probes; test points "
                  "(0.125, 0.065) and (0.0, 0.275); full P1 coverage rerun; worker reach and safety checks unchanged",
            "P4": "generic token 'required' removed from the leak blacklist; required-binding scan (mapping_disclosed) kept, with positive controls",
            "P3": "front clearance probe moved from (0,-0.12) (now outside planning y) to (0,-0.10); planning-bound probes added"},
         "v1_preflight_sha256": sha(v1_raw), "v1_gates": V1["gates"], "v1_script_sha256": V1["script_sha256"],
         "planning_bounds": PLANNING_BOUNDS, "worker_reach": EXPECTED_REACH, "p0_limits": P0_LIMITS, "p1_points": P1_POINTS_V2,
         "source_sha256": src_now, "script_sha256": sha(Path(__file__).read_bytes()), "f038_frozen_unchanged": f038_ok}
    gates = {}
    # ---- P0: reassess the recorded v1 reset measurements with both limit sets (no rerun)
    p0 = {}
    for lim_name, lim in P0_LIMITS.items():
        p0[lim_name] = {a: {"max_layout_err_m": x["max_layout_err_m"], "max_tilt_deg": max(x["tilt_deg"].values()),
                            "pass": x["max_layout_err_m"] <= lim["max_settle_shift_m"] and x["max_abs_z"] <= 1e-3
                                    and max(x["tilt_deg"].values()) <= lim["max_tilt_deg"] and x["repeat_identical"]}
                        for a, x in V1["P0"].items()}
    R["P0"] = p0
    info = V1["backend_info"]
    gates["P0_reset"] = all(x["pass"] for x in p0["v2_approved"].values()) and info["reach"] == EXPECTED_REACH and \
        info["place_clearance"] == 0.09 and {k: info["cubes"][k]["model"].split("/")[2] for k in CUBES} == ASSETS
    R["P0_v1_original_limits_pass"] = all(x["pass"] for x in p0["v1_original"].values())
    # ---- P1: rerun, all four cubes, conservative test points
    t0 = time.time()
    with F039Env() as env:
        p1r = _p1_asset_reliability(env, P1_POINTS_V2, PLANNING_BOUNDS)
        info_now = env.backend_info
    R["P1"] = p1r
    R["P1_wall_s"] = round(time.time() - t0, 1)
    # layout-independent backend facts only: z_ref is the settled height at the last reset's layout (v2 first run compared
    # it across different layouts and failed; see traces/f039_phase1_v2)
    stable = lambda i: {"reach": i["reach"], "place_clearance": i["place_clearance"], "frame": i["frame"],  # noqa: E731
                        "cubes": {k: {f: c[f] for f in ("model", "model_sha256", "size", "mass")} for k, c in i["cubes"].items()}}
    R["P1_backend_info"] = info_now
    R["P1_backend_info_same_as_v1"] = stable(info_now) == stable(info)
    R["P1_z_ref_diff_vs_v1_m"] = {k: info_now["cubes"][k]["z_ref"] - info["cubes"][k]["z_ref"] for k in CUBES}
    gates["P1_assets"] = all(len(x) == 2 * len(P1_POINTS_V2) and all(r["success"] for r in x) for x in p1r.values()) and \
        min(r["min_resting_dist"] for x in p1r.values() for r in x) >= 0.09 and R["P1_backend_info_same_as_v1"]
    # ---- P2: recorded physical executions (v1, unchanged plans and controller), plan validity under planning bounds
    p2 = {}
    for v in VARIANTS:
        x = V1["P2"][v]
        ops = P(reference_plan(v))
        p2[v] = {"physical_v1": {"n_physical": x["n_physical"], "rejections": x["rejections"], "outcome_met": x["outcome_privileged"]["met"],
                                 "follower_stopped": x["follower_stopped"], "predicted_vs_observed_max_m": x["predicted_vs_observed_max_m"],
                                 "min_resting_dist_after_places": x["min_resting_dist_after_places"]},
                 "valid_planning_bounds_raw": pc.check_plan(ops, CHECK_TASK, WorldState.model_validate(x["initial_raw"]),
                                                            bounds=PLANNING_BOUNDS, clearance=CLEARANCE)["valid"],
                 "valid_planning_bounds_projected": pc.check_plan(ops, CHECK_TASK, WorldState.model_validate(x["initial_projected"]),
                                                                  bounds=PLANNING_BOUNDS, clearance=CLEARANCE)["valid"],
                 "all_v1_landings_within_planning_bounds": all(
                     PLANNING_BOUNDS[0] <= o["pose"]["x"] <= PLANNING_BOUNDS[1] and PLANNING_BOUNDS[2] <= o["pose"]["y"] <= PLANNING_BOUNDS[3]
                     for s_ in x["result_states"] for k, o in s_["objects"].items() if o["kind"] == "cube")}
    R["P2"] = p2
    R["P2_v1_records"] = {v: {k: V1["P2"][v][k] for k in ("initial_raw", "initial_projected", "result_states")} for v in VARIANTS}
    gates["P2_reference_solutions"] = V1["gates"]["P2_reference_solutions"] and all(
        x["valid_planning_bounds_raw"] and x["valid_planning_bounds_projected"] and x["all_v1_landings_within_planning_bounds"] for x in p2.values())
    # ---- P3: probes under planning bounds (raw and projected initial states)
    p3 = {}
    for v in VARIANTS:
        res = {}
        for kind in ("initial_raw", "initial_projected"):
            st = WorldState.model_validate(V1["P2"][v][kind])
            for name, (ops, want_valid, want_code) in _p3_probes(v).items():
                cr = pc.check_plan(P(ops), CHECK_TASK, st, bounds=PLANNING_BOUNDS, clearance=CLEARANCE)
                code = cr["failure"] and cr["failure"]["code"]
                res[f"{kind}:{name}"] = {"valid": cr["valid"], "code": code, "feedback": None if cr["valid"] else pc.feedback(cr),
                                         "pass": cr["valid"] == want_valid and (want_code is None or code == want_code)}
        sw = score_ops(P(_p3_probes(v)["wrong_direction_feasible"][0]), v, WorldState.model_validate(V1["P2"][v]["initial_projected"]),
                       PLANNING_BOUNDS, CLEARANCE)
        res["wrong_direction_scored_incorrect"] = {"pass": not sw["assignment_correct"], "n_correct": sw["n_correct"]}
        p3[v] = res
    R["P3"] = p3
    gates["P3_checker"] = all(x["pass"] for v in p3.values() for x in v.values()) and \
        all(V1["P2"][v]["predicted_vs_observed_max_m"] <= PLACE_TOL for v in VARIANTS)
    # ---- P4: offline graph and isolation checks on the recorded states, planning-bound contracts, revised token list
    p4 = {}
    states = {v: WorldState.model_validate(V1["P2"][v]["initial_projected"]) for v in VARIANTS}
    for v in VARIANTS:
        p4[f"{v}_initial"] = graph_consistency(states[v])
        for i, s_ in enumerate(V1["P2"][v]["result_states"]):
            p4[f"{v}_after_action_{i}"] = graph_consistency(project(WorldState.model_validate(s_)))
    contracts = f33.contracts(PLANNING_BOUNDS, info["place_clearance"])
    msgs = {f"{c}/{v}": planning_message(states[v], c, contracts, INSTRUCTION[VARIANTS[v][1]]) for c, v in RUN_ORDER}
    mc, leaks = message_checks(msgs, states)
    p4["messages"] = mc
    p4["same_assignment_same_initial_state"] = states["V1"] == states["V2"] and states["V3"] == states["V4"]
    p4["build_graph_takes_only_state"] = build_graph.__code__.co_argcount == 1 and build_graph.__code__.co_varnames[0] == "s"
    fbs = [x["feedback"] for v in p3.values() for k, x in v.items() if k.startswith("initial_projected:") and x.get("feedback")]
    fbs.append(pc.feedback(None, {"status": "json_invalid", "detail": "x"}))
    p4["feedback_clean"] = {"n_feedback_texts": len(fbs) >= 25, "no_tokens": not [tok for f in fbs for tok in TOKENS if tok in f],
                            "no_required_mapping": not [x for f in fbs for x in mapping_disclosed(f)]}
    p4["planning_bounds_consistent"] = {
        "contracts_state_planning_x": f"x in [{PLANNING_BOUNDS[0]}, {PLANNING_BOUNDS[1]}]" in contracts,
        "contracts_state_planning_y": f"y in [{PLANNING_BOUNDS[2]}, {PLANNING_BOUNDS[3]}]" in contracts,
        "contracts_do_not_state_worker_reach": f"x in [{EXPECTED_REACH[0]}, {EXPECTED_REACH[1]}]" not in contracts,
        "every_message_has_these_contracts": all(contracts in m for m in msgs.values())}
    R["P4"] = p4
    R["P4_leaks"] = leaks
    gates["P4_graph_and_isolation"] = all(all(x.values()) if isinstance(x, dict) else x for x in p4.values())
    R["gates"] = gates
    R["contracts"] = contracts
    R["messages_preview_sha256"] = {k: sha(m.encode()) for k, m in msgs.items()}
    (out / "preflight.json").write_text(json.dumps(R, indent=1, default=str))
    print(json.dumps(gates, indent=1))


# ------------------------------------------------------------------ freeze (only after the v2 preflight passed)

def freeze(out: Path):
    pf_raw = (out / "preflight.json").read_bytes()
    pf = json.loads(pf_raw)
    assert pf.get("version") == "v2" and all(pf["gates"].values()), pf["gates"]
    assert not (out / "inputs.json").exists(), "already frozen"
    assert pf["script_sha256"] == sha(Path(__file__).read_bytes()), "script changed since preflight"
    assert pf["source_sha256"] == {p: sha((ROOT / p).read_bytes()) for p in SRC}, "sources changed since preflight"
    pcl = 0.09
    contracts = f33.contracts(PLANNING_BOUNDS, pcl)
    states = {v: WorldState.model_validate(pf["P2_v1_records"][v]["initial_projected"]) for v in VARIANTS}
    msgs = {f"{c}/{v}": planning_message(states[v], c, contracts, INSTRUCTION[VARIANTS[v][1]]) for c, v in RUN_ORDER}
    ck, leaks = message_checks(msgs, states)
    ck["messages_equal_preflight_preview"] = {k: sha(m.encode()) for k, m in msgs.items()} == pf["messages_preview_sha256"]
    ck["contracts_equal_preflight"] = contracts == pf["contracts"]
    ck["contracts_and_checker_use_planning_bounds"] = all(pf["P4"]["planning_bounds_consistent"].values()) and \
        all(pc.check_plan(P(reference_plan(v)), CHECK_TASK, states[v], bounds=PLANNING_BOUNDS, clearance=CLEARANCE)["valid"] for v in VARIANTS)
    ck["f038_frozen_unchanged"] = all(sha((ROOT / p).read_bytes()).startswith(v) for p, v in F038_FROZEN.items())
    est = {k: round((len(m) + len(SYSTEM_PROMPT)) * 0.40) for k, m in msgs.items()}
    ck["estimated_prompt_tokens_below_10k"] = max(est.values()) < 10000
    inputs = {"backend": SCENE, "assets": ASSETS, "slots": SLOTS, "variants": VARIANTS, "instructions": INSTRUCTION,
              "run_order": RUN_ORDER, "messages": msgs, "messages_sha256": {k: sha(m.encode()) for k, m in msgs.items()},
              "system_prompt": SYSTEM_PROMPT, "system_prompt_sha256": sha(SYSTEM_PROMPT.encode()), "frame": FRAME, "plan_line": PLAN_LINE,
              "graph_header": HEAD_G, "graph_rules": {"relation_margin_m": REL_MARGIN, "clearance_m": CLEARANCE},
              "projection": "proj1 (f038_phase3_projection.project): pose coordinates rounded to 3 decimals, -0.0 -> 0.0",
              "model": c16.MODEL, "request": f28.REQUEST, "max_revisions": 2, "continuation_max_replans": 0,
              "agentloop_budgets": h.BUDGETS, "planning_bounds": PLANNING_BOUNDS, "worker_reach": EXPECTED_REACH,
              "bounds_note": "contracts and every checker call use the planning bounds; the worker's physical reach and safety checks are unchanged",
              "clearance": CLEARANCE, "contracts": contracts, "revision_feedback": "production plan_check.feedback (unchanged)",
              "plan_checks": "projected-state check (feedback source) then full-precision authoritative check, both with the planning "
                             "bounds; execute only if both accept; projected-accept / full-reject ends the episode with no feedback",
              "outcome": "outcome(): each cube resting in its required slot (in_region), |z| <= 0.025, not held (privileged)",
              "required_privileged": {v: required(v) for v in VARIANTS}, "ring_cw_privileged": RING_CW,
              "scoring": "score_first / score_ops (planning bounds): strict parse; final slot per cube vs required; feasibility; "
                         "physical actions; temporary places; malformed replies: f038_phase2.extract_diagnostic, recorded only",
              "checks": ck, "leaks": leaks, "estimated_prompt_tokens": est, "preflight_sha256": sha(pf_raw),
              "source_sha256": {p: sha((ROOT / p).read_bytes()) for p in SRC}, "script_sha256": sha(Path(__file__).read_bytes())}
    print(json.dumps(ck, indent=1))
    print("estimated prompt tokens", est)
    assert all(ck.values()), {k: v for k, v in ck.items() if not v}
    raw = json.dumps(inputs, indent=1, default=str).encode()
    (out / "inputs.json").write_bytes(raw)
    (out / "inputs.sha256").write_text(hashlib.sha256(raw).hexdigest())
    os.chmod(out / "inputs.json", 0o444)
    print("frozen", hashlib.sha256(raw).hexdigest(), {k: v[:12] for k, v in inputs["messages_sha256"].items()})


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "selftest":
        selftest()
    elif mode == "preflight":
        preflight(ROOT / "traces" / Path(sys.argv[2]).name)
    elif mode == "preflight_v2":
        preflight_v2(ROOT / "traces" / Path(sys.argv[2]).name, ROOT / "traces" / Path(sys.argv[3]).name)
    elif mode == "freeze":
        freeze(ROOT / "traces" / Path(sys.argv[2]).name)
    else:
        sys.exit("selftest | preflight <out> (v1, superseded) | preflight_v2 <v1_dir> <out> | freeze <out>")
