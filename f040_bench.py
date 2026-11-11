#!/usr/bin/env python3
"""F040: RoboCasa manipulation benchmark (evaluation only; uncommitted).

  python f040_bench.py selftest                              offline: generator, references, scorer, parser, prompts,
                                                             leak scan, runner (mock backend, scripted chat) - no sim
  python f040_bench.py generate traces/f040_bench_v1          write all instances (dev / heldout / f8 / probe) + hashes
  python f040_bench.py preflight traces/f040_bench_v1         scripted reference execution in RoboCasa (pilot sample)
  python f040_bench.py freeze_pilot traces/f040_bench_v1      freeze the Swift pilot inputs (one dev instance per family)
  F040_ALLOW=1 python f040_bench.py pilot traces/f040_bench_v1 [--max-jobs N]   Swift pilot (resumable, call budget)

Backend: f040_robocasa_worker.py (F038/F039 RoboCasa counter, scripted top-down controller and safety monitors,
unchanged; cube subset per instance) through F040Env, the production RobosuiteEnv client launching that worker.
Skills: observe, pick, place (x, y or region), finish. Planning bounds PB = worker reach minus 0.02 m (F039 v2b);
checker clearance 0.11 m; one cube per region. Nothing is stacked, rotated or put in containers.

Families (structure, not wording, differs; every instance is generated from its seed):
  F1 delivery         k cubes to k free slots (order free)                         LB = k moves
  F2 clearing         goal slots occupied by cubes without goals (blockers)         LB = k + b
  F3 chain            c1 -> slot of c2 -> ... -> cd -> free slot (order forced)     LB = d
  F4 cycles           permutation of cubes over full slots (2-, 3-, 4-cycles)       LB = misplaced + cycles
  F5 restoration      temporarily put A in B's slot, then restore every cube        LB = 4 (+ milestone)
  F6 selection        the cube picked out by a spatial relation goes to a free slot  LB = 1 (others stay)
  F7 zone placement   place a cube anywhere in a stated zone, clear of the others   LB = 1 (others stay)
  F8 composition      held-out only: selection + clearing, swap + delivery          LB = 2 / 4
LB is a lower bound on pick/place pairs valid in continuous space (each required object move needs >= 1 move; a
cycle whose members' targets are all occupied needs one extra move; F5 needs the blocker out, A in, A out, blocker
back). The constructive reference plan has exactly LB moves, so it is optimal; this is certified by the bound, not by
a discretized search. Staging points come from a 1 cm lattice and are only evidence of feasibility.

Isolation: TaskSpec goal empty (finish never rejected; no goal feedback); checker = kinds only, PB, clearance 0.11;
goals, milestones, references and answers live in the instance's private fields and are never shown to the agent;
the privileged scorer evaluates the final simulator state and the per-action states.
Baseline agent (registered before evaluation): Swift swift15-27b:iq3xxs-ctx16k, temperature 0, thinking off, 16K;
verified full-plan generation; <= 2 checker-guided revisions; <= 1 execution-triggered replan; client timeout 600 s;
strict parser with a conservative single-plan extraction fallback (accepted only if exactly one distinct plan
parses; then the same schema and feasibility checks); strict-format success tracked separately.
"""
import hashlib
import json
import math
import os
import platform
import random
import re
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
from f032_eval import load_only_context_check  # v3b: missing import (pilot startup NameError)
from f038_phase3_projection import project
from robot_agent import plan_check as pc
from robot_agent import planner as plnr
from robot_agent.executor import PHYSICAL_TOLERANCES
from robot_agent.goals import InRegion, TaskSpec
from robot_agent.loop import SYSTEM_PROMPT, AgentLoop
from robot_agent.robosuite_env import RobosuiteEnv
from robot_agent.skills import PLACE_TOL, tool_schemas
from robot_agent.world import REGION_HALF, WorldState

ROOT = h.ROOT
sha = h.sha
WORKER = ROOT / "f040_robocasa_worker.py"
PY_VAR = "F038_ROBOCASA_PYTHON"
SCENE = "f040_robocasa_counter"
WORKER_REACH = [-0.15, 0.15, -0.12, 0.30]
PB = (-0.13, 0.13, -0.10, 0.28)  # planning / checker bounds (unchanged)
# v2: every generated initial cube, slot, reference staging point and F7 zone lies inside GEN_BOUNDS = PB minus 0.01 m
# (v1 generated on PB itself; a cube generated at x = 0.13 settled at 0.1311 and could not be re-picked: dev-F4-001)
GEN_BOUNDS = (-0.12, 0.12, -0.09, 0.27)
BENCH_VERSION = "v4"
# v4: every generated independent-object spacing >= CLEARANCE + GEN_MARGIN = 0.115 m (v3 margin 1e-6: a cube generated
# 0.1105 m from a free slot settled to 0.109 m and the unchanged 0.11 m checker refused the reference: dev-F3-004)
# v3: F7 reference targets lie >= ZONE_REF_MARGIN inside every zone edge (v2: always on the edge; dev-F7-000 rested
# 0.03 mm outside its zone); >= 3 such interior valid points required. Zone definitions and instructions unchanged;
# the official in_zone predicate stays strict. F8 has no zone-placement template, so the rule does not apply there.
ZONE_REF_MARGIN = PLACE_TOL
REJECTIONS: list = []  # reasons recorded by the generators for the instance being drawn
CLEARANCE = 0.11
LATTICE = 0.01
POSE_TOL = 0.02
REST_Z = 0.025
REF_MARGIN = 0.03
CUBES = ["cube_red", "cube_blue", "cube_green", "cube_yellow"]
NAME = {"cube_red": "red cube", "cube_blue": "blue cube", "cube_green": "green cube", "cube_yellow": "yellow cube"}
FAMILIES = ["F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8"]
SPLITS = {"dev": {f: 6 for f in FAMILIES[:7]}, "heldout": {f: 12 for f in FAMILIES[:7]}, "f8": {"F8": 12}, "probe": {"F8": 1}}
SEED_BASE = {"dev": 100_000, "heldout": 500_000, "f8": 900_000, "probe": 950_000}
MAX_ATTEMPTS = 400
TIMEOUT_S = 600
MAX_REVISIONS = 2
MAX_REPLANS = 1
CALLS_PER_EPISODE = (1 + MAX_REVISIONS) * (1 + MAX_REPLANS)
FRAME = ("Coordinates are in metres on the counter top: x points to the robot's right, y points away from the robot, "
         "z points up. The slots are the target_region objects.")
PLAN_LINE = "Generate the plan starting from the current world state shown below."
INTERRUPT_LINE = "Execution was interrupted because the scene changed unexpectedly. Plan from the current observation."
TOKENS = p1.FORBIDDEN + ["f040", "layout", "half_x", "goal_binding", "lower_bound", "reference", "milestone", "answer",
                         "SugarCube", "IceCube", "sugar", "robocasa", "kitchen", "private", "referent"]
CATEGORIES = ("success", "goal", "planning_infeasible", "format", "control", "projection_disagreement", "budget", "infrastructure")


def PK(o):
    return {"op": "pick", "object_id": o}


def PX(o, x, y):
    return {"op": "place", "object_id": o, "destination": {"x": round(x, 3), "y": round(y, 3)}}


def PR(o, r):
    return {"op": "place", "object_id": o, "destination": {"region": r}}


FIN = {"op": "finish"}


def P(ops):
    return pc.parse_plan(json.dumps({"plan": ops}))[0]


def canon(x) -> str:
    return json.dumps(x, sort_keys=True, separators=(",", ":"))


# ------------------------------------------------------------------ geometry

LAT = [(round(i * LATTICE, 2), round(j * LATTICE, 2)) for i in range(round(GEN_BOUNDS[0] / LATTICE), round(GEN_BOUNDS[1] / LATTICE) + 1)
       for j in range(round(GEN_BOUNDS[2] / LATTICE), round(GEN_BOUNDS[3] / LATTICE) + 1)]  # generation lattice


def perm(rng, n):
    out = list(range(n))
    rng.shuffle(out)
    return out


def zone_margin(p, z):
    """Signed distance of p to the nearest zone edge (positive inside)."""
    return min(p[0] - z[0], z[1] - p[0], p[1] - z[2], z[3] - p[1])


def in_box(p, c, half=REGION_HALF):
    return abs(p[0] - c[0]) < half and abs(p[1] - c[1]) < half


GEN_MARGIN = 0.005  # v4 (v1-v3: 1e-6); generator only, the checker's 0.11 m clearance is unchanged


def clear_of(p, pts, d=CLEARANCE):
    return all(math.dist(p, q) >= d + GEN_MARGIN for q in pts)


def sample_points(rng, n, avoid, d=CLEARANCE, pool=None):
    pool = list(pool if pool is not None else LAT)
    order = perm(rng, len(pool))
    out = []
    for i in order:
        p = pool[i]
        if clear_of(p, list(avoid) + out, d):
            out.append(p)
            if len(out) == n:
                return out
    return None


def staging_points(cubes_xy, slots_xy, exclude=()):
    """Lattice points clear of every resting cube (except `exclude`) and every slot centre, outside every slot box."""
    pts = [p for k, p in cubes_xy.items() if k not in exclude]
    return [q for q in LAT if clear_of(q, pts) and clear_of(q, list(slots_xy.values())) and not any(in_box(q, s) for s in slots_xy.values())]


def best_point(cands, others):
    """Deterministic: the candidate maximising its distance to the nearest other point (ties: lattice order)."""
    return max(cands, key=lambda q: (min([math.dist(q, o) for o in others] or [9.0]), -cands.index(q))) if cands else None


# ------------------------------------------------------------------ instances

def _slots(rng, k):
    pts = sample_points(rng, k, [])
    if pts is None:
        return None
    names = [f"slot_{i + 1}" for i in perm(rng, k)]
    return dict(zip(names, pts))


def _cubes(rng, n):
    return [CUBES[i] for i in perm(rng, 4)[:n]]


def _inst(family, cubes_xy, slots, instruction, goals, reference, lb, signature, milestones=()):
    layout = {**{s: ["target_region", *xy] for s, xy in slots.items()}, **{c: ["cube", *xy] for c, xy in cubes_xy.items()}}
    return {"family": family, "cubes": sorted(cubes_xy), "slots": {k: list(v) for k, v in slots.items()}, "layout": layout,
            "instruction": instruction, "private": {"goals": goals, "milestones": list(milestones), "reference": reference,
                                                     "lower_bound_moves": lb},
            "signature": {"family": family, "n_cubes": len(cubes_xy), "n_slots": len(slots), **signature}}


def _join(parts):
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def gen_F1(rng):
    k = int(rng.randrange(2, 5))
    e = int(rng.randrange(0, 2))
    slots = _slots(rng, k + e)
    if slots is None:
        return None
    cs = _cubes(rng, k)
    free = sample_points(rng, k, slots.values())
    if free is None:
        return None
    goal_slots = [list(slots)[i] for i in perm(rng, len(slots))[:k]]
    cxy = dict(zip(cs, free))
    goals = [{"type": "in_region", "obj": c, "region": s} for c, s in zip(cs, goal_slots)]
    ref = [op for c, s in zip(cs, goal_slots) for op in (PK(c), PR(c, s))] + [FIN]
    instr = f"Put {_join([f'the {NAME[c]} in {s}' for c, s in zip(cs, goal_slots)])}."
    return _inst("F1", cxy, slots, instr, goals, ref, k, {"k": k, "extra_slots": e})


def gen_F2(rng):
    k = int(rng.randrange(1, 3))
    b = int(rng.randrange(1, min(k, 4 - k) + 1))
    e = int(rng.randrange(0, 2))
    slots = _slots(rng, k + e)
    if slots is None:
        return None
    cs = _cubes(rng, k + b)
    movers, blockers = cs[:k], cs[k:]
    names = list(slots)
    goal_slots = names[:k]
    free = sample_points(rng, k, slots.values())
    if free is None:
        return None
    cxy = dict(zip(movers, free))
    cxy.update({bl: slots[goal_slots[i]] for i, bl in enumerate(blockers)})
    ref, cur = [], dict(cxy)
    for bl in blockers:
        st = staging_points(cur, slots, exclude=(bl,))
        q = best_point(st, [p for kk, p in cur.items() if kk != bl] + list(slots.values()))
        if q is None:
            return None
        ref += [PK(bl), PX(bl, *q)]
        cur[bl] = q
    ref += [op for c, s in zip(movers, goal_slots) for op in (PK(c), PR(c, s))] + [FIN]
    goals = [{"type": "in_region", "obj": c, "region": s} for c, s in zip(movers, goal_slots)]
    instr = (f"Put {_join([f'the {NAME[c]} in {s}' for c, s in zip(movers, goal_slots)])}. Cubes without a goal may be "
             "moved anywhere that is not one of these slots.")
    return _inst("F2", cxy, slots, instr, goals, ref, k + b, {"k": k, "blockers": b, "extra_slots": e})


def gen_F3(rng):
    d = int(rng.randrange(2, 5))
    e = int(rng.randrange(0, 2)) if d < 4 else 0
    slots = _slots(rng, d + e)
    if slots is None:
        return None
    cs = _cubes(rng, d)
    names = list(slots)
    occ = {cs[i + 1]: names[i] for i in range(d - 1)}  # c2..cd sit in slots
    free_slot = names[d - 1]
    fp = sample_points(rng, 1, slots.values())
    if fp is None:
        return None
    cxy = {cs[0]: fp[0], **{c: slots[s] for c, s in occ.items()}}
    target = {cs[i]: occ[cs[i + 1]] for i in range(d - 1)}
    target[cs[-1]] = free_slot
    ref = [op for c in reversed(cs) for op in (PK(c), PR(c, target[c]))] + [FIN]
    order = [cs[i] for i in perm(rng, d)]
    goals = [{"type": "in_region", "obj": c, "region": target[c]} for c in order]
    instr = f"Put {_join([f'the {NAME[c]} in {target[c]}' for c in order])}."
    return _inst("F3", cxy, slots, instr, goals, ref, d, {"depth": d, "extra_slots": e})


CYCLE_TYPES = {2: [(2,)], 3: [(3,), (2, 1)], 4: [(4,), (2, 2), (3, 1)]}


def _cycle_plan(cycles, A, slots, cxy):
    """cycles: lists of slot names; A: slot -> cube. Stage the first member of each cycle, follow the chain back."""
    ref, cur = [], dict(cxy)
    for cyc in cycles:
        if len(cyc) < 2:
            continue
        succ = {cyc[i]: cyc[(i + 1) % len(cyc)] for i in range(len(cyc))}
        pred = {v: k for k, v in succ.items()}
        c0 = A[cyc[0]]
        st = staging_points(cur, slots, exclude=(c0,))
        q = best_point(st, [p for kk, p in cur.items() if kk != c0] + list(slots.values()))
        if q is None:
            return None
        ref += [PK(c0), PX(c0, *q)]
        cur[c0] = q
        vac = cyc[0]
        while pred[vac] != cyc[0]:
            c = A[pred[vac]]
            ref += [PK(c), PR(c, vac)]
            cur[c] = slots[vac]
            vac = pred[vac]
        ref += [PK(c0), PR(c0, vac)]
        cur[c0] = slots[vac]
    return ref


def gen_F4(rng):
    n = int(rng.randrange(2, 5))
    ctype = CYCLE_TYPES[n][int(rng.randrange(len(CYCLE_TYPES[n])))]
    e = int(rng.randrange(0, 2))
    slots = _slots(rng, n + e)
    if slots is None:
        return None
    names = list(slots)[:n]
    cs = _cubes(rng, n)
    A = dict(zip(names, cs))
    cxy = {c: slots[s] for s, c in A.items()}
    pm = perm(rng, n)
    cycles, i = [], 0
    for L in ctype:
        cycles.append([names[pm[j]] for j in range(i, i + L)])
        i += L
    target = {}
    for cyc in cycles:
        for j, s in enumerate(cyc):
            target[A[s]] = cyc[(j + 1) % len(cyc)]
    ref = _cycle_plan(cycles, A, slots, cxy)
    if ref is None:
        return None
    ref += [FIN]
    m = sum(target[c] != s for s, c in A.items())
    nc = sum(len(c) >= 2 for c in cycles)
    order = [cs[i] for i in perm(rng, n)]
    goals = [{"type": "in_region", "obj": c, "region": target[c]} for c in order]
    parts = [f"the {NAME[c]} in {target[c]}" if target[c] != next(s for s, cc in A.items() if cc == c) else
             f"the {NAME[c]} in {target[c]} (where it already is)" for c in order]
    instr = f"Rearrange the cubes so that every cube ends in its assigned slot: {_join(parts)}."
    return _inst("F4", cxy, slots, instr, goals, ref, m + nc, {"cycle_type": list(ctype), "extra_slots": e})


def gen_F5(rng):
    n = int(rng.randrange(2, 4))
    e = int(rng.randrange(0, 2))
    slots = _slots(rng, n + e)
    if slots is None:
        return None
    names = list(slots)[:n]
    cs = _cubes(rng, n)
    cxy = {c: slots[s] for c, s in zip(cs, names)}
    a, b = cs[0], cs[1]
    S = names[1]
    st = staging_points(cxy, slots, exclude=(b,))
    q = best_point(st, [p for kk, p in cxy.items() if kk != b] + list(slots.values()))
    if q is None:
        return None
    ref = [PK(b), PX(b, *q), PK(a), PR(a, S), PK(a), PX(a, *cxy[a]), PK(b), PR(b, S), FIN]
    goals = [{"type": "at_pose", "obj": c, "xy": list(cxy[c]), "tol": POSE_TOL} for c in cs]
    ms = [{"type": "in_region", "obj": a, "region": S}]
    instr = (f"Temporarily put the {NAME[a]} in {S}, which currently holds the {NAME[b]}. Afterwards, restore the "
             "original arrangement: every cube must end where it started.")
    return _inst("F5", cxy, slots, instr, goals, ref, 4, {"n": n, "extra_slots": e}, milestones=ms)


RELATIONS = {"closest_to_robot": ("the cube closest to the robot", lambda p, r: p[1]),
             "farthest_from_robot": ("the cube farthest from the robot", lambda p, r: -p[1]),
             "leftmost": ("the leftmost cube", lambda p, r: p[0]),
             "rightmost": ("the rightmost cube", lambda p, r: -p[0]),
             "closest_to_slot": ("the cube closest to {ref}", lambda p, r: math.dist(p, r))}


def _referent(rng, cxy, ref_xy):
    rel = list(RELATIONS)[int(rng.randrange(len(RELATIONS)))]
    if rel == "closest_to_slot" and ref_xy is None:
        return None
    key = RELATIONS[rel][1]
    vals = sorted((key(p, ref_xy), c) for c, p in cxy.items())
    if len(vals) < 2 or vals[1][0] - vals[0][0] < REF_MARGIN:
        return None
    return rel, vals[0][1], vals[1][0] - vals[0][0]


def gen_F6(rng):
    n = int(rng.randrange(3, 5))
    slots = _slots(rng, 2)
    if slots is None:
        return None
    T, R = list(slots)
    cs = _cubes(rng, n)
    free = sample_points(rng, n, slots.values())
    if free is None:
        return None
    cxy = dict(zip(cs, free))
    got = _referent(rng, cxy, slots[R])
    if got is None:
        return None
    rel, who, margin = got
    desc = RELATIONS[rel][0].format(ref=R)
    goals = [{"type": "in_region", "obj": who, "region": T}] + \
            [{"type": "at_pose", "obj": c, "xy": list(cxy[c]), "tol": POSE_TOL} for c in cs if c != who]
    ref = [PK(who), PR(who, T), FIN]
    instr = f"Put {desc} into {T}. Leave the other cubes where they are."
    return _inst("F6", cxy, slots, instr, goals, ref, 1, {"relation": rel, "margin_m": round(margin, 3), "n": n})


def gen_F7(rng):
    n = int(rng.randrange(2, 5))
    w, hgt = [round(float(rng.randrange(6, 17)) / 100, 2) for _ in range(2)]
    x0 = round(float(rng.randrange(round(GEN_BOUNDS[0] * 100), round((GEN_BOUNDS[1] - w) * 100) + 1)) / 100, 2)
    y0 = round(float(rng.randrange(round(GEN_BOUNDS[2] * 100), round((GEN_BOUNDS[3] - hgt) * 100) + 1)) / 100, 2)
    zone = [x0, round(x0 + w, 2), y0, round(y0 + hgt, 2)]
    cs = _cubes(rng, n)
    mover, others = cs[0], cs[1:]
    near = [p for p in LAT if zone[0] - 0.12 <= p[0] <= zone[1] + 0.12 and zone[2] - 0.12 <= p[1] <= zone[3] + 0.12]
    oxy = sample_points(rng, len(others), [], pool=near) if near else None
    if oxy is None:
        REJECTIONS.append("F7:no_positions_for_other_cubes")
        return None
    inzone = lambda p: zone[0] <= p[0] <= zone[1] and zone[2] <= p[1] <= zone[3]  # noqa: E731
    mp = sample_points(rng, 1, oxy, pool=[p for p in LAT if not inzone(p)])
    if mp is None:
        REJECTIONS.append("F7:no_mover_position")
        return None
    zpts = [p for p in LAT if inzone(p)]
    valid = [p for p in zpts if clear_of(p, oxy)]
    frac = len(valid) / len(zpts)
    if not (0.05 <= frac <= 0.6) or len(valid) < 3:
        REJECTIONS.append("F7:valid_fraction_out_of_range_or_lt3_valid")
        return None
    interior = [p for p in valid if zone_margin(p, zone) >= ZONE_REF_MARGIN - 1e-9]
    if len(interior) < 3:
        REJECTIONS.append("F7:lt3_interior_valid_points")
        return None
    cxy = {mover: mp[0], **dict(zip(others, oxy))}
    q = best_point(interior, oxy)
    goals = [{"type": "in_zone", "obj": mover, "zone": zone}] + \
            [{"type": "at_pose", "obj": c, "xy": list(cxy[c]), "tol": POSE_TOL} for c in others]
    ref = [PK(mover), PX(mover, *q), FIN]
    instr = (f"Place the {NAME[mover]} anywhere inside the area with x from {zone[0]} to {zone[1]} and y from {zone[2]} to "
             f"{zone[3]}, at least {CLEARANCE} m from every other cube. Leave the other cubes where they are.")
    return _inst("F7", cxy, {}, instr, goals, ref, 1, {"n": n, "zone_wh": [w, hgt], "valid_fraction": round(frac, 2),
                                                       "interior_valid_points": len(interior), "reference_zone_margin_m": round(zone_margin(q, zone), 3)})


def gen_F8(rng):
    tmpl = ["select_clear", "swap_deliver"][int(rng.randrange(2))]
    if tmpl == "select_clear":
        n = int(rng.randrange(3, 5))
        slots = _slots(rng, 2)
        if slots is None:
            return None
        T, R = list(slots)
        cs = _cubes(rng, n)
        blocker, rest = cs[0], cs[1:]
        free = sample_points(rng, len(rest), slots.values())
        if free is None:
            return None
        fxy = dict(zip(rest, free))
        got = _referent(rng, fxy, slots[R])
        if got is None:
            return None
        rel, who, margin = got
        cxy = {blocker: slots[T], **fxy}
        st = staging_points(cxy, slots, exclude=(blocker,))
        q = best_point(st, [p for kk, p in cxy.items() if kk != blocker] + list(slots.values()))
        if q is None:
            return None
        desc = RELATIONS[rel][0].format(ref=R)
        goals = [{"type": "in_region", "obj": who, "region": T}] + \
                [{"type": "at_pose", "obj": c, "xy": list(cxy[c]), "tol": POSE_TOL} for c in rest if c != who]
        ref = [PK(blocker), PX(blocker, *q), PK(who), PR(who, T), FIN]
        instr = (f"Of the cubes that are not in a slot, put {desc} into {T}. The cube currently in {T} may be moved "
                 "anywhere else; leave all other cubes where they are.")
        return _inst("F8", cxy, slots, instr, goals, ref, 2, {"template": tmpl, "relation": rel, "margin_m": round(margin, 3), "n": n})
    n = int(rng.randrange(3, 5))
    slots = _slots(rng, 3 + int(rng.randrange(0, 2)))
    if slots is None:
        return None
    names = list(slots)
    cs = _cubes(rng, n)
    a, b, c = cs[:3]
    SA, SB, SC = names[:3]
    others = cs[3:]
    free = sample_points(rng, 1 + len(others), slots.values())
    if free is None:
        return None
    cxy = {a: slots[SA], b: slots[SB], c: free[0], **dict(zip(others, free[1:]))}
    sw = _cycle_plan([[SA, SB]], {SA: a, SB: b}, slots, cxy)
    if sw is None:
        return None
    ref = sw + [PK(c), PR(c, SC), FIN]
    goals = [{"type": "in_region", "obj": a, "region": SB}, {"type": "in_region", "obj": b, "region": SA},
             {"type": "in_region", "obj": c, "region": SC}] + \
            [{"type": "at_pose", "obj": o, "xy": list(cxy[o]), "tol": POSE_TOL} for o in others]
    instr = (f"Swap the {NAME[a]} and the {NAME[b]} between {SA} and {SB}, and put the {NAME[c]} in {SC}."
             + (" Leave the other cubes where they are." if others else ""))
    return _inst("F8", cxy, slots, instr, goals, ref, 4, {"template": tmpl, "n": n})


GEN = {"F1": gen_F1, "F2": gen_F2, "F3": gen_F3, "F4": gen_F4, "F5": gen_F5, "F6": gen_F6, "F7": gen_F7, "F8": gen_F8}


def make_instance(split, family, i):
    seed = SEED_BASE[split] + FAMILIES.index(family) * 10_000 + i
    rng = random.Random(seed)
    REJECTIONS.clear()
    for att in range(1, MAX_ATTEMPTS + 1):
        n0 = len(REJECTIONS)
        x = GEN[family](rng)
        if x is None and len(REJECTIONS) == n0:
            REJECTIONS.append(f"{family}:constraint_unsatisfied")
        if x is not None:
            reasons = {}
            for r in REJECTIONS:
                reasons[r] = reasons.get(r, 0) + 1
            x.update({"id": f"{split}-{family}-{i:03d}", "split": split, "seed": seed, "generation_attempts": att,
                      "generation_rejections": reasons})
            x["public_sha256"] = sha(canon(public(x)).encode())
            return x
    raise RuntimeError(f"{split}/{family}/{i}: no valid instance in {MAX_ATTEMPTS} attempts")


def public(x):
    return {k: x[k] for k in ("id", "family", "cubes", "slots", "layout", "instruction")}


def generate_all():
    return {split: [make_instance(split, f, i) for f, n in fams.items() for i in range(n)] for split, fams in SPLITS.items()}


def task_of(x) -> TaskSpec:
    return TaskSpec(name=f"bench_{x['family']}", instruction=x["instruction"],
                    layout={k: tuple(v) for k, v in x["layout"].items()}, goal=[])


def check_task(x) -> TaskSpec:
    return task_of(x)  # kinds come from the layout; poses come from the state; goal empty


# ------------------------------------------------------------------ privileged scoring

def eval_pred(g, s: WorldState) -> bool:
    o = s.objects.get(g["obj"])
    if o is None or s.gripper.holding == g["obj"] or abs(o.pose.z) > REST_Z:
        return False
    if g["type"] == "in_region":
        r = s.objects[g["region"]].pose
        return abs(o.pose.x - r.x) < REGION_HALF and abs(o.pose.y - r.y) < REGION_HALF
    if g["type"] == "at_pose":
        return math.hypot(o.pose.x - g["xy"][0], o.pose.y - g["xy"][1]) <= g["tol"]
    if g["type"] == "in_zone":
        z = g["zone"]
        return z[0] <= o.pose.x <= z[1] and z[2] <= o.pose.y <= z[3]
    raise ValueError(g["type"])


def score(x, final: WorldState, intermediate: list) -> dict:
    gs, ms = x["private"]["goals"], x["private"]["milestones"]
    fin = [eval_pred(g, final) for g in gs]
    ever = [any(eval_pred(g, s) for s in intermediate + [final]) for g in gs]
    mil = [any(eval_pred(m, s) for s in intermediate) for m in ms]
    return {"full_success": all(fin) and all(mil) and final.gripper.holding is None,
            "goal_fraction": sum(fin) / len(fin), "goals": [{"pred": g, "final": f, "ever": e} for g, f, e in zip(gs, fin, ever)],
            "milestones": [{"pred": m, "reached": r} for m, r in zip(ms, mil)], "milestone_fraction": (sum(mil) / len(mil)) if ms else None,
            "undone_goals": sum(e and not f for f, e in zip(fin, ever)), "gripper_empty": final.gripper.holding is None}


def f7_target(x):
    d = [o for o in x["private"]["reference"] if o["op"] == "place"][0]["destination"]
    return [d["x"], d["y"]]


def zone_diagnostics(x, phys: list, final: WorldState) -> list:
    """Diagnostics only (the official score is unchanged): for each in_zone goal, the last commanded place target of that
    object and its actual resting position, inside or not, and signed distance to the nearest zone edge."""
    out = []
    for g in x["private"]["goals"]:
        if g["type"] != "in_zone":
            continue
        held, cmd = None, None
        for p in phys:
            if p["call"] == "pick" and p["ok"]:
                held = p["args"]["object_id"]
            elif p["call"] == "place" and held == g["obj"]:
                cmd = [p["args"]["x"], p["args"]["y"]]
        o = final.objects[g["obj"]].pose
        z = g["zone"]
        out.append({"obj": g["obj"], "zone": z, "commanded": cmd, "commanded_inside": cmd is not None and zone_margin(cmd, z) >= 0,
                    "commanded_margin_m": cmd and round(zone_margin(cmd, z), 5), "actual": [o.x, o.y],
                    "actual_inside": zone_margin([o.x, o.y], z) >= 0, "actual_signed_margin_m": round(zone_margin([o.x, o.y], z), 5)})
    return out


def plan_goal_correct(x, ops, s0: WorldState):
    """Scores a plan by simulating it in the checker's shadow (feasibility only) and applying the privileged predicates
    to the predicted states; None if the plan is not feasible."""
    chk = pc.check_plan(ops, check_task(x), s0, bounds=PB, clearance=CLEARANCE)
    if not chk["valid"]:
        return None, chk
    pred = [WorldState.model_validate(p) for p in chk["predicted_states"] if p is not None]
    sc = score(x, WorldState.model_validate(chk["final_state"]), pred)
    return sc["full_success"], chk


def generated_points(x):
    """Every generated coordinate: initial cubes, slots, reference x/y destinations (staging / restore / zone targets)."""
    pts = [("layout:" + k, v[1:]) for k, v in x["layout"].items()]
    pts += [(f"reference:{i}", [o["destination"]["x"], o["destination"]["y"]]) for i, o in enumerate(x["private"]["reference"])
            if o["op"] == "place" and "x" in o.get("destination", {})]
    return pts


def boundary_margin(p, b=PB):
    return min(p[0] - b[0], b[1] - p[0], p[1] - b[2], b[3] - p[1])


def validate_instance(x) -> dict:
    from robot_agent.env import MockTabletopEnv
    s0 = MockTabletopEnv().reset(task_of(x), seed=0)
    ref = P(x["private"]["reference"])
    ok_goal, chk = plan_goal_correct(x, ref, s0)
    moves = sum(o.op == "place" for o in ref)
    v = {"reference_valid": chk["valid"], "reference_meets_goals": bool(ok_goal), "reference_moves": moves,
         "lower_bound_moves": x["private"]["lower_bound_moves"], "optimal_certified": moves == x["private"]["lower_bound_moves"],
         "failure": chk["failure"] and chk["failure"]["code"]}
    cubes = {k: v_[1:] for k, v_ in x["layout"].items() if v_[0] == "cube"}
    slots = x["slots"]
    gp = generated_points(x)
    v["inside_generation_bounds"] = all(GEN_BOUNDS[0] - 1e-9 <= p[0] <= GEN_BOUNDS[1] + 1e-9 and GEN_BOUNDS[2] - 1e-9 <= p[1] <= GEN_BOUNDS[3] + 1e-9
                                        for _, p in gp)
    v["min_planning_boundary_margin_m"] = round(min(boundary_margin(p) for _, p in gp), 4)
    zones = [g["zone"] for g in x["private"]["goals"] if g["type"] == "in_zone"]
    v["zones_inside_generation_bounds"] = all(GEN_BOUNDS[0] - 1e-9 <= z[0] and z[1] <= GEN_BOUNDS[1] + 1e-9 and
                                              GEN_BOUNDS[2] - 1e-9 <= z[2] and z[3] <= GEN_BOUNDS[3] + 1e-9 for z in zones)
    v["inside_planning_bounds"] = all(PB[0] <= p[0] <= PB[1] and PB[2] <= p[1] <= PB[3] for p in list(cubes.values()) + list(slots.values()))
    v["cube_spacing_ok"] = all(math.dist(a, b) >= CLEARANCE - 1e-9 for a, b in combinations(cubes.values(), 2))
    v["slot_spacing_ok"] = all(math.dist(a, b) >= CLEARANCE - 1e-9 for a, b in combinations(slots.values(), 2))
    v["free_cubes_clear_of_slots"] = all(any(math.dist(p, s) < 1e-9 for s in slots.values()) or clear_of(p, slots.values())
                                         for p in cubes.values())
    if x["family"] in ("F1", "F2", "F3", "F4") or x["signature"].get("template") == "swap_deliver":
        gl = [InRegion(obj=g["obj"], region=g["region"], half_x=REGION_HALF, half_y=REGION_HALF) for g in x["private"]["goals"] if g["type"] == "in_region"]
        pl = plnr.plan(gl, s0, bounds=PB, clearance=0.09)
        if isinstance(pl, plnr.Plan):
            ops = [{"op": st.op, **({"object_id": st.object_id} if st.op != "finish" else {}),
                    **({"destination": {"region": st.region} if st.region else {"x": st.x, "y": st.y}} if st.op == "place" else {})}
                   for st in pl.steps]
            try:
                pv = pc.check_plan(P(ops), check_task(x), s0, bounds=PB, clearance=CLEARANCE)
                v["planner_crosscheck"] = {"moves": sum(o["op"] == "place" for o in ops), "valid_in_checker": pv["valid"]}
            except Exception as e:
                v["planner_crosscheck"] = {"error": repr(e)[:200]}
        else:
            v["planner_crosscheck"] = {"failure": str(pl.code)}
    return v


# ------------------------------------------------------------------ prompts, parsing, leak scan

def planning_message(x, state_proj: WorldState, contracts: str, replan: bool = False) -> str:
    tools = "\n".join(f"- {t['name']}: {t['description']}" for t in tool_schemas(task_of(x)))
    situ = f"{INTERRUPT_LINE}\n\n" if replan else ""
    return (f"Task: {x['instruction']}\n\nAvailable actions:\n{tools}\n\n{contracts}\n\n{FRAME}\n\n{situ}{PLAN_LINE}\n\n"
            f"Current observation:\n```json\n{state_proj.model_dump_json(indent=1)}\n```\n\n{f28.PLAN_REQUEST}")


def extract_single_plan(content: str):
    """Conservative fallback: every fenced block and every top-level JSON object that parses as a plan; accepted only if
    exactly one distinct plan exists. Returns (ops, reason)."""
    text = content or ""
    cands = []
    for f in re.findall(r"```(?:json)?\s*\n(.*?)\n\s*```", text, re.S):
        ops, e = pc.parse_plan(f)
        if e is None:
            cands.append(ops)
    dec, i = json.JSONDecoder(), 0
    while (j := text.find("{", i)) >= 0:
        try:
            obj, end = dec.raw_decode(text, j)
        except json.JSONDecodeError:
            i = j + 1
            continue
        ops, e = pc.parse_plan(json.dumps(obj))
        if e is None:
            cands.append(ops)
        i = end
    distinct = {canon([o.model_dump() for o in ops]): ops for ops in cands}
    if len(distinct) == 1:
        return next(iter(distinct.values())), "single_plan"
    return None, f"{len(distinct)} distinct plans"


def parse_reply(content):
    ops, err = pc.parse_plan(content)
    if err is None:
        return ops, {"strict": True, "fallback": None, "error": None}
    eops, why = extract_single_plan(content)
    return eops, {"strict": False, "fallback": "single_plan" if eops is not None else None, "fallback_reason": why, "error": err}


def leak_scan(x, text: str) -> list:
    out = [f"token {t!r}" for t in TOKENS if t in text]
    if x["family"] in ("F6", "F8") and x["signature"].get("relation"):
        who = x["private"]["goals"][0]["obj"]
        if who in x["instruction"] or NAME[who] in x["instruction"]:
            out.append("referent named in the instruction")
    for g in x["private"]["goals"] + x["private"]["milestones"]:
        if g["type"] == "in_region" and f'"{g["obj"]}": "{g["region"]}"' in text:
            out.append("goal binding as JSON")
    return out


# ------------------------------------------------------------------ backend adapter

class F040Env(RobosuiteEnv):
    """Production RobosuiteEnv client launching the F040 worker with the instance's cube subset."""

    def __init__(self, cubes, python=None, render=False):
        python = python or os.environ.get(PY_VAR)
        if not python:
            raise RuntimeError(f"set {PY_VAR} to the python of the robocasa conda env")
        self._log = tempfile.NamedTemporaryFile("w+", prefix="f040_worker_", suffix=".log", delete=False)
        self._proc = subprocess.Popen([python, "-I", str(WORKER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._log,
                                      text=True, cwd=WORKER.parent, env={**os.environ, "MUJOCO_GL": "egl"})
        self._rpc("init", render=render, scene=SCENE, cubes=list(cubes))
        self.scene, self.backend_info, self.test_perturb_at, self.test_transit_budget = SCENE, {}, {}, None


def timed_chat(rows, timeout_s=TIMEOUT_S):
    """f032_eval.guarded_chat with the registered client timeout (attribute of the evaluation client)."""
    def make(d):
        client = c16.GuardedPCall(d)
        client.timeout = timeout_s

        def chat(messages):
            resp = client._post("/chat/completions", {"model": c16.MODEL, "messages": messages, **f28.REQUEST})
            msg, row = resp["choices"][0]["message"], client.rows[-1]
            rows.append({**row, "dir": str(d), "timeout_s": client.timeout})
            return msg.get("content") or "", {"tool_calls": msg.get("tool_calls"), "prompt_tokens": row["prompt_tokens"],
                                              "completion_tokens": row["completion_tokens"], "request_s": row["request_s"],
                                              "finish_reason": row["finish_reason"]}
        return chat
    return make


# ------------------------------------------------------------------ episode (backend-agnostic)

class Planner:
    """PlanFollower source: Swift full-plan cycles; cycle 0 uses the frozen message, a replan cycle the same template
    with the interruption line and the current observation (recorded and hashed)."""

    def __init__(self, x, env, chat, ep_dir, frozen_msg, budget):
        self.x, self.env, self.chat, self.ep_dir, self.frozen_msg, self.budget = x, env, chat, ep_dir, frozen_msg, budget
        self.cycles, self.executed, self.disagreement, self.budget_exhausted = [], [], None, False

    def __call__(self, state: WorldState, reason):
        k = len(self.cycles)
        ps = project(state)
        contracts = f33.contracts(PB, 0.09)
        msg = planning_message(self.x, ps, contracts, replan=k > 0)
        cyc = {"cycle": k, "reason": reason, "message_sha256": sha(msg.encode()), "state_raw": state.model_dump(mode="json"),
               "state_projected": ps.model_dump(mode="json"), "attempts": [], "verified": False}
        self.cycles.append(cyc)
        if k == 0:
            assert msg == self.frozen_msg["text"] and sha(msg.encode()) == self.frozen_msg["sha256"], \
                f"{self.x['id']}: live reset state does not reproduce the frozen planning input"
        else:
            cyc["message"] = msg
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": msg}]
        client = self.chat(self.ep_dir / f"cycle{k}")
        for a in range(1 + MAX_REVISIONS):
            if self.budget["used"] >= self.budget["cap"]:
                self.budget_exhausted = True
                return None
            if k == 0:
                self.frozen_msg["recheck"]()
            self.budget["used"] += 1
            led = self.budget.get("ledger")
            if led is not None:
                led.log(event="request_start", job=self.x["id"], cycle=k, attempt=a)
            try:
                content, meta = client(messages)
            except BaseException as e:
                if led is not None:
                    led.log(event="request_end", job=self.x["id"], cycle=k, attempt=a, status="error", error=repr(e)[:300])
                raise
            if led is not None:
                led.log(event="request_end", job=self.x["id"], cycle=k, attempt=a, status="ok")
            ops, pinfo = parse_reply(content)
            cp = pc.check_plan(ops, check_task(self.x), ps, bounds=PB, clearance=CLEARANCE) if ops is not None else None
            cr = pc.check_plan(ops, check_task(self.x), state, bounds=PB, clearance=CLEARANCE) if cp and cp["valid"] else None
            gc = plan_goal_correct(self.x, ops, ps)[0] if cp and cp["valid"] else None
            att = {"attempt": a, "content": content, **pinfo, **meta, "parsed": ops is not None,
                   "valid_projected": bool(cp and cp["valid"]), "valid_authoritative": cr and cr["valid"], "plan_goal_correct": gc,
                   "plan_moves": ops and sum(o.op == "place" for o in ops),
                   "failure": cp and cp["failure"] and {f: cp["failure"][f] for f in ("failed_step", "code", "detail")}}
            cyc["attempts"].append(att)
            if cp is not None and cp["valid"]:
                if cr["valid"]:
                    cyc["verified"] = True
                    self.executed.append({"cycle": k, "ops": [o.model_dump() for o in ops], "predicted": cr["predicted_states"]})
                    return {"ops": [o.model_dump() for o in ops], "check": cr}
                self.disagreement = {"cycle": k, "attempt": a, "authoritative_failure": cr["failure"] and cr["failure"]["code"]}
                return None
            if a == MAX_REVISIONS:
                return None
            fb = pc.feedback(cp, None if ops is not None else pinfo["error"])
            att["feedback"] = fb
            messages += [{"role": "assistant", "content": content}, {"role": "user", "content": fb}]


def classify(ep) -> str:
    """Deterministic failure category (first matching rule)."""
    if ep["error"] or ep["termination"] == "llm_error" or ep["llm_errors"]:
        return "infrastructure"
    if ep["score"]["full_success"]:
        return "success"
    if ep["budget_exhausted"]:
        return "budget"
    if ep["disagreement"]:
        return "projection_disagreement"
    if ep["physical_rejections"] or ep["verify_failures"] or (ep["deviations"] and not ep["recovered"]):
        return "control"
    last = ep["cycles"][-1]["attempts"][-1] if ep["cycles"] and ep["cycles"][-1]["attempts"] else None
    if not any(c["verified"] for c in ep["cycles"]):
        return "format" if (last is None or not last["parsed"]) else "planning_infeasible"
    return "goal"


def run_episode(x, env, chat, ep_dir, frozen_msg, budget):
    t0 = time.time()
    src = Planner(x, env, chat, ep_dir, frozen_msg, budget)
    fol = pc.PlanFollower(source=src, max_replans=MAX_REPLANS, tolerances=PHYSICAL_TOLERANCES)
    loop = AgentLoop(env, fol, trace_dir=ep_dir, **h.BUDGETS)
    r, err = None, None
    try:
        r = loop.run(task_of(x), seed=0)
    except Exception as e:
        err = repr(e)
    final = env.observe()
    ev = loop.tracer.events
    calls = {e["call_id"]: e for e in ev if e["event"] == "tool_call"}
    res = [e for e in ev if e["event"] == "tool_result" and calls[e["call_id"]]["name"] in ("pick", "place")]
    phys = [{"call": calls[e["call_id"]]["name"], "args": calls[e["call_id"]]["args"], "ok": e["ok"],
             "code": None if e["ok"] else e["error"]["code"],
             "verify_ok": next((v["ok"] for v in ev if v["event"] == "verify" and v["call_id"] == e["call_id"]), None),
             "state": e["world_state"]} for e in res]
    inter = [WorldState.model_validate(p["state"]) for p in phys]
    sc = score(x, final, inter)
    deviations = [e for e in fol.log if e["event"] == "unexpected"]
    ep = {"id": x["id"], "family": x["family"], "error": err, "termination": r and r.reason,
          "llm_errors": [e.get("error") for e in ev if e["event"] == "llm_error"], "cycles": src.cycles, "executed": src.executed,
          "disagreement": src.disagreement, "budget_exhausted": src.budget_exhausted,
          "replans": max(len(src.cycles) - 1, 0), "deviations": deviations,
          "recovered": bool(deviations) and sc["full_success"],
          "follower_stopped": fol.stopped, "physical": [{k: v for k, v in p.items() if k != "state"} for p in phys],
          "physical_attempts": len(phys), "physical_rejections": sum(not p["ok"] for p in phys),
          "verify_failures": sum(p["verify_ok"] is False for p in phys),
          "validation_errors": [e["failure"] for e in ev if e["event"] == "validation_error"],
          "score": sc, "lower_bound_moves": x["private"]["lower_bound_moves"],
          "moves_executed": sum(p["call"] == "place" and p["ok"] for p in phys), "final_state": final.model_dump(mode="json"),
          "wall_s": round(time.time() - t0, 2), "trace": str(r.trace_path) if r else None}
    first = src.cycles[0]["attempts"][0] if src.cycles and src.cycles[0]["attempts"] else None
    ep["first"] = first and {k: first[k] for k in ("strict", "fallback", "parsed", "valid_projected", "plan_goal_correct", "plan_moves")}
    ep["efficiency"] = (ep["moves_executed"] / ep["lower_bound_moves"]) if sc["full_success"] else None
    ep["category"] = classify(ep)
    ep["zone_diagnostics"] = zone_diagnostics(x, phys, final)
    return ep


# ------------------------------------------------------------------ resumable runner

class Ledger:
    """Durable, append-only model-request ledger (fsync per line). A request is counted when it starts, so attempts that
    time out or raise are counted; every invocation derives the budget already used from this file."""

    def __init__(self, path: Path):
        self.path = Path(path)

    def entries(self):
        return [json.loads(line) for line in self.path.read_text().splitlines()] if self.path.exists() else []

    def started(self):
        return sum(e["event"] == "request_start" for e in self.entries())

    def log(self, **e):
        with open(self.path, "a") as f:
            f.write(json.dumps({**e, "ts": round(time.time(), 3)}) + "\n")
            f.flush()
            os.fsync(f.fileno())


def job_id(x, cond="O"):
    return f"{x['id']}__{cond}"


def run_jobs(out: Path, jobs: list, frozen: dict, env_factory, chat_factory_maker, budget, max_jobs=None, on_result=None):
    """jobs: instances; frozen: {job_id: {"text", "sha256"}} plus "_recheck"(); results/<job>.json written atomically and
    keyed by the frozen input hash; existing matching results are skipped (resume); a mismatching one aborts."""
    rd = out / "results"
    rd.mkdir(parents=True, exist_ok=True)
    done, ran, skipped = [], 0, 0
    for x in jobs:
        jid = job_id(x)
        f = rd / f"{jid}.json"
        if f.exists():
            rec = json.loads(f.read_text())
            assert rec["input_sha256"] == frozen[jid]["sha256"], f"{jid}: stored result has a different input hash"
            skipped += 1
            done.append(rec)
            continue
        if max_jobs is not None and ran >= max_jobs:
            break
        rows = []
        fm = {**frozen[jid], "recheck": frozen["_recheck"]}
        env = env_factory(x)
        try:
            ep = run_episode(x, env, chat_factory_maker(rows), out / "run" / jid, fm, budget)
        finally:
            getattr(env, "close", lambda: None)()
        ep["input_sha256"] = frozen[jid]["sha256"]
        ep["llm"] = {"calls": len(rows), "prompt_tokens": sum(r["prompt_tokens"] or 0 for r in rows),
                     "completion_tokens": sum(r["completion_tokens"] or 0 for r in rows),
                     "latency_s": round(sum(r["request_s"] for r in rows), 2), "finish_reasons": [r["finish_reason"] for r in rows],
                     "timeouts_s": sorted({r.get("timeout_s") for r in rows})}
        texts = [c.get("message", "") for c in ep["cycles"]] + [a.get("feedback") or "" for c in ep["cycles"] for a in c["attempts"]]
        ep["leaks"] = [l for t in texts for l in leak_scan(x, t)]
        ep["rows"] = rows
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(ep, indent=1, default=str))
        os.replace(tmp, f)
        ran += 1
        done.append(ep)
        if on_result:
            on_result(ep)
        if ep["leaks"] or ep["category"] == "infrastructure":
            return done, ran, skipped, f"{jid}: abort ({ep['leaks'] or ep['error'] or ep['llm_errors'] or ep['termination']})"
    return done, ran, skipped, None


# ------------------------------------------------------------------ offline selftest (no sim, no model)

class ScriptedChat:
    """Offline chat stand-in: returns the scripted replies in order; a reply that is an Exception is raised."""

    def __init__(self, replies):
        self.replies = list(replies)

    def __call__(self, rows):
        def make(d):
            def chat(messages):
                r = self.replies.pop(0)
                if isinstance(r, Exception):
                    raise r
                rows.append({"prompt_tokens": 0, "completion_tokens": 0, "request_s": 0.0, "finish_reason": "stop", "timeout_s": None})
                return r, {"tool_calls": None, "prompt_tokens": 0, "completion_tokens": 0, "request_s": 0.0, "finish_reason": "stop"}
            return chat
        return make


def _mock_frozen(xs):
    from robot_agent.env import MockTabletopEnv
    fr = {}
    for x in xs:
        s = project(MockTabletopEnv().reset(task_of(x), seed=0))
        m = planning_message(x, s, f33.contracts(PB, 0.09))
        fr[job_id(x)] = {"text": m, "sha256": sha(m.encode())}
    fr["_recheck"] = lambda: None
    return fr


def unresolved_names(fn) -> list:
    """Names loaded in fn's source that are neither assigned/bound inside it nor module globals nor builtins."""
    import ast
    import builtins
    import inspect
    import textwrap
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    bound = set()
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            bound.add(n.name)
        elif isinstance(n, ast.arg):
            bound.add(n.arg)
        elif isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
            bound.add(n.id)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            bound.update((a.asname or a.name).split(".")[0] for a in n.names)
    loads = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    return sorted(x for x in loads - bound if x not in fn.__globals__ and not hasattr(builtins, x))


PERTURB = [(dx, dy) for dx, dy in ((0.002, 0), (-0.002, 0), (0, 0.002), (0, -0.002), (0.0015, 0.0015), (-0.0015, 0.0015),
                                    (0.0015, -0.0015), (-0.0015, -0.0015))]


def robustness(x) -> dict:
    """Offline only (no guarantee of physical execution): applicable initial clearances; clearance of every reference place
    destination to the other resting cubes at that step (predicted by the checker); the reference under 8 deterministic
    2 mm shifts of all initial cube poses (unchanged checker, planning bounds, goals)."""
    from robot_agent.env import MockTabletopEnv
    cubes = {k: v[1:] for k, v in x["layout"].items() if v[0] == "cube"}
    slots = x["slots"]
    gaps = [math.dist(a, b) for a, b in combinations(cubes.values(), 2)] + [math.dist(a, b) for a, b in combinations(slots.values(), 2)]
    gaps += [math.dist(p, s) for p in cubes.values() for s in slots.values() if math.dist(p, s) > 1e-9]  # exception: a cube in a slot
    s0 = MockTabletopEnv().reset(task_of(x), seed=0)
    ops = P(x["private"]["reference"])
    chk = pc.check_plan(ops, check_task(x), s0, bounds=PB, clearance=CLEARANCE)
    states = [s0] + [WorldState.model_validate(q) for q in chk["predicted_states"] if q is not None]
    step_gaps, si = [], 0
    for i, o in enumerate(ops):
        before = states[min(si, len(states) - 1)]
        if o.op == "place":
            held = before.gripper.holding
            d = dest_xy_of(o, before)
            others = [(k, [ob.pose.x, ob.pose.y]) for k, ob in before.objects.items() if ob.kind == "cube" and k != held]
            step_gaps += [math.dist(d, q) for _, q in others]  # exception: the moving object itself is excluded
        if o.op != "finish":
            si += 1
    ok = 0
    for dx, dy in PERTURB:
        st = s0.model_copy(deep=True)
        for k in cubes:
            st.objects[k].pose.x += dx
            st.objects[k].pose.y += dy
        g, c2 = plan_goal_correct(x, ops, st)
        ok += bool(c2["valid"] and g)
    return {"initial_min_clearance_m": round(min(gaps), 4) if gaps else None,
            "reference_min_step_clearance_m": round(min(step_gaps), 4) if step_gaps else None,
            "perturbations": len(PERTURB), "perturbations_valid": ok}


def dest_xy_of(o, s: WorldState):
    d = o.model_dump()["destination"]
    if "region" in d:
        r = s.objects[d["region"]].pose
        return [r.x, r.y]
    return [d["x"], d["y"]]


def exception_checks() -> bool:
    """The separation rule does not apply to a cube in its intended slot or to the object being moved (staging)."""
    slots = {"slot_1": (0.0, 0.0), "slot_2": (0.0, 0.2)}
    cubes = {"cube_red": (0.0, 0.0), "cube_blue": (0.1, 0.2)}  # red sits in slot_1 (distance 0, allowed)
    st_ex = staging_points(cubes, slots, exclude=("cube_red",))
    st_in = staging_points(cubes, slots)
    near_red = [q for q in LAT if math.dist(q, cubes["cube_red"]) < CLEARANCE + GEN_MARGIN]
    return clear_of((0.0, 0.0), [], 0) and not (set(near_red) & set(st_in)) and \
        not clear_of((0.0, 0.0 + CLEARANCE + GEN_MARGIN / 2), [(0.0, 0.0)]) and clear_of((0.0, CLEARANCE + GEN_MARGIN + 1e-4), [(0.0, 0.0)]) and \
        all(not in_box(q, s) for q in st_ex for s in slots.values())


def selftest():
    from robot_agent.env import MockTabletopEnv
    out = {}
    A = generate_all()
    B = generate_all()
    out["generation_deterministic"] = canon(A) == canon(B)
    allx = [x for xs in A.values() for x in xs]
    out["counts"] = {s: len(v) for s, v in A.items()} == {"dev": 42, "heldout": 84, "f8": 12, "probe": 1}
    out["unique_ids"] = len({x["id"] for x in allx}) == len(allx)
    out["no_duplicate_layouts_across_all"] = len({canon(x["layout"]) + x["instruction"] for x in allx}) == len(allx)
    V = {x["id"]: validate_instance(x) for x in allx}
    for k in ("reference_valid", "reference_meets_goals", "optimal_certified", "inside_planning_bounds", "cube_spacing_ok",
              "slot_spacing_ok", "free_cubes_clear_of_slots", "inside_generation_bounds", "zones_inside_generation_bounds"):
        out[f"all_{k}"] = all(v[k] for v in V.values())
    pcx = [v["planner_crosscheck"] for v in V.values() if "planner_crosscheck" in v]
    out["planner_crosscheck_valid_where_planned"] = all(c.get("valid_in_checker") for c in pcx if "moves" in c)
    sigs = {}
    for x in allx:
        sigs.setdefault((x["split"], x["family"]), set()).add(canon({k: v for k, v in x["signature"].items() if k not in ("margin_m", "valid_fraction")}))
    out["dev_signature_diversity_ge_3_per_family"] = all(len(sigs[("dev", f)]) >= 3 for f in FAMILIES[:7])
    out["f6_f8_referent_margin"] = all(x["signature"]["margin_m"] >= REF_MARGIN for x in allx if "margin_m" in x["signature"])
    out["f7_valid_fraction_range"] = all(0.05 <= x["signature"]["valid_fraction"] <= 0.6 for x in allx if x["family"] == "F7")
    out["f8_only_heldout_or_probe"] = all(x["split"] in ("f8", "probe") for x in allx if x["family"] == "F8")
    # scorer: wrong plans fail
    def first(f):
        return next(x for x in A["dev"] if x["family"] == f)
    x6 = first("F6")
    s0 = MockTabletopEnv().reset(task_of(x6), seed=0)
    who = x6["private"]["goals"][0]["obj"]
    other = next(c for c in x6["cubes"] if c != who)
    T = x6["private"]["goals"][0]["region"]
    out["scorer_wrong_referent_fails"] = plan_goal_correct(x6, P([PK(other), PR(other, T), FIN]), s0)[0] is False
    x5 = first("F5")
    s5 = MockTabletopEnv().reset(task_of(x5), seed=0)
    noop = plan_goal_correct(x5, P([FIN]), s5)[0]
    ref5 = x5["private"]["reference"]
    half = P(ref5[:4] + [FIN])
    ok_half, chk_half = plan_goal_correct(x5, half, s5)
    out["scorer_F5_milestone_required"] = noop is False and ok_half is False
    out["scorer_undone_goal_counted"] = score(x5, WorldState.model_validate(chk_half["final_state"]),
                                              [WorldState.model_validate(p) for p in chk_half["predicted_states"] if p])["undone_goals"] >= 1
    x7 = first("F7")
    s7 = MockTabletopEnv().reset(task_of(x7), seed=0)
    mover = x7["private"]["goals"][0]["obj"]
    z = x7["private"]["goals"][0]["zone"]
    outside = next(p for p in LAT if not (z[0] <= p[0] <= z[1] and z[2] <= p[1] <= z[3]) and
                   clear_of(p, [v[1:] for k, v in x7["layout"].items() if v[0] == "cube" and k != mover]))
    out["scorer_F7_outside_zone_fails"] = plan_goal_correct(x7, P([PK(mover), PX(mover, *outside), FIN]), s7)[0] is False
    # parser
    good = json.dumps({"plan": x6["private"]["reference"]})
    out["parser_strict"] = parse_reply(good)[1]["strict"]
    pr = parse_reply("Reasoning...\n```json\n" + good + "\n```\nDone.")
    out["parser_fallback_single"] = pr[0] is not None and not pr[1]["strict"] and pr[1]["fallback"] == "single_plan"
    two = json.dumps({"plan": [PK(other), PR(other, T), FIN]})
    out["parser_rejects_two_distinct"] = parse_reply("A: " + good + " or B: " + two)[0] is None
    out["parser_same_plan_twice_ok"] = parse_reply("```json\n" + good + "\n```\n" + good)[0] is not None
    out["parser_none"] = parse_reply("no plan here")[0] is None
    bad_schema = json.dumps({"plan": [{"op": "teleport", "object_id": who}]})
    out["parser_fallback_keeps_schema"] = parse_reply("x " + bad_schema)[0] is None
    # prompts and leaks
    fr = _mock_frozen(A["dev"] + A["f8"])
    out["messages_have_no_private_or_leak_tokens"] = all(not leak_scan(x, fr[job_id(x)]["text"]) for x in A["dev"] + A["f8"])
    out["referent_absent_from_instruction"] = all(NAME[x["private"]["goals"][0]["obj"]] not in x["instruction"]
                                                  for x in allx if x["signature"].get("relation"))
    out["leak_positive_controls"] = bool(leak_scan(x6, "unmet in_region( lower_bound")) and \
        bool(leak_scan(x6, f'"{who}": "{T}"')) and bool(leak_scan({**x6, "instruction": x6["instruction"] + " " + NAME[who]}, ""))
    out["message_template_family_independent"] = all(fr[job_id(x)]["text"].split("\n\n", 1)[1].startswith("Available actions:")
                                                     for x in A["dev"])
    # runner, offline (mock backend, scripted chat)
    xs = [first("F1"), first("F3"), first("F6")]
    frz = _mock_frozen(xs)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        envf = lambda x: MockTabletopEnv()  # noqa: E731
        refs = [json.dumps({"plan": x["private"]["reference"]}) for x in xs]
        budget = {"used": 0, "cap": 100}
        chat = ScriptedChat(["prose then " + refs[0]])
        done, ran, skipped, abort = run_jobs(td / "a", xs[:1], frz, envf, chat, budget, max_jobs=1)
        out["runner_fallback_success"] = ran == 1 and done[0]["category"] == "success" and done[0]["first"]["strict"] is False
        chat = ScriptedChat([refs[1], refs[2]])
        done, ran, skipped, abort = run_jobs(td / "a", xs, frz, envf, chat, budget, max_jobs=1)
        out["runner_resume_skips_done"] = skipped == 1 and ran == 1
        done, ran, skipped, abort = run_jobs(td / "a", xs, frz, envf, chat, budget)
        out["runner_resume_completes"] = skipped == 2 and ran == 1 and all(d["category"] == "success" for d in done)
        out["runner_efficiency_reference_is_1"] = all(d["efficiency"] == 1.0 for d in done)
        bad = json.dumps({"plan": [PK(xs[0]["cubes"][0]), PX(xs[0]["cubes"][0], 0.0, 0.33), FIN]})
        done, ran, _, _ = run_jobs(td / "b", xs[:1], frz, envf, ScriptedChat([bad, bad, bad]), {"used": 0, "cap": 100})
        out["runner_planning_infeasible"] = done[0]["category"] == "planning_infeasible" and len(done[0]["cycles"][0]["attempts"]) == 3
        done, ran, _, _ = run_jobs(td / "c", xs[:1], frz, envf, ScriptedChat(["???", "???", "???"]), {"used": 0, "cap": 100})
        out["runner_format"] = done[0]["category"] == "format"
        done, ran, _, abort = run_jobs(td / "d", xs[:1], frz, envf, ScriptedChat([TimeoutError("timed out")]), {"used": 0, "cap": 100})
        out["runner_timeout_is_infrastructure_and_aborts"] = done[0]["category"] == "infrastructure" and abort is not None
        wrong = json.dumps({"plan": [PK(other), PR(other, T), FIN]})
        done, ran, _, _ = run_jobs(td / "e", [x6], _mock_frozen([x6]), envf, ScriptedChat([wrong]), {"used": 0, "cap": 100})
        out["runner_goal_failure"] = done[0]["category"] == "goal" and done[0]["score"]["full_success"] is False
        done, ran, _, _ = run_jobs(td / "f", xs[:1], frz, envf, ScriptedChat([bad, bad]), {"used": 0, "cap": 2})
        out["runner_budget"] = done[0]["category"] == "budget"
        tam = {**frz, job_id(xs[0]): {"text": frz[job_id(xs[0])]["text"] + " ", "sha256": "x"}}
        done, ran, _, abort = run_jobs(td / "g", xs[:1], tam, envf, ScriptedChat([refs[0]]), {"used": 0, "cap": 100})
        out["runner_frozen_mismatch_aborts"] = done[0]["category"] == "infrastructure" and \
            "reproduce" in " ".join(map(str, done[0]["llm_errors"] + [done[0]["error"]])) and abort is not None and done[0]["llm"]["calls"] == 0
    out["timeout_registered"] = TIMEOUT_S == 600
    R4 = {x["id"]: robustness(x) for x in allx}
    out["v4_initial_clearances_ge_0.115"] = all(r["initial_min_clearance_m"] >= CLEARANCE + GEN_MARGIN - 1e-9 for r in R4.values())
    out["v4_reference_step_clearances_ge_0.115"] = all(r["reference_min_step_clearance_m"] >= CLEARANCE + GEN_MARGIN - 1e-9 for r in R4.values())
    out["v4_perturbed_references_valid"] = all(r["perturbations_valid"] == r["perturbations"] for r in R4.values())
    out["v4_exceptions_occupied_slot_and_mover"] = exception_checks()
    # durable request accounting across resumed batches (a timed-out request is counted although no reply exists)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        led = Ledger(td / "attempts.jsonl")
        xs2 = [first("F1"), first("F3")]
        fz2 = _mock_frozen(xs2)
        envf = lambda x: MockTabletopEnv()  # noqa: E731
        bud = {"used": led.started(), "cap": 10, "ledger": led}
        done, ran, _, abort = run_jobs(td / "r", xs2, fz2, envf, ScriptedChat([TimeoutError("timed out")]), bud)
        out["ledger_counts_timed_out_request"] = led.started() == 1 and [e["status"] for e in led.entries() if e["event"] == "request_end"] == ["error"] \
            and done[0]["category"] == "infrastructure" and abort is not None and done[0]["llm"]["calls"] == 0
        bud2 = {"used": Ledger(td / "attempts.jsonl").started(), "cap": 10, "ledger": led}
        out["ledger_resume_restores_budget"] = bud2["used"] == 1
        good = [json.dumps({"plan": x["private"]["reference"]}) for x in xs2]
        (td / "r" / "results" / f"{job_id(xs2[0])}.json").unlink()  # a stopped episode is not resumed as done
        done, ran, skipped, abort = run_jobs(td / "r", xs2, fz2, envf, ScriptedChat(good), bud2)
        out["ledger_accumulates_across_batches"] = led.started() == 3 and bud2["used"] == 3 and ran == 2 and abort is None
        bud3 = {"used": led.started(), "cap": 3, "ledger": led}
        (td / "r" / "results" / f"{job_id(xs2[1])}.json").unlink()
        done, ran, _, _ = run_jobs(td / "r", xs2, fz2, envf, ScriptedChat(good), bud3)
        out["ledger_budget_cap_enforced"] = led.started() == 3 and done[-1]["category"] == "budget"
    # v3b regression: the live pilot startup path resolves every name (the v3 pilot crashed on load_only_context_check);
    # no model request is made: names are resolved statically and the context-check callable is identified, not called
    out["v3b_pilot_startup_names_resolved"] = not unresolved_names(pilot) and not unresolved_names(run_jobs) and \
        not unresolved_names(run_episode) and not unresolved_names(timed_chat)
    import f032_eval
    out["v3b_context_check_is_f032"] = load_only_context_check is f032_eval.load_only_context_check and callable(load_only_context_check)
    # v2 boundary regression: every generated point >= 0.01 m inside PB; the v1 failing layout is rejected by the new bounds
    out["v2_min_boundary_margin_ge_0.01"] = min(v["min_planning_boundary_margin_m"] for v in V.values()) >= 0.01 - 1e-9
    out["v2_lattice_inside_generation_bounds"] = all(GEN_BOUNDS[0] - 1e-9 <= p[0] <= GEN_BOUNDS[1] + 1e-9 and
                                                     GEN_BOUNDS[2] - 1e-9 <= p[1] <= GEN_BOUNDS[3] + 1e-9 for p in LAT)
    out["v2_regression_v1_dev_F4_001_layout_excluded"] = (0.13, 0.05) not in LAT and (-0.13, 0.0) not in LAT
    out["v2_checker_bounds_unchanged"] = PB == (-0.13, 0.13, -0.10, 0.28)
    # v3 F7 regression: every F7 reference target >= 0.02 m inside its zone, >= 3 interior valid points; strict scoring kept
    f7 = [x for x in allx if x["family"] == "F7"]
    out["v3_f7_reference_margin_ge_0.02"] = all(zone_margin(f7_target(x), x["private"]["goals"][0]["zone"]) >= ZONE_REF_MARGIN - 1e-9 for x in f7)
    out["v3_f7_ge3_interior_points"] = all(x["signature"]["interior_valid_points"] >= 3 for x in f7)
    zz = f7[0]["private"]["goals"][0]["zone"]
    edge_state = MockTabletopEnv().reset(task_of(f7[0]), seed=0)
    eo = edge_state.objects[f7[0]["private"]["goals"][0]["obj"]].pose
    eo.x, eo.y = zz[1] + 0.00003, (zz[2] + zz[3]) / 2
    out["v3_in_zone_still_strict"] = eval_pred(f7[0]["private"]["goals"][0], edge_state) is False
    dg = zone_diagnostics(f7[0], [{"call": "pick", "ok": True, "args": {"object_id": f7[0]["private"]["goals"][0]["obj"]}},
                                  {"call": "place", "ok": True, "args": {"x": zz[1], "y": (zz[2] + zz[3]) / 2}}], edge_state)[0]
    out["v3_zone_diagnostics"] = dg["commanded_inside"] and dg["commanded_margin_m"] == 0 and not dg["actual_inside"] and dg["actual_signed_margin_m"] < 0
    print(json.dumps(out, indent=1))
    assert all(out.values()), {k: v for k, v in out.items() if not v}
    return A, V


# ------------------------------------------------------------------ generate / preflight / freeze / pilot

SRC = ["src/robot_agent/plan_check.py", "src/robot_agent/feasibility.py", "src/robot_agent/skills.py", "src/robot_agent/env.py",
       "src/robot_agent/world.py", "src/robot_agent/goals.py", "src/robot_agent/loop.py", "src/robot_agent/robosuite_env.py",
       "src/robot_agent/executor.py", "src/robot_agent/planner.py", "src/robot_agent/policies.py", "f040_robocasa_worker.py",
       "f038_phase3_projection.py", "f028_eval.py", "f033_eval.py", "f037_phase1.py", "f031_ctx16k.py", "f011c_eval.py"]
PRESERVED = {"f038_robocasa_worker.py": "e6121cae", "f038_phase1.py": "4ca3b00c", "f038_phase2.py": "be00c1df", "f038_phase3.py": "c224d76e",
             "f038_phase3_projection.py": "b40503fe", "f038_phase3_swift.py": "5bae2d93", "f039_robocasa_worker.py": "28c8e704",
             "f039_scene_graph.py": "77bd13a2", "f039_run.py": "564c5f4a"}


def _hashes():
    return {p: sha((ROOT / p).read_bytes()) for p in SRC}


def generate(out: Path):
    if (out / "instances.json").exists():
        sys.exit("instances already generated")
    out.mkdir(parents=True, exist_ok=True)
    A, V = selftest()
    raw = json.dumps({"version": BENCH_VERSION, "generation_bounds": GEN_BOUNDS, "planning_bounds": PB, "splits": A, "validation": V,
                      "python": platform.python_version(), "source_sha256": _hashes(), "script_sha256": sha(Path(__file__).read_bytes())},
                     indent=1, default=str).encode()
    (out / "instances.json").write_bytes(raw)
    (out / "instances.sha256").write_text(hashlib.sha256(raw).hexdigest())
    os.chmod(out / "instances.json", 0o444)
    print("instances", hashlib.sha256(raw).hexdigest(), {s: len(v) for s, v in A.items()})


def load_instances(out: Path):
    raw = (out / "instances.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == (out / "instances.sha256").read_text().strip(), "instances changed"
    d = json.loads(raw)
    regen = generate_all()
    assert canon(regen) == canon(d["splits"]), "generator no longer reproduces the stored instances"
    return raw, d


def pilot_sample(d):
    dev = d["splits"]["dev"]
    pf = [x for f in FAMILIES[:7] for x in [y for y in dev if y["family"] == f][:2]] + d["splits"]["probe"]
    sw = [next(y for y in dev if y["family"] == f) for f in FAMILIES[:7]]
    return pf, sw


def preflight(out: Path):
    raw, d = load_instances(out)
    assert all(sha((ROOT / p).read_bytes()).startswith(v) for p, v in PRESERVED.items()), "F038/F039 files changed"
    pdir = out / "preflight"
    pdir.mkdir(exist_ok=True)
    sample, _ = pilot_sample(d)
    R = {}
    for x in sample:
        f = pdir / f"{x['id']}.json"
        if f.exists():
            R[x["id"]] = json.loads(f.read_text())
            continue
        t0 = time.time()
        rec = {}

        def src(state, reason, x=x, rec=rec):
            ps = project(state)
            ops = P(x["private"]["reference"])
            cp = pc.check_plan(ops, check_task(x), ps, bounds=PB, clearance=CLEARANCE)
            cr = pc.check_plan(ops, check_task(x), state, bounds=PB, clearance=CLEARANCE)
            rec.update({"initial_raw": state.model_dump(mode="json"), "initial_projected": ps.model_dump(mode="json"),
                        "valid_projected": cp["valid"], "valid_raw": cr["valid"], "predicted": cr["predicted_states"]})
            return {"ops": x["private"]["reference"], "check": cr} if cp["valid"] and cr["valid"] else None

        with F040Env(x["cubes"]) as env:
            fol = pc.PlanFollower(source=src, max_replans=0, tolerances=PHYSICAL_TOLERANCES)
            loop = AgentLoop(env, fol, trace_dir=pdir / x["id"], **h.BUDGETS)
            r = loop.run(task_of(x), seed=0)
            final = env.observe()
            info = env.backend_info
        ev = loop.tracer.events
        calls = {e["call_id"]: e for e in ev if e["event"] == "tool_call"}
        res = [e for e in ev if e["event"] == "tool_result" and calls[e["call_id"]]["name"] in ("pick", "place")]
        inter = [WorldState.model_validate(e["world_state"]) for e in res]
        dev_ = []
        for i, e in enumerate(res):
            if rec.get("predicted") and i < len(rec["predicted"]) and rec["predicted"][i]:
                pe = WorldState.model_validate(rec["predicted"][i])
                dev_.append(max(abs(getattr(pe.objects[k].pose, c) - getattr(inter[i].objects[k].pose, c)) for k in pe.objects for c in "xy"))
        sc = score(x, final, inter)
        obs = [e for e in ev if e["event"] == "tool_result"]
        picks = []
        for i, e in enumerate(obs):
            c = calls[e["call_id"]]
            if c["name"] == "pick" and i > 0:
                prev = WorldState.model_validate(obs[i - 1]["world_state"])
                o = prev.objects[c["args"]["object_id"]].pose
                picks.append({"object": c["args"]["object_id"], "observed_xy": [o.x, o.y], "planning_boundary_margin_m": boundary_margin([o.x, o.y])})
        rest = {k: [o.pose.x, o.pose.y, o.pose.z] for k, o in final.objects.items() if o.kind == "cube"}
        physd = [{"call": calls[e["call_id"]]["name"], "args": calls[e["call_id"]]["args"], "ok": e["ok"]} for e in res]
        rec["zone_diagnostics"] = zone_diagnostics(x, physd, final)
        lands, held = [], None
        for e, pd in zip(res, physd):
            if pd["call"] == "pick" and pd["ok"]:
                held = pd["args"]["object_id"]
            elif pd["call"] == "place" and held:
                o = WorldState.model_validate(e["world_state"]).objects[held].pose
                lands.append({"object": held, "target": [pd["args"]["x"], pd["args"]["y"]], "landing_error_m": math.hypot(o.x - pd["args"]["x"], o.y - pd["args"]["y"])})
        rec["landings"] = lands
        rec["max_landing_error_m"] = max((l_["landing_error_m"] for l_ in lands), default=None)
        rec.update({"picks": picks, "min_pick_planning_boundary_margin_m": min((p["planning_boundary_margin_m"] for p in picks), default=None),
                    "final_resting_xyz": rest, "min_final_planning_boundary_margin_m": min(boundary_margin(v[:2]) for v in rest.values())})
        rec.update({"id": x["id"], "family": x["family"], "termination": r.reason, "follower_stopped": fol.stopped,
                    "physical_attempts": len(res), "rejections": sum(not e["ok"] for e in res),
                    "verify_failures": sum(1 for v in ev if v["event"] == "verify" and v["ok"] is False),
                    "validation_errors": [e["failure"] for e in ev if e["event"] == "validation_error"],
                    "expected_actions": 2 * x["private"]["lower_bound_moves"], "score": sc,
                    "predicted_vs_observed_max_m": max(dev_) if dev_ else None, "final_state": final.model_dump(mode="json"),
                    "backend_reach": info["reach"], "worker_sha256": info["versions"]["worker_sha256"], "wall_s": round(time.time() - t0, 1)})
        rec["pass"] = bool(rec["valid_projected"] and rec["valid_raw"] and sc["full_success"] and rec["rejections"] == 0 and
                           rec["verify_failures"] == 0 and not rec["validation_errors"] and fol.stopped is None and
                           rec["physical_attempts"] == rec["expected_actions"] and info["reach"] == WORKER_REACH)
        f.write_text(json.dumps(rec, indent=1, default=str))
        R[x["id"]] = rec
        print("PF", x["id"], rec["pass"], r.reason, rec["physical_attempts"], rec["rejections"], round(rec["predicted_vs_observed_max_m"] or -1, 4),
              sc["full_success"], rec["wall_s"], flush=True)
        if not rec["pass"]:
            print("STOP: unexplained preflight failure", x["id"])
            break
    summ = {"version": BENCH_VERSION, "instances_sha256": hashlib.sha256(raw).hexdigest(),
            "results": {k: {kk: v.get(kk) for kk in ("pass", "physical_attempts", "rejections", "predicted_vs_observed_max_m", "wall_s",
                                                       "min_pick_planning_boundary_margin_m", "min_final_planning_boundary_margin_m")} for k, v in R.items()}, "all_pass": all(v["pass"] for v in R.values()) and len(R) == len(sample),
            "source_sha256": _hashes(), "script_sha256": sha(Path(__file__).read_bytes())}
    (out / "preflight_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps({k: summ[k] for k in ("all_pass",)}), len(R), "of", len(sample))


def freeze_pilot(out: Path):
    raw, d = load_instances(out)
    summ = json.loads((out / "preflight_summary.json").read_text())
    assert summ["all_pass"] and summ["instances_sha256"] == hashlib.sha256(raw).hexdigest()
    assert not (out / "pilot_inputs.json").exists(), "already frozen"
    _, sw = pilot_sample(d)
    contracts = f33.contracts(PB, 0.09)
    msgs = {}
    for x in sw:
        pf = json.loads((out / "preflight" / f"{x['id']}.json").read_text())
        m = planning_message(x, WorldState.model_validate(pf["initial_projected"]), contracts)
        assert not leak_scan(x, m), leak_scan(x, m)
        msgs[job_id(x)] = {"text": m, "sha256": sha(m.encode())}
    inp = {"jobs": [job_id(x) for x in sw], "messages": msgs, "instances_sha256": hashlib.sha256(raw).hexdigest(),
           "model": c16.MODEL, "request": f28.REQUEST, "timeout_s": TIMEOUT_S, "max_revisions": MAX_REVISIONS, "max_replans": MAX_REPLANS,
           "call_budget": CALLS_PER_EPISODE * len(sw), "planning_bounds": PB, "clearance": CLEARANCE, "contracts": contracts,
           "system_prompt_sha256": sha(SYSTEM_PROMPT.encode()), "parser": "strict plan_check.parse_plan; fallback extract_single_plan",
           "source_sha256": _hashes(), "script_sha256": sha(Path(__file__).read_bytes())}
    rawi = json.dumps(inp, indent=1).encode()
    (out / "pilot_inputs.json").write_bytes(rawi)
    (out / "pilot_inputs.sha256").write_text(hashlib.sha256(rawi).hexdigest())
    os.chmod(out / "pilot_inputs.json", 0o444)
    print("frozen pilot", hashlib.sha256(rawi).hexdigest(), {k: v["sha256"][:12] for k, v in msgs.items()}, "call budget", inp["call_budget"])


def pilot(out: Path, max_jobs=None, inputs="pilot_inputs.json"):
    raw, d = load_instances(out)
    ipath, spath = out / inputs, out / inputs.replace(".json", ".sha256")
    praw = ipath.read_bytes()
    assert hashlib.sha256(praw).hexdigest() == spath.read_text().strip(), "pilot inputs changed"
    pin = json.loads(praw)
    assert pin["script_sha256"] == sha(Path(__file__).read_bytes()) and pin["source_sha256"] == _hashes(), "code changed since freeze"

    def recheck():
        assert hashlib.sha256(ipath.read_bytes()).hexdigest() == spath.read_text().strip() == hashlib.sha256(praw).hexdigest()
    frozen = {**pin["messages"], "_recheck": recheck}
    _, sw = pilot_sample(d)
    ident = c16.identity()
    assert ident["only_difference"] and ident["same_template"] and ident["same_model_info"], ident
    srv, pre_journal = load_only_context_check()
    assert srv["all_cmd_ctx"] == [c16.NUM_CTX] and srv["all_n_ctx"] == [c16.NUM_CTX], srv
    bdir = out / "pilot_batches"
    bdir.mkdir(exist_ok=True)
    bn = len(list(bdir.glob("batch_*.json")))
    h.MODEL = c16.MODEL
    from f024_harness import unload_all
    unload_all()
    since = time.strftime("%Y-%m-%d %H:%M:%S")
    start = h.provenance(f"f040pilot:{bn}:start")
    used_before = sum(len(json.loads(f.read_text())["rows"]) for f in (out / "pilot" / "results").glob("*.json")) if (out / "pilot" / "results").exists() else 0
    budget = {"used": used_before, "cap": pin["call_budget"]}
    all_rows = []

    def mk(rows):
        def make(dd):
            inner = timed_chat(rows)(dd)

            def chat(messages):
                n0 = len(rows)
                try:
                    return inner(messages)
                finally:
                    all_rows.extend(rows[n0:])
            return chat
        return make
    t0 = time.time()
    done, ran, skipped, abort = run_jobs(out / "pilot", sw, frozen, lambda x: F040Env(x["cubes"]), mk, budget, max_jobs=max_jobs,
                                         on_result=lambda ep: print("EP", ep["id"], ep["category"], ep["first"], ep["replans"],
                                                                    ep["physical_attempts"], ep["physical_rejections"], ep["llm"], flush=True))
    unload_all()
    end = h.provenance(f"f040pilot:{bn}:end")
    journal = h.sh("journalctl", "-u", "ollama", "--no-pager", "--since", since)
    (bdir / f"batch_{bn}_journal.log").write_text(journal)
    (bdir / f"batch_{bn}_preload.log").write_text(pre_journal)
    jc, srv_run = h.journal_counts(journal), c16.server_starts(journal)
    checks = {"batch": bn, "jobs_ran": ran, "jobs_skipped_resumed": skipped, "abort": abort, "wall_s": round(time.time() - t0, 1),
              "calls_this_batch": len(all_rows), "budget_used_total": budget["used"], "budget_cap": budget["cap"],
              "journal_chat_requests_match": jc["chat"] == len(all_rows), "journal_truncations": jc["truncated"],
              "journal_no_foreign_requests": jc["foreign"] == 0, "model_digest_unchanged": start.get("model_digest") == end.get("model_digest") == ident["derived_digest"],
              "isolation_violations": h.check_pcall_rows(all_rows), "every_model_start_ctx_16384": all(v == c16.NUM_CTX for v in srv_run["all_cmd_ctx"]),
              "no_length_finish": all(r["finish_reason"] != "length" for r in all_rows), "thinking_off_verified": all(len(r.get("reasoning") or "") == 0 for r in all_rows),
              "timeout_s": sorted({r.get("timeout_s") for r in all_rows}), "pilot_inputs_sha256": hashlib.sha256(praw).hexdigest(),
              "source_unchanged": _hashes() == pin["source_sha256"], "provenance": {"start": start, "end": end}}
    (bdir / f"batch_{bn}.json").write_text(json.dumps(checks, indent=1, default=str))
    print(json.dumps({k: v for k, v in checks.items() if k != "provenance"}, default=str))


def compare(v1_dir: Path, v2_dir: Path):
    """v1 vs v2 per family: generation attempts, structural signatures, reference lengths, staging difficulty, margins."""
    import statistics as st_
    rep_ = {}
    for name, d_ in (("v1", v1_dir), ("v2", v2_dir)):
        d = json.loads((d_ / "instances.json").read_bytes())
        fam = {}
        for split, xs in d["splits"].items():
            for x in xs:
                f = fam.setdefault(x["family"], {"n": 0, "attempts": [], "sigs": set(), "moves": [], "staging_free": [], "f7_frac": [], "margins": [],
                                                 "structure": {}, "rejections": 0})
                key = {"F1": "k", "F2": "blockers", "F3": "depth", "F4": "cycle_type", "F5": "n", "F6": "relation", "F7": "n", "F8": "template"}[x["family"]]
                sk = canon(x["signature"].get(key))
                f["structure"][sk] = f["structure"].get(sk, 0) + 1
                f["rejections"] += sum(x.get("generation_rejections", {}).values())
                f["n"] += 1
                f["attempts"].append(x["generation_attempts"])
                f["sigs"].add(canon({k: v for k, v in x["signature"].items() if k not in ("margin_m", "valid_fraction")}))
                f["moves"].append(x["private"]["lower_bound_moves"])
                pts = [v[1:] for v in x["layout"].values()]
                f["margins"].append(min(min(p[0] - PB[0], PB[1] - p[0], p[1] - PB[2], PB[3] - p[1]) for p in pts +
                                        [[o["destination"]["x"], o["destination"]["y"]] for o in x["private"]["reference"]
                                         if o["op"] == "place" and "x" in o.get("destination", {})]))
                if x["family"] == "F7":
                    f["f7_frac"].append(x["signature"]["valid_fraction"])
                    f.setdefault("f7_ref_margin", []).append(zone_margin(f7_target(x), x["private"]["goals"][0]["zone"]))
                staged = [o for o in x["private"]["reference"] if o["op"] == "place" and "x" in o.get("destination", {})]
                if staged and x["family"] in ("F2", "F4", "F5", "F8"):
                    cubes = {k: v[1:] for k, v in x["layout"].items() if v[0] == "cube"}
                    mover = staged[0]["object_id"]
                    pbl = [(round(i / 100, 2), round(j / 100, 2)) for i in range(-13, 14) for j in range(-10, 29)]
                    free = [q for q in pbl if clear_of(q, [p for k, p in cubes.items() if k != mover]) and clear_of(q, list(x["slots"].values()))
                            and not any(in_box(q, s) for s in x["slots"].values())]
                    f["staging_free"].append(len(free))
        rep_[name] = {k: {"n": v["n"], "acceptance_rate": round(v["n"] / sum(v["attempts"]), 3), "max_attempts": max(v["attempts"]),
                          "signatures": len(v["sigs"]), "moves_mean": round(st_.mean(v["moves"]), 2), "moves_range": [min(v["moves"]), max(v["moves"])],
                          "staging_free_points_median_PB_lattice": st_.median(v["staging_free"]) if v["staging_free"] else None,
                          "f7_valid_fraction_median": st_.median(v["f7_frac"]) if v["f7_frac"] else None,
                          "min_boundary_margin_m": round(min(v["margins"]), 4),
                          "share_on_boundary": round(sum(m <= 1e-9 for m in v["margins"]) / v["n"], 2),
                          "structure": dict(sorted(v["structure"].items())), "rejections": v["rejections"],
                          **({"f7_ref_zone_margin_min_m": round(min(v["f7_ref_margin"]), 3)} if "f7_ref_margin" in v else {})}
                     for k, v in sorted(fam.items())}
    (v2_dir / f"compare_{v1_dir.name}_vs_{v2_dir.name}.json").write_text(json.dumps(rep_, indent=1))
    for f in sorted(rep_["v2"]):
        print(f, "v1", rep_["v1"][f], "\n   v2", rep_["v2"][f])


# ------------------------------------------------------------------ development evaluation (42 dev instances)

DEV_INPUTS = "dev_inputs.json"
CONFIG_KEYS = ("instances_sha256", "model", "request", "timeout_s", "max_revisions", "max_replans", "planning_bounds", "clearance",
               "contracts", "system_prompt_sha256", "parser", "source_sha256")


def preflight_dev(out: Path):
    """Scripted preflight of every dev instance; existing records (same reference plans, worker, controller) are reused."""
    raw, d = load_instances(out)
    global pilot_sample
    orig = pilot_sample
    pilot_sample = lambda d_: (d_["splits"]["dev"], [])  # noqa: E731  (preflight() iterates the first element)
    try:
        prev = out / "preflight_summary.json"
        keep = prev.read_bytes() if prev.exists() else None
        preflight(out)
        os.replace(prev, out / "preflight_summary_dev.json")
        if keep is not None:
            prev.write_bytes(keep)
    finally:
        pilot_sample = orig


def freeze_dev(out: Path):
    raw, d = load_instances(out)
    summ = json.loads((out / "preflight_summary_dev.json").read_text())
    dev = d["splits"]["dev"]
    assert summ["all_pass"] and set(summ["results"]) == {x["id"] for x in dev} and summ["instances_sha256"] == hashlib.sha256(raw).hexdigest()
    assert not (out / DEV_INPUTS).exists(), "already frozen"
    pvf = out / "pilot_inputs_v3b.json"
    pv = json.loads(pvf.read_bytes()) if pvf.exists() else None
    contracts = f33.contracts(PB, 0.09)
    wsha = sha(WORKER.read_bytes())
    pfr = {x["id"]: json.loads((out / "preflight" / f"{x['id']}.json").read_text()) for x in dev}
    assert all(r["worker_sha256"] == wsha and r["backend_reach"] == WORKER_REACH for r in pfr.values()), "worker provenance differs"
    msgs = {}
    for x in dev:
        pf = json.loads((out / "preflight" / f"{x['id']}.json").read_text())
        m = planning_message(x, WorldState.model_validate(pf["initial_projected"]), contracts)
        assert not leak_scan(x, m), leak_scan(x, m)
        msgs[job_id(x)] = {"text": m, "sha256": sha(m.encode())}
    pilot_same = {j: msgs[j] == pv["messages"][j] for j in pv["messages"]} if pv else {}
    assert all(pilot_same.values()), pilot_same
    inp = {"jobs": [job_id(x) for x in dev], "messages": msgs, "instances_sha256": hashlib.sha256(raw).hexdigest(),
           "model": c16.MODEL, "request": f28.REQUEST, "timeout_s": TIMEOUT_S, "max_revisions": MAX_REVISIONS, "max_replans": MAX_REPLANS,
           "call_budget": CALLS_PER_EPISODE * len(dev), "planning_bounds": PB, "clearance": CLEARANCE, "contracts": contracts,
           "system_prompt_sha256": sha(SYSTEM_PROMPT.encode()), "parser": "strict plan_check.parse_plan; fallback extract_single_plan",
           "agentloop_budgets": h.BUDGETS, "accounting": "durable request ledger dev/attempts.jsonl (request_start before every request)",
           "worker_sha256": wsha, "benchmark_version": BENCH_VERSION,
           "reuse": None if pv is None else {"pilot_inputs_v3b_sha256": hashlib.sha256(pvf.read_bytes()).hexdigest(),
                     "pilot_messages_identical": pilot_same, "config_identical": {k: inp_k == pv[k] for k, inp_k in
                     (("instances_sha256", hashlib.sha256(raw).hexdigest()), ("model", c16.MODEL), ("request", f28.REQUEST), ("timeout_s", TIMEOUT_S),
                      ("max_revisions", MAX_REVISIONS), ("max_replans", MAX_REPLANS), ("planning_bounds", list(PB)), ("clearance", CLEARANCE),
                      ("contracts", contracts), ("system_prompt_sha256", sha(SYSTEM_PROMPT.encode())),
                      ("parser", "strict plan_check.parse_plan; fallback extract_single_plan"), ("source_sha256", _hashes()))}},
           "dev_preflight_summary_sha256": sha((out / "preflight_summary_dev.json").read_bytes()),
           "source_sha256": _hashes(), "script_sha256": sha(Path(__file__).read_bytes())}
    assert inp["reuse"] is None or all(inp["reuse"]["config_identical"].values())
    rawi = json.dumps(inp, indent=1).encode()
    (out / DEV_INPUTS).write_bytes(rawi)
    (out / DEV_INPUTS.replace(".json", ".sha256")).write_text(hashlib.sha256(rawi).hexdigest())
    os.chmod(out / DEV_INPUTS, 0o444)
    print("frozen dev", hashlib.sha256(rawi).hexdigest(), "jobs", len(msgs), "call budget", inp["call_budget"], "pilot reuse", inp["reuse"] is not None)


def dev_eval(out: Path, max_jobs=None):
    raw, d = load_instances(out)
    praw = (out / DEV_INPUTS).read_bytes()
    spath = out / DEV_INPUTS.replace(".json", ".sha256")
    assert hashlib.sha256(praw).hexdigest() == spath.read_text().strip(), "dev inputs changed"
    pin = json.loads(praw)
    assert pin["script_sha256"] == sha(Path(__file__).read_bytes()) and pin["source_sha256"] == _hashes(), "code changed since freeze"
    rd, led = out / "dev" / "results", Ledger(out / "dev" / "attempts.jsonl")
    rd.mkdir(parents=True, exist_ok=True)
    if not led.path.exists():  # one-time import of the equivalent pilot records and their 12 requests
        for f in sorted((out / "pilot" / "results").glob("*.json")):
            rec = json.loads(f.read_text())
            assert rec["input_sha256"] == pin["messages"][f.stem]["sha256"], f"{f.stem}: pilot record not equivalent"
            (rd / f.name).write_bytes(f.read_bytes())
            for r in rec["rows"]:
                led.log(event="request_start", job=rec["id"], source="pilot_v3b", imported=True)
                led.log(event="request_end", job=rec["id"], source="pilot_v3b", status="ok", imported=True)
        (out / "dev" / "reused_pilot_records.json").write_text(json.dumps(
            {f.name: sha(f.read_bytes()) for f in sorted((out / "pilot" / "results").glob("*.json"))}, indent=1))

    def recheck():
        assert hashlib.sha256((out / DEV_INPUTS).read_bytes()).hexdigest() == spath.read_text().strip() == hashlib.sha256(praw).hexdigest()
    frozen = {**pin["messages"], "_recheck": recheck}
    dev = d["splits"]["dev"]
    ident = c16.identity()
    assert ident["only_difference"] and ident["same_template"] and ident["same_model_info"], ident
    srv, pre_journal = load_only_context_check()
    assert srv["all_cmd_ctx"] == [c16.NUM_CTX] and srv["all_n_ctx"] == [c16.NUM_CTX], srv
    bdir = out / "dev" / "batches"
    bdir.mkdir(exist_ok=True)
    bn = len(list(bdir.glob("batch_*.json")))
    h.MODEL = c16.MODEL
    from f024_harness import unload_all
    unload_all()
    since = time.strftime("%Y-%m-%d %H:%M:%S")
    start = h.provenance(f"f040dev:{bn}:start")
    started_before = led.started()
    budget = {"used": started_before, "cap": pin["call_budget"], "ledger": led}
    all_rows = []

    def mk(rows):
        def make(dd):
            inner = timed_chat(rows)(dd)

            def chat(messages):
                n0 = len(rows)
                try:
                    return inner(messages)
                finally:
                    all_rows.extend(rows[n0:])
            return chat
        return make
    t0 = time.time()
    done, ran, skipped, abort = run_jobs(out / "dev", dev, frozen, lambda x: F040Env(x["cubes"]), mk, budget, max_jobs=max_jobs,
                                         on_result=lambda ep: print("EP", ep["id"], ep["category"], ep["first"], ep["replans"],
                                                                    ep["physical_attempts"], ep["physical_rejections"], ep["llm"], flush=True))
    unload_all()
    end = h.provenance(f"f040dev:{bn}:end")
    journal = h.sh("journalctl", "-u", "ollama", "--no-pager", "--since", since)
    (bdir / f"batch_{bn}_journal.log").write_text(journal)
    (bdir / f"batch_{bn}_preload.log").write_text(pre_journal)
    jc, srv_run = h.journal_counts(journal), c16.server_starts(journal)
    started_now = led.started() - started_before
    checks = {"batch": bn, "jobs_ran": ran, "jobs_skipped_resumed": skipped, "abort": abort, "wall_s": round(time.time() - t0, 1),
              "requests_started_this_batch_ledger": started_now, "replies_this_batch": len(all_rows),
              "ledger_requests_total": led.started(), "budget_cap": budget["cap"],
              "journal_chat_requests": jc["chat"], "journal_matches_ledger": jc["chat"] == started_now,
              "journal_truncations": jc["truncated"], "journal_no_foreign_requests": jc["foreign"] == 0,
              "model_digest_unchanged": start.get("model_digest") == end.get("model_digest") == ident["derived_digest"],
              "isolation_violations": h.check_pcall_rows(all_rows), "every_model_start_ctx_16384": all(v == c16.NUM_CTX for v in srv_run["all_cmd_ctx"]),
              "no_length_finish": all(r["finish_reason"] != "length" for r in all_rows), "thinking_off_verified": all(len(r.get("reasoning") or "") == 0 for r in all_rows),
              "timeout_s": sorted({r.get("timeout_s") for r in all_rows}), "dev_inputs_sha256": hashlib.sha256(praw).hexdigest(),
              "source_unchanged": _hashes() == pin["source_sha256"], "provenance": {"start": start, "end": end}}
    (bdir / f"batch_{bn}.json").write_text(json.dumps(checks, indent=1, default=str))
    print(json.dumps({k: v for k, v in checks.items() if k != "provenance"}, default=str))


def report_dev(out: Path):
    """Aggregate the 42 dev records (privileged scores, first-plan / post-revision / post-execution outcomes)."""
    import statistics as st_
    raw, d = load_instances(out)
    inst = {x["id"]: x for x in d["splits"]["dev"]}
    R = [json.loads(f.read_text()) for f in sorted((out / "dev" / "results").glob("*.json"))]
    def agg(rs):
        n = len(rs)
        firsts = [r["cycles"][0]["attempts"][0] if r["cycles"] and r["cycles"][0]["attempts"] else None for r in rs]
        feas_first = [f for f in firsts if f and f["valid_projected"]]
        rep_ = [r for r, f in zip(rs, firsts) if f and f["parsed"] and not f["valid_projected"]]
        succ = [r for r in rs if r["score"]["full_success"]]
        return {"n": n, "full_success": sum(r["score"]["full_success"] for r in rs),
                "goal_fraction_mean": round(st_.mean(r["score"]["goal_fraction"] for r in rs), 3) if rs else None,
                "first_strict": sum(bool(f and f["strict"]) for f in firsts), "first_fallback": sum(bool(f and f["fallback"]) for f in firsts),
                "first_parsed": sum(bool(f and f["parsed"]) for f in firsts), "first_feasible": len(feas_first),
                "first_feasible_goal_correct": sum(bool(f["plan_goal_correct"]) for f in feas_first),
                "post_revision_verified": sum(any(c["verified"] for c in r["cycles"][:1]) for r in rs),
                "post_revision_verified_goal_correct": sum(any(a.get("plan_goal_correct") for a in r["cycles"][0]["attempts"]) for r in rs if r["cycles"]),
                "post_execution_success": len(succ),
                "first_infeasible": len(rep_), "first_infeasible_repaired": sum(any(c["verified"] for c in r["cycles"][:1]) for r in rep_),
                "physical_actions": sum(r["physical_attempts"] for r in rs), "rejections": sum(r["physical_rejections"] for r in rs),
                "verify_failures": sum(r["verify_failures"] for r in rs), "deviations": sum(len(r["deviations"]) for r in rs),
                "replans": sum(r["replans"] for r in rs), "efficiency_mean_successes": round(st_.mean(r["efficiency"] for r in succ), 3) if succ else None,
                "categories": {c: sum(r["category"] == c for r in rs) for c in CATEGORIES if any(r["category"] == c for r in rs)},
                "calls": sum(r["llm"]["calls"] for r in rs), "prompt_tokens": sum(r["llm"]["prompt_tokens"] for r in rs),
                "completion_tokens": sum(r["llm"]["completion_tokens"] for r in rs), "latency_s": round(sum(r["llm"]["latency_s"] for r in rs), 1),
                "episode_wall_s": round(sum(r["wall_s"] for r in rs), 1)}
    out_ = {"all": agg(R), "by_family": {f: agg([r for r in R if r["family"] == f]) for f in FAMILIES[:7]}}
    sig = {}
    for r in R:
        s = inst[r["id"]]["signature"]
        key = canon({k: v for k, v in s.items() if k not in ("margin_m", "valid_fraction", "reference_zone_margin_m", "interior_valid_points", "zone_wh")})
        sig.setdefault(key, []).append(r)
    out_["by_signature"] = {k: {"n": len(v), "success": sum(r["score"]["full_success"] for r in v), "ids": [r["id"] for r in v]} for k, v in sorted(sig.items())}
    repair = {}
    for r in R:
        a0 = r["cycles"][0]["attempts"][0] if r["cycles"] and r["cycles"][0]["attempts"] else None
        if a0 and a0["parsed"] and not a0["valid_projected"]:
            code = a0["failure"]["code"]
            e = repair.setdefault(code, {"n": 0, "repaired": 0})
            e["n"] += 1
            e["repaired"] += any(c["verified"] for c in r["cycles"][:1])
    out_["repair_by_first_failure_code"] = repair
    out_["failures"] = [{"id": r["id"], "category": r["category"], "goal_fraction": r["score"]["goal_fraction"],
                         "last_failure": (r["cycles"][-1]["attempts"][-1].get("failure") if r["cycles"] and r["cycles"][-1]["attempts"] else None),
                         "llm_errors": r["llm_errors"]} for r in R if r["category"] != "success"]
    led = Ledger(out / "dev" / "attempts.jsonl").entries()
    out_["accounting"] = {"ledger_requests": sum(e["event"] == "request_start" for e in led),
                          "ledger_errors": sum(e["event"] == "request_end" and e.get("status") == "error" for e in led),
                          "imported_pilot_requests": sum(e["event"] == "request_start" and e.get("imported") for e in led),
                          "replies_in_records": sum(len(r["rows"]) for r in R), "call_budget": json.loads((out / DEV_INPUTS).read_bytes())["call_budget"]}
    B = [json.loads(f.read_text()) for f in sorted((out / "dev" / "batches").glob("batch_*.json"))]
    out_["batches"] = [{k: b[k] for k in ("batch", "jobs_ran", "jobs_skipped_resumed", "abort", "wall_s", "requests_started_this_batch_ledger",
                                          "journal_chat_requests", "journal_matches_ledger", "model_digest_unchanged")} for b in B]
    (out / "dev_report.json").write_text(json.dumps(out_, indent=1))
    print(json.dumps({k: out_[k] for k in ("all", "accounting", "batches", "repair_by_first_failure_code", "failures")}, indent=1))
    for f, v in out_["by_family"].items():
        print(f, {k: v[k] for k in ("n", "full_success", "first_feasible", "first_strict", "first_fallback", "post_revision_verified",
                                    "first_infeasible", "first_infeasible_repaired", "replans", "rejections", "calls", "categories")})


# ------------------------------------------------------------------ held-out preparation (F1-F7 held-out + F8, separately reported)

HELDOUT_INPUTS = "heldout_inputs.json"
HELDOUT_SPLITS = ("heldout", "f8")


def preflight_splits(out: Path, splits=HELDOUT_SPLITS, summary="preflight_summary_heldout.json"):
    """Scripted reference preflight of every instance in `splits`, once each (unchanged preflight() body)."""
    raw, d = load_instances(out)
    global pilot_sample
    orig = pilot_sample
    pilot_sample = lambda d_: ([x for s in splits for x in d_["splits"][s]], [])  # noqa: E731
    try:
        prev = out / "preflight_summary.json"
        keep = prev.read_bytes() if prev.exists() else None
        preflight(out)
        os.replace(prev, out / summary)
        if keep is not None:
            prev.write_bytes(keep)
    finally:
        pilot_sample = orig


def freeze_heldout(out: Path):
    raw, d = load_instances(out)
    xs = [x for s in HELDOUT_SPLITS for x in d["splits"][s]]
    summ = json.loads((out / "preflight_summary_heldout.json").read_text())
    assert summ["all_pass"] and set(summ["results"]) == {x["id"] for x in xs} and summ["instances_sha256"] == hashlib.sha256(raw).hexdigest()
    assert not (out / HELDOUT_INPUTS).exists(), "already frozen"
    dev_in = json.loads((out / DEV_INPUTS).read_bytes())
    contracts = f33.contracts(PB, 0.09)
    wsha = sha(WORKER.read_bytes())
    msgs, leaks = {}, {}
    for x in xs:
        pf = json.loads((out / "preflight" / f"{x['id']}.json").read_text())
        assert pf["worker_sha256"] == wsha and pf["backend_reach"] == WORKER_REACH, f"{x['id']}: worker provenance differs"
        m = planning_message(x, WorldState.model_validate(pf["initial_projected"]), contracts)
        leaks[x["id"]] = leak_scan(x, m) + [f"private reference op {canon(o)}" for o in x["private"]["reference"]
                                            if o["op"] == "place" and "x" in o.get("destination", {}) and
                                            f'"x": {o["destination"]["x"]}, "y": {o["destination"]["y"]}' in m]
        msgs[job_id(x)] = {"text": m, "sha256": sha(m.encode()), "split": x["split"], "family": x["family"]}
    assert not any(leaks.values()), {k: v for k, v in leaks.items() if v}
    ident = c16.identity()  # model metadata only (no inference request)
    cfg = {"model": c16.MODEL, "request": f28.REQUEST, "timeout_s": TIMEOUT_S, "max_revisions": MAX_REVISIONS, "max_replans": MAX_REPLANS,
           "planning_bounds": list(PB), "clearance": CLEARANCE, "contracts": contracts, "system_prompt_sha256": sha(SYSTEM_PROMPT.encode()),
           "parser": "strict plan_check.parse_plan; fallback extract_single_plan", "agentloop_budgets": h.BUDGETS}
    same_as_dev = {k: dev_in[k] == v for k, v in cfg.items()}
    assert all(same_as_dev.values()), same_as_dev
    inp = {"jobs": [job_id(x) for x in xs], "splits": {s: [job_id(x) for x in d["splits"][s]] for s in HELDOUT_SPLITS},
           "report_separately": ["heldout (F1-F7)", "f8 (compositional)"], "messages": msgs, "instances_sha256": hashlib.sha256(raw).hexdigest(),
           **cfg, "call_budget": CALLS_PER_EPISODE * len(xs), "calls_per_episode_cap": CALLS_PER_EPISODE,
           "accounting": "durable request ledger heldout/attempts.jsonl (request_start before every request; budget derived from it)",
           "resume": "results/<job>.json keyed by the frozen input hash; completed jobs are skipped; mismatches abort",
           "model_identity": ident, "model_digest": ident.get("derived_digest"), "worker_sha256": wsha, "benchmark_version": BENCH_VERSION,
           "evaluator": {"script_sha256": sha(Path(__file__).read_bytes()), "scorer": "score() / eval_pred(), unchanged since v4 generation",
                         "classifier": "classify(), unchanged"},
           "config_identical_to_dev_freeze": same_as_dev, "dev_inputs_sha256": hashlib.sha256((out / DEV_INPUTS).read_bytes()).hexdigest(),
           "heldout_preflight_summary_sha256": sha((out / "preflight_summary_heldout.json").read_bytes()),
           "source_sha256": _hashes(), "script_sha256": sha(Path(__file__).read_bytes())}
    rawi = json.dumps(inp, indent=1, default=str).encode()
    (out / HELDOUT_INPUTS).write_bytes(rawi)
    (out / HELDOUT_INPUTS.replace(".json", ".sha256")).write_text(hashlib.sha256(rawi).hexdigest())
    os.chmod(out / HELDOUT_INPUTS, 0o444)
    print("frozen heldout", hashlib.sha256(rawi).hexdigest(), "jobs", len(msgs), {s: len(v) for s, v in inp["splits"].items()},
          "call budget", inp["call_budget"], "model digest", inp["model_digest"])


def heldout_eval(out: Path, max_jobs=None):
    """The held-out Swift run (registered, not yet approved): dev_eval's protocol on heldout_inputs.json, run dir heldout/."""
    raw, d = load_instances(out)
    praw = (out / HELDOUT_INPUTS).read_bytes()
    spath = out / HELDOUT_INPUTS.replace(".json", ".sha256")
    assert hashlib.sha256(praw).hexdigest() == spath.read_text().strip(), "held-out inputs changed"
    pin = json.loads(praw)
    assert pin["script_sha256"] == sha(Path(__file__).read_bytes()) and pin["source_sha256"] == _hashes(), "code changed since freeze"
    rdir = out / "heldout"
    rdir.mkdir(exist_ok=True)
    led = Ledger(rdir / "attempts.jsonl")

    def recheck():
        assert hashlib.sha256((out / HELDOUT_INPUTS).read_bytes()).hexdigest() == spath.read_text().strip() == hashlib.sha256(praw).hexdigest()
    frozen = {k: {"text": v["text"], "sha256": v["sha256"]} for k, v in pin["messages"].items()}
    frozen["_recheck"] = recheck
    xs = [x for s in HELDOUT_SPLITS for x in d["splits"][s]]
    ident = c16.identity()
    assert ident["only_difference"] and ident["same_template"] and ident["same_model_info"] and ident.get("derived_digest") == pin["model_digest"], ident
    srv, pre_journal = load_only_context_check()
    assert srv["all_cmd_ctx"] == [c16.NUM_CTX] and srv["all_n_ctx"] == [c16.NUM_CTX], srv
    bdir = rdir / "batches"
    bdir.mkdir(exist_ok=True)
    bn = len(list(bdir.glob("batch_*.json")))
    h.MODEL = c16.MODEL
    from f024_harness import unload_all
    unload_all()
    since = time.strftime("%Y-%m-%d %H:%M:%S")
    start = h.provenance(f"f040heldout:{bn}:start")
    started_before = led.started()
    budget = {"used": started_before, "cap": pin["call_budget"], "ledger": led}
    all_rows = []

    def mk(rows):
        def make(dd):
            inner = timed_chat(rows)(dd)

            def chat(messages):
                n0 = len(rows)
                try:
                    return inner(messages)
                finally:
                    all_rows.extend(rows[n0:])
            return chat
        return make
    t0 = time.time()
    done, ran, skipped, abort = run_jobs(rdir, xs, frozen, lambda x: F040Env(x["cubes"]), mk, budget, max_jobs=max_jobs,
                                         on_result=lambda ep: print("EP", ep["id"], ep["category"], ep["first"], ep["replans"],
                                                                    ep["physical_attempts"], ep["physical_rejections"], ep["llm"], flush=True))
    unload_all()
    end = h.provenance(f"f040heldout:{bn}:end")
    journal = h.sh("journalctl", "-u", "ollama", "--no-pager", "--since", since)
    (bdir / f"batch_{bn}_journal.log").write_text(journal)
    (bdir / f"batch_{bn}_preload.log").write_text(pre_journal)
    jc, srv_run = h.journal_counts(journal), c16.server_starts(journal)
    started_now = led.started() - started_before
    checks = {"batch": bn, "jobs_ran": ran, "jobs_skipped_resumed": skipped, "abort": abort, "wall_s": round(time.time() - t0, 1),
              "requests_started_this_batch_ledger": started_now, "replies_this_batch": len(all_rows), "ledger_requests_total": led.started(),
              "budget_cap": budget["cap"], "journal_chat_requests": jc["chat"], "journal_matches_ledger": jc["chat"] == started_now,
              "journal_truncations": jc["truncated"], "journal_no_foreign_requests": jc["foreign"] == 0,
              "model_digest_unchanged": start.get("model_digest") == end.get("model_digest") == ident["derived_digest"],
              "isolation_violations": h.check_pcall_rows(all_rows), "every_model_start_ctx_16384": all(v == c16.NUM_CTX for v in srv_run["all_cmd_ctx"]),
              "no_length_finish": all(r["finish_reason"] != "length" for r in all_rows), "thinking_off_verified": all(len(r.get("reasoning") or "") == 0 for r in all_rows),
              "timeout_s": sorted({r.get("timeout_s") for r in all_rows}), "heldout_inputs_sha256": hashlib.sha256(praw).hexdigest(),
              "source_unchanged": _hashes() == pin["source_sha256"], "provenance": {"start": start, "end": end}}
    (bdir / f"batch_{bn}.json").write_text(json.dumps(checks, indent=1, default=str))
    print(json.dumps({k: v for k, v in checks.items() if k != "provenance"}, default=str))


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "selftest":
        selftest()
    elif mode == "compare":
        compare(ROOT / "traces" / Path(sys.argv[2]).name, ROOT / "traces" / Path(sys.argv[3]).name)
    elif mode in ("preflight_heldout", "freeze_heldout"):
        {"preflight_heldout": preflight_splits, "freeze_heldout": freeze_heldout}[mode](ROOT / "traces" / Path(sys.argv[2]).name)
    elif mode == "heldout" and os.environ.get("F040_HELDOUT_ALLOW") == "1":
        mj = int(sys.argv[sys.argv.index("--max-jobs") + 1]) if "--max-jobs" in sys.argv else None
        heldout_eval(ROOT / "traces" / Path(sys.argv[2]).name, mj)
    elif mode in ("preflight_dev", "freeze_dev", "report_dev"):
        {"preflight_dev": preflight_dev, "freeze_dev": freeze_dev, "report_dev": report_dev}[mode](ROOT / "traces" / Path(sys.argv[2]).name)
    elif mode == "dev" and os.environ.get("F040_ALLOW") == "1":
        mj = int(sys.argv[sys.argv.index("--max-jobs") + 1]) if "--max-jobs" in sys.argv else None
        dev_eval(ROOT / "traces" / Path(sys.argv[2]).name, mj)
    elif mode in ("generate", "preflight", "freeze_pilot"):
        {"generate": generate, "preflight": preflight, "freeze_pilot": freeze_pilot}[mode](ROOT / "traces" / Path(sys.argv[2]).name)
    elif mode == "pilot" and os.environ.get("F040_ALLOW") == "1":
        mj = int(sys.argv[sys.argv.index("--max-jobs") + 1]) if "--max-jobs" in sys.argv else None
        inp = sys.argv[sys.argv.index("--inputs") + 1] if "--inputs" in sys.argv else "pilot_inputs.json"
        pilot(ROOT / "traces" / Path(sys.argv[2]).name, mj, inp)
    else:
        sys.exit("selftest | generate <out> | preflight <out> | freeze_pilot <out> | F040_ALLOW=1 pilot <out> [--max-jobs N]")
