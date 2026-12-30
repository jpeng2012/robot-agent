#!/usr/bin/env python3
"""ATT3-P1b intervention-opportunity analysis of the 15 development refusals (CPU; designer-only; never shown to an
agent; robocasa interpreter for numpy and the deployed clearance code).

  python3 p1b_opportunity.py            classify the 15 cases and the synthetic positive controls; print
  python3 p1b_opportunity.py write      also write p1b_opportunity.json

Question (the user's item 6): for each development refusal, from the captured decision state S and on the run-time
ESTIMATE, which of these holds:
  E1  a Type I intervention exists in the interface (a complete sequence passes the deployed geometric checks);
      the joint margin is NOT evaluated on the CPU (no kinematics model), so E1 means "geometrically feasible, joint
      margin unverified";
  E2  one might exist but was not found (no complete sequence on the enumeration lattice, but one with the clearance
      threshold relaxed by the lattice resolution: an off-lattice solution is possible, not shown);
  E3  the run-time evidence cannot determine feasibility on the CPU (the library's own space already passes the
      geometric checks, so the deployed refusal came from the joint margin, which the CPU cannot evaluate);
  E4  recovery needs an earlier decision (a complete sequence exists only with more moves than remain at S);
  E5  recovery needs a new action or a changed safety contract (no Type I sequence even relaxed and with more moves).
A found E1 sequence is additionally marked FRAGILE when its smallest clearance is below the largest estimate shift
of the later looks taken at S (a fresh look can flip it). Nothing here is an impossibility claim about agents: E2/E5
are bounded-enumeration results at the stated resolution.

Method (reuse): the clearance test is the deployed one, `v2_f060_worker.clear_slack` (the planner's `clear` as a
distance, with F052's obstacles); the closing axis is u = (cos(yaw + axis), sin(yaw + axis)), which reproduces all
204 archived per-candidate grasp and placement margins of the 20 P1a refusals to 1e-16 m (`validate`). The search is
F047's iterative deepening (goal moves first, no object twice in a row, a temporary placement only when the budget
allows it). Lattices: goal targets within the goal predicate (radii 0-19 mm x 8 directions, yaw -14..+14 deg within
the goal-move yaw bound); temporary placements on the deployed grid and a 3 x 4 cm lattice in the allowed area with
yaw changes 0 and +-30 deg; cylinder axes every 15 deg, box axes along spannable sides.
Inputs: the archived P1a rows (estimate, radii, obstacles, refused move and its candidate margins, later looks) and
the archived deployed plans (goal of every planned object). An object the deployed planner never planned was
satisfied from the start and is held fixed. Object shapes come from the task's object names (designer-only)."""
import json
import math
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
for p in (ROOT, HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import p1b_interface as I  # noqa: E402

OUT = HERE / "p1b_opportunity.json"
EPS_RELAX = 0.005                                                       # lattice resolution (m): the E2 relaxation
CYL_AXES_DEPLOYED = (0.0, 60.0, 120.0)                                   # v2_f039_bench.CYL_AXES_DEG (pinned by test)
CYL_AXES_INTERFACE = tuple(float(a) for a in range(0, 180, 15))
GOAL_RADII = (0.0, 0.005, 0.010, 0.015, 0.019)
GOAL_YAWS_DEG = (-14.0, -7.0, 0.0, 7.0, 14.0)
FINE_RADII = tuple(0.002 * k for k in range(10)) + (0.0195,)            # the E2 refinement: 2 mm rings, 16 directions, 3.5 deg yaw
FINE_YAWS_DEG = tuple(-14.0 + 3.5 * k for k in range(9))
BUFFER_YAWS_DEG = (-30.0, 0.0, 30.0)
EXTRA_MOVES = 3


def _deployed():
    import numpy as np
    import v2_f047_worker as F
    import v2_f060_worker as F60
    return np, F, F60


# ------------------------------------------------------------------ the case (from archived run-time records)
def case_from_row(row, names):
    rt = row["branches"]["refusal"]["runtime"]
    e0 = rt["e0"]
    goals = {}
    for p in row["episode"].get("plans") or []:
        for s in p.get("steps") or []:
            if not s["buffer"]:
                goals.setdefault(int(s["object"]), tuple(float(x) for x in s["target"]))
    looks = [x["st"] for x in (rt.get("p_look") or []) if x.get("valid") and x.get("st")]
    if (rt.get("p_view") or {}).get("valid") and rt["p_view"].get("st"):
        looks.append(rt["p_view"]["st"])
    return {"st": [tuple(float(v) for v in x[:3]) for x in e0["st"]], "rad": [float(r) for r in e0["rad"]],
            "obstacles": [tuple(map(float, o)) for o in e0.get("obstacles") or []], "moves_left": int(e0["moves_left"]),
            "goals": goals, "cylinder": [n == "cookie_dough" for n in names[:len(e0["st"])]], "names": list(names[:len(e0["st"])]),
            "refused": {"object": int(e0["object"]), "target": [float(x) for x in e0["target"]]}, "looks": looks,
            "refused_candidates": e0["slack"]["candidates"]}


def _model(case):
    return types.SimpleNamespace(n=len(case["st"]), objs=case["names"], rad=case["rad"], _f052=types.SimpleNamespace(obstacles=case["obstacles"]))


def satisfied(case, i, s):
    g = case["goals"].get(i)
    if g is None:
        return None
    return math.hypot(s[0] - g[0], s[1] - g[1]) <= I.REGION_RADIUS_M + 1e-12 and abs(I.wrap(s[2] - g[2])) <= I.PLACE_YAW_TOL_RAD + 1e-12


def move_slack(case, m, i, st, tgt, axes):
    """The deployed geometric move check as a margin: (best over axes of min(grasp, place) clearance, axis), or
    (None, None) when the carry is below the minimum transport."""
    np, F, F60 = _deployed()
    src = st[i]
    if math.hypot(tgt[0] - src[0], tgt[1] - src[1]) < I.MIN_TRANSPORT_M:
        return None, None
    s4 = [tuple(x) + (0,) for x in st]
    best = (-math.inf, None)
    for a in axes:
        th = src[2] + math.radians(a)
        u, u2 = np.array([math.cos(th), math.sin(th)]), np.array([math.cos(th + tgt[2] - src[2]), math.sin(th + tgt[2] - src[2])])
        v = min(F60.clear_slack(m, i, src, u, s4)[0], F60.clear_slack(m, i, tgt, u2, s4)[0])
        if v > best[0]:
            best = (v, a)
    return best


# ------------------------------------------------------------------ action spaces
def axes(case, i, space):
    if case["cylinder"][i] and space == "fine":
        return tuple(float(a) for a in range(0, 180, 5))
    if case["cylinder"][i]:
        return CYL_AXES_DEPLOYED if space == "library" else CYL_AXES_INTERFACE
    return (0.0, 90.0)                                                  # both sides of the ice cubes are spannable (width <= 0.070)


def goal_targets(case, i, st, space):
    g = case["goals"][i]
    if space == "library":
        return [g]
    nominal = abs(I.wrap(g[2] - case["st"][i][2]))                     # Skill B's envelope: from the decision pose (p1b_apply.yaw_ok)
    radii, dirs, yaws = (FINE_RADII, 16, FINE_YAWS_DEG) if space == "fine" else (GOAL_RADII, 8, GOAL_YAWS_DEG)
    out = []
    for r in radii:
        for k in (range(1) if r == 0 else range(dirs)):
            x, y = g[0] + r * math.cos(2 * k * math.pi / dirs), g[1] + r * math.sin(2 * k * math.pi / dirs)
            for dy in yaws:
                yaw = g[2] + math.radians(dy)
                if abs(I.wrap(yaw - st[i][2])) <= max(I.DEST_YAW_RAD, nominal) + 1e-12 and I.inside({}, x, y):
                    out.append((x, y, yaw))
    return out


def buffer_targets(case, i, st, space):
    np, F, _ = _deployed()
    grid = [(float(x), float(y)) for x in F.BUFFER_X for y in F.BUFFER_Y if I.inside({}, x, y)]
    if space == "library":
        return [(x, y, st[i][2]) for x, y in grid]
    pts = grid + [(round(x, 3), round(y, 3)) for x in np.arange(I.BOX[0][0], I.BOX[0][1] + 1e-9, 0.03) for y in np.arange(I.BOX[1][0], I.BOX[1][1] + 1e-9, 0.04)]
    return [(x, y, st[i][2] + math.radians(dy)) for x, y in dict.fromkeys(pts) for dy in BUFFER_YAWS_DEG]


# ------------------------------------------------------------------ search (F047's order, generalized)
def search(case, space, max_moves, threshold=0.0, budget=400000):
    """The first complete sequence (or None) and the move-check count. A move passes when the carry is at least the
    minimum transport and the best candidate's clearance is >= `threshold` (0: the deployed check; < 0: relaxed)."""
    m = _model(case)
    known = sorted(case["goals"])
    n = len(case["st"])
    s0 = tuple(case["st"])
    sat0 = {i for i in known if satisfied(case, i, s0[i])}
    count = {"checks": 0, "stopped": False}

    def pend(st):
        return [i for i in known if not satisfied(case, i, st[i])]

    def dfs(st, left, last, parked):
        p = pend(st)
        if not p and not parked:
            return []
        if len(p) + len(parked - set(p)) > left:
            return None
        for i in p + [j for j in known if j not in p]:
            if i == last:
                continue
            tg = [(t, False) for t in goal_targets(case, i, st, space)] if (i in p or i in parked) else []
            if len(p) + (0 if i in p else 1) <= left - 1:
                tg += [(t, True) for t in buffer_targets(case, i, st, space)]
            for t, buf in tg:
                count["checks"] += 1
                if count["checks"] > budget:
                    count["stopped"] = True
                    return None
                v, a = move_slack(case, m, i, st, t, axes(case, i, space))
                if v is None or v < threshold:
                    continue
                st2 = tuple(t if j == i else st[j] for j in range(n))
                if any(not satisfied(case, j, st2[j]) for j in sat0 if j != i) or (i in sat0 and not buf and not satisfied(case, i, st2[i])):
                    continue
                rest = dfs(st2, left - 1, i, (parked | {i}) if buf else (parked - {i}))
                if rest is not None:
                    return [{"object": i, "target": [round(x, 5) for x in t], "buffer": buf, "axis_deg": a, "clearance_m": round(v, 5)}] + rest
        return None
    for depth in range(1, max_moves + 1):
        r = dfs(s0, depth, None, frozenset())
        if r is not None:
            return r, count
        if count["stopped"]:
            break
    return None, count


def elements(case, seq):
    """Which interface elements a sequence uses beyond the library's space."""
    out = set()
    for s in seq:
        i = s["object"]
        if case["cylinder"][i] and s["axis_deg"] not in CYL_AXES_DEPLOYED:
            out.add("new_closing_axis")
        if not s["buffer"] and any(abs(a - b) > 1e-9 for a, b in zip(s["target"], case["goals"][i])):
            out.add("goal_tolerant_target")
        if s["buffer"]:
            out.add("temporary_placement")
    return sorted(out)


def look_shift(case):
    return max([max(math.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(case["st"], lk)) for lk in case["looks"]] or [0.0])


def classify(case):
    k = case["moves_left"]
    lib, c_lib = search(case, "library", k)
    intf, c_int = search(case, "interface", k)
    rec = {"moves_left": k, "checks": {"library": c_lib["checks"], "interface": c_int["checks"]},
           "budget_stopped": c_lib["stopped"] or c_int["stopped"], "later_look_shift_m": round(look_shift(case), 5),
           "refused_joint_blocked": any(c.get("joint_rad") is not None and c["joint_rad"] < 0 and min(c["grasp_m"], c["place_m"]) >= 0 for c in case["refused_candidates"])}
    if lib is not None:
        rec.update(category="E3", why="the library's own space passes the geometric checks: the deployed refusal is a joint-margin or "
                                      "search-order effect the CPU cannot evaluate", sequence=lib)
        return rec
    if intf is not None:
        mn = min(s["clearance_m"] for s in intf)
        rec.update(category="E1", why="a complete Type I sequence passes the deployed geometric checks (joint margin not evaluated)", sequence=intf,
                   elements=elements(case, intf), min_clearance_m=mn, fragile=bool(mn < rec["later_look_shift_m"]))
        return rec
    fine, c_fine = search(case, "fine", k, budget=2000000)
    rec["checks"]["fine"] = c_fine["checks"]
    rec["budget_stopped"] = rec["budget_stopped"] or c_fine["stopped"]
    if fine is not None:
        mn = min(s["clearance_m"] for s in fine)
        rec.update(category="E1", why="a complete Type I sequence on the refined goal lattice passes the deployed geometric checks (joint margin "
                                      "not evaluated)", sequence=fine, elements=elements(case, fine), min_clearance_m=mn,
                   fragile=bool(mn < rec["later_look_shift_m"]), found_on="fine lattice")
        return rec
    rel, c_rel = search(case, "interface", k, threshold=-EPS_RELAX)
    rec["checks"]["relaxed"] = c_rel["checks"]
    if rel is not None:
        rec["relaxed_min_clearance_m"] = min(s["clearance_m"] for s in rel)
        rec["within_look_shift"] = bool(-rec["relaxed_min_clearance_m"] < rec["later_look_shift_m"])
        rec.update(category="E2", why=f"no sequence on the lattice or the refined lattice, but one with clearances down to -{EPS_RELAX * 1000:.0f} mm: "
                                      "an off-lattice solution is possible, not shown", sequence=rel)
        return rec
    more, c_more = search(case, "interface", k + EXTRA_MOVES)
    rec["checks"]["more_moves"] = c_more["checks"]
    if more is not None:
        rec.update(category="E4", why=f"complete only with {len(more)} moves ({k} remain): needs an earlier decision", sequence=more, moves_needed=len(more))
        return rec
    rec.update(category="E5", why="no Type I sequence on the lattice, relaxed, or with more moves: needs a new action or a changed check")
    return rec


# ------------------------------------------------------------------ synthetic positive controls
def synthetic(kind):
    """Cases with a known answer (radius 0.025 m boxes; the box area). E1: an obstacle diagonal to the exact goal is
    inside the open hand's zone for both closing axes, 19 mm away along the diagonal it is not; E4: a swap needs a
    temporary placement (3 moves) and 2 remain; E3: nothing in the way; E5: two goals overlap."""
    base = {"rad": [0.025, 0.025, 0.025], "obstacles": [], "cylinder": [False, False, False], "names": ["box_a", "box_b", "box_c"],
            "refused": {"object": 0, "target": [0.0, 0.0, 0.0]}, "looks": [], "refused_candidates": []}
    if kind == "tolerance":
        return {**base, "st": [(0.10, -0.12, 0.0), (0.0, 0.12, 0.0), (0.10, 0.12, 0.0)], "moves_left": 1, "obstacles": [(0.035, 0.035, 0.01)],
                "goals": {0: (0.0, 0.0, 0.0), 1: (0.0, 0.12, 0.0), 2: (0.10, 0.12, 0.0)}, "expect": "E1"}
    if kind == "budget":
        return {**base, "st": [(0.0, -0.10, 0.0), (0.0, 0.10, 0.0), (0.10, 0.0, 0.0)], "moves_left": 2,
                "goals": {0: (0.0, 0.10, 0.0), 1: (0.0, -0.10, 0.0), 2: (0.10, 0.0, 0.0)}, "expect": "E4"}
    if kind == "library":
        return {**base, "st": [(0.0, -0.12, 0.0), (0.0, 0.12, 0.0), (0.10, 0.0, 0.0)], "moves_left": 2,
                "goals": {0: (0.08, -0.12, 0.0), 1: (0.08, 0.12, 0.0), 2: (0.10, 0.0, 0.0)}, "expect": "E3"}
    if kind == "impossible":
        return {**base, "st": [(0.0, -0.12, 0.0), (0.0, 0.12, 0.0), (0.10, 0.0, 0.0)], "moves_left": 2,
                "goals": {0: (0.08, 0.0, 0.0), 1: (0.08, 0.0, 0.0), 2: (0.10, -0.15, 0.0)}, "expect": "E5"}
    raise ValueError(kind)


CONTROLS = ("tolerance", "budget", "library", "impossible")


def development_cases():
    import p1b_gap_analysis as GA
    import p1b_panels as PN
    sys.path.insert(0, str(HERE.parent / "p1a"))
    import p1a_pilot as PP
    rows, dev = GA.rows(), PP._evidence()
    pan = PN.load()["panels"]["development"]
    out = []
    for e in pan:
        names = list(dev[e["key"]][1]["privileged"]["truth_at_S"])         # names only (shapes); designer-only analysis
        out.append((e["case"], e["key"], case_from_row(rows[e["key"]], names)))
    return out


def validate():
    """The closing-axis formula against every archived per-candidate margin of the 20 P1a refusals."""
    import p1b_gap_analysis as GA
    np, F, F60 = _deployed()
    worst, n = 0.0, 0
    for row in GA.rows().values():
        e0 = row["branches"]["refusal"]["runtime"]["e0"]
        case = {"st": [tuple(x[:3]) for x in e0["st"]], "rad": e0["rad"], "obstacles": e0.get("obstacles") or [], "names": ["a", "b", "c"][:len(e0["st"])]}
        m, st, i, t = _model(case), [tuple(x) for x in e0["st"]], e0["object"], e0["target"]
        for c in e0["slack"]["candidates"]:
            th = st[i][2] + math.radians(int(c["id"][1:4]))
            u, u2 = np.array([math.cos(th), math.sin(th)]), np.array([math.cos(th + t[2] - st[i][2]), math.sin(th + t[2] - st[i][2])])
            worst = max(worst, abs(F60.clear_slack(m, i, st[i], u, st)[0] - c["grasp_m"]), abs(F60.clear_slack(m, i, t, u2, st)[0] - c["place_m"]))
            n += 1
    return {"candidates": n, "max_abs_error_m": worst}


def main(write=False):
    out = {"schema": "att3.p1b.opportunity.v1", "access": "designer only (uses task object names from the archive; never shown to an agent)",
           "validation": validate(), "controls": {}, "cases": {}}
    for k in CONTROLS:
        c = synthetic(k)
        r = classify(c)
        out["controls"][k] = {"expected": c["expect"], "got": r["category"], "elements": r.get("elements"), "why": r["why"]}
    for label, key, case in development_cases():
        r = classify(case)
        out["cases"][label] = {"key": key, **{k: v for k, v in r.items() if k != "sequence"}, "sequence": r.get("sequence")}
    counts = {}
    for r in out["cases"].values():
        counts[r["category"]] = counts.get(r["category"], 0) + 1
    out["counts"] = dict(sorted(counts.items()))
    if write:
        OUT.write_text(json.dumps(out, indent=1, default=float) + "\n")
    return out


if __name__ == "__main__":
    o = main(write=sys.argv[1:] == ["write"])
    print("validation", o["validation"])
    for k, v in o["controls"].items():
        print("control", k, v["expected"], v["got"], v["elements"])
    for k, v in o["cases"].items():
        print(k, v["key"], v["category"], v.get("found_on"), v.get("elements"), v.get("fragile"), v.get("relaxed_min_clearance_m"), v.get("within_look_shift"),
              v["later_look_shift_m"], v["checks"], v["moves_left"], v["refused_joint_blocked"], v["budget_stopped"])
    print(o["counts"])
