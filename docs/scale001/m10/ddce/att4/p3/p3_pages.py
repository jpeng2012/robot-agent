"""ATT4-P3: what an agent sees. The same page for arms B, B+ and C; five measurements for B+ and C (and the fixed rule of arm A). CPU; nothing is simulated.

  python p3_pages.py        writes p3_pages.json (the 16 cases, and the 2 of the check of the machinery)

Read here: the state at the refusal (estimate, refused move, the planner's own numbers), new looks taken from the same place before anything moved, the task, and planner or
geometry calculations on them. NOT read: p3_table.json, any run that followed the refusal (`at_refusal` hands over nothing of them), simulator truth. One exception, declared: in
the one-object scenes an estimate IS the recorded true start plus the error registered for that look (ATT4-P2B); it is rebuilt here the same way.
A measurement never names an intervention, says what works, or says what to do. Names, seeds, case numbers and earlier results are taken out (`leaks`)."""
import json
import math
import re
from pathlib import Path

import p3_table as T

HERE = Path(__file__).resolve().parent
MM, DEG = 1000.0, 180 / math.pi
KINDS = {"cookie_dough": "round", "holder": "holder"}
PROBES = ("fresh_looks", "arm_posture", "hand_shape", "other_grasps_and_places", "finger_opening")
OPENINGS_M = (0.040, 0.036, 0.032, 0.028, 0.024, 0.020, 0.016)
SIDE_M, RULE_MM = 0.007, 10.0                                           # least room per side between finger and object; least clearance under the accurate hand shape (contracts A, H, N)
PHASE = {"entry": "way in", "approach": "way in", "lift": "lifting", "transport": "carrying", "lower": "putting down", "retreat": "leaving", "narrowing": "fingers moving in", "closing": "closing", "opening": "letting go", "way up": "leaving"}
r1 = lambda v: round(float(v), 1)                                       # noqa: E731


def alias(i, n_own):
    return f"object {i + 1}" if i < n_own else "neighbour"


def spread(a, b):
    """The largest change of any estimate between two looks: mm and degrees."""
    return r1(max(MM * math.hypot(x[0] - y[0], x[1] - y[1]) for x, y in zip(a, b))), r1(max(DEG * abs((x[2] - y[2] + math.pi / 4) % (math.pi / 2) - math.pi / 4) for x, y in zip(a, b)))


def at_refusal(case):
    """All that a page of a three-object case may be made of: what the robot had when it was refused, and its new looks. No run, no plan, no outcome."""
    b = T.record(case)
    keep = ("object", "target", "st", "rad", "obstacles", "moves_left", "slack")
    return {"runtime": {"e0": {k: b["runtime"]["e0"][k] for k in keep}, "p_look": [{k: x[k] for k in ("valid", "st", "obstacles") if k in x} for x in b["runtime"]["p_look"]]}}


def wider(s, i):
    """The wider search's own list of grasps and shifted goals for one object: calculated from the estimate by the same code that made it in the runs (p1b_controls.k_hx)."""
    import p1b_apply as AP
    import p1b_controls as CT
    import v2_f039_bench as Bn
    out = CT.k_hx(s["view"])
    return AP.build_candidates(Bn, [c for c in out["candidates"] if c["object"] == i], {i: s["cands"][i]}).get(i, []), [(t["x"], t["y"], t["yaw"]) for t in out["targets"] if t["object"] == i]


def at_look(m, i, tgt, x, F60):
    """The refused move's best clearance on another look's estimate."""
    held, m._f052.obstacles = m._f052.obstacles, [tuple(o) for o in x["obstacles"]]
    try:
        return r1(MM * max(min(c["grasp_m"], c["place_m"]) for c in F60.move_slack(m, i, tuple(tuple(v) for v in x["st"]), tgt, joint=False)["candidates"]))
    finally:
        m._f052.obstacles = held


def tabletop(case):
    import p2_bench as B2
    import p2_cases as PC
    import v2_f060_worker as F60
    b = at_refusal(case)
    e = b["runtime"]["e0"]
    s, src = T.snapshot(case, b)
    e_st = [list(x) for x in e["st"]]
    for o, x in zip(s["view"]["objects"], e_st):                        # the estimate of the very capture whose runs are in the table
        o["pose"], o["placed"] = x[:3], x[3]
    s["rad"], s["obstacles"] = e["rad"], e["obstacles"]
    s, m, G, st = PC.build(s)
    goals = [bool(m.satisfied(k, st)) for k in range(len(st))]          # on the estimate, as the robot judges it
    for o, g, ok in zip(s["view"]["objects"], s["goal"], goals):
        o.update({"goal": list(g), "satisfied_on_estimate": ok})
    s["view"].update({"obstacles": e["obstacles"], "area": s.get("area") or s["view"]["area"]})
    i, tgt, names = e["object"], tuple(e["target"]), {o: f"object {k + 1}" for k, o in enumerate(s["objs"])} | {"extra": "neighbour"}
    cs = [{"grasp": k + 1, "clearance_at_grasp_mm": r1(MM * c["grasp_m"]), "nearest_at_grasp": names[c["grasp_by"][0]] if c["grasp_by"][0] else None, "clearance_at_goal_mm": r1(MM * c["place_m"]), "nearest_at_goal": names[c["place_by"][0]] if c["place_by"][0] else None,
           "least_joint_margin_rad": round(c["joint_rad"] + T.PLANNER_MARGIN, 3)} for k, c in enumerate(e["slack"]["candidates"])]
    page = {"task": f"{len(st)} objects on a counter, each with its own goal place (within 20 mm and 15 degrees).",
            "objects": [{"name": f"object {k + 1}", "shape": KINDS.get(o, "cube"), "half_width_mm": r1(MM * (e["rad"][k] / (1 if KINDS.get(o) else math.sqrt(2)))), "position_mm": [r1(MM * v) for v in e_st[k][:2]], "turned_deg": r1(DEG * e_st[k][2]),
                         "goal_mm": [r1(MM * v) for v in s["goal"][k][:2]], "goal_turned_deg": r1(DEG * s["goal"][k][2]), "at_goal": goals[k]} for k, o in enumerate(s["objs"])],
            "surroundings": [{"name": "neighbour", "what": "an object without a goal; it must not be touched", "radius_mm": r1(MM * r), "position_mm": [r1(MM * x), r1(MM * y)]} for x, y, r in e["obstacles"]],
            "moves_left": e["moves_left"], "hand_model_in_use": "coarse rectangle", "clearance_rule": "a grasp is refused if any clearance is below 0 mm (the rectangle contains the reserve)",
            "what_happened": f"The planner refused to move object {i + 1} to its goal, and found no complete sequence of moves with its usual settings.", "grasps_tried": cs}
    looks = [x for x in b["runtime"]["p_look"] if x.get("valid")]
    with B2.HeightAware(m) as X:
        sol = X.solids(i, st)

        def best(w):
            v = []
            for c in m.cands[i]:
                try:
                    x = X.M.clearance(X.hand, X.own(i), st[i], tgt, c, sol, w=w)
                except ValueError:
                    continue
                v.append(min((q[0], n, q[1]) for n, q in x.items()))
            return max(v, default=(-1.0, "none", None), key=lambda q: q[0])
        half = X.own(i)[1]
        shapes = {w: best(w) for w in OPENINGS_M if w >= half + SIDE_M - 1e-9}
    sl = F60.move_slack(m, i, st, tgt, joint=False)["candidates"]
    low = lambda st_, t_: r1(MM * max(min(c["grasp_m"], c["place_m"]) for c in F60.move_slack(m, i, st_, t_, joint=False)["candidates"]))      # noqa: E731
    away = {}
    for j in range(len(st)):                                            # the refused move, were another object not there
        if j != i:
            far = tuple((9.0, 9.0 + n, *x[2:]) if n == j else x for n, x in enumerate(st))
            away[f"object {j + 1}"] = low(far, tgt)
    kept = m.cands[i]
    grasps, places = wider(s, i)
    m.cands[i] = kept + grasps
    more = max(low(st, t) for t in [tgt, *places])
    m.cands[i] = kept
    probes = {
        "fresh_looks": [{"look": n + 1, "largest_shift_mm": spread(e_st, x["st"])[0], "largest_turn_deg": spread(e_st, x["st"])[1], "best_clearance_of_the_move_mm": at_look(m, i, tgt, x, F60)} for n, x in enumerate(looks)],
        "arm_posture": {"what": "least joint margin along the path of each usual grasp: the worst and the best path; every path begins at the present posture", "worst_rad": min(c["least_joint_margin_rad"] for c in cs), "best_rad": max(c["least_joint_margin_rad"] for c in cs),
                        "paths_that_share_one_margin": max(sum(abs(c["least_joint_margin_rad"] - d["least_joint_margin_rad"]) < 1e-9 for d in cs) for c in cs), "paths": len(cs), "rule_rad": T.PLANNER_MARGIN},
        "hand_shape": {"what": "best clearance of the move under each hand model, hand fully open", "coarse_rectangle_mm": r1(MM * max(min(c["grasp_m"], c["place_m"]) for c in sl)), "rule_for_the_rectangle_mm": 0.0, "accurate_shape_mm": r1(MM * shapes[0.040][0]), "rule_for_the_accurate_shape_mm": RULE_MM},
        "other_grasps_and_places": {"what": "best clearance of the move with the hand model in use (geometry only)", "usual_grasps_and_goal_mm": low(st, tgt), "more_grasps_and_places_mm": more, "more_means": "more angles and heights, and goals shifted within tolerance", "if_this_object_were_not_there_mm": away, "rule_mm": 0.0},
        "finger_opening": {"what": "best clearance of the move, accurate hand shape, by opening per finger; 40 is fully open", "best_clearance_mm": {f"{MM * w:.0f} mm": r1(MM * v[0]) for w, v in shapes.items()}, "rule_mm": RULE_MM}}
    return page, probes, {"estimate": src}


# ------------------------------------------------------------------ the one-object scenes
def most(v):
    """The best clearance over all grasps, whether or not an earlier one already passes."""
    low = max(x[0] for x in v)
    return None if low == -math.inf else r1(MM * low)


def single():
    import p2b_r2 as A
    import p2b_scenes as S
    S._p.update({"sim": S._Sim(), "hand": S.Boxes()})
    out = {}
    with A.amended():
        jobs = {j["key"]: j for j in A.B.jobs()}
        for key in T.SINGLE:
            s = jobs[key]["scenes"][0]["scene"]
            rows = [r for r in A.B.rows_of(jobs[key]["job"]) if r["record"] == "trial" and r["world"] == "scene"]
            poses = {o: tuple(p) for o, p in rows[0]["start_poses"].items()}
            margin = min(json.loads(x)["least_joint_margin_rad"] for x in (T.R2 / "starts.jsonl").read_text().splitlines() if json.loads(x)["configuration"] == f"{s['seed']}|scene")
            start = S.start_pose(s)

            def seen(rep, C, wide=False, w=None):
                """(the grasp it takes, estimates, clearance of every grasp, ...) of the cube's move as the planner of that repeat saw it."""
                told = S.Told(s, rep, lambda: poses)
                m = S.model(S._p["sim"], s, told, wide)
                st = m.observe()
                with C(m, S._p["hand"]) as Y, Y.from_here(start):
                    if w is not None:
                        Y.opening = lambda i: w
                    cid = m.option(0, st, m.goal[0])
                    sol = Y.solids(0, st)
                    return cid, st, [Y.clear(0, st[0], m.goal[0], c, sol) for c in m.cands[0]], told, m
            cid, st, v, told, m = seen(1, S.Strict)
            names = {o: f"object {k + 1}" for k, o in enumerate(told.objs)} | {S.HOLDER: "holder"}
            goal = m.goal[0]

            def low(x):
                q = min((a[0], n, a[1]) for n, a in x[1].items()) if isinstance(x[1], dict) else (x[0], "none", None)
                return q
            cs = [{"grasp": k + 1, "clearance_mm": r1(MM * low(x)[0]), "where": PHASE.get(low(x)[1]), "nearest": names.get(low(x)[2], "holder" if low(x)[2] else None)} for k, x in enumerate(v)]
            sur = [{"name": "holder", "what": "a heavy fixed block (over 24 kg) with a round pocket, in which object 1 stands", "pocket_radius_mm": r1(MM * told.pocket), "height_mm": r1(2 * MM * told.half_h[S.HOLDER]), "centre_mm": [r1(MM * q) for q in st[1][:2]]}] if S.HOLDER in told.objs else \
                [{"name": names[o], "what": "a movable object without a goal; it may be grasped and put aside, not pushed", "shape": KINDS.get(o.removesuffix("_b"), "cube"), "half_width_mm": r1(MM * told.geometry[o]["half"][0]), "position_mm": [r1(MM * q) for q in st[k][:2]], "turned_deg": r1(DEG * st[k][2])} for k, o in enumerate(told.objs) if k]
            page = {"task": "1 object on a counter has a goal place (within 20 mm and 15 degrees).",
                    "objects": [{"name": "object 1", "shape": "cube", "half_width_mm": r1(MM * told.geometry[S.TARGET]["half"][0]), "position_mm": [r1(MM * q) for q in st[0][:2]], "turned_deg": r1(DEG * st[0][2]), "goal_mm": [r1(MM * q) for q in goal[:2]], "goal_turned_deg": r1(DEG * goal[2]), "at_goal": False}],
                    "surroundings": sur, "moves_left": 4, "hand_model_in_use": "accurate shape", "clearance_rule": f"a grasp is refused if any clearance on its whole path is below {RULE_MM:.0f} mm",
                    "what_happened": "The planner refused to move object 1 to its goal with its usual grasps." if cid is None else "Nothing has been tried yet. The planner allows the move of object 1 with its usual grasps.", "grasps_tried": cs}
            fresh = []
            for n in (2, 3):
                _, st2, v2, _, _ = seen(n, S.Strict)
                fresh.append({"look": n - 1, "largest_shift_mm": spread(st, st2)[0], "largest_turn_deg": spread(st, st2)[1], "best_clearance_of_the_move_mm": most(v2)})
            away = {}
            for o in told.objs[1:] if S.HOLDER not in told.objs else ():
                X2 = type("Without", (S.Strict,), {"solids": lambda Y, i, st, o=o: [x for x in S.Strict.solids(Y, i, st) if x[0] != o]})
                away[names[o]] = most(seen(1, X2)[2])
            op = {}
            for w in OPENINGS_M:
                if w >= told.geometry[S.TARGET]["half"][0] + SIDE_M - 1e-9:
                    op[f"{MM * w:.0f} mm"] = most(seen(1, S.Narrow if w < 0.040 else S.Strict, w=w)[2])
            probes = {"fresh_looks": fresh,
                      "arm_posture": {"what": "joint margin of the present posture; every path begins there, the paths themselves were not measured", "worst_rad": round(margin, 3), "best_rad": round(margin, 3), "paths_that_share_one_margin": None, "paths": None, "rule_rad": T.PLANNER_MARGIN},
                      "hand_shape": {"what": "best clearance of the move under each hand model, hand fully open", "coarse_rectangle_mm": None, "rule_for_the_rectangle_mm": None, "accurate_shape_mm": max(c["clearance_mm"] for c in cs), "rule_for_the_accurate_shape_mm": RULE_MM},
                      "other_grasps_and_places": {"what": "best clearance of the move with the hand model in use (geometry only)", "usual_grasps_and_goal_mm": most(v), "more_grasps_and_places_mm": most(seen(1, S.Strict, wide=True)[2]), "more_means": "more angles and heights", "if_this_object_were_not_there_mm": away or "the holder cannot be moved", "rule_mm": RULE_MM},
                      "finger_opening": {"what": "best clearance of the move, accurate hand shape, by opening per finger; 40 is fully open", "best_clearance_mm": op, "rule_mm": RULE_MM}}
            out[key] = page, probes, {"estimate": "repeat 1 of the recorded run"}
    return out


# ------------------------------------------------------------------ no leaks
WORDS = r"ice_cube|cookie|slim|holder_\d|blocks_|roomy|distinct|similar|twin|crowded|cycle|swap|level [123]|needless|needed|seed|attempt|K_HX|\bC1\b|\bHF\b|\bPA\b|\bRT\b|contract|recovered|succeeded|completed|narrow|retreat"


def leaks(x):
    t = json.dumps(x)
    return sorted({m[0] for m in re.finditer(WORDS, t, re.I)} | set(re.findall(r"\b[5-7]\d{5}\b", t)))


def main():
    out = {"schema": "att4.p3.pages.v2", "cases": {}, "check": {}}
    for c, (page, probes, src) in {**{c: tabletop(c) for c in (*T.TABLETOP, *T.CHECK)}, **single()}.items():
        if bad := leaks([page, probes]):
            raise ValueError(f"{c}: {bad}")
        out["check" if c in T.CHECK else "cases"][c] = {"page": page, "measurements": probes, "designer_note": src}
    (HERE / "p3_pages.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


if __name__ == "__main__":
    for c, x in main()["cases"].items():
        print(c, len(json.dumps(x["page"])), len(json.dumps(x["measurements"])))
        for k, v in x["measurements"].items():
            print("    ", k, json.dumps(v)[:420])
