"""ATT4-P1 D03 posture analysis (CPU, archived records and forward/inverse kinematics only; nothing is stepped).

The joint angles at a refusal S were never archived. They are RECONSTRUCTED: the arm's start pose and the overview look
(if any), then every executed move's request waypoints (the same waypoints the planner uses), then the hand 40 mm or more
above the last release pose, with the controller's null-space pull. The reconstruction is tested against numbers it does
not use: the archived margin of every grasp candidate at every one of the 36 refusals.

  python p1_posture.py          print and write p1_posture.json"""
import glob
import json
import math
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
import p1_kin as Q  # noqa: E402
from p1_kin import K, S37, TABLE_Z  # noqa: E402

STAGE = Q.ROOT / "docs/scale001/m10/ddce/att3/p1b/core_evidence/run2_complete/stage/roundfinal"
PANELS = Q.ROOT / "docs/scale001/m10/ddce/att3/p1b/p1b_panels.json"
TASKS = Q.ROOT / "docs/v2_f060/results.tar.gz"                          # the tracked copy of traces/v2/f060/episodes.json
HALF_H = {"cookie_dough": .0239, "ice_cube_m": .0174, "ice_cube_l": .0193, "ice_cube_s": .0144, "sugar_cube": .0141}      # rest height of the body above the table
PLAN_MARGIN, STOP_MARGIN = S37.CHAIN_MARGIN_RAD, K.MONITOR["joint_margin_rad"]
SIGNATURE_M = 1e-6


def overview_xy():
    import v2_f053_worker as W53
    return np.array([*W53.OVERVIEW_XY, TABLE_Z + W53.OVERVIEW_HEIGHT_M])


def rows():
    out = {}
    for f in sorted(glob.glob(str(STAGE / "w*_P1A.jsonl"))):
        for line in open(f):
            r = json.loads(line)
            if (r.get("branches") or {}).get("refusal"):
                out[r["key"]] = r
    return out


def tasks():
    with tarfile.open(TASKS) as z:
        return {e["task"]["id"]: e["task"] for e in json.loads(z.extractfile("f060/episodes.json").read())}


def reconstruct(A, t, row, lift=0.045):
    """Joints at S. Uses the task's start pose and the archived plan targets, candidates and views; no margin."""
    st = t["arm_start"]
    pose = (np.array(st["pos"]), K.rz(st["yaw"]) @ K.rotvec_to_mat([st["tilt"][0], st["tilt"][1], 0.0]) @ Q.R_DOWN)
    q, ep = A.settle(pose, A.q_ref), row["episode"]
    views = {v["after_moves"]: v for v in ep["views"]}
    if 0 in views and views[0]["reached"]:
        pose = (overview_xy(), pose[1])
        q = A.settle(pose, q)
    pos = {i: (*t["start"][i], t["yaw"][i]) for i in range(len(t["objects"]))}
    for n, mv in enumerate(ep["moves"]):
        i, h = mv["object"], HALF_H[mv["name"]]
        tgt = next((s["target"] for p in ep["plans"] for s in (p.get("steps") or []) if s["object"] == i and s["candidate"] == mv["candidate"]), None) \
            or next(s["target"] for p in ep["plans"] for s in (p.get("steps") or []) if s["object"] == i)
        src = pos[i]
        if ep.get("event") and n >= 1:                                   # an object the scene moved
            for x in ep["event"].get("moved") or []:
                if x["object"] == mv["name"]:
                    src = (*x["to"], src[2])
        hand = Q.hand_pose(src[:2], src[2], h, Q.cand_from_id(mv["candidate"]))
        rel = Q.release_pose(hand, src, tgt, h)
        for wp in S37.grasp_waypoints(hand) + S37.place_waypoints(hand, rel):
            q = np.asarray(A.ik([wp], q)["q_end"])
        pose = (rel[0] + np.array([0, 0, lift]), rel[1])
        q = np.asarray(A.ik([pose], q)["q_end"])
        pos[i] = (tgt[0], tgt[1], tgt[2])
        if n + 1 in views and views[n + 1]["reached"]:
            pose = (overview_xy(), pose[1])
            q = A.settle(pose, q)
    return q, pose


def predicted(A, q, e0, t):
    """Chain margin of every archived candidate of the refused move from the joints q."""
    i = e0["object"]
    name, src, tgt = t["objects"][i], e0["st"][i][:3], e0["target"]
    out = []
    for c in e0["slack"]["candidates"]:
        hand = Q.hand_pose(src[:2], src[2], HALF_H[name], Q.cand_from_id(c["id"]))
        m, j, _ = A.chain_margin(q, hand, Q.release_pose(hand, src, tgt, HALF_H[name]))
        out.append({"id": c["id"], "archived": None if c.get("joint_rad") is None else c["joint_rad"] + PLAN_MARGIN, "predicted": m, "joint": j})
    return out


def signature(cands):
    """The largest group of candidates whose archived margins agree to SIGNATURE_M: only something every chain shares (its start) can do that."""
    v = [c["archived"] for c in cands if c["archived"] is not None and c["archived"] > 0]
    groups = [[x for x in v if abs(x - y) < SIGNATURE_M] for y in v]
    g = max(groups, key=len, default=[])
    return {"n": len(g), "of": len(cands), "margin": g[0]} if len(g) >= 3 else None


RETREAT_CASES = ("similar_cycle_571111@nominal", "distinct_crowded_560204@clean", "twin_cycle_562101@nominal")
HEIGHTS = (0.03, 0.05, 0.075, 0.10, 0.125, 0.15, 0.175, 0.20, 0.23)
MM_PER_STEP = 8.4                                                       # slowest archived speed of the deployed upward law (27 steps for 227 mm; 29 for 282 mm)


def retreat_study(A, t, row):
    """From the reconstructed joints, with joint 7 set to the archived margin: does rising restore the planner's margin,
    at what cost in steps, and does the plan that the relaxed diagnostic found then pass every joint check?"""
    rt = row["branches"]["refusal"]["runtime"]
    e0, (q, _) = rt["e0"], reconstruct(A, t, row)
    sig = signature(predicted(A, q, e0, t))
    qs = q.copy()
    qs[6] = math.copysign(A.jrange[6, 1] - sig["margin"], q[6])         # the archived number replaces the reconstruction's own
    p, R = A.fk(qs)
    out = {"key": row["key"], "archived_start_margin_rad": sig["margin"], "reconstructed_start_margin_rad": float(A.margins(q).min()), "joint": int(np.argmin(A.margins(q))) + 1,
           "q_start_rad": qs.tolist(), "limit_rad": float(A.jrange[6, 1]), "short_of_planner_rad": PLAN_MARGIN - sig["margin"], "above_monitor_stop_rad": sig["margin"] - STOP_MARGIN, "rise": []}
    for h in HEIGHTS:
        w = A.ik([(p + [0, 0, z], R) for z in np.arange(0.01, h + 1e-9, 0.01)] + [(p + [0, 0, h], R)], qs)
        qe = np.asarray(w["q_end"])
        c = predicted(A, qe, e0, t)
        w0 = A.ik([(p + [0, 0, z], R) for z in np.arange(0.01, h + 1e-9, 0.01)] + [(p + [0, 0, h], R)], qs, null=0.0)   # no pull toward the reference posture: the other extreme
        out["rise"].append({"end_margin_without_null_pull_rad": float(A.margins(np.asarray(w0["q_end"])).min()), "lowest_without_null_pull_rad": w0["min_joint_margin_rad"],
                            "rise_m": h, "steps_estimate": math.ceil(1000 * h / MM_PER_STEP), "lowest_margin_on_the_way_rad": w["min_joint_margin_rad"], "end_margin_rad": float(A.margins(qe).min()),
                            "candidates_passing_joint_check": sum(x["predicted"] >= PLAN_MARGIN for x in c), "of": len(c)})
    ok = next((x for x in out["rise"] if x["end_margin_rad"] >= 0.100), None)
    left = lambda n: int(min(4, (750 - e0["steps_spent"] - n) // 180))                                                                # noqa: E731  (the deployed rule)
    out["budget"] = {"steps_spent": e0["steps_spent"], "moves_left_now": left(0), "retreat_steps": None if ok is None else ok["steps_estimate"],
                     "moves_left_after_retreat": None if ok is None else left(ok["steps_estimate"]), "moves_left_after_a_40_step_overview": left(40),
                     "most_steps_that_keep_the_moves": 750 - e0["steps_spent"] - 180 * left(0)}
    plan = (((rt.get("p_relax") or {}).get("plan") or {}).get("steps")) or []
    if ok and plan:                                                     # start margin before each move of the relaxed diagnostic's plan
        q, pos, seq = np.asarray(A.ik([(p + [0, 0, ok["rise_m"]], R)], qs)["q_end"]), {i: tuple(s[:3]) for i, s in enumerate(e0["st"])}, []
        for s in plan:
            i, h = s["object"], HALF_H[t["objects"][s["object"]]]
            hand = Q.hand_pose(pos[i][:2], pos[i][2], h, Q.cand_from_id(s["candidate"]))
            rel = Q.release_pose(hand, pos[i], s["target"], h)
            cm, j, m0 = A.chain_margin(q, hand, rel)
            seq.append({"object": t["objects"][i], "target": s["target"], "start_margin_rad": m0, "chain_margin_rad": cm, "joint": j})
            for wp in S37.grasp_waypoints(hand) + S37.place_waypoints(hand, rel) + [(rel[0] + np.array([0, 0, .045]), rel[1])]:
                q = np.asarray(A.ik([wp], q)["q_end"])
            pos[i] = tuple(s["target"])
        out["relaxed_plan_after_retreat"] = seq
    return out


def main():
    A, T, out = Q.Arm(), tasks(), []
    lab = {e["key"]: e["case"] for p in json.loads(PANELS.read_text())["panels"].values() for e in p}
    for key, r in rows().items():
        t, e0 = T[key.split("@")[0]], r["branches"]["refusal"]["runtime"]["e0"]
        try:
            q, pose = reconstruct(A, t, r)
        except StopIteration:
            out.append({"case": lab.get(key), "key": key, "why": "a move without an archived target"})
            continue
        c, mar = predicted(A, q, e0, t), A.margins(q)
        out.append({"case": lab.get(key), "key": key, "q_reconstructed": q.tolist(), "hand": pose[0].tolist(), "start_margin_reconstructed": float(mar.min()), "start_joint": int(np.argmin(mar)) + 1,
                    "margins": mar.tolist(), "signature": signature(c), "candidates": c, "moves": len(r["episode"]["moves"])})
    out.sort(key=lambda x: x["case"] or "")
    return out


if __name__ == "__main__":
    res = main()
    A, T, Rw = Q.Arm(), tasks(), rows()
    ret = [retreat_study(A, T[k.split("@")[0]], Rw[k]) for k in RETREAT_CASES]
    (HERE / "p1_posture.json").write_text(json.dumps({"reconstruction": res, "retreat": ret}, indent=1) + "\n")
    for x in res:
        if "why" in x:
            print(x["case"], x["key"], x["why"]); continue
        e = [abs(c["predicted"] - c["archived"]) for c in x["candidates"] if c["archived"] is not None and c["archived"] > -.5]
        s = x["signature"]
        print(x["case"], x["key"], "moves", x["moves"], "| start margin rec %.4f joint %d" % (x["start_margin_reconstructed"], x["start_joint"]), "| shared", s and (s["n"], s["of"], round(s["margin"], 4)), "| cand err med %.4f max %.4f n %d" % (np.median(e) if e else -1, max(e, default=-1), len(e)))
    for x in ret:
        print({k: v for k, v in x.items() if k not in ("rise", "relaxed_plan_after_retreat")})
        for y in x["rise"] + x.get("relaxed_plan_after_retreat", []):
            print("   ", {k: round(v, 4) if isinstance(v, float) else v for k, v in y.items()})
