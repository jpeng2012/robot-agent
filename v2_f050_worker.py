#!/usr/bin/env python3
"""V2-F050 simulator side: pre-grasp pose uncertainty. (V1 has unrelated files named f050*; this milestone is
v2_f050_*.)

  python v2_f050_worker.py margins <out.jsonl>      kinematic replay for the offline attribution (see below)
  python v2_f050_worker.py compose <out.jsonl> <tasks.json> <first> <n> conds=a,b level=L3 [expert]
                                                    three-object episodes with the frozen joint_s1000, one per condition

`margins` completes the offline attribution of F049's refused moves (v2_f050_study.py offline) with the one check
that the recorded rows cannot decide: the joint margin of a grasp-then-place chain. It loads the scene model, resets
it to the task (the arm at its start posture, as when the plan was made) and solves the planner's inverse kinematics
for the RECONSTRUCTED true scene. No skill is executed, no policy is called and no episode is run. The arm's posture
at the moment of the recorded refusal is not in the rows; the planner's own convention (start posture) is used.

`compose`: F047's nominal plan, F049's observation-only executor and F049's propagation of the pre-grasp estimate
through the grasp, in every condition.
The conditions differ only in where the PRE-GRASP object poses come from:
  propagate       F048's observer: one synthetic observation of every object per move (true pose plus the level's
                  noise). F049's clean baseline. A refused move ends the episode.
  oracle          the true poses (the observer at L0). Diagnostic ceiling only.
  reobs_scene     every observation (before the plan and before each move) is followed by a camera measurement of
                  every object. A refused move ends the episode, as in the baseline.
  reobs_targeted  the plan is made on the synthetic observation; the object about to be grasped is measured by the
                  cameras before its move is checked; when the plan or a move is refused, every object is measured,
                  the check repeated and, if it still fails, the rest of the task planned again (once per episode).
  replan_control  propagate, with the same response to a refusal but WITHOUT the cameras: a fresh synthetic
                  observation, the check repeated, one replan. A control for the replan; it is not a perception
                  improvement (a second independent draw around the truth).
The camera measurement (`table_estimate`): depth images of the robot's three cameras, a PRIVILEGED object mask
(v2_f049_worker.CamSim.object_points), the KNOWN footprint fitted to the object's top face at its KNOWN height. It
gives position, and yaw for a box up to its symmetry; a cylinder's yaw is not observable and stays the synthetic
observation's. Where the object shows too few points the synthetic observation is kept. Taking it moves nothing and
costs no step. It is a measurement pathway, not a demonstrated visual estimator.
Ground truth is read by the sensor proxy, the oracle condition, the safety monitor and the outcome records. A refusal's
record holds the move check repeated on the true scene: computed after the episode has ended on the refusal."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import v2_f049_worker as H  # noqa: E402

G, K, M = H.G, H.K, H.G.M
S37 = G.S37


def margins(out):
    import v2_f050_study as S
    refs = S.refusals()
    tasks = {t["id"]: t for t in json.loads((S.F049 / "tasks" / "compose.json").read_text())}
    sim = G.EstSim(list(H.OBJECTS))
    with open(out, "w") as f:
        for tid in sorted({r["id"] for r in refs}):
            t = tasks[tid]
            r0, _ = M.reset3(sim, t)
            m = G.UModel(sim, t, G.Observer(sim, t, "L0"))
            start = m.truth()
            drift = max(float(np.hypot(start[j][0] - t["start"][j][0], start[j][1] - t["start"][j][1])) for j in range(m.n))
            for r in (x for x in refs if x["id"] == tid):
                rows = [x for x in S._rows(r["level"]) if x["id"] == tid]
                e = rows[0]["conditions"][r["condition"]]
                lm = S.model(t)
                truth, ideal, _ = S.scenes(lm, t, e, r["after_moves"], r["level"])
                est = S.estimate(lm, t, truth, r["level"], r["after_moves"])
                tgt, i = e["plans"][0]["steps"][r["after_moves"]]["target"], r["object"]
                rec = {k: r[k] for k in ("id", "level", "condition", "after_moves", "object")}
                rec.update({"reset_valid": bool(r0["valid"]), "start_pose_drift_m": drift, "rest_z_difference_m": max(abs(a - b) for a, b in zip(m.rest_z, lm.rest_z))})
                for name, st in (("truth", truth), ("estimate", est)):
                    passing = S.check(lm, i, st, tgt)["clearance_passes"]
                    mar = {c["id"]: m.margin(i, st[i], tgt, c) for c in m.cands[i] if c["id"] in passing}
                    rec[name] = {"clearance_passes": passing, "joint_margin_rad": mar, "feasible_candidates": [k for k, v in mar.items() if v >= S37.CHAIN_MARGIN_RAD], "option": m.option(i, st, tgt)}
                f.write(json.dumps(rec, default=float) + "\n")
                f.flush()
                print(tid, r["level"], r["condition"], "truth", rec["truth"]["option"], {k: round(v, 3) for k, v in rec["truth"]["joint_margin_rad"].items()}, "estimate", rec["estimate"]["option"], "drift mm", round(1000 * drift, 2), flush=True)



# ------------------------------------------------------------------------------------------------------- composition
CONDS = ["propagate", "oracle", "reobs_scene", "reobs_targeted", "replan_control"]
DEPLOYABLE = ["propagate", "reobs_scene", "reobs_targeted", "replan_control"]
CAMERA_CONDS = ["reobs_scene", "reobs_targeted"]
SPLITS = {"development": (470000, 470999), "heldout": (472000, 479999)}
OFFICIAL_HORIZON, MAX_MOVES, PRED_STEPS_PER_MOVE, MAX_REPLANS = H.OFFICIAL_HORIZON, G.MAX_MOVES, G.PRED_STEPS_PER_MOVE, 1
Z_ABOVE_M, Z_BELOW_M, TOP_PCT = 0.006, 0.020, 98.0                      # points kept around the known top height; the top face is the band under their 98th percentile (stray silhouette pixels lie above it)
_yaw, _wrap = H._yaw, H._wrap


def table_estimate(sim, m, j):
    """Camera measurement (x, y, yaw or None) of object j resting on the counter, or None with too few points. F049's
    `on_table_estimate` took the band under the highest point and lost about half the objects on development scenes
    to stray silhouette pixels; here the points are gated to the object's known top height first."""
    o = m.objs[j]
    P = sim.object_points(o)
    top_z = m.rest_z[j] + sim.half[o][2]
    P = P[(P[:, 2] <= top_z + Z_ABOVE_M) & (P[:, 2] >= top_z - Z_BELOW_M)]
    if len(P) < H.MIN_POINTS:
        return None
    hi = float(np.percentile(P[:, 2], TOP_PCT))
    top = P[(P[:, 2] >= hi - H.F40.TOP_BAND_M) & (P[:, 2] <= hi + 0.001)]
    if len(top) < H.MIN_POINTS:
        return None
    c, yaw = H.F40.fit_top(top[:, :2], M.SHAPE[o], sim.half[o])
    p = m.obs.period[j]
    return float(c[0]), float(c[1]), None if p is None or yaw is None else float(H.F40.nearest_branch(yaw, m.obs.goal_yaw[j], p))


def camera_update(sim, m, st, which):
    """`st` with the entries `which` replaced by the camera measurement where there is one. The scene is read only
    through `table_estimate` (depth points); an unobserved yaw keeps the value it had."""
    st, used = list(st), []
    for j in which:
        e = table_estimate(sim, m, j)
        if e is not None:
            st[j] = (e[0], e[1], st[j][2] if e[2] is None else e[2], 0)
            used.append(j)
    return tuple(st), used


def _errors(m, st):
    """Harness record: estimate minus truth per object (m, m, rad)."""
    return [[float(a[0] - b[0]), float(a[1] - b[1]), _wrap(a[2] - b[2])] for a, b in zip(st, m.truth())]


def run(sim, t, cond, level, ctl_a, ctl_b, switch=None):
    """One three-object episode (see the module docstring). Online decisions read `st` only."""
    r0, _ = M.reset3(sim, t)
    rec = {"valid": bool(r0["valid"]), "condition": cond, "level": level, "reset_hash": r0["state_hash"], "moves": [], "plans": [], "steps": 0, "complete": False, "refusals": [], "camera": [], "replans": 0, "observer_level": "L0" if cond == "oracle" else level}
    if not rec["valid"]:
        return rec
    m = G.UModel(sim, t, G.Observer(sim, t, rec["observer_level"]))

    def look(st, which, why):
        st2, used = camera_update(sim, m, st, list(which))
        rec["camera"].append({"after_moves": len(rec["moves"]), "why": why, "asked": list(which), "measured": used, "error_before": [_errors(m, st)[j] for j in which], "error_after": [_errors(m, st2)[j] for j in which]})
        return st2

    def observe():
        st = m.observe()
        return look(st, range(m.n), "every observation") if cond == "reobs_scene" else st

    def again(st):
        """The response to a refusal: a second look (cameras, or a fresh synthetic observation in the control)."""
        return look(st, range(m.n), "refused") if cond == "reobs_targeted" else m.observe()

    def replan(st):
        left = min(MAX_MOVES, (OFFICIAL_HORIZON - rec["steps"]) // PRED_STEPS_PER_MOVE)
        rec["replans"] += 1
        p = G.make_plan(m, "nominal", st, max_moves=left) if left >= 1 else {"action": "ABSTAIN", "steps": None, "reason": "no move left in the horizon"}
        rec["plans"].append(p)
        return list(p["steps"] or []) if p["action"] == "SELECT" else None
    responds = cond in ("reobs_targeted", "replan_control")
    st = observe()
    plan = G.make_plan(m, "nominal", st)
    rec["plans"].append(plan)
    queue = list(plan["steps"] or []) if plan["action"] == "SELECT" else None
    if queue is None and responds:
        st = again(st)
        queue = replan(st)
    if queue is None:
        rec["end"] = "abstain"
        rec["harness_plan_on_truth"] = G.make_plan(m, "nominal", m.truth())["action"]     # the truth is read after the decision, for the record only
    fresh = True                                                         # `st` is the scene the queue's first step was planned on
    while queue and "end" not in rec:
        s = queue.pop(0)
        if not fresh:
            st = observe()
        i, tgt = s["object"], s["target"]
        if cond == "reobs_targeted":
            st, fresh = look(st, [i], "before the grasp"), False
        cid = s["candidate"] if fresh else m.option(i, st, tgt)
        fresh = False
        if cid is None and responds and rec["replans"] < MAX_REPLANS:
            st = again(st)
            cid = m.option(i, st, tgt)
            if cid is None:
                queue = replan(st)
                if queue is not None:
                    fresh = True
                    continue
                queue = []
        if cid is None:
            rec["end"] = "next move not feasible in the observed scene"
            checks, truth = m.diagnose(i, st, tgt), m.truth()            # the truth is read here, after the decision, for the record only
            rec["refusals"].append({"after_moves": len(rec["moves"]), "object": i, "checks": checks, "estimate_error": _errors(m, st), "harness_move_check_on_truth": m.option(i, truth, tgt),
                                    "harness_checks_on_truth": m.diagnose(i, truth, tgt), "harness_object_at_goal": bool(m.satisfied(i, truth))})
            break
        mv = H.move(sim, m, i, st[i], tgt, cid, ctl_a, ctl_b, switch, mode="propagate", level=level)
        mv["buffer"] = s["buffer"]
        rec["moves"].append(mv)
        rec["steps"] += mv["steps"]
        if mv["stop"]:
            rec["end"] = "monitor stop"
        elif not mv["grasped"]:
            rec["end"] = "no grasp"
    truth = m.truth()
    rec["goals_met"] = [m.satisfied(i, truth) for i in range(m.n)]
    if "end" not in rec:
        rec["end"] = "complete" if all(rec["goals_met"]) else "plan executed, goals not met"
    rec["complete"] = bool(rec["end"] == "complete")
    rec["within_official_horizon"] = bool(rec["complete"] and rec["steps"] <= OFFICIAL_HORIZON)
    return rec


def compose(out, tasks, first, n, conds, level="L0", expert=False):
    tasks, done = json.loads(Path(tasks).read_text())[first:first + n], H.X35._append(out, "id")
    sim = H.CamSim(list(H.OBJECTS))
    ctl_a, ctl_b, switch, pol = H._controllers(out, expert)
    with open(out, "a") as f:
        for t in tasks:
            if t["id"] in done:
                continue
            rec, h0 = {"id": t["id"], "seed": t["seed"], "kind": t["kind"], "level": level, "conditions": {}}, None
            for cond in conds:
                ctl_a.seed = t["seed"] * 100
                if hasattr(ctl_a, "cnt"):
                    ctl_a.cnt["n"] = 0
                e = run(sim, t, cond, level, ctl_a, ctl_b, switch)
                h0 = h0 or e["reset_hash"]
                e["reset_identical"] = bool(e["reset_hash"] == h0)
                rec["conditions"][cond] = e
            f.write(json.dumps(rec, default=float) + "\n")
            f.flush()
            print(t["id"], level, {k: (v.get("end"), v.get("steps"), len(v.get("moves", [])), len(v.get("camera", [])), v.get("replans")) for k, v in rec["conditions"].items()}, flush=True)
    if pol is not None:
        pol.close()


if __name__ == "__main__":
    cmd, a = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    kw = dict(x.split("=") for x in a if "=" in x)
    a = [x for x in a if "=" not in x]
    if cmd == "margins":
        margins(a[0])
    elif cmd == "compose":
        compose(a[0], a[1], int(a[2]), int(a[3]), kw["conds"].split(","), level=kw.get("level", "L0"), expert="expert" in a[4:])
    else:
        sys.exit(__doc__)
