#!/usr/bin/env python3
"""V2-F049 simulator side: where placement error comes from under pose uncertainty, and correcting the held object's
pose after the grasp. (V1 has unrelated files named f049*; this milestone is v2_f049_*.)

  python v2_f049_worker.py atomic <out.jsonl> <object> <first> <n> conds=a,b,... [expert]    one pick-and-place per scene and condition
  python v2_f049_worker.py compose <out.jsonl> <tasks.json> <first> <n> conds=a,b level=L2 [expert]   F047's three-object tasks, nominal planner

F048's observer and estimated-state executor, F047's nominal planner and F046's simulator are imported unchanged; the
frozen joint_s1000 executes both skills; nothing is trained.

How the held object's pose (the input of the placement request) is obtained, at the handoff (gripper closed, object
still on the counter):
  f048       F048 as run: a fresh proxy observation of the held object at the level's noise, height included, then F040's grasp constraint
  propagate  the pre-grasp estimate, unchanged (the object is assumed not to have moved while it was grasped)
  oracle     the true pose (diagnostic only; never part of a deployable condition)
  grasp      propagate, corrected by what the grasp itself tells: along the closing axis the object is centred between the
             pads (hand pose, proprioception); a box is squared to the pads, so its yaw is the hand's up to a quarter turn
  reobs      grasp, plus one new measurement: the object's position along the pads from depth images of the robot's three
             cameras (object pixels found by rendering the scene with and without the object: a privileged annotation, as F040's was)
Ground truth is read by the sensor proxy, the oracle condition, the safety monitor and the outcome records."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import v2_f048_worker as G  # noqa: E402

F, M, K, K35, F40, X35 = G.F, G.M, G.K, G.K35, G.F40, G.X35
_yaw = M._yaw
OBJECTS, LEVELS = G.OBJECTS, G.LEVELS
HAND_MODES = ["f048", "propagate", "oracle", "grasp", "reobs"]
SITES = ["pre", "hand_xy", "hand_z", "target"]                          # diagnosis: the one place the level's noise is injected; everything else exact
DEPLOYABLE = ["propagate", "grasp", "reobs", "reobs_verify"]
SPLITS = {"development": (460000, 460999), "heldout": (462000, 469999)}
CAMERAS = ("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand")
CAMERA_HW = (480, 480)
MIN_POINTS = 40                                                         # object points needed for a camera measurement
EXTENT_PCT, GATE_M, Z_SLACK_M = 1.0, 0.035, 0.003                       # percentile taken as the object's end; points further than GATE_M beyond the object's half-length from the hand, or outside its height, are dropped
FULL_EXTENT_TOL_M = 0.004                                               # the visible extent along the pads counts as the whole object if it is within this of the known length
VERIFY_XY_M, VERIFY_YAW = K35.REGION_RADIUS_M, K35.PLACE_YAW_TOL_RAD    # a released object observed further than this from its destination is taken as misplaced
MAX_CORRECTIONS = 1
OFFICIAL_HORIZON, PRED_STEPS_PER_MOVE = G.OFFICIAL_HORIZON, G.PRED_STEPS_PER_MOVE


def _wrap(a):
    return float((a + np.pi) % (2 * np.pi) - np.pi)


# ----------------------------------------------------------------------------------------------------------- camera
class CamSim(G.EstSim):
    """F048's simulator with a depth renderer for the robot's own cameras."""
    _cam = None

    def reset(self, scene):
        if self._cam is not None:                                       # the kitchen rebuilds its model at every reset: release the renderer first (as F045 does for the image renderer)
            try:
                self._cam.close()
            except Exception:
                pass
            self._cam = None
        return super().reset(scene)

    def object_points(self, o):
        """Points on object o, in the skill frame, from the depth images of the robot's cameras. The object's pixels
        are those whose depth changes when the object is left out of the rendering (its geoms moved to a hidden group
        for a second depth image): a privileged annotation, as F040's segmentation was - nothing is segmented from
        the image. (MuJoCo's own segmentation rendering fails on this scene with an index error.)"""
        import mujoco
        m, d = self.env.sim.model._model, self.env.sim.data._data
        if self._cam is None:
            self._cam = mujoco.Renderer(m, *CAMERA_HW)
            self._cam.enable_depth_rendering()
        ids = np.nonzero(m.geom_bodyid == self.bids[o])[0]
        r, pts, groups = self._cam, [], m.geom_group[ids].copy()
        for cam in CAMERAS:
            r.update_scene(d, camera=cam)
            dep = r.render().copy()
            m.geom_group[ids] = 5                                       # group 5 is not drawn
            try:
                r.update_scene(d, camera=cam)
                without = r.render().copy()
            finally:
                m.geom_group[ids] = groups
            v, u = np.nonzero(dep < without - 0.001)
            cid = m.camera(cam).id
            f = 0.5 * CAMERA_HW[0] / np.tan(np.radians(m.cam_fovy[cid]) / 2)
            z = dep[v, u]
            pc = np.stack([(u - (CAMERA_HW[1] - 1) / 2) / f * z, -(v - (CAMERA_HW[0] - 1) / 2) / f * z, -z], 1)
            pts.append(pc @ d.cam_xmat[cid].reshape(3, 3).T + d.cam_xpos[cid])
        P = np.concatenate(pts)
        o0 = self._to_skill(np.zeros(3))
        A = np.stack([self._to_skill(e) - o0 for e in np.eye(3)], 1)
        return P @ A.T + o0


def along_pads(points, hand_xy, v, half_len, prior):
    """The object centre's coordinate along the pad direction v (relative to the hand), from its visible points and its
    known length along v (ends: the 1st and 99th percentile). If the points span the whole length the centre is their
    mid-range. If one end is hidden, the object must still cover the visible points, which confines its centre to an
    interval; `prior` is moved into that interval and otherwise kept. None with too few points."""
    if len(points) < MIN_POINTS:
        return None, {"points": int(len(points))}
    s = (points[:, :2] - np.asarray(hand_xy)[:2]) @ v
    lo, hi = (float(x) for x in np.percentile(s, [EXTENT_PCT, 100 - EXTENT_PCT]))     # silhouette pixels carry mixed depths: the extreme points are not used
    full = (hi - lo) >= 2 * half_len - FULL_EXTENT_TOL_M
    c = (lo + hi) / 2 if full else float(np.clip(prior, hi - half_len, lo + half_len))
    return float(c), {"points": int(len(points)), "extent_m": hi - lo, "full_extent": bool(full)}


def on_table_estimate(sim, m, i):
    """Camera estimate of object i resting on the counter: F040's top-face fit of the known footprint to the points
    within 4 mm of the highest one. The yaw of a square is returned on the branch nearest the object's goal yaw."""
    o = m.objs[i]
    P = sim.object_points(o)
    if len(P) < MIN_POINTS:
        return None
    top = P[P[:, 2] >= P[:, 2].max() - F40.TOP_BAND_M]
    if len(top) < MIN_POINTS:
        return None
    c, yaw = F40.fit_top(top[:, :2], M.SHAPE[o], sim.half[o])
    p = m.obs.period[i]
    return (float(c[0]), float(c[1]), m.obs.goal_yaw[i] if p is None or yaw is None else F40.nearest_branch(yaw, m.obs.goal_yaw[i], p))


# ----------------------------------------------------------------------------------------------- held-object estimate
def held_pose(sim, m, i, c, est, mode, level, noise=None):
    """(position, yaw) of held object i for the placement request, and a record. `est`: the pre-grasp estimate the
    grasp request was built from. See the module docstring for the modes; `noise_xy` / `noise_z` are the diagnosis
    sites (true pose plus `noise`)."""
    o = m.objs[i]
    p, R = sim.eef()
    cw = R @ sim.close_hand
    u = np.array([cw[0], cw[1]]) / max(np.hypot(cw[0], cw[1]), 1e-12)
    v = np.array([-u[1], u[0]])
    rec = {"mode": mode}
    if mode == "oracle":
        tp, tR = sim.true_pose(o)
        pos, yaw = tp.copy(), _yaw(tR)
    elif mode in ("noise_xy", "noise_z"):
        tp, tR = sim.true_pose(o)
        pos, yaw = tp + np.asarray(noise[:3]), _yaw(tR) + float(noise[3])
    elif mode == "f048":
        pos, yaw = m.obs.in_hand(i, p, cw, est[2])
    else:
        pos, yaw = np.array([est[0], est[1], m.rest_z[i]]), float(est[2])
        if mode in ("grasp", "reobs"):
            pos[:2] += u * float((p[:2] - pos[:2]) @ u)                 # centred between the pads along the closing axis
            if m.obs.period[i] is not None:                             # a box is squared to the pads: its closing-axis angle in the object frame is the candidate's
                yaw = F40.nearest_branch(float(np.arctan2(u[1], u[0]) - c["axis"]), yaw, m.obs.period[i])
        if mode == "reobs":
            half = sim.half[o]
            half_len = float(max(half[0], half[1])) if m.obs.period[i] is None else float(half[0])
            P = sim.object_points(o)
            rel = P[:, :2] - p[:2]
            keep = (np.abs(rel @ v) <= half_len + GATE_M) & (np.abs(rel @ u) <= half_len + GATE_M) & (P[:, 2] >= M.Wk.TRAIN_TABLE_Z + Z_SLACK_M) & (P[:, 2] <= M.Wk.TRAIN_TABLE_Z + 2 * half[2] + Z_SLACK_M)
            s, info = along_pads(P[keep], p, v, half_len, float((pos[:2] - p[:2]) @ v))
            info["points_rendered"] = int(len(P))
            rec["camera"] = info
            if s is not None:
                pos[:2] += v * (s - float((pos[:2] - p[:2]) @ v))
    return np.asarray(pos, float), float(yaw), rec, (u, v)


def move(sim, m, i, est, tgt, cid, ctl_a, ctl_b, switch=None, mode="propagate", level="L0", noise=None, intended=None):
    """One pick-and-place of object i believed at `est` to the commanded `tgt`; the held-object pose by `mode`.
    The record's errors are measured on the true scene (harness), against `intended` (the target the task wanted)."""
    o, intended = m.objs[i], tgt if intended is None else intended
    sim.activate(o)
    sim.set_destination({"xy": [float(tgt[0]), float(tgt[1])], "yaw": float(tgt[2] - est[2]), "radius_m": K35.REGION_RADIUS_M}, float(tgt[2]))
    c = next(c for c in sim.cands(expanded=True) if c["id"] == cid)
    t0 = sim.true_pose(o)
    with sim.believing(o, [est[0], est[1], m.rest_z[i]], K.rz(est[2])):
        sim.begin_cand(c)
    sim.cube0 = t0[0]                                                   # harness: the monitor's 'object disturbed before the grasp' reference
    a, _ = sim.run_grasp(ctl_a(sim, i))
    rec = {"object": i, "name": o, "candidate": cid, "skill_a": {k: a[k] for k in ("steps", "stop", "stable_grasp", "pos_err_m")}, "steps": a["steps"], "complete": False, "grasped": bool(a["stable_grasp"]),
           "pre_grasp_error": [float(est[0] - t0[0][0]), float(est[1] - t0[0][1]), _wrap(est[2] - _yaw(t0[1]))]}
    if a["stable_grasp"]:
        if switch is not None:
            switch()
        pos, yaw, hrec, (u, v) = held_pose(sim, m, i, c, est, mode, level, noise)
        tp, tR = sim.true_pose(o)
        e = pos - tp
        rec["held"] = {**hrec, "error_along_closing_m": float(e[:2] @ u), "error_along_pads_m": float(e[:2] @ v), "error_z_m": float(e[2]), "error_yaw_rad": _wrap(yaw - _yaw(tR)),
                       "object_moved_in_grasp_m": float(np.linalg.norm(tp[:2] - t0[0][:2]))}
        with sim.believing(o, pos, K.rz(yaw)):
            sim.begin_place()
        b, _ = sim.run_place(ctl_b(sim, i))
        rec["skill_b"] = {x: b[x] for x in ("success", "reason", "stop", "steps", "final_xy_err_m", "final_yaw_err_rad", "upright")}
        rec["steps"] += b["steps"] + K35.STABLE_HOLD_STEPS
        fp, fR = sim.true_pose(o)
        rec["achieved_minus_intended"] = [float(fp[0] - intended[0]), float(fp[1] - intended[1]), _wrap(_yaw(fR) - intended[2])]
        rec["xy_err_m"] = float(np.hypot(*rec["achieved_minus_intended"][:2]))
        rec["complete"] = bool(b["success"] and rec["xy_err_m"] <= K35.REGION_RADIUS_M and abs(rec["achieved_minus_intended"][2]) <= K35.PLACE_YAW_TOL_RAD)
    rec["stop"] = a["stop"] or (rec.get("skill_b") or {}).get("stop")
    return rec


# ----------------------------------------------------------------------------------------------------- single moves
def _unit(seed, idx):
    return F40.unit_noise(int(seed) * 10, 1, idx)


def atomic(out, obj, first, n, conds, expert=False):
    """One object on the counter (F046's scene for the seed), one pick-and-place per condition from the same reset.
    Conditions: `exact`; `<site>:<level>` (diagnosis, the level's noise at that one site); `<mode>:<level>` (the
    pre-grasp estimate at the level's noise, the held-object pose by that mode)."""
    sim, done = CamSim([obj]), X35._append(out)
    ctl_a, ctl_b, switch, pol = _controllers(out, expert)
    with open(out, "a") as f:
        for seed in range(first, first + n):
            if seed in done:
                continue
            scene = M.scene_for(seed, obj)
            rec = {"seed": seed, "object": obj, "valid": False, "conds": {}}
            if scene["destination"] is not None:
                t = {"seed": seed, "objects": [obj], "yaw": [scene["cube_yaw"]], "dest": [scene["destination"]], "kind": "single"}
                for cond in conds:
                    site, level = (cond.split(":") + ["L0"])[:2]
                    r0 = sim.reset_task(scene)
                    if not r0["valid"]:
                        break
                    rec["valid"] = True
                    ctl_a.seed = seed * 100
                    sx, syaw = LEVELS[level]
                    m = G.UModel(sim, t, G.Observer(sim, t, level if site not in SITES[1:] and site != "exact" else "L0"))
                    st = m.observe()
                    goal, tgt, mode, noise = m.goal[0], m.goal[0], "oracle", None
                    if site in HAND_MODES:
                        mode = site
                    elif site == "hand_xy":
                        w = _unit(seed, 500)
                        mode, noise = "noise_xy", [sx * w[0], sx * w[1], 0.0, syaw * w[3]]
                    elif site == "hand_z":
                        mode, noise = "noise_z", [0.0, 0.0, F40.Z_SIGMA_FACTOR * sx * _unit(seed, 500)[2], 0.0]
                    elif site == "target":
                        w = _unit(seed, 600)
                        tgt = (goal[0] + sx * w[0], goal[1] + sx * w[1], goal[2] + syaw * w[3])
                    cid = m.option(0, st, tgt)
                    if cid is None:
                        rec["conds"][cond] = {"abstain": True, "complete": False}
                        continue
                    rec["conds"][cond] = move(sim, m, 0, st[0], tgt, cid, ctl_a, ctl_b, switch, mode=mode, level=level, noise=noise, intended=goal)
            f.write(json.dumps(rec, default=float) + "\n")
            f.flush()
            print(seed, obj, rec["valid"], {k: (v.get("complete"), None if v.get("xy_err_m") is None else round(1000 * v["xy_err_m"], 1), (v.get("skill_b") or {}).get("reason") or v.get("stop"),
                                                None if "held" not in v else [round(1000 * v["held"][x], 1) for x in ("error_along_closing_m", "error_along_pads_m")]) for k, v in rec["conds"].items()}, flush=True)
    if pol is not None:
        pol.close()


def _controllers(out, expert):
    if expert:
        a = lambda s, i: F.E3[0](s, i)                                  # noqa: E731
        a.seed = 0
        return a, F.E3[1], None, None
    import v2_f039_worker as W39
    pol = W39._client("joint_s1000", out)
    cnt = {"n": 0}

    def ctl_a(s, i):
        cnt["n"] += 1
        pol.start(ctl_a.seed + cnt["n"], "reach_to_grasp")
        return pol
    ctl_a.seed, ctl_a.cnt = 0, cnt
    return ctl_a, (lambda s, i: pol), (lambda: pol.switch("transport_and_place")), pol


# ------------------------------------------------------------------------------------------------------ composition
def option_any(m, i, st, tgt):
    """F047's move check without the minimum carry distance (a correction puts an object back a few centimetres)."""
    src, D = st[i], K.rz(tgt[2] - st[i][2])
    for c in m.cands[i]:
        _, gR = m._hand(i, src, c)
        u = (gR @ m.sim.close_hand)[:2]
        u = u / np.linalg.norm(u)
        u2 = (D @ np.array([u[0], u[1], 0.0]))[:2]
        if m.clear(i, src, u, st) and m.clear(i, tgt, u2, st) and m.margin(i, src, tgt, c) >= G.S37.CHAIN_MARGIN_RAD:
            return c["id"]
    return None


def run(sim, t, cond, level, ctl_a, ctl_b, switch=None):
    """One three-object episode, F047's nominal plan. `f048`: F048's executor, unchanged (it ends an episode when the
    harness scores a placement as failed). Every other condition is controlled by observations only: after a move the
    scene is observed, the next move verified on it, and the plan continued; a placement is never scored online by
    the harness. Grasp detection is the skill's own stable-grasp signal (contact at both pads).
    reobs_verify adds: after a placement at a GOAL, the camera estimate of the released object is compared with the
    destination; if it is off by more than the success tolerance, the horizon still allows one more move than the plan
    needs, and the corrective move passes the move check, the object is picked up from the camera estimate and placed
    again (once per episode)."""
    if cond == "f048":
        return {**G.run(sim, t, "nominal", level, ctl_a, ctl_b, switch), "condition": cond}
    mode = "reobs" if cond == "reobs_verify" else cond
    r0, _ = M.reset3(sim, t)
    rec = {"valid": bool(r0["valid"]), "condition": cond, "level": level, "reset_hash": r0["state_hash"], "moves": [], "plans": [], "steps": 0, "complete": False, "corrections": [], "verifications": [], "refusals": []}
    if not rec["valid"]:
        return rec
    m = G.UModel(sim, t, G.Observer(sim, t, level))
    st = m.observe()
    plan = G.make_plan(m, "nominal", st)
    rec["plans"].append(plan)
    queue = list(plan["steps"] or [])
    if plan["action"] != "SELECT":
        rec["end"] = "abstain"
    while queue and "end" not in rec:
        s = queue.pop(0)
        if rec["moves"]:
            st = m.observe()
        i, tgt = s["object"], s["target"]
        cid = m.option(i, st, tgt) if rec["moves"] else s["candidate"]
        if cid is None:
            rec["end"] = "next move not feasible in the observed scene"
            rec["refusals"].append({"after_moves": len(rec["moves"]), "object": i, "checks": m.diagnose(i, st, tgt)})
            break
        mv = move(sim, m, i, st[i], tgt, cid, ctl_a, ctl_b, switch, mode=mode, level=level)
        mv["buffer"] = s["buffer"]
        rec["moves"].append(mv)
        rec["steps"] += mv["steps"]
        if mv["stop"]:
            rec["end"] = "monitor stop"
        elif not mv["grasped"]:
            rec["end"] = "no grasp"
        elif cond == "reobs_verify" and not s["buffer"]:
            est = on_table_estimate(sim, m, i)
            tp, tR = sim.true_pose(m.objs[i])
            v = {"after_moves": len(rec["moves"]), "object": i, "observed": est is not None, "truly_placed": bool(mv["complete"])}
            if est is not None:
                off = float(np.hypot(est[0] - tgt[0], est[1] - tgt[1]))
                yaw_off = 0.0 if m.obs.period[i] is None else abs(_wrap(est[2] - tgt[2]))
                v.update({"observed_xy_off_m": off, "observed_yaw_off_rad": yaw_off, "camera_xy_error_m": float(np.hypot(est[0] - tp[0], est[1] - tp[1])), "judged_misplaced": bool(off > VERIFY_XY_M or yaw_off > VERIFY_YAW)})
                if v["judged_misplaced"] and len(rec["corrections"]) < MAX_CORRECTIONS:
                    budget = rec["steps"] + PRED_STEPS_PER_MOVE * (len(queue) + 1) <= OFFICIAL_HORIZON
                    st2 = tuple((est[0], est[1], est[2], 0) if j == i else x for j, x in enumerate(m.observe()))
                    cid2 = option_any(m, i, st2, tgt) if budget else None
                    v.update({"budget_allows": bool(budget), "corrective_move_feasible": cid2 is not None})
                    if cid2 is not None:
                        mv2 = move(sim, m, i, st2[i], tgt, cid2, ctl_a, ctl_b, switch, mode=mode, level=level)
                        mv2.update({"buffer": False, "correction": True})
                        rec["moves"].append(mv2)
                        rec["steps"] += mv2["steps"]
                        rec["corrections"].append({"object": i, "placed_before": bool(mv["complete"]), "placed_after": bool(mv2["complete"]), "stop": mv2["stop"]})
                        if mv2["stop"]:
                            rec["end"] = "monitor stop"
                        elif not mv2["grasped"]:
                            rec["end"] = "no grasp"
            rec["verifications"].append(v)
    truth = m.truth()
    rec["goals_met"] = [m.satisfied(i, truth) for i in range(m.n)]
    if "end" not in rec:
        rec["end"] = "complete" if all(rec["goals_met"]) else "plan executed, goals not met"
    rec["complete"] = bool(rec["end"] == "complete")
    rec["within_official_horizon"] = bool(rec["complete"] and rec["steps"] <= OFFICIAL_HORIZON)
    return rec


def compose(out, tasks, first, n, conds, level="L0", expert=False):
    tasks, done = json.loads(Path(tasks).read_text())[first:first + n], X35._append(out, "id")
    sim = CamSim(list(OBJECTS))
    ctl_a, ctl_b, switch, pol = _controllers(out, expert)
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
            print(t["id"], level, {k: (v.get("end"), v.get("steps"), len(v.get("moves", [])), v.get("corrections") or None) for k, v in rec["conditions"].items()}, flush=True)
    if pol is not None:
        pol.close()


if __name__ == "__main__":
    cmd, a = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    kw = dict(x.split("=") for x in a if "=" in x)
    a = [x for x in a if "=" not in x]
    if cmd == "atomic":
        atomic(a[0], a[1], int(a[2]), int(a[3]), kw["conds"].split(","), expert="expert" in a[4:])
    elif cmd == "compose":
        compose(a[0], a[1], int(a[2]), int(a[3]), kw["conds"].split(","), level=kw.get("level", "L0"), expert="expert" in a[4:])
    else:
        sys.exit(__doc__)
