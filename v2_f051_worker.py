#!/usr/bin/env python3
"""V2-F051 simulator side: object states from the robot's depth cameras without simulator annotations. (V1 has
unrelated files named f051*; this milestone is v2_f051_*.)

  python v2_f051_worker.py shadow  <out.jsonl> <tasks.json> <first> <n>                 perception only: scripted experts on true poses, the visual estimator looking on
  python v2_f051_worker.py compose <out.jsonl> <tasks.json> <first> <n> conds=a,b [level=L3] [expert]
                                                                                       three-object episodes with the frozen joint_s1000, one per condition

Conditions:
  propagate, reobs_scene           F050's, unchanged (v2_f050_worker.run). Both observe through F048's synthetic proxy
                                   at `level`; reobs_scene adds F050's camera measurement with a PRIVILEGED object
                                   mask and KNOWN object sizes: the diagnostic reference here.
  oracle                           F050's oracle (true poses and true geometry control the episode: a diagnostic
                                   ceiling), with the two visual estimators looking on at every observation (`shadow`
                                   with the frozen policy instead of the scripted experts).
  visual                           every object state comes from `VisualObserver`: depth images of the robot's three
                                   cameras, v2_f051_vision. No proxy, no mask, no object size from the simulator. The
                                   planner's footprints, grasp candidates and resting heights are built from the sizes
                                   estimated at the first look. An estimate is used whatever its quality; an object
                                   without a cluster keeps its previous estimate.
  visual_checked                   visual, with the quality checks deciding: accepted, a re-observation request, or
                                   abstention (see VisualObserver.look).
What the visual conditions are given besides the images: camera calibration and the camera poses (forward kinematics),
the counter height, the work area, the hand position, and the task (object names with a coarse class and size rank
per name, the destinations with their absolute yaw goals and commanded rotations).
A cylinder's yaw cannot be observed. The visual conditions carry it by dead reckoning: the yaw goal minus the task's
commanded rotation at the start, the commanded yaw after every placement (F051's offline diagnosis: under F050 the
synthetic proxy's yaw noise on this unobservable quantity was the main cause of scored cylinder failures).
Ground truth is read, in the visual conditions, only by the safety monitor and the outcome and error records written
after each decision (`harness_*`, `error_*`, `truth` fields); `shadow` is controlled by true poses by design."""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import v2_f050_worker as F50  # noqa: E402
import v2_f051_vision as V  # noqa: E402

H, G, K, M = F50.H, F50.G, F50.K, F50.M
B, R41, K35 = M.B, G.R41, G.K35
_yaw, _wrap = H._yaw, H._wrap
CONDS = ["propagate", "oracle", "reobs_scene", "visual", "visual_checked"]
VISUAL = ["visual", "visual_checked"]
NONPRIVILEGED = VISUAL
SPLITS = {"development": (480000, 480999), "heldout": (482000, 489999)}
OFFICIAL_HORIZON, MAX_MOVES, PRED_STEPS_PER_MOVE = F50.OFFICIAL_HORIZON, F50.MAX_MOVES, F50.PRED_STEPS_PER_MOVE
TABLE_Z = M.Wk.TRAIN_TABLE_Z                                            # the counter's height in the skill frame: calibration
AREA_MARGIN_M = 0.08
AREA = [[M.BOX[0][0] - AREA_MARGIN_M, M.BOX[0][1] + AREA_MARGIN_M], [M.BOX[1][0] - AREA_MARGIN_M, M.BOX[1][1] + AREA_MARGIN_M]]     # the task's work area and a margin
META = {"cookie_dough": ("round", 0), "ice_cube_m": ("box", 0), "ice_cube_l": ("box", 1)}     # from the object NAMES: class, and size rank within the class
MATCH_MAX_M = 0.05                                                      # a cluster further than this from where an object is expected is not taken for it
# quality checks (visual_checked)
MIN_QUALITY_POINTS = 60
SIZE_TOL_M, HEIGHT_TOL_M = 0.004, 0.004                                 # footprint and height against the first look's
STILL_TOL_M = 0.008                                                     # an object the robot has not moved since its last accepted estimate should be where it was
SELF_DEPTH_M, SELF_DILATE_PX = 0.003, 2                                 # a pixel shows the robot when the robot-alone depth is not behind the scene depth by more than this; the silhouette is widened by this many pixels


class VisSim(H.CamSim):
    """F049's simulator with (a) plain depth images of the robot's cameras and (b) an estimated geometry: when
    `geometry` is set, the footprint radius, the grasp candidates and the resting height that request construction and
    the planner read are the ESTIMATED ones. `half` (the simulator's sizes) is left for the harness and for F050's
    privileged reference condition."""
    geometry = None

    def views(self):
        """What the cameras give: per camera, depth points in the skill frame with their pixels. No object mask.
        Pixels that show the robot itself are left out (self-filter): they are found by rendering the ROBOT'S OWN
        MODEL alone at its measured joint positions, which needs the robot description and proprioception only."""
        import mujoco
        from scipy import ndimage
        m, d = self.env.sim.model._model, self.env.sim.data._data
        if self._cam is None:
            self._cam = mujoco.Renderer(m, *H.CAMERA_HW)
            self._cam.enable_depth_rendering()
        robot = np.array([m.body(m.geom_bodyid[g]).name.startswith(("robot0", "gripper0", "mobilebase0")) for g in range(m.ngeom)])
        o0 = self._to_skill(np.zeros(3))
        A = np.stack([self._to_skill(e) - o0 for e in np.eye(3)], 1)
        out, groups = [], m.geom_group.copy()
        for cam in H.CAMERAS:
            self._cam.update_scene(d, camera=cam)
            dep = self._cam.render().copy()
            m.geom_group[~robot] = 5                                    # group 5 is not drawn: the robot alone
            try:
                self._cam.update_scene(d, camera=cam)
                own = self._cam.render().copy()
            finally:
                m.geom_group[:] = groups
            mask = ndimage.binary_dilation(own <= dep + SELF_DEPTH_M, iterations=SELF_DILATE_PX)
            cid = m.camera(cam).id
            P, px, pw = V.backproject(dep, m.cam_fovy[cid], self._to_skill(d.cam_xpos[cid]), A @ d.cam_xmat[cid].reshape(3, 3), drop=mask)
            out.append((P, px, pw, dep.shape))
        return out

    def key(self, o=None):
        o = o or self.obj
        return "f051:" + o if self.geometry is not None else super().key(o)

    def radius(self, o):
        if self.geometry is None:
            return super().radius(o)
        h = self.geometry[o]["half"]
        return float(max(h[0], h[1]) if M.SHAPE[o] == "cylinder" else np.hypot(h[0], h[1]))

    def set_geometry(self, geometry):
        """Install (or with None remove) the estimated geometry; the candidate generator's table gets the estimated sizes."""
        self.geometry = geometry
        for o, g in (geometry or {}).items():
            h = g["half"]
            B.OBJECTS["f051:" + o] = ({"shape": "cylinder", "radius": float(max(h[0], h[1])), "half_h": float(h[2]), "split": "f051"} if M.SHAPE[o] == "cylinder" else {"shape": "box", "half": [float(x) for x in h], "split": "f051"})

    def begin_place(self):
        if self.geometry is None:
            return super().begin_place()
        true = self.rest_z                                              # the harness's resting height (outcome record); the request is built with the estimated one
        self.rest_z = float(self.geometry[self.obj]["rest_z"])
        try:
            return super().begin_place()
        finally:
            self.rest_z = true


class VisualObserver:
    """Object states from depth images (v2_f051_vision). The first look identifies the objects by shape and size and
    fixes their geometry; later looks re-identify the same way and compare with where each object is expected (its last
    estimate, or the commanded target of the move just made).
    look() returns (state or None, record). Unchecked, a cluster's estimate is used whatever it looks like and an object
    without a cluster keeps the estimate it had. `checked`, per object:
      accepted       a cluster with enough points, the first look's footprint and height, and - if the robot has not
                     moved the object since its last accepted estimate - still where it was
      re-observation otherwise, once per look: a new set of images, the objects looked for at their expected positions,
                     and a cluster too large to be one object divided among them (`split`). No camera is moved: what is
                     new is the use of where the objects are expected. Accepted if the checks then pass.
      held           still not accepted, but the robot has not moved the object since its last accepted estimate, which stands
      predicted      still not accepted and the robot has carried the object since: only the commanded target is known.
                     If the next move must grasp this object (`need`) the look abstains: (None, record).
    The first look has nothing to fall back on: without exactly the task's objects in view it abstains."""

    def __init__(self, sim, t, checked=False):
        self.sim, self.t, self.checked, self.objs, self.n = sim, t, checked, t["objects"], len(t["objects"])
        self.meta = [META[o] for o in self.objs]
        self.goal_yaw = [float(t["yaw"][i] + t["dest"][i]["yaw"]) for i in range(self.n)]     # the task's absolute yaw goals (as F048's observer takes them)
        self.yaw = [self.goal_yaw[i] - float(t["dest"][i]["yaw"]) for i in range(self.n)]     # dead-reckoned yaw: used for a round object only
        self.sigma, self.geometry, self.period, self.rest_z = (0.0, 0.0), None, None, None
        self.est, self.moved, self.looks = [None] * self.n, [False] * self.n, []

    def note_move(self, i, tgt):
        """The robot has just carried object i to the commanded target: that is where it is expected now."""
        self.est[i], self.moved[i] = (float(tgt[0]), float(tgt[1]), float(tgt[2])), True
        self.yaw[i] = float(tgt[2])

    def _state(self, i, d):
        x, y, yaw, hx, hy, hz = V.pose(d, self.meta[i][0])
        if yaw is None or self.period is None or self.period[i] is None:
            yaw = self.yaw[i]
        else:
            yaw = V.nearest_branch(yaw, self.goal_yaw[i] if self.est[i] is None else self.est[i][2], self.period[i])
        return (x, y, float(yaw)), (hx, hy, hz)

    def _first(self, dets, rec):
        ident = V.identify(dets, self.meta)
        rec["identified"] = ident is not None
        if ident is None:
            return False
        geo, period = {}, []
        for i, o in enumerate(self.objs):
            _, (hx, hy, hz) = self._state(i, dets[ident[i]])
            geo[o] = {"half": [hx, hy, hz], "rest_z": TABLE_Z + hz}
            order = R41.symmetry_order(M.SHAPE[o], [hx, hy, hz])
            period.append(2 * np.pi / order if order else None)
        self.geometry, self.period, self.rest_z = geo, period, [geo[o]["rest_z"] for o in self.objs]
        for i in range(self.n):
            self.est[i] = self._state(i, dets[ident[i]])[0]
        rec["objects"] = [{"status": "accepted", "cluster": dets[ident[i]]} for i in range(self.n)]
        return True

    def _quality(self, i, d):
        """Why a cluster is not accepted as object i (empty: accepted)."""
        why = []
        g = self.geometry[self.objs[i]]["half"]
        _, (hx, hy, hz) = self._state(i, d)
        if d["points"] < MIN_QUALITY_POINTS:
            why.append("few points")
        if abs(hx - g[0]) > SIZE_TOL_M or abs(hy - g[1]) > SIZE_TOL_M:
            why.append("footprint")
        if abs(2 * hz - 2 * g[2]) > HEIGHT_TOL_M:
            why.append("height")
        (x, y, _), _ = self._state(i, d)
        if not self.moved[i] and np.hypot(x - self.est[i][0], y - self.est[i][1]) > STILL_TOL_M:
            why.append("moved without being moved")
        return why

    def look(self, need=()):
        t0 = time.time()
        rec = {"index": len(self.looks), "first": self.geometry is None}
        dets, scene = V.detect(self.sim.views(), TABLE_Z, AREA)
        rec["clusters"] = len(dets)
        if self.geometry is None:
            ok = self._first(dets, rec)                                 # nothing is known yet to look again with: no objects of the task's list, no estimate
            rec.update({"abstain": not ok, "seconds": time.time() - t0})
            self.looks.append(rec)
            return (tuple(self.est) if ok else None), rec
        ident = V.identify(dets, self.meta)
        rec["identified"] = ident is not None
        pred = [e[:2] for e in self.est]
        if ident is None or any(np.hypot(dets[k]["rect_centre"][0] - pred[i][0], dets[k]["rect_centre"][1] - pred[i][1]) > MATCH_MAX_M for i, k in ident.items()):
            ident, rec["by_position"] = V.match(dets, pred, MATCH_MAX_M), True     # the clusters do not read as the task's object list, or not where the objects are expected: take them by position
        objs, new, abstain, again = [], list(self.est), False, None
        for i in range(self.n):
            k = ident.get(i)
            o = {"status": "missing" if k is None else "accepted", "cluster": None if k is None else dets[k]}
            if k is not None:
                o["why"] = self._quality(i, dets[k])
                if self.checked and o["why"]:
                    o["status"] = "request"
            if self.checked and o["status"] != "accepted":
                o["first_status"] = o["status"]
                if again is None:                                       # one re-observation per look: new images, the objects looked for where they are expected
                    d2, s2 = V.detect(self.sim.views(), TABLE_Z, AREA)
                    again = (d2, V.match(d2, pred, MATCH_MAX_M), V.split(s2, pred, range(self.n), MATCH_MAX_M))
                d2, m2, parts = again
                c2 = d2[m2[i]] if i in m2 else parts.get(i)
                if c2 is not None and not self._quality(i, c2):
                    o.update({"status": "accepted", "cluster": c2, "reobserved": True})
                elif not self.moved[i]:
                    o["status"] = "held"                                # not moved by the robot since it was last accepted: that estimate stands
                else:
                    o["status"] = "predicted"                           # carried by the robot since: only the commanded target is known, which is not an observation
                    abstain = abstain or i in need
            if o["status"] == "accepted" or (not self.checked and o["cluster"] is not None):
                new[i] = self._state(i, o["cluster"])[0]
            objs.append(o)
        rec.update({"objects": objs, "abstain": bool(abstain), "seconds": time.time() - t0})
        self.looks.append(rec)
        if abstain:
            return None, rec
        for i in range(self.n):
            if new[i] is not self.est[i]:
                self.est[i], self.moved[i] = new[i], False
        return tuple(self.est), rec


def _errors(sim, vo, rec):
    """Harness: every object's estimate against the truth, added to a look's record after the look."""
    out = []
    for i, o in enumerate(vo.objs):
        p, R = sim.true_pose(o)
        e, h = vo.est[i], sim.half[o]
        row = {"object": o, "status": (rec.get("objects") or [{}] * vo.n)[i].get("status"), "estimated": e is not None}
        if e is not None:
            per = vo.period[i] if vo.period else None
            dy = _wrap(e[2] - _yaw(R))
            row.update({"xy_m": float(np.hypot(e[0] - p[0], e[1] - p[1])), "dx_m": float(e[0] - p[0]), "dy_m": float(e[1] - p[1]),
                        "yaw_rad_modulo_symmetry": None if per is None else float(abs((dy + per / 2) % per - per / 2)), "yaw_rad_dead_reckoned": float(abs(dy)) if per is None else None})
        if vo.geometry is not None:
            g = vo.geometry[o]["half"]
            row.update({"half_error_m": [float(max(g[0], g[1]) - max(h[0], h[1])), float(min(g[0], g[1]) - min(h[0], h[1])), float(g[2] - h[2])], "rest_z_error_m": float(vo.geometry[o]["rest_z"] - p[2])})
        out.append(row)
    rec["error"] = out
    rec["hand_above_counter_m"] = float(sim.eef()[0][2] - TABLE_Z)
    return rec


def run_visual(sim, t, cond, ctl_a, ctl_b, switch=None, shadow=False):
    """One three-object episode controlled by the visual estimator (cond visual / visual_checked), or - `shadow` - by
    true poses with the estimator (checked) looking on at every observation. F050's executor otherwise: nominal plan,
    the move checked on a fresh observation, propagation of the pre-grasp estimate through the grasp, a refusal ends
    the episode."""
    sim.set_geometry(None)
    r0, _ = M.reset3(sim, t)
    rec = {"valid": bool(r0["valid"]), "condition": "shadow" if shadow else cond, "level": "none", "reset_hash": r0["state_hash"], "moves": [], "plans": [], "steps": 0, "complete": False, "refusals": [], "looks": [], "replans": 0}
    if not rec["valid"]:
        return rec
    vo = VisualObserver(sim, t, checked=shadow or cond == "visual_checked")
    vu = VisualObserver(sim, t, checked=False) if shadow else None      # shadow: the unchecked estimator looks at the same scenes (paired, for the outlier comparison)
    if shadow:
        rec["looks_unchecked"] = []

    def look(need=()):
        st, lr = vo.look(need)
        rec["looks"].append(_errors(sim, vo, lr))                      # the truth is read here, after the look, for the record only
        if vu is not None:
            rec["looks_unchecked"].append(_errors(sim, vu, vu.look(need)[1]))
        return None if st is None else tuple((x, y, yaw, 0) for x, y, yaw in st)
    st = look()
    if shadow:
        m = G.UModel(sim, t, G.Observer(sim, t, "L0"))
        ctl = lambda: m.observe()                                       # noqa: E731
    else:
        if st is None:
            rec["end"] = "perception abstain"
        else:
            sim.set_geometry(vo.geometry)
            m = G.UModel(sim, t, vo)
        ctl = None
    if "end" not in rec:
        st_c = ctl() if shadow else st
        plan = G.make_plan(m, "nominal", st_c)
        rec["plans"].append(plan)
        queue = list(plan["steps"] or []) if plan["action"] == "SELECT" else None
        if queue is None:
            rec["end"] = "abstain"
            rec["harness_plan_on_truth"] = None if shadow else _plan_on_truth(sim, t)
        fresh = True
        while queue and "end" not in rec:
            s = queue.pop(0)
            i, tgt = s["object"], s["target"]
            if not fresh:
                st = look(need=(i,))
                if shadow:
                    st_c = ctl()
                elif st is None:
                    rec["end"] = "perception abstain"
                    break
                else:
                    st_c = st
            cid = s["candidate"] if fresh else m.option(i, st_c, tgt)
            fresh = False
            if cid is None:
                rec["end"] = "next move not feasible in the observed scene"
                rec["refusals"].append({"after_moves": len(rec["moves"]), "object": i, "checks": m.diagnose(i, st_c, tgt), **({} if shadow else _refusal_on_truth(sim, t, i, tgt))})
                break
            mv = H.move(sim, m, i, st_c[i], tgt, cid, ctl_a, ctl_b, switch, mode="propagate", level="L0")
            mv["buffer"] = s["buffer"]
            rec["moves"].append(mv)
            rec["steps"] += mv["steps"]
            vo.note_move(i, tgt)
            if vu is not None:
                vu.note_move(i, tgt)
            if mv["stop"]:
                rec["end"] = "monitor stop"
            elif not mv["grasped"]:
                rec["end"] = "no grasp"
    sim.set_geometry(None)
    hm = G.UModel(sim, t, G.Observer(sim, t, "L0"))                     # harness: the outcome is scored on the true scene with the simulator's geometry
    truth = hm.truth()
    rec["goals_met"] = [hm.satisfied(i, truth) for i in range(hm.n)]
    if "end" not in rec:
        rec["end"] = "complete" if all(rec["goals_met"]) else "plan executed, goals not met"
    rec["complete"] = bool(rec["end"] == "complete")
    rec["within_official_horizon"] = bool(rec["complete"] and rec["steps"] <= OFFICIAL_HORIZON)
    rec["geometry"] = vo.geometry
    return rec


def _privileged_model(sim, t):
    geo = sim.geometry
    sim.set_geometry(None)
    return G.UModel(sim, t, G.Observer(sim, t, "L0")), geo


def _plan_on_truth(sim, t):
    """Harness, after an abstention: would the nominal planner have a plan on the true scene with the true geometry?"""
    hm, geo = _privileged_model(sim, t)
    try:
        return G.make_plan(hm, "nominal", hm.truth())["action"]
    finally:
        sim.set_geometry(geo)


def _refusal_on_truth(sim, t, i, tgt):
    """Harness, after a refusal: the same move check on the true scene with the true geometry."""
    hm, geo = _privileged_model(sim, t)
    try:
        truth = hm.truth()
        return {"harness_move_check_on_truth": hm.option(i, truth, tgt), "harness_checks_on_truth": hm.diagnose(i, truth, tgt)}
    finally:
        sim.set_geometry(geo)


def run(sim, t, cond, level, ctl_a, ctl_b, switch=None):
    if cond in VISUAL:
        return run_visual(sim, t, cond, ctl_a, ctl_b, switch)
    if cond == "oracle":                                                # F050's oracle condition (true poses, diagnostic ceiling) with both visual estimators looking on
        return {**run_visual(sim, t, cond, ctl_a, ctl_b, switch, shadow=True), "condition": "oracle"}
    sim.set_geometry(None)
    return F50.run(sim, t, cond, level, ctl_a, ctl_b, switch)


def compose(out, tasks, first, n, conds, level="L3", expert=False):
    tasks, done = json.loads(Path(tasks).read_text())[first:first + n], H.X35._append(out, "id")
    sim = VisSim(list(H.OBJECTS))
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
            print(t["id"], level, {k: (v.get("end"), v.get("steps"), len(v.get("moves", []))) for k, v in rec["conditions"].items()}, flush=True)
    if pol is not None:
        pol.close()


def shadow(out, tasks, first, n):
    """Perception only. No policy: the scripted experts carry out the nominal plan on TRUE poses, and at every
    observation the visual estimator (checked) looks at the scene; its output controls nothing."""
    tasks, done = json.loads(Path(tasks).read_text())[first:first + n], H.X35._append(out, "id")
    sim = VisSim(list(H.OBJECTS))
    ctl_a, ctl_b, switch, _ = H._controllers(out, True)
    with open(out, "a") as f:
        for t in tasks:
            if t["id"] in done:
                continue
            e = run_visual(sim, t, "visual_checked", ctl_a, ctl_b, switch, shadow=True)
            f.write(json.dumps({"id": t["id"], "seed": t["seed"], "kind": t["kind"], "shadow": e}, default=float) + "\n")
            f.flush()
            print(t["id"], e.get("end"), len(e.get("moves", [])), [[None if "xy_m" not in o else round(1000 * o["xy_m"], 1) for o in lk["error"]] for lk in e.get("looks", [])],
                  [[o.get("status") for o in lk.get("objects", [])] for lk in e.get("looks", [])], flush=True)


if __name__ == "__main__":
    cmd, a = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    kw = dict(x.split("=") for x in a if "=" in x)
    a = [x for x in a if "=" not in x]
    if cmd == "shadow":
        shadow(a[0], a[1], int(a[2]), int(a[3]))
    elif cmd == "compose":
        compose(a[0], a[1], int(a[2]), int(a[3]), kw["conds"].split(","), level=kw.get("level", "L3"), expert="expert" in a[4:])
    else:
        sys.exit(__doc__)
