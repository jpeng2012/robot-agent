#!/usr/bin/env python3
"""V2-F052 simulator side: visual perception under sensor perturbations, clutter and similar objects. (V1 has
unrelated files named f052*; this milestone is v2_f052_*.)

  python v2_f052_worker.py shadow  <out.jsonl> <tasks.json> <first> <n> observers=a@s,b@s2,... [first_look]
        perception only: scripted experts on true poses; every listed observer looks at every observation
  python v2_f052_worker.py compose <out.jsonl> <tasks.json> <first> <n> conds=a@s,b@s2,... [expert]
        episodes with the frozen joint_s1000, one per condition

An observer or condition is `<estimator>@<setting>`:
  estimator  f051     F051's checked visual observer, UNCHANGED (v2_f051_worker.VisualObserver), given the perturbed camera
             robust   F052's observer (RobustObserver below)
             oracle   (compose only) true poses and true geometry control the episode: diagnostic ceiling
             oracle_refreshed   oracle, with Skill B's object-position input refreshed from the true pose at every step as
                      in training (the counter simulator has left it fixed at the handoff since F045): a separate diagnostic
  setting    a named camera perturbation (v2_f052_vision; the frozen ones are in docs/v2_f052/protocol.json)
A task may carry a `distractor` (a fourth object on the counter that is not part of the task) and its own object list.
An observer is given a `Camera`, never the simulator: perturbed depth frames, the robot mask, the camera poses it is
TOLD (true poses plus the setting's calibration error). Ground truth is read by the perturbation-free renderer inside
Camera (the sensor), the safety monitor and the outcome and error records written after each decision."""
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import v2_f051_worker as W  # noqa: E402
import v2_f052_vision as P  # noqa: E402

V, H, G, K, M, B, R41 = W.V, W.H, W.G, W.K, W.M, W.B, W.R41
_yaw, _wrap = H._yaw, H._wrap
TABLE_Z, AREA, OFFICIAL_HORIZON = W.TABLE_Z, W.AREA, W.OFFICIAL_HORIZON
SPLITS = {"development": (490000, 490999), "heldout": (492000, 499999)}
W.META.setdefault("ice_cube_s", ("box", -1))                           # this process only: the small ice cube ranks below the medium one (from its name), for the similar-objects scenes
OWN_FAR_M = 10.0                                                        # the robot-alone rendering returns a far value where there is no robot


class Sim52(W.VisSim):
    """F051's simulator. `raw()` is the sensor before perturbation: per camera, the true depth image, the depth image of
    the robot's own model alone, and the true camera pose. Rendered once per look (`new_look`)."""
    _raw, look_id, refresh_object_input = None, 0, False

    def new_look(self):
        self._raw, self.look_id = None, self.look_id + 1

    def raw(self):
        if self._raw is not None:
            return self._raw
        import mujoco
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
            m.geom_group[~robot] = 5
            try:
                self._cam.update_scene(d, camera=cam)
                own = self._cam.render().copy()
            finally:
                m.geom_group[:] = groups
            cid = m.camera(cam).id
            out.append({"depth": dep, "own": np.where(own < OWN_FAR_M, own, np.inf), "fovy": float(m.cam_fovy[cid]), "pos": self._to_skill(d.cam_xpos[cid]), "R": A @ d.cam_xmat[cid].reshape(3, 3)})
        self._raw = out
        return out

    def observe(self, images=False):
        if self.refresh_object_input and self.subgoal["skill"] == "place":     # diagnostic only (oracle_refreshed): as v2_f035_worker.SimB.observe does in training
            self.subgoal["obj_pos"] = K.to_base(self.true_pose(self.obj)[0], np.eye(3), self.base_pose())[0]
        return super().observe(images)


def retold(own, fovy, pos, R, pos_told, R_told):
    """The robot's own depth image as a camera at the TOLD pose would render it (the estimator predicts the robot's
    silhouette from the robot model and the camera pose it believes): the true image's points projected again."""
    X, px, _ = V.backproject(np.where(np.isfinite(own), own, np.nan), fovy, pos, R)
    ok = np.isfinite(X).all(1)
    pc = (X[ok] - np.asarray(pos_told)) @ np.asarray(R_told)
    h, w = own.shape
    f = 0.5 * h / np.tan(np.radians(fovy) / 2)
    z = -pc[:, 2]
    u, v = np.round(pc[:, 0] / z * f + (w - 1) / 2).astype(int), np.round(-pc[:, 1] / z * f + (h - 1) / 2).astype(int)
    keep = (z > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    out = np.full(own.shape, np.inf)
    np.minimum.at(out, (v[keep], u[keep]), z[keep])
    return ndimage.minimum_filter(out, 3)                               # closes the pinholes a forward projection leaves


class Camera:
    """What an observer is given: the cameras under one perturbation setting. `capture(k)` returns, per camera, k new
    frames (NaN where there is no return), the depth image of the robot's own model at the pose the estimator is told
    (`own`, inf where the model shows no robot), and that told pose. `views()` is F051's interface (one frame, F051's
    self-filter and back-projection with the told pose)."""

    def __init__(self, sim, name, task_seed):
        self._sim, self.name, self.s, self.seed, self._frame, self._look = sim, name, P.SETTINGS[name], int(task_seed), 0, -1
        self.frames_taken, self._own = 0, None

    def capture(self, k=1):
        raw = self._sim.raw()
        if self._sim.look_id != self._look:
            self._look, self._frame, self._own = self._sim.look_id, 0, None
        if self._own is None:
            self._own = []
            for c, r in enumerate(raw):
                dR, dt = P.calibration_error(self.name, self.s, self.seed, c)
                told = (r["pos"] + dt, r["R"] @ dR)
                self._own.append((told, r["own"] if not (self.s["rot_deg"] or self.s["trans_m"]) else retold(r["own"], r["fovy"], r["pos"], r["R"], *told)))
        out = []
        for c, r in enumerate(raw):
            (pos, R), own = self._own[c]
            out.append({"depth": [P.perturb(r["depth"], self.name, self.s, self.seed, self._look, c, self._frame + f) for f in range(k)], "own": own, "fovy": r["fovy"], "pos": pos, "R": R})
        self._frame += k
        self.frames_taken += k
        return out

    def views(self):
        out = []
        for c in self.capture(1):
            d = c["depth"][0]
            with np.errstate(invalid="ignore"):
                mask = ndimage.binary_dilation(c["own"] <= d + W.SELF_DEPTH_M, iterations=W.SELF_DILATE_PX)     # F051's self-filter
            pts, px, pw = V.backproject(d, c["fovy"], c["pos"], c["R"], drop=mask)
            ok = np.isfinite(pts).all(1)
            out.append((pts[ok], px[ok], pw[ok], d.shape))
        return out


# ------------------------------------------------------------------------------------------------------------- records
def errors(sim, t, vo, rec):
    """Harness: every task object's estimate against the truth, added to a look's record after the look."""
    out = []
    for i, o in enumerate(t["objects"]):
        p, R = sim.true_pose(o)
        e, h = vo.est[i], sim.half[o]
        row = {"object": o, "status": (rec.get("objects") or [{}] * len(t["objects"]))[i].get("status"), "estimated": e is not None}
        if e is not None:
            per = vo.period[i] if vo.period else None
            dy = _wrap(e[2] - _yaw(R))
            row.update({"xy_m": float(np.hypot(e[0] - p[0], e[1] - p[1])), "yaw_rad_modulo_symmetry": None if per is None else float(abs((dy + per / 2) % per - per / 2))})
        if vo.geometry is not None:
            g = vo.geometry[o]["half"]
            row["half_error_m"] = [float(max(g[0], g[1]) - max(h[0], h[1])), float(min(g[0], g[1]) - min(h[0], h[1])), float(g[2] - h[2])]
        out.append(row)
    rec["error"] = out
    return rec


def reset(sim, t):
    """M.reset3, with the task's distractor (if any) set down where the task says."""
    objs = t["objects"]
    if sim.obj != objs[0]:
        sim.activate(objs[0])
    others = {objs[i]: (t["start"][i], t["yaw"][i]) for i in (1, 2)}
    if t.get("distractor"):
        others[t["distractor"]["object"]] = (t["distractor"]["xy"], t["distractor"]["yaw"])
    scene = {"cube_xy": t["start"][0], "cube_yaw": t["yaw"][0], "start": t["arm_start"], "grasp": t["grasp"], "destination": t["dest"][0], "object": objs[0], "reset_seed": t["seed"], "others": others}
    return sim.reset_task(scene)


def make_observer(spec, sim, t):
    est, name = spec.split("@")
    cam = Camera(sim, name, t["seed"])
    if est == "f051":
        return W.VisualObserver(cam, t, checked=True), cam
    if est == "robust":
        import v2_f052_observer as O
        return O.RobustObserver(cam, t), cam
    raise ValueError(spec)


def _sim_for(t, sims):
    key = tuple(t["objects"]) + ((t["distractor"]["object"],) if t.get("distractor") else ())
    if key not in sims:
        sims[key] = Sim52(list(key))
    return sims[key]


# -------------------------------------------------------------------------------------------------------------- episodes
def run(sim, t, cond, ctl_a, ctl_b, switch=None, shadows=(), first_look=False):
    """One episode. cond `oracle@...`: true poses control; otherwise the named observer controls and its estimated
    geometry is used in requests and planning. `shadows`: observers that look on at every observation and control
    nothing. F051's executor otherwise (nominal plan, a move checked on a fresh observation, propagation through the
    grasp, a refusal ends the episode). `first_look`: stop after the first observation (perception only)."""
    est = cond.split("@")[0]
    oracle = est.startswith("oracle")
    sim.set_geometry(None)
    sim.refresh_object_input = est == "oracle_refreshed"
    r0 = reset(sim, t)
    rec = {"valid": bool(r0["valid"]), "condition": cond, "reset_hash": r0["state_hash"], "moves": [], "plans": [], "steps": 0, "complete": False, "refusals": [], "looks": {}, "frames": {}, "seconds": {}}
    if not rec["valid"]:
        return rec
    obs = {s: make_observer(s, sim, t) for s in shadows}
    if not oracle:
        obs[cond] = make_observer(cond, sim, t)
    for s in obs:
        rec["looks"][s] = []

    def look(need=()):
        sim.new_look()
        st = None
        for s, (vo, cam) in obs.items():
            t0 = time.time()
            r, lr = vo.look(need)
            lr["seconds"] = time.time() - t0
            rec["looks"][s].append(errors(sim, t, vo, lr))              # the truth is read here, after the look, for the record only
            if s == cond:
                st = None if r is None else tuple((x, y, yaw, 0) for x, y, yaw in r)
        return st
    st = look()
    m = None
    if oracle:
        m = G.UModel(sim, t, G.Observer(sim, t, "L0"))
        _obstacles(m, sim, t, None)
    elif st is None:
        rec["end"] = "perception abstain"
    else:
        vo = obs[cond][0]
        sim.set_geometry(vo.geometry)
        m = G.UModel(sim, t, vo)
        _obstacles(m, sim, t, vo)
    if first_look and "end" not in rec:
        rec["end"] = "first look only"
    if "end" not in rec:
        st_c = m.observe() if oracle else st
        plan = G.make_plan(m, "nominal", st_c)
        rec["plans"].append(plan)
        queue = list(plan["steps"] or []) if plan["action"] == "SELECT" else None
        if queue is None:
            rec["end"] = "abstain"
            rec["harness_plan_on_truth"] = None if oracle else _on_truth(sim, t, lambda hm: G.make_plan(hm, "nominal", hm.truth())["action"])
        fresh = True
        while queue and "end" not in rec:
            s = queue.pop(0)
            i, tgt = s["object"], s["target"]
            if not fresh:
                st = look(need=(i,))
                if oracle:
                    st_c = m.observe()
                elif st is None:
                    rec["end"] = "perception abstain"
                    break
                else:
                    st_c = st
                    _obstacles(m, sim, t, obs[cond][0])
            cid = s["candidate"] if fresh else m.option(i, st_c, tgt)
            fresh = False
            if cid is None:
                rec["end"] = "next move not feasible in the observed scene"
                rec["refusals"].append({"after_moves": len(rec["moves"]), "object": i, "checks": m.diagnose(i, st_c, tgt),
                                        **({} if oracle else {"harness_move_check_on_truth": _on_truth(sim, t, lambda hm: hm.option(i, hm.truth(), tgt))})})
                break
            mv = H.move(sim, m, i, st_c[i], tgt, cid, ctl_a, ctl_b, switch, mode="propagate", level="L0")
            mv["buffer"] = s["buffer"]
            rec["moves"].append(mv)
            rec["steps"] += mv["steps"]
            for vo, _ in obs.values():
                vo.note_move(i, tgt)
            if mv["stop"]:
                rec["end"] = "monitor stop"
            elif not mv["grasped"]:
                rec["end"] = "no grasp"
    sim.set_geometry(None)
    sim.refresh_object_input = False
    hm = G.UModel(sim, t, G.Observer(sim, t, "L0"))                     # harness: the outcome is scored on the true scene with the simulator's geometry
    truth = hm.truth()
    rec["goals_met"] = [hm.satisfied(i, truth) for i in range(hm.n)]
    if "end" not in rec:
        rec["end"] = "complete" if all(rec["goals_met"]) else "plan executed, goals not met"
    rec["complete"] = bool(rec["end"] == "complete")
    rec["within_official_horizon"] = bool(rec["complete"] and rec["steps"] <= OFFICIAL_HORIZON)
    for s, (vo, cam) in obs.items():
        rec["frames"][s] = cam.frames_taken
    if not oracle:
        rec["geometry"] = obs[cond][0].geometry
    if t.get("distractor"):
        p = sim.true_pose(t["distractor"]["object"])[0]
        rec["harness_distractor_moved_m"] = float(np.hypot(p[0] - t["distractor"]["xy"][0], p[1] - t["distractor"]["xy"][1]))
    return rec


class _Clear:
    """F048's clearance test with static obstacles added (things on the counter that are not task objects)."""

    def __init__(self, m, obstacles):
        self.m, self.obstacles, self._clear, self._body = m, obstacles, m.clear, m.body_clear

    def clear(self, i, centre, u, st):
        if not self._clear(i, centre, u, st):
            return False
        v, c = np.array([-u[1], u[0]]), np.asarray(centre[:2], float)
        for x, y, r in self.obstacles:
            d = np.array([x, y]) - c
            if np.linalg.norm(d) < self.m.rad[i] + r + M.BODY_GAP_M or (abs(d @ u) < M.FINGER_REACH_M + r and abs(d @ v) < M.HAND_HALF_M + r):
                return False
        return True

    def body_clear(self, i, xy, st):
        return self._body(i, xy, st) and all(np.hypot(xy[0] - x, xy[1] - y) >= self.m.rad[i] + r + M.BODY_GAP_M for x, y, r in self.obstacles)


def _obstacles(m, sim, t, vo):
    """Give the planning model the obstacles: from the observer (what it saw that is not a task object), or - oracle -
    the distractor's true pose and size."""
    if vo is None:
        obst = []
        if t.get("distractor"):
            o = t["distractor"]["object"]
            p, h = sim.true_pose(o)[0], sim.half[o]
            obst = [(float(p[0]), float(p[1]), float(np.hypot(h[0], h[1])))]
    else:
        obst = list(getattr(vo, "obstacles", []))
    if not hasattr(m, "_f052"):
        m._f052 = _Clear(m, obst)
        m.clear, m.body_clear = m._f052.clear, m._f052.body_clear
    m._f052.obstacles = obst


def _on_truth(sim, t, f):
    """Harness, after a decision: `f` on a model of the true scene with the true geometry and the true distractor."""
    geo = sim.geometry
    sim.set_geometry(None)
    try:
        hm = G.UModel(sim, t, G.Observer(sim, t, "L0"))
        _obstacles(hm, sim, t, None)
        return f(hm)
    finally:
        sim.set_geometry(geo)


def _brief(e):
    return (e.get("end"), e.get("steps"), len(e.get("moves", [])), {s: [[None if "xy_m" not in o else round(1000 * o["xy_m"], 1) for o in lk["error"]] for lk in ls][:2] for s, ls in e.get("looks", {}).items()})


def shadow(out, tasks, first, n, observers, first_look=False):
    tasks, done, sims = json.loads(Path(tasks).read_text())[first:first + n], H.X35._append(out, "id"), {}
    ctl_a, ctl_b, switch, _ = H._controllers(out, True)
    with open(out, "a") as f:
        for t in tasks:
            if t["id"] in done:
                continue
            e = run(_sim_for(t, sims), t, "oracle@clean", ctl_a, ctl_b, switch, shadows=observers, first_look=first_look)
            f.write(json.dumps({"id": t["id"], "seed": t["seed"], "kind": t["kind"], "shadow": e}, default=float) + "\n")
            f.flush()
            print(t["id"], e.get("end"), len(e.get("moves", [])), flush=True)


def compose(out, tasks, first, n, conds, expert=False, shadows=()):
    tasks, done, sims = json.loads(Path(tasks).read_text())[first:first + n], H.X35._append(out, "id"), {}
    ctl_a, ctl_b, switch, pol = H._controllers(out, expert)
    with open(out, "a") as f:
        for t in tasks:
            if t["id"] in done:
                continue
            rec, h0 = {"id": t["id"], "seed": t["seed"], "kind": t["kind"], "conditions": {}}, None
            for cond in conds:
                ctl_a.seed = t["seed"] * 100
                if hasattr(ctl_a, "cnt"):
                    ctl_a.cnt["n"] = 0
                e = run(_sim_for(t, sims), t, cond, ctl_a, ctl_b, switch, shadows=shadows if cond.startswith("oracle@") else ())
                h0 = h0 or e["reset_hash"]
                e["reset_identical"] = bool(e["reset_hash"] == h0)
                rec["conditions"][cond] = e
            f.write(json.dumps(rec, default=float) + "\n")
            f.flush()
            print(t["id"], {k: (v.get("end"), v.get("steps"), len(v.get("moves", []))) for k, v in rec["conditions"].items()}, flush=True)
    if pol is not None:
        pol.close()


if __name__ == "__main__":
    import v2_f052_study as S                                           # registers the perturbation settings
    cmd, a = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    kw = dict(x.split("=", 1) for x in a if "=" in x)
    a = [x for x in a if "=" not in x]
    if cmd == "shadow":
        shadow(a[0], a[1], int(a[2]), int(a[3]), kw["observers"].split(","), first_look="first_look" in a[4:])
    elif cmd == "compose":
        compose(a[0], a[1], int(a[2]), int(a[3]), kw["conds"].split(","), expert="expert" in a[4:], shadows=kw["shadows"].split(",") if kw.get("shadows") else ())
    else:
        sys.exit(__doc__)
