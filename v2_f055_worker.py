#!/usr/bin/env python3
"""V2-F055 simulator side: object identity under in-region clutter. (V1 has unrelated files named f055*; this
milestone is v2_f055_*.)

  python v2_f055_worker.py shadow  <out.jsonl> <tasks.json> <first> <n> observers=a@s,b@s2,...
        perception only: scripted experts on true poses; every listed observer looks at every observation
  python v2_f055_worker.py compose <out.jsonl> <tasks.json> <first> <n> conds=a@s,b@s2,...
        episodes with the frozen joint_s1000, one per condition

An observer or condition is `<observer>@<level>`:
  observer  f052    F052's robust depth observer, UNCHANGED (v2_f052_observer.RobustObserver)
            rgbd    F055's RGB-D observer: identity at the first look from colour, shape and the task's descriptions
            track   the same with tracks of every object and obstacle at later looks (v2_f055_observer)
            oracle  (compose only) true poses, true geometry and the true extra object: diagnostic ceiling
  level     clean | nominal: F052's depth perturbation of that name, and for colour images the noise, exposure and
            white-balance errors of v2_f055_vision
A task has three task objects and may carry
  distractor  a fourth object standing INSIDE the task's region that is not part of the task
  relations   {object index: 'left' | 'right' | 'near' | 'far'}: the task's designation of a task object among look-alikes
  event       {'kind': 'distractor' | 'task' | 'both'}: after the first completed move the harness sets objects down
              somewhere else, as if someone had moved them while the robot was not looking. Nobody is told.
The executor is F052's (nominal plan, a move checked on a fresh observation, a refusal or an abstention ends the
episode). An observer is given a Camera, never the simulator. Ground truth is read by the renderer inside the Camera
(the sensor), by the safety monitor, by the event, and by the outcome, error and identity records written after each
decision."""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import v2_f052_worker as F52  # noqa: E402
import v2_f055_vision as FV  # noqa: E402

W, H, G, K, M = F52.W, F52.H, F52.G, F52.K, F52.M
_yaw = H._yaw
OFFICIAL_HORIZON = F52.OFFICIAL_HORIZON
TWIN = "ice_cube_m_b"                                                   # a second instance of the medium ice cube: the same model file
M.Wk.V1C.MODELS["f055_twin"] = M.Wk.V1C.MODELS[M.Wk.ASSETS["ice_cube_m"]]     # this process only, as F046 registers its objects
M.Wk.ASSETS[TWIN] = "f055_twin"
M.SHAPE[TWIN] = "box"
M.SHAPE.setdefault("marshmallow", "cylinder")
IDENT_M = 0.020                                                         # an estimate further than this from its object and nearer to another object is on the wrong object
EVENT_AFTER_MOVES, EVENT_CLEAR_M, EVENT_OWN_DEST_M, EVENT_MIN_SHIFT_M, EVENT_SETTLE_STEPS = 1, 0.07, 0.085, 0.06, 5


class Sim55(F52.Sim52):
    """F052's simulator whose sensor also returns a colour image per camera (the scene's visual geometry only)."""
    _rgb = None

    def reset(self, scene):
        if self._rgb is not None:
            try:
                self._rgb.close()
            except Exception:
                pass
            self._rgb = None
        return super().reset(scene)

    def raw(self):
        if self._raw is not None:
            return self._raw
        import mujoco
        out = super().raw()
        m, d = self.env.sim.model._model, self.env.sim.data._data
        if self._rgb is None:
            self._rgb = mujoco.Renderer(m, *H.CAMERA_HW)
        opt = mujoco.MjvOption()
        opt.geomgroup[:] = 0
        opt.geomgroup[1] = 1
        for c, cam in zip(out, H.CAMERAS):
            self._rgb.update_scene(d, camera=cam, scene_option=opt)
            c["rgb"] = self._rgb.render().astype(float) / 255.0
        return out


class Camera(F52.Camera):
    """F052's camera with k colour frames per capture next to the k depth frames."""

    def capture(self, k=1):
        out = super().capture(k)
        for c, (o, r) in enumerate(zip(out, self._sim.raw())):
            o["rgb"] = [FV.perturb_rgb(r["rgb"], self.name, self.seed, self._look, c, self._frame - k + f) for f in range(k)]
        return out


def make_observer(spec, sim, t):
    import v2_f052_observer as O
    import v2_f055_observer as C
    est, name = spec.split("@")
    cam = Camera(sim, name, t["seed"])
    return {"f052": O.RobustObserver, "rgbd": C.RGBDObserver, "track": C.TrackingObserver}[est](cam, t), cam


def _sim_for(t, sims):
    key = tuple(t["objects"]) + ((t["distractor"]["object"],) if t.get("distractor") else ())
    if key not in sims:
        sims[key] = Sim55(list(key))
    return sims[key]


# ------------------------------------------------------------------------------------------------------------- harness
def _everything(sim, t):
    return list(t["objects"]) + ([t["distractor"]["object"]] if t.get("distractor") else [])


def identity(sim, t, vo, rec):
    """Harness: F052's error record, and per task object which true object its estimate is on."""
    F52.errors(sim, t, vo, rec)
    true = {o: sim.true_pose(o)[0][:2] for o in _everything(sim, t)}
    for i, row in enumerate(rec["error"]):
        if vo.est[i] is None:
            continue
        dist = {o: float(np.hypot(vo.est[i][0] - p[0], vo.est[i][1] - p[1])) for o, p in true.items()}
        near = min(dist, key=dist.get)
        row["on"] = near if dist[near] <= IDENT_M else None
        row["identity"] = "right" if dist[row["object"]] <= IDENT_M else "wrong" if near != row["object"] and dist[near] <= IDENT_M else "off"
    return rec


def event(sim, t, moved, queue):
    """Harness: the task's event. Objects are set down at new places inside the task's region, clear of everything
    and of every destination. `moved`: task objects already carried; `queue`: the plan's remaining steps. The task
    object displaced is the task's look-alike object if it is still to be moved, else the next object to be moved."""
    ev, objs = t["event"], t["objects"]
    who = []
    if ev["kind"] in ("task", "both"):
        due = [s["object"] for s in queue if s["object"] not in moved]
        pick = ev["object"] if ev.get("object") in due else (due[0] if due else None)
        if pick is not None:
            who.append(objs[pick])
    if ev["kind"] in ("distractor", "both"):
        who.append(t["distractor"]["object"])
    r, out = np.random.default_rng([55, 7, int(t["seed"])]), []
    for o in who:
        old = sim.true_pose(o)
        others = [sim.true_pose(x)[0][:2] for x in _everything(sim, t) if x != o]
        dests = [np.asarray(d["xy"], float) for d in t["dest"]]
        own = dests[objs.index(o)] if o in objs else None
        for _ in range(4000):
            xy = np.array([r.uniform(*M.BOX[0]), r.uniform(*M.BOX[1])])
            if (all(np.linalg.norm(xy - p) >= EVENT_CLEAR_M for p in others + dests) and np.linalg.norm(xy - old[0][:2]) >= EVENT_MIN_SHIFT_M
                    and (own is None or np.linalg.norm(xy - own) >= EVENT_OWN_DEST_M)):
                sim._set_object(o, xy, _yaw(old[1]))
                sim.env.sim.forward()
                out.append({"object": o, "from": [float(old[0][0]), float(old[0][1])], "to": [float(xy[0]), float(xy[1])], "shift_m": float(np.linalg.norm(xy - old[0][:2]))})
                break
        else:
            out.append({"object": o, "applied": False})
    for _ in range(EVENT_SETTLE_STEPS):
        sim.step(K.track_action(np.zeros(3), np.zeros(3), -1.0))
    applied = [x["object"] for x in out if x.get("applied", True)]
    twins = {"ice_cube_m", TWIN}
    return {"kind": ev["kind"], "moved": out, "task_object_displaced": next((x for x in applied if x in objs), None),
            "look_alikes_both_displaced": bool(twins <= set(applied))}


# -------------------------------------------------------------------------------------------------------------- episodes
def run(sim, t, cond, ctl_a, ctl_b, switch=None, shadows=()):
    """One episode: F052's executor (v2_f052_worker.run) with the task's event and the identity records."""
    oracle = cond.split("@")[0] == "oracle"
    sim.set_geometry(None)
    sim.refresh_object_input = False
    r0 = F52.reset(sim, t)
    sim.look_id = 0                                                     # every condition of a task sees the same frames at its k-th look (as F053)
    rec = {"valid": bool(r0["valid"]), "condition": cond, "reset_hash": r0["state_hash"], "moves": [], "plans": [], "steps": 0, "complete": False, "refusals": [], "looks": {}, "frames": {}, "event": None}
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
            lr["after_event"] = rec["event"] is not None
            rec["looks"][s].append(identity(sim, t, vo, lr))            # the truth is read here, after the look, for the record only
            if s == cond:
                st = None if r is None else tuple((x, y, yaw, 0) for x, y, yaw in r)
        return st
    st, m = look(), None
    if oracle:
        m = G.UModel(sim, t, G.Observer(sim, t, "L0"))
        F52._obstacles(m, sim, t, None)
    elif st is None:
        rec["end"] = "perception abstain"
    else:
        vo = obs[cond][0]
        sim.set_geometry(vo.geometry)
        m = G.UModel(sim, t, vo)
        F52._obstacles(m, sim, t, vo)
    if "end" not in rec:
        st_c = m.observe() if oracle else st
        plan = G.make_plan(m, "nominal", st_c)
        rec["plans"].append(plan)
        queue = list(plan["steps"] or []) if plan["action"] == "SELECT" else None
        if queue is None:
            rec["end"] = "abstain"
            rec["harness_plan_on_truth"] = None if oracle else F52._on_truth(sim, t, lambda hm: G.make_plan(hm, "nominal", hm.truth())["action"])
        fresh, moved = True, set()
        while queue and "end" not in rec:
            s = queue.pop(0)
            i, tgt = s["object"], s["target"]
            if not fresh:
                st = look(need=(i,))
                if oracle:
                    st_c = m.observe()
                    F52._obstacles(m, sim, t, None)                     # the extra object may have been moved by the event
                elif st is None:
                    rec["end"] = "perception abstain"
                    break
                else:
                    st_c = st
                    F52._obstacles(m, sim, t, obs[cond][0])
            cid = s["candidate"] if fresh else m.option(i, st_c, tgt)
            fresh = False
            if cid is None:
                rec["end"] = "next move not feasible in the observed scene"
                rec["refusals"].append({"after_moves": len(rec["moves"]), "object": i, "checks": m.diagnose(i, st_c, tgt),
                                        **({} if oracle else {"harness_move_check_on_truth": F52._on_truth(sim, t, lambda hm: hm.option(i, hm.truth(), tgt))})})
                break
            true = {o: sim.true_pose(o)[0][:2] for o in _everything(sim, t)}
            aimed = min(true, key=lambda o: float(np.hypot(st_c[i][0] - true[o][0], st_c[i][1] - true[o][1])))
            mv = H.move(sim, m, i, st_c[i], tgt, cid, ctl_a, ctl_b, switch, mode="propagate", level="L0")
            mv.update({"buffer": s["buffer"], "harness_aimed_at": aimed, "wrong_object": bool(aimed != t["objects"][i])})
            rec["moves"].append(mv)
            rec["steps"] += mv["steps"]
            moved.add(i)
            for vo, _ in obs.values():
                vo.note_move(i, tgt)
            if mv["stop"]:
                rec["end"] = "monitor stop"
            elif not mv["grasped"]:
                rec["end"] = "no grasp"
            elif t.get("event") and rec["event"] is None and len(rec["moves"]) == EVENT_AFTER_MOVES and queue:
                rec["event"] = event(sim, t, moved, queue)
    sim.set_geometry(None)
    hm = G.UModel(sim, t, G.Observer(sim, t, "L0"))                     # harness: the outcome is scored on the true scene with the simulator's geometry
    truth = hm.truth()
    rec["goals_met"] = [hm.satisfied(i, truth) for i in range(hm.n)]
    if "end" not in rec:
        rec["end"] = "complete" if all(rec["goals_met"]) else "plan executed, goals not met"
    rec["complete"] = bool(rec["end"] == "complete")
    rec["within_official_horizon"] = bool(rec["complete"] and rec["steps"] <= OFFICIAL_HORIZON)
    for s, (vo, cam) in obs.items():
        rec["frames"][s] = cam.frames_taken
    return rec


def shadow(out, tasks, first, n, observers):
    tasks, done, sims = json.loads(Path(tasks).read_text())[first:first + n], H.X35._append(out, "id"), {}
    ctl_a, ctl_b, switch, _ = H._controllers(out, True)
    with open(out, "a") as f:
        for t in tasks:
            if t["id"] in done:
                continue
            e = run(_sim_for(t, sims), t, "oracle@clean", ctl_a, ctl_b, switch, shadows=observers)
            f.write(json.dumps({"id": t["id"], "seed": t["seed"], "kind": t["kind"], "set": t.get("set"), "shadow": e}, default=float) + "\n")
            f.flush()
            print(t["id"], e.get("end"), len(e.get("moves", [])), (e.get("event") or {}).get("kind"), flush=True)


def compose(out, tasks, first, n, conds):
    tasks, done, sims = json.loads(Path(tasks).read_text())[first:first + n], H.X35._append(out, "id"), {}
    ctl_a, ctl_b, switch, pol = H._controllers(out, False)
    with open(out, "a") as f:
        for t in tasks:
            if t["id"] in done:
                continue
            rec, h0 = {"id": t["id"], "seed": t["seed"], "kind": t["kind"], "set": t.get("set"), "conditions": {}}, None
            for cond in conds:
                ctl_a.seed = t["seed"] * 100
                ctl_a.cnt["n"] = 0
                e = run(_sim_for(t, sims), t, cond, ctl_a, ctl_b, switch)
                h0 = h0 or e["reset_hash"]
                e["reset_identical"] = bool(e["reset_hash"] == h0)
                rec["conditions"][cond] = e
            f.write(json.dumps(rec, default=float) + "\n")
            f.flush()
            print(t["id"], {k: (v.get("end"), v.get("steps"), len(v.get("moves", []))) for k, v in rec["conditions"].items()}, flush=True)
    if pol is not None:
        pol.close()


if __name__ == "__main__":
    import v2_f052_study  # noqa: F401  (registers the perturbation settings)
    cmd, a = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    kw = dict(x.split("=", 1) for x in a if "=" in x)
    a = [x for x in a if "=" not in x]
    if cmd == "shadow":
        shadow(a[0], a[1], int(a[2]), int(a[3]), kw["observers"].split(","))
    elif cmd == "compose":
        compose(a[0], a[1], int(a[2]), int(a[3]), kw["conds"].split(","))
    else:
        sys.exit(__doc__)
