#!/usr/bin/env python3
"""V2-F057 simulator side: the corrected observer next to F055's and F056's. (V1 has unrelated files named f057*; this
milestone is v2_f057_*.)

  python v2_f057_worker.py shadow  <out.jsonl> <tasks.json> <first> <n> observers=a@s,b@s2,...
  python v2_f057_worker.py compose <out.jsonl> <tasks.json> <first> <n> conds=a@s,b@s2,...

An observer or condition is `<observer>@<level>` (levels as in F055: clean | nominal):
  track    F055's tracking observer, UNCHANGED: the baseline
  both     F056's combined observer, UNCHANGED, passive (shadow)
  active   F056's combined observer, UNCHANGED, with the overview (compose): diagnostic
  fixed    v2_f057_observer.Corrected; with the overview in compose, passive in shadow
  oracle   (compose only) true poses: used by `shadow` for the scripted execution
The episode is v2_f056_worker.run with three differences, none in a threshold, the executor or the monitor:
  1. after a move the corrected observer is told whether the executor's grasp and release were verified (the fields
     `grasped` and `complete` that the executor has always recorded and already acts on); the others are told what
     they were always told
  2. each move records what the acting observer's deciding look said about the object moved (`decided_on`)
  3. the event `vanish`: the harness takes the next task object to be moved off the counter (out of every camera's
     view, held still by the harness), unannounced, as F055's displacement events are
Ground truth is read by the renderer inside the Camera (the sensor), by the safety monitor, by the events, and by the
records written after each decision (`error`, `harness_*`)."""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import v2_f056_worker as W56  # noqa: E402

W55, F52, H, G, K, M = W56.W55, W56.F52, W56.H, W56.G, W56.K, W56.M
OFFICIAL_HORIZON, MAX_VIEWS = W56.OFFICIAL_HORIZON, W56.MAX_VIEWS
ACTIVE = ("active", "fixed")
VANISH_OFFSET_M = (5.0, 5.0, -3.0)                                      # world offset of an object taken off the counter: far to the side and below, out of every camera's view


def make_observer(spec, sim, t):
    est, name = spec.split("@")
    if est != "fixed":
        return W56.make_observer(spec, sim, t)
    import v2_f057_observer as X
    return X.Corrected(W55.Camera(sim, name, t["seed"]), t), None


def _observer(spec, sim, t):
    vo, cam = make_observer(spec, sim, t)
    return (vo, vo.cam) if cam is None else (vo, cam)


def vanish(sim, t, moved, queue):
    """Harness: the next task object still to be moved is taken away. It is put far below the scene and a force equal
    to its weight is applied to it, so that it stays where it is put (a falling object would trip the monitor's object-motion check,
    which reads the true pose of the object to be moved)."""
    due = [s["object"] for s in queue if s["object"] not in moved]
    if not due:
        return {"kind": "vanish", "moved": [], "task_object_displaced": None, "task_object_vanished": None, "look_alikes_both_displaced": False}
    o = t["objects"][due[0]]
    d, mj = sim.env.sim.data, sim.env.sim.model._model
    old = sim.true_pose(o)
    root = int(mj.jnt_bodyid[mj.joint(sim.joints[o]).id])
    bodies = [b for b in range(mj.nbody) if b == root or int(mj.body_rootid[b]) == root]
    sim._vanished = bodies
    for b in bodies:
        d._data.xfrc_applied[b] = [0.0, 0.0, -float(mj.body_mass[b]) * float(mj.opt.gravity[2]), 0.0, 0.0, 0.0]
    q = np.array(d.get_joint_qpos(sim.joints[o]), float)
    q[:3] += VANISH_OFFSET_M
    d.set_joint_qpos(sim.joints[o], q)
    d.set_joint_qvel(sim.joints[o], np.zeros(6))
    sim.env.sim.forward()
    for _ in range(W55.EVENT_SETTLE_STEPS):
        sim.step(K.track_action(np.zeros(3), np.zeros(3), -1.0))
    return {"kind": "vanish", "moved": [{"object": o, "from": [float(old[0][0]), float(old[0][1])], "to": None}], "task_object_displaced": None, "task_object_vanished": o, "look_alikes_both_displaced": False}


def _restore(sim):
    """The simulator is shared by the episodes of a worker: remove the applied force."""
    v = getattr(sim, "_vanished", None)
    if v is not None:
        sim.env.sim.data._data.xfrc_applied[v] = 0.0
    sim._vanished = None


def _decided(vo, i):
    lk = vo.looks[-1] if vo.looks else {}
    o = (lk.get("objects") or [{}] * (i + 1))[i]
    return {"look": lk.get("index"), "status": o.get("status"), "first_status": o.get("first_status"), "why": o.get("why"), "kept": bool(o.get("kept")), "support": o.get("support")}


def run(sim, t, cond, ctl_a, ctl_b, switch=None, shadows=()):
    """One episode: v2_f056_worker.run with the three differences of the module text."""
    import v2_f053_worker as W53
    oracle, active = cond.split("@")[0] == "oracle", cond.split("@")[0] in ACTIVE
    _restore(sim)
    sim.set_geometry(None)
    sim.refresh_object_input = False
    r0 = F52.reset(sim, t)
    sim.look_id = 0
    rec = {"valid": bool(r0["valid"]), "condition": cond, "reset_hash": r0["state_hash"], "moves": [], "plans": [], "steps": 0, "complete": False, "refusals": [], "looks": {}, "frames": {}, "event": None, "views": []}
    if not rec["valid"]:
        return rec
    obs = {s: _observer(s, sim, t) for s in shadows}
    if not oracle:
        obs[cond] = _observer(cond, sim, t)
    for s in obs:
        rec["looks"][s] = []
        W56._logged(obs[s][0])

    def look(need=(), left=3):
        sim.new_look()
        st = None
        for s, (vo, cam) in obs.items():
            t0 = time.time()
            r, lr = vo.look(need)
            lr["seconds"] = time.time() - t0
            lr["after_event"] = rec["event"] is not None
            lr["need"] = list(need)
            lr["returned"] = r is not None
            rec["looks"][s].append(W56.record(sim, t, vo, lr))
            if s == cond and active and r is None and lr.get("uncertain") and len(rec["views"]) < MAX_VIEWS and rec["steps"] + W53.OVERVIEW_MAX_STEPS + G.PRED_STEPS_PER_MOVE * left <= OFFICIAL_HORIZON:
                sim.activate(t["objects"][need[0] if need else 0])
                steps, stop, reached = W53.goto_overview(sim)
                rec["steps"] += steps
                v = {"after_moves": len(rec["moves"]), "look": lr["index"], "steps": steps, "stop": stop, "reached": reached, "why": lr.get("why_abstain")}
                rec["views"].append(v)
                if stop:
                    rec["end"] = "monitor stop"
                    return None
                sim.new_look()
                vo.retry()
                t0 = time.time()
                r, lr = vo.look(need)
                lr.update({"seconds": time.time() - t0, "after_event": rec["event"] is not None, "after_overview": True, "need": list(need), "returned": r is not None})
                rec["looks"][s].append(W56.record(sim, t, vo, lr))
                v["resolved"] = r is not None
            if s == cond:
                st = None if r is None else tuple((x, y, yaw, 0) for x, y, yaw in r)
        return st
    st, m = look(), None
    if oracle:
        m = G.UModel(sim, t, G.Observer(sim, t, "L0"))
        F52._obstacles(m, sim, t, None)
    elif st is None:
        rec.setdefault("end", "perception abstain")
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
                st = look(need=(i,), left=len(queue) + 1)
                if oracle:
                    if (rec["event"] or {}).get("task_object_vanished") == t["objects"][i]:
                        rec["end"] = "scripted execution stopped: the object to move has been taken away"
                        break
                    st_c = m.observe()
                    F52._obstacles(m, sim, t, None)
                elif st is None:
                    rec.setdefault("end", "perception abstain")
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
            true = {o: sim.true_pose(o)[0][:2] for o in W55._everything(sim, t)}
            aimed = min(true, key=lambda o: float(np.hypot(st_c[i][0] - true[o][0], st_c[i][1] - true[o][1])))
            miss = float(np.hypot(st_c[i][0] - true[t["objects"][i]][0], st_c[i][1] - true[t["objects"][i]][1]))
            decided = None if oracle else _decided(obs[cond][0], i)
            mv = H.move(sim, m, i, st_c[i], tgt, cid, ctl_a, ctl_b, switch, mode="propagate", level="L0")
            mv.update({"buffer": s["buffer"], "harness_aimed_at": aimed, "wrong_object": bool(aimed != t["objects"][i]), "harness_aim_error_m": miss, "decided_on": decided})
            rec["moves"].append(mv)
            rec["steps"] += mv["steps"]
            moved.add(i)
            for vo, _ in obs.values():
                if hasattr(vo, "unverified"):
                    vo.note_move(i, tgt, grasped=bool(mv["grasped"]), released=bool(mv["complete"]))
                else:
                    vo.note_move(i, tgt)
            if mv["stop"]:
                rec["end"] = "monitor stop"
            elif not mv["grasped"]:
                rec["end"] = "no grasp"
            elif t.get("event") and rec["event"] is None and len(rec["moves"]) == W55.EVENT_AFTER_MOVES and queue:
                rec["event"] = vanish(sim, t, moved, queue) if t["event"]["kind"] == "vanish" else W55.event(sim, t, moved, queue)
    _restore(sim)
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
            e = run(W55._sim_for(t, sims), t, "oracle@clean", ctl_a, ctl_b, switch, shadows=observers)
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
                e = run(W55._sim_for(t, sims), t, cond, ctl_a, ctl_b, switch)
                h0 = h0 or e["reset_hash"]
                e["reset_identical"] = bool(e["reset_hash"] == h0)
                rec["conditions"][cond] = e
            f.write(json.dumps(rec, default=float) + "\n")
            f.flush()
            print(t["id"], {k: (v.get("end"), v.get("steps"), len(v.get("moves", [])), len(v.get("views", []))) for k, v in rec["conditions"].items()}, flush=True)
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
