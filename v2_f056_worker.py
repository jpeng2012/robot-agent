#!/usr/bin/env python3
"""V2-F056 simulator side: confidence-aware tracking and active re-observation. (V1 has unrelated files named f056*;
this milestone is v2_f056_*.)

  python v2_f056_worker.py shadow  <out.jsonl> <tasks.json> <first> <n> observers=a@s,b@s2,...
        perception only: scripted experts on true poses; every listed observer looks at every observation
  python v2_f056_worker.py compose <out.jsonl> <tasks.json> <first> <n> conds=a@s,b@s2,...
        episodes with the frozen joint_s1000, one per condition

An observer or condition is `<observer>@<level>` (levels as in F055: clean | nominal):
  track   F055's tracking observer, UNCHANGED (v2_f055_observer.TrackingObserver): the baseline
  calib   the same with calibrated decisions (v2_f056_observer.Calibrated)
  select  the same with selective re-association (v2_f056_observer.Selective)
  both    calibrated and selective, passive
  active  (compose only) `both`, and when it abstains with an abstention that a better view might resolve, an OVERVIEW:
          F053's unchanged move (v2_f053_worker.goto_overview) carries the open, empty hand above the middle of the task
          region, monitored at every step and charged to the episode's steps. From there no camera's view is blocked by
          the arm and the hand camera sees the whole region instead of cutting the objects under it: a different view,
          not a second sample of the same one. The observer then looks once more; if it still abstains the episode
          ends. At most MAX_VIEWS overviews per episode, and only while the move still fits the 750-step horizon
  oracle  (compose only) true poses, true geometry and the true extra object: diagnostic ceiling
Tasks, events, the executor and the harness records are F055's (v2_f055_worker; its functions are called unchanged).
An observer is given a Camera, never the simulator. Ground truth is read by the renderer inside the Camera (the
sensor), by the safety monitor, by the event, and by the records written after each decision (`error`, `harness_*`)."""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import v2_f055_worker as W55  # noqa: E402

F52, H, G, K, M = W55.F52, W55.H, W55.G, W55.K, W55.M
OFFICIAL_HORIZON = W55.OFFICIAL_HORIZON
MAX_VIEWS = 2
KEEP = ("rect_centre", "rect_half", "height", "fill", "points", "per_camera", "cut_by_image", "appearance")


def make_observer(spec, sim, t):
    import v2_f055_observer as C
    import v2_f056_observer as N
    est, name = spec.split("@")
    cam = W55.Camera(sim, name, t["seed"])
    return {"track": C.TrackingObserver, "calib": N.Calibrated, "select": N.Selective, "both": N.Both, "active": N.Both}[est](cam, t), cam


def record(sim, t, vo, rec):
    """Harness: F055's identity record; for an abstaining look also which true object stands under each cluster seen
    (for the failure attribution; written after the decision)."""
    W55.identity(sim, t, vo, rec)
    if rec.get("abstain") and getattr(vo, "_last", None) is not None:
        true = {o: sim.true_pose(o)[0][:2] for o in W55._everything(sim, t)}
        cl = []
        for d in vo._last:
            dist = {o: float(np.hypot(d["rect_centre"][0] - p[0], d["rect_centre"][1] - p[1])) for o, p in true.items()}
            near = min(dist, key=dist.get)
            cl.append({**{k: d.get(k) for k in KEEP}, "true": near if dist[near] <= W55.IDENT_M else None})
        rec["harness_clusters"] = cl
    return rec


def _logged(vo):
    """Keep the clusters of the observer's last detection for the harness record (the observer is not changed)."""
    det = vo._detect

    def _detect():
        out = det()
        vo._last = out[0]
        return out
    vo._detect = _detect
    return vo


def run(sim, t, cond, ctl_a, ctl_b, switch=None, shadows=()):
    """One episode: v2_f055_worker.run with the overview of an `active` condition. The copy differs from F055's in the
    `look` function and in keeping an end that `look` has set."""
    import v2_f053_worker as W53
    oracle, active = cond.split("@")[0] == "oracle", cond.split("@")[0] == "active"
    sim.set_geometry(None)
    sim.refresh_object_input = False
    r0 = F52.reset(sim, t)
    sim.look_id = 0
    rec = {"valid": bool(r0["valid"]), "condition": cond, "reset_hash": r0["state_hash"], "moves": [], "plans": [], "steps": 0, "complete": False, "refusals": [], "looks": {}, "frames": {}, "event": None, "views": []}
    if not rec["valid"]:
        return rec
    obs = {s: make_observer(s, sim, t) for s in shadows}
    if not oracle:
        obs[cond] = make_observer(cond, sim, t)
    for s in obs:
        rec["looks"][s] = []
        _logged(obs[s][0])

    def look(need=(), left=3):
        sim.new_look()
        st = None
        for s, (vo, cam) in obs.items():
            t0 = time.time()
            r, lr = vo.look(need)
            lr["seconds"] = time.time() - t0
            lr["after_event"] = rec["event"] is not None
            rec["looks"][s].append(record(sim, t, vo, lr))
            if s == cond and active and r is None and lr.get("uncertain") and len(rec["views"]) < MAX_VIEWS and rec["steps"] + W53.OVERVIEW_MAX_STEPS + G.PRED_STEPS_PER_MOVE * left <= OFFICIAL_HORIZON:
                sim.activate(t["objects"][need[0] if need else 0])     # the monitor's references are the scene as it stands now, as at the start of a move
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
                lr.update({"seconds": time.time() - t0, "after_event": rec["event"] is not None, "after_overview": True})
                rec["looks"][s].append(record(sim, t, vo, lr))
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
            elif t.get("event") and rec["event"] is None and len(rec["moves"]) == W55.EVENT_AFTER_MOVES and queue:
                rec["event"] = W55.event(sim, t, moved, queue)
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
