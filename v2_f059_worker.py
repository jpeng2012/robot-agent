#!/usr/bin/env python3
"""V2-F059 simulator side: the bounded replan of F058 with the first move of the new sequence validated like every
other move. (V1 has unrelated files named f059*; this milestone is v2_f059_*.)

  python v2_f059_worker.py compose <out.jsonl> <tasks.json> <first> <n> conds=a@s,b@s2,... [scripted=1]

A condition is `<observer>@<level>` (levels as in F055: clean | nominal):
  track, active, fixed   v2_f057_worker.run, UNCHANGED (F055's tracker; original F056; F057's corrected observer)
  resume                 v2_f058_worker.run, UNCHANGED (F058: diagnostic only, never eligible for adoption)
  safe                   F057's corrected observer, UNCHANGED, and the episode below
The defect of F058. F057's episode takes a look that REQUIRES the object to move before every move except the first of
a plan, whose state is the one the plan was made from. F058 treated the first move of a replanned sequence like the
first move of a plan (`fresh = True`); but the state the replan was made from came from a look that required the
REFUSED object, so another object could be in it at its commanded place (`predicted`), not seen since the robot
released it, and be moved on that estimate (similar_swap_551003).
The fix: that one line is removed. After a replan the first move of the new sequence takes the ordinary path of every
later move: a new look that requires its object (the observer abstains unless the object has an accepted cluster in
that look: v2_f057_observer, unchanged), the overview under its step-budget rule if the look is uncertain, the
feasibility check `option` on the state that look returned, and the grasp pose from that state. If the look abstains
the episode ends as "perception abstain"; if the move is not feasible it ends as a refused move (the one replan has
been used). No validation path is added. A look costs no steps; an overview costs steps and is taken only if it and
the remaining moves fit in the 750 steps, as before.
`scripted=1` runs the scripted experts instead of the policy (development and tests: deterministic)."""
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import v2_f058_worker as W58  # noqa: E402

W57 = W58.W57
W56, W55, F52, H, G, K, M = W57.W56, W57.W55, W57.F52, W57.H, W57.G, W57.K, W57.M
OFFICIAL_HORIZON, MAX_VIEWS, MAX_REPLANS = W57.OFFICIAL_HORIZON, W57.MAX_VIEWS, W58.MAX_REPLANS
vanish, _restore, _decided, _replan = W57.vanish, W57._restore, W57._decided, W58._replan
ACTIVE = W57.ACTIVE + ("safe",)
_run_any58 = W58.run_any                                                # F058's routing (track, active, fixed, resume), kept before `compose` replaces it


def _observer(spec, sim, t):
    est, level = spec.split("@")
    return W57._observer(f"fixed@{level}" if est == "safe" else spec, sim, t)


def run(sim, t, cond, ctl_a, ctl_b, switch=None, shadows=()):
    """One episode: v2_f058_worker.run, line for line, without its line `fresh = True  # F058` (tests/test_v2_f059.py compares the two)."""
    import v2_f053_worker as W53
    oracle, active = cond.split("@")[0] == "oracle", cond.split("@")[0] in ACTIVE
    _restore(sim)
    sim.set_geometry(None)
    sim.refresh_object_input = False
    r0 = F52.reset(sim, t)
    sim.look_id = 0
    rec = {"valid": bool(r0["valid"]), "condition": cond, "reset_hash": r0["state_hash"], "moves": [], "plans": [], "steps": 0, "complete": False, "refusals": [], "looks": {}, "frames": {}, "event": None, "views": []}
    rec["replans"] = 0                                                  # F058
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
                queue = _replan(rec, m, st_c, i, tgt, sim, t)                 # F058
                if queue is not None:                                         # F058
                    continue                                                  # F058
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



def run_any(sim, t, cond, ctl_a, ctl_b, switch=None):
    return (run if cond.split("@")[0] == "safe" else _run_any58)(sim, t, cond, ctl_a, ctl_b, switch)


def compose(out, tasks, first, n, conds, scripted=False):
    W58.run_any = run_any                                               # v2_f058_worker.compose, unchanged, with `safe` routed to the episode above
    W58.compose(out, tasks, first, n, conds, scripted=scripted)


if __name__ == "__main__":
    import v2_f052_study  # noqa: F401  (registers the perturbation settings)
    cmd, a = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    kw = dict(x.split("=", 1) for x in a if "=" in x)
    a = [x for x in a if "=" not in x]
    if cmd == "compose":
        compose(a[0], a[1], int(a[2]), int(a[3]), kw["conds"].split(","), scripted=kw.get("scripted") == "1")
    else:
        sys.exit(__doc__)
