#!/usr/bin/env python3
"""V2-F053 simulator side: calibration correction and perception-aware clearance. (V1 has unrelated files named f053*;
this milestone is v2_f053_*.)

  python v2_f053_worker.py shadow  <out.jsonl> <tasks.json> <first> <n> observers=a@s,b@s2,...
        perception only: scripted experts on true poses; every listed observer looks at every observation
  python v2_f053_worker.py compose <out.jsonl> <tasks.json> <first> <n> conds=a@s,b@s2,... [expert]
        episodes with the frozen joint_s1000, one per condition

A condition is `<variant>@<setting>`; settings are F052's camera perturbations (clean, nominal, severe).
  variant   observer                      clearance decision
  f052      F052's robust observer        F052's: the nominal move check on the estimates
  calib     the calibrated observer       F052's
  margin    F052's                        conservative: every clearance widened by the uncertainty u
  reobs     F052's                        F052's, with an OVERVIEW LOOK when the decision is within u of its boundary
  combined  the calibrated observer       as reobs
  oracle    true poses and geometry       F052's (diagnostic ceiling)
`shadow` observers are `f052@s` and `calib@s`.

The uncertainty u of a look is what the observer can see of its own calibration mismatch: the cross-view spread
(v2_f053_observer._Extras._note), kept between U_MIN_M and U_MAX_M; before any object has been seen whole by both
camera groups it is U_DEFAULT_M.
A decision's slack is the smallest clearance margin of its best grasp candidate (positive: the nominal check accepts).
The overview look: the open, empty hand is moved by the harness's pose tracker to OVERVIEW_HEIGHT_M above the centre of
the task region, monitored at every step and charged to the episode's steps; the hand camera then shows the whole
region in one image, and the objects it shows whole take that image's estimates. Two objects measured in one image share
that camera's calibration error, so the distance between them does not contain it: this is new information about
exactly the quantity a clearance depends on, not a second sample of the same measurement. The move is then checked
again with F052's nominal check; no clearance, collision margin or command limit is changed.
Ground truth is read by the sensor, the safety monitor and the records written after each decision (`harness_*`,
`error`, `calibration_residual_mm`)."""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import v2_f052_worker as F52  # noqa: E402
import v2_f053_observer as C  # noqa: E402

W, V, H, G, K, M, P = F52.W, F52.V, F52.H, F52.G, F52.K, F52.M, F52.P
K35 = G.K35
TABLE_Z, AREA, OFFICIAL_HORIZON, PRED_STEPS_PER_MOVE = F52.TABLE_Z, F52.AREA, F52.OFFICIAL_HORIZON, W.PRED_STEPS_PER_MOVE
VARIANTS = {"f052": ("f052", "nominal"), "calib": ("calib", "nominal"), "margin": ("f052", "margin"), "reobs": ("f052", "reobs"), "combined": ("calib", "reobs")}
SPLITS = {"development": (500000, 500999), "heldout": (502000, 509999)}
U_MIN_M, U_DEFAULT_M, U_MAX_M = 0.002, 0.003, 0.006
OVERVIEW_HEIGHT_M, OVERVIEW_MAX_STEPS, OVERVIEW_TOL_M, MAX_OVERVIEWS = 0.30, 40, 0.004, 2
OVERVIEW_XY = (float(np.mean(M.BOX[0])), float(np.mean(M.BOX[1])))


def make_observer(spec, sim, t):
    est, name = spec.split("@")
    cam = F52.Camera(sim, name, t["seed"])
    kind = VARIANTS.get(est, (est,))[0]
    return (C.CalibratedObserver(cam, t) if kind == "calib" else C.F052Observer(cam, t)), cam


# ------------------------------------------------------------------------------------------------------------ clearance
def margin(m, obstacles, i, centre, u, st):
    """Smallest clearance margin (m) of object i with its hand closing along u at `centre`, against the other task
    objects in `st` and the obstacles: F048's clearance test (v2_f048_worker.UModel.clear) as a number. The test passes
    exactly when this is not negative."""
    v, c, out = np.array([-u[1], u[0]]), np.asarray(centre[:2], float), np.inf
    others = [(st[j][0], st[j][1], m.rad[j]) for j in range(m.n) if j != i] + list(obstacles)
    for x, y, r in others:
        d = np.array([x, y]) - c
        body = np.linalg.norm(d) - (m.rad[i] + r + M.BODY_GAP_M)
        hand = max(abs(d @ u) - (M.FINGER_REACH_M + r), abs(d @ v) - (M.HAND_HALF_M + r))
        out = min(out, body, hand)
    return float(out)


def slacks(m, obstacles, i, st, tgt):
    """Per grasp candidate of object i: (candidate, slack) for the move from where it is in `st` to `tgt`."""
    src, D, out = st[i], K.rz(tgt[2] - st[i][2]), []
    for c in m.cands[i]:
        _, gR = m._hand(i, src, c)
        u = (gR @ m.sim.close_hand)[:2]
        u = u / np.linalg.norm(u)
        u2 = (D @ np.array([u[0], u[1], 0.0]))[:2]
        out.append((c, min(margin(m, obstacles, i, src, u, st), margin(m, obstacles, i, tgt, u2, st)), u, u2))
    return out


def choose(m, obstacles, i, st, tgt, widen=0.0):
    """F047's move check with every clearance widened by `widen` (0: the nominal check): the first candidate with slack
    >= widen that keeps the planning joint margin; and the best slack of any candidate. (None, best) when refused."""
    if np.hypot(tgt[0] - st[i][0], tgt[1] - st[i][1]) < K35.MIN_TRANSPORT_M:
        return None, None, None
    ss = slacks(m, obstacles, i, st, tgt)
    best = max(s for _, s, _, _ in ss)
    for c, s, u, u2 in ss:
        if s >= widen and m.margin(i, st[i], tgt, c) >= G.S37.CHAIN_MARGIN_RAD:
            return c["id"], best, (u, u2)
    return None, best, None


def goto_overview(sim):
    """The harness's pose tracker carries the open hand to the overview position: straight up to the overview height
    first, then across. Monitored at every step. Returns (steps, stop reason or None, reached)."""
    target = np.array([OVERVIEW_XY[0], OVERVIEW_XY[1], TABLE_Z + OVERVIEW_HEIGHT_M])
    for k in range(OVERVIEW_MAX_STEPS):
        e = target - sim.eef()[0]
        if np.linalg.norm(e) < OVERVIEW_TOL_M:
            return k, None, True
        if abs(e[2]) > 0.02:
            e = np.array([0.0, 0.0, e[2]])
        eb, _ = K.to_base(e + np.array([sim.base0[0], sim.base0[1], 0.0]), np.eye(3), sim.base0)
        sim.step(K.track_action(eb, np.zeros(3), -1.0))
        stop = sim.monitor(False)
        if stop:
            return k + 1, stop, False
    return OVERVIEW_MAX_STEPS, None, bool(np.linalg.norm(target - sim.eef()[0]) < 3 * OVERVIEW_TOL_M)


# -------------------------------------------------------------------------------------------------------------- records
def residual(sim, vo):
    """Harness: per camera, how far the observer's corrected points lie (horizontally, on average) from where the same
    pixels truly are, over the counter and the objects inside the work area. The calibration accuracy after correction."""
    out = []
    for raw, (Pc, px) in zip(sim.raw(), vo.last_views or []):
        T, pxa, _ = V.backproject(raw["depth"], raw["fovy"], raw["pos"], raw["R"])
        idx = -np.ones(raw["depth"].shape, int)
        idx[pxa[:, 0], pxa[:, 1]] = np.arange(len(pxa))
        j = idx[px[:, 0], px[:, 1]]
        T, Pk = T[j], Pc
        sel = (T[:, 2] < TABLE_Z + 0.09) & (T[:, 2] > TABLE_Z - 0.01) & (T[:, 0] > AREA[0][0]) & (T[:, 0] < AREA[0][1]) & (T[:, 1] > AREA[1][0]) & (T[:, 1] < AREA[1][1])
        out.append(None if sel.sum() < 200 else float(1000 * np.linalg.norm((Pk[sel] - T[sel])[:, :2].mean(0))))
    return out


def _truth_model(sim, t):
    geo = sim.geometry
    sim.set_geometry(None)
    hm = G.UModel(sim, t, G.Observer(sim, t, "L0"))
    obst = []
    if t.get("distractor"):
        o = t["distractor"]["object"]
        p, h = sim.true_pose(o)[0], sim.half[o]
        obst = [(float(p[0]), float(p[1]), float(np.hypot(h[0], h[1])))]
    return hm, obst, geo


def on_truth(sim, t, i, tgt, axes):
    """Harness, after a decision: the nominal check on the true scene with the true geometry (would any candidate
    pass), and - for an accepted move - the true clearance margin of the hand axes that were chosen."""
    hm, obst, geo = _truth_model(sim, t)
    try:
        truth = hm.truth()
        cid, best, _ = choose(hm, obst, i, truth, tgt)
        out = {"harness_move_check_on_truth": cid, "harness_best_slack_on_truth_m": best}
        if axes is not None:
            s = min(margin(hm, obst, i, truth[i], axes[0], truth), margin(hm, obst, i, tgt, axes[1], truth))
            out.update({"harness_chosen_slack_on_truth_m": s, "unsafe_accept": bool(s < 0)})
        return out
    finally:
        sim.set_geometry(geo)


# -------------------------------------------------------------------------------------------------------------- episodes
def run(sim, t, cond, ctl_a, ctl_b, switch=None, shadows=()):
    """One episode (see the module text). `shadows`: observers that look on at every observation and control nothing
    (perception only, with cond `oracle@clean`)."""
    variant = cond.split("@")[0]
    oracle = variant == "oracle"
    mode = "nominal" if oracle else VARIANTS[variant][1]
    sim.set_geometry(None)
    sim.refresh_object_input = False
    r0 = F52.reset(sim, t)
    sim.look_id = 0                                                     # the perturbation stream is keyed by the look's number WITHIN the episode: every condition of a task sees the same frames at its k-th look
    rec = {"valid": bool(r0["valid"]), "condition": cond, "reset_hash": r0["state_hash"], "moves": [], "plans": [], "steps": 0, "complete": False, "refusals": [], "decisions": [], "overviews": [], "looks": {}, "frames": {}}
    if not rec["valid"]:
        return rec
    obs = {s: make_observer(s, sim, t) for s in shadows}
    if not oracle:
        obs[cond] = make_observer(cond, sim, t)
    for s in obs:
        rec["looks"][s] = []

    def note(s, vo, lr, t0):
        lr["seconds"] = time.time() - t0
        lr["calibration_residual_mm"] = residual(sim, vo)             # the truth is read here, after the look, for the record only
        lr["spread_m"] = vo.spread_m
        rec["looks"][s].append(F52.errors(sim, t, vo, lr))

    def look(need=()):
        sim.new_look()
        st = None
        for s, (vo, cam) in obs.items():
            t0 = time.time()
            r, lr = vo.look(need)
            note(s, vo, lr, t0)
            if s == cond:
                st = None if r is None else tuple((x, y, yaw, 0) for x, y, yaw in r)
        return st

    def unc():
        s = obs[cond][0].spread_m
        return float(U_DEFAULT_M if s is None else np.clip(s, U_MIN_M, U_MAX_M))
    st, m, obst = look(), None, []
    if oracle:
        m = G.UModel(sim, t, G.Observer(sim, t, "L0"))
        if t.get("distractor"):
            o = t["distractor"]["object"]
            obst = [(float(sim.true_pose(o)[0][0]), float(sim.true_pose(o)[0][1]), float(np.hypot(*sim.half[o][:2])))]
    elif st is None:
        rec["end"] = "perception abstain"
    else:
        vo = obs[cond][0]
        sim.set_geometry(vo.geometry)
        m = G.UModel(sim, t, vo)
        obst = list(vo.obstacles)
    if "end" not in rec:
        F52._obstacles(m, sim, t, None if oracle else obs[cond][0])
        st_c = m.observe() if oracle else st
        plan = G.make_plan(m, "nominal", st_c)
        rec["plans"].append(plan)
        queue = list(plan["steps"] or []) if plan["action"] == "SELECT" else None
        if queue is None:
            rec["end"] = "abstain"
            if not oracle:
                hm, hobst, geo = _truth_model(sim, t)
                F52._obstacles(hm, sim, t, None)
                rec["harness_plan_on_truth"] = G.make_plan(hm, "nominal", hm.truth())["action"]
                sim.set_geometry(geo)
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
                    st_c, obst = st, list(obs[cond][0].obstacles)
                    F52._obstacles(m, sim, t, obs[cond][0])
            u = 0.0 if oracle else unc()
            cid, best, axes = choose(m, obst, i, st_c, tgt, widen=u if mode == "margin" else 0.0)
            dec = {"after_moves": len(rec["moves"]), "object": i, "mode": mode, "u_m": u, "slack_m": best, "accepted_first": cid is not None}
            left = len(queue) + 1
            if mode == "reobs" and best is not None and abs(best) <= u and len(rec["overviews"]) < MAX_OVERVIEWS and rec["steps"] + OVERVIEW_MAX_STEPS + PRED_STEPS_PER_MOVE * left <= OFFICIAL_HORIZON:
                sim.activate(t["objects"][i])                           # the monitor's references are the scene as it stands now, as at the start of a move
                steps, stop, reached = goto_overview(sim)
                rec["steps"] += steps
                ov = {"after_moves": len(rec["moves"]), "steps": steps, "stop": stop, "reached": reached, "slack_before_m": best}
                if stop:
                    rec["overviews"].append(ov)
                    rec["end"] = "monitor stop"
                    dec["decision"] = "monitor stop on the way to the overview"
                    rec["decisions"].append(dec)
                    break
                sim.new_look()
                vo, t0 = obs[cond][0], time.time()
                r, lr = vo.overview()
                note(cond, vo, lr, t0)
                st_c = tuple((x, y, yaw, 0) for x, y, yaw in r)
                cid, best2, axes = choose(m, obst, i, st_c, tgt)
                ov.update({"objects_in_the_overview": int(sum(o["status"] == "accepted" for o in lr["objects"])), "slack_after_m": best2, "accepted_after": cid is not None})
                rec["overviews"].append(ov)
                dec.update({"overview": True, "slack_after_m": best2})
            if fresh and cid is None and not oracle and mode != "margin":   # the plan was made on this very observation with the nominal check: its candidate stands
                cid = s["candidate"]
            fresh = False
            dec["accepted"] = cid is not None
            if not oracle:
                dec.update(on_truth(sim, t, i, tgt, axes))
                dec["false_refusal"] = bool(cid is None and dec["harness_move_check_on_truth"] is not None)
            rec["decisions"].append(dec)
            if cid is None:
                rec["end"] = "next move not feasible in the observed scene"
                rec["refusals"].append({"after_moves": len(rec["moves"]), "object": i, "harness_move_check_on_truth": dec.get("harness_move_check_on_truth")})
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
            e = run(F52._sim_for(t, sims), t, "oracle@clean", ctl_a, ctl_b, switch, shadows=observers)
            f.write(json.dumps({"id": t["id"], "seed": t["seed"], "kind": t["kind"], "shadow": e}, default=float) + "\n")
            f.flush()
            print(t["id"], e.get("end"), len(e.get("moves", [])), flush=True)


def compose(out, tasks, first, n, conds, expert=False):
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
                e = run(F52._sim_for(t, sims), t, cond, ctl_a, ctl_b, switch)
                h0 = h0 or e["reset_hash"]
                e["reset_identical"] = bool(e["reset_hash"] == h0)
                rec["conditions"][cond] = e
            f.write(json.dumps(rec, default=float) + "\n")
            f.flush()
            print(t["id"], {k: (v.get("end"), v.get("steps"), len(v.get("moves", [])), len(v.get("overviews", []))) for k, v in rec["conditions"].items()}, flush=True)
    if pol is not None:
        pol.close()


if __name__ == "__main__":
    import v2_f052_study as S52  # noqa: F401  (registers F052's perturbation settings)
    cmd, a = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    kw = dict(x.split("=", 1) for x in a if "=" in x)
    a = [x for x in a if "=" not in x]
    if cmd == "shadow":
        shadow(a[0], a[1], int(a[2]), int(a[3]), kw["observers"].split(","))
    elif cmd == "compose":
        compose(a[0], a[1], int(a[2]), int(a[3]), kw["conds"].split(","), expert="expert" in a[4:])
    else:
        sys.exit(__doc__)
