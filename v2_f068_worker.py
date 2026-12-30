#!/usr/bin/env python3
"""V2-F068 simulator side: DIAGNOSTIC ONLY. Nothing here is a controller, a policy or a rule; nothing is a candidate
for adoption. The adopted policy (docs/v2_baseline_policy.json, F067 B2) and the F063 controller under v2-sym run
unchanged; ground truth is read for the records only, after or beside the decisions, never by them.

  python v2_f068_worker.py diagnose <out.jsonl> <episodes.json> <first> <n>
      episodes.json: [{"id", "rep", "level", "source"}] (tasks from F064's fresh list). One NEW episode of the unchanged
      system per entry (v2_f065_evaluator.run, condition contained_sym@<level>, B2 served as joint_s1000, the policy's
      sampling seeds of F067's repetition `rep`), with F060's read-only taps (v2_f060_worker.Tap) and F060's analysis
      of every decision (v2_f060_worker.analyse: A estimated, B1 true poses, B2 true scene, B3 true sizes; the
      completeness search on the true scene; the scripted reference). Added here, at a terminal planning failure:
        C   the completeness search on the ESTIMATED state and model (stronger search, no oracle)
        L   the first reference sequence executed by the LEARNED policy (B2) instead of the scripted experts, from the
            same copied simulator state: learned closed-loop execution of a counterfactual plan, reported apart
      and at a perception abstention ("end" point, from the final simulator state): the true-scene plan for the moves
      left and its scripted and learned execution.

  python v2_f068_worker.py safety <out.jsonl> <scenes.json> <first> <n>
      scenes.json: [{"seed", "object", "arm": "B2"|"A"|"expert", "draw"}]. F066's single-object episode
      (v2_f066_worker.run_one, unchanged; the policy's sampling seed is seed*10+draw as in F066/F067's trial `draw`)
      with a read-only tap on the safety monitor: at every monitor call the arm's joint positions and margins, the
      end-effector position, the true minimum distance between the robot and the kitchen's collision geometry (and
      the nearest pair), whether they touch, and what the monitor returned. The monitor's own decision is unchanged.
"""
import contextlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import v2_baseline_policy as BP  # noqa: E402

NEAR_M = 0.10                                                           # clearance is measured to kitchen geoms whose bounding sphere comes within this of a robot geom's


def _b2():
    import v2_f038_study as P38
    P38.CKPT["joint_s1000"] = str(ROOT / BP.pointer()["path"])         # this process only, as v2_f066_worker.e2e does


@contextlib.contextmanager
def _rep(rep):
    """F067's repetition `rep` shifted the policy's sampling seed by rep * 10**9 (v2_f066_worker.e2e)."""
    import v2_f037_worker as X37
    start0 = X37.Client.start
    X37.Client.start = lambda self, seed, skill_id: start0(self, seed + int(rep) * 10 ** 9, skill_id)
    try:
        yield
    finally:
        X37.Client.start = start0


# ---------------------------------------------------------------------------------------------------------- diagnose
def _execute_learned(sim, t, flat, steps, pol_ctl, setting):
    """v2_f060_worker.execute_sequence with the learned policy's controllers (and its skill switch) in place of the
    scripted experts. Same checks before each move on the true scene; no harness event."""
    import v2_f060_worker as D
    D._put(sim, flat)
    ctl_a, ctl_b, switch = pol_ctl
    out = {"moves": [], "steps": 0, "end": None}
    for s in steps:
        hm = D._true_model(sim, t)
        i, tgt = s["object"], tuple(s["target"])
        with D._setting(hm, setting):
            cid = hm.option(i, hm.truth(), tgt)
        if cid is None:
            out["end"] = "refused on the true scene"
            break
        try:
            mv = D.H.move(sim, hm, i, hm.truth()[i], tgt, cid, ctl_a, ctl_b, switch, mode="propagate", level="L0")
        except Exception as e:
            out["end"] = "error: " + repr(e)[:160]
            break
        out["moves"].append({"object": i, "candidate": cid, "complete": bool(mv["complete"]), "grasped": bool(mv["grasped"]), "stop": mv["stop"], "xy_err_m": mv.get("xy_err_m"), "steps": int(mv["steps"])})
        out["steps"] += int(mv["steps"])
        if mv["stop"] or not mv["grasped"]:
            out["end"] = "monitor stop" if mv["stop"] else "no grasp"
            break
    hm = D._true_model(sim, t)
    truth = hm.truth()
    out["goals_met"] = [bool(hm.satisfied(j, truth)) for j in range(hm.n)]
    out["end"] = out["end"] or ("complete" if all(out["goals_met"]) else "executed, goals not met")
    out["complete"] = bool(out["end"] == "complete")
    return out


def _extra(sim, t, tap, rec, pts, pol_ctl, scripted):
    """C and L at the terminal planning failure; the `end` point at a perception abstention."""
    import v2_f060_worker as D
    G = D.G
    for d in pts:
        if not d.get("terminal"):
            continue
        p = tap.points[d["index"]]
        D._put(sim, p["sim"])
        m = tap.m
        m._f052.obstacles = [tuple(o) for o in p["obstacles"]]
        st = tuple(tuple(s) for s in p["st"])
        left = d["moves_left"] if p["kind"] == "refusal" else p["max_moves"]
        d["C"] = {}
        for name, v in D.VARIANTS.items():
            D._put(sim, p["sim"])
            with D._setting(m, v):
                d["C"][name] = D._plan(m, st, G.MAX_MOVES if v.get("max_moves") == "max" else left)
        ref = (d.get("reference") or {}).get("sequences") or []
        base = d["replan"]["B2"] if p["kind"] == "refusal" else d["B2"]
        found = [("as deployed", {}, base)] if base["action"] == "SELECT" else [(k, D.VARIANTS[k], r) for k, r in d.get("completeness", {}).items() if r["action"] == "SELECT"]
        if ref and found:
            name, v, r = found[0]
            d["L"] = {"found_with": name, "planned_moves": len(r["steps"]), **_execute_learned(sim, t, p["sim"], r["steps"], pol_ctl, v)}
        D._put(sim, p["sim"])
    if rec.get("end") == "perception abstain" and rec.get("valid"):
        e = {"kind": "end", "terminal": True}
        hm = D._true_model(sim, t)
        truth = hm.truth()
        left = int(min(G.MAX_MOVES, (D.OFFICIAL_HORIZON - int(rec["steps"])) // G.PRED_STEPS_PER_MOVE))
        e.update({"steps_spent": int(rec["steps"]), "moves_left": left, "unsatisfied_true": hm.unsat(truth), "B2": D._plan(hm, truth, left)})
        if e["B2"]["action"] != "SELECT":
            e["completeness"] = {}
            for name, v in D.VARIANTS.items():
                with D._setting(hm, v):
                    e["completeness"][name] = D._plan(hm, truth, G.MAX_MOVES if v.get("max_moves") == "max" else left)
        flat = D._state(sim)
        seq = e["B2"] if e["B2"]["action"] == "SELECT" else next((r for r in (e.get("completeness") or {}).values() if r["action"] == "SELECT"), None)
        if seq is not None:
            e["reference"] = D.execute_sequence(sim, t, flat, seq["steps"], scripted, {})
            e["L"] = _execute_learned(sim, t, flat, seq["steps"], pol_ctl, {})
        D._put(sim, flat)
        pts.append(e)
    return pts


def diagnose(out, episodes, first, n):
    import v2_f052_study  # noqa: F401  (registers the perturbation settings)
    import v2_f060_worker as D
    import v2_f065_evaluator as EV
    _b2()
    H, W55 = D.H, D.W55
    tasks = {t["id"]: t for t in json.loads((ROOT / "traces/v2/f064/tasks/new.json").read_text())}
    eps, done, sims = json.loads(Path(episodes).read_text())[first:first + n], H.X35._append(out, "key"), {}
    ctl_a, ctl_b, switch, pol = H._controllers(out, False)
    sa, sb, _, _ = H._controllers(out, True)
    with open(out, "a") as f:
        for e in eps:
            t, key = tasks[e["id"]], f"{e['id']}@{e['level']}@rep{e['rep']}"
            if key in done:
                continue
            sim = W55._sim_for(t, sims)
            t0 = time.time()
            with _rep(e["rep"]):
                ctl_a.seed = t["seed"] * 100
                ctl_a.cnt["n"] = 0
                tap = D.Tap(sim, t)
                with tap.installed():
                    rec = EV.run(sim, t, f"contained_sym@{e['level']}", ctl_a, ctl_b, switch)
                t1 = time.time()
                pts = D.analyse(sim, t, tap, rec, (sa, sb), True) if tap.m is not None else []
                pts = _extra(sim, t, tap, rec, pts, (ctl_a, ctl_b, switch), (sa, sb))
            f.write(json.dumps({"key": key, "id": t["id"], "seed": t["seed"], "kind": t["kind"], "set": t.get("set"), "level": e["level"], "rep": e["rep"], "source": e.get("source"),
                                "episode": rec, "points": pts, "episode_s": t1 - t0, "diagnostic_s": time.time() - t1}, default=float) + "\n")
            f.flush()
            print(key, rec.get("end"), rec.get("steps"), len(rec.get("moves", [])), [(p["kind"], p.get("consistent")) for p in pts], round(time.time() - t0), flush=True)
    if pol is not None:
        pol.close()


# ------------------------------------------------------------------------------------------------------------ safety
class MonitorTap:
    """Read-only copy of the monitor's inputs at every call. The monitor's return value is passed through unchanged."""

    def __init__(self, sim):
        import mujoco
        self.sim, self.mj, self.rows = sim, mujoco, []
        m = sim.env.sim.model._model
        name = lambda i: m.geom(i).name                                 # noqa: E731
        coll = lambda i: bool(m.geom_contype[i] or m.geom_conaffinity[i])     # noqa: E731  (visual geoms take no part in contact)
        self.robot = [i for i in range(m.ngeom) if name(i) in set(sim.all_robot) and not name(i).startswith("mobilebase0") and coll(i)]     # arm and gripper; the base does not move here
        self.kitchen = [i for i in range(m.ngeom) if name(i) in set(sim.scene_geoms)]
        self.robot_all, self.kitchen_all = set(sim.all_robot), set(sim.scene_geoms)
        self.name = name

    def clearance(self):
        mj, m, d = self.mj, self.sim.env.sim.model._model, self.sim.env.sim.data._data
        best, pair, ft = np.inf, None, np.zeros(6)
        xr, rr = d.geom_xpos, m.geom_rbound
        for a in self.robot:
            for b in self.kitchen:
                if np.linalg.norm(xr[a] - xr[b]) - rr[a] - rr[b] > NEAR_M:
                    continue
                dist = mj.mj_geomDistance(m, d, a, b, NEAR_M, ft)
                if dist < NEAR_M and dist < best:                       # at or beyond the cutoff (or the unsupported-pair sentinel): not near
                    best, pair = float(dist), (self.name(a), self.name(b))
        return (best if np.isfinite(best) else None), pair

    def contacts(self):
        """Robot-kitchen contact pairs in the current contact list (the monitor's check_contact counts any of them)."""
        m, d, out = self.sim.env.sim.model._model, self.sim.env.sim.data._data, []
        for k in range(d.ncon):
            a, b = self.name(d.contact[k].geom1), self.name(d.contact[k].geom2)
            if (a in self.robot_all and b in self.kitchen_all) or (b in self.robot_all and a in self.kitchen_all):
                out.append([a, b, float(d.contact[k].dist)])
        return out

    def __call__(self, monitor0, grasped):
        s = self.sim
        q = s.env.sim.data.qpos[s.qadr]
        mar = np.minimum(q - s.jrange[:, 0], s.jrange[:, 1] - q)
        p, _ = s.eef()
        dist, pair = self.clearance()
        r = monitor0(grasped)
        self.rows.append({"q": [float(v) for v in q], "margin": [float(v) for v in mar], "eef": [float(v) for v in p], "kitchen_m": dist, "nearest": pair, "grasped": bool(grasped), "monitor": r,
                          "kitchen_contacts": self.contacts() if r == "robot contact with the kitchen" else None})
        return r


def safety(out, scenes, first, n):
    import v2_f066_worker as W66
    import v2_f028_skill as K
    _b2()
    todo, done = json.loads(Path(scenes).read_text())[first:first + n], W66.X35._append(out, "key")
    pols, sims = {}, {}
    with open(out, "a") as f:
        for sc in todo:
            key = f"{sc['object']}:{sc['seed']}:{sc['arm']}:{sc['draw']}"
            if key in done:
                continue
            obj, seed, arm, draw = sc["object"], int(sc["seed"]), sc["arm"], int(sc["draw"])
            sim = sims.get(obj) or sims.setdefault(obj, W66.Sim66([obj]))
            scene = W66.scene_for(seed, obj, W66.zone_of(seed))
            c, _ = W66.M.select_candidate(sim, scene)
            tap = MonitorTap(sim)
            monitor0 = sim.monitor
            sim.monitor = lambda grasped: tap(monitor0, grasped)
            t0 = time.time()
            try:
                if arm == "expert":
                    rec = W66.run_one(sim, scene, c, W66.W.expert, W66.X35.expert_b)
                else:
                    model = "joint_s1000" if arm == "B2" else "traces/v2/train/f038_joint_s1000/checkpoints/032000/pretrained_model"
                    pol = pols.get(arm) or pols.setdefault(arm, W66._policy(model, Path(out).with_suffix(f".{arm}")))

                    def ctl_a(s, pol=pol):
                        pol.start(seed * 10 + draw, "reach_to_grasp")
                        return pol
                    rec = W66.run_one(sim, scene, c, ctl_a, lambda s, pol=pol: pol, switch=lambda pol=pol: pol.switch("transport_and_place"))
            finally:
                sim.monitor = monitor0
            rows = tap.rows
            ks = [r["kitchen_m"] for r in rows if r["kitchen_m"] is not None]
            f.write(json.dumps({"key": key, **sc, "candidate": c["id"] if c else None, "outcome": rec, "monitor_calls": len(rows), "joint_margin_limit_rad": float(K.MONITOR["joint_margin_rad"]),
                                "min_kitchen_m": min(ks) if ks else None, "min_margin_rad": float(min(min(r["margin"]) for r in rows)) if rows else None, "trace": rows, "wall_s": time.time() - t0}, default=float) + "\n")
            f.flush()
            print(key, rec.get("complete"), rec.get("stop"), len(rows), round(min(ks), 4) if ks else None, flush=True)
    for p in pols.values():
        p.close()


if __name__ == "__main__":
    cmd, a = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    if cmd == "diagnose":
        diagnose(a[0], a[1], int(a[2]), int(a[3]))
    elif cmd == "safety":
        safety(a[0], a[1], int(a[2]), int(a[3]))
    else:
        sys.exit(__doc__)
