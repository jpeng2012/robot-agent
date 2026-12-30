#!/usr/bin/env python3
"""F041 simulator side: F040's estimate-only planner with bounded recovery from abstention (reobservation, candidate
expansion, an evaluation-only conditional fallback) and symmetry-aware handling of the camera estimate.

  python v2_f041_worker.py scan <out.jsonl> <object> <first_seed> <n> [block] [dev]     no policy: scene validity and the F040 nominal outcome at exact state; with dev, also the
                                                                                        expanded set and scripted executions of the candidates recovery would pick
  python v2_f041_worker.py run <model|none> <tasks.json> <out.jsonl> [first n] level=<L> real=<r> [corr=<percent>] [stale1] [invalid1]     recovery conditions
  python v2_f041_worker.py sym <model|none> <tasks.json> <out.jsonl> [first n] camera=<sigma_xy>,<sigma_yaw>                            camera estimate: single yaw | symmetry-aware
  model none: decisions only, nothing is executed.

Privileged simulator state is read where F040 reads it (sensor proxy, harness, diagnostics) and nowhere else. The
`diagnostic_exact` plans of a row (the planner on the exact pose) are offline labels: no decision reads them."""
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import v2_f035_worker as X35  # noqa: E402
import v2_f039_bench as B  # noqa: E402
import v2_f039_worker as W39  # noqa: E402
import v2_f040_bench as F  # noqa: E402
import v2_f040_worker as W40  # noqa: E402
import v2_f041_bench as R  # noqa: E402

_yaw = X35._yaw
DOMAIN = json.loads((ROOT / "docs/v2_f039/manifests.json").read_text())["domain"]      # F039 Gate A: supported candidate families per object


def _plans(sim, cands, est):
    return {c["id"]: sim.plan(c, est, robust=False) for c in cands} if est.valid else {}


def _lite(p):
    return {"local": p["local"]["feasible"], "nominal_ok": p["nominal_ok"], "verdicts": p["verdict"]["verdicts"], "margins": p["verdict"]["margins"]}


def observer(sim, t, level, real, corr=0.0, stale1=False, invalid1=False):
    """observe(i): the i-th observation of the sensor proxy. corr: correlation of every later observation's error with
    the first one's (0: independent, F040's proxy). stale1 / invalid1: the first observation is 5 s old / invalid
    (decision tests)."""
    def observe(i):
        est = sim.observe_object(level, t["seed"], real, F.OBS["reset"] + i)
        if corr and i > 0:
            sxy, syaw = F.LEVELS[level]
            u = corr * F.unit_noise(t["seed"], real, F.OBS["reset"]) + np.sqrt(1 - corr ** 2) * F.unit_noise(t["seed"], real, F.OBS["reset"] + i)
            pc, Rc = sim.true_pose()                                    # the sensor proxy
            est = replace(est, pos=(float(pc[0] + sxy * u[0]), float(pc[1] + sxy * u[1]), est.pos[2]), yaw=float(_yaw(Rc) + syaw * u[3]))
        if i == 0 and stale1:
            est = replace(est, stamp=est.stamp - 5.0)
        if i == 0 and invalid1:
            est = replace(est, valid=False)
        return est
    return observe


def decide_all(sim, t, cands, observe, conditions=R.CONDITIONS):
    """Every condition's outcome for one scene, the plans they rest on and the estimates used."""
    fam = t.get("families")
    obs, ests, plans, xp, lat = [], {}, {}, {}, {}
    now = lambda: float(sim.env.sim.data.time)                          # noqa: E731

    def at(n):
        if n not in ests:
            while len(obs) < n:
                obs.append(observe(len(obs)))
            ests[n] = obs[0] if n == 1 else F.fuse(obs[1 if not (obs[0].valid and now() - obs[0].stamp <= R.MAX_AGE_S) else 0:n])     # an invalid or stale first observation is not fused
            t0 = time.time()
            plans[n] = _plans(sim, cands, ests[n])
            lat[f"first_set_{n}"] = time.time() - t0
        return ests[n], plans[n]

    def expanded(n):
        if n not in xp:
            t0 = time.time()
            ex = R.expand(sim.obj, cands, fam, sim.cube_half)
            xp[n] = (ex, _plans(sim, ex, ests[n]))
            lat[f"expanded_{n}"] = time.time() - t0
        return xp[n]

    out = {}
    for cond in conditions:
        d = R.recover(cond, cands, at, expanded, now)
        if d["action"] == F.SELECT:
            pl = plans[d["n_obs"]].get(d["candidate"]) or xp[d["n_obs"]][1][d["candidate"]]
            d["hard"] = R.hard_check(pl, ests[d["n_obs"]], now())
            d["selected_expanded"] = d["candidate"] not in plans[d["n_obs"]]
        out[cond] = d
    return out, ests, plans, xp, lat


def _exact_plans(sim, t, cands):
    """Offline label: the planner on the exact object pose, first and expanded set."""
    est = sim.observe_object("L0", t["seed"], 0, 0)
    ex = R.expand(sim.obj, cands, t.get("families"), sim.cube_half)
    return {"first": {c["id"]: _lite(sim.plan(c, est, robust=False)) for c in cands}, "expanded": {c["id"]: {**_lite(sim.plan(c, est, robust=False)), "supported": c["supported"]} for c in ex}}


def run(model, tasks, out, first=0, n=None, level="L0", real=0, corr=0.0, stale1=False, invalid1=False):
    """Per task: every recovery condition's outcome and the frozen policy on each distinct selected (candidate,
    estimate). With `corr` only the reobserving conditions are decided, and only what they select after a
    reobservation is executed (the first observation is the uncorrelated run's)."""
    tasks, done = json.loads(Path(tasks).read_text())[first:None if n is None else first + n], X35._append(out, "id")
    sims, pol = {}, (W39._client(model, out) if model != "none" else None)
    conds = ["reobserve", "combined"] if corr else R.CONDITIONS
    with open(out, "a") as f:
        for t in tasks:
            if t["id"] in done:
                continue
            key = (t["object"], t.get("block_side") is not None)
            sim = sims[key] if key in sims else sims.setdefault(key, W40.SimP(*key))
            scene = W39.scene_for(t)
            r0 = W39._reset(sim, scene)
            rec = {"id": t["id"], "seed": t["seed"], "object": t["object"], "model": model, "level": level, "realization": real, "corr": corr, "valid": bool(r0["valid"] and r0["state_hash"] == t["reset_hash"]),
                   "reset_hash": r0["state_hash"], "block": r0["block"], "destination": scene["destination"]}
            if rec["valid"]:
                cands = W39.task_candidates(sim, t)
                dec, ests, plans, xp, lat = decide_all(sim, t, cands, observer(sim, t, level, real, corr, stale1, invalid1), conds)
                byid = {c["id"]: c for c in cands}
                for ex, _ in xp.values():
                    byid.update({c["id"]: c for c in ex})
                rec.update({"conditions": dec, "candidates": byid, "plans": plans, "expanded_plans": {k: v[1] for k, v in xp.items()}, "estimates": {k: {**e.record(), "error": W40._err(e, sim)} for k, e in ests.items()},
                            "planning_s": lat})
                if any(d["action"] != F.SELECT for d in dec.values()):
                    rec["diagnostic_exact"] = _exact_plans(sim, t, cands)
                todo = {(d["candidate"], d["n_obs"]) for d in dec.values() if d["action"] == F.SELECT and not (corr and d["n_obs"] == 1)}
                rec["executions"] = [] if pol is None else [{"n_obs": k, **W40.run_est(sim, pol, scene, t["seed"], byid[i], ests[k], level, real, real)} for i, k in sorted(todo, key=lambda x: (x[1], list(byid).index(x[0])))]
            f.write(json.dumps(rec, default=float) + "\n")
            f.flush()
            print(t["id"], level, real, {k: (v["action"][:3], v["candidate"], v["n_obs"], v["stage"]) for k, v in rec.get("conditions", {}).items()},
                  [(x["id"], x["n_obs"], x["skill_a"]["stable_grasp"], x.get("b", {}).get("success")) for x in rec.get("executions", [])], flush=True)
    if pol is not None:
        pol.close()


# ---------------------------------------------------------------------------------------------------------- scan
def scan(out, obj, first, n, block=False, dev=False):
    """No policy. Per seed: is the scene valid, and what does F040's nominal rule decide at exact state? (The held-out
    task lists are built from this and nothing else.) dev: also the expanded set's plans, and scripted executions (exact
    state, scripted expert) of the candidates the expansion, the conditional fallback and F039's fallback would pick."""
    sim, done = W40.SimP(obj, block), X35._append(out)
    with open(out, "a") as f:
        for seed in range(first, first + n):
            if seed in done:
                continue
            t = {"id": f"{obj}_{seed}", "seed": seed, "object": obj, "block_side": (seed // 2) % 4 if block else None, "families": DOMAIN[obj]["families"]}
            scene = W39.scene_for(t)
            rec = {"seed": seed, "object": obj, "block_side": t["block_side"], "valid": False}
            if scene["destination"] is not None:
                r0 = W39._reset(sim, scene)
                rec.update({"valid": bool(r0["valid"]), "reset_hash": r0["state_hash"], "cube_half": np.asarray(sim.half).tolist()})
            if rec["valid"]:
                cands = W39.task_candidates(sim, t)
                dec, ests, plans, xp, _ = decide_all(sim, t, cands, observer(sim, t, "L0", 0), ["nominal"] + (["expand", "cond_fallback", "f039_fallback"] if dev else []))
                rec["nominal"] = {k: dec["nominal"][k] for k in ("action", "candidate", "reason")}
                rec["first_set"] = {i: _lite(p) for i, p in plans[1].items()}
                if dev and dec["nominal"]["action"] != F.SELECT:
                    byid = {c["id"]: c for c in cands + xp[1][0]}
                    rec["expanded_set"] = {c["id"]: {**_lite(xp[1][1][c["id"]]), "supported": c["supported"]} for c in xp[1][0]}
                    rec["conditions"] = {k: {x: v[x] for x in ("action", "candidate", "reason", "stage")} for k, v in dec.items()}
                    rec["scripted"] = {}
                    for i in sorted({d["candidate"] for d in dec.values() if d["action"] == F.SELECT}):
                        s = W39.scripted_candidate(sim, scene, byid[i])
                        rec["scripted"][i] = {"stable_grasp": s.get("skill_a", {}).get("stable_grasp"), "skill_a_stop": s.get("skill_a", {}).get("stop"), "skill_b": s.get("skill_b")}
            f.write(json.dumps(rec, default=float) + "\n")
            f.flush()
    print("scan", obj, block, first, n, flush=True)


# ---------------------------------------------------------------------------------------------------------- symmetry
SYM_CONDITIONS = ["single", "sym", "sym_reobs"]


def sym_decisions(sim, cands, sigma):
    """The camera estimate handled three ways. single: F040's estimator (one yaw, the footprint's symmetry taken from
    the exact known dimensions). sym: the fitted yaw as an equivalence class under the symmetry the estimator can
    resolve; each hypothesis's world hand goals and object turn; the hypotheses consistent with the task; a decision
    only if exactly one is. sym_reobs: the same with bounded reobservation when more than one is. `*_noprior`: the same
    without the task's turn limit (decision tests; never executed). No simulator object pose enters."""
    now = lambda: float(sim.env.sim.data.time)                          # noqa: E731
    default = cands[0]["id"]
    e1, info = W40.camera_estimate(sim, sigma)
    order = R.symmetry_order(e1.shape, e1.half_extents)
    ests, plans, out = {"single": e1}, {}, {}
    rec = {"camera": info, "order": order, "fit_yaw": e1.yaw}

    def nominal(key):
        if key not in plans:
            plans[key] = _plans(sim, cands, ests[key])
        d = R._nominal(cands, plans[key], ests[key], now(), default)
        if d["action"] == F.SELECT:
            d["hard"] = R.hard_check(plans[key][d["candidate"]], ests[key], now())
        return {**d, "estimate": key, "requests": 0}
    out["single"] = nominal("single")
    if not e1.valid:
        return {**{k: out["single"] for k in SYM_CONDITIONS}}, ests, plans, rec
    hyps = R.yaw_hypotheses(e1.yaw, order)
    goals = []
    for h in hyps:
        with sim.believing(replace(e1, yaw=h)):
            goals.append([sim.cand_goal(c) for c in cands])
    rec.update({"hypotheses": hyps, "grasps": R.distinct_grasps(goals), "candidate_goals_per_hypothesis": len(cands)})
    for tag, turn in (("", R.K35.DEST_YAW), ("_noprior", None)):
        res = R.resolve(hyps, sim.yaw_goal, turn)
        rec["resolution" + tag] = res
        if res["outcome"] == "resolved":
            key = "sym" + tag
            ests[key] = replace(e1, yaw=res["consistent"][0], source="camera+symmetry")
            out["sym" + tag] = out["sym_reobs" + tag] = nominal(key)
        else:
            reason = R.AMBIGUOUS if res["outcome"] == "ambiguous" else F.INVALID
            out["sym" + tag] = {"action": F.ABSTAIN, "candidate": None, "reason": reason, "estimate": None, "requests": 0}
            n, same = 1, True
            while res["outcome"] == "ambiguous" and n < R.MAX_OBSERVATIONS:     # a fresh image of the same static scene from the same cameras
                n += 1
                e2, _ = W40.camera_estimate(sim, sigma)
                same = same and bool(np.allclose(e2.pos, e1.pos, atol=1e-9) and abs(e2.yaw - e1.yaw) < 1e-9)
            out["sym_reobs" + tag] = {"action": F.ABSTAIN, "candidate": None, "reason": reason, "estimate": None, "requests": n - 1, "reobservations_identical": same}
    return out, ests, plans, rec


def sym(model, tasks, out, first=0, n=None, camera=(0.0, 0.0)):
    tasks, done = json.loads(Path(tasks).read_text())[first:None if n is None else first + n], X35._append(out, "id")
    sims, pol = {}, (W39._client(model, out) if model != "none" else None)
    with open(out, "a") as f:
        for t in tasks:
            if t["id"] in done:
                continue
            key = (t["object"], t.get("block_side") is not None)
            sim = sims[key] if key in sims else sims.setdefault(key, W40.SimP(*key))
            scene = W39.scene_for(t)
            r0 = W39._reset(sim, scene)
            rec = {"id": t["id"], "seed": t["seed"], "object": t["object"], "model": model, "estimator": "camera", "valid": bool(r0["valid"] and r0["state_hash"] == t["reset_hash"]), "reset_hash": r0["state_hash"],
                   "block": r0["block"], "destination": scene["destination"], "half_extents": np.asarray(sim.half).tolist()}
            if rec["valid"]:
                cands = W39.task_candidates(sim, t)
                t0 = time.time()
                dec, ests, plans, info = sym_decisions(sim, cands, camera)
                byid = {c["id"]: c for c in cands}
                rec.update({"conditions": dec, "symmetry": info, "plans": plans, "estimates": {k: {**e.record(), "error": W40._err(e, sim)} for k, e in ests.items()}, "planning_s": time.time() - t0})
                todo = {(dec[k]["candidate"], dec[k]["estimate"]) for k in SYM_CONDITIONS if dec[k]["action"] == F.SELECT}
                same = "sym" in ests and abs(ests["sym"].yaw - ests["single"].yaw) < 1e-9          # the two estimates coincide: one execution serves both
                if same:
                    todo = {(i, "single") for i, _ in todo}
                rec["estimates_identical"] = bool(same)
                rec["executions"] = [] if pol is None else [{"estimate_key": k, **W40.run_est(sim, pol, scene, t["seed"], byid[i], ests[k], "L0", 0, 0, camera=True)} for i, k in sorted(todo)]
            f.write(json.dumps(rec, default=float) + "\n")
            f.flush()
            print(t["id"], {k: (v["action"][:3], v["candidate"], v.get("estimate")) for k, v in rec.get("conditions", {}).items()},
                  [(x["id"], x["estimate_key"], x["skill_a"]["stable_grasp"], x.get("b", {}).get("success")) for x in rec.get("executions", [])], flush=True)
    if pol is not None:
        pol.close()


if __name__ == "__main__":
    cmd, a = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    kw = dict(x.split("=") for x in a if "=" in x)
    flags = [x for x in a if x in ("block", "dev", "stale1", "invalid1")]
    a = [x for x in a if "=" not in x and x not in flags]
    if cmd == "scan":
        scan(a[0], a[1], int(a[2]), int(a[3]), "block" in flags, "dev" in flags)
    elif cmd == "run":
        run(a[0], a[1], a[2], *map(int, a[3:5]), level=kw.get("level", "L0"), real=int(kw.get("real", 0)), corr=int(kw.get("corr", 0)) / 100, stale1="stale1" in flags, invalid1="invalid1" in flags)
    elif cmd == "sym":
        sym(a[0], a[1], a[2], *map(int, a[3:5]), camera=tuple(float(x) for x in kw["camera"].split(",")))
    else:
        sys.exit(__doc__)
