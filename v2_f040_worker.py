#!/usr/bin/env python3
"""F040 simulator side: F039's benchmark with a perception boundary. Candidate generation, transition planning, both
skill requests and the handoff verification read a StateEstimate (v2_f040_bench) and never the simulator's object pose.

  python v2_f040_worker.py leak <out.json> <object> <first_seed> <n> [block]          Gate A: decisions do not change when the true object moves under a fixed estimate (no policy)
  python v2_f040_worker.py camera <out.jsonl> <object> <first_seed> <n>               camera estimator against the true pose (no policy)
  python v2_f040_worker.py run <model> <tasks.json> <out.jsonl> [first n] level=<L> real=<r> [all] [stale] [scale=<percent>] [camera=<sigma_xy>,<sigma_yaw>]

Privileged simulator state is read in three kinds of place only, none of them a decision:
  observe_object()   the controlled sensor proxy (true pose + noise) - the estimate is its only output
  the harness        monitors, stable-grasp predicate, success checks, scripted oracle (unchanged from F028-F039)
  diagnostics        estimation errors and true in-hand poses written to the record for offline scoring
Known to the planner without estimation: table height, obstacle pose and size, object identity and dimensions, the
robot's own joint state, and pad contact."""
import json
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import v2_f028_skill as K  # noqa: E402
import v2_f035_skill as K35  # noqa: E402
import v2_f035_worker as X35  # noqa: E402
import v2_f036_compose as C  # noqa: E402
import v2_f036_worker as X36  # noqa: E402
import v2_f037_select as S37  # noqa: E402
import v2_f039_bench as B  # noqa: E402
import v2_f039_worker as W39  # noqa: E402
import v2_f040_bench as F  # noqa: E402

_yaw = X35._yaw


class SimP(W39.SimG):
    """F039's simulator behind a perception boundary: inside `believing(est)` the object pose every inherited planning
    method reads is the estimate's."""
    belief = None

    def cube(self):
        return (self.belief[0].copy(), self.belief[1].copy()) if self.belief is not None else super().cube()

    def true_pose(self):
        """Simulator ground truth. Harness, sensor proxy and diagnostics only."""
        return W39.SimG.cube(self)

    @contextmanager
    def believing(self, est):
        assert est.valid and self.belief is None
        rest = self.rest_z
        self.belief, self.rest_z = est.pose(), float(self.table_z + est.half_extents[2])     # resting height from known geometry
        try:
            yield
        finally:
            self.belief, self.rest_z = None, rest

    # ------------------------------------------------------------------------------------------------------ perception
    def observe_object(self, level, seed, realization, obs_index, on_table=True, scale=1.0):
        """The controlled sensor proxy: the one online reader of the true object pose."""
        pc, Rc = self.true_pose()
        return F.proxy_estimate(pc, _yaw(Rc), self.obj, level, seed, realization, obs_index, self.env.sim.data.time, on_table_z=float(self.table_z + self.half[2]) if on_table else None,
                                reported_scale=scale, cube_half=self.cube_half)

    # ------------------------------------------------------------------------------------------------------ requests
    def begin_est(self, c, est):
        """The Skill A request for candidate `c` at the ESTIMATED object pose."""
        with self.believing(est):
            gp, gR = self.cand_goal(c)
        gpb, gRb = K.to_base(gp, gR, self.base_pose())
        self.cube0 = self.true_pose()[0]                                # harness: the monitor's 'object disturbed before the grasp' reference
        self.subgoal = K.make_subgoal("reach_to_grasp", ee_pos=gpb, ee_R=gRb, object_ref="cube")
        self.goal_world = (gp, gR)

    def begin_place_est(self, est):
        """The Skill B request (F036's construction) with the held object at the ESTIMATED pose."""
        with self.believing(est):
            return self.begin_place()

    # ------------------------------------------------------------------------------------------------------ geometry
    def _place_qs(self, hand, release, q0=None):
        wps, qs, q = S37.place_waypoints(hand, release), [], q0
        for wp in wps:
            q = np.asarray(self.ik_chain([wp], q, iters=S37.IK_ITERS, null=S37.IK_NULL, mass=True, tol=S37.IK_TOL)["q_end"])
            qs.append(q)
        return wps, qs

    def _block_clear(self, wps, qs, in_hand, finger, moved=None):
        """Smallest distance of the robot and the held object to the obstacle at the two waypoints near the destination
        (above the release pose; the release pose, fingers closed and open). moved: the obstacle's pose as seen from a
        hand that is displaced from these waypoints (position, rotation) - None: where it stands."""
        import mujoco
        out = []
        for i in (1, 2):
            wp = wps[i]
            for f in ([finger] if i == 1 else [finger, K.FINGER_OPEN_M]):
                m, d = self._scratch(qs[i], f, (wp[0] + wp[1] @ in_hand[0], wp[1] @ in_hand[1]))
                if moved is not None:
                    d.mocap_pos[self.block_mocap] = moved[0]
                    mujoco.mju_mat2Quat(d.mocap_quat[self.block_mocap], np.asarray(moved[1], float).reshape(-1))
                    mujoco.mj_kinematics(m, d)
                out.append(min(self._distance(m, d, self.robot_gids, [self.block_gid]), self._distance(m, d, self.obj_gids, [self.block_gid])))
        return float(min(out))

    def _block_pose(self):
        d = self.env.sim.data
        return d.mocap_pos[self.block_mocap].copy(), K.rz(self.block["yaw"])

    # ------------------------------------------------------------------------------------------------------ selection
    def plan(self, c, est, robust=True):
        """Everything the strategies need for candidate `c` from the estimate alone: F039's local check and evaluator on
        the estimate as if exact, and the pass / fail of the candidate at each extreme pose of the uncertainty region
        and at each sampled plausible pose.
        One plausible pose is a pair of errors: e (this estimate against the truth, which decides whether the grasp
        still takes the object and how it then sits in the hand) and e2 (the handoff estimate's error, which displaces
        the release). Both use the estimate's reported sigma. The joint solution of the nominal place waypoints is
        reused; a displaced release is represented by moving the obstacle the other way."""
        with self.believing(est):
            p = self.predict(c)
            g = self.cand_goal(c)
            rel = self.release_pose(g)
        p["verdict"] = B.evaluate(p["state"], p["checks"], self.obj, cube_half=self.cube_half)
        out = {"local": p["local"], "verdict": p["verdict"], "plan": p["plan"], "nominal_ok": bool(p["local"]["feasible"] and p["verdict"]["feasible"]), "goal": W39.goal_dict(g)}
        if not (robust and out["nominal_ok"]) or est.sigma_xy == 0:
            out.update({"region_ok": out["nominal_ok"], "p": float(out["nominal_ok"]), "robust_detail": None})
            return out
        cl = g[1] @ self.close_hand
        geo = None
        if self.block is not None:
            qg = self.ik_chain(S37.grasp_waypoints(g), iters=S37.IK_ITERS, null=S37.IK_NULL, mass=True, tol=S37.IK_TOL)["q_end"]
            geo = self._place_qs(g, rel, np.asarray(qg))
        finger = B.grasp_width(self.obj, c, self.cube_half) / 2
        centre = np.array([self.dest["xy"][0], self.dest["xy"][1], self.table_z + est.half_extents[2]])
        pc_est, clh = np.asarray(est.pos, float), np.array([cl[0], cl[1], 0.0]) / max(np.hypot(cl[0], cl[1]), 1e-12)
        wh = np.array([-clh[1], clh[0], 0.0])

        def one(e, e2):
            gr = F.grasp_ok(self.obj, c, e, est.yaw, cl, self.cube_half)
            pc_true = pc_est - np.array([e[0], e[1], 0.0]) + clh * gr["lateral_m"]          # centred between the pads by the closing fingers
            yaw_true = est.yaw - e[2]
            e2c = wh * float(np.array([e2[0], e2[1], 0.0]) @ wh)                            # the handoff estimate after the grasp constraint: error along the pad line only
            res = {"grasp": gr["ok"], "placement": F.placement_ok([e2c[0], e2c[1], e2[2]], self.dest["radius_m"]), "clearance": True, "clearance_m": None}
            if geo is not None and gr["ok"]:
                in_hand = (g[1].T @ (pc_true - g[0]), g[1].T @ K.rz(yaw_true))
                Dk = K.rz(self.yaw_goal - (yaw_true + e2[2]))
                gk, Rk = centre + Dk @ (g[0] - (pc_true + e2c)), Dk @ g[1]                   # the release pose the handoff estimate would give
                Q = Rk @ rel[1].T
                bp, bR = self._block_pose()
                res["clearance_m"] = self._block_clear(geo[0], geo[1], in_hand, finger, (rel[0] + Q.T @ (bp - gk), Q.T @ bR))
                res["clearance"] = bool(res["clearance_m"] >= B.CLEAR_MIN_M)
            res["ok"] = bool(res["grasp"] and res["placement"] and res["clearance"])
            return res
        reg = [one(e, e) for e in F.region_errors(est)]
        es = F.error_samples(est, 2 * F.N_SAMPLES)
        smp = [one(es[2 * k], es[2 * k + 1]) for k in range(F.N_SAMPLES)]
        fails = lambda rs: {k: int(sum(not r[k] for r in rs)) for k in ("grasp", "placement", "clearance")}   # noqa: E731
        out.update({"region_ok": bool(all(r["ok"] for r in reg)), "p": float(np.mean([r["ok"] for r in smp])), "robust_detail": {"region_fails": fails(reg), "sample_fails": fails(smp)}})
        return out

    def plan_all(self, cands, est):
        return {c["id"]: self.plan(c, est) for c in cands}

    # ------------------------------------------------------------------------------------------------------ handoff
    def online_state(self):
        """What the robot itself senses at the handoff: joints, fingers, pad contact, its own monitor."""
        env, d = self.env, self.env.sim.data
        q = d.qpos[self.qadr]
        return {"pad_contact": [bool(env.check_contact(pad, env.cube.contact_geoms)) for pad in self.pads], "joint_margin_rad": np.minimum(q - self.jrange[:, 0], self.jrange[:, 1] - q).tolist(),
                "joint_speed_max_rad_s": float(np.abs(d.qvel[self.vadr]).max()), "finger_speed_m_s": float(np.abs(d.qvel[self.finger_vadr]).max()), "finger_m": float(np.abs(d.qpos[self.fadr]).mean()),
                "monitor": self.monitor(True)}

    def handoff(self, c, est0, est_h):
        """After Skill A: the Skill B request from the handoff estimate `est_h`, F039's evaluator on the estimated
        handoff state, the sampled feasibility over the estimate's uncertainty, and the two verification decisions.
        est0 (the estimate Skill A was planned on) is used only for where the request expected the object in the hand."""
        p, R = self.eef()
        self.begin_place_est(est_h)
        rel = self.goal_world_b
        pc, Rc = est_h.pose()
        in_hand = (R.T @ (pc - p), R.T @ Rc)
        online = self.online_state()
        finger = online["finger_m"]
        chain = self.chain([("place", (p, R), rel)])
        checks = {"chain": {k: chain[k] for k in ("converged", "min_joint_margin_rad")}, "release_pos": rel[0].tolist(), "clearance_m": self.place_clearance((p, R), rel, in_hand, finger)}
        nominal = B.evaluate({"source": "predicted", "lever_m": 0.0}, checks, self.obj, cube_half=self.cube_half)
        cl = R @ self.close_hand
        clh = np.array([cl[0], cl[1], 0.0]) / max(np.hypot(cl[0], cl[1]), 1e-12)
        wh = np.array([-clh[1], clh[0], 0.0])
        gp, gR = self.goal_world
        plan_in = gR.T @ (np.asarray(est0.pos, float) - gp)
        diff = R @ in_hand[0] - gR @ plan_in
        online.update({"expected_finger_m": B.grasp_width(self.obj, c, self.cube_half) / 2, "in_hand_m": float(np.linalg.norm(diff - clh * (diff @ clh)))})
        geo = self._place_qs((p, R), rel) if self.block is not None else None
        oks = []
        for e in F.error_samples(est_h, F.N_SAMPLES, key=1):
            ec = wh * float(np.array([e[0], e[1], 0.0]) @ wh)
            ok = F.placement_ok([ec[0], ec[1], e[2]], self.dest["radius_m"])
            if ok and geo is not None:
                ok = self._block_clear(geo[0], geo[1], (R.T @ (pc - ec - p), R.T @ K.rz(est_h.yaw - e[2])), finger) >= B.CLEAR_MIN_M
            oks.append(bool(ok))
        prob = float(np.mean(oks)) if est_h.sigma_xy > 0 else float(nominal["feasible"])
        return {"estimate": est_h.record(), "online": online, "checks": checks, "nominal": {k: nominal[k] for k in ("feasible", "failed", "verdicts", "score")}, "p": prob,
                "verify": {"nominal": F.verify(online, nominal), "sampled": F.verify(online, nominal, prob)}}


# ---------------------------------------------------------------------------------------------------------- diagnostics
def _err(est, sim):
    """Estimate minus truth (offline scoring only)."""
    pc, Rc = sim.true_pose()
    return {"xy_m": float(np.hypot(est.pos[0] - pc[0], est.pos[1] - pc[1])), "dx_m": float(est.pos[0] - pc[0]), "dy_m": float(est.pos[1] - pc[1]), "dz_m": float(est.pos[2] - pc[2]),
            "yaw_rad": float((est.yaw - _yaw(Rc) + np.pi) % (2 * np.pi) - np.pi)}


def _b(sim, pol, c1):
    pol.calls = c1
    o, _ = sim.run_place(pol)
    return {**W39._b_record(o), "inferences": pol.calls - c1, "request_violations": C.request_violations(pol.sent, "transport_and_place")}


def run_est(sim, pol, scene, seed, c, est0, level, real, trial, stale=False, scale=1.0, camera=False):
    """Learned Skill A to candidate `c` at the estimate `est0`; the handoff estimate (a fresh observation fused with
    est0 and corrected by the grasp constraint; with the camera estimator, whose view of a held object is blocked, est0
    corrected by the grasp constraint); the Skill B request from it and the verification decisions; learned Skill B
    whatever they say (so that they can be scored). Then, from the same handoff state restored by replay: with `stale`, learned Skill B on a
    request made from est0 alone (no handoff observation); and the scripted Skill B on the privileged request (the
    independent check that the physical state allows the placement)."""
    r0 = W39._reset(sim, scene)
    rec = {"id": c["id"], "family": c["family"], "valid": r0["valid"], "reset_hash": r0["state_hash"], "estimate": est0.record(), "estimate_error": _err(est0, sim)}
    if not r0["valid"]:
        return rec
    ideal = W39.SimG.cand_goal(sim, c)                                  # diagnostics: the goal the true pose would give
    sim.begin_est(c, est0)
    gp, gR = sim.goal_world
    rec.update({"goal": W39.goal_dict(sim.goal_world), "goal_error": {"pos_m": float(np.linalg.norm(gp - ideal[0])), "rot_rad": float(np.linalg.norm(K.mat_to_rotvec(gR @ ideal[1].T)))}})
    pol.start(seed, "reach_to_grasp")
    pol.calls = c0 = B.TRIAL_SEED_STRIDE * trial
    t0 = time.time()
    a, _ = sim.run_grasp(pol)
    a.update({"inferences": pol.calls - c0, "request_violations": C.request_violations(pol.sent, "reach_to_grasp")})
    rec["skill_a"] = a
    if a["stable_grasp"]:
        acts, gw = list(sim.log), sim.goal_world
        rec["pending_actions_discarded"] = pol.switch("transport_and_place")
        c1 = pol.calls
        p, R = sim.eef()
        pc, Rc = sim.true_pose()
        cl = R @ sim.close_hand
        rec["handoff_truth"] = {"object_in_hand_m": (R.T @ (pc - p)).tolist(), "object_yaw": _yaw(Rc), "hand_pos": p.tolist(), "hand_yaw": _yaw(R), "stale_error": _err(est0, sim),
                                "stale_constrained_error": _err(F.grasp_constrain(est0, p, cl), sim)}
        if camera:
            est_h = F.grasp_constrain(est0, p, cl)
        else:
            raw = sim.observe_object(level, seed, real, F.OBS["handoff"], on_table=False, scale=scale)
            est_h = F.grasp_constrain(F.fuse([est0, raw]), p, cl)
            rec["handoff_truth"].update({"fresh_error": _err(raw, sim), "fresh_constrained_error": _err(F.grasp_constrain(raw, p, cl), sim)})
        rec["handoff_truth"]["used_error"] = _err(est_h, sim)
        rec["handoff"] = sim.handoff(c, est0, est_h)
        rec["b"] = _b(sim, pol, c1)
        if stale:
            ok = sim.restore(acts, a["state_hash"])
            sim.goal_world = gw
            rec["stale"] = {"restore_identical": ok}
            if ok:
                pol.switch("transport_and_place")
                sim.begin_place_est(est0)
                rec["stale"]["b"] = _b(sim, pol, c1)
        rec["oracle_restore_identical"] = sim.restore(acts, a["state_hash"])
        sim.goal_world = gw
        if rec["oracle_restore_identical"]:
            sim.begin_place()                                           # privileged request: offline label only
            o = X36.oracle(sim)
            rec["oracle"] = {"success": o["success"], "reason": o["reason"], "steps": o["steps"]}
    rec.update({"inference_s": float(np.sum(pol.inference_s)), "wall_s": time.time() - t0})
    return rec


def decisions(sim, cands, observe, strategies=F.STRATEGIES):
    """Every strategy's outcome for one scene. observe(i): the i-th observation (0 first). Returns the outcomes, the
    plans they rest on, and the estimates used (one per number of fused observations)."""
    default = cands[0]["id"]
    obs, ests, plans, out, lat = [observe(0)], {}, {}, {}, {}

    def at(n):
        if n not in ests:
            while len(obs) < n:
                obs.append(observe(len(obs)))
            ests[n] = obs[0] if n == 1 else F.fuse(obs[:n])
            t0 = time.time()
            plans[n] = sim.plan_all(cands, ests[n]) if ests[n].valid else {}
            lat[n] = time.time() - t0
        return ests[n], plans[n]

    def dec(strategy, n):
        est, pl = at(n)
        d = F.decide(strategy, cands, default, {i: x["nominal_ok"] for i, x in pl.items()}, {i: x["verdict"]["score"] for i, x in pl.items()}, {i: x["region_ok"] for i, x in pl.items()},
                     {i: x["p"] for i, x in pl.items()}, valid=est.valid, n_obs=n)
        return {**d, "n_obs": n}
    for s in strategies:
        n, trail = 1, []
        d = dec(s, n)
        while d["action"] == F.REOBSERVE:
            trail.append(d)
            n += 1
            d = dec(s, n)
        out[s] = {**d, "requests": len(trail), "trail": trail}
    return out, plans, ests, lat


def run(model, tasks, out, first=0, n=None, level="L0", real=0, measure_all=False, stale=False, scale=1.0, camera=None):
    """Per task: the reset observation(s), every strategy's outcome, and the frozen policy on each distinct selected
    (candidate, estimate) - with `measure_all`, on every candidate that is locally feasible on the estimate.
    camera: (sigma_xy, sigma_yaw) reported with the camera estimate; the scene is static, so a second image adds
    nothing and the reobservation strategy is left out."""
    tasks, done = json.loads(Path(tasks).read_text())[first:None if n is None else first + n], X35._append(out, "id")
    sims, pol = {}, W39._client(model, out)
    with open(out, "a") as f:
        for t in tasks:
            if t["id"] in done:
                continue
            key = (t["object"], t.get("block_side") is not None)
            sim = sims[key] if key in sims else sims.setdefault(key, SimP(*key))
            scene = W39.scene_for(t)
            r0 = W39._reset(sim, scene)
            rec = {"id": t["id"], "seed": t["seed"], "object": t["object"], "model": model, "level": level, "realization": real, "reported_scale": scale, "estimator": "camera" if camera else "proxy",
                   "valid": bool(r0["valid"] and r0["state_hash"] == t["reset_hash"]), "reset_hash": r0["state_hash"], "block": r0["block"], "destination": scene["destination"]}
            if rec["valid"]:
                cands = W39.task_candidates(sim, t)
                observe = (lambda i: camera_estimate(sim, camera)[0]) if camera else (lambda i: sim.observe_object(level, t["seed"], real, F.OBS["reset"] + i, scale=scale))
                dec, plans, ests, lat = decisions(sim, cands, observe, [x for x in F.STRATEGIES if not (camera and x.endswith("_reobs"))])
                rec.update({"decisions": dec, "plans": plans, "estimates": {k: {**e.record(), "error": _err(e, sim)} for k, e in ests.items()}, "planning_s": lat})
                todo = {(d["candidate"], d["n_obs"]) for d in dec.values() if d["action"] == F.SELECT}
                if measure_all:
                    todo |= {(i, 1) for i, x in plans[1].items() if x["local"]["feasible"]}
                nominal = (dec["nominal"]["candidate"], 1)
                if not ests[1].valid:
                    todo = set()
                byid = {c["id"]: c for c in cands}
                rec["executions"] = [{"n_obs": k, **run_est(sim, pol, scene, t["seed"], byid[i], ests[k], level, real, real, stale=stale and (i, k) == nominal, scale=scale, camera=bool(camera))}
                                     for i, k in sorted(todo, key=lambda x: (x[1], [c["id"] for c in cands].index(x[0])))]
            f.write(json.dumps(rec, default=float) + "\n")
            f.flush()
            print(t["id"], level, real, {k: (v["action"][:3], v["candidate"], v["n_obs"]) for k, v in rec.get("decisions", {}).items()},
                  [(x["id"], x["n_obs"], x["skill_a"]["stable_grasp"], x.get("b", {}).get("success")) for x in rec.get("executions", [])], flush=True)
    pol.close()


# ---------------------------------------------------------------------------------------------------------- Gate A
def leak(out, obj, first, n, block=False):
    """No policy. For each scene: every decision the estimate path makes (candidate goals, plans, strategy outcomes,
    the Skill A request, the Skill B request and handoff checks) is computed twice - with the object where the scene
    puts it, and with the TRUE object moved 30 mm and 20 degrees - from the same estimate. Any difference is a leak.
    Negative control: F039's privileged prediction must change under the same move."""
    sim, rows = SimP(obj, block), []
    for seed in range(first, first + n):
        scene = B.sample_scene(seed, obj, (seed // 2) % 4 if block else None)
        if scene["destination"] is None or not W39._reset(sim, scene)["valid"]:
            continue
        sim.env.sim.forward()                                           # kinematics at the current joints before both snapshots (moving the object below calls it too)
        est = sim.observe_object("L2", seed, 0, 0)
        est_h = sim.observe_object("L2", seed, 0, F.OBS["handoff"], on_table=False)
        cands = sim.candidates()

        def snapshot():
            dec, plans, _, _ = decisions(sim, cands, lambda i: est)
            sim.begin_est(cands[0], est)
            a = sim.subgoal["ee_pos"].tolist(), sim.subgoal["ee_R"].tolist()
            h = sim.handoff(cands[0], est, est_h)
            h["online"].pop("pad_contact")                              # tactile: follows the true object by definition
            b = {k: np.asarray(v).tolist() for k, v in sim.subgoal.items() if isinstance(v, np.ndarray)}
            return json.dumps({"dec": dec, "plans": plans, "a": a, "handoff": h, "b": b}, default=float, sort_keys=True)
        priv = lambda: json.dumps(W39._predictions(sim, scene, cands[:1], blind=False), default=float, sort_keys=True)   # noqa: E731  negative control: F039's privileged path
        s0, c0 = snapshot(), priv()
        d = sim.env.sim.data
        pc, Rc = sim.true_pose()
        y = _yaw(Rc) + np.radians(20.0)
        d.set_joint_qpos(sim.cube_joint, np.array([pc[0] + 0.03, pc[1] - 0.03, pc[2], np.cos(y / 2), 0, 0, np.sin(y / 2)]))
        sim.env.sim.forward()
        moved = float(np.linalg.norm(sim.true_pose()[0] - pc))
        s1 = snapshot()
        rows.append({"seed": seed, "true_object_moved_m": moved, "identical": s0 == s1, "bytes_compared": len(s0), "privileged_path_changed": c0 != priv()})
    res = {"object": obj, "obstacle": bool(block), "scenes": len(rows), "identical": int(sum(r["identical"] for r in rows)), "control_changed": int(sum(r["privileged_path_changed"] for r in rows)), "rows": rows}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=1) + "\n")
    print("leak", obj, block, res["scenes"], res["identical"], res["control_changed"], flush=True)


# ---------------------------------------------------------------------------------------------------------- camera
CAMERA_VIEWS = ("birdview", "agentview", "sideview")
CAMERA_HW = (480, 480)


def object_points(sim):
    """World-frame points on the object from the depth images of the scene cameras. The object's pixels are taken
    from the simulator's segmentation rendering (a privileged annotation: no segmentation is learned or estimated)."""
    import mujoco
    m, d = sim.env.sim.model._model, sim.env.sim.data._data
    if getattr(sim, "_renderer", None) is None:
        sim._renderer = mujoco.Renderer(m, *CAMERA_HW)
        sim._obj_geoms = np.nonzero(m.geom_bodyid == sim.cube_bid)[0]
    r, pts = sim._renderer, []
    for cam in CAMERA_VIEWS:
        r.update_scene(d, camera=cam)
        r.enable_depth_rendering()
        dep = r.render().copy()
        r.disable_depth_rendering()
        r.enable_segmentation_rendering()
        seg = r.render().copy()
        r.disable_segmentation_rendering()
        mask = np.isin(seg[..., 0], sim._obj_geoms) & (seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM))
        v, u = np.nonzero(mask)
        cid = m.camera(cam).id
        f = 0.5 * CAMERA_HW[0] / np.tan(np.radians(m.cam_fovy[cid]) / 2)
        z = dep[v, u]
        pc = np.stack([(u - (CAMERA_HW[1] - 1) / 2) / f * z, -(v - (CAMERA_HW[0] - 1) / 2) / f * z, -z], 1)
        pts.append(pc @ d.cam_xmat[cid].reshape(3, 3).T + d.cam_xpos[cid])
    return np.concatenate(pts)


def camera_estimate(sim, sigma=(0.0, 0.0), yaw_target=None):
    """Object pose from depth: the top-face points (within TOP_BAND_M of the known top height) fitted with the known
    footprint. No simulator object pose enters. The yaw of a symmetric footprint is returned on the branch nearest
    `yaw_target` (the task's goal yaw: the task turns the object by at most 30 degrees)."""
    half = sim.half
    shape = B.OBJECTS[sim.obj]["shape"]
    pts = object_points(sim)
    top = pts[np.abs(pts[:, 2] - (sim.table_z + 2 * half[2])) <= F.TOP_BAND_M]
    ok = len(top) >= F.CAMERA_MIN_POINTS
    c, yaw = F.fit_top(top[:, :2], shape, half) if ok else (np.zeros(2), None)
    period = F.yaw_period(shape, half)
    target = sim.yaw_goal if yaw_target is None else yaw_target
    yaw = F.nearest_branch(0.0 if yaw is None else yaw, target, period)
    return F.StateEstimate(sim.obj, (float(c[0]), float(c[1]), float(sim.table_z + half[2])), yaw, sigma[0], sigma[1], tuple(half), shape, float(sim.env.sim.data.time), bool(ok), "camera"), {"points": int(len(pts)), "top_points": int(len(top))}


def camera(out, obj, first, n):
    """No policy. The camera estimate at reset against the true pose (yaw error modulo the footprint's symmetry)."""
    sim, done = SimP(obj, False), X35._append(out)
    period = F.yaw_period(B.OBJECTS[obj]["shape"], sim.half)
    with open(out, "a") as f:
        for seed in range(first, first + n):
            if seed in done:
                continue
            scene = B.sample_scene(seed, obj)
            rec = {"seed": seed, "object": obj, "valid": False}
            if scene["destination"] is not None and W39._reset(sim, scene)["valid"]:
                t0 = time.time()
                est, info = camera_estimate(sim)
                e = _err(est, sim)
                e["yaw_mod_symmetry_rad"] = None if period == 0 else float((e["yaw_rad"] + period / 2) % period - period / 2)
                rec.update({"valid": True, "estimate_valid": est.valid, "error": e, "latency_s": time.time() - t0, **info})
            f.write(json.dumps(rec, default=float) + "\n")
            f.flush()
    print("camera", obj, first, n, flush=True)


if __name__ == "__main__":
    cmd, a = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    kw = dict(x.split("=") for x in a if "=" in x)
    flags = [x for x in a if x in ("block", "all", "stale")]
    a = [x for x in a if "=" not in x and x not in flags]
    if cmd == "camera":
        camera(a[0], a[1], int(a[2]), int(a[3]))
    elif cmd == "leak":
        leak(a[0], a[1], int(a[2]), int(a[3]), "block" in flags)
    elif cmd == "run":
        run(a[0], a[1], a[2], *map(int, a[3:5]), level=kw.get("level", "L0"), real=int(kw.get("real", 0)), measure_all="all" in flags, stale="stale" in flags, scale=int(kw.get("scale", 100)) / 100,
            camera=tuple(float(x) for x in kw["camera"].split(",")) if "camera" in kw else None)
    else:
        sys.exit(__doc__)
