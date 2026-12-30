#!/usr/bin/env python3
"""F032 simulator harness (simulator environment's Python): drawer reach-to-grasp demonstrations and evaluations with
F028's skill loop and F029's drawer binding, both unchanged.

  python v2_f032_worker.py prepare <seed> [force]              frozen planner from reset to its verified grasp; skill-entry snapshot stored
  python v2_f032_worker.py collect <first> <n> [pilot]         expert demonstrations on the training scenes [first, first+n)
  python v2_f032_worker.py control <first_seed> <n>            familiar-context demonstrations (F031's collector, F032 directory)
  python v2_f032_worker.py e3_expert <first> <n> <out.jsonl>   scripted expert on the eligible E3 scenes (reference, no images)
  python v2_f032_worker.py e4_eligibility <first> <n> <out.jsonl>
  python v2_f032_worker.py e3_runs <s1000|s2000> <first> <n> <out.jsonl>
  python v2_f032_worker.py e4_runs <s1000|s2000> <first> <n> <out.jsonl>
  python v2_f032_worker.py stack <e1|e2> <first> <n> <out.jsonl> <models>      F031's Stack harness with the F032 checkpoints
  python v2_f032_worker.py dev_rollout <seed> <checkpoint> <out.json>          one closed-loop run on a scene (pilot checks)

Scene preparation is F029's drawer mechanism (v2_f029_worker.drawer) with two differences. (1) The planner phases are
read online from the planner's own per-step observation call instead of from a recorded episode, so that seeds
without a recording can be used; for recorded scenes the step indices are checked against the recording. (2) The
skill-entry snapshot (MuJoCo integration state, controller internals, monitor references, goal) is stored and restored
in later processes; every restore must reproduce the stored fingerprint.

The scripted expert, the skill loop, the observation, the subgoal vector and the outcome rule are F028's; the monitor
is the frozen V1 rollout monitor with its thresholds; the hold test is F029's. Privileged state is used by the harness
only (goal, completion, scoring)."""
import importlib.util
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import v2_f028_skill as K  # noqa: E402
import v2_f028_worker as W  # noqa: E402
import v2_f029_transfer as T  # noqa: E402
import v2_f029_worker as W9  # noqa: E402
import v2_f032_stage3 as P  # noqa: E402

DS = W.DS
_FROZEN = {}


def frozen():
    if not _FROZEN:
        spec = importlib.util.spec_from_file_location("v2_f018_worker", ROOT / "v2_f018_worker.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _FROZEN.update({"F18": mod, "F17": mod.F17, "R": mod.R, "C": mod.C})
    return _FROZEN["F18"], _FROZEN["F17"], _FROZEN["R"], _FROZEN["C"]


def _angle(R):
    return float(np.linalg.norm(K.mat_to_rotvec(R)))


class Scene:
    """One drawer scene: the frozen task object, the monitor context (as F017 / F018 / F029) and F029's DrawerSim."""

    def __init__(self, seed, render=True, tag="w"):
        F18, F17, R, C = frozen()
        self.seed, self.dir = int(seed), P.TRACES / "scenes" / f"seed_{seed}"
        g = self.g = C.Collect(self.seed, "measuring_cup")
        env, d = g.env, g.d
        assert int(env.timestep) == 0
        self.base_reset = d.xpos[g.base_bid].copy()
        keep = dict(g.__dict__)                                         # monitor context: a private copy of what the frozen, read-only observation code reads
        g.prep()
        self.b = g.obj_bid["obj"]
        mine = {k: v for k, v in g.__dict__.items() if k not in keep or keep[k] is not v}
        mine.update({"x": d, "dry": False, "t": 0, "trace": [], "rel0": None, "cup0": d.xpos[self.b].copy(), "cup_low0": float(g.verts(d)[:, 2].min()), "base0": d.xpos[g.base_bid].copy()})
        for k in list(g.__dict__):
            if k not in keep:
                del g.__dict__[k]
            else:
                g.__dict__[k] = keep[k]
        self.mine, self.swap_keys = mine, sorted(set(mine) | set(F17.MONITOR_ATTRS))
        self.rec = None
        if render:
            work = P.TRACES / "render" / f"{tag}_seed_{seed}"
            self.rec = C.V1W.Recorder(g, work, [{"id": c, "name_in_model": c} for c in T.DRAWER_CAMERAS.values()], K.IMAGE_HW[1], K.IMAGE_HW[0], None)
        self.sim = W9.DrawerSim(g, self.observe, self.rec, self.set_ref)
        self.snap = self.fp = self.goal = None

    # ---- frozen monitor plumbing (v2_f029_worker.drawer's closures)
    def observe(self, grip):
        g, d, mine = self.g, self.g.d, self.mine
        missing = object()
        saved = {k: g.__dict__.get(k, missing) for k in self.swap_keys}
        g.__dict__.update({k: mine[k] for k in self.swap_keys if k in mine})
        try:
            mine["t"] = int(g.env.timestep)
            g.__dict__["t"] = mine["t"]
            r = type(g).observe(g, "policy", g.eef(d), g.eef_R(d), (g.eef(d), g.eef(d)), g.eef_R(d), np.zeros(3), np.zeros(3), grip)
            mine["trace"].append(r)
            return r
        finally:
            for k, v in saved.items():
                if v is missing:
                    g.__dict__.pop(k, None)
                else:
                    g.__dict__[k] = v

    def set_ref(self):
        g, d = self.g, self.g.d
        Re = g.eef_R(d)
        self.mine["rel0"] = (Re.T @ (d.xpos[self.b] - g.eef(d)), Re.T @ d.xmat[self.b].reshape(3, 3))

    def mstate(self, mon):
        return {"mon": mon, "rel0": self.mine["rel0"], "t": self.mine["t"], "trace": list(self.mine["trace"])}

    def mload(self, s):
        self.mine["rel0"], self.mine["t"] = s["rel0"], s["t"]
        self.mine["trace"][:] = s["trace"]
        return s["mon"]

    def close(self):
        if self.rec is not None:
            self.rec.close()
        self.g.env.close()

    # ---- preparation: the frozen planner from reset to its verified grasp
    def prepare(self, recorded=None):
        F18, F17, R, C = frozen()
        g, env, d, sim, mine = self.g, self.g.env, self.g.d, self.sim, self.mine
        t_wall, real_step = time.time(), env.step
        ph, st = {}, {"t_entry": None, "t_close": None, "t_verified": None, "cand": None, "goal": None, "post": [], "expert_stop": None, "prev": None}

        def planner_observe(phase, *a):                                 # the planner reports its phase after every executed step
            if not g.__dict__.get("dry", False) and g.__dict__.get("x", d) is d:
                ph[int(env.timestep) - 1] = phase
            return type(g).observe(g, phase, *a)

        def planner_step(a):
            t = int(env.timestep)
            last = ph.get(t - 1)                                        # phase of the step just executed
            if last == "lift_off":                                      # the planner's own grasp verification has passed
                st["t_verified"] = t - 1
                raise F17.AtCheckpoint()
            if st["t_entry"] is None and last == "pre_grasp":           # the candidate taken before step t-1 is the skill entry
                if st["cand"] is None:                                  # pre_grasp did not follow a transit step: no entry snapshot
                    raise F17.Finished()
                st["t_entry"] = t - 1
                if st["cand"]["why"]:
                    st["expert_stop"] = {"reason": st["cand"]["why"], "step": t}
                    raise F17.Finished()
            if st["t_close"] is None and last == "close":               # the goal is the pose before the first close action
                st["t_close"] = t - 1
                st["goal"], st["close_command"] = st["prev"]
            if st["t_entry"] is None:
                if last != "transit":                                   # the expert's earlier stages: not part of the skill, not monitored here
                    st["cand"] = None
                    return real_step(a)
                mine.update({"cup0": d.xpos[self.b].copy(), "base0": d.xpos[g.base_bid].copy(), "rel0": None})      # the monitor's references are taken at skill entry
                viol, _ = DS.RolloutMonitor(R.LIMITS).update(self.observe(-1.0), -1.0)
                mine["trace"].clear()
                mon = DS.RolloutMonitor(R.LIMITS)
                st["cand"] = {"violation": viol, "mon": mon, "snap": F18.Snapshot(g, self.mstate(mon)), "fp": F17.fingerprint(env, d), "why": None,
                              "refs": {"cup0": mine["cup0"].copy(), "base0": mine["base0"].copy(), "t": mine["t"]},
                              "row": {"joint_pos": d.qpos[g.qadr].copy(), "eef_pos": g.eef(d).copy(), "gripper_qpos": d.qpos[g._finger_q()].copy()}}
            st["prev"] = (sim.eef(), float(a[6]))
            r_ = real_step(a)
            why, set_r = st["cand"]["mon"].update(self.observe(float(a[6])), float(a[6]))
            if set_r:
                self.set_ref()
            st["post"].append((t, sim.eef(), float(a[6]), bool(sim.grasping())))
            if why:
                if st["t_entry"] is None:                               # not known yet whether this step belongs to the skill
                    st["cand"]["why"] = why
                else:
                    st["expert_stop"] = {"reason": why, "step": int(env.timestep)}
                    raise F17.Finished()
            return r_

        orig_rr = g._retreat_reg

        def retreat_reg(c):
            rt, tr_r = orig_rr(c)
            rt, _ = DS.retreat_passthrough(rt)
            return rt, tr_r
        env.step, g._retreat_reg, g.observe = planner_step, retreat_reg, planner_observe
        self.dir.mkdir(parents=True, exist_ok=True)
        ended = "planner finished before its grasp verification"
        try:
            g.reg_task({**F17.PLANNER_CFG, "grasp_dir": str((self.dir / "planner_grasps").relative_to(ROOT))})
        except F17.AtCheckpoint:
            ended = None
        except F17.Finished:
            ended = "monitor stop in the expert's own execution"
        finally:
            for k in ("step",):
                env.__dict__.pop(k, None)
            g.__dict__.pop("_retreat_reg", None)
            g.__dict__.pop("observe", None)
        cand = st["cand"] if st["t_entry"] is not None else None
        mon = cand["mon"] if cand else None
        run = best = 0
        stable_step, err = None, []
        if st["goal"] is not None:
            for t, (p, Rm), grip, grasping in st["post"]:
                if t < st["t_close"]:
                    continue
                err.append((float(np.linalg.norm(st["goal"][0] - p)), _angle(st["goal"][1] @ Rm.T)))
                run = run + 1 if (grip > 0 and grasping) else 0
                best = max(best, run)
                if run >= K.STABLE_GRASP_STEPS and stable_step is None:
                    stable_step = t + 1
        expert = {"ended": ended, "stop": st["expert_stop"], "entry_violation": cand["violation"] if cand else None, "frozen_monitor_grasped": bool(mon is not None and mon.grasped), "f028_predicate_consecutive_steps": best,
                  "close_command_at_goal_step": st.get("close_command"), "steps_entry_to_close": None if st["t_close"] is None or st["t_entry"] is None else st["t_close"] - st["t_entry"],
                  "steps_entry_to_f028_stable_closure": None if stable_step is None else stable_step - st["t_entry"], "pose_drift_from_goal_while_closing_max_m": max((e[0] for e in err), default=None),
                  "pose_drift_from_goal_while_closing_max_rad": max((e[1] for e in err), default=None), "phases_seen": list(dict.fromkeys(ph.values()))}
        reason = None
        if cand is None:
            reason = f"2 frozen expert did not reach a pre-grasp state: {ended}"
        elif cand["violation"]:
            reason = "2 entry state already violates the frozen monitor"
        elif ended or st["goal"] is None:
            reason = f"2 frozen expert did not reach a verified grasp: {ended}"
        elif not mon.grasped or best < K.STABLE_GRASP_STEPS:
            reason = "2 frozen expert grasp not confirmed by the monitor or by F028's closure predicate"
        rec = {"seed": self.seed, "split": DS.split_of(self.seed), "eligible": reason is None, "exclusion": reason, "t_entry": st["t_entry"], "t_close": st["t_close"], "t_verified": st["t_verified"], "expert": expert,
               "planner_steps": int(env.timestep), "wall_s": None, "recorded": None}
        if recorded is not None:                                        # recorded scenes: the online step indices and the entry state against the recording
            meta, S = DS.load_episode(ROOT / recorded["expert_dir"])
            same = [st["t_entry"], st["t_close"], st["t_verified"]] == [recorded["t_entry"], recorded["t_close"], recorded["t_verified"]]
            dev = {k: float(np.abs(np.asarray(v, np.float32) - S["obs." + k][st["t_entry"]]).max()) for k, v in cand["row"].items()} if cand else None
            rec["recorded"] = {"expert_dir": recorded["expert_dir"], "step_indices_identical": bool(same), "entry_max_abs_deviation_from_recording": dev}
            if rec["eligible"] and (not same or max(dev.values()) > 1e-3):
                rec["eligible"], rec["exclusion"] = False, "1 re-executed entry state differs from the recorded expert state"
        if rec["eligible"]:
            self.snap, self.fp, self.goal = cand["snap"], cand["fp"], st["goal"]
            mine.update({"cup0": cand["refs"]["cup0"], "base0": cand["refs"]["base0"]})
            ok = self.enter()
            assert ok, "the entry snapshot does not restore"
            r0 = self.observe(-1.0)
            mine["trace"].pop()
            rec["entry"] = {**self.entry_state(), "arm_clearance_m": float(r0["arm_clear_m"]), "cup_clearance_m": float(r0["cup_clear_m"]), "base_displacement_since_reset_m": float(np.linalg.norm(d.xpos[g.base_bid] - self.base_reset)),
                            "state_hash": sim.state_hash(), "fingerprint": self.fp}
            with open(self.dir / "snapshot.pkl", "wb") as f:
                pickle.dump({"buf": cand["snap"].buf, "vals": cand["snap"].vals, "fp": self.fp, "goal_p": st["goal"][0], "goal_R": st["goal"][1], "refs": cand["refs"],
                             "model": {"nq": int(g.m.nq), "nv": int(g.m.nv), "nbody": int(g.m.nbody)}}, f)
        rec["wall_s"] = time.time() - t_wall
        (self.dir / "scene.json").write_text(json.dumps(rec, indent=1, default=float))
        return rec

    # ---- stored snapshot
    def load(self):
        F18, F17, R, C = frozen()
        g, mine = self.g, self.mine
        with open(self.dir / "snapshot.pkl", "rb") as f:
            z = pickle.load(f)
        assert z["model"] == {"nq": int(g.m.nq), "nv": int(g.m.nv), "nbody": int(g.m.nbody)}, "the rebuilt scene has a different model"
        mine.update({"cup0": z["refs"]["cup0"], "base0": z["refs"]["base0"], "rel0": None, "t": z["refs"]["t"]})
        mine["trace"].clear()
        snap = F18.Snapshot(g, self.mstate(DS.RolloutMonitor(R.LIMITS)))   # the object list of this process; the stored values go into it
        assert len(snap.vals) == len(z["vals"]) and all(set(a) == set(b) for a, b in zip(snap.vals, z["vals"])), "controller state layout differs from the stored snapshot"
        snap.buf, snap.vals = z["buf"], z["vals"]
        self.snap, self.fp, self.goal = snap, z["fp"], (z["goal_p"], z["goal_R"])

    def enter(self):
        """Skill entry: restore the snapshot; True when the restored state has the stored fingerprint."""
        F18, F17, R, C = frozen()
        m_ = self.mload(self.snap.restore(self.g))
        ok = F17.fingerprint(self.g.env, self.g.d) == self.fp
        self.sim.begin(m_, self.goal)
        return bool(ok)

    def prelude(self, e):
        """Entry-state variation: the harness tracker moves the open hand to a perturbed pose (not part of the skill,
        not recorded); the frozen monitor runs throughout."""
        sim = self.sim
        if e is None:
            return {"valid": True, "steps": 0, "state_hash": sim.state_hash()}
        p0, R0 = sim.eef()
        p1, R1 = p0 + R0 @ np.asarray(e["dpos"]), R0 @ np.asarray(e["dR"])
        cup, n = sim.cube()[0], None
        for i in range(P.PRELUDE["max_steps"]):                         # pose error in the base frame (the frame of the arm command)
            bp = sim.base_pose()
            (pc, Rc), (pt, Rt) = K.to_base(*sim.eef(), bp), K.to_base(p1, R1, bp)
            e_p, e_r = pt - pc, K.mat_to_rotvec(Rt @ Rc.T)
            if np.linalg.norm(e_p) < P.PRELUDE["tol_m"] and np.linalg.norm(e_r) < P.PRELUDE["tol_rad"]:
                n = i
                break
            sim.step(K.track_action(e_p, e_r, -1.0))
            if sim.stop_reason is not None:
                break
        for _ in range(P.PRELUDE["settle_steps"]):
            if sim.stop_reason is None:
                sim.step(K.track_action(np.zeros(3), np.zeros(3), -1.0))
        moved = float(np.linalg.norm(sim.cube()[0] - cup))
        why = f"monitor: {sim.stop_reason}" if sim.stop_reason else "start pose not reached" if n is None else "cup moved in the prelude" if moved > P.PRELUDE["cup_moved_m"] else None
        return {"valid": why is None, "invalid": why, "steps": n, "cup_moved_m": moved, "rotation_left_rad": _angle(R1 @ sim.eef()[1].T), "state_hash": sim.state_hash()}

    def entry_state(self):
        sim, d = self.sim, self.g.d
        g = sim.observe()["goal"]
        q = d.qpos[sim.qadr]
        Rg = self.goal[1]
        return {"goal_distance_m": float(np.linalg.norm(g[1:4])), "goal_rotation_deg": float(np.degrees(np.linalg.norm(g[4:7]))), "goal_tilt_deg": float(np.degrees(np.arccos(np.clip(-Rg[2, 2], -1, 1)))),
                "eef_pos_world_m": sim.eef()[0].tolist(), "joint_pos_rad": q.tolist(), "joint_speed_max_rad_s": float(np.abs(d.qvel[sim.vadr]).max()),
                "joint_margin_rad": float(np.minimum(q - sim.jrange[:, 0], sim.jrange[:, 1] - q).min())}

    def run(self, ctl, pol=None, record=False):
        """One skill execution with F028's loop from the current state; F029's outcome fields plus contact diagnostics."""
        sim = self.sim
        if record:
            o, rows = sim.run_skill(ctl, record=True)
        else:
            o, rows = W9.run(sim, ctl, pol, self.seed), None
        o["retention_stop"] = sim.stop_reason if not o["stop"] else None
        o["frozen_monitor"] = dict(sim.mon.diag)
        o["pads_on_target_after"] = int(sum(bool(sim.env.check_contact(p, sim.target)) for p in sim.pads))
        return o, rows


def _reject(o):
    oc = T.outcomes(o)
    if oc["reach"] and oc["stable_grasp"]:
        return None
    if o.get("stop") or o.get("retention_stop"):
        return "expert: monitor: " + T._short(o.get("stop") or o.get("retention_stop"))
    if not o["stable_grasp"]:
        return "expert: no stable grasp within the step budget"
    if not oc["stable_grasp"]:
        return "expert: grasp not retained in the hold test"
    return "expert: grasped away from the subgoal pose"


# ---------------------------------------------------------------------------------------------------------- commands
def prepare(seed, force=False):
    d = P.TRACES / "scenes" / f"seed_{seed}"
    if (d / "scene.json").exists():
        return
    d.mkdir(parents=True, exist_ok=True)
    try:                                                                # one process per seed when several runners share the list
        open(d / "lock", "x").close()
    except FileExistsError:
        if not force:
            return
    recorded = next((c for c in P.pool() if c["seed"] == seed), None)
    try:
        sc = Scene(seed, render=False)
        rec = sc.prepare(recorded)
    except Exception as e:                                              # first attempt: no record, so the seed is re-run; an error on the forced re-run is recorded as an exclusion
        if not force:
            raise
        rec = {"seed": int(seed), "split": DS.split_of(int(seed)), "eligible": False, "exclusion": f"0 scene preparation raised an error twice: {type(e).__name__}: {str(e)[:200]}", "t_entry": None, "t_close": None, "t_verified": None}
        (d / "scene.json").write_text(json.dumps(rec, indent=1))
        print(seed, rec["exclusion"], flush=True)
        return
    print(seed, "eligible" if rec["eligible"] else rec["exclusion"], rec["t_entry"], rec["t_close"], rec["t_verified"], round(rec["wall_s"]), "s", flush=True)
    sc.close()


def collect(first, n, kind="drawer"):
    """Row t is the observation before action t (F028's recorder)."""
    a = P.allocation()["train"]
    scenes = a[:P.PILOT_SCENES] if kind == "pilot" else a
    out = P.TRACES / ("pilot_demos" if kind == "pilot" else "demos")
    out.mkdir(parents=True, exist_ok=True)
    for i in range(first, min(first + n, len(scenes))):
        c = scenes[i]
        rec = P.scene_record(c["seed"])
        if rec is None or not rec["eligible"] or all((out / f"seed_{P.demo_id(i, k, kind)}.json").exists() for k in range(P.ENTRIES_PER_SCENE)):
            print(c["seed"], "skipped:", "done" if rec and rec["eligible"] else (rec or {}).get("exclusion", "not prepared"), flush=True)
            continue
        sc = Scene(c["seed"], tag=kind)
        sc.load()
        sim = sc.sim
        for k in range(P.ENTRIES_PER_SCENE):
            did = P.demo_id(i, k, kind)
            f = out / f"seed_{did}.json"
            if f.exists():
                continue
            e, t0 = P.entry(c["seed"], k), time.time()
            restored = sc.enter()
            pre = sc.prelude(e)
            meta = {"demo_id": did, "seed": c["seed"], "scene_index": i, "entry_index": k, "split": "train", "skill": "reach_to_grasp", "task": "drawer_reach_to_grasp", "instruction": K.INSTRUCTION,
                    "object": {"family": "measuring_cup", "id": "obj"}, "scene": {"context": "drawer", "seed": c["seed"], "entry": e}, "restore_identical": restored, "prelude": pre, "valid": bool(pre["valid"] and restored), "stored": False,
                    "reject": None if pre["valid"] else f"invalid entry state: {pre['invalid']}", "fps": K.FPS}
            if meta["valid"]:
                meta.update({"entry_state": sc.entry_state(), "subgoal_base": {"ee_pos": sim.subgoal["ee_pos"].tolist(), "ee_R": sim.subgoal["ee_R"].tolist()}})
                o, rows = sc.run(W.expert(sim), record=True)
                why = _reject(o)
                S, G, A, tm = np.stack([r["state"] for r in rows]), np.stack([r["goal"] for r in rows]), np.stack([r["action"] for r in rows]), np.array([r["sim_time"] for r in rows])
                tgt = S[:, 14:17] + G[:, 1:4]
                q = {"goal_fixed_in_base_frame_max_m": float(np.abs(tgt - tgt[0]).max()), "timestep_s_min_max": [float(np.diff(tm).min()), float(np.diff(tm).max())], "frames": len(rows),
                     "image_shape": list(rows[0]["images"][next(iter(K.CAMERAS))].shape), "cup_moved_before_closure_m": float(o["cube_shift_before_lift_m"])}
                meta.update({"outcome": {**o, **T.outcomes(o)}, "reject": why, "n_steps": len(rows), "quality": q, "stored": why is None})
                if why is None:
                    assert q["goal_fixed_in_base_frame_max_m"] < 1e-4 and abs(q["timestep_s_min_max"][0] - 1 / K.FPS) < 1e-6 and abs(q["timestep_s_min_max"][1] - 1 / K.FPS) < 1e-6, q
                    lab = sorted({r["label"] for r in rows})
                    np.savez_compressed(out / f"seed_{did}.npz", state=S, goal=G, action=A, sim_time=tm, label=np.array([lab.index(r["label"]) for r in rows], np.int8), cube_pos=np.stack([r["cube_pos"] for r in rows]),
                                        **{f"image.{c_}": np.stack([r["images"][c_] for r in rows]) for c_ in K.CAMERAS})
                    meta["labels"] = lab
                    if k in (0, 1):                                     # restoration and action alignment: replay the recorded actions from the restored entry
                        again = sc.enter()
                        pre2 = sc.prelude(e)
                        dev, img_same = 0.0, None
                        for t in range(len(A)):
                            ob = sim.observe(images=(t == 0))
                            if t == 0:
                                img_same = {"max_abs_grey_level_difference": int(max(np.abs(ob["images"][c_].astype(int) - rows[0]["images"][c_].astype(int)).max() for c_ in K.CAMERAS)),
                                            "fraction_of_values_differing": float(np.mean([(ob["images"][c_] != rows[0]["images"][c_]).mean() for c_ in K.CAMERAS]))}
                            dev = max(dev, float(np.abs(ob["state"] - S[t]).max()))
                            sim.step(A[t])
                        meta["replay"] = {"restore_identical": again, "entry_hash_identical": pre2["state_hash"] == pre["state_hash"], "first_images_vs_recorded": img_same, "state_max_abs_deviation_under_recorded_actions": dev}
            meta["wall_s"] = time.time() - t0
            f.write_text(json.dumps(meta, indent=1, default=float))
            print(c["seed"], k, did, "stored" if meta["stored"] else meta["reject"], flush=True)
        sc.close()


def control(first, n):
    """Familiar-context demonstrations: F031's collector and scene sampler, unchanged, writing under the F032 directory."""
    import v2_f031_stage2 as P31
    import v2_f031_worker as X
    P31.TRACES = P.TRACES / "control"
    X.collect(first, n)


def _emitter(f):
    def emit(**r):
        f.write(json.dumps(r, default=float) + "\n")
        f.flush()
    return emit


def _done(out, key=lambda r: r["seed"]):
    return {key(r) for r in map(json.loads, out.read_text().splitlines()) if r["kind"] == "done"} if out.exists() else set()


def _manifests():
    return json.loads((P.DOCS / "manifests.json").read_text())


def e3_expert(first, n, out):
    """F028's scripted expert from the planner's entry state on the E3 scenes (reference; eligibility is the planner's verified grasp)."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    seeds = [s for s in P.E3_ATTEMPT_SEEDS if (P.scene_record(s) or {}).get("eligible")][first:first + n]
    done = {json.loads(l)["seed"] for l in out.read_text().splitlines()} if out.exists() else set()
    with open(out, "a") as f:
        emit = _emitter(f)
        for s in seeds:
            if s in done:
                continue
            sc = Scene(s, render=False)
            sc.load()
            ok = sc.enter()
            ent = sc.entry_state()
            o, _ = sc.run(W.expert(sc.sim))
            emit(seed=s, restore_identical=ok, entry=ent, expert=o)
            print(s, T.outcomes(o), flush=True)
            sc.close()


def e4_eligibility(first, n, out):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["seed"], r["entry"]) for r in map(json.loads, out.read_text().splitlines())} if out.exists() else set()
    with open(out, "a") as f:
        emit = _emitter(f)
        for c in P.allocation()["e4"][first:first + n]:
            rec = P.scene_record(c["seed"])
            assert rec is not None, f"scene {c['seed']} is not prepared"
            sc = None
            for k in range(P.E4_ENTRIES_PER_SCENE):
                if (c["seed"], k) in done:
                    continue
                if not rec["eligible"]:
                    emit(seed=c["seed"], entry=k, eligible=False, exclusion=f"scene: {rec['exclusion']}")
                    continue
                if sc is None:
                    sc = Scene(c["seed"], render=False)
                    sc.load()
                ok = sc.enter()
                pre = sc.prelude(P.entry(c["seed"], k, "e4"))
                if not pre["valid"]:
                    emit(seed=c["seed"], entry=k, eligible=False, exclusion=f"invalid entry state: {pre['invalid']}", prelude=pre, restore_identical=ok)
                    continue
                ent = sc.entry_state()
                o, _ = sc.run(W.expert(sc.sim))
                why = _reject(o)
                emit(seed=c["seed"], entry=k, eligible=why is None, exclusion=why, prelude=pre, restore_identical=ok, entry_state=ent, expert=o)
                print(c["seed"], k, why or "eligible", flush=True)
            if sc is not None:
                sc.close()


def _servers(start, out, first):
    return {m: W.PolicyClient(ROOT / P.CKPT[m], str(out.parent / f"server_{m}_{first}.log")) for m in P.TRIOS[start]}


def e3_runs(start, first, n, out):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    seeds, done, pols = _manifests()["E3"]["eligible"][first:first + n], _done(out), _servers(start, out, first)
    with open(out, "a") as f:
        emit = _emitter(f)
        for s in seeds:
            if s in done:
                continue
            sc, line = Scene(s, tag=f"e3_{start}"), {}
            sc.load()
            for m, p in pols.items():
                ok = sc.enter()
                o, _ = sc.run(p, p)
                emit(kind="run", seed=s, model=m, restore_identical=ok, **o)
                line[m] = (T.outcomes(o)["reach"], T.outcomes(o)["stable_grasp"])
            emit(kind="done", seed=s)
            print(s, line, flush=True)
            sc.close()
    for p in pols.values():
        p.close()


def e4_runs(start, first, n, out):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    el = {(r["seed"], r["entry"]): r for f in sorted(out.parent.glob("eligibility_*.jsonl")) for r in map(json.loads, f.read_text().splitlines())}
    todo = [e for e in _manifests()["E4"]["entries"] if e["eligible"]]
    seeds = sorted({e["seed"] for e in todo})[first:first + n]
    done, pols = _done(out), _servers(start, out, first)
    with open(out, "a") as f:
        emit = _emitter(f)
        for s in seeds:
            if s in done:
                continue
            sc, line = Scene(s, tag=f"e4_{start}"), {}
            sc.load()
            for e in (x for x in todo if x["seed"] == s):
                for m, p in pols.items():
                    ok = sc.enter()
                    pre = sc.prelude(P.entry(s, e["entry"], "e4"))
                    o, _ = sc.run(p, p)
                    emit(kind="run", seed=s, entry=e["entry"], model=m, restore_identical=bool(ok and pre["state_hash"] == el[(s, e["entry"])]["prelude"]["state_hash"]), **o)
                    line[f"{e['entry']}:{m}"] = T.outcomes(o)["stable_grasp"]
            emit(kind="done", seed=s)
            print(s, line, flush=True)
            sc.close()
    for p in pols.values():
        p.close()


def stack(which, first, n, out, models):
    """Stack retention: F031's harness (F030 scenes for e1, F031's E2 scenes for e2) with the F032 checkpoints."""
    import v2_f031_worker as X
    X.P.MODELS = dict(P.MODELS)
    {"e1": X.e1, "e2": X.e2_runs}[which](first, n, out, models)


def dev_rollout(seed, checkpoint, out):
    """Pilot check: one closed-loop policy run from the planner's entry state of a prepared scene."""
    sc = Scene(seed, tag="dev")
    sc.load()
    pol = W.PolicyClient(ROOT / checkpoint, str(Path(out).with_suffix(".server.log")))
    ok = sc.enter()
    obs = sc.sim.observe(images=True)
    R_eef = K.to_base(*sc.sim.eef(), sc.sim.base_pose())[1]
    probe = W9.probe(pol, obs, R_eef, seed * 1000, W9.swap_images())
    ok2 = sc.enter()
    o, _ = sc.run(pol, pol)
    pol.close()
    Path(out).write_text(json.dumps({"seed": seed, "checkpoint": checkpoint, "restore_identical": [ok, ok2], "probe": probe, "run": {**o, **T.outcomes(o)}}, indent=1, default=float))
    print(seed, T.outcomes(o), o["stop"], flush=True)
    sc.close()


if __name__ == "__main__":
    cmd, a = sys.argv[1], sys.argv[2:]
    if cmd == "prepare":
        prepare(int(a[0]), len(a) > 1)
    elif cmd == "collect":
        collect(int(a[0]), int(a[1]), "pilot" if len(a) > 2 else "drawer")
    elif cmd == "control":
        control(int(a[0]), int(a[1]))
    elif cmd == "e3_expert":
        e3_expert(int(a[0]), int(a[1]), a[2])
    elif cmd == "e4_eligibility":
        e4_eligibility(int(a[0]), int(a[1]), a[2])
    elif cmd in ("e3_runs", "e4_runs"):
        {"e3_runs": e3_runs, "e4_runs": e4_runs}[cmd](a[0], int(a[1]), int(a[2]), a[3])
    elif cmd == "stack":
        stack(a[0], int(a[1]), int(a[2]), a[3], a[4])
    elif cmd == "dev_rollout":
        dev_rollout(int(a[0]), a[1], a[2])
    else:
        sys.exit(__doc__)
