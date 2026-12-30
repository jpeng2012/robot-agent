#!/usr/bin/env python3
"""F017 post-grasp continuation in the registered environment (simulator environment's Python).

Grasp checkpoint: the first `lift_off` step of the scene's frozen-planner episode (traces/v2/f004_val_planner), i.e.
after the planner closed the gripper and passed its own grasp verification.

Restoration by deterministic re-execution: the recorded actions are float32 and replaying them drifts by ~0.1 mm, so
the checkpoint state is produced by running the frozen V1 planner itself (v1_task_worker reg_task, unchanged, as the
collector ran it) from the registered reset and stopping it when it requests step `t_g`. The stop is a BaseException
raised inside env.step before that step executes; the planner's own `finally` blocks only restore its local hooks. The
simulator is then in the planner's state at the checkpoint, including contacts, solver warm start, controller
internals and simulator time. A full-state fingerprint (MuJoCo integration state plus every numeric attribute of the
robot's part controllers) is taken there and after every later step.

Modes (one continuation per call, no retry):
  planner  the frozen planner runs on past the checkpoint: the reference continuation. Its float64 actions and
           per-step fingerprints are saved. Ends at extraction success, a monitor stop, the step limit or the planner's end.
  verify   stop at the checkpoint, then apply the planner's saved float64 actions: every fingerprint must equal the
           planner run's. This validates the stop-at-checkpoint restoration against the planner's own continuation.
  policy   stop at the checkpoint, then SmolVLA through the unchanged rollout path (cameras, 26-D base-frame state with the
           base pose relative to the reset pose as in training, instruction, inference adapter, ten actions per chunk,
           sampling seed = environment timestep, frozen monitor and thresholds).

The monitor and the extraction evaluator see every step from reset, so their state at the checkpoint (grasp reference,
pad and slip counters) is what a single run would have. Their observation code is read-only; around each call the few
attributes it reads are swapped with the monitor's own copies so that the planner's state is never touched. The policy
never sees the prefix or any planner or privileged quantity.

Ops: init {seed}; continuation {config: {mode, expert_dir, out_dir, max_steps, execute_steps, image_size, checkpoint, server_python, server_script}}; close."""
import base64
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


R = _load("v2_rollout_worker")
C, DS = R.C, R.DS
CHECKPOINT_PHASE = "lift_off"
COMPARE = {"obs.joint_pos": "joint_pos", "obs.joint_vel": "joint_vel", "obs.eef_pos": "eef_pos", "obs.gripper_qpos": "gripper_qpos", "obs.base_pose": "base_pose", "priv.obj_pos": "obj_pos"}
PLANNER_CFG = {"placement_reserve_steps": 260, "total_horizon": 1050}    # the collection configuration of the val planner episodes
MONITOR_ATTRS = ("x", "dry", "t", "trace", "rel0", "cup0", "cup_low0", "base0")


class AtCheckpoint(BaseException):
    pass


class Finished(BaseException):
    pass


def checkpoint_step(meta, steps):
    return int(np.argmax(steps["label.phase"] == meta["phases"].index(CHECKPOINT_PHASE)))


def fingerprint(env, d):
    h = hashlib.sha256()
    for a in (d.qpos, d.qvel, d.act, d.qacc_warmstart, d.ctrl, d.mocap_pos, d.mocap_quat, d.qfrc_applied, d.xfrc_applied, np.array([d.time])):
        h.update(np.ascontiguousarray(a, np.float64).tobytes())
    for part, c in sorted(getattr(env.robots[0], "part_controllers", {}).items()):
        for k, v in sorted(vars(c).items()):
            if isinstance(v, np.ndarray) and v.dtype.kind == "f":
                h.update(k.encode())
                h.update(np.ascontiguousarray(v, np.float64).tobytes())
            elif isinstance(v, (float, int)) and not isinstance(v, bool):
                h.update(k.encode())
                h.update(np.float64(v).tobytes())
    return h.hexdigest()


class Continuation(C.Collect):                                  # the collector's class: it runs the frozen planner unchanged (Rollout overrides the planner's own rollout())
    def continuation(self, cfg):
        env, d, m = self.env, self.d, self.m
        assert int(env.timestep) == 0
        if DS.split_of(self.seed) != "val":
            raise ValueError(f"seed {self.seed}: F017 uses validation scenes only")
        mode = cfg["mode"]
        assert mode in ("planner", "verify", "policy")
        out = ROOT / cfg["out_dir"]
        if (out / "summary.json").exists():
            raise ValueError("continuation exists: not overwritten")
        meta, S, P = DS.load_episode(ROOT / cfg["expert_dir"], privileged=True)
        assert meta["seed"] == self.seed
        S = {**S, "priv.obj_pos": P["priv.obj_pos"]}                   # recorded cup position: only to check the re-execution, never sent to the policy
        tg = checkpoint_step(meta, S)
        seg_end = int(np.max(np.nonzero(S["label.phase"] == meta["phases"].index("cp_extraction"))[0])) + 1 if "cp_extraction" in meta["phases"] else None
        max_steps, K, size = int(cfg.get("max_steps", 750)), int(cfg.get("execute_steps", 10)), int(cfg.get("image_size", 512))
        ref = None
        if mode != "planner":
            ref = dict(np.load(ROOT / cfg["planner_dir"] / "planner_continuation.npz"))
            assert int(ref["checkpoint_step"]) == tg

        # ---- monitor context (a private copy of what the frozen observation code reads)
        keep = {k: self.__dict__[k] for k in self.__dict__}
        self.prep()
        b = self.obj_bid["obj"]
        mine = {k: v for k, v in self.__dict__.items() if k not in keep or keep[k] is not v}      # attributes prep() set
        mine.update({"x": d, "dry": False, "t": 0, "trace": [], "rel0": None, "cup0": d.xpos[b].copy(), "cup_low0": float(self.verts(d)[:, 2].min()), "base0": d.xpos[self.base_bid].copy()})
        for k in list(self.__dict__):                                  # the planner starts from its own untouched state
            if k not in keep:
                del self.__dict__[k]
            else:
                self.__dict__[k] = keep[k]
        swap = sorted(set(mine) | set(MONITOR_ATTRS))
        MISSING = object()

        def observe(grip):
            saved = {k: self.__dict__.get(k, MISSING) for k in swap}
            self.__dict__.update({k: mine[k] for k in swap if k in mine})
            try:
                return self.observe("policy", self.eef(d), self.eef_R(d), (self.eef(d), self.eef(d)), self.eef_R(d), np.zeros(3), np.zeros(3), grip)
            finally:
                for k, v in saved.items():
                    if v is MISSING:
                        self.__dict__.pop(k, None)
                    else:
                        self.__dict__[k] = v

        mon, ev = DS.RolloutMonitor(R.LIMITS), DS.ExtractionEvaluator(mine["cup_low0"])
        start_violation, _ = mon.update(observe(-1.0), -1.0)
        mon = DS.RolloutMonitor(R.LIMITS)
        fps = int(round(1.0 / env.control_timestep))
        rec = C.PolicyRecorder(self, out / "videos", [{"id": c, "name_in_model": c} for c in R.KEYS], size, size, fps)
        log = C.StepLog(self)
        real_step = env.step
        trace, fps_after, acts = [], [], []
        dev = {"prefix": {v: 0.0 for v in COMPARE.values()}, "continuation": {v: 0.0 for v in COMPARE.values()}, "prefix_action": 0.0, "continuation_action": 0.0}
        st = {"stop": None, "success": False, "prefix_stop": None, "checkpoint": None}

        def compare(t, a):
            if t >= len(S["action"]):
                return
            key = "prefix" if t < tg else "continuation"
            row = log.rows[-1]
            for k, name in COMPARE.items():
                dev[key][name] = max(dev[key][name], float(np.abs(np.asarray(row[k], np.float32) - S[k][t]).max()))
            dev[key + "_action"] = max(dev[key + "_action"], float(np.abs(np.asarray(a, np.float32) - S["action"][t]).max()))

        def take_checkpoint():
            st["checkpoint"] = {"step": int(env.timestep), "sim_time_s": float(d.time), "fingerprint_sha256": fingerprint(env, d),
                                "monitor": {"grasped": mon.grasped, "lifted": mon.lifted, "carried": mon.carried, "grasp_step": mon.diag["grasp_step"]},
                                "pads_on_cup": list(trace[-1]["pads"]) if trace else None, "grasp_reference_set": mine["rel0"] is not None}

        def step(a, from_planner):
            """One environment step with recording, monitor and evaluator; the action passes through unchanged."""
            t = int(env.timestep)
            if from_planner and mode != "planner" and t == tg:
                raise AtCheckpoint()
            a64 = np.asarray(a, np.float64).copy()
            log.before(a64)
            compare(t, a64)
            r_ = real_step(a)
            rec.capture(env.timestep)
            mine["t"] = int(env.timestep)
            r = observe(float(a64[6]))
            trace.append(r)
            mine["trace"].append(r)
            why, set_ref = mon.update(r, float(a64[6]))
            if set_ref:
                Re = self.eef_R(d)
                mine["rel0"] = (Re.T @ (d.xpos[b] - self.eef(d)), Re.T @ d.xmat[b].reshape(3, 3))
            done = ev.update(r)
            if int(env.timestep) > tg:
                acts.append(a64)
                fps_after.append(fingerprint(env, d))
            if int(env.timestep) == tg:
                take_checkpoint()
            if int(env.timestep) <= tg and (why or done):
                st["prefix_stop"] = {"reason": why or "extraction criteria met before the checkpoint", "step": int(env.timestep)}
                raise Finished()
            if why:
                st["stop"] = {"reason": why, "step": int(env.timestep)}
            st["success"] = st["success"] or done
            if from_planner and (why or done or int(env.timestep) >= max_steps):
                raise Finished()
            return r_

        orig_rr, ended, infer, adapter = self._retreat_reg, None, [], []

        def retreat_reg(c):                                            # as v2_collect_worker.Collect.collect
            rt, tr_r = orig_rr(c)
            rt, _ = DS.retreat_passthrough(rt)
            return rt, tr_r

        rec.capture(env.timestep)
        try:
            # ---- the frozen planner from reset (to the checkpoint, or on to the end in planner mode)
            env.step = lambda a: step(a, True)
            self._retreat_reg = retreat_reg
            gdir = (out / "planner_grasps").relative_to(ROOT)
            try:
                self.reg_task({**PLANNER_CFG, "grasp_dir": str(gdir)})
                ended = "planner_finished"
            except AtCheckpoint:
                pass
            except Finished:
                ended = None
            finally:
                env.__dict__.pop("step", None)
                self.__dict__.pop("_retreat_reg", None)
            if st["prefix_stop"] or start_violation:
                raise RuntimeError(f"invalid checkpoint: prefix {st['prefix_stop']}, start {start_violation}")
            if st["checkpoint"] is None or not st["checkpoint"]["monitor"]["grasped"]:
                raise RuntimeError(f"no valid grasp at the checkpoint: {st['checkpoint']}")
            if mode != "planner":
                assert int(env.timestep) == tg, (int(env.timestep), tg)
                fp_now = fingerprint(env, d)
                st["checkpoint"]["fingerprint_after_planner_stop"] = fp_now
                st["checkpoint"]["equals_planner_run"] = bool(fp_now == str(ref["checkpoint_fingerprint"]))
                if not st["checkpoint"]["equals_planner_run"]:
                    raise RuntimeError("checkpoint state differs from the planner run")
            # ---- continuation
            if mode == "verify":
                for a in ref["actions"]:
                    step(a, False)
                ended = "planner_actions_replayed"
            elif mode == "policy":
                srv = subprocess.Popen([cfg["server_python"], str(ROOT / cfg.get("server_script", "v2_f017_server.py")), cfg["checkpoint"]], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                       stderr=open(out / "policy_server.log", "w"), text=True, env={**os.environ, "HF_HUB_OFFLINE": "1"})
                ready = json.loads(srv.stdout.readline())
                assert ready.get("ready"), ready
                queue, base_pose0 = [], S["obs.base_pose"][0].astype(np.float64)
                try:
                    while st["stop"] is None and not st["success"] and int(env.timestep) < max_steps:
                        if not queue:
                            frames = rec.frames()
                            log.before(np.zeros(12))
                            row = log.rows.pop()
                            state = DS.base_frame_state(row["obs.joint_pos"], row["obs.joint_vel"], row["obs.eef_pos"], row["obs.eef_quat"], row["obs.gripper_qpos"], row["obs.base_pose"], base_pose0).astype(np.float32)
                            req = {"op": "act", "state": state.tolist(), "task": DS.EXTRACTION_INSTRUCTION, "shape": [size, size], "seed": int(env.timestep),
                                   "images": {R.KEYS[c]: base64.b64encode(np.ascontiguousarray(f).tobytes()).decode() for c, f in zip(R.KEYS, frames)}}
                            srv.stdin.write(json.dumps(req) + "\n")
                            srv.stdin.flush()
                            rep = json.loads(srv.stdout.readline())
                            if not rep["ok"]:
                                st["stop"] = {"reason": "policy server error", "step": int(env.timestep), "detail": rep["error"][-800:]}
                                break
                            infer.append(rep["inference_s"])
                            queue = [np.array(a) for a in rep["chunk"][:K]]
                        a, info = DS.project_action(queue.pop(0))
                        adapter.append(info)
                        step(a, False)
                finally:
                    try:
                        srv.stdin.write(json.dumps({"op": "close"}) + "\n")
                        srv.stdin.flush()
                        srv.wait(timeout=30)
                    except Exception:
                        srv.kill()
                if not st["success"] and st["stop"] is None:
                    ended = "step_limit"
        finally:
            rec.close()
        if mode == "planner" and ended is None and not st["success"] and st["stop"] is None:
            ended = "step_limit"
        T = len(log.rows)
        assert T == int(env.timestep), (T, int(env.timestep))
        cont, rows = trace[tg:], log.rows[tg:]
        last = trace[-1]
        eef = np.array([r_["obs.eef_pos"] for r_ in rows]) if rows else np.zeros((0, 3))
        exp_eef = S["obs.eef_pos"][tg:(seg_end or len(S["action"]))].astype(np.float64)
        n = min(len(eef), len(exp_eef))
        dist_path = np.min(np.linalg.norm(eef[:, None] - exp_eef[None], axis=2), axis=1) if len(eef) and len(exp_eef) else np.zeros(0)
        pads = [len(r_["pads"]) for r_ in cont]
        summary = {"seed": self.seed, "mode": mode, "skill": "extraction from the expert's post-grasp checkpoint (not the native RoboCasa task)", "checkpoint": st["checkpoint"],
                   "expert_recording": {"checkpoint_step": tg, "extraction_hold_end_step": seg_end, "steps_checkpoint_to_extraction_end": (seg_end - tg) if seg_end else None,
                                        "outcome": meta["outcome"]["label"], "extraction_complete": bool(meta["outcome"].get("extraction_complete"))},
                   "max_abs_deviation_from_recording": dev if mode == "planner" else {"prefix": dev["prefix"], "prefix_action": dev["prefix_action"]},
                   "max_steps": max_steps, "execute_steps_per_chunk": K if mode == "policy" else None, "chunks": len(infer),
                   "extraction_success": bool(st["success"]), "success_step": ev.success_step, "steps_from_checkpoint": int(env.timestep) - tg,
                   "ended_by": "success" if st["success"] else "monitor_stop" if st["stop"] else ended, "stop": st["stop"],
                   "final_criteria": ev.criteria(last), "diagnostics": mon.diag, "limits": R.LIMITS, "goal": DS.EXTRACTION_GOAL,
                   "min_arm_clear_m": min((r_["arm_clear_m"] for r_ in cont), default=None), "min_cup_clear_m_while_carried": mon.diag["min_carried_cup_clear_m"],
                   "min_cup_clear_m_after_lift": min((r_["cup_clear_m"] for r_ in cont if not r_["cup_contacts"]), default=None),
                   "min_joint_margin_rad": min((min(r_["joint_margins"]) for r_ in cont), default=None), "max_base_drift_m": max((r_["base_drift_m"] for r_ in cont), default=None),
                   "robot_fixture_contact_steps": sum(bool(r_["robot_fixture_contacts"]) for r_ in cont),
                   "grasp": {"both_pads_at_end": len(last["pads"]) == 2, "steps_with_fewer_than_two_pads": int(sum(p < 2 for p in pads)), "first_pad_loss_step": next((tg + i + 1 for i, p in enumerate(pads) if p < 2), None),
                             "max_slip_m": mon.diag["max_grasp_drift_m"], "max_slip_rad": mon.diag["max_grasp_drift_rad"], "cup_dropped": bool(not last["pads"] and bool(last["cup_contacts"]))},
                   "cup_rise_max_m": max((r_["cup_low_z"] - mine["cup_low0"] for r_ in cont), default=None), "cup_rise_final_m": last["cup_low_z"] - mine["cup_low0"],
                   "eef_deviation_from_expert": {"expert_steps": len(exp_eef), "time_aligned_steps": n,
                                                 "time_aligned_mean_m": float(np.linalg.norm(eef[:n] - exp_eef[:n], axis=1).mean()) if n else None,
                                                 "time_aligned_max_m": float(np.linalg.norm(eef[:n] - exp_eef[:n], axis=1).max()) if n else None,
                                                 "to_expert_path_mean_m": float(dist_path.mean()) if len(dist_path) else None, "to_expert_path_max_m": float(dist_path.max()) if len(dist_path) else None,
                                                 "final_eef_minus_expert_extraction_end_m": (eef[-1] - exp_eef[-1]).tolist() if len(eef) and len(exp_eef) else None},
                   "adapter": {"min_binary_margin": min((i["binary_margin"] for i in adapter), default=None), "clipped_steps": sum(i["clipped"] for i in adapter), "unused_abs_max": max((i["unused_abs_max"] for i in adapter), default=None)},
                   "gripper_open_commands_after_checkpoint": int(sum(r_["action"][6] < 0 for r_ in rows)), "base_mode_steps_after_checkpoint": int(sum(r_["action"][11] > 0 for r_ in rows)),
                   "inference_s_mean": float(np.mean(infer)) if infer else None}
        if mode == "planner":
            np.savez(out / "planner_continuation.npz", actions=np.array(acts), fingerprints=np.array(fps_after), checkpoint_step=tg, checkpoint_fingerprint=st["checkpoint"]["fingerprint_sha256"])
        if mode == "verify":
            k = min(len(fps_after), len(ref["fingerprints"]))
            mism = [i for i in range(k) if fps_after[i] != str(ref["fingerprints"][i])]
            summary["verification"] = {"steps_compared": k, "planner_steps": int(len(ref["fingerprints"])), "first_mismatch_step": (tg + 1 + mism[0]) if mism else None, "mismatched_steps": len(mism),
                                       "bit_identical": bool(not mism and k == len(ref["fingerprints"]))}
        np.savez_compressed(out / "steps.npz", action=np.array([r_["action"] for r_ in log.rows]), eef_pos=np.array([r_["obs.eef_pos"] for r_ in log.rows]), obj_pos=np.array([r_["priv.obj_pos"] for r_ in log.rows]),
                            joint_pos=np.array([r_["obs.joint_pos"] for r_ in log.rows]), arm_clear_m=np.array([r_["arm_clear_m"] for r_ in trace]), cup_clear_m=np.array([r_["cup_clear_m"] for r_ in trace]),
                            pads=np.array([len(r_["pads"]) for r_ in trace]), checkpoint_step=tg)
        (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
        return summary, {"trace": cont}


def main():
    proto = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    g = None
    for line in sys.stdin:
        req = json.loads(line)
        try:
            res = None
            if req["op"] == "init":
                g = Continuation(req["seed"], "measuring_cup")
            elif req["op"] == "close":
                proto.write(json.dumps({"ok": True, "result": None}) + "\n")
                break
            elif req["op"] == "continuation":
                res, tr = g.continuation(req.get("config", {}))
                if tr is not None and req.get("trace_path"):
                    Path(req["trace_path"]).write_text(json.dumps(tr, default=float))
            else:
                raise ValueError(req["op"])
            proto.write(json.dumps({"ok": True, "result": res}, default=float) + "\n")
        except Exception:
            proto.write(json.dumps({"ok": False, "error": traceback.format_exc()}) + "\n")
    if g is not None:
        g.env.close()


if __name__ == "__main__":
    main()
