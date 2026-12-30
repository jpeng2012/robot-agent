#!/usr/bin/env python3
"""Closed-loop policy rollout in the registered environment (simulator environment's Python), recorded as a V2 episode.

The policy sees only what the dataset gave it: the three policy cameras, the 26-D state and the instruction. Its raw
output goes through the inference adapter (v2_dataset.project_action) before env.step.

Monitor (for learned-policy rollouts in simulation only): v2_dataset.RolloutMonitor on the frozen measurement code
(f042 observe). It keeps the frozen stop rules with the frozen thresholds: robot-fixture contact, non-gripper robot-cup
contact, cup contact with a fixture it was not resting on, joint margin, arm clearance (0.018 m), base drift, cup
disturbed before the grasp, in-hand slip, sustained pad loss and carried-cup clearance (0.018 m). Where the frozen
executor keys a rule to a planner phase, the phase is inferred from the simulator state. Not applicable to a policy and
not evaluated: path-tracking and orientation-tracking errors and the 0.03 m free-space arm clearance (0.018 m is used
everywhere). On a stop no further command is issued. This is not a safety validation.

Success and termination: v2_dataset.ExtractionEvaluator, independent of the planner; step limit otherwise.

Ops: init {seed}; rollout {config: {checkpoint, server_python, out_dir, max_steps, execute_steps, image_size, state_frame, instruction}}; close."""
import base64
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


C = _load("v2_collect_worker")
DS, V1W = C.DS, C.V1W
E1 = V1W.E1
KEYS = {"robot0_agentview_left": "observation.images.camera1", "robot0_agentview_right": "observation.images.camera2", "robot0_eye_in_hand": "observation.images.camera3"}
LIMITS = DS.MONITOR_LIMITS

FROZEN = {"joint_margin_rad": E1["joint_margin_stop_rad"], "arm_clear_m": E1["near_clear_stop_m"], "base_drift_m": E1["base_drift_stop_m"], "slip_m": E1["slip_stop_m"], "slip_rad": E1["slip_rot_stop_rad"],
          "pad_loss_steps": E1["pad_loss_sustain_steps"], "cup_disturb_m": E1["cup_disturb_stop_m"], "close_steps": E1["close_steps"], "cup_clear_m": E1["near_clear_stop_m"]}
assert all(LIMITS[k] == v for k, v in FROZEN.items()), "rollout limits differ from the frozen constants"


class Rollout(C.Collect):
    def rollout(self, cfg):
        env, d, m = self.env, self.d, self.m
        assert int(env.timestep) == 0
        if DS.split_of(self.seed) not in ("train", "val", "v1_development"):
            raise ValueError(f"seed {self.seed}: split '{DS.split_of(self.seed)}' is not allowed for rollouts")
        out = ROOT / cfg["out_dir"]
        if (out / "episode.json").exists():
            raise ValueError("episode exists: not overwritten")
        max_steps, K, size, frame = int(cfg.get("max_steps", 750)), int(cfg.get("execute_steps", 10)), int(cfg.get("image_size", 512)), cfg.get("state_frame", "base")
        task = cfg.get("instruction", DS.EXTRACTION_INSTRUCTION)
        self.prep()                                                    # frozen contact sets (target, resting geometry); reads a copy of the state
        self.x, self.dry, self.t, self.trace, self.rel0 = d, False, 0, [], None
        b = self.obj_bid["obj"]
        self.cup0, self.cup_low0, self.base0 = d.xpos[b].copy(), float(self.verts(d)[:, 2].min()), d.xpos[self.base_bid].copy()
        obs0 = lambda grip: self.observe("policy", self.eef(d), self.eef_R(d), (self.eef(d), self.eef(d)), self.eef_R(d), np.zeros(3), np.zeros(3), grip)
        mon, ev = DS.RolloutMonitor(LIMITS), DS.ExtractionEvaluator(self.cup_low0)
        start_violation, _ = mon.update(obs0(-1.0), -1.0)
        mon = DS.RolloutMonitor(LIMITS)                                # the reset record is not a step
        fps = int(round(1.0 / env.control_timestep))
        rec = C.PolicyRecorder(self, out / "videos", [{"id": c, "name_in_model": c} for c in KEYS], size, size, fps)
        log = C.StepLog(self)
        srv = subprocess.Popen([cfg["server_python"], str(ROOT / "v2_policy_server.py"), cfg["checkpoint"]], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(out / "policy_server.log", "w"), text=True,
                               env={**os.environ, "HF_HUB_OFFLINE": "1"})
        ready = json.loads(srv.stdout.readline())
        assert ready.get("ready"), ready
        queue, stop, adapter, infer, trace, base_pose0, success = [], None, [], [], [], None, False
        rec.capture(env.timestep)
        try:
            if start_violation:
                stop = {"reason": "start state: " + start_violation, "step": 0}
            while stop is None and not success and int(env.timestep) < max_steps:
                if not queue:
                    frames = rec.frames()                              # same renderer and cameras as the recorded frames
                    log.before(np.zeros(12))                           # read the observation exactly as the collector does
                    row = log.rows.pop()
                    if base_pose0 is None:
                        base_pose0 = row["obs.base_pose"].copy()
                    state = (np.concatenate([row[k] for k in DS.STATE_KEYS]) if frame == "world" else
                             DS.base_frame_state(row["obs.joint_pos"], row["obs.joint_vel"], row["obs.eef_pos"], row["obs.eef_quat"], row["obs.gripper_qpos"], row["obs.base_pose"], base_pose0)).astype(np.float32)
                    req = {"op": "act", "state": state.tolist(), "task": task, "shape": [size, size], "seed": int(env.timestep),
                           "images": {KEYS[c]: base64.b64encode(np.ascontiguousarray(f).tobytes()).decode() for c, f in zip(KEYS, frames)}}
                    srv.stdin.write(json.dumps(req) + "\n")
                    srv.stdin.flush()
                    rep = json.loads(srv.stdout.readline())
                    if not rep["ok"]:
                        stop = {"reason": "policy server error", "step": int(env.timestep), "detail": rep["error"][-800:]}
                        break
                    infer.append(rep["inference_s"])
                    queue = [np.array(a) for a in rep["chunk"][:K]]
                raw = queue.pop(0)
                a, info = DS.project_action(raw)
                adapter.append(info)
                log.before(a)
                env.step(a)
                rec.capture(env.timestep)
                self.t = int(env.timestep)
                r = obs0(float(a[6]))
                trace.append(r)
                why, set_ref = mon.update(r, float(a[6]))
                if set_ref:                                            # grasp reference for the in-hand drift, as the frozen executor sets it after closing
                    Re = self.eef_R(d)
                    self.rel0 = (Re.T @ (d.xpos[b] - self.eef(d)), Re.T @ d.xmat[b].reshape(3, 3))
                if why:
                    stop = {"reason": why, "step": int(env.timestep)}
                elif ev.update(r):
                    success = True
        finally:
            try:
                srv.stdin.write(json.dumps({"op": "close"}) + "\n")
                srv.stdin.flush()
                srv.wait(timeout=30)
            except Exception:
                srv.kill()
            rec.close()
        T = len(log.rows)
        last = trace[-1] if trace else None
        summary = {"seed": self.seed, "task": "extraction", "steps": T, "max_steps": max_steps, "execute_steps_per_chunk": K, "chunks": len(infer), "state_frame": frame, "image_size": size,
                   "extraction_success": bool(success), "success_step": ev.success_step, "criteria_first_all_true_step": ev.first, "final_criteria": ev.criteria(last) if last else None,
                   "stop": stop, "ended_by": "success" if success else "monitor_stop" if stop else "step_limit", "limits": LIMITS, "goal": DS.EXTRACTION_GOAL,
                   "grasp_success": mon.diag["grasp_step"] is not None, "lifted": mon.diag["lift_step"] is not None, "carried": mon.diag["carried_step"] is not None, "diagnostics": mon.diag,
                   "min_arm_clear_m": min((r["arm_clear_m"] for r in trace), default=None), "min_joint_margin_rad": min((min(r["joint_margins"]) for r in trace), default=None),
                   "max_base_drift_m": max((r["base_drift_m"] for r in trace), default=None), "robot_fixture_contact_steps": sum(bool(r["robot_fixture_contacts"]) for r in trace),
                   "cup_rise_max_m": max((r["cup_low_z"] - self.cup_low0 for r in trace), default=None), "cup_rise_final_m": (last["cup_low_z"] - self.cup_low0) if last else None,
                   "gripper_closed_steps": int(sum(row["action"][6] > 0 for row in log.rows)), "base_mode_steps": int(sum(row["action"][11] > 0 for row in log.rows)),
                   "adapter": {"min_binary_margin": min((i["binary_margin"] for i in adapter), default=None), "clipped_steps": sum(i["clipped"] for i in adapter), "unused_abs_max": max((i["unused_abs_max"] for i in adapter), default=None)},
                   "inference_s_mean": float(np.mean(infer)) if infer else None}
        if T:
            col = lambda k: np.array([r_[k] for r_ in log.rows])
            steps = {k: col(k) for k in DS.STEP_KEYS if k in log.rows[0]}
            steps.update({"frame_index": np.arange(T), "obs.state_valid": np.ones(T, bool), "label.phase": np.zeros(T)})
            priv = {k: col(k) for k in DS.PRIV_KEYS if k != "priv.valid"}
            priv.update({"priv.valid": np.ones(T, bool), "priv.obj_pixels": np.array(rec.obj_px[:T])})
            label = "policy_extraction_success" if success else ("policy_rollout_stopped" if stop else "policy_rollout_step_limit")
            DS.write_episode(out, {"episode_id": cfg.get("episode_id", f"rollout_seed{self.seed}"), "seed": self.seed, "task": "PickPlaceDrawerToCounter", "layout": 1, "style": 1, "robot": "PandaOmron", "object_category": "measuring_cup",
                                   "instruction": task, "source": {"kind": "registered", "policy": "learned policy rollout", "checkpoint": cfg["checkpoint"], "execute_steps_per_chunk": K}, "fps": fps,
                                   "control_dt_s": float(env.control_timestep), "cameras": [{"id": c, "file": f"videos/{c}.mp4", "width": size, "height": size, "frames": len(rec.meta), "training_configuration": True,
                                                                                                "calibration": C.camera_calibration(m, c, size, size)} for c in KEYS],
                                   "phases": ["policy"], "outcome": {"label": label, "success": False, "extraction_success": bool(success), "monitor_stop": stop is not None, "stop": stop, "steps": T, "horizon": max_steps,
                                                                      "failure_stage": "policy_rollout", "note": "success is reserved for the native complete task; extraction_success is the skill outcome"}},
                             steps, priv, {"object": {}, "rollout": summary})
        return summary, {"trace": trace}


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
                g = Rollout(req["seed"], "measuring_cup")
            elif req["op"] == "close":
                proto.write(json.dumps({"ok": True, "result": None}) + "\n")
                break
            elif req["op"] == "rollout":
                res, tr = g.rollout(req.get("config", {}))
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
