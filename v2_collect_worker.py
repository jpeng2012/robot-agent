#!/usr/bin/env python3
"""V2 demonstration collector (worker). Runs the frozen V1 complete-task pipeline once in the registered environment
and records a V2 episode (v2_dataset.py): policy cameras, proprioception, the exact environment actions, phase labels,
privileged object state, and the outcome. The pipeline is imported unchanged from v1_task_worker.py.

Recording is read-only: before each env.step the live state is read (never written) and the action is passed through
unchanged; frames are rendered by the V1 Recorder from a separate copy of the model after the step returns.

Ops (JSON lines on stdin, as the V1 workers): init {seed}; collect {config: {out_dir, cameras, width, height, grasp_dir}}; close."""
import importlib.util
import json
import os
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


V1W = _load("v1_task_worker")
DS = _load("v2_dataset")
CAMERAS = ["robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand"]


def _quat(R):
    import mujoco
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).reshape(-1))
    return q


def camera_calibration(m, name, width, height):
    """Model camera parameters: pinhole intrinsics for the rendered size and the fixed pose in the parent body frame."""
    import mujoco
    i = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, name)
    f = 0.5 * height / np.tan(np.radians(float(m.cam_fovy[i])) / 2)
    return {"model_camera": name, "parent_body": m.body(m.cam_bodyid[i]).name, "fovy_deg": float(m.cam_fovy[i]), "fx": f, "fy": f, "cx": width / 2, "cy": height / 2,
            "pos_in_parent": m.cam_pos[i].tolist(), "quat_wxyz_in_parent": m.cam_quat[i].tolist(), "convention": "MuJoCo camera: looks along -z, +y up", "renderer": "visual geometry only (collision group hidden)"}


class StepLog:
    """Observation before each environment step and the action passed to it. Reads the live data only."""

    def __init__(self, g):
        self.g, self.rows = g, []

    def before(self, a):
        g, d = self.g, self.g.d
        b = g.obj_bid["obj"]
        Rb = d.xmat[g.base_bid].reshape(3, 3)
        try:
            native = int(bool(g.env._check_success()))
        except Exception:
            native = -1
        self.rows.append({"timestamp": float(d.time), "action": np.asarray(a, float).copy(),
                          "obs.joint_pos": d.qpos[g.qadr].copy(), "obs.joint_vel": d.qvel[g.vadr].copy(), "obs.eef_pos": g.eef(d), "obs.eef_quat": _quat(g.eef_R(d)),
                          "obs.gripper_qpos": d.qpos[g._finger_q()].copy(), "obs.base_pose": np.array([d.xpos[g.base_bid][0], d.xpos[g.base_bid][1], np.arctan2(Rb[1, 0], Rb[0, 0])]),
                          "priv.obj_pos": d.xpos[b].copy(), "priv.obj_quat": _quat(d.xmat[b].reshape(3, 3)), "priv.arm_clear_m": float(g.arm_clear(d)[0]), "priv.obj_clear_m": float(g.obj_clear(d)[0]),
                          "priv.native_success": native})


class PolicyRecorder(V1W.Recorder):
    """The V1 recorder plus, per frame and camera, the number of pixels in which the object is visible (occlusion
    included): the frame is rendered a second time on the rendering copy with the object transparent and compared."""

    def __init__(self, g, *a):
        super().__init__(g, *a)
        m, b = g.m, g.obj_bid["obj"]
        self.obj_geoms = [i for i in range(m.ngeom) if m.body_rootid[m.geom_bodyid[i]] == m.body_rootid[b]]
        self.obj_px = []

    def capture(self, env_timestep):
        super().capture(env_timestep)                                  # leaves the current state in the rendering copy
        keep, px = self.mr.geom_rgba.copy(), []
        for _, cam in self.cams:
            self.r.update_scene(self.ds, camera=cam, scene_option=self.opt)
            a = self.r.render().astype(int)
            self.mr.geom_rgba[self.obj_geoms, 3] = 0.0
            self.r.update_scene(self.ds, camera=cam, scene_option=self.opt)
            px.append(int((np.abs(self.r.render().astype(int) - a).sum(axis=2) > 12).sum()))
            self.mr.geom_rgba[:] = keep
        self.obj_px.append(px)


class Collect(V1W.Task):
    def collect(self, cfg):
        import mujoco
        env, d, m = self.env, self.d, self.m
        if DS.split_of(self.seed) in ("v1_heldout_reserved", "unassigned"):
            raise ValueError(f"seed {self.seed} is in split '{DS.split_of(self.seed)}': not collected")
        out = ROOT / cfg["out_dir"]
        if (out / "episode.json").exists():
            raise ValueError("episode exists: not overwritten")
        names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_CAMERA, i) for i in range(m.ncam)]
        cams = cfg.get("cameras", CAMERAS)
        if any(c not in names for c in cams):
            raise ValueError(f"camera not in the model: {cams}; available: {names}")
        W_, H_, fps = int(cfg.get("width", 256)), int(cfg.get("height", 256)), int(round(1.0 / env.control_timestep))
        rec = PolicyRecorder(self, out / "videos", [{"id": c, "name_in_model": c} for c in cams], W_, H_, fps)
        log = StepLog(self)
        orig_step = env.step

        def step(a):                                                   # the action passes through unchanged
            log.before(a)
            r = orig_step(a)
            rec.capture(env.timestep)
            return r
        # The frozen registered integration (f048_worker.integrate) was written for scenes blocked at reset and returns
        # without running when the frozen retreat preflight says "not_needed". For those scenes the collector lets the
        # same frozen handover, planning, extraction and placement start from the reset state (zero retreat steps), as
        # the frozen scratch path does. No planner, monitor or threshold is involved in this pass-through.
        orig_rr, passthrough = self._retreat_reg, {"used": False}

        def retreat_reg(c):
            rt, tr_r = orig_rr(c)
            rt, used = DS.retreat_passthrough(rt)
            passthrough["used"] = passthrough["used"] or used
            return rt, tr_r
        self._retreat_reg = retreat_reg
        t_start = int(env.timestep)
        rec.capture(env.timestep)                                      # the reset observation
        env.step = step
        try:
            res, tr = self.reg_task({k: cfg[k] for k in ("grasp_dir", "placement_reserve_steps", "total_horizon") if k in cfg})      # frozen V1 path, no V1 cameras
        finally:
            del env.step                                               # back to the class method
            del self._retreat_reg
            rec.close()
        T = len(log.rows)
        assert t_start == 0 and T == int(env.timestep) and len(rec.meta) == T + 1, f"steps {T}, env {int(env.timestep)}, frames {len(rec.meta)}"
        assert [f["true_env_timestep"] for f in rec.meta] == list(range(T + 1)), "a frame does not follow every environment step"
        if T == 0:                                                     # nothing was executed (for example declined at preflight): no episode
            return {"episode": None, "n_steps": 0, "v1_result": res,
                    "outcome": {"label": res.get("outcome"), "success": False, "failure_stage": DS.failure_stage(res), "integration_outcome": (res.get("integration") or {}).get("outcome"),
                                "retreat_not_needed_passthrough": passthrough["used"]}}, tr
        names_t = ["retreat_" + r["phase"] for r in ((tr or {}).get("retreat_trace") or {}).get("trace", [])] + [x["phase"] for x in (tr or {}).get("extraction_trace") or []]
        phases, lab = [], np.full(T, -1)
        if len(names_t) == T:                                          # otherwise the labels stay unknown
            for t, n in enumerate(names_t):
                if n not in phases:
                    phases.append(n)
                lab[t] = phases.index(n)
        col = lambda k: np.array([r[k] for r in log.rows])
        steps = {k: col(k) for k in DS.STEP_KEYS if k in log.rows[0]} if T else {}
        steps.update({"frame_index": np.arange(T), "obs.state_valid": np.ones(T, bool), "label.phase": lab})
        priv = {k: col(k) for k in DS.PRIV_KEYS if k != "priv.valid"}
        priv["priv.valid"] = np.ones(T, bool)
        priv["priv.obj_pixels"] = np.array(rec.obj_px[:T])
        b = self.obj_bid["obj"]
        v = (self.verts(d) - d.xpos[b]) @ d.xmat[b].reshape(3, 3)       # cup vertices in the object frame
        models = {}
        for k, o in getattr(env, "objects", {}).items():
            models[k] = str(getattr(o, "mjcf_path", None) or getattr(o, "name", "")).split("/objects/")[-1]
        integ = res.get("integration") or {}
        st = res.get("stop") or (integ.get("stopped_state") or {}).get("stop") or (((integ.get("phases") or {}).get("retreat") or {}).get("stop_reason") and {"reason": integ["phases"]["retreat"]["stop_reason"], "phase": "retreat"})
        ok = res.get("outcome") == "task_complete_native_success"
        meta = DS.write_episode(out, {
            "episode_id": cfg.get("episode_id", f"seed{self.seed}"), "seed": self.seed, "task": "PickPlaceDrawerToCounter", "layout": 1, "style": 1, "robot": "PandaOmron", "object_category": "measuring_cup",
            "instruction": cfg.get("instruction", DS.INSTRUCTION),
            "source": {"kind": "registered", "policy": "frozen V1 geometric planner (v1_task_worker.py), one attempt", "config": {k: v_ for k, v_ in cfg.items() if k != "out_dir"}},
            "fps": fps, "control_dt_s": float(env.control_timestep),
            "cameras": [{"id": c, "file": f"videos/{c}.mp4", "width": W_, "height": H_, "frames": len(rec.meta), "training_configuration": True, "calibration": camera_calibration(m, c, W_, H_)} for c in cams], "phases": phases,
            "outcome": {"label": res.get("outcome"), "success": bool(ok), "native_success_checker": "environment _check_success on the 20 verification steps and the final state",
                        "monitor_stop": st is not None, "stop": st, "steps": T, "horizon": (res.get("steps") or {}).get("total_horizon"),
                        "stages": res.get("skills"), "failure_stage": DS.failure_stage(res), "extraction_complete": bool((res.get("extraction") or {}).get("complete")),
                        "integration_outcome": (res.get("integration") or {}).get("outcome"), "retreat_not_needed_passthrough": passthrough["used"], "placement_offset_m": ((res.get("handover") or {}).get("clearance_plan") or {}).get("chosen_dx_m")}},
            steps, priv, {"object": {"category": "measuring_cup", "models": models, "aabb_object_frame_m": {"min": v.min(0).tolist(), "max": v.max(0).tolist()}},
                          "placement": ((res.get("handover") or {}).get("clearance_plan") or {})})
        return {"episode": meta["episode_id"], "n_steps": T, "outcome": meta["outcome"], "split": meta["split"], "frames": len(rec.meta), "capture_overhead_s": round(rec.overhead_s, 2), "v1_result": res}, tr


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
                g = Collect(req["seed"], "measuring_cup")
            elif req["op"] == "close":
                proto.write(json.dumps({"ok": True, "result": None}) + "\n")
                break
            elif req["op"] == "collect":
                res, tr = g.collect(req.get("config", {}))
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
