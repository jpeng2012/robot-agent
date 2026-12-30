#!/usr/bin/env python3
"""V2 demonstration dataset: episode format, validation, action-chunk indexing, scene-level splits and the converter
for the existing V1 registered recording. Needs numpy (and imageio with ffmpeg for video checks); runs no simulation.

  python v2_dataset.py convert-v1 <out_dir>          the registered seed-36 V1 recording -> one episode (originals only read)
  python v2_dataset.py validate <episode_dir> [--video-sync <camera>]
  python v2_dataset.py describe <episode_dir>

Episode directory (schema v2.0)
  episode.json        metadata: source, instruction, cameras, action and state conventions, phases, outcome
  steps.npz           TRAINING INPUTS AND TARGETS ONLY, one row per control step t = 0..T-1 (observation BEFORE action t)
  privileged.npz      simulator ground truth for auxiliary supervision and analysis; never a policy input
  privileged.json     static privileged information (object model, geometry)
  videos/<camera>.mp4 T+1 frames: frame t is the observation at step t, frame T the terminal observation

Conventions: world frame is the simulator's (z up, metres); quaternions are (w, x, y, z); the action is the 12-D
environment action exactly as passed to env.step (ACTION_LAYOUT); time is simulator time in seconds."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

SCHEMA = "v2.0"
ROOT = Path(__file__).resolve().parent
ACTION_LAYOUT = ["arm_dx", "arm_dy", "arm_dz", "arm_drx", "arm_dry", "arm_drz", "gripper", "base_x", "base_y", "base_yaw", "torso", "base_mode"]
ACTION_NOTE = ("normalized to [-1, 1]. Arm: operational-space delta in the robot base frame; +-1 is 0.05 m (translation) or 0.5 rad (rotation, axis-angle) per step. "
               "Gripper: -1 open, +1 close. base_mode: -1 arm control, +1 base control")
ARM_OUTPUT_MAX = np.array([0.05, 0.05, 0.05, 0.5, 0.5, 0.5])
# Control semantics per action dimension (environment action split: arm 0-5, gripper 6, base 7-9, torso 10, mode 11).
ACTION_SEMANTICS = {
    "arm (0-5)": "continuous; active when base_mode = -1, zero during base control",
    "gripper (6)": "discrete in the demonstrations: -1 open, +1 close (the controller accepts a continuous value)",
    "base_x, base_y (7-8)": "continuous joint-velocity command; non-zero only during the base retreat (base_mode = +1)",
    "base_yaw (9)": "unused: always 0",
    "torso (10)": "unused: always 0",
    "base_mode (11)": "discrete switch: -1 arm control, +1 base control"}
ACTION_CONTINUOUS, ACTION_DISCRETE, ACTION_UNUSED = [0, 1, 2, 3, 4, 5, 7, 8], [6, 11], [9, 10]
SUCCESS_LABEL = "task_complete_native_success"
STEP_KEYS = {                                                           # the only arrays allowed in steps.npz
    "timestamp": (None, "f8"), "frame_index": (None, "i4"), "action": (12, "f4"),
    "obs.joint_pos": (7, "f4"), "obs.joint_vel": (7, "f4"), "obs.eef_pos": (3, "f4"), "obs.eef_quat": (4, "f4"),
    "obs.gripper_qpos": (2, "f4"), "obs.base_pose": (3, "f4"),         # base: x, y, yaw in the world frame
    "obs.state_valid": (None, "?"),                                     # False where proprioception was not recorded (NaN rows)
    "label.phase": (None, "i2"),                                        # index into episode.json["phases"]; -1 unknown
}
STATE_KEYS = ["obs.joint_pos", "obs.joint_vel", "obs.eef_pos", "obs.eef_quat", "obs.gripper_qpos", "obs.base_pose"]
PRIV_KEYS = {"priv.obj_pos": (3, "f4"), "priv.obj_quat": (4, "f4"), "priv.arm_clear_m": (None, "f4"), "priv.obj_clear_m": (None, "f4"),
             "priv.native_success": (None, "i1"),                       # 1 true, 0 false, -1 not evaluated
             "priv.valid": (None, "?")}
PRIV_OPTIONAL = {"priv.obj_pixels": (3, "i4")}                         # object pixels visible per camera (episode.json camera order), occlusion included
POLICY_INPUT_KEYS = list(STATE_KEYS)                                    # with the camera frames and the instruction: everything a policy may observe
NOT_POLICY_INPUTS = ["label.phase", "timestamp", "frame_index", "privileged.npz", "privileged.json", "outcome"]
# Scene (seed) partition. Seeds 0-79 were used to develop the V1 planner; 80-259 are the historical held-out extraction
# blocks and are never used for training or model selection. V2 data uses fresh seeds.
SPLITS = {"v1_development": (0, 79), "v1_heldout_reserved": (80, 259), "train": (1000, 1999), "val": (2000, 2099), "test": (2100, 2299)}
TRAINABLE = ("train",)


def split_of(seed):
    for name, (a, b) in SPLITS.items():
        if a <= seed <= b:
            return name
    return "unassigned"


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write_episode(out_dir, meta, steps, priv, priv_static):
    """Writes the non-video parts of one episode. meta must already describe the cameras under out_dir/videos."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    T = len(steps["action"])
    for name, table, arrs in (("steps", STEP_KEYS, steps), ("privileged", {**PRIV_KEYS, **{k: v for k, v in PRIV_OPTIONAL.items() if k in priv}}, priv)):
        extra, missing = set(arrs) - set(table), set(table) - set(arrs)
        assert not extra and not missing, f"{name}: unexpected {sorted(extra)}, missing {sorted(missing)}"
        np.savez_compressed(out / f"{name}.npz", **{k: np.asarray(arrs[k], dtype=table[k][1]).reshape((T,) if table[k][0] is None else (T, table[k][0])) for k in table})
    (out / "privileged.json").write_text(json.dumps(priv_static, indent=1, default=float))
    meta = {"schema": SCHEMA, **meta, "n_steps": T, "action_layout": ACTION_LAYOUT, "action_note": ACTION_NOTE, "action_semantics": ACTION_SEMANTICS,
            "policy_inputs": {"state": POLICY_INPUT_KEYS, "images": "videos listed under cameras", "language": "instruction"}, "not_policy_inputs": NOT_POLICY_INPUTS, "quaternion_order": "wxyz", "frame": "simulator world, z up, metres",
            "observation_alignment": "row t and video frame t are the observation before action t; frame n_steps is the terminal observation",
            "split": split_of(int(meta["seed"])), "privileged": {"files": ["privileged.npz", "privileged.json"], "policy_input": False}}
    (out / "episode.json").write_text(json.dumps(meta, indent=1, default=float))
    return meta


def load_episode(ep_dir, privileged=False):
    """Returns (meta, steps). Privileged arrays are returned only on request, as a third value."""
    ep = Path(ep_dir)
    meta = json.loads((ep / "episode.json").read_text())
    steps = dict(np.load(ep / "steps.npz"))
    if not privileged:
        return meta, steps
    return meta, steps, dict(np.load(ep / "privileged.npz"))


def failure_stage(res):
    """First stage that did not complete in a V1 complete-task result, or None for complete native success.
    Extraction alone is never success: every later stage has to hold as well."""
    if res.get("outcome") == SUCCESS_LABEL:
        return None
    sk = res.get("skills")
    if not sk:                                                          # nothing of the extraction was executed
        o = str((res.get("integration") or {}).get("outcome") or res.get("outcome") or "")
        return "retreat" if o.startswith("retreat") else "handover" if o.startswith("halted") else "planning"
    for name in ("grasp", "lift", "extraction"):
        if not sk.get(name):
            return "approach_or_grasp" if name == "grasp" else name
    if sk.get("placement_handover") != "started":
        return "placement_handover"
    for name in ("placement", "release", "verification"):
        if not sk.get(name):
            return name
    return "native_check"


def retreat_passthrough(rt):
    """Collector rule for scenes that need no base retreat. The frozen registered integration only continues after a
    retreat with outcome "recovered"; a frozen preflight result of "not_needed" is relabelled so that the same frozen
    handover, planning, extraction and placement run from the reset state. Every other outcome (declined, stopped,
    failed) is returned untouched, so a scene the frozen retreat refused is never run. Returns (result, used)."""
    if rt.get("outcome") == "not_needed":
        return {**rt, "outcome": "recovered"}, True
    return rt, False


def action_violations(a):
    """Reasons why a 12-D action is not a valid environment action under the demonstration conventions (empty: valid)."""
    a = np.asarray(a, float)
    if a.shape != (12,) or not np.isfinite(a).all():
        return ["shape or non-finite value"]
    bad = []
    if np.abs(a).max() > 1.0 + 1e-6:
        bad.append("outside [-1, 1]")
    if not np.isin(a[ACTION_DISCRETE], (-1.0, 1.0)).all():
        bad.append("gripper or base_mode not binary")
    if (a[ACTION_UNUSED] != 0).any():
        bad.append("unused channel non-zero")
    if a[11] > 0 and (a[:6] != 0).any():
        bad.append("arm command during base control")
    if a[11] < 0 and (a[7:9] != 0).any():
        bad.append("base command during arm control")
    return bad


def project_action(a):
    """Inference adapter: maps a raw policy output to a valid environment action. Binary channels take the sign of the
    prediction, unused channels are set to zero, the inactive group (arm or base) is zeroed according to the mode, and
    continuous channels are clipped. Returns (action, info); info reports how far the raw output was from valid, so a
    policy that is ambiguous on a discrete channel is visible and not silently repaired."""
    raw = np.asarray(a, float).reshape(12)
    if not np.isfinite(raw).all():
        raise ValueError("non-finite policy action")
    out = np.clip(raw, -1.0, 1.0)
    out[ACTION_DISCRETE] = np.where(raw[ACTION_DISCRETE] >= 0, 1.0, -1.0)
    out[ACTION_UNUSED] = 0.0
    if out[11] > 0:
        out[:6] = 0.0
    else:
        out[7:9] = 0.0
    info = {"binary_margin": float(np.abs(raw[ACTION_DISCRETE]).min()), "unused_abs_max": float(np.abs(raw[ACTION_UNUSED]).max()),
            "clipped": bool((np.abs(raw[ACTION_CONTINUOUS]) > 1.0).any()), "inactive_group_abs_max": float(np.abs(raw[:6] if out[11] > 0 else raw[7:9]).max())}
    assert not action_violations(out)
    return out, info


ROLLOUT_LIMITS = {"joint_margin_rad": 0.05, "arm_clear_m": 0.018, "base_drift_m": 0.002}      # the frozen V1 values (checked against the frozen constants by the rollout worker)


def rollout_violation(r, limits=ROLLOUT_LIMITS):
    """Phase-independent frozen stop rules applied to one frozen trace record during a learned-policy rollout.
    Returns the reason for a stop, or None."""
    if r["robot_fixture_contacts"]:
        return f"non-target contact {r['robot_fixture_contacts'][:3]}"
    bad = [c["geom"] for c in r["robot_cup_contacts"] if not c["gripper"]]
    if bad:
        return f"robot-cup contact (non-gripper) {bad[:3]}"
    if r["cup_new_contacts"]:
        return f"cup contact {r['cup_new_contacts'][:3]}"
    if min(r["joint_margins"]) < limits["joint_margin_rad"]:
        return f"joint margin {min(r['joint_margins']):.4f} rad < {limits['joint_margin_rad']}"
    if r["arm_clear_m"] < limits["arm_clear_m"]:
        return f"clearance {r['arm_clear_m']:.4f} m < {limits['arm_clear_m']} ({r['arm_pair']})"
    if r["base_drift_m"] > limits["base_drift_m"]:
        return f"base drift {r['base_drift_m']:.4f} m"
    return None


# ----------------------------------------------------------------------------------------------------------------------
# Learned-policy rollouts: monitor and extraction evaluator. Both read frozen trace records (simulator ground truth) and
# are used by the rollout worker only; nothing here is a policy input.
EXTRACTION_INSTRUCTION = "take the measuring cup out of the drawer and hold it above the counter"
MONITOR_LIMITS = {**ROLLOUT_LIMITS, "cup_clear_m": 0.018, "slip_m": 0.01, "slip_rad": 0.15, "pad_loss_steps": 3, "cup_disturb_m": 0.005, "close_steps": 25, "carried_confirm_steps": 5}
EXTRACTION_GOAL = {"cup_rise_m": 0.20, "cup_clear_m": 0.018, "joint_speed_rad_s": 0.15, "hold_steps": 10}      # accepts all eight F002 expert segments (docs/v2_f004)


class RolloutMonitor:
    """Frozen stop rules for a learned policy. The frozen executor ties several rules to planner phases; here the
    phase is inferred from the simulator state:
      grasped  gripper commanded closed for 25 consecutive steps with both pads on the cup (the frozen close duration)
      carried  grasped, cup touching nothing but the gripper, and its clearance at or above the limit for 5 steps
    Rules: the phase-independent ones (rollout_violation); before the grasp, cup moved more than 5 mm; once grasped and
    off its support, in-hand slip and sustained pad loss; once carried, cup clearance below 0.018 m.
    update() returns (stop reason or None, set_grasp_reference flag)."""

    def __init__(self, limits=MONITOR_LIMITS):
        self.L, self.closed, self.grasped, self.lifted, self.carried, self.clear_ok, self.pads_lost = limits, 0, False, False, False, 0, 0
        self.diag = {"grasp_step": None, "lift_step": None, "carried_step": None, "max_grasp_drift_m": 0.0, "max_grasp_drift_rad": 0.0, "pad_loss_steps_while_lifted": 0, "min_carried_cup_clear_m": None,
                     "max_cup_shift_before_grasp_m": 0.0, "gripper_cup_contact_steps_before_grasp": 0}

    def update(self, r, grip):
        L, d, set_ref = self.L, self.diag, False
        why = rollout_violation(r, L)
        self.closed = self.closed + 1 if grip > 0 else 0
        pads = len(r["pads"])
        if not self.grasped:
            d["max_cup_shift_before_grasp_m"] = max(d["max_cup_shift_before_grasp_m"], r["cup_shift_m"])
            d["gripper_cup_contact_steps_before_grasp"] += int(bool(r["robot_cup_contacts"]) and grip < 0)
            if why is None and grip < 0 and r["cup_shift_m"] > L["cup_disturb_m"]:
                why = f"cup moved {r['cup_shift_m']:.4f} m before the grasp"
            if self.closed >= L["close_steps"] and pads == 2:
                self.grasped, set_ref, d["grasp_step"] = True, True, r["t_env"]
        else:
            if not self.lifted and not r["cup_contacts"]:
                self.lifted, d["lift_step"] = True, r["t_env"]
            if self.lifted:
                dm, dr = r.get("grasp_drift_m") or 0.0, r.get("grasp_drift_rad") or 0.0
                d["max_grasp_drift_m"], d["max_grasp_drift_rad"] = max(d["max_grasp_drift_m"], dm), max(d["max_grasp_drift_rad"], dr)
                self.pads_lost = self.pads_lost + 1 if pads < 2 else 0
                d["pad_loss_steps_while_lifted"] += int(pads < 2)
                if why is None and (dm > L["slip_m"] or dr > L["slip_rad"]):
                    why = f"grasp slip: cup moved {dm:.4f} m / {dr:.3f} rad in the hand"
                if why is None and self.pads_lost >= L["pad_loss_steps"]:
                    why = f"pad contact lost for {L['pad_loss_steps']} steps (pads touching: {r['pads']})"
                if not self.carried:
                    self.clear_ok = self.clear_ok + 1 if (not r["cup_contacts"] and r["cup_clear_m"] >= L["cup_clear_m"]) else 0
                    if self.clear_ok >= L["carried_confirm_steps"]:
                        self.carried, d["carried_step"] = True, r["t_env"]
                else:
                    d["min_carried_cup_clear_m"] = r["cup_clear_m"] if d["min_carried_cup_clear_m"] is None else min(d["min_carried_cup_clear_m"], r["cup_clear_m"])
                    if why is None and r["cup_clear_m"] < L["cup_clear_m"]:
                        why = f"carried cup clearance {r['cup_clear_m']:.4f} m < {L['cup_clear_m']} ({r['cup_pair']})"
        return why, set_ref


class ExtractionEvaluator:
    """Independent success test for the extraction skill, from simulator state only (no planner quantity): both pads
    on the cup, the cup touching nothing but the gripper, raised at least 0.20 m above where it rested, at least
    0.018 m from other geometry, arm slower than 0.15 rad/s, all for 10 consecutive steps."""

    def __init__(self, cup_low0, goal=EXTRACTION_GOAL):
        self.low0, self.G, self.run, self.first, self.success_step = float(cup_low0), goal, 0, None, None

    def criteria(self, r):
        G = self.G
        return {"both_pads_on_cup": len(r["pads"]) == 2, "cup_touches_only_the_gripper": not r["cup_contacts"] and all(c["gripper"] for c in r["robot_cup_contacts"]),
                "cup_raised": r["cup_low_z"] - self.low0 >= G["cup_rise_m"], "cup_clear": r["cup_clear_m"] >= G["cup_clear_m"], "arm_at_rest": max(abs(v) for v in r["qd"]) < G["joint_speed_rad_s"]}

    def update(self, r):
        ok = all(self.criteria(r).values())
        self.run = self.run + 1 if ok else 0
        if ok and self.first is None:
            self.first = r["t_env"]
        if self.run >= self.G["hold_steps"] and self.success_step is None:
            self.success_step = r["t_env"]
        return self.success_step is not None


def _quat_mul(a, b):
    w1, x1, y1, z1 = np.moveaxis(np.asarray(a, float), -1, 0)
    w2, x2, y2, z2 = np.moveaxis(np.asarray(b, float), -1, 0)
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], axis=-1)


BASE_STATE_NAMES = ([f"joint_pos_{i}" for i in range(7)] + [f"joint_vel_{i}" for i in range(7)] + ["eef_x_base", "eef_y_base", "eef_z", "eef_qw_base", "eef_qx_base", "eef_qy_base", "eef_qz_base",
                                                                                                    "finger_0", "finger_1", "base_dx", "base_dy", "base_dyaw"])


def base_frame_state(joint_pos, joint_vel, eef_pos, eef_quat, gripper_qpos, base_pose, base_pose0):
    """26-D policy state without scene-dependent world offsets. The end-effector pose is expressed in the current robot
    base frame (height stays the world height), and the base pose is its displacement from the episode start in the
    initial base frame. Quaternion sign: the largest component is made positive. Works on one step or on arrays of steps."""
    eef_pos, eef_quat, base_pose, b0 = (np.asarray(v, float) for v in (eef_pos, eef_quat, base_pose, base_pose0))
    yaw = base_pose[..., 2]
    c, s = np.cos(yaw), np.sin(yaw)
    dx, dy = eef_pos[..., 0] - base_pose[..., 0], eef_pos[..., 1] - base_pose[..., 1]
    p = np.stack([c * dx + s * dy, -s * dx + c * dy, eef_pos[..., 2]], axis=-1)
    qz = np.stack([np.cos(-yaw / 2), np.zeros_like(yaw), np.zeros_like(yaw), np.sin(-yaw / 2)], axis=-1)
    q = _quat_mul(qz, eef_quat)
    big = np.take_along_axis(q, np.abs(q).argmax(axis=-1)[..., None], axis=-1)
    q = q * np.where(big < 0, -1.0, 1.0)
    c0, s0 = np.cos(b0[2]), np.sin(b0[2])
    ex, ey = base_pose[..., 0] - b0[0], base_pose[..., 1] - b0[1]
    dyaw = (yaw - b0[2] + np.pi) % (2 * np.pi) - np.pi
    bd = np.stack([c0 * ex + s0 * ey, -s0 * ex + c0 * ey, dyaw], axis=-1)
    return np.concatenate([np.asarray(joint_pos, float), np.asarray(joint_vel, float), p, q, np.asarray(gripper_qpos, float), bd], axis=-1)


def policy_state(steps, frame="world"):
    """The policy state for every step of an episode: "world" (as recorded) or "base" (base_frame_state)."""
    if frame == "world":
        return state_vector(steps)
    assert frame == "base"
    return base_frame_state(steps["obs.joint_pos"], steps["obs.joint_vel"], steps["obs.eef_pos"], steps["obs.eef_quat"], steps["obs.gripper_qpos"], steps["obs.base_pose"], steps["obs.base_pose"][0])


def state_vector(steps):
    """Proprioceptive state for a policy: joints, joint velocities, end-effector pose, gripper, base pose (26-D)."""
    return np.concatenate([steps[k] for k in STATE_KEYS], axis=1)


def chunk_index(steps, horizon, require_state=True):
    """Action-chunk behaviour cloning samples: for each usable step t, the indices t..t+horizon-1 clipped to the episode,
    and a padding mask for positions past the last step (the last action is repeated there)."""
    T = len(steps["action"])
    t = np.arange(T)[steps["obs.state_valid"]] if require_state else np.arange(T)
    idx = t[:, None] + np.arange(horizon)[None, :]
    return t, np.minimum(idx, T - 1), idx > T - 1


def action_chunks(steps, horizon, require_state=True):
    t, idx, pad = chunk_index(steps, horizon, require_state)
    return {"t": t, "frame_index": steps["frame_index"][t], "state": state_vector(steps)[t], "action": steps["action"][idx], "action_is_pad": pad}


def stats(episodes):
    """Normalization statistics over valid rows of several episodes' steps."""
    a = np.concatenate([s["action"] for s in episodes])
    x = np.concatenate([state_vector(s)[s["obs.state_valid"]] for s in episodes])
    f = lambda v: {"mean": v.mean(0).tolist(), "std": v.std(0).tolist(), "min": v.min(0).tolist(), "max": v.max(0).tolist(), "count": int(len(v))}
    return {"action": f(a), "state": f(x)}


def base_to_world(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def video_frames(path):
    import imageio
    r = imageio.get_reader(str(path))
    try:
        for f in r:
            yield f
    finally:
        r.close()


def validate_episode(ep_dir, video_sync=None, check_videos=True):
    """Structural and alignment checks. Returns {"ok", "checks": {name: bool}, "info"}; reads only."""
    ep = Path(ep_dir)
    meta = json.loads((ep / "episode.json").read_text())
    S, P = dict(np.load(ep / "steps.npz")), dict(np.load(ep / "privileged.npz"))
    T, c, info = int(meta["n_steps"]), {}, {}
    c["schema"] = meta.get("schema") == SCHEMA
    c["steps_keys_exact"] = set(S) == set(STEP_KEYS) and not any(k.startswith("priv") for k in S)
    c["privileged_keys_exact"] = set(PRIV_KEYS) <= set(P) <= set(PRIV_KEYS) | set(PRIV_OPTIONAL)
    c["lengths"] = all(len(v) == T for v in S.values()) and all(len(v) == T for v in P.values()) and T > 0
    c["action_finite_in_range"] = bool(np.isfinite(S["action"]).all() and np.abs(S["action"]).max() <= 1.0 + 1e-6)
    v = S["obs.state_valid"]
    X = state_vector(S)
    c["state_finite_where_valid"] = bool(np.isfinite(X[v]).all()) and bool(np.isnan(X[~v]).all() if (~v).any() else True)
    c["quaternions_unit"] = bool(np.allclose(np.linalg.norm(S["obs.eef_quat"][v], axis=1), 1.0, atol=1e-3)) and bool(np.allclose(np.linalg.norm(P["priv.obj_quat"][P["priv.valid"]], axis=1), 1.0, atol=1e-3))
    dt = np.diff(S["timestamp"])
    c["timestamps_uniform"] = bool(np.allclose(dt, 1.0 / meta["fps"], atol=1e-6)) if T > 1 else True
    c["frame_index_is_step"] = bool((S["frame_index"] == np.arange(T)).all())
    c["phase_labels_in_range"] = bool(S["label.phase"].min() >= -1 and S["label.phase"].max() < len(meta["phases"]))
    c["outcome_recorded"] = isinstance(meta.get("outcome", {}).get("success"), bool) and "monitor_stop" in meta["outcome"] and "label" in meta["outcome"]
    c["split_matches_seed"] = meta.get("split") == split_of(int(meta["seed"]))
    # outcome: success only with the native-success label, the checker true before the last step, and no monitor stop
    oc, ns = meta["outcome"], P["priv.native_success"]
    c["success_label_consistent"] = oc["success"] == (oc["label"] == SUCCESS_LABEL) and (not oc["success"] or (not oc["monitor_stop"] and (ns[-1] == 1 or not P["priv.valid"][-1])))
    if "failure_stage" in oc:
        c["failure_stage_consistent"] = (oc["failure_stage"] is None) == oc["success"]
    A = S["action"]
    arm_mode = A[:, 11] < 0
    c["action_semantics"] = bool(np.isin(A[:, ACTION_DISCRETE], (-1.0, 1.0)).all() and (A[:, ACTION_UNUSED] == 0).all() and (A[~arm_mode, :6] == 0).all() and (A[arm_mode, 7:9] == 0).all())
    # observation/action alignment. Row t must be the state BEFORE action t. Sharp test: where the gripper action
    # switches at step t, the fingers are still at rest in row t and have moved by row t+1 (a post-step or delayed
    # observation shifts that onset by one row). Weak test, reported as information: hand displacement row t -> t+1
    # against arm action t; smooth motion and controller lag make neighbouring lags nearly as good.
    g, fq = S["action"][:, 6], np.abs(S["obs.gripper_qpos"]).sum(axis=1)
    # testable switches: the command was steady and the fingers were at rest over the five steps before (fingers still
    # creeping on a held cup, as before a release, cannot show an onset and are not tested)
    sw = [t for t in range(10, T - 1) if g[t] != g[t - 1] and v[t - 10:t + 2].all() and (g[t - 10:t] == g[t - 1]).all() and abs(fq[t - 1] - fq[t - 6]) < 2e-5]
    onset = [{"step": int(t), "finger_change_before_m": float(abs(fq[t] - fq[t - 1])), "finger_change_after_m": float(abs(fq[t + 1] - fq[t]))} for t in sw]
    info["gripper_switch_onsets"] = onset
    if onset:
        c["observation_precedes_action_at_gripper_switch"] = all(o["finger_change_before_m"] < 2e-4 and o["finger_change_after_m"] > 5 * max(o["finger_change_before_m"], 1e-5) for o in onset)
    ok = v[:-1] & v[1:] & (S["action"][:-1, 11] < 0)
    if ok.sum() > 20:
        d_eef = (S["obs.eef_pos"][1:] - S["obs.eef_pos"][:-1])
        cmd = np.stack([base_to_world(y) @ a for y, a in zip(S["obs.base_pose"][:-1, 2], S["action"][:-1, :3] * 0.05)])
        lag = {}
        for L in range(-3, 4):
            a_idx = np.arange(T - 1) + L
            m = ok & (a_idx >= 0) & (a_idx < T - 1)
            m[m] &= ok[a_idx[m]]
            lag[L] = float(np.corrcoef(d_eef[m].ravel(), cmd[a_idx[m]].ravel())[0, 1]) if m.sum() > 20 else float("nan")
        info["eef_delta_vs_arm_action_corr_by_lag"] = lag
        c["arm_action_frame_consistent_with_hand_motion"] = lag[0] > 0.5      # also catches a wrong base-frame rotation or sign
    if check_videos:
        n = {}
        for cam in meta["cameras"]:
            n[cam["id"]] = sum(1 for _ in video_frames(ep / cam["file"]))
        info["video_frames"] = n
        c["video_frames_equal_steps_plus_one"] = bool(n) and all(k == T + 1 for k in n.values())
    if video_sync:
        cam = next(x for x in meta["cameras"] if x["id"] == video_sync)
        prev, diff = None, []
        for f in video_frames(ep / cam["file"]):
            g = f[::8, ::8].astype(np.float32).mean(axis=2)
            if prev is not None:
                diff.append(float(np.abs(g - prev).mean()))
            prev = g
        diff = np.array(diff[:T])                                       # diff[t]: change between frame t and t+1
        pos = np.where(v[:, None], S["obs.eef_pos"], np.nan)
        move = np.linalg.norm(pos[1:] - pos[:-1], axis=1)               # move[t]: hand displacement row t -> t+1
        lag = {}
        for L in range(-5, 6):
            i = np.arange(len(move))
            j = i + L
            m = (j >= 0) & (j < len(diff)) & np.isfinite(move)
            lag[L] = float(np.corrcoef(move[m], diff[j[m]])[0, 1])
        info["video_change_vs_hand_motion_corr_by_lag"] = lag
        # statistical and weak (neighbouring lags differ by about 0.01): it catches a gross desynchronisation only. Exact
        # frame/step correspondence is guaranteed at capture (one frame after every env.step, checked by the collector)
        info["video_sync_best_lag"] = int(max(lag, key=lag.get))
        c["video_state_no_gross_desync"] = lag[0] >= max(lag.values()) - 0.03
    c = {k: bool(x) for k, x in c.items()}
    return {"ok": all(c.values()), "checks": c, "info": info, "n_steps": T, "valid_state_steps": int(v.sum())}


# ----------------------------------------------------------------------------------------------------------------------
# Converter: the existing V1 registered recording (seed 36). Read-only on traces/v1_task; videos are re-encoded smaller.
INSTRUCTION = "take the measuring cup out of the drawer and place it on the counter"


def convert_v1(out_dir, src=ROOT / "traces/v1_task/registered", video_height=180):
    import imageio
    res = json.loads((src / "seed_36.json").read_text())
    tr = json.loads((src / "trace_seed_36.json").read_text())
    ret, sub, xt = tr["retreat_trace"]["trace"], tr["retreat_trace"]["substep_steps"], tr["extraction_trace"]
    R, T = len(ret), len(ret) + len(xt)
    fi = res["recording"]["frame_index"]
    assert len(fi) == T + 1 and [f["true_env_timestep"] for f in fi] == list(range(T + 1)) and R == res["integration"]["phases"]["handover"]["gate"].get("true_env_timestep", R)
    # --- actions. Retreat: the full environment action was recorded. Extraction and placement: the trace holds the arm
    # delta in world units; the environment action is that delta rotated into the base frame and divided by the
    # controller's output scale. The base yaw is fitted on the first recorded environment action and checked on the others.
    known = {int(a["true_env_timestep_before"]): np.array(a["action"]) for a in res["integration"]["phases"]["handover"]["first_extraction_actions"]}
    last = res["integration"]["stopped_state"]["last_action"]
    known[int(last["true_env_timestep_before"])] = np.array(last["action"])
    w0, e0 = np.array(xt[0]["action_dpos"]), known[R][:3] * 0.05
    yaw = float(np.arctan2(w0[1], w0[0]) - np.arctan2(e0[1], e0[0]))
    Rwb = base_to_world(yaw).T                                          # world -> base
    act = np.zeros((T, 12))
    act[:R] = np.array([s["action"] for s in sub])
    for k, x in enumerate(xt):
        act[R + k, :3], act[R + k, 3:6] = Rwb @ np.array(x["action_dpos"]) / 0.05, Rwb @ np.array(x["action_drot"]) / 0.5
        act[R + k, 6], act[R + k, 11] = x["grip"], -1.0
    recon_err = {t: float(np.abs(act[t] - a).max()) for t, a in known.items()}
    # --- observations. Trace record k holds the state AFTER extraction step k, i.e. the observation of global step R+k+1.
    # The arm state during the retreat and at the first extraction step was not recorded.
    nan = lambda n: np.full((T, n), np.nan)
    S = {"obs.joint_pos": nan(7), "obs.joint_vel": nan(7), "obs.eef_pos": nan(3), "obs.eef_quat": nan(4), "obs.gripper_qpos": nan(2), "obs.base_pose": nan(3)}
    Pv = {"priv.obj_pos": nan(3), "priv.obj_quat": nan(4), "priv.arm_clear_m": np.full(T, np.nan), "priv.obj_clear_m": np.full(T, np.nan), "priv.native_success": np.full(T, -1), "priv.valid": np.zeros(T, bool)}
    valid = np.zeros(T, bool)
    bxy = res["integration"]["counters"]["extraction_begin"]["base_drift_reference_xy"]
    for k, x in enumerate(xt[:-1]):
        t = R + k + 1
        S["obs.joint_pos"][t], S["obs.joint_vel"][t], S["obs.eef_pos"][t], S["obs.eef_quat"][t], S["obs.gripper_qpos"][t] = x["q"], x["qd"], x["eef"], x["eef_quat"], x["finger_q"]
        S["obs.base_pose"][t] = [bxy[0], bxy[1], yaw]                   # constant: base drift during extraction was below 0.05 mm
        Pv["priv.obj_pos"][t], Pv["priv.obj_quat"][t], Pv["priv.arm_clear_m"][t], Pv["priv.obj_clear_m"][t] = x["cup_pos"], x["cup_quat"], x["arm_clear_m"], x["cup_clear_m"]
        Pv["priv.native_success"][t] = -1 if x.get("native_env") is None else int(bool(x["native_env"]))
        valid[t] = Pv["priv.valid"][t] = True
    phases = []
    lab = np.full(T, -1)
    for t, name in enumerate(["retreat_" + r["phase"] for r in ret] + [x["phase"] for x in xt]):
        if name not in phases:
            phases.append(name)
        lab[t] = phases.index(name)
    out = Path(out_dir)
    (out / "videos").mkdir(parents=True, exist_ok=True)
    cams = []
    for cid in res["recording"]["views"]:
        rd = imageio.get_reader(str(src / "video" / f"{cid}.mp4"))
        h0, w0_ = rd.get_meta_data()["size"][1], rd.get_meta_data()["size"][0]
        w = int(round(w0_ * video_height / h0 / 16)) * 16
        wr = imageio.get_writer(str(out / "videos" / f"{cid}.mp4"), fps=res["recording"]["fps"], codec="libx264", quality=8, macro_block_size=16, output_params=["-vf", f"scale={w}:{video_height}"])
        n = 0
        for f in rd:
            wr.append_data(f)
            n += 1
        wr.close()
        rd.close()
        cams.append({"id": cid, "file": f"videos/{cid}.mp4", "width": w, "height": video_height, "frames": n, "source": f"traces/v1_task/registered/video/{cid}.mp4", "source_sha256": sha_file(src / "video" / f"{cid}.mp4"),
                     "training_configuration": False, "note": "V1 presentation camera, re-encoded from 1280x720"})
    st = res.get("stop")
    meta = write_episode(out, {
        "episode_id": "v1_registered_seed36", "seed": 36, "task": "PickPlaceDrawerToCounter", "layout": 1, "style": 1, "robot": "PandaOmron", "object_category": "measuring_cup", "instruction": INSTRUCTION,
        "source": {"kind": "registered", "policy": "frozen V1 geometric planner (v1_task_worker.py)", "converted_from": {p: sha_file(src / p) for p in ("seed_36.json", "trace_seed_36.json")}, "reuse_only": "format validation; not a training configuration"},
        "fps": res["recording"]["fps"], "control_dt_s": 1.0 / res["recording"]["fps"], "cameras": cams, "phases": phases,
        "outcome": {"label": res["outcome"], "success": res["outcome"] == "task_complete_native_success", "native_success_checker": "environment _check_success on the 20 verification steps and the final state",
                    "monitor_stop": st is not None, "stop": st, "steps": T, "horizon": res["steps"]["total_horizon"]},
        "conversion": {"action_reconstruction": "retreat actions as recorded; extraction and placement arm actions reconstructed from the recorded world-frame deltas (5-decimal rounding) with a base yaw fitted on one recorded action",
                       "base_yaw_rad": yaw, "max_abs_error_against_recorded_actions": recon_err, "state_not_recorded_steps": int((~valid).sum()),
                       "state_not_recorded": f"arm and object state for steps 0..{R} (base retreat and the first extraction step); base pose is the handover position held constant"}},
        {"timestamp": [f["sim_time"] for f in fi[:T]], "frame_index": np.arange(T), "action": act, **S, "obs.state_valid": valid, "label.phase": lab}, Pv,
        {"object": {"category": "measuring_cup", "model": "not recorded in the V1 trace"}, "geometry": "not recorded in the V1 trace beyond per-step cup extents", "placement": res["handover"].get("clearance_plan", {}).get("chosen_dx_m")})
    return meta


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "convert-v1":
        m = convert_v1(sys.argv[2])
        print(json.dumps({"episode": m["episode_id"], "n_steps": m["n_steps"], "conversion": m["conversion"]}, indent=1))
    elif cmd == "validate":
        r = validate_episode(sys.argv[2], video_sync=sys.argv[4] if len(sys.argv) > 4 and sys.argv[3] == "--video-sync" else None)
        print(json.dumps(r, indent=1))
        sys.exit(0 if r["ok"] else 1)
    elif cmd == "describe":
        m, s = load_episode(sys.argv[2])
        print(json.dumps({k: m[k] for k in ("episode_id", "seed", "split", "n_steps", "instruction", "outcome", "phases")}, indent=1))
        print({k: (v.shape, str(v.dtype)) for k, v in s.items()})
    else:
        sys.exit(__doc__)
