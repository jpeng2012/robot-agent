"""V2 demonstration dataset format (v2_dataset.py): synthetic episodes only, no simulator. Needs numpy."""
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def test_collection_client_refuses_reserved_and_unassigned_seeds():
    for seed in (80, 120, 259, 500, 2100, 2299):                       # historical held-out, unassigned, and the unopened test split
        r = subprocess.run([sys.executable, str(ROOT / "v2_collect.py"), "episode", str(seed), "pytest_refusal"], capture_output=True, text=True, cwd=ROOT)
        assert r.returncode != 0 and "refused" in r.stderr and "split None" in r.stderr
    assert not (ROOT / "traces/v2/pytest_refusal").exists()


try:
    import numpy as np
    import v2_dataset as DS
except ImportError:                                                    # the default project environment has no numpy
    np = DS = None
needs_numpy = pytest.mark.skipif(np is None, reason="needs numpy (run with the simulator environment's Python)")


def synthetic(T=60, switch=20, yaw=0.3, obs_shift=0):
    """A causal episode: row t is the state before action t. obs_shift=1 stores post-step states instead."""
    rng = np.random.default_rng(0)
    act = np.zeros((T, 12))
    act[:, :3] = rng.uniform(-0.5, 0.5, (T, 3))
    act[:, 6] = np.where(np.arange(T) >= switch, 1.0, -1.0)
    act[:, 11] = -1.0
    eef, fing = np.zeros((T + 2, 3)), np.full((T + 2, 2), 0.04)
    for t in range(T + 1):
        a = act[min(t, T - 1)]
        eef[t + 1] = eef[t] + 0.5 * DS.base_to_world(yaw) @ a[:3] * 0.05
        fing[t + 1] = fing[t] - (0.002 if a[6] > 0 else 0.0)
    sl = slice(obs_shift, obs_shift + T)
    quat = np.tile([1.0, 0, 0, 0], (T, 1))
    steps = {"timestamp": 0.5 + 0.05 * np.arange(T), "frame_index": np.arange(T), "action": act, "obs.joint_pos": np.zeros((T, 7)), "obs.joint_vel": np.zeros((T, 7)),
             "obs.eef_pos": eef[sl], "obs.eef_quat": quat, "obs.gripper_qpos": fing[sl] * [1, -1], "obs.base_pose": np.tile([1.0, 2.0, yaw], (T, 1)),
             "obs.state_valid": np.ones(T, bool), "label.phase": np.zeros(T)}
    priv = {"priv.obj_pos": np.zeros((T, 3)), "priv.obj_quat": quat, "priv.arm_clear_m": np.ones(T), "priv.obj_clear_m": np.ones(T), "priv.native_success": np.full(T, -1), "priv.valid": np.ones(T, bool)}
    return steps, priv


def write(tmp, steps, priv, seed=1000, outcome=None):
    priv = {**priv, "priv.native_success": np.where(np.arange(len(steps["action"])) >= len(steps["action"]) - 5, 1, 0)} if outcome is None else priv
    return DS.write_episode(tmp, {"episode_id": "syn", "seed": seed, "instruction": DS.INSTRUCTION, "fps": 20, "cameras": [], "phases": ["move"],
                                  "outcome": outcome or {"label": "task_complete_native_success", "success": True, "monitor_stop": False, "stop": None, "failure_stage": None}}, steps, priv, {"object": {}})


@needs_numpy
def test_roundtrip_keeps_privileged_data_out_of_training_arrays(tmp_path):
    steps, priv = synthetic()
    meta = write(tmp_path, steps, priv)
    m, s = DS.load_episode(tmp_path)
    assert m["split"] == "train" and m["n_steps"] == 60 and m["privileged"]["policy_input"] is False
    assert set(s) == set(DS.STEP_KEYS) and not any(k.startswith("priv") for k in s)
    assert s["action"].shape == (60, 12) and DS.state_vector(s).shape == (60, 26)
    _, _, p = DS.load_episode(tmp_path, privileged=True)
    assert set(p) == set(DS.PRIV_KEYS)
    with pytest.raises(AssertionError):
        DS.write_episode(tmp_path / "bad", {"seed": 1000}, {**steps, "priv.obj_pos": priv["priv.obj_pos"]}, priv, {})
    assert meta["action_layout"] == DS.ACTION_LAYOUT and len(DS.ACTION_LAYOUT) == 12


@needs_numpy
def test_validation_accepts_causal_episode_and_rejects_post_step_observations(tmp_path):
    write(tmp_path / "ok", *synthetic())
    r = DS.validate_episode(tmp_path / "ok", check_videos=False)
    assert r["ok"], r
    assert r["checks"]["observation_precedes_action_at_gripper_switch"] and r["checks"]["arm_action_frame_consistent_with_hand_motion"]
    write(tmp_path / "shifted", *synthetic(obs_shift=1))                # state after the action stored in the action's row
    r = DS.validate_episode(tmp_path / "shifted", check_videos=False)
    assert not r["ok"] and not r["checks"]["observation_precedes_action_at_gripper_switch"]


@needs_numpy
def test_validation_rejects_wrong_action_frame_and_bad_timestamps(tmp_path):
    steps, priv = synthetic()
    steps["obs.base_pose"][:, 2] += np.pi                              # arm deltas would point the wrong way
    write(tmp_path / "frame", steps, priv)
    assert not DS.validate_episode(tmp_path / "frame", check_videos=False)["checks"]["arm_action_frame_consistent_with_hand_motion"]
    steps, priv = synthetic()
    steps["timestamp"][30:] += 0.05                                    # a dropped step
    write(tmp_path / "time", steps, priv)
    assert not DS.validate_episode(tmp_path / "time", check_videos=False)["checks"]["timestamps_uniform"]


@needs_numpy
def test_action_chunks_pad_at_episode_end_and_skip_rows_without_state(tmp_path):
    steps, priv = synthetic(T=10, switch=4)
    steps["obs.state_valid"][:3] = False
    for k in DS.STATE_KEYS:
        steps[k] = np.asarray(steps[k], float)
        steps[k][:3] = np.nan
    write(tmp_path, steps, priv)
    _, s = DS.load_episode(tmp_path)
    c = DS.action_chunks(s, horizon=4)
    assert c["t"].tolist() == list(range(3, 10)) and c["action"].shape == (7, 4, 12) and c["state"].shape == (7, 26) and np.isfinite(c["state"]).all()
    assert c["action_is_pad"][0].tolist() == [False] * 4 and c["action_is_pad"][-1].tolist() == [False, True, True, True]
    assert np.array_equal(c["action"][-1, 1], s["action"][9]) and np.array_equal(c["action"][0], s["action"][3:7])   # padding repeats the last action; no crossing of the boundary
    assert len(DS.action_chunks(s, horizon=4, require_state=False)["t"]) == 10
    st = DS.stats([s])
    assert st["state"]["count"] == 7 and len(st["action"]["mean"]) == 12


@needs_numpy
def test_scene_splits_reserve_historical_held_out_blocks():
    assert DS.split_of(36) == "v1_development" and DS.split_of(18) == "v1_development"
    assert all(DS.split_of(s) == "v1_heldout_reserved" for s in (80, 99, 100, 179, 180, 259))
    assert (DS.split_of(1000), DS.split_of(1999), DS.split_of(2000), DS.split_of(2099), DS.split_of(2100), DS.split_of(2299)) == ("train", "train", "val", "val", "test", "test")
    assert DS.split_of(500) == "unassigned" and DS.TRAINABLE == ("train",)
    r = sorted(DS.SPLITS.values())
    assert all(a[1] < b[0] for a, b in zip(r, r[1:]))                  # disjoint seed ranges


FAIL = {"label": "stopped_during_placement", "success": False, "monitor_stop": True, "stop": {"reason": "carried cup clearance", "phase": "carry"}, "failure_stage": "placement"}


@needs_numpy
def test_failed_episodes_validate_and_cannot_be_labelled_successful(tmp_path):
    steps, priv = synthetic()
    write(tmp_path / "fail", steps, priv, outcome=FAIL)
    r = DS.validate_episode(tmp_path / "fail", check_videos=False)
    assert r["ok"] and DS.load_episode(tmp_path / "fail")[0]["outcome"]["success"] is False
    for bad in ({**FAIL, "success": True},                                                    # success flag without the native-success label
                {**FAIL, "label": DS.SUCCESS_LABEL, "success": True, "failure_stage": None},  # label says success, but a monitor stop and the checker never true
                {**FAIL, "failure_stage": None}):                                             # failure without a stage
        write(tmp_path / "bad", steps, priv, outcome=bad)
        assert not DS.validate_episode(tmp_path / "bad", check_videos=False)["ok"]


def test_failure_stage_never_counts_extraction_alone_as_success():
    if DS is None:
        pytest.skip("needs numpy")
    sk = {"retreat": "not_needed", "grasp": True, "lift": True, "extraction": True, "placement_handover": "started", "placement": True, "release": True, "verification": True}
    f = DS.failure_stage
    assert f({"outcome": DS.SUCCESS_LABEL, "skills": sk}) is None
    assert f({"outcome": "stopped_during_placement", "skills": {**sk, "placement": False, "release": False, "verification": False}}) == "placement"
    assert f({"outcome": "extraction_complete_placement_not_started", "skills": {**sk, "placement_handover": "insufficient budget"}}) == "placement_handover"
    assert f({"outcome": "placement_completed_native_not_satisfied", "skills": {**sk, "verification": False}}) == "verification"
    assert f({"outcome": "placement_completed_native_not_satisfied", "skills": sk}) == "native_check"
    assert f({"outcome": "extraction_not_completed", "skills": {**sk, "grasp": False, "lift": False, "extraction": False}}) == "approach_or_grasp"
    assert f({"outcome": "extraction_not_completed", "skills": {**sk, "extraction": False}}) == "extraction"
    assert f({"outcome": "retreat_not_recovered_no_extraction", "integration": {"outcome": "retreat_not_recovered_no_extraction"}}) == "retreat"
    assert f({"outcome": "no_executable_plan", "integration": {"outcome": "no_executable_plan"}}) == "planning"


@needs_numpy
def test_action_semantics_and_policy_inputs(tmp_path):
    steps, priv = synthetic()
    meta = write(tmp_path / "ok", steps, priv)
    assert sorted(DS.ACTION_CONTINUOUS + DS.ACTION_DISCRETE + DS.ACTION_UNUSED) == list(range(12))
    assert "label.phase" in meta["not_policy_inputs"] and meta["policy_inputs"]["state"] == DS.STATE_KEYS
    c = DS.action_chunks(DS.load_episode(tmp_path / "ok")[1], horizon=8)
    assert set(c) == {"t", "frame_index", "state", "action", "action_is_pad"}                 # no phase label, no privileged array
    for dim, val in ((6, 0.3), (11, 0.0), (10, 0.1), (7, 0.2)):                               # non-binary gripper/mode, torso used, base command in arm mode
        s2 = {**steps, "action": steps["action"].copy()}
        s2["action"][5, dim] = val
        write(tmp_path / "bad", s2, priv)
        assert not DS.validate_episode(tmp_path / "bad", check_videos=False)["checks"]["action_semantics"]
    write(tmp_path / "px", steps, {**priv, "priv.obj_pixels": np.zeros((60, 3))})
    assert DS.validate_episode(tmp_path / "px", check_videos=False)["ok"]


@needs_numpy
def test_retreat_passthrough_only_relabels_not_needed():
    rt = {"outcome": "not_needed", "steps": 0, "preflight": {"status": "not_needed"}}
    out, used = DS.retreat_passthrough(rt)
    assert used and out == {**rt, "outcome": "recovered"} and rt["outcome"] == "not_needed"      # nothing else changes; the input is not mutated
    for o in ("recovered", "declined", "stopped", "failed", None):                                # a refused or failed retreat is never passed through
        r = {"outcome": o, "steps": 3}
        assert DS.retreat_passthrough(r) == (r, False)


def test_collector_does_not_modify_frozen_pipeline_files():
    """The pass-through lives in the V2 collector; the frozen V1 worker and the F048 integration are pinned by hash."""
    import hashlib
    import json
    reg = json.loads((ROOT / "docs/v1_task/registrations/reg_registration.json").read_text())
    fr = json.loads((ROOT / "docs/f049/freeze_v1.json").read_text())
    pins = {"v1_task_worker.py": reg["sha256"]["v1_task_worker.py"], "f048_worker.py": fr["frozen_f042_f048_sha256"]["f048_worker.py"], "f047_reg_worker.py": fr["frozen_f042_f048_sha256"]["f047_reg_worker.py"]}
    for name, h in pins.items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == h, name
    src = (ROOT / "v2_collect_worker.py").read_text()
    assert "DS.retreat_passthrough(rt)" in src and "del self._retreat_reg" in src               # applied through an instance attribute that is removed afterwards


@needs_numpy
def test_inference_adapter_projects_to_valid_actions_and_reports_ambiguity():
    raw = np.array([0.2, -1.4, 0.1, 0.0, 0.05, -0.02, 0.3, 0.4, -0.1, 0.02, -0.03, -0.6])
    a, info = DS.project_action(raw)
    assert DS.action_violations(a) == [] and a[6] == 1.0 and a[11] == -1.0 and a[1] == -1.0 and (a[[9, 10]] == 0).all() and (a[7:9] == 0).all()
    assert info["clipped"] and abs(info["binary_margin"] - 0.3) < 1e-9 and abs(info["unused_abs_max"] - 0.03) < 1e-9 and abs(info["inactive_group_abs_max"] - 0.4) < 1e-9
    b, _ = DS.project_action(np.array([0.2, 0.1, 0.1, 0, 0, 0, -0.9, 0.4, -0.1, 0, 0, 0.7]))       # base mode: arm zeroed, base kept
    assert (b[:6] == 0).all() and b[7] == 0.4 and b[11] == 1.0 and b[6] == -1.0
    assert DS.action_violations(raw) and "gripper or base_mode not binary" in DS.action_violations(raw)
    with pytest.raises(ValueError):
        DS.project_action(np.full(12, np.nan))
    steps, _ = synthetic()
    assert all(DS.action_violations(x) == [] for x in steps["action"])                           # demonstration actions pass unchanged
    assert all(np.array_equal(DS.project_action(x)[0], x) for x in steps["action"])


@needs_numpy
def test_rollout_monitor_stops_on_each_frozen_phase_independent_rule():
    ok = {"robot_fixture_contacts": [], "robot_cup_contacts": [{"geom": "finger", "gripper": True}], "cup_new_contacts": [], "joint_margins": [0.3, 0.06], "arm_clear_m": 0.0181, "arm_pair": ["a", "b"], "base_drift_m": 0.0019}
    f = DS.rollout_violation
    assert f(ok) is None and DS.ROLLOUT_LIMITS == {"joint_margin_rad": 0.05, "arm_clear_m": 0.018, "base_drift_m": 0.002}
    assert "non-target contact" in f({**ok, "robot_fixture_contacts": ["link5~door"]})
    assert "non-gripper" in f({**ok, "robot_cup_contacts": [{"geom": "link6", "gripper": False}]})
    assert "cup contact" in f({**ok, "cup_new_contacts": ["counter"]})
    assert "joint margin" in f({**ok, "joint_margins": [0.3, 0.049]})
    assert "clearance" in f({**ok, "arm_clear_m": 0.0179})
    assert "base drift" in f({**ok, "base_drift_m": 0.0021})


@needs_numpy
def test_lerobot_export_spec_carries_no_privileged_or_label_columns():
    import v2_export_lerobot as E
    f = E.features(256, 256)
    assert sorted(f) == sorted(["observation.images.camera1", "observation.images.camera2", "observation.images.camera3", "observation.state", "action", "sim_time"])
    assert f["observation.state"]["shape"] == (26,) and len(E.STATE_NAMES) == 26 and f["action"]["shape"] == (12,) and f["action"]["names"] == DS.ACTION_LAYOUT
    assert list(E.CAMERA_KEYS) == ["robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand"]
    steps, _ = synthetic(T=30, switch=10)
    steps["label.phase"] = np.array([0] * 12 + [1] * 8 + [2] * 10)
    meta = {"episode_id": "x", "n_steps": 30, "phases": ["transit", "cp_extraction", "carry"], "outcome": {"extraction_complete": True}}
    assert E.segment_length(meta, steps, None) == 30 and E.segment_length(meta, steps, "extraction") == 20      # cut after the extraction checkpoint
    with pytest.raises(AssertionError):
        E.segment_length({**meta, "outcome": {"extraction_complete": False}}, steps, "extraction")


def _rec(**kw):
    r = {"t_env": 1, "robot_fixture_contacts": [], "robot_cup_contacts": [], "cup_new_contacts": [], "cup_contacts": ["drawer_floor"], "joint_margins": [0.3], "arm_clear_m": 0.03, "arm_pair": ["a", "b"],
         "base_drift_m": 0.0, "cup_shift_m": 0.0, "pads": [], "cup_clear_m": 0.0, "cup_pair": ["c", "d"], "grasp_drift_m": None, "grasp_drift_rad": None, "cup_low_z": 0.70, "qd": [0.0] * 7}
    r.update(kw)
    return r


def _grasp_and_lift(mon):
    """Drives a monitor through approach, 25 closed steps with both pads, lift-off and 5 clear steps."""
    held = dict(pads=["pad1", "pad2"], robot_cup_contacts=[{"geom": "finger", "gripper": True}])
    for _ in range(5):
        assert mon.update(_rec(), -1.0) == (None, False)
    flags = [mon.update(_rec(**held), 1.0) for _ in range(25)]
    assert all(w is None for w, _ in flags) and [s for _, s in flags] == [False] * 24 + [True]     # grasp reference set once, after the frozen close duration
    for _ in range(6):
        assert mon.update(_rec(**held, cup_contacts=[], cup_clear_m=0.02, grasp_drift_m=0.001, grasp_drift_rad=0.01), 1.0)[0] is None
    assert mon.grasped and mon.lifted and mon.carried
    return held


@needs_numpy
def test_rollout_monitor_keeps_frozen_grasp_and_carry_rules():
    L = DS.MONITOR_LIMITS
    assert (L["cup_clear_m"], L["slip_m"], L["slip_rad"], L["pad_loss_steps"], L["cup_disturb_m"], L["close_steps"]) == (0.018, 0.01, 0.15, 3, 0.005, 25)
    m = DS.RolloutMonitor()
    assert "before the grasp" in m.update(_rec(cup_shift_m=0.006), -1.0)[0]                      # cup pushed while the gripper is open
    m = DS.RolloutMonitor()
    held = _grasp_and_lift(m)
    carried = dict(**held, cup_contacts=[], grasp_drift_m=0.001, grasp_drift_rad=0.01)
    assert m.update(_rec(**carried, cup_clear_m=0.0181), 1.0)[0] is None
    assert "carried cup clearance" in m.update(_rec(**carried, cup_clear_m=0.0179), 1.0)[0]
    m = DS.RolloutMonitor()
    _grasp_and_lift(m)
    assert "grasp slip" in m.update(_rec(**{**carried, "grasp_drift_m": 0.011}, cup_clear_m=0.03), 1.0)[0]
    m = DS.RolloutMonitor()
    _grasp_and_lift(m)
    lost = {**carried, "pads": ["pad1"]}
    assert m.update(_rec(**lost, cup_clear_m=0.03), 1.0)[0] is None and m.update(_rec(**lost, cup_clear_m=0.03), 1.0)[0] is None
    assert "pad contact lost" in m.update(_rec(**lost, cup_clear_m=0.03), 1.0)[0] and m.diag["pad_loss_steps_while_lifted"] == 3
    m = DS.RolloutMonitor()                                                                       # low clearance right after lift-off is not a carried-cup stop: the rule starts once the cup is clear
    for _ in range(25):
        m.update(_rec(**held), 1.0)
    assert m.update(_rec(**held, cup_contacts=[], cup_clear_m=0.004, grasp_drift_m=0.0, grasp_drift_rad=0.0), 1.0)[0] is None and not m.carried
    assert "non-target contact" in m.update(_rec(robot_fixture_contacts=["link5~door"]), 1.0)[0]  # phase-independent rules stay active throughout


@needs_numpy
def test_extraction_evaluator_needs_every_criterion_for_ten_steps():
    good = _rec(pads=["pad1", "pad2"], robot_cup_contacts=[{"geom": "finger", "gripper": True}], cup_contacts=[], cup_clear_m=0.04, cup_low_z=0.905, qd=[0.05] * 7)
    e = DS.ExtractionEvaluator(0.70)
    assert [e.update({**good, "t_env": i}) for i in range(10)] == [False] * 9 + [True] and e.success_step == 9 and e.first == 0
    for bad in ({"pads": ["pad1"]}, {"cup_contacts": ["counter"]}, {"cup_low_z": 0.899}, {"cup_clear_m": 0.017}, {"qd": [0.2] * 7}, {"robot_cup_contacts": [{"geom": "link6", "gripper": False}]}):
        e = DS.ExtractionEvaluator(0.70)
        assert not any(e.update({**good, **bad, "t_env": i}) for i in range(30))
    e = DS.ExtractionEvaluator(0.70)                                                              # an interruption restarts the hold
    seq = [good] * 9 + [{**good, "pads": []}] + [good] * 9
    assert not any(e.update({**r, "t_env": i}) for i, r in enumerate(seq)) and e.update({**good, "t_env": 19})
    assert DS.EXTRACTION_GOAL == {"cup_rise_m": 0.20, "cup_clear_m": 0.018, "joint_speed_rad_s": 0.15, "hold_steps": 10}


@needs_numpy
def test_base_frame_state_removes_scene_offsets():
    rng = np.random.default_rng(1)
    jp, jv, fg = rng.normal(size=7), rng.normal(size=7), np.array([0.03, -0.03])
    eef_b, q_b = np.array([0.4, 0.1, 0.9]), np.array([0.1, 0.2, 0.95, 0.05]) / np.linalg.norm([0.1, 0.2, 0.95, 0.05])
    out = []
    for bx, by, yaw in ((0.9, -0.85, np.pi / 2), (3.6, -1.0, np.pi / 2), (-2.0, 5.0, -2.2)):       # the same robot-relative pose in three world placements
        R = DS.base_to_world(yaw)
        eef_w = R @ np.array([eef_b[0], eef_b[1], 0.0]) + np.array([bx, by, eef_b[2]])
        q_w = DS._quat_mul(np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]), q_b)
        out.append(DS.base_frame_state(jp, jv, eef_w, -q_w, fg, np.array([bx, by, yaw]), np.array([bx, by, yaw])))      # the quaternion sign is canonical
    assert all(np.allclose(o, out[0], atol=1e-9) for o in out) and out[0].shape == (26,) and len(DS.BASE_STATE_NAMES) == 26
    assert np.allclose(out[0][14:17], eef_b) and np.allclose(out[0][17:21], q_b) and np.allclose(out[0][23:], 0)
    moved = DS.base_frame_state(jp, jv, eef_b, q_b, fg, np.array([1.0, 2.0 - 0.01, np.pi / 2]), np.array([1.0, 2.0, np.pi / 2]))
    assert np.allclose(moved[23:], [-0.01, 0.0, 0.0])                                             # a 1 cm retreat is -x in the initial base frame
    steps, _ = synthetic(T=12, switch=5)
    S = DS.policy_state(steps, "base")
    assert S.shape == (12, 26) and np.array_equal(DS.policy_state(steps, "world"), DS.state_vector(steps))
    assert np.allclose(S[3], DS.base_frame_state(*(steps[k][3] for k in DS.STATE_KEYS), steps["obs.base_pose"][0]))      # arrays and single steps agree
