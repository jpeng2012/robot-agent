"""F032 protocol: arms and gates, scene separation, entry-state ranges, demonstration ids, outcome categories and the frozen protocol."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
np = pytest.importorskip("numpy")
import v2_f028_skill as K  # noqa: E402
import v2_f028_stage1 as S1  # noqa: E402
import v2_f029_transfer as T  # noqa: E402
import v2_f030_factorial as F  # noqa: E402
import v2_f031_stage2 as P31  # noqa: E402
import v2_f032_stage3 as P  # noqa: E402

PROTO = P.DOCS / "protocol.json"
needs_protocol = pytest.mark.skipif(not PROTO.exists(), reason="protocol not present")


def test_arms_start_checkpoints_and_gates():
    assert P.ARMS == ("control", "treatment") and set(P.MODELS) == {"control_s1000", "treatment_s1000", "control_s2000", "treatment_s2000"}
    assert P.START == {s: P31.MODELS[f"treatment_{s}"] for s in ("s1000", "s2000")}                 # the F031 visual-diversity checkpoints
    assert {k: P.TRAINING[k] for k in ("steps", "batch_size", "optimizer_lr", "scheduler_warmup_steps", "scheduler_decay_steps")} == {k: P31.TRAINING[k] for k in ("steps", "batch_size", "optimizer_lr", "scheduler_warmup_steps", "scheduler_decay_steps")}
    assert P.TRAINING["checkpoint_used"] == "final"
    assert P.GATES["drawer_stable_grasp"] == 0.80 and P.GATES["drawer_margin_points"] == 15.0 and P.GATES["stack_regression_points"] == 5.0
    assert P.GATES["f028"] == P31.GATES["retention"] and {k: v for k, v in P.GATES["f028"].items() if k != "D_goal_switch"} == {k: v for k, v in S1.GATES.items() if k != "expert"}
    assert all(t == (f"start_{s}", f"control_{s}", f"treatment_{s}") and all(m in P.CKPT for m in t) for s, t in P.TRIOS.items())


@needs_protocol
def test_scene_sets_are_disjoint_and_unused_before():
    p = json.loads(PROTO.read_text())
    train, e4, e3 = {c["seed"] for c in p["drawer"]["training_scenes"]}, {c["seed"] for c in p["E4"]["scenes"]}, set(p["E3"]["attempt_seeds"])
    f029 = {s["seed"] for s in json.loads((T.DOCS / "scenes.json").read_text())["C_drawer"]}
    assert len(train) == 54 and len(e4) == 17 and len(e3) == 170
    assert not (train & e4) and not (train & e3) and not (e4 & e3) and not ((train | e4 | e3) & f029)
    assert set(p["drawer"]["pilot_scenes"]) <= train
    assert p["start_checkpoints"] == P.START and p["gates"] == json.loads(json.dumps(P.GATES)) and p["E3"]["primary"] == "stable_grasp"


def test_training_entries_and_out_of_range_e4_entries():
    A, B = P.TRAIN_ENTRY, P.E4_ENTRY
    for seed in range(1100, 1140):
        assert P.entry(seed, 0) is None
        for k in range(1, P.ENTRIES_PER_SCENE):
            e = P.entry(seed, k)
            assert e == P.entry(seed, k) and e != P.entry(seed, k + 1)
            assert A["retreat_m"][0] <= e["retreat_m"] <= A["retreat_m"][1] and all(A["lateral_m"][0] <= x <= A["lateral_m"][1] for x in e["lateral_m"]) and A["yaw_rad"][0] <= e["yaw_rad"] <= A["yaw_rad"][1]
            assert e["dpos"][2] == -e["retreat_m"] and abs(np.linalg.det(np.asarray(e["dR"])) - 1) < 1e-9
        for k in range(P.E4_ENTRIES_PER_SCENE):
            e = P.entry(seed, k, "e4")
            assert e["retreat_m"] >= A["retreat_m"][1] and np.linalg.norm(e["lateral_m"]) >= A["lateral_m"][1] - 1e-12 and abs(e["yaw_rad"]) >= A["yaw_rad"][1]      # outside every training range
            assert e["retreat_m"] <= B["retreat_m"][1] and np.linalg.norm(e["lateral_m"]) <= B["lateral_abs_m"][1] + 1e-12 and abs(e["yaw_rad"]) <= B["yaw_abs_rad"][1]


def test_demonstration_ids_and_control_seeds():
    ids = {P.demo_id(i, k, kind) for kind in ("drawer", "pilot") for i in range(54 if kind == "drawer" else P.PILOT_SCENES) for k in range(P.ENTRIES_PER_SCENE)}
    assert len(ids) == (54 + P.PILOT_SCENES) * P.ENTRIES_PER_SCENE and all(K.split_of(i) == "train" for i in ids)
    used = set(json.loads((S1.DOCS / "eval_sets.json").read_text())["training_seeds"]) | {s for lo, hi in (P31.TRAIN_SEEDS, P31.VAL_SEEDS, P31.PILOT_SEEDS) for s in range(lo, hi + 1)}
    control = set(range(P.CONTROL_SEEDS[0], P.CONTROL_SEEDS[1] + 1))
    assert not (ids & used) and not (ids & control) and not (control & used) and all(K.split_of(s) == "train" for s in P.CONTROL_SEEDS)
    assert P.CONTROL_SEEDS[0] == P31.TRAIN_SEEDS[1] + 1 and P.CONTROL_SEEDS[1] < P31.PILOT_SEEDS[0]


def _row(reach, grasp, pads=2, close=0.003):
    return {"stop": None, "retention_stop": None, "pos_err_m": 0.004 if reach else 0.02, "rot_err_rad": 0.01, "rise_m": 0.0, "retention_mode": "hold", "stable_grasp": grasp, "retained": grasp, "slip_m": 0.001, "min_pos_err_m": 0.004 if reach else 0.02,
            "rot_err_at_min_pos_rad": 0.01, "steps": 60, "first_close_step": 40, "pos_err_at_first_close_m": close, "pads_on_target_after": pads, "success": False}


def test_joint_categories_and_paired_difference():
    t = [P.scored(_row(True, True))] * 5 + [P.scored(_row(False, True, close=0.015))] * 3 + [P.scored(_row(True, False, pads=1))] * 1 + [P.scored(_row(False, False, pads=0))] * 1
    c = [P.scored(_row(True, True))] * 2 + [P.scored(_row(False, False, pads=0))] * 8
    ct = P.cell(t)
    assert ct["joint"] == {"both": 5, "reach_only": 1, "grasp_only": 3, "neither": 1} and ct["stable_grasp"] == 8 and ct["reach"] == 6      # a grasp without the strict reach is counted as a grasp
    assert ct["both_pads_on_target_at_end"] == 8 and ct["one_pad_only_at_end"] == 1 and ct["closed_more_than_10mm_from_goal"] == 3
    d = P.paired(t, c)
    assert (d["stable_grasp"]["first"], d["stable_grasp"]["second"], d["stable_grasp"]["only_first"], d["stable_grasp"]["only_second"]) == (8, 2, 6, 0)
    assert abs(d["stable_grasp"]["difference_points"]["estimate"] - 60.0) < 1e-9 and F.joint(t[5]) == "grasp_only"


def test_expert_acceptance_rule():
    X = pytest.importorskip("v2_f032_worker")
    assert X._reject(_row(True, True)) is None
    assert X._reject(_row(False, True)) == "expert: grasped away from the subgoal pose"
    assert X._reject(_row(True, False)) == "expert: no stable grasp within the step budget"
    assert X._reject({**_row(True, True), "retained": False}) == "expert: grasp not retained in the hold test"
    assert X._reject({**_row(True, True), "stop": "arm clearance 0.0170 m < 0.018 (gripper)"}).startswith("expert: monitor")


@needs_protocol
@pytest.mark.skipif(not (ROOT / "traces/v2/f004_extract").exists(), reason="recorded planner episodes not present")
def test_frozen_protocol_matches_the_code():
    assert json.loads(PROTO.read_text()) == json.loads(json.dumps(P.protocol()))
