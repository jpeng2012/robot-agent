"""F031 protocol: scene sampling (training versus held-out families), the acceptance rule, gates and the frozen protocol."""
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
import v2_f031_stage2 as P  # noqa: E402

SHAPE = {o["name"]: o["shape"] for o in P.POOL}


def test_arms_models_gates_and_seed_ranges():
    assert P.ARMS == ("control", "treatment") and set(P.MODELS) == {"control_s1000", "treatment_s1000", "control_s2000", "treatment_s2000"}
    assert P.START == T.CHECKPOINTS
    assert P.GATES["transfer_reach"] == 0.80 and P.GATES["transfer_margin_points"] == 20.0
    assert {k: v for k, v in P.GATES["retention"].items() if k != "D_goal_switch"} == {k: v for k, v in S1.GATES.items() if k != "expert"}      # F028's thresholds, unchanged
    f28 = set(json.loads((S1.DOCS / "eval_sets.json").read_text())["training_seeds"])
    for lo, hi in (P.TRAIN_SEEDS, P.VAL_SEEDS, P.PILOT_SEEDS):
        assert K.split_of(lo) == K.split_of(hi) == "train" and not f28 & set(range(lo, hi + 1))
    assert P.TRAIN_SEEDS[1] < P.PILOT_SEEDS[0] and P.PILOT_SEEDS[1] < P.VAL_SEEDS[0]
    assert P.E2_SEEDS[0] > F.SEEDS[1] and K.split_of(P.E2_SEEDS[0]) == "unassigned"


def test_training_scenes_never_use_the_held_out_families():
    entries = []
    for s in range(P.TRAIN_SEEDS[0], P.TRAIN_SEEDS[0] + 150):
        sc = P.sample(s)
        assert sc == P.sample(s)
        ref = K.sample_scene(s)
        assert sc["cube_xy"] == ref["cube_xy"] and sc["grasp"] == ref["grasp"] and sc["cube_yaw"] == ref["cube_yaw"]          # F028's target and goal distribution
        nt = P.non_targets(sc)
        entries.append(sc["entry"])
        assert 1 <= len(nt) <= 3 and len({o["name"] for o in nt}) == len(nt)
        assert all(SHAPE[o["name"]] in P.TRAIN_SHAPES and o["colour"] in P.TRAIN_COLOURS for o in nt)
        assert (sc["other"] is not None) == (sc["entry"] == "intermediate")
        a = np.asarray(sc["cube_xy"])
        pts = [np.asarray(o["xy"]) for o in nt] + ([np.asarray(sc["other"]["place_xy"])] if sc["other"] else [])
        assert all(np.linalg.norm(p - a) >= P.GAP_TARGET_M - 1e-9 for p in pts)
        assert all(np.linalg.norm(p - q) >= P.GAP_OBJECTS_M - 1e-9 for i, p in enumerate(pts) for q in pts[i + 1:])
        if sc["entry"] == "low_start":
            assert P.LOW_START_Z[0] <= sc["start"]["pos"][2] <= P.LOW_START_Z[1] < K.START_Z[0] + 1e-9
        elif sc["entry"] == "standalone":
            assert sc["start"] == ref["start"]
        if sc["other"]:
            assert sc["other"]["name"] in P.CARRIED["box"] and np.linalg.norm(np.asarray(sc["other"]["xy"]) - a) >= T.MIN_CUBE_GAP_M
    assert set(entries) == set(P.ENTRY_P)


def test_e2_strata_hold_out_shape_colour_and_count():
    sc = P.e2_scenes()
    assert len(sc) == 60 and [s["seed"] for s in sc] == list(range(P.E2_SEEDS[0], P.E2_SEEDS[1] + 1))
    for s in sc:
        nt, st = P.non_targets(s), s["stratum"]
        shapes, colours = {SHAPE[o["name"]] for o in nt}, {o["colour"] for o in nt}
        assert s["table_tint"] is None
        assert shapes <= (set(P.HELDOUT_SHAPES) if "shape" in st else set(P.TRAIN_SHAPES))
        assert colours <= (set(P.HELDOUT_COLOURS) if "colour" in st else set(P.TRAIN_COLOURS))
        assert len(nt) == 4 if "count" in st else 1 <= len(nt) <= 3
    for st in P.STRATA:
        e = [s["entry"] for s in sc if s["stratum"] == st]
        assert (e.count("standalone"), e.count("low_start"), e.count("intermediate")) == (6, 3, 6)
    assert not set(P.HELDOUT_COLOURS) & set(P.TRAIN_COLOURS) and not set(P.HELDOUT_SHAPES) & set(P.TRAIN_SHAPES)


def test_paired_comparison_counts_discordant_scenes():
    t = [{"reach": True, "stable_grasp": True, "pos_err_m": 0.005}] * 6 + [{"reach": False, "stable_grasp": True, "pos_err_m": 0.015}] * 2
    c = [{"reach": True, "stable_grasp": True, "pos_err_m": 0.006}] * 2 + [{"reach": False, "stable_grasp": False, "pos_err_m": 0.02}] * 6
    p = P.paired(t, c)
    assert (p["reach"]["first"], p["reach"]["second"], p["reach"]["only_first"], p["reach"]["only_second"]) == (6, 2, 4, 0)
    assert abs(p["reach"]["difference_points"]["estimate"] - 50.0) < 1e-9 and p["pos_err_mm"]["estimate"] < 0


def test_acceptance_rule():
    import v2_f031_worker as X
    ok = {"non_target_grasped": [], "non_target_contact_steps": {}, "non_target_moved_m": 0.0}
    assert X.accept({"success": True, "reason": None}, ok) is None
    assert X.accept({"success": False, "reason": "grasped away from the subgoal pose"}, ok).startswith("expert")
    assert X.accept({"success": True}, {**ok, "non_target_contact_steps": {"box_s": 3}}) == "robot contact with a non-target object"
    assert X.accept({"success": True}, {**ok, "non_target_grasped": ["box_s"]}) == "a non-target object was grasped"
    assert X.accept({"success": True}, {**ok, "non_target_moved_m": 0.003}) == "a non-target object moved"


@pytest.mark.skipif(not (P.DOCS / "protocol.json").exists(), reason="protocol not present")
def test_frozen_protocol_matches_the_code():
    p = json.loads((P.DOCS / "protocol.json").read_text())
    assert p == json.loads(json.dumps(P.protocol()))
    assert p["training"]["checkpoint_used"] == "final" and p["E1"]["primary"] == "B_visible_moving" and p["E2"]["primary"] == "visible"
    used = {s["seed"] for s in json.loads((T.DOCS / "scenes.json").read_text())["B_stack"]} | {s["seed"] for s in json.loads((F.DOCS / "protocol.json").read_text())["scenes"]}
    assert not {s["seed"] for s in p["E2"]["scenes"]} & used
