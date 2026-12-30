"""F017 post-grasp continuation: scene rule, restoration acceptance rule, run gating (v2_f017_postgrasp.py)."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
np = pytest.importorskip("numpy")
import v2_f017_postgrasp as F  # noqa: E402


def test_predefined_scene_set_matches_the_rule():
    if not F.VAL_DIR.exists():
        pytest.skip("validation planner episodes not present")
    rec = json.loads(F.SCENES.read_text())
    assert rec["defined_before_any_continuation"]
    assert rec["scenes"] == F.select_scenes()
    seeds = [r["seed"] for r in rec["scenes"]]
    assert seeds == [2001, 2002, 2004, 2007, 2017, 2018, 2021, 2022, 2041, 2046, 2048, 2049]
    assert all(2000 <= s <= 2099 for s in seeds)                                        # validation split only
    assert sum(r["planner_extraction_complete"] for r in rec["scenes"]) == 11             # 2048 grasps, then fails


def _summary(prefix=0.0, cont=0.0, act=0.0, success=True):
    z = {k: 0.0 for k in ("joint_pos", "joint_vel", "eef_pos", "gripper_qpos", "base_pose", "obj_pos")}
    return {"max_abs_deviation_from_recording": {"prefix": {**z, "eef_pos": prefix}, "continuation": {**z, "obj_pos": cont}, "prefix_action": act, "continuation_action": 0.0},
            "extraction_success": success}


def test_reproduction_rule():
    ok = {"planner_extraction_complete": True}
    assert F.reproduces(_summary(), ok)
    assert F.reproduces(_summary(prefix=1e-5), ok)
    assert not F.reproduces(_summary(prefix=1.1e-4), ok)                                  # the float32-replay drift is rejected
    assert not F.reproduces(_summary(cont=2e-5), ok) and not F.reproduces(_summary(act=1e-3), ok)
    assert not F.reproduces(_summary(success=False), ok)                                  # outcome must match the recording
    assert F.reproduces(_summary(success=False), {"planner_extraction_complete": False})


def test_policy_run_refused_without_verified_restoration(tmp_path, monkeypatch):
    monkeypatch.setattr(F, "OUT", tmp_path)
    with pytest.raises(SystemExit, match="not in the predefined scene set"):
        F.run("policy", 2003)
    with pytest.raises(SystemExit, match="no planner continuation"):
        F.run("policy", 2001)
    (tmp_path / "planner/seed_2001").mkdir(parents=True)
    (tmp_path / "planner/seed_2001/planner_continuation.npz").write_bytes(b"")
    with pytest.raises(SystemExit, match="not been verified"):
        F.run("policy", 2001)
    (tmp_path / "verify/seed_2001").mkdir(parents=True)
    (tmp_path / "verify/seed_2001/summary.json").write_text(json.dumps({"verification": {"bit_identical": False}}))
    with pytest.raises(SystemExit, match="not been verified"):
        F.run("policy", 2001)


def test_settings_are_the_f004_rollout_and_f016_checkpoint():
    assert (F.MAX_STEPS, F.EXECUTE) == (750, 10)
    rec = json.loads((ROOT / "docs/v2_f016/training.json").read_text())
    assert rec["checkpoint_model_sha256"] == F.CKPT_SHA
