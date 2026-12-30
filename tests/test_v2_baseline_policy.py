"""The adopted V2 policy baseline: the pointer agrees with F067's selection, and the files on disk with the pointer."""
import json
from pathlib import Path

import pytest

import v2_baseline_policy as B

ROOT = Path(__file__).resolve().parents[1]


def test_the_pointer_is_the_checkpoint_f067_selected():
    p = B.pointer()
    f67 = json.loads((ROOT / "docs/v2_f067/checkpoints.json").read_text())["method_checkpoint"]["B"]
    assert (p["path"], p["model_sha256"], p["training_seed"], f67["run"]) == (f67["checkpoint"], f67["model_sha256"], f67["training_seed"], "B2")
    assert p["files_sha256"]["model.safetensors"] == p["model_sha256"] and p["path"].endswith(f"{p['step']:06d}/pretrained_model")
    s = json.loads((ROOT / "docs/v2_f067/summary.json").read_text())
    assert s["selected_method"] == "B" and s["selected_checkpoint"]["model_sha256"] == p["model_sha256"]


def test_the_historical_policy_is_f038_unchanged_in_the_record():
    h = json.loads(B.POINTER.read_text())["historical_policy"]
    assert h["path"] == json.loads((ROOT / "docs/v2_f067/checkpoints.json").read_text())["runs"]["A"]["checkpoint"]
    assert h["model_sha256"].startswith("9f8da81d")


def test_the_feature_list_points_at_the_same_record():
    meta = json.loads((ROOT / "feature_list.json").read_text())["meta"]
    assert meta["v2_policy_baseline"]["model_sha256"] == B.pointer()["model_sha256"] and meta["v2_policy_baseline"]["pointer"] == "docs/v2_baseline_policy.json"
    assert meta["v2_official_baseline"]["feature"] == "V2-F063"


@pytest.mark.skipif(not (ROOT / B.pointer()["path"]).is_dir(), reason="checkpoint not on this machine (traces/ is not committed)")
def test_every_file_of_the_checkpoint_matches_its_recorded_hash():
    assert all(B.verify().values())
