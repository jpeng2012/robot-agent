"""F015 baseline audit (v2_f015_audit.py): invariants of the recorded audit outputs. Standard library only."""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "docs/v2_f015"


def load(name):
    p = D / name
    if not p.exists():
        pytest.skip(f"{name} not recorded")
    return json.loads(p.read_text())


def test_interface_audit_found_no_defect():
    r = load("interface.json")
    assert r["defects_found"] == [] and len(r["checks"]) >= 15 and all(r["checks"].values())
    assert r["info"]["state_feature_declared_vs_data"] == [[6], [26]]                          # the saved config's state entry is stale; 26 channels are normalized and used


def test_precision_audit_records_bf16_storage_and_update_loss():
    r = load("precision.json")
    assert r["trainable_parameters_by_dtype"]["torch.bfloat16"] == 96607440 and r["trainable_parameters_by_dtype"]["torch.float32"] == 3273552
    floor = [s for s in r["steps"] if s["lr"] == 2.5e-6]
    peak = [s for s in r["steps"] if s["lr"] == 1e-4]
    assert all(s["groups"]["action_expert:bfloat16"]["fraction_unchanged_after_the_step"] > 0.9 for s in floor)
    assert all(s["groups"]["action_expert:float32"]["fraction_unchanged_after_the_step"] < 1e-5 for s in floor + peak)          # FP32 parameters take every update
    assert all(s["groups"]["action_expert:bfloat16"]["fraction_unchanged_after_the_step"] < 0.2 for s in peak)
    assert "torch.bfloat16" in r["steps"][0]["optimizer_state_dtypes"]                        # Adam moments kept in bf16 for bf16 parameters


def test_vision_audit_reproduces_the_f005_baseline():
    r = load("vision.json")
    assert r["chunks"] == 832 and r["approach_chunks"] == 237
    assert round(r["variants"]["original"]["approach_error"], 3) == 0.352                     # same predictions as F005 with the original images
    assert r["variants"]["original"]["approach_change_from_original"] == 0.0
    assert len(r["variants"]) == 8
