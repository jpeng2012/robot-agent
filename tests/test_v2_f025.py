"""F025: predeclared scenes and decision rule, training-only schedule record (v2_f025_extract.py)."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
np = pytest.importorskip("numpy")
import v2_f025_extract as F  # noqa: E402


def _v(success, stop=None, margin=3.0, early=False, pads=0):
    return {"extraction_success": success, "ended_by": "success" if success else ("monitor_stop" if stop else "step_limit"), "stop": {"reason": stop} if stop else None,
            "stop_within_20_steps_of_begin_withdraw": early, "pad_loss_steps": pads, "min_margin_mm": margin}


def _rows(a, b):
    return [{"prefix": {"certified": True}, "A": x, "B": y} for x, y in zip(a, b)]


def test_scenes_are_the_non_reorienting_f024_set():
    assert F.SCENES == (2002, 2004, 2007, 2017, 2018, 2021, 2041, 2046)
    b = json.loads((ROOT / "docs/v2_f024/results.json").read_text())["boundaries"]
    assert all(not b[f"seed_{s}"]["reorients"] for s in F.SCENES)


def test_decision_rule():
    ok, bad = _v(True), _v(False, "clearance 0.0179 m < 0.018")
    d = F.decide(_rows([ok] * 8, [ok] * 8))
    assert d["hybrid_target_met"] and not d["residual_justified"]                       # equal: deterministic preferred
    d = F.decide(_rows([ok] * 6 + [bad] * 2, [ok] * 8))
    assert d["residual_justified"] and d["B"]["success"] == 8
    d = F.decide(_rows([ok] * 8, [_v(True, margin=4.5)] * 8))
    assert d["residual_justified"] and "margin" in d["basis"]                           # tie broken only by the predeclared margin advantage
    d = F.decide(_rows([ok] * 8, [_v(True, margin=3.5)] * 8))
    assert not d["residual_justified"]
    d = F.decide(_rows([ok] * 8, [ok] * 6 + [bad] * 2))
    assert not d["hybrid_target_met"] and not d["residual_justified"]
    d = F.decide(_rows([ok] * 8, [ok] * 7 + [_v(False, "pad contact lost", pads=3)]))
    assert not d["hybrid_target_met"]                                                   # 7/8 but with pad loss
    excluded = [{"prefix": {"certified": False}}] + _rows([ok] * 7, [ok] * 7)
    d = F.decide(excluded)
    assert d["A"]["of"] == 8 and d["A"]["success"] == 7 and d["prefix_certified"] == 7  # excluded scenes stay in the denominator


@pytest.mark.skipif(not F.SCHEDULE.exists(), reason="schedule not present")
def test_schedule_record():
    s = json.loads(F.SCHEDULE.read_text())
    assert s["min_bin_episodes"] == F.MIN_BIN_EPISODES == 20
    f24 = json.loads((ROOT / "docs/v2_f024/results.json").read_text())["constants_training_only"]
    assert s["constants"]["withdraw_move"] == f24["withdraw_move"]
    for k in ("withdraw_move_bins", "stabilize_bins"):
        assert all(b["use"] == (b["episodes"] >= 20) for b in s[k]) and s[k][-1]["use"]
    assert s["withdraw_move_bins"][1]["target"][0] < -0.005                               # outward is -x in the base frame
