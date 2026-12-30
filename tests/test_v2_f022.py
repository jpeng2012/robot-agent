"""F022 deterministic lift-off + handoff: predeclared constants, direction metric, gate refusal (v2_f022_handoff.py)."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
import v2_f022_handoff as F  # noqa: E402


def _worker_constants():
    """Read the worker's lift-off constants without importing the simulator stack."""
    src = (ROOT / "v2_f022_worker.py").read_text()
    line = next(x for x in src.splitlines() if x.startswith("LIFT_TARGET_M, "))
    names, values = line.split("=")
    return dict(zip([n.strip() for n in names.split(",")], [float(v) for v in values.split(",")]))


def test_liftoff_constants_respect_the_phase_rule_and_the_expert_envelope():
    c = _worker_constants()
    import v2_f020_phase as P20
    assert c["LIFT_TARGET_M"] > P20.LIFT_RISE_M                     # the causal withdraw event can fire
    expert_min = min(x["rise_mm"] for x in json.loads((ROOT / "docs/v2_f021/analysis.json").read_text())["expert_lift_off_segment"]["per_episode"])
    assert c["LIFT_TARGET_M"] * 1000 < expert_min                    # never higher than the smallest expert lift-off (20.9 mm)
    assert c["LIFT_RATE_M"] == 0.001 and c["TRACK_ABORT_M"] == 0.003 and c["LIFT_MAX_STEPS"] == 80


def test_direction_metric():
    assert F.angle_xy([1.0, 0.0, 0.3], [1.0, 0.0]) == pytest.approx(0.0)
    assert F.angle_xy([0.0, 1.0, 0.0], [1.0, 0.0]) == pytest.approx(90.0)
    assert F.angle_xy([-1.0, -1.0, 0.0], [1.0, 0.0]) == pytest.approx(135.0)
    assert F.angle_xy([0.0, 0.0, 5.0], [1.0, 0.0]) == 180.0          # no horizontal motion counts as the wrong direction


def test_predeclared_gate():
    assert F.GATE["liftoffs_certified_min"] == 9 and F.GATE["handoffs_valid_min"] == 9
    assert F.GATE["first_target_feasible_fraction"] == F.GATE["moves_in_correct_direction_fraction"] == F.GATE["not_underpredicting_fraction"] == 0.75
    assert (F.MOVE_MM, F.DIRECTION_DEG, F.COMPARABLE_MM) == (2.0, 45.0, 5.0)


def test_rollout_refused_when_the_gate_did_not_pass(tmp_path, monkeypatch):
    rec = tmp_path / "handoff.json"
    rec.write_text(json.dumps({"gate": {"passed": False}, "scenes": {}}))
    monkeypatch.setattr(F, "DOCS", tmp_path)
    with pytest.raises(SystemExit, match="did not pass"):
        F.rollout(2001)
