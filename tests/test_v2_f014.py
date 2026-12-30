"""F014 grasp-target learnability (v2_f014_grasp.py): decision rule, frame conversion, recorded feasibility control. Needs numpy."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
np = pytest.importorskip("numpy")
import v2_f009_intent as F9  # noqa: E402
import v2_f014_grasp as F  # noqa: E402


def test_decision_rule():
    c = lambda g: F.decide(g)["classification"]
    assert (F.LEARNABLE_MAX, F.POOR_MIN) == (0.305, 0.340) and F.REF["oracle_grasp"] == 0.277
    assert c(0.305) == "learnable grasp subgoal" and c(0.335) == "intermediate" and c(0.340) == "poor learnability" and c(0.351) == "poor learnability"


def test_world_conversion_inverts_the_relative_target():
    rng = np.random.default_rng(2)
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    pe, Re = np.array([3.6, -0.8, 1.0]), F9.quat_mat(q)
    pg = np.array([3.8, -0.7, 0.81])
    Rg = F9.quat_mat([np.cos(0.4), np.sin(0.4), 0, 0]) @ Re
    rel = F9.relative_target(pe, q, pg, Rg)
    p2, R2 = F.to_world(pe, q, rel)
    assert np.allclose(p2, pg) and np.allclose(R2, Rg, atol=1e-9)


def test_recorded_feasibility_control_passes_for_every_planner_grasp():
    p = ROOT / "docs/v2_f014/feasibility.json"
    if not p.exists():
        pytest.skip("feasibility not run")
    r = json.loads(p.read_text())
    assert r["oracle_ok"] == len(r["episodes"]) == 11                                           # the offline checks accept every grasp the planner itself selected
    assert all(v["checked"] == 33 for v in r["tally"].values())
