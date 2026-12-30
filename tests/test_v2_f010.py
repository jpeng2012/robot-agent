"""F010 information-sufficiency probe (v2_f010_probe.py): decision rule, waypoint reconstruction and leakage control. Needs numpy."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
np = pytest.importorskip("numpy")
import v2_f010_probe as F  # noqa: E402

EP = ROOT / "traces/v2/f004_extract/seed_1027"


def test_decision_rule_is_the_predeclared_one():
    c = lambda a, b: F.decide(a, b)["classification"]
    assert (F.A_MAX, F.NONE_MIN) == (0.246, 0.317)
    assert c(0.246, 0.40).startswith("A sufficient") and c(0.20, 0.20).startswith("A sufficient")       # A is tested first
    assert c(0.277, 0.227).startswith("B sufficient") and c(0.30, 0.246).startswith("B sufficient")
    assert c(0.33, 0.32).startswith("neither") and c(0.40, 0.318).startswith("neither")
    assert c(0.30, 0.30).startswith("intermediate") and c(0.33, 0.30).startswith("intermediate") and c(0.30, 0.33).startswith("intermediate")


def test_variants_differ_only_in_the_six_planner_channels():
    assert F.VARIANTS == ("A_grasp", "B_waypoint", "L_command", "0_state_only") and F.H == 50 and F.STRIDE == 8
    if not EP.exists():
        pytest.skip("recorded episode not available")
    meta, S, n, rows = F.episode_rows(EP)
    X = {v: F.features(meta, S, n, rows, v) for v in F.VARIANTS}
    keep = X["A_grasp"][1]
    assert all(np.array_equal(x[1], keep) for x in X.values()) and all(np.array_equal(x[0][:, :26], X["A_grasp"][0][:, :26]) for x in X.values())
    R0 = int(np.argmax(keep))
    assert not keep[:R0].any() and keep[R0:].all() and (S["action"][:R0, 11] > 0).all()               # retreat rows are excluded for every variant
    assert np.all(X["0_state_only"][0][:, 26:] == 0)


@pytest.mark.skipif(not EP.exists(), reason="recorded episode not available")
def test_waypoint_reconstruction_and_command_identity_on_a_recorded_episode():
    meta, S, n, rows = F.episode_rows(EP)
    tr = json.loads((EP / "v1_trace.json").read_text())
    xt, R0 = tr["extraction_trace"], len((tr.get("retreat_trace") or {}).get("trace") or [])
    transit = [t for t in range(R0, n) if xt[t - R0]["phase"] == "transit"]
    assert transit and max(rows[t]["seg_fit_m"] for t in transit) < 1e-4                         # every look-ahead command lies on the reconstructed route
    for t in transit[1:]:
        dv = 0.8 * (np.array(xt[t - R0]["cmd_pos"]) - np.array(xt[t - R0 - 1]["eef"]))
        a = np.array(xt[t - R0]["action_dpos"])
        if np.linalg.norm(dv) < 0.0049:
            assert np.abs(a - dv).max() < 2e-5                                                    # the command determines the action (leakage control)
    assert np.allclose(rows[transit[-1]]["waypoint"][0], json.loads((EP / "grasps/seed_1027.json").read_text())["grasps"][F.F9.selected_grasp(EP)[2]["candidate_index"]]["pre"])
