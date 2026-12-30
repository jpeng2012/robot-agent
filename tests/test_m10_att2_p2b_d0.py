"""ATT2-P2b-D0 (exploratory, CPU): the retrospective policies B0-B3 read only the runtime view, keep passive
evidence first, and reproduce the committed results file from the archived development evidence."""
import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
P2B = ROOT / "docs/scale001/m10/ddce/att2/p2b"
sys.path.insert(0, str(P2B))
import p2b_d0_analysis as P  # noqa: E402

TAU = 0.0025


def rt(blocking=("clearance",), short=0.001, level="clean", relax="SELECT", joint=None, carry=None, looks_option=None):
    st = [[0.0, 0.0, 0.0, 0.0], [0.1, 0.0, 0.0, 0.0]]
    look = {"valid": True, "st": st, "obstacles": [], "option": looks_option, "plan": {"action": "ABSTAIN", "signature": None}}
    return {"e0": {"object": 0, "target": [0, 0, 0], "st": st, "obstacles": [], "blocking_neighbour": None, "moved_since_plan": [],
                   "moves_left": 2, "steps_spent": 0, "level": level,
                   "sensitivity": {"blocking": list(blocking), "relax_clearance_m": short, "relax_joint_rad": joint, "relax_carry_m": carry}},
            "p_same": {"option": None, "reproduced": True, "replan": {"action": "ABSTAIN", "signature": None}},
            "p_look": [copy.deepcopy(look) for _ in range(3)], "p_view": {"valid": False},
            "p_relax": {"bounds": list(blocking), "delta": {"clearance_m": TAU}, "option": None, "plan": {"action": relax, "signature": "s"}},
            "cost": {"looks": 4, "overview_steps": 30, "planner_calls": 10}}


def test_b0_is_a0():
    for r in (rt(short=0.001), rt(short=0.004), rt(blocking=("joint_margin",), short=None)):
        assert P.b0(r, TAU)["intervention"] == P.ARMS.a0(r, TAU)["intervention"]


def test_passive_evidence_is_kept_before_p_relax():
    r = rt(short=0.001, relax="SELECT")                    # P_relax would also select: A3's wrong-direction pattern
    for f in (P.b1, P.b2, P.b3):
        assert f(r, TAU)["intervention"] == "REOBSERVE_REPLAN"
    assert P.ARMS.a3(r, TAU)["intervention"] == "REVISE_PLAN_BOUND"


def test_b1_uses_p_relax_only_after_passive_abstention():
    assert P.b1(rt(short=0.004, relax="SELECT"), TAU)["intervention"] == "REVISE_PLAN_BOUND"
    d = P.b1(rt(short=0.004, relax="ABSTAIN"), TAU)
    assert d["intervention"] == "DIAGNOSE" and d["cf"] == "approximate"


def test_b2_refreshes_only_at_nominal_with_clearance_blocking():
    assert P.b2(rt(short=0.004, level="clean"), TAU)["probes"] == ["P_relax"]
    assert P.b2(rt(blocking=("joint_margin",), short=None, joint=0.03, level="nominal"), TAU)["probes"] == ["P_relax"]
    d = P.b2(rt(short=0.004, level="nominal", looks_option="c0"), TAU)    # all refreshed looks accept, no shift
    assert d["probes"] == ["P_same", "P_look", "P_view"] and d["intervention"] == "REOBSERVE_REPLAN" and d["cf"] == "exact"


def test_b3_reads_no_diagnostic_evidence():
    r = rt(blocking=("joint_margin",), short=None, joint=0.01)
    for k in ("p_same", "p_look", "p_view", "p_relax"):
        r.pop(k)
    d = P.b3(r, TAU)
    assert d["intervention"] == "REVISE_PLAN_BOUND" and d["names"]["delta"] == {"joint_margin_rad": P.JOINT_DELTA}
    assert P.b3(rt(blocking=("joint_margin",), short=None, joint=0.05), TAU)["intervention"] == "ABSTAIN"


def test_policies_never_receive_privileged_state():
    r = rt()
    r["privileged"] = {"reference": {"core": "H_bound"}}
    with pytest.raises(AssertionError):
        P.ARMS.decide(r, TAU)


@pytest.mark.skipif(not (P.EVID / "RUN.json").exists(), reason="archived development evidence not present")
def test_results_file_reproduces():
    got = json.loads(json.dumps(P.run(), default=str))
    want = json.loads((P2B / "p2b_d0_results.json").read_text())
    assert got == want
    assert want["n"] == {"traces": 81, "usable_refusals": 67, "eligible": 64, "tasks": 47}
    assert want["policies"]["A3"]["correct_executable"] == 31 and want["policies"]["A3"]["wrong_direction"] == 14   # frozen score unchanged
