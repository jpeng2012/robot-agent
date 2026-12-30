"""M10 block handover, turn 69: standalone continuation evaluation of the frozen v3 (no simulator, no model)."""
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import m10_ho_calling as CR  # noqa: E402
from test_m10_ho_prefix import EXT, _episode, needs_policy, policy  # noqa: E402

DOCS = ROOT / "docs/scale001/m10/handover"
needs_data = pytest.mark.skipif(not (EXT / "out/m10ho/stage2/trusted/items_cont.json").exists() or not (EXT / "out/m10ho_r/trusted/items.json").exists(), reason="handover data not built")
SRC = (ROOT / "m10_ho_v3cont.py").read_text()


def _const(name, text):
    return re.search(rf"^{name}\s*=\s*(.+?)(\s*#.*)?$", text, re.M).group(1)


def test_guards_and_paths_are_those_of_stage2():
    import m10_ho as H
    th4, th = (ROOT / "scale001_m4r1_toolhost.py").read_text(), (ROOT / "m10_ho_toolhost.py").read_text()
    assert "PEAK_GB, CEILING_GB, MARGIN_GB = 0.5, 45.0, 20.0" in SRC and "PEAK_GB, PROJECT_CEILING_GB, DISK_MARGIN_GB = 0.5, 45.0, 20.0" in th4
    assert "S_PER_STEP, START_S = 0.25, 300" in SRC and "CONT_MAX, CONT_S_PER_STEP, CONT_START_S = 2, 0.25, 300" in th
    ns = {"EXT": ROOT.parent / "external/scale001/out", "DOCS": DOCS, "ROOT": ROOT}
    fi, fp = eval(_const("FROZEN_ITEMS, FROZEN_PREFIX", SRC), ns)
    ba, _ = eval(_const("BASELINE_A, DECLINE_F", SRC), ns)
    assert (fi, fp, ba) == (H.CONT_ITEMS, H.CONT_PREFIX, H.CONT_BASELINE)


@needs_data
def test_the_supplement_is_exactly_the_two_upright_recoveries_outside_the_frozen_set():
    s3 = json.loads((DOCS / "stage2_acquire2/score_v3.json").read_text())
    upright = sorted(r["id"] for r in s3["per_item"] if r["kind"] == "disrupted" and r["steps_used"] and r["block_state"] == "upright")
    ns = {}
    exec(_const("SUPP_SRC, SUPP_IDS", SRC).split(",", 1)[1].join(["SUPP_IDS =", ""]), ns)
    assert sorted(ns["SUPP_IDS"]) == upright and len(upright) == 2
    frozen = {i["id"] for i in json.loads((EXT / "out/m10ho/stage2/trusted/items_cont.json").read_text())["items"]}
    assert not frozen & set(upright)
    local = {i["id"]: i for i in json.loads((EXT / "out/m10ho/stage2/stage1/items_agent.json").read_text())["items"]}
    assert all(local[k]["rebuild"] == "pose" for k in upright)                       # Stage 2 rebuilt them by pose ...
    r1 = json.loads((DOCS / "stage1r/result.json").read_text())["situations"]
    assert all(r1[local[k]["opaque"]]["faithful"] is False for k in upright)        # ... because their prefix is not faithful


PLANS = r'''
import json, sys
sys.path.insert(0, sys.argv[1])
import m10_ho_cont as C, m10_ho_v3cont as V
print(json.dumps({"check": V.program_check(), "prep": V.prepare(sys.argv[2]), "frozen": C.plans(V.frozen_items(), "F", V.FROZEN_PREFIX, program=V.PROGRAM),
                  "stage1c_F": json.load(open(str(V.FROZEN_PREFIX.parent / "plans_F.json"))), "caps": V.caps(),
                  "written": {k: json.load(open(sys.argv[2] + f"/plans_{k}.json")) for k in V.LABELS}, "supp": [i["id"] for i in V.supp_items()]}))
'''


@needs_policy
@needs_data
def test_the_frozen_launch_is_the_stage2_continuation_launch_with_v3(tmp_path):
    o = policy(PLANS, tmp_path)
    assert o["check"] == {"sha256_ok": True, "asks_for": []} and o["prep"] == {"frozen_F": 10, "supp_A": 2, "supp_F": 2}
    assert o["written"]["frozen_F"] == o["frozen"]
    strip = lambda ps: [{k: v for k, v in p.items() if k != "capability"} for p in ps]  # noqa: E731
    assert strip(o["frozen"]) == strip(o["stage1c_F"])                               # same seeds, prefixes, budget and calling rule as Stage 1C
    assert all(p["capability"].endswith("stage2_acquire2/programs/v3.py") for p in o["frozen"])
    a, f = o["written"]["supp_A"], o["written"]["supp_F"]
    assert [p["situation"] for p in a] == [p["situation"] for p in f] and all("capability" not in p for p in a) and strip(a) == [{**p, "arm": "A"} for p in strip(f)]
    assert all(p["budget_after_trigger"] == 600 and p["calling"] == CR.RULE for p in a + f)
    assert o["caps"]["launches"] == 3 and o["caps"]["api_usd"] == 0 and o["caps"]["model_requests"] == 0


REFUSE = r'''
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import m10_ho_cont as C, m10_ho_v3cont as V
V.AUTH, V.WORK = Path(sys.argv[2]) / "none.json", Path(sys.argv[2]) / "work"
C.launch = lambda *a, **k: (_ for _ in ()).throw(AssertionError("launched"))
try:
    V.run()
except SystemExit as e:
    print(json.dumps({"exit": str(e), "work": V.WORK.exists()}))
'''


@needs_policy
def test_nothing_runs_without_the_users_authorization(tmp_path):
    o = policy(REFUSE, tmp_path)
    assert "no V3 continuation authorization" in o["exit"] and "nothing was run" in o["exit"] and o["work"] is False


FINISH = r'''
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import m10_ho_v3cont as V
out, fi, si = Path(sys.argv[2]), json.loads(sys.argv[3]), json.loads(sys.argv[4])
V.frozen_items, V.supp_items = (lambda: fi), (lambda: si)
V.BASELINE_A, V.DECLINE_F, V.WORK = out / "base.json", out / "decl.json", out / "work"
print(json.dumps(V.finish(out), default=str))
'''


def _items(spec):
    exp = {"box": [0.0, 0.1, 0.77, 0.7071, 0.7071, 0, 0], "touching": [], "fingers": {"fl_joint7": 0.045, "fr_joint7": 0.0}}
    return [{"opaque": o, "seed": s, "item_kind": k, "expect": exp, "prefix": [[0.0] * 14] * T} for o, s, k, T in spec]


@needs_policy
def test_finish_reports_recovery_hand_back_pairs_and_preservation(tmp_path):
    fi = _items((("case_02", 3116, "fallen", 300), ("case_03", 3118, "fallen", 280), ("case_04", 3119, "completed", 260)))
    si = _items((("case_08", 3116, "fallen", 261),))
    F, SA, SF = (tmp_path / x for x in ("ho_v3c_F", "ho_v3c_sA", "ho_v3c_sF"))
    for d in (F, SA, SF):
        (d / "record").mkdir(parents=True)
    _episode(F, 0, 3116, "case_02", "F", 300, 520, "policy", [(CR.PHYSICAL, 150, 450)], 520)          # stands it up, pi0.5 completes
    _episode(F, 1, 3118, "case_03", "F", 280, None, None, [(CR.OBSERVATION, 0, 280)], 880)            # declines, budget end
    _episode(F, 2, 3119, "case_04", "F", 260, None, None, [(CR.OBSERVATION, 0, 260)], 860)            # mid-handover lost
    _episode(SA, 0, 3116, "case_08", "A", 261, None, None, [], 861)
    _episode(SF, 0, 3116, "case_08", "F", 261, None, None, [(CR.PHYSICAL, 190, 451)], 861)
    base = {"case_02": {"kind": "fallen", "outcome": "not_completed_within_budget", "success": False}, "case_03": {"kind": "fallen", "outcome": "not_completed_within_budget", "success": False},
            "case_04": {"kind": "completed", "outcome": "completed_by_policy", "success": True}}
    (tmp_path / "base.json").write_text(json.dumps(base))
    (tmp_path / "decl.json").write_text(json.dumps({k: {"outcome": v["outcome"]} for k, v in base.items()}))
    r = policy(FINISH, tmp_path, json.dumps(fi), json.dumps(si))
    t, s = r["frozen"]["totals"], r["frozen"]["situations"]
    assert r["engineering_failures"] == [] and r["claim_limit"].startswith("one stochastic run")
    assert t["gained"] == 1 and t["not_gained"] == 1 and t["lost"] == 1 and t["interference"] == 1 and t["mid_handover_kept"] == 0 and t["mid_handover"] == 1
    assert t["program_moved"] == 1 and t["upright_at_handback_fallen"] == 1 and t["completed_after_handback"] == 1
    assert s["case_02"]["immediate"]["upright"] is True and s["case_02"]["steps_under_program"] == 150 and s["case_02"]["policy_steps_after_handback"] == 70
    assert s["case_03"]["closed_by"] == "budget_end" and s["case_04"]["paired"] == "lost"
    sp = r["supplement"]
    assert sp["pairing_valid"] is True and sp["situations"]["case_08"]["same_state_at_T"] is True and sp["totals"]["upright_at_handback_fallen"] == 1
    assert sp["situations"]["case_08"]["paired"] == "not_gained" and sp["situations"]["case_08"]["closed_by"] == "budget_end"


@needs_policy
def test_a_late_first_call_or_a_missing_episode_is_an_engineering_failure(tmp_path):
    fi, si = _items((("case_02", 3116, "fallen", 300),)), _items((("case_08", 3116, "fallen", 261),))
    F, SA, SF = (tmp_path / x for x in ("ho_v3c_F", "ho_v3c_sA", "ho_v3c_sF"))
    for d in (F, SA, SF):
        (d / "record").mkdir(parents=True)
    _episode(F, 0, 3116, "case_02", "F", 300, None, None, [(CR.OBSERVATION, 0, 305)], 900)
    _episode(SA, 0, 3116, "case_08", "A", 261, None, None, [], 861)
    (tmp_path / "base.json").write_text(json.dumps({"case_02": {"kind": "fallen", "outcome": "not_completed_within_budget", "success": False}}))
    (tmp_path / "decl.json").write_text(json.dumps({}))
    r = policy(FINISH, tmp_path, json.dumps(fi), json.dumps(si))
    assert any("first call not at T" in b for b in r["engineering_failures"]) and any("ho_v3c_sF case_08: no episode" in b for b in r["engineering_failures"])
    assert r["supplement"]["pairing_valid"] is False
