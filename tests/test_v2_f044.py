"""V2-F044: the held-out bookkeeping of the scripted-expert experiment (no simulator)."""
import json

import v2_f044_study as S


def _write(tmp, split, cond, seed, label, extracted=False, native=False, started=False, total=None, wall=100.0, stop=None):
    d = tmp / split / cond / f"seed_{seed}"
    d.mkdir(parents=True)
    r = {"n_steps": total or 0, "wall_s": wall, "outcome": {"label": label, "success": native, "extraction_complete": extracted, "stop": stop},
         "v1_result": {"handover": {"placement_started": started}, "steps": {"retreat_and_settle": 0, "extraction": 500 if extracted else 0, "placement": 200 if started else 0, "total": total, "within_official_750": bool(total and total <= 750)}}}
    (d / "result.json").write_text(json.dumps(r))


def test_conditions_and_splits_are_disjoint_and_complete():
    assert set(S.CONDITIONS) == {"baseline", "placement", "controller", "combined"}
    assert S.CONDITIONS["baseline"] == {"placement": False, "near_cap": False} and S.CONDITIONS["combined"] == {"placement": True, "near_cap": True}
    assert S.SPLITS["dev"][1] < S.SPLITS["heldout"][0] and S.OFFICIAL == 750 and S.EXTENDED == 1050


def test_timeouts_are_their_own_outcome(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "TRACES", tmp_path)
    monkeypatch.setattr(S, "SPLITS", {"heldout": (1, 4)})
    _write(tmp_path, "heldout", "baseline", 1, "planner_timeout", wall=1500.0)
    _write(tmp_path, "heldout", "baseline", 2, "no_extraction_plan")
    _write(tmp_path, "heldout", "baseline", 3, "task_complete_native_success", extracted=True, native=True, started=True, total=700)
    _write(tmp_path, "heldout", "baseline", 4, "task_complete_native_success", extracted=True, native=True, started=True, total=900)
    b, rows = S.block("heldout", "baseline")
    assert b["returned"] == 4 and b["timeouts"] == 1 and b["declined_before_moving"] == 1
    assert b["native_1050"]["k"] == 2 and b["native_750"]["k"] == 1              # the extended horizon does not count as official success
    assert b["extraction"]["k"] == 2 and b["placement_started_of_extracted"]["k"] == 2
    assert rows[1]["timeout"] and not rows[1]["moved"]


def test_gate_thresholds_are_the_frozen_ones():
    assert S.GATES["C_min_discordant"] == 3 and S.GATES["D_min_step_reduction"] == 0.15 and S.GATES["E_min_success_scenes"] == 20 and S.GATES["E_min_success_of_extracted"] == 0.60
    assert S.TIMEOUT_S == 1500
