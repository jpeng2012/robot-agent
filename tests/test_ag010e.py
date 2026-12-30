"""AG010-E (evaluation only): the limit rule, candidate integrity, and the refusal to evaluate without frozen limits."""
import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import ag010e_eval as E  # noqa: E402


def test_limits_come_from_goal_reaching_development_episodes_only():
    rows = [{"success": True, "operation_s": [1.0, 9.4], "wall_s": 70.0, "end": "goal"},
            {"success": False, "operation_s": [60.0], "wall_s": 300.0, "end": "wall-clock timeout", "operation_timeouts": 1}]
    lim = E.derive({"f": rows})["f"]
    assert (lim["op_timeout_s"], lim["episode_s"]) == (20.0, 150.0)                 # 2 x 9.4 -> floor 20; 2 x 70 -> 150
    assert lim["measured"]["ended_at_provisional_cap"] == 1 and lim["measured"]["goal_episodes"] == 1
    assert E.derive({"f": rows[1:]})["f"]["episode_s"] == E.FLOORS["episode_s"]      # no goal episode: the runtime's defaults


def test_candidates_must_match_their_frozen_hashes_and_a_run_without_programs_has_none(tmp_path, monkeypatch):
    monkeypatch.setattr(E, "SRC", tmp_path)
    d = tmp_path / "retrieval_p0_a" / "programs"
    d.mkdir(parents=True)
    (d / "v1.py").write_text("x = 1\n")
    (d / "frozen.json").write_text(json.dumps({"candidates": {"v1.py": hashlib.sha256(b"x = 1\n").hexdigest()}}))
    assert E.candidates("retrieval_p0_a") == {1: "x = 1\n"}
    (d / "v1.py").write_text("x = 2\n")
    with pytest.raises(SystemExit):
        E.candidates("retrieval_p0_a")
    (tmp_path / "dynobstruction_p0_b" / "programs").mkdir(parents=True)
    assert E.candidates("dynobstruction_p0_b") == {}


def test_evaluation_refuses_to_start_without_frozen_limits_and_writes_outside_the_original_record(tmp_path, monkeypatch):
    monkeypatch.setattr(E, "LIMITS_FILE", tmp_path / "limits.json")
    with pytest.raises(SystemExit):
        E.evaluate("retrieval_p0_a")
    assert E.OUT.name == "ag010e" and E.OUT != E.SRC
