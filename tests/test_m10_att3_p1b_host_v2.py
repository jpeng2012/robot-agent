"""ATT3-P1b forward host test (development version): `test_round_job_plans` with a stage of its own. See
docs/scale001/m10/ddce/att3/p1b_dev/p1b_host_tests_v2.py. The frozen test stays as it is."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "docs/scale001/m10/ddce/att3/p1a"), str(ROOT / "docs/scale001/m10/ddce/att3/p1b"), str(ROOT / "docs/scale001/m10/ddce/att3/p1b_dev")]
import p1b_panels as PN  # noqa: E402
import p1b_pilot as LP  # noqa: E402


@pytest.fixture
def stage(tmp_path, monkeypatch):
    monkeypatch.setattr(LP, "OUT", tmp_path)                            # never the live stage
    return tmp_path


def groups(early, n):
    out = [early[k:k + n] for k in range(0, len(early), n)]
    assert all(len({(j[1], j[4]) for j in g}) == 1 for g in out)         # a matched group (task, repeat) is consecutive
    return out


def test_round_job_plans_before_the_pin(stage):
    assert len(LP.plan_jobs("0")) == 15 and {m for m, _, _ in LP.plan_jobs("0")} == {"export"}
    assert len(LP.plan_jobs("2")) == 15
    fin, early = LP.plan_jobs("final"), LP.plan_jobs("early")
    assert len(fin) == 36 and {j[0] for j in fin} == {"refusal_final"} and len(early) == 6 * 3 * 3
    assert all([j[3] for j in g] == list(LP.EARLY_ARMS) for g in groups(early, 3))
    assert [j[2] for j in fin] == list(range(len(fin))) and [j[2] for j in early] == list(range(len(early)))
    pan = PN.load()["panels"]
    assert [j[1] for j in fin] == [e["list_index"] for e in pan["unexposed"] + pan["regression"] + pan["development"]]
    li = {j[1] for j in early}
    assert li <= {j[1] for j in fin} and len(li) == 6
    with pytest.raises(ValueError):
        LP.plan_jobs("5")


def test_round_job_plans_after_the_pin(stage):
    (stage / "roundfinal").mkdir()
    (stage / "roundfinal/artifacts.json").write_text(json.dumps([{"label": "G_x", "sha256": "0", "code": ""}]))
    arms = LP.early_arms(stage)
    early = LP.plan_jobs("early")
    assert set(LP.EARLY_ARMS) < set(arms) and len(early) == 6 * 3 * len(arms)
    assert all([j[3] for j in g] == list(arms) for g in groups(early, len(arms)))


def test_the_forward_step_replaces_exactly_one_frozen_test():
    import p1b_host_tests_v2 as V2
    cmd = V2.command()
    assert cmd[-2:] == ["--deselect", V2.REPLACED] and set(LP.P1B_TESTS) <= set(cmd) and V2.FORWARD in cmd
    assert "def test_round_job_plans():" in (ROOT / V2.REPLACED.split("::")[0]).read_text()
