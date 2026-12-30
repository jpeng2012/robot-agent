"""PER004 protected evaluation: scoring rules, the incorrect-estimate ladder, the replay consumption diagnostic and the
runner's refusals. No simulator; the consumption diagnostic is exercised with a small program written for this test."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import per004_adapter as AD  # noqa: E402
import per004_consume as CO  # noqa: E402
import per004_eval as EV  # noqa: E402
import per004_eval_score as SC  # noqa: E402

RING, SHANK = SC.RING, SC.SHANK
TRUE = {RING: {"center": [0.7, 0.0, 0.74], "normal": [0.0, 0.0, 1.0], "inner_r": 0.014}, SHANK: {"axis": [[0.8189, 0.0, 1.132716], [0.88, 0.0, 1.132716]], "radius": 0.00249}}


def step(k, seed, shank_tip, action=None, ring_valid=True, basis="current valid estimate", z=0.73, enc=False):
    shown = {RING: {"center": [0.7002, 0.0, 0.74], "identity": RING, "valid": True, "basis": "current valid estimate", "source": {"camera": "c"}, "age": 0} if ring_valid else {"identity": RING, "valid": False},
             SHANK: {"axis": [shank_tip, [0.88, 0.0, 1.131]], "radius": 0.0025, "identity": SHANK, "valid": True, "basis": basis, "source": {"camera": "c"}, "age": 0}}
    obs = {"objects": {"arm0": {"type": "arm", "x": 0.0, "y": 0.0, "z": 1.0}, "wrench_1": {"type": "tool", "x": 0.7, "y": 0.0, "z": z}}, "features": shown, "goal_met": False, "done": False}
    return {"policy": "T", "condition": "G1", "seed": seed, "k": k, "cmd": "reset" if k == 0 else "execute_action", "action": action, "status": None if k == 0 else "completed", "steps": None if k == 0 else 10, "wall_s": 0.1,
            "shown_features": shown, "shown": obs, "result": None, "unavailable": [] if ring_valid else [RING], "sensor": None, "errors": AD.feature_errors(TRUE, shown),
            "true": {"objects": {"wrench_1": {"z": z}}, "features": TRUE, "goal_feedback": {"goal.0.encloses": enc}, "goal_met": False, "steps_used": 10 * k}}


GOOD, BAD = [0.819, 0.0, 1.1315], [0.864, 0.0, 1.178]


def test_incorrect_and_catastrophic_thresholds_apply_only_to_estimates_shown_as_valid():
    assert SC.incorrect(step(0, 1, GOOD)) == {}
    assert SC.incorrect(step(0, 1, BAD)) == {SHANK: "catastrophic"}
    assert SC.incorrect(step(0, 1, [0.819, 0.0, 1.137])) == {SHANK: "incorrect"}
    s = step(0, 1, BAD)
    s["shown_features"][SHANK]["source"] = {"origin": "simulator feature query (oracle)"}        # a privileged entry is not an estimate
    assert SC.incorrect(s) == {}
    s = step(0, 1, BAD)
    s["shown_features"][SHANK]["valid"] = False
    assert SC.incorrect(s) == {}
    assert SC.WRONG == {"ring_center_mm": 4.0, "shank_tip_mm": 4.0, "shank_axis_deg": 5.0} and SC.OBJECTIVES == {"K2_control_gate_G0_min": 22, "K4_margin_below_G0v": 3, "A_G2_absolute_min": 18}


def test_intervals_and_sign_test():
    assert SC.wilson(24, 24)[1] == 1.0 and 0.85 < SC.wilson(24, 24)[0] < 0.87
    assert SC.wilson(0, 24)[0] == 0.0 and SC.wilson(0, 0) is None
    assert SC.sign_test(6, 0) == 0.0312 and SC.sign_test(5, 0) == 0.0625 and SC.sign_test(3, 3) == 1.0 and SC.sign_test(0, 0) is None


def test_transitions_are_paired_per_stratum_and_never_mix_strata():
    a = {"rows": {s: {"success": True} for s in list(range(5)) + list(range(6000, 6024))}}
    b = {"rows": {s: {"success": s not in (2, 6001, 6002)} for s in list(range(5)) + list(range(6000, 6024))}}
    g, o = SC.transitions(a, b, "generated"), SC.transitions(a, b, "official")
    assert (g["pairs"], g["both"], g["first_only"], g["discordant_layouts"]["first_only"]) == (24, 22, 2, [6001, 6002])
    assert (o["pairs"], o["first_only"], o["discordant_layouts"]["first_only"]) == (5, 1, [2])


class Toy:
    """Stands for vabar002_coder.Loaded: a program that reads the shank only at decision 0 (like B) or always (like A)."""

    def __init__(self, code):
        self.always, self.tip = code == "always", None

    def reset(self, obs):
        try:
            self.tip = obs["features"][SHANK]["axis"][0]
        except KeyError as e:
            return f"KeyError: {e}"
        return None

    def act(self, obs, last):
        try:
            _ = obs["features"][RING]["center"]
            if self.always:
                self.tip = obs["features"][SHANK]["axis"][0]
        except KeyError as e:
            return None, f"KeyError: {e}"
        return {"skill": "move_arm", "objects": ["arm0"], "params": [round(self.tip[0], 4), 0.0, round(self.tip[2], 4)]}, None

    def close(self):
        pass


class ToyVC:
    Loaded = Toy


def episode(code, tips, seed=6000):
    """A recorded episode of the toy program shown the given shank tips."""
    p, steps = Toy(code), []
    p.reset(step(0, seed, tips[0])["shown"])
    action = None
    for k, tip in enumerate(tips):
        s = step(k, seed, tip, action)
        steps.append(s)
        action = p.act(s["shown"], None)[0]
    return steps


def test_consumption_incorrect_estimate_read_by_the_program_and_changing_its_action():
    r = CO.analyse(ToyVC, "always", episode("always", [GOOD, GOOD, BAD, GOOD]), True)
    assert r["replay_exact"] and len(r["incorrect"]) == 1
    i = r["incorrect"][0]
    assert (i["k"], i["feature"], i["kind"], i["consumed"], i["action_changed_at_k"], i["first_changed_decision"]) == (2, SHANK, "catastrophic", True, True, 2)
    assert r["consumption_profile"][SHANK] == [0, 1, 2, 3] and r["consumption_profile"][RING] == [0, 1, 2, 3]


def test_consumption_incorrect_estimate_returned_but_not_read():
    r = CO.analyse(ToyVC, "once", episode("once", [GOOD, GOOD, BAD, GOOD]), True)
    i = r["incorrect"][0]
    assert r["replay_exact"] and (i["consumed"], i["action_changed_at_k"], i["first_changed_decision"]) == (False, False, None)
    assert r["consumption_profile"][SHANK] == [0]


def test_consumption_makes_no_attribution_when_the_replay_does_not_reproduce_the_run():
    steps = episode("always", [GOOD, GOOD, BAD, GOOD])
    steps[2]["action"] = {"skill": "wait", "objects": [], "params": [1.0]}                       # the record disagrees with the program
    r = CO.analyse(ToyVC, "always", steps, True)
    assert r["replay_exact"] is False and r["replay_mismatch_at"] == 1 and r["incorrect"][0]["consumed"] is None and "consumption_profile" not in r


def write_cell(d, policy, cond, rows, steps):
    c = d / policy / cond
    c.mkdir(parents=True)
    (c / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (c / "steps.jsonl").write_text("".join(json.dumps(s) + "\n" for s in steps))
    (c / "gpu.jsonl").write_text(json.dumps({"seed": 0, "server_mib": 650}) + "\n")


def test_scoring_keeps_the_five_levels_of_an_incorrect_estimate_apart(tmp_path):
    seeds = list(range(5)) + list(range(6000, 6024))
    for cond in SC.CONDITIONS:
        rows, steps = [], []
        for s in seeds:
            bad = cond == "G1" and s == 6003
            fail = (cond == "G1" and s in (6003, 6004)) or (cond == "G0v" and s == 6005)
            ep = episode("always", [GOOD, BAD if bad else GOOD, BAD if bad else GOOD], s)
            if cond in ("G0", "G0v"):
                for x in ep:
                    for f in x["shown_features"].values():
                        f["source"] = {"origin": "simulator feature query (oracle)"}
                    x["errors"] = {}
            for x in ep:
                x["condition"] = cond
            steps += ep
            rows.append({"seed": s, "success": not fail, "category": "success" if not fail else "step budget", "end": "goal" if not fail else "step budget", "skills": 2, "wall_s": 50.0, "provider_s": 0.01, "first_unavailable": None})
        write_cell(tmp_path, "A", cond, rows, steps)
    cons = tmp_path / "cons.json"
    by = {}
    for line in (tmp_path / "A/G1/steps.jsonl").read_text().splitlines():
        s = json.loads(line)
        by.setdefault(s["seed"], []).append(s)
    cons.write_text(json.dumps({"cells": {"A/G1": {"6003": CO.analyse(ToyVC, "always", by[6003], True)}}}))
    out = tmp_path / "out.json"
    SC.main(str(tmp_path), str(out), consumption=str(cons))
    r = json.loads(out.read_text())["programs"]["A"]
    g = r["strata"]["generated"]["cells"]
    inc = g["G1"]["incorrect_estimates"]
    assert inc["accepted_by_the_estimator"] == {"observations": 2, "catastrophic": 2} and inc["returned_to_the_provider"] == {"observations": 2, "catastrophic": 2, "episodes": 1}
    assert inc["consumed_by_the_provider"] == {"observations": 2, "catastrophic": 2, "not_determined": 0} and inc["changed_an_action"]["at_the_same_decision"] == 2
    assert inc["episodes_failed_after_a_consumed_incorrect_estimate"] == [6003]
    assert g["G1"]["success"] == 22 and g["G0v"]["success"] == 23 and r["strata"]["official"]["cells"]["G1"]["episodes"] == 5 and r["strata"]["official"]["cells"]["G1"]["success"] == 5
    c = r["criteria_generated_unknown_dimensions"]
    assert c["K2_control_gate"]["met"] and c["K4_relative"]["G1"] == {"success": 22, "G0v": 23, "required": 20, "met_count": True, "failures_with_an_incorrect_shown_feature_before": 1}
    assert c["K6_zero_met_unknown"] is False and c["strict_zero_consumed_catastrophic"]["G1"] == 2 and c["strict_zero_consumed_catastrophic"]["G2"] == 0
    assert c["absolute_feasibility_G2"]["met"] and r["gpu_server_mib_max"]["G1"] == 650
    assert r["strata"]["generated"]["paired"]["G0v->G1"]["discordant_layouts"] == {"first_only": [6003, 6004], "second_only": [6005]}


def test_runner_refuses_without_a_frozen_protocol_and_outside_its_pools(monkeypatch, tmp_path):
    monkeypatch.setattr(EV, "PROTOCOL", tmp_path / "none.json")
    with pytest.raises(SystemExit):
        EV.verify_frozen()
    (tmp_path / "p.json").write_text(json.dumps({"status": "PROPOSED", "frozen_files_sha256": {}}))
    monkeypatch.setattr(EV, "PROTOCOL", tmp_path / "p.json")
    with pytest.raises(SystemExit):
        EV.verify_frozen()
    (tmp_path / "p.json").write_text(json.dumps({"status": "FROZEN", "frozen_files_sha256": {"per004_sense.py": "0" * 64}}))
    with pytest.raises(SystemExit):
        EV.verify_frozen()
    with pytest.raises(SystemExit):
        EV.cell("smoke", "A", "G0", str(ROOT), layout="6000")
    assert EV.RANGES == "0-4,6000-6023" and list(EV.OFFICIAL) == [0, 1, 2, 3, 4] and (EV.GENERATED.start, EV.GENERATED.stop) == (6000, 6024)
    assert EV.stratum(3) == "official" and EV.stratum(6010) == "generated" and EV.stratum(5001) == "development"


def test_an_interrupted_episode_is_recorded_as_a_fault_and_a_complete_cell_is_never_rerun(tmp_path, monkeypatch):
    import ag012_runtime as RT
    monkeypatch.setattr(RT, "MAX_DECISIONS_FACTOR", RT.MAX_DECISIONS_FACTOR)          # the runner sets this module value; restore it for other tests
    d = tmp_path / "traces/per004/eval_smoke/A/G0"
    d.mkdir(parents=True)
    (tmp_path / "traces/vabar002/acq_a/programs").mkdir(parents=True)
    (tmp_path / "traces/vabar002/acq_a/programs/v1.py").write_bytes((ROOT / "traces/vabar002/acq_a/programs/v1.py").read_bytes())
    (d / "started.jsonl").write_text(json.dumps({"seed": 5001, "t": 0}) + "\n")
    (d / "rows.jsonl").write_text("")
    (d / "COMPLETE.json").write_text("{}")
    with pytest.raises(SystemExit):
        EV.cell("smoke", "A", "G0", str(tmp_path), layout="5001")
    (d / "COMPLETE.json").unlink()
    EV.cell("smoke", "A", "G0", str(tmp_path), layout="5001")                                    # the only layout was interrupted earlier: nothing is simulated
    rows = [json.loads(x) for x in (d / "rows.jsonl").read_text().splitlines()]
    assert len(rows) == 1 and rows[0]["seed"] == 5001 and rows[0]["category"] == "infrastructure or perception fault" and "not repeated" in rows[0]["end"]
