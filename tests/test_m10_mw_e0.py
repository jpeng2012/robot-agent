"""SCALE001-M10 external skill reuse, stage E0 (open_microwave baseline feasibility): CPU tests (turn 99). No simulator, no GPU,
no model request. The door label and gates run in the project interpreter; the execution path (the real driver configuration,
launch adapter and shared classifier, with only Popen, the generator, the clock and docker removal substituted) runs through
tests/m10_mw_e0_drive.py with the policy interpreter, as tests/test_m10_ts3.py does."""
import json
import math
import random
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
import m10_mw_e0 as E  # noqa: E402
import m10_mw_e0_fixtures as MF  # noqa: E402
import m10_ts3_outcome as OC  # noqa: E402
import m10_ts_s1 as TS  # noqa: E402

PY = ROOT.parent / "external/scale001/policy-venv/bin/python"
THR = 0.6 * math.pi / 2
VARIANTS = ("7167", "7310")


def rows(hdr, angles, contacts=None):
    return [MF.row(k, None, a, hdr, (contacts or {}).get(k, ())) for k, a in enumerate(angles)]


# ------------------------------------------------------------------ the asset facts the label rests on
def test_variant_facts_name_one_revolute_door_joint_with_the_same_limits_in_both_variants():
    d = json.loads(E.VARIANTS.read_text())
    assert d["door_joint"] == E.DOOR_JOINT and sorted(d["variants"]) == sorted(VARIANTS)
    for v in d["variants"].values():
        door = [j for j in v["joints"] if j["name"] == E.DOOR_JOINT]
        assert len(door) == 1 and door[0]["type"] == "revolute" and door[0]["semantics"] == "hinge door"
        assert door[0]["limit_rad"] == [0.0, math.pi / 2] and len(v["urdf_sha256"]) == 64
        assert v["active_joints"] == sum(j["type"] != "fixed" for j in v["joints"])
    assert {v["active_joints"] for v in d["variants"].values()} == {1, 3}          # the variants are told apart by joint count


# ------------------------------------------------------------------ joint selection by name
@pytest.mark.parametrize("variant", VARIANTS)
def test_the_door_is_selected_by_name_in_both_variants_and_survives_the_real_record_encoding(variant):
    hdr = MF.header(variant, 15000)
    line = (json.dumps(hdr) + "\n").encode()                                        # unbounded knob limits are written as Infinity
    parsed, problem = OC.parse_jsonl(line)
    assert problem is None
    d, why = E.door(parsed[0])
    assert why is None and d["articulation"] == MF.NAME and d["index"] == 0 and d["official_index_is_door"] is True
    assert (d["lower"], d["upper"]) == (0.0, math.pi / 2) and d["threshold"] == pytest.approx(0.9424778, abs=1e-7)
    assert d["dof"] == {"7167": 3, "7310": 1}[variant] and E.variant(d) == variant and "link_0" in d["links"]


def test_selection_does_not_depend_on_joint_order():
    hdr = MF.header("7167", order=["joint_1", "joint_2", "joint_0"])
    d, why = E.door(hdr)
    assert why is None and d["index"] == 2 and d["official_index_is_door"] is False
    r = MF.row(5, None, 0.77, hdr)
    assert r["articulations"][MF.NAME]["qpos"][0] != 0.77 and E.door_angle(r, d) == 0.77   # index 0 holds a knob here


def _two(h):
    h["articulations"].append({**h["articulations"][0], "name": "other"})


def _drop(h):
    a = h["articulations"][0]
    i = a["joints"].index("joint_0")
    a["joints"].pop(i), a["limits"].pop(i)


BAD_HEADERS = {
    "no articulation list": lambda h: h.pop("articulations"),
    "articulations not a list": lambda h: h.update(articulations={"x": 1}),
    "an articulation without joints": lambda h: h["articulations"][0].pop("joints"),
    "no joint named joint_0": _drop,
    "empty scene": lambda h: h.update(articulations=[]),
    "two articulations with joint_0": _two,
    "the name repeated in one articulation": lambda h: (h["articulations"][0]["joints"].append("joint_0"), h["articulations"][0]["limits"].append([0.0, 1.5707963])),
    "limits missing": lambda h: h["articulations"][0].pop("limits"),
    "limits shorter than joints": lambda h: h["articulations"][0].update(limits=h["articulations"][0]["limits"][:-1] if len(h["articulations"][0]["limits"]) > 1 else []),
    "door unbounded": lambda h: h["articulations"][0]["limits"].__setitem__(0, [-MF.INF, MF.INF]),
    "door limit not a pair": lambda h: h["articulations"][0]["limits"].__setitem__(0, [0.0]),
    "door limit a string": lambda h: h["articulations"][0]["limits"].__setitem__(0, [0.0, "1.5707963"]),
    "door limit a Boolean": lambda h: h["articulations"][0]["limits"].__setitem__(0, [False, True]),
    "the switch's limits": lambda h: h["articulations"][0]["limits"].__setitem__(0, [0.0, 0.122173]),
    "lower limit not zero": lambda h: h["articulations"][0]["limits"].__setitem__(0, [0.3, math.pi / 2]),
    "articulation without a name": lambda h: h["articulations"][0].update(name=""),
}


@pytest.mark.parametrize("case", sorted(BAD_HEADERS))
@pytest.mark.parametrize("variant", VARIANTS)
def test_a_missing_or_ambiguous_door_joint_gives_no_label(case, variant):
    hdr = MF.header(variant)
    BAD_HEADERS[case](hdr)
    d, why = E.door(hdr)
    assert d is None and isinstance(why, str) and why
    out = E.label(hdr, rows(MF.header(variant), [0.0, THR + 0.1]), True)
    assert out["label_ok"] is False and "agrees_with_official" not in out and "class" not in out
    g = E.gates(20, [{"status": "official_success", **out, "observations_missing": None}] * 5 + [{"status": "official_failure", **out, "observations_missing": None}] * 15)
    assert g["G2_reliable_labels"] is False and g["go"] is False


def test_a_header_that_is_not_an_object_never_raises():
    for h in (None, [], "x", 3, {"articulations": [None]}, {"articulations": [{"joints": "joint_0"}]}):
        assert E.door(h)[0] is None


# ------------------------------------------------------------------ threshold boundaries and the official criterion
def test_threshold_boundaries():
    assert E.SUCCESS_FRACTION == 0.6 and THR == pytest.approx(0.94247780, abs=1e-8)
    assert E.open_state(THR + 2e-6, THR) is True and E.open_state(THR - 2e-6, THR) is False
    for q in (THR, THR + 5e-7, THR - 5e-7, round(THR, 6)):                       # inside the recorder's rounding: undecidable, never guessed
        assert E.open_state(q, THR) is None
    assert E.open_state(None, THR) is None and E.open_state(math.pi / 2, THR) is True and E.open_state(0.0, THR) is False


@pytest.mark.parametrize("variant", VARIANTS)
def test_the_label_equals_the_official_formula_on_the_recorded_values(variant):
    """Official check (envs/open_microwave.py): qpos[0] >= limits[0][1] * 0.6. On values as the recorder writes them (6 decimals)
    the label by name gives the same answer wherever the value is decidable; the door is joint 0 in both variants' URDF order."""
    hdr = MF.header(variant)
    d, _ = E.door(hdr)
    rng = random.Random(7)
    qs = [round(rng.uniform(0, math.pi / 2), 6) for _ in range(4000)] + [round(THR + k * 1e-6, 6) for k in range(-40, 41)]
    undecided = 0
    for q in qs:
        r = MF.row(1, None, q, hdr)
        official = r["articulations"][MF.NAME]["qpos"][0] >= hdr["articulations"][0]["limits"][0][1] * 0.6
        mine = E.open_state(E.door_angle(r, d), d["threshold"])
        undecided += mine is None
        assert mine is None or mine == official
    assert 0 < undecided <= 3


CASES = {
    # name: (angles per row, official success, agrees, class)
    "success: open first and only at the last row": ([0.0, 0.5, THR - 0.01, THR + 0.01], True, True, "success"),
    "failure: never open": ([0.0, 0.3, 0.6, 0.2], False, True, "partial_opening"),
    "official success but the door never opened": ([0.0, 0.3, 0.6], True, False, "success"),
    "official failure but the door was open": ([0.0, THR + 0.05, 0.2], False, False, "partial_opening"),
    "official success but open before the last row": ([0.0, THR + 0.05, THR + 0.06], True, False, "success"),
    "failure with a row at the rounding boundary": ([0.0, round(THR, 6), 0.1], False, True, "partial_opening"),
    "success whose last row is at the rounding boundary": ([0.0, 0.5, round(THR, 6)], True, None, "success"),
}


@pytest.mark.parametrize("case", sorted(CASES))
@pytest.mark.parametrize("variant", VARIANTS)
def test_agreement_with_the_official_outcome(case, variant):
    angles, official, agrees, cls = CASES[case]
    hdr = MF.header(variant)
    out = E.label(hdr, rows(hdr, angles, {1: (("fl_link7", "link_0"),)}), official)
    assert out["label_ok"] is True and out["agrees_with_official"] is agrees and out["class"] == cls
    assert out["angle_max"] == round(max(angles), 6) and out["angle_reset"] == 0.0


def test_a_row_without_a_finite_door_angle_gives_no_label():
    hdr = MF.header("7310")
    for bad in (float("nan"), None, "0.3", True):
        rs = rows(hdr, [0.0, 0.1])
        rs[1]["articulations"][MF.NAME]["qpos"][0] = bad
        assert E.label(hdr, rs, False)["label_ok"] is False
    rs = rows(hdr, [0.0, 0.1])
    del rs[1]["articulations"][MF.NAME]
    assert E.label(hdr, rs, False)["label_ok"] is False and E.label(hdr, [], False)["label_ok"] is False


# ------------------------------------------------------------------ diagnostics (never a gate)
def test_failure_classes_are_no_contact_contact_without_movement_and_partial_opening():
    hdr = MF.header("7167")
    touch = {2: (("fl_link7", "link_0"),)}
    assert E.label(hdr, rows(hdr, [0.0, 0.0, 0.0]), False)["class"] == "no_contact"
    assert E.label(hdr, rows(hdr, [0.0, 0.0, 0.0], {2: (("fl_link7", "table"),)}), False)["class"] == "no_contact"          # the table is not the microwave
    assert E.label(hdr, rows(hdr, [0.0, 0.0, 0.0], {2: (("link_0", "table"),)}), False)["class"] == "no_contact"            # nor is microwave-table contact
    assert E.label(hdr, rows(hdr, [0.0, 0.0, 0.0], {2: (("link_0", "link_3"),)}), False)["class"] == "no_contact"           # nor the microwave touching itself
    assert E.label(hdr, rows(hdr, [0.0, 0.004, 0.009], touch), False)["class"] == "contact_without_door_movement"
    out = E.label(hdr, rows(hdr, [0.0, 0.004, 0.2], touch), False)
    assert out["class"] == "partial_opening" and out["first_contact_row"] == 2 and out["first_move_row"] == 2 and out["contact_rows"] == 1
    assert E.MOVE_RAD == 0.01 and E.label(hdr, rows(hdr, [0.0, 0.0, 0.01], touch), False)["class"] == "partial_opening"


def _ep(status, cls=None, agrees=True, obs=None, ok=True):
    return {"status": status, "label_ok": ok, "agrees_with_official": agrees, "class": cls, "observations_missing": obs}


def test_no_contact_failures_never_reject_the_task():
    eps = [_ep("official_success", "success")] * 4 + [_ep("official_failure", "no_contact")] * 16
    g = E.gates(20, eps)
    assert g["go"] is True and g["G4_diagnostic_failure_classes"] == {"success": 4, "no_contact": 16} and "G4" not in "".join(k for k, v in g.items() if type(v) is bool)


def test_gates_count_official_outcomes_and_keep_missing_episodes_apart():
    ok = [_ep("official_success", "success")] * 6 + [_ep("official_failure", "partial_opening")] * 12
    g = E.gates(20, ok + [_ep("interrupted"), _ep("unstarted")])
    assert g["go"] is True and g["official"] == 18 and g["official_failures"] == 12 and g["missing_not_failures"]["interrupted"] == 1 and g["missing_not_failures"]["unstarted"] == 1
    assert E.gates(20, ok[:17] + [_ep("unstarted")] * 3)["G1_evaluator_compatibility"] is False                       # 17 official outcomes
    assert E.gates(17, ok)["G1_evaluator_compatibility"] is False                                                     # 17 instructions
    assert E.gates(20, ok + [_ep("ambiguous")])["G1_evaluator_compatibility"] is False                                # an ambiguous episode needs review
    g = E.gates(18, ok[:18] + [_ep("no_instruction")] * 2)
    assert g["G1_evaluator_compatibility"] is True and g["missing_not_failures"]["no_instruction"] == 2
    assert E.gates(20, [_ep("official_success", "success")] * 17 + [_ep("official_failure", "no_contact")] * 3)["G3_acquisition_opportunity"] is False
    assert E.gates(20, [_ep("official_success", "success")] * 1 + [_ep("official_failure", "no_contact")] * 19)["G3_acquisition_opportunity"] is False
    assert E.gates(20, ok[:17] + [_ep("official_failure", "partial_opening", agrees=False)])["G2_reliable_labels"] is False
    assert E.gates(20, ok[:17] + [_ep("official_success", "success", agrees=None)])["G2_reliable_labels"] is True      # undecidable is reported, not a disagreement
    assert E.gates(20, ok[:17] + [_ep("official_failure", "no_contact", obs="no camera frames were written")])["G5_observations"] is False
    assert E.gates(0, [])["go"] is False


# ------------------------------------------------------------------ the conditional engineering retry
def test_retry_conditions():
    eng = {"state": "engineering", "official": 0, "statuses": ["interrupted"] + ["unstarted"] * 19, "why": "infrastructure failure"}
    assert E.retry_refusal(eng, {"retry": None}) is None
    assert E.retry_refusal({**eng, "statuses": ["unstarted"] * 20}, {"retry": None}) is None
    assert "used" in E.retry_refusal(eng, {"retry": {"failed": "mw_e0"}})
    assert "never rerun" in E.retry_refusal({**eng, "official": 1, "statuses": ["official_failure", "interrupted"]}, {"retry": None})
    assert E.retry_refusal({**eng, "state": "stop"}, {"retry": None}) == "no verified infrastructure failure"            # cleanup failure, ambiguity, timeout, guard
    assert E.retry_refusal({**eng, "state": "complete"}, {"retry": None}) == "no verified infrastructure failure"
    assert "terminal outcome" in E.retry_refusal({**eng, "statuses": ["ambiguous"]}, {"retry": None})
    assert "terminal outcome" in E.retry_refusal({**eng, "statuses": ["official_failure"]}, {"retry": None})
    assert E.caps()["engineering_retries_max"] == 1 and E.caps()["generator_retries"] == 0 and E.caps()["official_outcome_reruns"] == 0


# ------------------------------------------------------------------ protocol constants, guards, run once
def test_plans_are_plain_pi05_episodes_on_the_frozen_seeds():
    p = E.plans(E.SEEDS)
    assert [x["env_seed"] for x in p] == list(range(15000, 15020)) and all(sorted(x) == ["arm", "env_seed", "policy_seed", "rollout"] for x in p)
    assert all(x["arm"] == "A" and x["policy_seed"] == 0 for x in p) and E.RESERVED == (15100, 15139)
    assert not set(E.SEEDS) & set(range(E.RESERVED[0], E.RESERVED[1] + 1)) and E.EPISODE_STEPS == 1200 and E.TASK == "open_microwave"
    assert not set(E.SEEDS) & (set(TS.SEEDS) | set(range(TS.RESERVED[0], TS.RESERVED[1] + 1)))


def test_guard_enforces_the_aggregate_allowance():
    ok = dict(used_s=0.0, need_s=1860.0, wall_s=0.0, footprint_gb=43.9, free_gb=25.0, storage_gb=0.0, need_gb=0.2, busy=None, libs_ok=True)
    assert E.guard(**ok) is None and (E.GPU_CAP_S, E.WALL_CAP_S, E.STORAGE_CAP_GB) == (5760.0, 7200.0, 0.25)
    assert "GPU limit" in E.guard(**{**ok, "used_s": 3901.0}) and E.guard(**{**ok, "used_s": 3900.0}) is None
    assert "wall limit" in E.guard(**{**ok, "wall_s": 5341.0})
    assert "storage limit" in E.guard(**{**ok, "storage_gb": 0.06}) and "disk guard" in E.guard(**{**ok, "footprint_gb": 44.6})
    assert "disk guard" in E.guard(**{**ok, "free_gb": 20.4}) and "libraries" in E.guard(**{**ok, "libs_ok": False})
    assert E.guard(**{**ok, "busy": "simulator busy"}) == "simulator busy"
    assert E.caps()["retry_needs_s"] == 300 + 150 * 20


def test_no_authorization_exists_and_none_is_written_by_the_checks(tmp_path, monkeypatch):
    assert not E.AUTH.exists() and E.refusal() == "no E0 authorization from the user"
    for k, v in (("AUTH", "a.json"), ("CLAIM", "e0.claim"), ("RUN_RECORD", "run_e0.json"), ("WORK", "w")):
        monkeypatch.setattr(E, k, tmp_path / v)
    with pytest.raises(SystemExit):
        E.run()
    assert not list(tmp_path.iterdir())


def test_refusal_binds_the_manifest_and_e0_runs_once(tmp_path, monkeypatch):
    m = {"stage": E.STAGE, "x": 1}
    monkeypatch.setattr(E, "manifest", lambda: m)
    monkeypatch.setattr(E, "AUTH", tmp_path / "auth.json")
    for k, v in (("CLAIM", "w/e0.claim"), ("RUN_RECORD", "w/run_e0.json"), ("INSTR", "d/instr.json"), ("RUNS", "runs")):
        monkeypatch.setattr(E, k, tmp_path / v)
    for d in ("w", "d", "runs"):
        (tmp_path / d).mkdir()
    E.AUTH.write_text(json.dumps({"authorized": True, "authorized_by": "someone", "manifest": m}))
    assert E.refusal() == "no E0 authorization from the user"
    E.AUTH.write_text(json.dumps({"authorized": True, "authorized_by": "user (written, turn N)", "manifest": {**m, "x": 2}}))
    assert E.refusal() == "the authorization is for different files or limits"
    E.AUTH.write_text(json.dumps({"authorized": True, "authorized_by": "user (written, turn N)", "manifest": m}))
    assert E.refusal() is None
    once = "E0 has already run; it runs once"
    made = {"claim": E.CLAIM, "run record": E.RUN_RECORD, "instruction file": E.INSTR}
    for name, p in made.items():
        p.write_text("{}")
        assert E.traces() == [name] and E.refusal() == once
        p.unlink()
    for name, d in (("generator folder", f"rcv1_instructions_{E.INSTR_TAG}"), ("baseline folder", E.LABEL), ("retry folder", E.RETRY_LABEL)):
        (E.RUNS / d).mkdir()
        assert E.traces() == [name] and E.refusal() == once
        (E.RUNS / d).rmdir()
    assert E.refusal() is None
    monkeypatch.setattr(E, "LAUNCHER_SHA256", "0" * 64)
    assert E.refusal() == "the frozen launcher differs from its hash"


def test_manifest_binds_the_protocol_the_frozen_launcher_and_every_reused_module():
    m = E.manifest()
    f = m["files_sha256"]
    assert f["docs/scale001/m10/turn_switch/s3/run_ts3r3.sh"] == E.LAUNCHER_SHA256 == E.sha(E.LAUNCHER)
    assert "missing" not in f.values() and "missing" not in m["modules_sha256"].values()
    assert {"docs/scale001/m10/external_skills/e0/E0_PROTOCOL.md", "docs/scale001/m10/external_skills/e0/microwave_variants.json"} <= set(f)
    assert {"m10_mw_e0.py", "m10_ts3_launch.py", "m10_ts3_outcome.py", "scale001_m4_simguard.py", "scale001_m1b_instructions.py"} <= set(m["modules_sha256"])
    assert m["seeds"] == E.SEEDS and m["reserved_never_used"] == [15100, 15139] and m["caps"]["gpu_h_aggregate"] == 1.6 and m["caps"]["wall_h_aggregate"] == 2.0
    assert m["caps"]["extra_storage_gb"] == 0.25 and m["caps"]["api_usd"] == 0 and m["caps"]["model_requests"] == 0 and m["caps"]["baseline_launches"] == 1
    assert m["door_label"]["selected_by"] == "name" and m["gates"]["G4"].startswith("diagnostic only")
    assert E.manifest() == m                                                        # deterministic
    frozen = ROOT / "docs/scale001/m10/external_skills/e0/manifest_e0.json"
    assert json.loads(frozen.read_text()) == m                                      # the committed manifest is the live one


def test_the_frozen_launcher_runs_the_unchanged_client_chain_which_ignores_plain_plans():
    text = E.LAUNCHER.read_text()
    assert "m10_ts3_client.py" in text and "EC=$?" in text and "docker_rm_exit" in text
    for p in E.plans(E.SEEDS)[:2]:                                                  # plain plans: no calling rule and no "ts" entry
        assert p.get("calling") is None and p.get("ts") is None
    t2, t1 = (ROOT / "m10_ts2_client.py").read_text(), (ROOT / "m10_ts_client.py").read_text()
    assert 'return p if plan.get("calling") == CR.RULE and p.get("stage") in STAGES else None' in t2    # S2/S3 behaviour needs both
    assert 'return (REC._st.get("plan") or {}).get("ts")' in t1 and "if p and p.get(\"stage\") == \"S1\"" in t1   # S1 logging needs a "ts" entry


def test_the_task_name_is_swapped_only_inside_the_block_and_restored_after_an_error():
    assert TS.TASK == "turn_switch"
    with E.task_records():
        assert TS.priv_file("r", 15000, 0).name == "priv_open_microwave_seed15000_ep00.jsonl"
    assert TS.TASK == "turn_switch"
    with pytest.raises(RuntimeError):
        with E.task_records():
            raise RuntimeError
    assert TS.TASK == "turn_switch" and TS.priv_file("r", 14000, 0).name == "priv_turn_switch_seed14000_ep00.jsonl"


def test_the_module_never_touches_agent_files_or_the_scripted_expert():
    src = (ROOT / "m10_mw_e0.py").read_text()
    for word in ("play_once", "/evidence", "agent_instructions", "check_program", "save_program", "ANTHROPIC"):
        assert word not in src
    assert not [s for s in range(E.RESERVED[0], E.RESERVED[1] + 1) if f"{s}" in src and s not in E.RESERVED]


# ------------------------------------------------------------------ the classifier and finish() on a recorded launch
def _launch(tmp_path, monkeypatch, ends, **kw):
    ins = {s: "Use the left arm to open the microwave." for s in E.SEEDS}
    monkeypatch.setattr(E, "instructions", lambda: ins)
    plan = E.plans(E.SEEDS)
    with E.task_records():
        MF.launch(tmp_path / E.LABEL, plan, ins, ends, **kw)
        snap = OC.Snapshot(tmp_path / E.LABEL)
        c = OC.classify(snap, plan, ins, {"rc": 0 if all(e in ("success", "failure") for e in ends) else 1, "cleanup": {"container_removed": True, "clients_left": []}})
    return plan, ins, snap, c


def test_the_shared_classifier_reads_an_open_microwave_launch(tmp_path, monkeypatch):
    ends = (["success", "failure", "failure"] * 7)[:20]
    plan, ins, snap, c = _launch(tmp_path, monkeypatch, ends)
    assert c["state"] == "complete" and c["official"] == 20
    assert c["statuses"] == [{"success": "official_success", "failure": "official_failure"}[e] for e in ends]
    assert OC.classify(tmp_path / E.LABEL, plan, ins, {"rc": 0, "cleanup": {"container_removed": True, "clients_left": []}})["state"] == "stop"   # without the task name: fails closed


def test_an_interrupted_first_episode_is_an_engineering_failure_with_zero_official_outcomes(tmp_path, monkeypatch):
    plan, ins, snap, c = _launch(tmp_path, monkeypatch, ["interrupted"] + [None] * 19)
    assert c["state"] == "engineering" and c["official"] == 0 and E.retry_refusal(c, {"retry": None}) is None
    r = E.retry_refusal({**c, "official": 2}, {"retry": None})
    assert "never rerun" in r


def test_cleanup_failure_ambiguity_and_watchdog_timeouts_are_never_retried(tmp_path, monkeypatch):
    plan, ins, snap, _ = _launch(tmp_path, monkeypatch, ["interrupted"] + [None] * 19)
    with E.task_records():
        for result in ({"rc": 1, "cleanup": {"container_removed": False, "clients_left": []}}, {"rc": 1, "cleanup": {"container_removed": True, "clients_left": [1]}},
                       {"rc": "timeout", "cleanup": {"container_removed": True, "clients_left": []}}, {"rc": 137, "cleanup": {"container_removed": True, "clients_left": []}}):
            c = OC.classify(snap, plan, ins, result)
            assert c["state"] == "stop" and E.retry_refusal(c, {"retry": None}) == "no verified infrastructure failure"


# ------------------------------------------------------------------ execution path (policy interpreter)
def drive(tmp_path, case):
    if not PY.exists():
        pytest.skip("policy interpreter not available")
    env = {**{k: v for k, v in __import__("os").environ.items() if not k.startswith("ANTHROPIC")}, "CUDA_VISIBLE_DEVICES": ""}
    p = subprocess.run([str(PY), "-B", str(ROOT / "tests/m10_mw_e0_drive.py"), str(tmp_path), case], capture_output=True, text=True, timeout=600, cwd=str(ROOT), env=env)
    assert p.returncode == 0, p.stderr[-3000:]
    return json.loads(p.stdout.strip().splitlines()[-1])


def _effective_ok(r, tmp_path):
    for s in r["seen"]:
        assert s["task"] == s["cfg_task"] == "open_microwave" and s["episode_steps"] == 1200 and s["cap_s"] == s["driver_cap_s"] == 5760.0
        assert s["ledger"] == s["driver_ledger"] == str(tmp_path / "w/gpu_ledger_e0.jsonl") and s["instructions"] == str(tmp_path / "docs/instructions_mw_e0.json")
        assert s["launcher"].endswith("turn_switch/s3/run_ts3r3.sh") and s["gpu_libraries"] == [E.NEW_NVL] and s["program"] == str(E.ABSTAIN)
    for s in [x for x in r["seen"] if x["kind"] == "launch"]:
        assert s["argv_task"] == "open_microwave" and s["argv_first_seed"] == "15000" and s["argv_n"] == "20" and s["claimed_before_popen"] is True
        assert s["MANIFEST"] == s["instructions"] and s["plan_keys"] == ["arm", "env_seed", "policy_seed", "rollout"] and s["seeds"] == E.SEEDS
        assert s["no_anthropic_env"] is True and s["cfg_episode_steps"] == 1200 and s["deadline_minus_t0"] == s["timeout_s"] - 300
        assert s["used_s_before"] + s["timeout_s"] + 360 <= 5760.0                  # the watchdog leaves the teardown reserve inside the cap
    assert r["s1_ledger_untouched"] is True and r["ts_task_restored"] is True
    assert set(r["written"]) <= {"docs/e0_result.json", "docs/instructions_mw_e0.json", "w/e0.claim", "w/gpu_ledger_e0.jsonl", "w/run_e0.json"}
    assert r["second_run"] == "E0 has already run; it runs once; nothing was run" and r["claim"] is True
    labels = [x[0] for x in r["ledger"]]
    assert len(set(labels)) == len(labels) and round(sum(x[1] for x in r["ledger"]), 1) == r["resources"]["gpu_used_s"] == r["run_record"]["gpu_used_s"] <= 5760.0
    assert [x[0] for x in r["ledger"][1:]] == [s["step"] for s in r["run_record"]["steps"] if s["phase"] in ("ended", "classified")]
    assert [x[1] for x in r["ledger"][1:]] == [s["wall_s"] for s in r["run_record"]["steps"] if s["phase"] in ("ended", "classified")]


def test_e0_runs_one_generator_and_one_launch_with_its_own_configuration(tmp_path):
    r = drive(tmp_path, "ok")
    _effective_ok(r, tmp_path)
    assert r["log"]["end"] == "complete" and r["log"]["execution_complete"] is True and r["log"]["retry"] is None and r["record_problem"] is None
    assert [s["kind"] for s in r["seen"]] == ["instructions", "launch"] and [x[0] for x in r["ledger"]] == ["rcv1_instructions_mw_e0", "mw_e0"]
    assert r["removed"] == ["scale001-m4r1-mw_e0"]
    g = r["gates"]
    assert g["go"] is True and (g["official"], g["official_successes"], g["official_failures"]) == (20, 7, 13)
    assert g["G4_diagnostic_failure_classes"] == {"success": 7, "contact_without_door_movement": 7, "partial_opening": 6}
    assert {e["variant"] for e in r["episodes"]} == {"7167", "7310"} and all(e["agrees_with_official"] is True and e["door"]["index"] == 0 for e in r["episodes"])
    assert all(s["phase"] == "classified" and len(s["evidence"]) > 40 for s in r["run_record"]["steps"])


def test_a_failed_generator_stops_e0_and_is_never_retried(tmp_path):
    r = drive(tmp_path, "genfail")
    assert r["log"]["end"] == "stopped: the instruction generator failed (never retried automatically)" and r["log"]["instructions"]["phase"] == "failed"
    assert [s["kind"] for s in r["seen"]] == ["instructions"] and r["log"]["steps"] == [] and r["log"]["retry"] is None and r["gates"] is None
    assert r["log"]["execution_complete"] is False and [x[0] for x in r["ledger"]] == ["rcv1_instructions_mw_e0"] and r["second_run"].startswith("E0 has already run")


def test_one_engineering_retry_after_zero_official_outcomes(tmp_path):
    r = drive(tmp_path, "fail0")
    _effective_ok(r, tmp_path)
    assert r["log"]["end"] == "complete" and r["log"]["execution_complete"] is True and r["record_problem"] is None
    assert r["log"]["retry"]["failed"] == "mw_e0" and r["log"]["retry"]["retry"] == "mw_e0_x" and r["log"]["retry"]["seeds"] == E.SEEDS
    st = r["run_record"]["steps"]
    assert [(s["step"], s["recovery_of"], s["classification"]["state"], s["classification"]["official"]) for s in st] == [("mw_e0", None, "engineering", 0), ("mw_e0_x", "mw_e0", "complete", 20)]
    assert [s["kind"] for s in r["seen"]] == ["instructions", "launch", "launch"] and r["removed"] == ["scale001-m4r1-mw_e0", "scale001-m4r1-mw_e0_x"]
    assert r["gates"]["official"] == 20 and r["gates"]["go"] is True               # only the retry's records are E0's evidence


def test_an_official_outcome_is_never_rerun(tmp_path):
    r = drive(tmp_path, "fail3")
    assert "no retry: 3 official outcomes exist; an official outcome is never rerun" in r["log"]["end"] and r["log"]["retry"] is None
    assert [s["kind"] for s in r["seen"]] == ["instructions", "launch"] and r["log"]["execution_complete"] is False
    g = r["gates"]
    assert g["go"] is False and g["G1_evaluator_compatibility"] is False and g["official"] == 3
    assert g["missing_not_failures"]["interrupted"] == 1 and g["missing_not_failures"]["unstarted"] == 16 and g["official_failures"] == 2   # missing episodes are not failures


def test_a_second_engineering_failure_ends_e0(tmp_path):
    r = drive(tmp_path, "retryfail")
    assert r["log"]["end"].startswith("stopped after mw_e0_x: infrastructure failure") and r["log"]["end"].endswith("(no further retry)")
    assert [s["kind"] for s in r["seen"]] == ["instructions", "launch", "launch"] and r["log"]["execution_complete"] is False and r["gates"]["official"] == 0


def test_no_retry_without_enough_of_the_aggregate_allowance(tmp_path):
    r = drive(tmp_path, "slow")
    assert r["log"]["end"] == "stopped before mw_e0_x: GPU limit: 4350 s used + 3660 s needed > 5760 s"
    assert [s["kind"] for s in r["seen"]] == ["instructions", "launch"] and [s["step"] for s in r["run_record"]["steps"]] == ["mw_e0"]
    assert r["record_problem"] is None and r["resources"]["gpu_used_s"] == 4350.0


def test_episodes_refused_by_the_deadline_guard_are_missing_not_failed(tmp_path):
    r = drive(tmp_path, "deadline")
    assert r["log"]["end"].startswith("stopped after mw_e0: the recorder's guard refused an episode") and r["log"]["retry"] is None
    g = r["gates"]
    assert g["official"] == 18 and g["missing_not_failures"]["unstarted"] == 2 and g["G1_evaluator_compatibility"] is True and r["log"]["execution_complete"] is False


# ------------------------------------------------------------------ the real recorder chain on one plain episode (policy interpreter)
def record_drive(tmp_path, case):
    if not PY.exists():
        pytest.skip("policy interpreter not available")
    env = {**{k: v for k, v in __import__("os").environ.items() if not k.startswith("ANTHROPIC")}, "CUDA_VISIBLE_DEVICES": ""}
    p = subprocess.run([str(PY), "-B", str(ROOT / "tests/m10_mw_e0_record_drive.py"), str(tmp_path), case], capture_output=True, text=True, timeout=600, cwd=str(ROOT), env=env)
    assert p.returncode == 0, p.stderr[-3000:]
    return json.loads(p.stdout.strip().splitlines()[-1])


def test_the_real_recorder_chain_records_a_plain_open_microwave_episode_and_the_label_agrees(tmp_path):
    r = record_drive(tmp_path, "success")
    assert r["state"] == "complete" and r["statuses"] == ["official_success"] and r["retry_refusal"] == "no verified infrastructure failure"
    s = r["summary"][0]
    assert (s["seed"], s["steps"], s["closed_by"], s["success_signal_seen"]) == (15000, 30, "terminated", True) and s["calls"] == []
    assert s["plan_keys"] == ["arm", "env_seed", "evaluator_seed_replaced", "policy_seed", "rollout"]
    assert r["sources"] == ["policy"] and r["calling_rows"] == 0 and not r["ts_log"]            # pi0.5 alone: no call, no schedule entry
    assert r["label"] == {"label_ok": True, "agrees_with_official": True, "first_open_row": 30, "class": "success"}
    assert r["variant"] == "7167" and r["door"]["dof"] == 3 and r["door"]["upper"] == math.pi / 2


def test_a_lost_reply_in_the_first_episode_is_the_one_case_that_may_be_retried(tmp_path):
    r = record_drive(tmp_path, "failure_lost_reply")
    assert r["state"] == "engineering" and r["official"] == 0 and r["statuses"] == ["interrupted"] and r["retry_refusal"] is None
    assert r["summary"][0]["closed_by"] == "evaluator exit" and r["label"] is None
