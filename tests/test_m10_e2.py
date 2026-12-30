"""M10 turn 77, E2: transition rule, target selection, interpolation limits, decisions, monitoring and termination, comparability,
equal budgets, resource enforcement, pinned replay inputs, and the client over the frozen recorder (no simulator, no model)."""
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import m10_e2 as E2  # noqa: E402

PY = ROOT.parent / "external/scale001/policy-venv/bin/python"
needs_policy = pytest.mark.skipif(not PY.exists(), reason="policy environment not present")
needs_inputs = pytest.mark.skipif(not all((E2.INPUTS / f"{s['id']}_replay.jsonl").exists() for s in E2.SITUATIONS), reason="E2 inputs not built")
BOX = [[-1.0, 1.0]] * 12
SUP = {"Lopen_Ropen": BOX}


def q0(**kw):
    q = [0.0] * 6 + [1.0] + [0.0] * 6 + [1.0]
    for k, v in kw.items():
        q[int(k[1:])] = v
    return q


def policy(code, *args, timeout=600):
    p = subprocess.run([str(PY), "-B", "-c", code, str(ROOT), *map(str, args)], capture_output=True, text=True, timeout=timeout, cwd=str(ROOT),
                       env={**{k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC")}, "CUDA_VISIBLE_DEVICES": ""})
    assert p.returncode == 0, p.stderr[-3000:]
    return json.loads(p.stdout.strip().splitlines()[-1])


# ------------------------------------------------------------------ target selection and interpolation
def test_only_incompatible_joints_move_to_inward_bound():
    q = q0(j5=-2.64, j12=1.5, j1=0.3)
    p = E2.transition_plan(q, SUP)
    assert p["moved"] == [5, 12]
    assert p["target"][5] == pytest.approx(-1.0 + E2.INWARD_RAD) and p["target"][12] == pytest.approx(1.0 - E2.INWARD_RAD)
    for row in p["rows"]:
        assert all(row[i] == q[i] for i in range(14) if i not in (5, 12))       # other joints and both grippers held
    seq = [q] + p["rows"]
    assert max(abs(b[j] - a[j]) for a, b in zip(seq, seq[1:]) for j in E2.ARM) <= E2.STEP_RAD + 1e-12
    n = math.ceil((2.64 - 0.95) / E2.STEP_RAD)
    assert len(p["rows"]) == n + E2.HOLD_STEPS and p["rows"][n - 1] == p["target"] and all(r == p["target"] for r in p["rows"][n:])


def test_no_transition_when_compatible_or_undetermined():
    assert E2.transition_plan(q0(j5=0.9), SUP)["rows"] == []
    closed = q0(j5=-2.0)
    closed[6] = 0.2
    p = E2.transition_plan(closed, SUP)
    assert p["undetermined"] and p["rows"] == [] and p["phase"] == "Lclosed_Ropen"


def test_program_matches_generated_source_and_behaves_like_the_rule():
    for t in E2.ORDER:
        src = E2.program_path(t).read_text()
        assert src == E2.program_source(t)
        ns = {}
        exec(compile(src, str(E2.program_path(t)), "exec"), ns)
        sup = E2.support(t)
        q = list(E2.ref(next(s["id"] for s in E2.SITUATIONS if s["task"] == t))["state_at_T"])

        class Arr(list):
            def tolist(self):
                return list(self)
        cap = ns["RecoveryCapability"]()
        cap.reset("x", {})
        got = []
        while True:
            d = cap.step({"joint_cmd": Arr(q)}, 1200)
            if d["status"] != "continue":
                assert d["status"] == "completed" and d["actions"] is None
                break
            assert len(d["actions"]) <= E2.MAX_CHUNK
            got += d["actions"]
        assert got == E2.transition_plan(q, sup)["rows"]


# ------------------------------------------------------------------ decisions, monitoring, comparability (handover rows; pure Python)
HDR = {"task_entities": {"box": ["PhysxRigidDynamicComponent"]}}


def row(step, upright=True, fingers=0.04, x=0.0, contacts=()):
    q = [1.0, 0.0, 0.0, 0.0] if upright else [math.cos(math.pi / 4), math.sin(math.pi / 4), 0.0, 0.0]
    return {"step": step, "objects": {"box": [x, 0.0, 0.85] + q}, "contacts": [list(c) for c in contacts],
            "gripper_fingers_measured": {"left": [{"joint": "fl_joint7", "qpos": fingers}], "right": [{"joint": "fr_joint7", "qpos": 0.04}]}}


def test_decide_at_T():
    q = q0(j5=-2.64)
    rows = {10: row(10)}
    assert E2.decide_at_T(E2.HO, "A", rows, HDR, q, SUP)["action"] == "direct"
    d = E2.decide_at_T(E2.HO, "B", rows, HDR, q, SUP)
    assert d["action"] == "transition" and d["moved"] == [5] and d["recovered_at_T"] is True
    assert E2.decide_at_T(E2.HO, "B", {10: row(10, upright=False)}, HDR, q, SUP)["action"] == "direct"      # not recovered
    assert E2.decide_at_T(E2.HO, "B", {10: None}, HDR, q, SUP)["action"] == "direct"                         # no privileged row
    assert E2.decide_at_T(E2.HO, "B", rows, HDR, q0(j5=0.2), SUP)["action"] == "direct"                    # nothing incompatible
    assert E2.gate_rows(E2.ST, 491) == [487, 488, 489, 490, 491] and E2.gate_rows(E2.HO, 466) == [466]


def test_monitor_stop_rules():
    ok = E2.monitor(E2.HO, row(5, contacts=[("box", "fl_link6", 0.1)]), HDR)
    assert not ok["stop"] and ok["contact_pair"] == "arm|none" and ok["contacts"] == [["fl_link6", "box"]]
    lost = E2.monitor(E2.HO, row(5, upright=False), HDR)
    assert lost["stop"] and lost["why"] == "e2_recovery_lost"
    gone = E2.monitor(E2.HO, None, HDR)
    assert gone["stop"] and gone["why"] == "e2_monitor_unavailable"


def test_comparability_rule():
    assert E2.compare(row(1), row(1), HDR, E2.HO)[0]
    assert E2.compare(row(1), row(1, x=0.009), HDR, E2.HO)[0]
    assert not E2.compare(row(1), row(1, x=0.012), HDR, E2.HO)[0]                         # 1.2 cm
    assert not E2.compare(row(1), row(1, upright=False), HDR, E2.HO)[0]                   # tilt class
    assert not E2.compare(row(1), row(1, fingers=0.0425), HDR, E2.HO)[0]                  # 2.5 mm finger
    assert not E2.compare(row(1), row(1, contacts=[("box", "fl_link7", 1)]), HDR, E2.HO)[0]   # contact category
    assert not E2.compare(None, row(1), HDR, E2.HO)[0]


# ------------------------------------------------------------------ plans: equal conditions and budgets
def test_plans_equal_except_condition():
    for t in E2.ORDER:
        p = json.loads(E2.plan_path(t).read_text())
        assert p == E2.plans(t)
        sits = [s for s in E2.SITUATIONS if s["task"] == t]
        assert len(p) == 2 * len(sits)
        for s, (a, b) in zip(sits, zip(p[0::2], p[1::2])):
            assert a["e2"]["condition"] == "A" and b["e2"]["condition"] == "B" and a["situation"] == b["situation"] == s["id"]
            strip = lambda x: {k: v for k, v in x.items() if k not in ("rollout", "capability", "e2")}  # noqa: E731
            assert strip(a) == strip(b) and a["arm"] == "A" and "capability" not in a and b["capability"] == str(E2.program_path(t))
            assert {k: v for k, v in a["e2"].items() if k != "condition"} == {k: v for k, v in b["e2"].items() if k != "condition"}
            assert a["replay"]["until"] == a["e2"]["handback_step"] == s["T"] and a["e2"]["end_at"] == s["end_at"]
            assert (s["end_at"] is None) == (t == E2.ST)
    assert sum(len(E2.plans(t)) for t in E2.ORDER) == 12 == E2.caps()["episodes"]


# ------------------------------------------------------------------ resource enforcement
def test_guard():
    assert E2.guard(E2.HO, 0, 43.86, 28.0, 0.001, None, 0.03) is None
    assert "GPU" in E2.guard(E2.ST, E2.CAP_S - 100, 43.86, 28.0, 0.0, None, 0.0)
    assert "disk" in E2.guard(E2.HO, 0, 44.6, 28.0, 0.0, None, 0.0)
    assert "disk" in E2.guard(E2.HO, 0, 43.0, 20.2, 0.0, None, 0.0)
    assert "storage" in E2.guard(E2.ST, 0, 43.86, 28.0, 0.05, None, 0.11)
    assert E2.guard(E2.HO, 0, 43.86, 28.0, 0.0, "another simulator is running", 0.0) == "another simulator is running"
    assert E2.CAP_S < 3600 and E2.caps()["launches"] == 2 and E2.caps()["api_usd"] == 0 and E2.caps()["model_requests"] == 0
    assert E2.STORAGE_CAP_GB == 0.15


def test_refusal(tmp_path, monkeypatch):
    monkeypatch.setattr(E2, "AUTH", tmp_path / "auth.json")
    assert "no E2 authorization" in E2.refusal()
    (tmp_path / "auth.json").write_text(json.dumps({"authorized": True, "authorized_by": "user", "manifest": {"other": 1}}))
    assert "different files" in E2.refusal()
    monkeypatch.setattr(E2, "manifest", lambda: {"m": 1})
    monkeypatch.setattr(E2, "WORK", tmp_path / "work")
    monkeypatch.setattr(E2, "RUNS", tmp_path / "runs")
    (tmp_path / "auth.json").write_text(json.dumps({"authorized": True, "authorized_by": "user", "manifest": {"m": 1}}))
    assert E2.refusal() is None
    (tmp_path / "runs" / E2.LABELS[E2.HO]).mkdir(parents=True)
    assert "runs once" in E2.refusal()


def test_launcher_is_a_copy_with_only_the_client_changed():
    a = (ROOT / "docs/scale001/m10/handover/run_ho.sh").read_text().splitlines()
    b = E2.LAUNCHER.read_text().splitlines()
    assert b[0] == a[0] and b[2:] == [x.replace("$R/scale001_eval_recorder_m10ho.py", "$R/m10_e2_client.py") for x in a[1:]] and "m10_e2_client.py" in "\n".join(b)


# ------------------------------------------------------------------ pinned inputs (policy-venv: stacking labels, runtime validator)
@needs_inputs
def test_replay_inputs_pinned():
    for s in E2.SITUATIONS:
        r = E2.ref(s["id"])
        p = E2.INPUTS / f"{s['id']}_replay.jsonl"
        assert E2.sha(p) == r["replay_sha256"]
        rows = E2.jl(p)
        assert [x["step"] for x in rows] == list(range(1, s["T"] + 1)) and all(len(x["action"]) == 14 for x in rows)
        assert r["source_plan"]["env_seed"] == s["seed"] and r["source_plan"]["policy_seed"] == s["policy_seed"]
        assert r["source_outcome"]["success_signal_seen"] is False                        # all six sources failed
        assert set(r["provenance"]["members_sha256"]) == {"steps", "summary", "priv", "rt"}


@needs_policy
@needs_inputs
def test_source_states_flagged_recovered_and_valid():
    o = policy("""
import json, sys
sys.path.insert(0, sys.argv[1])
import m10_e2 as E2
out = {}
for s in E2.SITUATIONS:
    r = E2.ref(s["id"]); rows = {int(k): v for k, v in r["priv_rows"].items()}
    q, sup = r["state_at_T"], E2.support(s["task"])
    p = E2.transition_plan(q, sup)
    out[s["id"]] = {"A": E2.decide_at_T(s["task"], "A", rows, r["header"], q, sup)["action"], "B": E2.decide_at_T(s["task"], "B", rows, r["header"], q, sup)["action"],
                    "moved": p["moved"], "validator": E2.validate(p["rows"], q, r["robot_base_pose"]["left"]),
                    "rec": [E2.recovered(s["task"], rows[k], r["header"]) for k in E2.gate_rows(s["task"], s["T"])]}
print(json.dumps(out))
""")
    want = {"ho_3116": [5], "ho_3113": [5], "st_10364": [5], "st_10828": [12], "st_10841": [12], "st_10847": [12]}
    for k, v in o.items():
        assert v["A"] == "direct" and v["B"] == "transition" and v["moved"] == want[k] and v["validator"] == [] and all(x is True for x in v["rec"]), (k, v)


# ------------------------------------------------------------------ the client over the frozen recorder, real program, real runtime
def drive(tmp_path, scenario):
    p = subprocess.run([str(PY), "-B", str(ROOT / "tests/m10_e2_drive.py"), str(tmp_path / scenario), scenario], capture_output=True, text=True, timeout=600,
                       cwd=str(ROOT), env={**{k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC")}, "CUDA_VISIBLE_DEVICES": ""})
    assert p.returncode == 0, p.stderr[-3000:]
    return json.loads(p.stdout.strip().splitlines()[-1])


def kinds(d):
    return [e["kind"] for e in d["e2"] if e["kind"] != "transition_step"]


@needs_policy
@needs_inputs
def test_client_condition_A(tmp_path):
    d = drive(tmp_path, "A")
    T = d["T"]
    assert d["sources"][:T] == ["replay"] * T and set(d["sources"][T:]) == {"policy"}
    assert T in d["predicted_at"] and d["invocations"] == []                                 # queue cleared at T, no program
    assert d["closed_by"] == "budget_end" and d["steps"] == d["end_at"]
    assert kinds(d) == ["reset", "at_T", "handback", "close"]


@needs_policy
@needs_inputs
def test_client_condition_B_transition(tmp_path):
    d = drive(tmp_path, "B")
    T, q = d["T"], d["q"]
    n = E2.transition_plan(q, E2.support(E2.HO))
    k = len(n["rows"])
    assert d["sources"][:T] == ["replay"] * T and d["sources"][T:T + k] == ["capability"] * k and set(d["sources"][T + k:]) == {"policy"}
    assert max(abs(x - y) for a, r in zip(d["actions"][T:T + k], n["rows"]) for x, y in zip(a, r)) < 1e-4      # the planned rows (float32)
    inv = d["invocations"]
    assert len(inv) == 1 and inv[0]["end"] == "completed" and inv[0]["start_step"] == T and inv[0]["end_step"] == T + k
    assert T + k in d["predicted_at"] and d["closed_by"] == "budget_end" and d["steps"] == d["end_at"]       # same budget as A
    assert kinds(d) == ["reset", "at_T", "handback", "close"] and sum(e["kind"] == "transition_step" for e in d["e2"]) == k


@needs_policy
@needs_inputs
def test_client_stops_on_loss_of_recovery_without_retry(tmp_path):
    d = drive(tmp_path, "B_lost")
    T = d["T"]
    inv = d["invocations"]
    assert len(inv) == 1 and inv[0]["end"] == "e2_recovery_lost" and inv[0]["end_step"] == T + 5
    assert d["sources"][T:T + 5] == ["capability"] * 5 and set(d["sources"][T + 5:]) == {"policy"} and T + 5 in d["predicted_at"]
    assert kinds(d) == ["reset", "at_T", "transition_stop", "close"]


@needs_policy
@needs_inputs
def test_client_rejected_chunk_and_missing_monitor_row_and_unrecovered_state(tmp_path):
    r = drive(tmp_path, "B_reject")
    assert [i["end"] for i in r["invocations"]] == ["rejected_action"] and "capability" not in r["sources"] and r["T"] in r["predicted_at"]
    g = drive(tmp_path, "B_gap")
    assert [i["end"] for i in g["invocations"]] == ["e2_monitor_unavailable"] and g["sources"].count("capability") == 3
    y = drive(tmp_path, "B_lying")
    assert y["invocations"] == [] and "capability" not in y["sources"] and next(e for e in y["e2"] if e["kind"] == "at_T")["action"] == "direct"
