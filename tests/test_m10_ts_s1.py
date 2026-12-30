"""M10 turn 80, turn_switch S1/S1b: the logged m10ts/1 schedule, the frozen go/no-go and failure classes, the S1b sample and
fidelity rule, plans, resource guards, authorization binding, the launcher, and the client over the frozen recorder (no
simulator, no model)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import m10_ts_s1 as TS  # noqa: E402

PY = ROOT.parent / "external/scale001/policy-venv/bin/python"
needs_policy = pytest.mark.skipif(not PY.exists(), reason="policy environment not present")
LINKS = ["base", "lever"]
NAMES = [f"f{s}_joint{i}" for s in "lr" for i in range(1, 9)]
HDR = {"articulations": [{"name": "056_switch", "links": LINKS, "limits": [0, 0.575959]}], "robot_active_joints": NAMES}


def row(q=0.0, root=(0.1, 0.2, 0.7), arm=0.0, finger=0.04, contacts=()):
    return {"articulations": {"056_switch": {"qpos": [q], "root": list(root) + [1, 0, 0, 0]}},
            "robot_qpos_measured": {"left": [arm] * len(NAMES), "right": "same articulation"},
            "gripper_fingers_measured": {"left": [{"joint": "fl_joint7", "qpos": finger}], "right": [{"joint": "fr_joint7", "qpos": finger}]},
            "contacts": [list(c) for c in contacts]}


# ------------------------------------------------------------------ schedule of m10ts/1 (logged only)
def test_opportunity_schedule():
    pts = [TS.opportunity(s) for s in range(0, 1301)]
    assert [p["step"] for p in pts if p] == list(range(100, 1200, 100))
    assert TS.opportunity(100) == {"step": 100, "index": 1, "within_call_limit": True, "remaining_steps": 1100, "executable_steps": 600}
    assert TS.opportunity(700)["within_call_limit"] is False and TS.opportunity(600)["within_call_limit"] is True
    assert TS.opportunity(1100)["executable_steps"] == 100
    assert [TS.expected_opportunities(n) for n in (50, 100, 101, 250, 1200)] == [0, 0, 1, 2, 11]


# ------------------------------------------------------------------ classes and go/no-go (S1_PROTOCOL.md §3)
def test_classify():
    touch = [("fl_link7", "lever", 0.1)]
    assert TS.classify(HDR, {0: row(), 1: row()}, False)[0] == "no_approach"
    assert TS.classify(HDR, {0: row(contacts=[("table", "base", 1.0)])}, False)[0] == "no_approach"
    assert TS.classify(HDR, {0: row(), 5: row(q=0.0099, contacts=touch)}, False)[0] == "contact_no_actuation"
    c, f = TS.classify(HDR, {0: row(), 5: row(contacts=touch), 9: row(q=0.02)}, False)
    assert c == "partial_actuation" and f["first_contact_step"] == 5 and f["first_move_step"] == 9 and f["contact_steps"] == 1
    assert TS.classify(HDR, {0: row()}, True)[0] == "success"


def test_go_no_go():
    assert TS.go_no_go(["success"] * 17 + ["contact_no_actuation"] * 3)[0] is True
    assert TS.go_no_go(["success"] * 18 + ["contact_no_actuation"] * 2)[0] is False
    assert TS.go_no_go(["no_approach"] * 2 + ["partial_actuation"] * 2)[0] is True
    go, d = TS.go_no_go(["no_approach"] * 3 + ["partial_actuation"] * 2)
    assert go is False and d["no_approach"] == 3 and d["no_approach_at_most_half"] is False


# ------------------------------------------------------------------ S1b sample and fidelity (S1_PROTOCOL.md §4)
def test_sample():
    eps = [{"seed": 14000 + i, "episode": i, "steps": 90 if i == 0 else 500, "success": i % 3 == 0} for i in range(20)]
    sel = TS.sample(eps)
    fails = [e["seed"] for e in sel if not e["success"]]
    succ = [e["seed"] for e in sel if e["success"]]
    assert fails == [14001, 14002, 14004, 14005, 14007, 14008, 14010, 14011, 14013] and succ == [14003, 14006, 14009]
    assert all(e["steps"] > 100 for e in sel)


def test_compare_tolerances():
    t = [("fl_link7", "lever", 0.1)]
    assert TS.compare(HDR, row(contacts=t), row(q=0.0049, arm=0.0099, finger=0.0419, root=(0.1, 0.2, 0.7009), contacts=t))[0] is True
    assert TS.compare(HDR, row(), row(q=0.0051))[0] is False
    assert TS.compare(HDR, row(), row(arm=0.0101))[0] is False
    assert TS.compare(HDR, row(), row(finger=0.0421))[0] is False
    assert TS.compare(HDR, row(), row(root=(0.1, 0.2, 0.7011)))[0] is False
    ok, d = TS.compare(HDR, row(contacts=t), row())
    assert ok is False and d["contact_pairs_same"] is False
    assert TS.compare(HDR, row(), None) == (False, {"missing": "replayed"})


# ------------------------------------------------------------------ plans, guards, authorization, launcher, check
def test_plans():
    p = TS.plans_s1(TS.SEEDS)
    assert [x["env_seed"] for x in p] == list(range(14000, 14020)) and all(x["arm"] == "A" and "replay" not in x and x["ts"]["stage"] == "S1" for x in p)
    assert not any(TS.RESERVED[0] <= x["env_seed"] <= TS.RESERVED[1] for x in p)
    b = TS.plans_s1b([{"seed": 14004, "episode": 4, "success": False}])[0]
    assert b["replay"]["until"] == 100 and b["ts"]["end_at"] == 100 and b["replay"]["steps"].endswith("ts_s1/record/ep04_seed14004/steps.jsonl")


def test_guard_and_caps():
    assert TS.guard("S1", 0, 43.6, 25.0, 0.0, None, 0.2, 5760) is None
    assert "GPU" in TS.guard("S1", 900, 43.6, 25.0, 0.0, None, 0.0, 5000)
    assert TS.guard("S1b", 5760, 43.6, 25.0, 0.0, None, 0.0, 720) is None and "GPU" in TS.guard("S1b", 5761, 43.6, 25.0, 0.0, None, 0.0, 720)
    assert "disk" in TS.guard("S1", 0, 44.6, 25.0, 0.0, None, 0.0, 0) and "disk" in TS.guard("S1", 0, 43.6, 20.4, 0.0, None, 0.0, 0)
    assert "storage" in TS.guard("S1b", 0, 43.6, 25.0, 0.2, None, 0.06, 0)
    assert TS.guard("S1", 0, 43.6, 25.0, 0.0, "another simulator is running", 0.0, 0) == "another simulator is running"
    c = TS.caps()
    assert c["api_usd"] == 0 and c["model_requests"] == 0


def test_refusal(tmp_path, monkeypatch):
    monkeypatch.setattr(TS, "AUTH", tmp_path / "auth.json")
    assert "no S1 authorization" in TS.refusal()
    (tmp_path / "auth.json").write_text(json.dumps({"authorized": True, "authorized_by": "user", "manifest": {"other": 1}}))
    assert "different files" in TS.refusal()
    monkeypatch.setattr(TS, "manifest", lambda: {"m": 1})
    for k in ("WORK", "RUNS"):
        monkeypatch.setattr(TS, k, tmp_path / k.lower())
    monkeypatch.setattr(TS, "RUN_RECORD", tmp_path / "work" / "run_r2.json")
    monkeypatch.setattr(TS, "INSTR", tmp_path / "instr.json")
    (tmp_path / "auth.json").write_text(json.dumps({"authorized": True, "authorized_by": "user", "manifest": {"m": 1}}))
    assert TS.refusal() is None
    (tmp_path / "work").mkdir()
    (tmp_path / "work" / "run.json").write_text("{}")                 # attempt 1's record does not block attempt 2
    assert TS.refusal() is None
    (tmp_path / "runs" / f"rcv1_instructions_{TS.INSTR_TAG}").mkdir(parents=True)
    assert "runs once" in TS.refusal()
    (tmp_path / "runs" / f"rcv1_instructions_{TS.INSTR_TAG}").rmdir()
    (tmp_path / "work" / "run_r2.json").write_text("{}")
    assert "runs once" in TS.refusal()
    (tmp_path / "work" / "run_r2.json").unlink()
    (tmp_path / "instr.json").write_text("{}")
    assert "runs once" in TS.refusal()


def test_libs_match(tmp_path):
    for lib in ("libcuda", "libnvidia-ml", "libnvidia-ptxjitcompiler"):
        (tmp_path / f"{lib}.so.595.99.02").write_text("")
    assert TS.libs_match(tmp_path, "595.99.02") and not TS.libs_match(tmp_path, "595.112.07")
    assert TS.INSTR_TAG != "ts_s1" and TS.RUN_RECORD != TS.PRIOR_RECORD


def test_launcher_is_a_copy_with_only_the_client_changed():
    a = (ROOT / "docs/scale001/m10/handover/compat/e2/run_e2.sh").read_text().splitlines()
    b = TS.LAUNCHER.read_text().splitlines()
    assert b[0] == a[0] and b[2:] == [x.replace("$R/m10_e2_client.py", "$R/m10_ts_client.py") for x in a[1:]] and "m10_ts_client.py" in "\n".join(b)


def test_manifest_binds_rule_and_files():
    m = TS.manifest()
    assert m["rule"]["rule_sha256"] == TS.sha(TS.RULE) and m["seeds"] == TS.SEEDS and "missing" not in m["files_sha256"].values()
    assert m["modules_sha256"]["scale001_m4_simguard.py"].startswith("d61d58e8")


# ------------------------------------------------------------------ the client over the frozen recorder (CPU stand-ins)
def drive(tmp_path, scenario):
    p = subprocess.run([str(PY), "-B", str(ROOT / "tests/m10_ts_drive.py"), str(tmp_path / scenario), scenario], capture_output=True, text=True, timeout=600,
                       cwd=str(ROOT), env={**{k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC")}, "CUDA_VISIBLE_DEVICES": ""})
    assert p.returncode == 0, p.stderr[-3000:]
    return json.loads(p.stdout.strip().splitlines()[-1])


def opp(d):
    return [e["step"] for e in d["log"] if e["kind"] == "scheduled_opportunity"]


@needs_policy
def test_client_s1_failure_logs_eleven_opportunities_without_intervening(tmp_path):
    d = drive(tmp_path, "S1_fail")
    assert d["closed_by"] == "truncated" and d["steps"] == 1200 and d["success"] is False
    assert opp(d) == list(range(100, 1200, 100)) and d["invocations"] == [] and d["sources"] == ["policy"]
    assert [e["kind"] for e in d["log"]][0] == "reset" and d["log"][-1]["kind"] == "close"


@needs_policy
def test_client_s1_success_stops_logging_at_close(tmp_path):
    d = drive(tmp_path, "S1_success250")
    assert d["closed_by"] == "terminated" and d["steps"] == 250 and d["success"] is True
    assert opp(d) == [100, 200] and d["invocations"] == [] and d["sources"] == ["policy"]


@needs_policy
def test_client_s1b_replays_100_recorded_actions_then_ends(tmp_path):
    d = drive(tmp_path, "S1b")
    assert d["closed_by"] == "stopped_after_capability" and d["steps"] == 100 and d["sources"] == ["replay"] and opp(d) == []
    assert all(abs(x - y) < 1e-6 for a, b in zip(d["actions_first_100"], d["replay"]) for x, y in zip(a, b)) and len(d["actions_first_100"]) == 100
    assert d["log"][-1]["kind"] == "close"


@needs_policy
def test_generator_and_launcher_use_libraries_matching_the_loaded_driver():
    code = ("import sys, json; sys.path.insert(0, sys.argv[1]); import m10_ts_s1 as TS; V = TS.configure(300); "
            "print(json.dumps([x for x in V.DRV.GPU_DOCKER if 'nvlibs' in x]))")
    p = subprocess.run([str(PY), "-B", "-c", code, str(ROOT)], capture_output=True, text=True, timeout=300, cwd=str(ROOT),
                       env={**{k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC")}, "CUDA_VISIBLE_DEVICES": ""})
    assert p.returncode == 0, p.stderr[-2000:]
    mounts = json.loads(p.stdout.strip().splitlines()[-1])
    assert mounts[0] == TS.NEW_NVL and TS.OLD_NVL not in mounts and "nvlibs-595.112.07" in TS.LAUNCHER.read_text()


def test_loaded_driver_is_a_version_number():
    v = TS.loaded_driver()
    assert v.count(".") >= 1 and all(x.isdigit() for x in v.split("."))
