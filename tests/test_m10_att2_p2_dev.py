"""ATT2-P2 development runner (turn 161): CPU tests with fake processes and a fake clock. No simulator, no GPU, no policy
server; nothing here starts a worker process. The runner reuses the qualified attempt-4 worker, launcher and gates."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
P2 = ROOT / "docs/scale001/m10/ddce/att2/p2"
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(P2 / "development"))
import dev_run as D  # noqa: E402
from test_m10_att2_p2_a4 import Clock, FakeProc  # noqa: E402

A, RUN = D.A, D.RUN
KEYS = RUN.DEFS["episodes"]["keys"]


@pytest.fixture
def paths(tmp_path, monkeypatch):
    monkeypatch.setattr(D, "GO", tmp_path / "GO_development.json")
    monkeypatch.setattr(D, "STAGE", tmp_path / "out/development")
    return tmp_path


def good_go(cap=5.5):
    rec = {"experiment": "ATT2-P2-DEV", "frozen_sha256_file_sha256": D.sha(D.ATT2 / "p2_frozen.sha256"),
           "amendment_frozen_sha256": A.amendment_check()["sha256"], "stage0_gates_sha256": D.sha(D.STAGE0_GATES),
           "sha256": D.impl_hashes(), "hard_cap_gpu_worker_hours": cap}
    D.GO.write_text(json.dumps(rec))
    return rec


# ================================================================== plan and Stage 0 dependency
def test_plan_is_every_frozen_pair_once_in_list_order_one_T_process_each():
    jobs = D.plan_jobs()
    assert len(KEYS) == 87 and jobs == [("T", i, 1) for i in range(87)]
    assert KEYS[:10] == RUN.DEFS["episodes"]["stage0"] and len({k.split("@")[0] for k in KEYS}) < 87   # tasks repeat across levels


def test_q0_uses_the_archived_passed_attempt4_gates_not_the_frozen_stage0_file():
    g = json.loads(D.STAGE0_GATES.read_text())
    assert g["passed"] is True and g["TT_prime"]["status"] == "passed" and D.STAGE0_GATES.parent.name == "stage0_attempt4"


# ================================================================== authorization
def test_the_real_development_authorization_state_gates_launch():
    """No GO: nothing runs. Real GO and no RUN.json (launch's own preflight): it must verify. After a run: consumed."""
    real_run = D.STAGE / "RUN.json"
    if not D.GO.exists() or real_run.exists():
        assert not D.go_check()["ok"]
    else:
        assert D.go_check()["ok"], D.go_check()["why"]
    if not real_run.exists() or "finished" in json.loads(real_run.read_text()):
        assert not D.go_check(worker=True)["ok"]


def test_go_check_accepts_only_a_complete_matching_record(paths):
    assert not D.go_check()["ok"]
    good_go()
    assert D.go_check()["ok"], D.go_check()["why"]
    assert not D.go_check(worker=True)["ok"]
    D.STAGE.mkdir(parents=True)
    (D.STAGE / "RUN.json").write_text("{}")
    assert D.go_check(worker=True)["ok"] and not D.go_check()["ok"]          # in progress: workers only
    (D.STAGE / "RUN.json").write_text(json.dumps({"finished": "x"}))
    assert not D.go_check(worker=True)["ok"] and not D.go_check()["ok"]      # consumed


@pytest.mark.parametrize("bad", ["cap_high", "cap_bool", "experiment", "a4_code", "dev_code", "frozen", "stage0_sha", "amend"])
def test_go_check_refuses(paths, bad, monkeypatch):
    rec = good_go()
    if bad == "cap_high":
        rec["hard_cap_gpu_worker_hours"] = 5.51
    elif bad == "cap_bool":
        rec["hard_cap_gpu_worker_hours"] = True
    elif bad == "experiment":
        rec["experiment"] = "ATT2-P2-A4"
    elif bad == "a4_code":
        rec["sha256"] = {**rec["sha256"], A.CODE[0]: "0" * 64}
    elif bad == "dev_code":
        rec["sha256"] = {**rec["sha256"], D.DEV_CODE[0]: "0" * 64}
    elif bad == "frozen":
        rec["frozen_sha256_file_sha256"] = "0" * 64
    elif bad == "stage0_sha":
        rec["stage0_gates_sha256"] = "0" * 64
    elif bad == "amend":
        rec["amendment_frozen_sha256"] = "0" * 64
    D.GO.write_text(json.dumps(rec))
    assert not D.go_check()["ok"]


def test_go_check_refuses_when_the_stage0_gates_did_not_pass(paths, monkeypatch):
    good_go()
    f = paths / "a4_gates.json"
    f.write_text(json.dumps({"passed": False}))
    monkeypatch.setattr(D, "STAGE0_GATES", f)
    assert not D.go_check()["ok"]


def test_launch_without_authorization_starts_nothing(paths, monkeypatch):
    called = []
    monkeypatch.setattr(D, "preflight", lambda: called.append("preflight"))
    monkeypatch.setattr(D.DevLauncher, "proc", lambda *a: called.append("proc"))
    with pytest.raises(SystemExit, match="not authorized"):
        D.launch()
    assert called == [] and not D.STAGE.exists()


# ================================================================== reuse of the qualified worker
def test_as_development_redirects_the_qualified_code_and_always_restores_it(paths):
    held = (A.go_check, A.STAGE, A.plan_jobs)
    with pytest.raises(RuntimeError):
        with D.as_development():
            assert A.go_check is D.go_check and A.STAGE == D.STAGE and A.plan_jobs is D.plan_jobs
            raise RuntimeError
    assert (A.go_check, A.STAGE, A.plan_jobs) == held


@pytest.mark.parametrize("exit_code", [None, 3, 4])
def test_worker_runs_the_unchanged_a4_worker_once_and_relabels_its_row_even_on_a_stop(paths, monkeypatch, exit_code):
    calls = []

    def fake_worker(mode, first, n, job):
        calls.append((mode, first, n, job, A.STAGE, A.go_check))
        A.STAGE.mkdir(parents=True, exist_ok=True)
        (A.STAGE / f"w{job:02d}_T.jsonl").write_text(json.dumps({"key": KEYS[first], "stage": "stage0", "traces": []}) + "\n")
        if exit_code:
            sys.exit(exit_code)
    monkeypatch.setattr(A, "worker", fake_worker)
    if exit_code:
        with pytest.raises(SystemExit):
            D.worker(40, 7)
    else:
        D.worker(40, 7)
    assert calls == [("T", 40, 1, 7, D.STAGE, D.go_check)]
    row = json.loads((D.STAGE / "w07_T.jsonl").read_text())
    assert row["stage"] == "development" and row["key"] == KEYS[40] and "unchanged" in row["worker"]
    assert A.STAGE != D.STAGE and A.go_check is not D.go_check                  # restored after the call


def test_spawn_runs_this_runners_worker_for_the_same_list_index_and_job(monkeypatch):
    got = []
    monkeypatch.setattr(subprocess, "Popen", lambda cmd, **kw: got.append((cmd, kw)) or "p")
    cmd = [RUN.DEFS["resources"]["interpreter"], str(P2 / "attempt4/a4_run.py"), "worker", "T", "41", "1", "12"]
    assert D.spawn(cmd, None) == "p"
    c, kw = got[0]
    assert c == [cmd[0], str(P2 / "development/dev_run.py"), "worker", "41", "12"] and kw["cwd"] == D.ROOT
    assert kw["env"]["MUJOCO_GL"] == "egl" and kw["env"]["PYTHONPATH"] == str(D.ROOT)
    with pytest.raises(AssertionError):
        D.spawn([cmd[0], cmd[1], "worker", "U1", "0", "11", "3"], None)


# ================================================================== launcher (fake processes and clock)
def dev_launcher(tmp, cap=5.5, seconds=60, apps=lambda: [], rc=0):
    c, cmds = Clock(), []

    def spawn(cmd, log):
        cmds.append(cmd)
        return FakeProc(c, seconds, rc)
    L = D.DevLauncher(cap, apps=apps, stage=tmp / "development", spawn=spawn, gpu=lambda: {"used_mb": 5000, "free_mb": 11000},
                      now=c.now, sleep=c.sleep, budget_before_h=cap)
    L.stage.mkdir(parents=True)
    return L, cmds, c


def test_complete_development_run_starts_87_processes_in_list_order(tmp_path):
    with D.as_development():
        L, cmds, _ = dev_launcher(tmp_path)
        assert L.execute(lambda: {"x": True}) == "complete"
    run = json.loads((L.stage / "RUN.json").read_text())
    assert [(c[3], int(c[4]), int(c[5])) for c in cmds] == D.plan_jobs() and run["planned_not_started"] == []
    assert run["worker_seconds"] == 87 * 60 and run["stopped"] is None and run["gpu_waits"] == []


def test_launcher_waits_unbilled_while_another_workload_holds_the_gpu(tmp_path):
    seq = iter([["123, other, 10000 MiB"]] * 3 + [[]] * 1000)
    with D.as_development():
        L, cmds, c = dev_launcher(tmp_path, apps=lambda: next(seq))
        L.execute(lambda: {"x": True})
    run = json.loads((L.stage / "RUN.json").read_text())
    assert run["gpu_waits"] == [{"before": 0, "seconds": 3 * D.GPU_WAIT_S + 5, "apps": ["123, other, 10000 MiB"]}]
    assert run["processes"][0]["seconds"] == 60 and run["worker_seconds"] == 87 * 60           # waiting is not worker time


def test_launcher_stops_at_the_cap_and_records_the_pairs_not_started(tmp_path):
    with D.as_development():
        L, cmds, _ = dev_launcher(tmp_path, cap=0.05, seconds=100)      # 180 s: the second process is stopped at the cap
        end = L.execute(lambda: {"x": True})
    run = json.loads((L.stage / "RUN.json").read_text())
    assert "cap" in end and len(run["processes"]) == 2 and run["stopped"] and len(run["planned_not_started"]) == 85


def test_launcher_stops_on_a_worker_failure(tmp_path):
    with D.as_development():
        L, cmds, _ = dev_launcher(tmp_path, rc=3)
        end = L.execute(lambda: {"x": True})
    assert "returncode 3" in end and len(cmds) == 1


# ================================================================== scoring and gates read development rows only
def test_score_refuses_rows_that_are_not_development_rows(paths):
    D.STAGE.mkdir(parents=True)
    (D.STAGE / "w00_T.jsonl").write_text(json.dumps({"key": KEYS[0], "stage": "stage0", "traces": []}) + "\n")
    with pytest.raises(AssertionError, match="development rows only"):
        D.score()


def test_gates_run_the_qualified_gate_code_on_the_development_stage_only(paths):
    before = D.sha(D.STAGE0_GATES)
    D.STAGE.mkdir(parents=True)
    (D.STAGE / "RUN.json").write_text(json.dumps({"finished": "x", "processes": []}))
    g = D.gates()
    assert (D.STAGE / "dev_gates.json").exists() and not (D.STAGE / "a4_gates.json").exists()
    assert (D.STAGE / "frozen_gates_raw.json").exists() and g["passed"] is False      # nothing ran: not passed
    assert D.sha(D.STAGE0_GATES) == before and A.STAGE != D.STAGE
