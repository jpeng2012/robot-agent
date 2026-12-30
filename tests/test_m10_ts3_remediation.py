"""SCALE001-M10 turn_switch S3 attempt 3, turn 93: remediation of the two independent audits of 40de819 (Codex, Neon: NOT READY).
One shared outcome validator (m10_ts3_outcome), final analysis bound to the run record, the launcher's exit status, lifecycle,
GPU accounting and atomic run-once claims (m10_ts3_launch, run_ts3r3.sh), manifest consistency. Every demonstrated case of both
audits is reproduced on synthetic launch folders shaped like the real records (tests/m10_ts3_fixtures.py, m10_ts3_cases.py),
with positive controls, plus the real records of ts_s1 and ts3r2_A1. The before/after evidence against the original 40de819 code
is docs/scale001/m10/turn_switch/s3/remediation/falsify.py. CPU only; no simulator, GPU, model request or network."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
import m10_ts3 as S3  # noqa: E402
import m10_ts3_cases as C  # noqa: E402
import m10_ts3_fixtures as F  # noqa: E402
import m10_ts3_launch as LA  # noqa: E402
import m10_ts3_outcome as OC  # noqa: E402
import scale001_m4_simguard as SG  # noqa: E402
import scale001_m4r1_driver as DRV  # noqa: E402
import scale001_m4rc_v1_driver as V  # noqa: E402

PY = ROOT.parent / "external/scale001/policy-venv/bin/python"
ENV = {**{k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC")}, "CUDA_VISIBLE_DEVICES": ""}
FROZEN_MARKERS = ("scale001_eval_recorder", "scale001_m4r1_scenes.py")
INS = S3.instructions()


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ------------------------------------------------------------------ A, B: the shared validator on every audit case
@pytest.mark.parametrize("case", C.CASES, ids=[c["name"] for c in C.CASES])
def test_every_audit_case_is_classified_as_required(tmp_path, monkeypatch, case):
    monkeypatch.setattr(S3, "RUNS", tmp_path)
    plan = S3.plans("A", 0)
    C.build(case, tmp_path / "L", plan, INS)
    c = S3.classify("L", plan, case["new"])
    assert c["state"] == case["expect"], c
    assert case.get("why") is None or case["why"] in c["why"], c
    if c["state"] == "engineering":                                # officials never rerun; the plan entries unchanged
        assert c["rerun"] == plan[case["rerun_from"]:]
        assert c["retry_seed"] == (plan[case["retry_index"]]["env_seed"] if case["retry_index"] is not None else None)
        assert all(s in OC.OFFICIAL for s in c["statuses"][:case["rerun_from"]])
    else:
        assert "rerun" not in c


def test_real_attempt2_launch_validates_as_an_interruption_and_its_masked_status_now_stops():
    """ts3r2_A1 (read-only): the episode is a consistent interruption (client 0..23, server 0..23, no success, no call); the final
    exception is a transport TimeoutError ending the log (only progress-bar control and PyTorch's exit warning follow). Its old
    launcher recorded eval_exit=0 for a crashed evaluator, so under the revised rule that launch stops for review."""
    run, plan = S3.RUNS / "ts3r2_A1", S3.plans("A", 0)
    st = OC.launch(run, plan, INS)
    assert [e["status"] for e in st["episodes"]] == ["interrupted"] + ["unstarted"] * 9
    assert (st["episodes"][0]["steps"], st["episodes"][0]["server_steps"]) == (23, 23)
    exc = st["exception"]
    assert exc["type"] == "TimeoutError" and exc["transport"] and exc["ends_log"] and st["evaluator_exit_last"] and not st["problems"]
    assert st["eval_exit_marker"] == ["0"]                         # the masked status (Neon D5)
    c = S3.classify("ts3r2_A1", plan, {"rc": 0, "cleanup": F.DONE})
    assert c["state"] == "stop" and "not an uncaught exception" in c["why"]


def test_real_s1_launch_is_twenty_official_outcomes_positive_control():
    """ts_s1 (read-only): every episode validates as official, 14 successes and 6 budget failures, as recorded in S1."""
    eps = S3.TS.episodes(S3.RUNS / "ts_s1")
    plan = [{k: v for k, v in e["plan"].items() if k != "evaluator_seed_replaced"} for e in eps]
    st = OC.launch(S3.RUNS / "ts_s1", plan, {e["seed"]: e["instruction"] for e in eps})
    stat = [e["status"] for e in st["episodes"]]
    assert stat.count("official_success") == 14 and stat.count("official_failure") == 6 and not st["problems"] and st["exception"] is None
    assert [e["seed"] for e in st["episodes"] if e["status"] == "official_success"] == [e["seed"] for e in eps if e["success_signal_seen"]]


def test_strict_readers_and_the_final_fatal_exception(tmp_path):
    p = tmp_path / "x.jsonl"
    p.write_bytes(b"")
    assert OC.read_jsonl(p) == ([], None)                          # an empty file is zero rows (ts3r2_A1's calling.jsonl)
    p.write_bytes(b'{"a": 1}\n{"b": 2')
    assert OC.read_jsonl(p) == ([{"a": 1}], "malformed line 2")
    p.write_bytes(b'{"a": 1}\n{"b": 2}')
    assert OC.read_jsonl(p)[1].startswith("last line not terminated")
    p.write_bytes(b'{"a": 1}\n\n{"b": 2}\n')
    assert OC.read_jsonl(p)[1] == "blank line 2"
    assert OC.read_jsonl(tmp_path / "none")[1] == "missing"
    log = tmp_path / "eval.log"
    for text, typ, transport, ends in [
        (F.TB, "TimeoutError", True, True),
        (F.TB + C.FATAL_BARE, "MemoryError", False, True),                                     # Neon D3: the last traceback counts
        ("Traceback (most recent call last):\n  File \"/x/lerobot/env_server/client.py\", line 2\nRuntimeError\n", "RuntimeError", True, True),
        ("Traceback (most recent call last):\n  File \"a.py\", line 1\nzenoh.ZError: x\n", "ZError", False, True),
        (F.TB + "INFO later activity\n", "TimeoutError", True, False),                         # the traceback is not the end of the log
        ("Traceback (most recent call last):\n  File \"a.py\", line 1\n", "unknown", False, False)]:
        log.write_text(text)
        e = OC.final_exception(log)
        assert (e["type"], e["transport"], e["ends_log"]) == (typ, transport, ends), text
    log.write_text("no traceback\n")
    assert OC.final_exception(log) is None


def test_sigterm_skips_python_finally_the_premise_of_neon_d1(tmp_path):
    """A Python child killed by SIGTERM in its own process group (as the driver's killpg) does not run its finally: no summary."""
    mark = tmp_path / "finally_ran"
    code = f"import time\ntry:\n    print('up', flush=True); time.sleep(30)\nfinally:\n    open({str(mark)!r}, 'w').write('x')\n"
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True, start_new_session=True)
    assert p.stdout.readline().strip() == "up"
    os.killpg(p.pid, 15)
    assert p.wait(timeout=10) == -15 and not mark.exists()


# ------------------------------------------------------------------ C: final analysis bound to the run record
def _launches(tmp_path, ends_by_label, per_by_label=None, classify_steps=True):
    """Launch folders + run-record steps for the given labels (ordinary ones in plan order)."""
    steps = []
    for lab, ends in ends_by_label.items():
        arm, b = lab[6], int(lab[7]) - 1
        plan = S3.plans(arm, b)
        if lab.endswith("_x"):
            plan = plan[len(plan) - len(ends):]
        F.launch(tmp_path / lab, plan, INS, ends, per=(per_by_label or {}).get(lab))
        parent = lab[:-2] if lab.endswith("_x") else None
        if classify_steps:                                         # a committed step, as _launch3 leaves it after classification
            steps.append(F.step(S3, tmp_path, lab, arm, plan, 1 if any(e not in ("success", "failure") for e in ends) else 0, recovery_of=parent))
        else:                                                      # only the pre-launch intent was recorded
            steps.append({"step": lab, "arm": arm, "seeds": [p["env_seed"] for p in plan], "recovery_of": parent, "phase": "intent"})
    return steps


def _finish(tmp_path, monkeypatch, run):
    monkeypatch.setattr(S3, "RUNS", tmp_path)
    monkeypatch.setattr(S3, "RUN_RECORD3", tmp_path / "run.json")
    monkeypatch.setattr(S3, "RESULT3", tmp_path / "result.json")
    if run is not None:
        (tmp_path / "run.json").write_text(run if isinstance(run, str) else json.dumps(run))
    return S3.finish()


ALL = {S3.label(a, b, 3): ["success"] * 10 for a, b in S3.ORDER}


def test_an_unlogged_recovery_folder_after_a_stopped_run_never_completes_the_evaluation(tmp_path, monkeypatch):
    """Codex critical (finish): A4 stopped after 9 episodes and no recovery was recorded; a ts3r3_A4_x folder with the 10th seed exists.
    The original finish() discovered it by name and reported 40 valid pairs; now it is unadmitted and the result is incomplete."""
    ends = {**ALL, "ts3r3_A4": ["success"] * 9 + [None]}
    steps = _launches(tmp_path, ends)
    plan = S3.plans("A", 3)
    F.launch(tmp_path / "ts3r3_A4_x", plan[9:], INS, ["success"])
    r = _finish(tmp_path, monkeypatch, F.run_record(steps, end="stopped before ts3r3_A4_x: resource guard"))
    assert r["unadmitted_outputs"] == ["ts3r3_A4_x"] and r["decision"]["valid_pairs"] == 39 and r["decision"]["category"] == "incomplete"
    assert r["execution_complete"] is False and {e["seed"] for e in r["not_official"]} == {plan[9]["env_seed"]}


def test_the_recorded_recovery_is_admitted_and_disclosed(tmp_path, monkeypatch):
    ends = {**ALL, "ts3r3_B2": ["success"] * 4 + ["interrupted"] + [None] * 5}
    steps = _launches(tmp_path, ends)
    assert steps[2]["classification"]["state"] == "engineering"
    seeds = S3.BLOCKS[1][4:]
    steps.insert(3, _launches(tmp_path, {"ts3r3_B2_x": ["success"] * 6})[0])
    rec = {"failed": "ts3r3_B2", "recovery": "ts3r3_B2_x", "retried_seed": seeds[0], "seeds": seeds}
    r = _finish(tmp_path, monkeypatch, F.run_record(steps, [rec]))
    assert r["decision"]["valid_pairs"] == 40 and r["decision"]["category"] == "no_distinguishable_net_change" and not r["rejected"]
    assert "ts3r3_B2_x" in r["admitted"] and [e["status"] for e in r["not_official"]] == ["interrupted"] + ["unstarted"] * 5
    res = json.loads((tmp_path / "result.json").read_text())
    assert res["B"][str(seeds[0])]["label"] == "ts3r3_B2_x" and res["B"][str(S3.BLOCKS[1][3])]["label"] == "ts3r3_B2"


@pytest.mark.parametrize("bad", ["two recoveries", "seeds differ", "failed launch not engineering"])
def test_a_recovery_not_matching_the_recorded_decision_is_rejected(tmp_path, monkeypatch, bad):
    ends = {"ts3r3_A1": ["success"] * 10, "ts3r3_B1": ["success"] * 4 + ["interrupted"] + [None] * 5}
    steps = _launches(tmp_path, ends)
    steps.append(_launches(tmp_path, {"ts3r3_B1_x": ["success"] * 6})[0])
    seeds = S3.BLOCKS[0][4:]
    recs = [{"failed": "ts3r3_B1", "recovery": "ts3r3_B1_x", "seeds": seeds}]
    if bad == "two recoveries":
        recs.append({"failed": "ts3r3_A1", "recovery": "ts3r3_A1_x", "seeds": []})
    elif bad == "seeds differ":
        recs[0]["seeds"] = S3.BLOCKS[0][3:]
    else:
        steps[1]["classification"]["state"] = "stop"
    r = _finish(tmp_path, monkeypatch, F.run_record(steps, recs, end="stopped"))
    assert "ts3r3_B1_x" in [x["label"] for x in r["rejected"]] and "ts3r3_B1_x" not in r["admitted"]
    assert ("ts3r3_B1" in r["admitted"]) == (bad != "failed launch not engineering")     # an edited classification rejects the parent too
    assert r["decision"]["category"] == "incomplete"


def test_records_changed_after_classification_reject_the_launch_and_never_double_count(tmp_path, monkeypatch):
    """Codex's duplicate case: a summary copied into the failed launch after its classification was recorded. The original raised
    SystemExit from arm_records(); now the launch is rejected, reported, and the analysis completes."""
    ends = {"ts3r3_A1": ["success"] * 4 + ["interrupted"] + [None] * 5}
    steps = _launches(tmp_path, ends)
    x = _launches(tmp_path, {"ts3r3_A1_x": ["success"] * 6})[0]
    f = tmp_path / "ts3r3_A1/record/episodes.jsonl"
    f.write_text(f.read_text() + (tmp_path / "ts3r3_A1_x/record/episodes.jsonl").read_text().splitlines(keepends=True)[0])
    rec = {"failed": "ts3r3_A1", "recovery": "ts3r3_A1_x", "seeds": S3.BLOCKS[0][4:]}
    r = _finish(tmp_path, monkeypatch, F.run_record(steps + [x], [rec], end="stopped"))
    assert any(e.get("label") == "ts3r3_A1" and "after classification" in e["why"] for e in r["rejected"])
    assert "ts3r3_A1_x" not in r["admitted"]                                              # its parent is no longer verified
    assert r["decision"]["category"] == "incomplete"


def test_duplicate_official_records_are_both_excluded(tmp_path, monkeypatch):
    _launches(tmp_path, {"ts3r3_A1": ["success"] * 10})
    plan = S3.plans("A", 0)
    monkeypatch.setattr(S3, "RUNS", tmp_path)
    L = {"label": "ts3r3_A1", "arm": "A", "plan": plan, "step": F.step(S3, tmp_path, "ts3r3_A1", "A", plan)}
    assert S3._verify(L) is None and len(L["records"]) == 10      # statuses and metrics from the one verified snapshot
    monkeypatch.setattr(S3, "admitted", lambda run: ([L] * 2, []))
    recs, rep = S3.collect({})
    assert not recs["A"] and sorted(e["seed"] for e in rep["rejected"]) == S3.BLOCKS[0]


@pytest.mark.parametrize("run", [None, "{not json", "[1, 2]"])
def test_a_missing_or_malformed_run_record_admits_nothing_and_does_not_crash(tmp_path, monkeypatch, run):
    _launches(tmp_path, ALL, classify_steps=False)
    r = _finish(tmp_path, monkeypatch, run)
    assert r["decision"]["valid_pairs"] == 0 and r["decision"]["category"] == "incomplete" and r["run_record_problem"]
    assert len(r["unadmitted_outputs"]) == 8


def test_a_stopped_run_keeps_its_valid_official_outcomes(tmp_path, monkeypatch):
    ends = {"ts3r3_A1": ["success"] * 10, "ts3r3_B1": ["failure"] * 3 + ["success"] * 7, "ts3r3_B2": ["success"] * 2 + ["interrupted"] + [None] * 7}
    steps = _launches(tmp_path, ends)
    r = _finish(tmp_path, monkeypatch, F.run_record(steps, end="stopped after ts3r3_B2: review"))
    assert r["decision"]["valid_pairs"] == 10 and r["decision"]["lost"] == 3 and r["decision"]["category"] == "incomplete"
    assert len(r["not_official"]) == 8


def test_metric_errors_reject_the_record_instead_of_crashing(tmp_path, monkeypatch):
    bare = lambda k, s: {"step": k, "is_success": s}                       # privileged rows without the scene fields the metrics read
    steps = _launches(tmp_path, {"ts3r3_A1": ["success"] * 10}, per_by_label={"ts3r3_A1": {0: {"row": bare}}})
    r = _finish(tmp_path, monkeypatch, F.run_record(steps))
    assert [(e["seed"], e["why"].split(" (")[0]) for e in r["rejected"]] == [(14100, "metrics could not be computed from the record")]


def test_metrics_pair_validity_attribution_and_unconditioned_efficiency(tmp_path, monkeypatch):
    """Turn 86's metrics test on records that pass the validator (moved from test_m10_ts3.py)."""
    obs = {"kind": "observation", "end": "abstain", "start_step": 100, "end_step": 100, "steps": 0}

    def prog(success_step):
        end = success_step or 400
        return {"kind": "partial" if success_step else "physical", "end": "episode_end" if success_step else "handoff", "start_step": 200, "end_step": end,
                "steps": end - 200, "decisions": [{"step": 210, "status": "continue", "evidence": "press right p0=[0.1] 0/0:C2 2/0:n9"}],
                "episode_end_reason": "task_completed" if success_step else None}

    def rows(success_step, program):
        return lambda k, s: F.priv_row(k, s, q=0.3 if (success_step and k >= success_step) else 0.0,
                                       contacts=[("fr_link7", "link_1")] if program and 200 < k <= 260 else [])

    a, b = S3.plans("A", 0), S3.plans("B", 0)
    for run, plan, eps in ((tmp_path / "ts3r3_A1", a, [("failure", None, False), ("success", 150, False), ("success", 700, False)]),
                           (tmp_path / "ts3r3_B1", b, [("success", 450, True), ("success", 160, False), ("failure", None, True)])):
        F.start(run)
        for i, (end, n, program) in enumerate(eps):
            F.episode(run, i, plan[i], INS[plan[i]["env_seed"]], end, n, calls=[obs] + ([prog(n)] if program else []), row=rows(n, program),
                      src="capability" if program and n else "policy")
        F.finish(run, 0)
    steps = [F.step(S3, tmp_path, lab, lab[6], plan) for lab, plan in (("ts3r3_A1", a), ("ts3r3_B1", b))]
    monkeypatch.setattr(S3, "RUNS", tmp_path)
    recs, rep = S3.collect(F.run_record(steps, end="stopped"))
    A, B = recs["A"], recs["B"]
    assert set(A) == set(B) == {14100, 14101, 14102} and not rep["rejected"]
    assert [x["label"] for x in rep["review"]] == ["ts3r3_A1", "ts3r3_B1"]                # 3 of 10 episodes: kept, and flagged for review
    s = S3.summarize(A, B)
    pairs = {r["seed"]: r for r in s["pairs"]}
    assert pairs[14100]["pair"] == "gained" and pairs[14100]["evidence"] == "program_completed"
    assert pairs[14101]["pair"] == "kept" and pairs[14102]["pair"] == "lost" and pairs[14102]["evidence"] == "program_acted"
    assert sum(not r["valid"] for r in s["pairs"]) == 37 and s["decision"]["category"] == "incomplete"
    assert s["slow_baseline_successes"] == {"n": 1, "kept": 0, "lost": 1}
    assert s["efficiency"]["A"]["total_steps"] == 1200 + 150 + 700 and s["efficiency"]["A"]["episodes"] == 3
    assert s["completion_source_B"] == {"capability": 1, "policy": 1}
    ce = s["contact_estimation_B"]
    assert ce["physical_calls"] == 2 and ce["probes"] == 4 and ce["probes_contact_reported"] == 2 and ce["calls_with_robot_switch_contact"] == 2
    assert s["verification"]["declared_completed"] == 0
    assert s["calls"]["B"]["observation"] == 3


# ------------------------------------------------------------------ D: launcher exit status and lifecycle
@pytest.mark.parametrize("eval_rc,exec_rc,rm_rc,rc,marker", [(0, 0, 0, 0, "eval_exit=0"), (1, 0, 0, 1, "eval_exit=1"), (124, 0, 0, 124, "eval_exit=124"),
                                                              (0, 1, 0, 3, None), (1, 0, 1, 1, "eval_exit=1")])
def test_corrected_launcher_returns_the_evaluator_status(tmp_path, eval_rc, exec_rc, rm_rc, rc, marker):
    got, markers = F.stub_launcher(tmp_path, S3.LAUNCHER3, eval_rc, exec_rc, rm_rc)
    assert got == rc, markers
    assert (marker in markers) if marker else ("eval_exit" not in markers and "server_ready=0" in markers)
    assert f"docker_rm_exit={rm_rc}" in markers


def test_original_launcher_masks_the_evaluator_status_before(tmp_path):
    """Neon D5 / Codex high, reproduced on the unchanged run_ts3.sh (attempts 1-2): a crashed evaluator (1) is logged as
    eval_exit=0 (the command substitution resets $?) and the script returns cat's 0."""
    got, markers = F.stub_launcher(tmp_path, S3.LAUNCHER, eval_rc=1)
    assert got == 0 and "eval_exit=0" in markers


def test_corrected_launcher_differs_from_the_original_only_in_the_exit_status_lines():
    a, b = S3.LAUNCHER.read_text().splitlines(), S3.LAUNCHER3.read_text().splitlines()
    assert sha(S3.LAUNCHER) == json.loads((S3.DOCS / "manifest_s3_attempt2.json").read_text())["files_sha256"]["docs/scale001/m10/turn_switch/s3/run_ts3.sh"]
    assert b[0] == a[0] and b[1].startswith("# SCALE001-M10 turn_switch S3 attempt 3 (turn 93)") and b[2:] != a[1:]
    changed = [(x, y) for x, y in zip(a[1:], b[2:]) if x != y]
    assert len(b) == len(a) + 2 and b[-1] == "exit ${EC:-3}"
    assert [y for _, y in changed] == ["LABEL=$1; TASK=$2; SEED=$3; N=$4; shift 4; EC=", '    --output_dir=$O/eval "$@" > $O/eval.log 2>&1; EC=$?',
                                       '  echo "$(date +%s.%N | cut -c1-14) eval_exit=$EC" >> $O/markers.txt',
                                       'docker logs $NAME > $O/server.log 2>&1; docker rm -f $NAME >/dev/null 2>&1; RM=$?; echo "$(date +%s.%N | cut -c1-14) docker_rm_exit=$RM" >> $O/markers.txt']
    assert "m10_ts3_client.py" in S3.LAUNCHER3.read_text()


def _fake_proc(monkeypatch, entries):
    def opener(p, mode):
        class R:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self):
                return entries[p.split("/")[2]]
        return R()
    monkeypatch.setattr(SG, "os", types.SimpleNamespace(getpid=lambda: 999, listdir=lambda _: list(entries), path=os.path))
    monkeypatch.setattr(SG, "open", opener, raising=False)


def test_lifecycle_guard_sees_the_s2_and_s3_clients(monkeypatch):
    """Codex medium / Neon D5: the frozen markers miss m10_ts3_client.py and m10_ts2_client.py; the S3 adapter adds them (in its
    process only; the hash-pinned simguard file is unchanged) and does not match the orchestrator itself."""
    entries = {"101": b"python3.12\0/r/m10_ts3_client.py\0--env.type=robotwin\0", "102": b"python3.12\0/r/scale001_eval_recorder_m4.py\0x\0",
               "103": b"python3.12\0/r/m10_ts2_client.py\0x\0", "104": b"python3.12\0-B\0m10_ts3.py\0run_attempt3\0", "105": b"timeout\05400\0python\0"}
    _fake_proc(monkeypatch, entries)
    monkeypatch.setattr(SG, "CLIENT_MARKERS", FROZEN_MARKERS)
    assert SG._clients() == [102]                                         # before
    monkeypatch.setattr(SG, "CLIENT_MARKERS", tuple(dict.fromkeys(FROZEN_MARKERS + LA.S3_CLIENT_MARKERS)))
    assert SG._clients() == [101, 102, 103]                               # after
    assert SG.CLIENT_MARKERS[0] == FROZEN_MARKERS[0] and sha(ROOT / "scale001_m4_simguard.py").startswith("d61d58e8")


# ------------------------------------------------------------------ E: GPU accounting (fake clock at the process boundary)
Clock = F.Clock


def _adapter(tmp_path, monkeypatch, used, *, mode="timeout", wait_s=5, cleanup_s=10, cleanup_raises=None, clients=()):
    clock = Clock()
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text(json.dumps({"label": "prior", "wall_s": used}) + "\n")

    class Proc:
        pid = 4242

        def __init__(self, argv, env, **kw):
            self.argv, self.env = argv, env

        def communicate(self, timeout):
            if mode == "timeout":
                clock.sleep(timeout)
                raise subprocess.TimeoutExpired("evaluator", timeout)
            clock.sleep(100)
            self.returncode = 0

        def wait(self, timeout):
            clock.sleep(min(wait_s, timeout))
            if wait_s > timeout:
                raise subprocess.TimeoutExpired("launcher", timeout)

    def removed(name, wait_s=60):
        clock.sleep(cleanup_s)
        if cleanup_raises:
            raise cleanup_raises
        return True

    monkeypatch.setattr(LA, "subprocess", types.SimpleNamespace(Popen=Proc, PIPE=subprocess.PIPE, STDOUT=subprocess.STDOUT, TimeoutExpired=subprocess.TimeoutExpired))
    monkeypatch.setattr(LA, "time", clock)
    monkeypatch.setattr(os, "killpg", lambda *a: None)             # the fake process has no process group
    assert LA.claim(tmp_path / "attempt.claim")                    # the attempt context: the adapter runs only under this process's claim
    monkeypatch.setattr(SG, "busy", lambda: None)
    monkeypatch.setattr(SG, "ensure_removed", removed)
    monkeypatch.setattr(SG, "_clients", lambda: list(clients))
    monkeypatch.setattr(DRV, "LEDGER", str(ledger))
    monkeypatch.setattr(V, "OUT", str(tmp_path))
    monkeypatch.setattr(V, "_disk_refusal", lambda: None)
    return clock


def test_near_cap_admission_reserves_teardown(tmp_path):
    """Codex high: with 28,199.9 s used, a one-seed recovery passed admission (600 s worst) and could end above the cap."""
    ok = dict(footprint_gb=43.9, free_gb=26.0, storage_gb=0.0, need_gb=0.01, busy=None, libs_ok=True)
    assert S3.guard(28199.9, S3.launch_worst_s(1), **ok) is None                                   # the original admission
    assert S3.guard(28199.9, S3.launch_worst_s(1) + LA.TEARDOWN_RESERVE_S, **ok).startswith("GPU limit")


@pytest.mark.parametrize("wait_s,cleanup_s,clients", [(5, 10, ()), (61, 211, (7,))])     # normal teardown; slowest bounded teardown
def test_a_process_timeout_at_the_cap_boundary_ends_within_the_cap(tmp_path, monkeypatch, wait_s, cleanup_s, clients):
    """Codex high: the frozen driver gave the launch cap - used and then added teardown (28,815 s). Admitted at the boundary, the
    adapter's timeout leaves the reserve; the bounded teardown (60 s wait, 211 s removal, 60 s client wait) stays inside it."""
    used = 28800 - S3.launch_worst_s() - LA.TEARDOWN_RESERVE_S
    _adapter(tmp_path, monkeypatch, used, wait_s=wait_s, cleanup_s=cleanup_s, clients=clients)
    timeout = min(5400, 28800 - used - LA.TEARDOWN_RESERVE_S)
    r = LA.run_process(V, "ts3r3_A1", S3.plans("A", 0), timeout, "ts3", claim=tmp_path / "attempt.claim")
    assert r["rc"] == "timeout" and DRV.gpu_used_s() <= 28800 and r["wall_s"] <= timeout + LA.TEARDOWN_RESERVE_S
    assert (r["cleanup"]["clients_left"] == list(clients))


def test_the_frozen_driver_overshoots_the_cap_before(tmp_path, monkeypatch):
    """Before: the frozen driver's run_process at the same boundary (timeout = cap - used) ends above the cap."""
    used = 28800 - S3.launch_worst_s()
    clock = _adapter(tmp_path, monkeypatch, used)
    monkeypatch.setattr(V, "subprocess", LA.subprocess)
    monkeypatch.setattr(V, "time", clock)
    monkeypatch.setattr(V, "os", types.SimpleNamespace(environ={}, path=os.path, killpg=lambda *a: None))
    V.run_process("ts3r3_A1", S3.plans("A", 0), min(5400, 28800 - used), "ts3")
    assert DRV.gpu_used_s() == 28800 + 15


def test_a_cleanup_exception_is_charged_and_returned(tmp_path, monkeypatch):
    """Codex high: the frozen driver lost the elapsed time when cleanup raised; the adapter charges it and returns the failure."""
    _adapter(tmp_path, monkeypatch, 1000.0, mode="normal", cleanup_raises=subprocess.TimeoutExpired("docker rm", 120))
    r = LA.run_process(V, "ts3r3_A1", S3.plans("A", 0), 5400, "ts3", claim=tmp_path / "attempt.claim")
    assert r["rc"] == 0 and r["cleanup"]["error"].startswith("TimeoutExpired") and DRV.gpu_used_s() == 1000.0 + 110.0
    labels = [json.loads(x)["label"] for x in (tmp_path / "ledger.jsonl").read_text().splitlines()]
    assert labels == ["prior", "ts3r3_A1"]


def test_the_frozen_driver_loses_the_time_when_cleanup_raises_before(tmp_path, monkeypatch):
    clock = _adapter(tmp_path, monkeypatch, 1000.0, mode="normal", cleanup_raises=subprocess.TimeoutExpired("docker rm", 120))
    monkeypatch.setattr(V, "subprocess", LA.subprocess)
    monkeypatch.setattr(V, "time", clock)
    with pytest.raises(subprocess.TimeoutExpired):
        V.run_process("ts3r3_A1", S3.plans("A", 0), 5400, "ts3")
    assert DRV.gpu_used_s() == 1000.0


def test_a_failed_cleanup_is_on_the_run_record_and_stops_the_attempt(tmp_path, monkeypatch):
    """Neon D5: the frozen driver's sys.exit left the failed launch out of log["steps"]. Through _launches3, the launch is on the
    record before its process starts, its cleanup failure is recorded, the time is charged and the attempt stops."""
    _adapter(tmp_path, monkeypatch, 1254.8, mode="normal", cleanup_raises=RuntimeError("docker unreachable"))
    for k, v in {"RUNS": tmp_path, "WORK": tmp_path, "RUN_RECORD3": tmp_path / "run3.json", "LEDGER": Path(DRV.LEDGER), "CLAIM3": tmp_path / "attempt.claim"}.items():
        monkeypatch.setattr(S3, k, v)
    monkeypatch.setattr(S3, "_measure", lambda *a: (DRV.gpu_used_s(), 43.751, 26.4, 0.0, None, True))
    Vx = types.SimpleNamespace(**{k: getattr(V, k) for k in ("ENV_EXTRA", "INSTR", "EP_WORST_S", "CFG", "LAUNCHER", "TASK", "_disk_refusal")},
                               OUT=str(tmp_path), V3=None, CLIENT_TIMEOUT_S=5400)
    log = {"end": "running", "steps": [], "recoveries": []}
    S3._launches3(Vx, log)
    rec = json.loads((tmp_path / "run3.json").read_text())
    assert log["end"].startswith("stopped after ts3r3_A1: cleanup failure") and rec["steps"][0]["cleanup"]["error"].startswith("RuntimeError")
    assert rec["steps"][0]["phase"] == "classified" and rec["gpu_used_s"] == round(1254.8 + 110.0, 1)


def test_historical_gpu_seconds_are_counted_once():
    prior = S3.TS.jl(S3.ATTEMPT2_LEDGER_FILE)
    assert [e["wall_s"] for e in prior] == [712.5, 173.5, 368.8] and len({e["label"] for e in prior}) == 3
    assert S3.manifest_attempt3()["remaining"]["gpu_s"] == 27545.2          # from the frozen attempt-2 ledger file, not the live ledger


def test_before_attempt3_the_ledger_is_exactly_attempts_1_and_2(monkeypatch):
    """Pre-execution behaviour, isolated from the live ledger: with the ledger as attempt 2 left it, the historical 1,254.8 s is the
    whole use and attempt2_check() sees exactly attempts 1 and 2."""
    monkeypatch.setattr(S3, "LEDGER", S3.ATTEMPT2_LEDGER_FILE)
    assert round(S3.gpu_used_s(), 1) == 1254.8 and S3.attempt2_check()["ledger_is_attempts_1_and_2"] is True


def test_the_ledger_after_attempt3_keeps_the_history_once_and_charges_each_launch_once():
    """Durable accounting invariant on the committed records of the attempt-3 run (turn 96): the three historical entries come
    first, unchanged; every label occurs once; each attempt-3 entry is exactly the charge its run-record step committed; and
    the live ledger, where present, still starts with the same history and never repeats a label."""
    prior = S3.TS.jl(S3.ATTEMPT2_LEDGER_FILE)
    after = S3.TS.jl(S3.DOCS / "attempt3/gpu_ledger_s3_after_attempt3.jsonl")
    run = json.loads((S3.DOCS / "attempt3/run_record.json").read_text())
    assert after[:3] == prior and len({e["label"] for e in after}) == len(after) == 3 + len(run["steps"])
    assert [(e["label"], e["wall_s"]) for e in after[3:]] == [(s["step"], s["wall_s"]) for s in run["steps"]]
    assert [s["step"] for s in run["steps"]] == [S3.label(a, b, 3) for a, b in S3.ORDER] and run["recoveries"] == []
    assert round(sum(e["wall_s"] for e in after), 1) == run["gpu_used_s"] <= S3.GPU_CAP_H * 3600
    live = S3.TS.jl(S3.LEDGER)
    if live:                                                       # absent on a machine without the experiment data
        assert live[:3] == prior and len({e["label"] for e in live}) == len(live)


# ------------------------------------------------------------------ F: atomic run-once claims
def test_launches_never_overlap_and_a_label_is_never_reused(tmp_path, monkeypatch):
    """Codex medium (40de819): two threads through the frozen driver both reached the subprocess boundary for one label.
    Codex re-audit (e4e7bcf): two direct adapter calls with DIFFERENT labels both started. Now the adapter runs only under the
    attempt claim and holds its lock for the whole launch: a second launch, same or different label, is refused while one runs;
    afterwards the used label is refused by its folder claim."""
    entered, inside, release = [], threading.Event(), threading.Event()

    class Proc:
        pid = 1

        def __init__(self, argv, **kw):
            entered.append(argv[1])

        def communicate(self, timeout):
            inside.set()
            assert release.wait(10)
            self.returncode = 0

    _adapter(tmp_path, monkeypatch, 0.0)
    monkeypatch.setattr(LA, "subprocess", types.SimpleNamespace(Popen=Proc, PIPE=subprocess.PIPE, STDOUT=subprocess.STDOUT, TimeoutExpired=subprocess.TimeoutExpired))
    claim, out = tmp_path / "attempt.claim", []
    th = threading.Thread(target=lambda: out.append(LA.run_process(V, "ts3r3_A1", S3.plans("A", 0), 10, "ts3", claim=claim)))
    th.start()
    assert inside.wait(10)
    during = [LA.run_process(V, lab, S3.plans(lab[6], 0), 10, "ts3", claim=claim) for lab in ("ts3r3_A1", "ts3r3_B1")]
    release.set()
    th.join()
    assert entered == ["ts3r3_A1"] and "refused" not in out[0] and all("launch lock held" in r["refused"] for r in during)
    assert "labels are never reused" in LA.run_process(V, "ts3r3_A1", S3.plans("A", 0), 10, "ts3", claim=claim)["refused"]
    assert not (tmp_path / "ts3r3_B1").exists()


def test_the_adapter_refuses_any_call_outside_the_claimed_attempt(tmp_path, monkeypatch):
    """Direct adapter invocation is not a supported path (Codex re-audit E): no claim, a missing claim, or a claim created by
    another process is refused before the busy check, the label claim or any process."""
    _adapter(tmp_path, monkeypatch, 0.0)
    monkeypatch.setattr(SG, "busy", lambda: pytest.fail("reached the busy check"))
    other = tmp_path / "other.claim"
    other.write_text(json.dumps({"pid": os.getpid() + 1, "t": 0}) + "\n")
    for claim in (None, tmp_path / "absent.claim", other):
        r = LA.run_process(V, "ts3r3_A1", S3.plans("A", 0), 10, "ts3", **({"claim": claim} if claim else {}))
        assert "outside the claimed attempt" in r["refused"]
    assert not (tmp_path / "ts3r3_A1").exists() and DRV.gpu_used_s() == 0.0


def test_a_backward_clock_adjustment_never_makes_a_negative_charge(tmp_path, monkeypatch):
    """Codex re-audit: the adapter measured elapsed time with time.time(), so a system clock set back 125 s during a 100 s launch
    charged -15 s. Elapsed time is monotonic now; the wall-clock timestamps are kept apart for provenance."""
    clock = _adapter(tmp_path, monkeypatch, 1000.0, mode="normal")
    monkeypatch.setattr(SG, "ensure_removed", lambda name, wait_s=60: clock.adjust(-125.0) or clock.sleep(10) or True)
    r = LA.run_process(V, "ts3r3_A1", S3.plans("A", 0), 5400, "ts3", claim=tmp_path / "attempt.claim")
    assert r["wall_s"] == 110.0 and DRV.gpu_used_s() == 1110.0 and r["t_end_wall"] < r["t_start_wall"]


def test_two_concurrent_attempt_claims_cannot_both_win(tmp_path, monkeypatch):
    claim, gate, won = tmp_path / "attempt3.claim", threading.Barrier(8, timeout=10), []

    def go():
        gate.wait()
        won.append(LA.claim(claim))

    ts = [threading.Thread(target=go) for _ in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert won.count(True) == 1 and claim.exists()
    monkeypatch.setattr(S3, "CLAIM3", claim)
    monkeypatch.setattr(S3, "refusal_attempt3", lambda: None)
    with pytest.raises(SystemExit, match="claimed by another invocation"):
        S3.run_attempt3()
    monkeypatch.undo()
    monkeypatch.setattr(S3, "CLAIM3", claim)
    monkeypatch.setattr(S3, "AUTH3", tmp_path / "a.json")
    monkeypatch.setattr(S3, "manifest_attempt3", lambda: {"m": 1})
    (tmp_path / "a.json").write_text(json.dumps({"authorized": True, "authorized_by": "user (test)", "manifest": {"m": 1}}))
    assert S3.refusal_attempt3() == "S3 attempt 3 has already run; it runs once"     # a kept claim refuses sequentially too


# ------------------------------------------------------------------ G: manifest
def test_manifest_recovery_metadata_and_bindings():
    m2, m3 = S3.manifest_attempt2(), S3.manifest_attempt3()
    assert "reruns" not in m3["caps"] and m3["caps"]["official_outcome_reruns"] == 0 and m3["caps"]["conditional_infrastructure_recovery_launches_max"] == 1
    assert m3["recovery"]["max_conditional_infrastructure_recovery_launches"] == 1 and m3["recovery"]["official_outcome_reruns"] == 0
    assert m3["recovery"]["watchdog_timeouts_recovered"] is False and m3["recovery"]["amendment_sha256"] == sha(S3.AMENDMENT1)
    assert {k: sha(ROOT / k) for k in S3.OUTCOME_MODULES} == {k: m3["modules_sha256"][k] for k in S3.OUTCOME_MODULES}
    assert m3["files_sha256"]["docs/scale001/m10/turn_switch/s3/run_ts3r3.sh"] == sha(S3.LAUNCHER3)
    assert "docs/scale001/m10/turn_switch/s3/run_ts3.sh" not in m3["files_sha256"] and m3["launch"]["teardown_reserve_s"] == 360
    assert [m3["plans"][x] for x in m3["order"]] == [m2["plans"][x] for x in m2["order"]] and m3["seeds"] == S3.SEEDS
    for k in ("arms", "episode_steps", "calling", "policy", "decision_rule", "task"):
        assert m3[k] == m2[k], k
    assert m3["remaining"] == {"gpu_s": 27545.2, "storage_gb": 0.699619, "launches": 8, "recovery_launches": 1, "generator_runs": 0}
    on_disk = json.loads((S3.DOCS / "manifest_s3_attempt3.json").read_text())
    assert on_disk == m3, "regenerate manifest_s3_attempt3.json"


def test_historical_manifests_and_consumed_authorizations_are_unchanged():
    """The attempt-1 and attempt-2 manifests and the consumed authorizations that repeat them are untouched by the remediation."""
    assert sha(S3.DOCS / "manifest_s3_attempt2.json").startswith("dc3958cd")
    for n, m in (("1", "manifest_s3.json"), ("2", "manifest_s3_attempt2.json")):
        a = json.loads((S3.TS.DOCS / f"authorizations/s3_authorization_attempt{n}_consumed.json").read_text())
        assert a["manifest"] == json.loads((S3.DOCS / m).read_text()), n


def test_attempt3_refuses_without_authorization(tmp_path, monkeypatch):
    """Pre-execution behaviour on isolated paths (the live claim exists since attempt 3 ran, turn 96)."""
    for k, v in (("AUTH3", "none.json"), ("CLAIM3", "attempt3.claim"), ("RUN_RECORD3", "run_attempt3.json")):
        monkeypatch.setattr(S3, k, tmp_path / v)
    assert S3.refusal_attempt3() == "no S3 attempt-3 authorization from the user"
    with pytest.raises(SystemExit):
        S3.run_attempt3()
    assert not S3.AUTH3.exists() and not S3.CLAIM3.exists() and not S3.RUN_RECORD3.exists()


def test_attempt3_runs_once_even_with_its_own_authorization(tmp_path, monkeypatch):
    """Run-once invariant. The consumed authorization still names the live manifest, so the ONLY thing refusing a second
    execution is the evidence that the attempt ran. Each of the three traces alone is enough: the claim, the run record, a
    launch folder. (refusal_attempt3() only; run_attempt3 is never called with a matching authorization.)"""
    consumed = S3.DOCS.parent / "authorizations/s3_authorization_attempt3_consumed.json"
    monkeypatch.setattr(S3, "AUTH3", consumed)
    manifest = S3.manifest_attempt3()
    assert json.loads(consumed.read_text())["manifest"] == json.loads(json.dumps(manifest, default=str))
    once = "S3 attempt 3 has already run; it runs once"
    if S3.RUN_RECORD3.exists():                                    # the live state after turn 96 (absent without the experiment data)
        assert S3.CLAIM3.exists() and S3.refusal_attempt3() == once
    monkeypatch.setattr(S3, "manifest_attempt3", lambda: manifest)  # the manifest names the real claim path; the traces below are isolated
    for trace in ("claim", "record", "folder"):
        root = tmp_path / trace
        (root / "runs").mkdir(parents=True)
        monkeypatch.setattr(S3, "CLAIM3", root / "attempt3.claim")
        monkeypatch.setattr(S3, "RUN_RECORD3", root / "run_attempt3.json")
        monkeypatch.setattr(S3, "RUNS", root / "runs")
        assert S3.refusal_attempt3() != once                       # no trace: the run-once rule is not what refuses here
        {"claim": lambda: S3.CLAIM3.write_text("{}"), "record": lambda: S3.RUN_RECORD3.write_text("{}"),
         "folder": lambda: (S3.RUNS / "ts3r3_B2_x").mkdir()}[trace]()
        assert S3.refusal_attempt3() == once


# ------------------------------------------------------------------ real integration paths (policy interpreter: numpy, lerobot)
def _drive(script, *args):
    p = subprocess.run([str(PY), "-B", str(ROOT / "tests" / script), *map(str, args)], capture_output=True, text=True, timeout=600, cwd=str(ROOT),
                       env={**ENV, "PYTHONPATH": f"{ROOT}:{ROOT / 'src'}"})
    assert p.returncode == 0, p.stderr[-2000:]
    return json.loads(p.stdout.strip().splitlines()[-1])


def test_effective_configuration_through_the_real_adapter_at_every_boundary(tmp_path):
    """Attempt 3 through the REAL configure()/_measure() (library check), the REAL S3 adapter (claims, environment, timeout, ledger),
    classifier, run record and finish; only Popen, the clock and docker removal are substitutes."""
    prior = 1254.8
    r = _drive("m10_ts3_effective_drive.py", tmp_path / "clean", "run_attempt3")
    launches = [s for s in r["seen"] if s["kind"] == "launch"]
    assert r["log"]["end"] == "complete" and [s["label"] for s in launches] == [S3.label(a, b, 3) for a, b in S3.ORDER]
    used = prior
    for s, (arm, b) in zip(launches, S3.ORDER):
        assert s["LAUNCHER"] == str(S3.LAUNCHER3) and s["client_ts3"] and s["INSTR"] == s["MANIFEST"] == str(S3.INSTR), s
        assert s["LEDGER"] == s["DRV_LEDGER"] == r["ledger"] and s["CAP_S"] == s["DRV_CAP_S"] == 28800 and s["episode_steps"] == 1200, s
        assert s["program"] == s["capability_source"] == str(S3.PROGRAM[arm]) and s["plan_programs"] == [s["program"]] and s["seeds"] == S3.BLOCKS[b], s
        assert s["program_sha256"] == (S3.V3_SHA256 if arm == "B" else sha(S3.ABSTAIN)) and s["claimed_before_popen"], s
        assert s["used_s"] == used and s["timeout_s"] == min(5400, 28800 - used - 360) and s["deadline_minus_t0"] == s["timeout_s"] - 300, s
        used += 3000.0
    assert r["s3_ledger_s"] == used and not r["s1_ledger_written"] and r["claim"]
    assert r["arm_seeds"] == {"A": list(map(str, S3.SEEDS)), "B": list(map(str, S3.SEEDS))} and r["finish"]["execution_complete"]
    assert all(s["classification"]["state"] == "complete" for s in r["run_record"]["steps"])


def test_one_recovery_through_the_real_adapter(tmp_path):
    r = _drive("m10_ts3_effective_drive.py", tmp_path / "x", "run_attempt3", "ts3r3_B2:4")
    launches = [s for s in r["seen"] if s["kind"] == "launch"]
    assert r["log"]["end"] == "complete" and [s["label"] for s in launches][2:4] == ["ts3r3_B2", "ts3r3_B2_x"]
    x = launches[3]
    assert x["seeds"] == S3.BLOCKS[1][4:] and x["program_sha256"] == S3.V3_SHA256 and x["LAUNCHER"] == str(S3.LAUNCHER3) and x["claimed_before_popen"]
    assert r["log"]["recoveries"] == [{"failed": "ts3r3_B2", "recovery": "ts3r3_B2_x", "retried_seed": 14114, "seeds": S3.BLOCKS[1][4:]}]
    assert r["arm_seeds"]["B"] == list(map(str, S3.SEEDS)) and "ts3r3_B2_x" in r["finish"]["admitted"]
    assert [(e["seed"], e["status"]) for e in r["finish"]["not_official"]] == [(14114, "interrupted")] + [(s, "unstarted") for s in S3.BLOCKS[1][5:]]
    assert launches[-1]["timeout_s"] == 28800 - launches[-1]["used_s"] - 360            # the last launch's timeout keeps the reserve


@pytest.mark.parametrize("fails,end", [(("ts3r3_B2:4", "ts3r3_B2_x:0"), "stopped after ts3r3_B2_x: infrastructure failure"),
                                       (("ts3r3_A1:0", "ts3r3_B3:2"), "stopped after ts3r3_B3: infrastructure failure")])
def test_a_repeated_failure_stops_and_only_one_recovery_runs(tmp_path, fails, end):
    r = _drive("m10_ts3_effective_drive.py", tmp_path / "x", "run_attempt3", *fails)
    assert r["log"]["end"].startswith(end) and len(r["log"]["recoveries"]) == 1, r["log"]["end"]
    assert r["log"]["end"].endswith("(no further recovery)" if "_x" in fails[1] else "(the one recovery launch was already used)")
    assert not any(s["label"].endswith("_x") and s["label"] != r["log"]["recoveries"][0]["recovery"] for s in r["seen"] if s["kind"] == "launch")


@pytest.mark.parametrize("case,state,statuses,rerun", [
    ("nonterminal", "engineering", ["interrupted", "unstarted"], [14100, 14101]),
    ("server_success", "stop", ["ambiguous", "unstarted"], []),
    ("acknowledged_then_timeout", "engineering", ["official_success", "unstarted"], [14101])])
def test_real_recorder_and_server_handlers_with_a_lost_reply(tmp_path, case, state, statuses, rerun):
    """Codex critical, reproduced with the real recorder stack and lerobot's request handlers: a server-side success before a lost
    reply is never retried; a lost reply after a non-terminal step is; a success the client received is kept."""
    r = _drive("m10_ts3_record_drive.py", tmp_path, case)
    assert (r["state"], r["statuses"], r["rerun"]) == (state, statuses, rerun), r
    assert r["client_failed"]


# ------------------------------------------------------------------ turn 94: Codex's re-audit of e4e7bcf (strict evidence, execution state,
# evidence binding, monotonic charge, attempt context). The cases are docs/.../remediation/cases_r2.py; the required behaviour
# of each is falsify_r2.EXPECT (the same table the before/after evidence uses).
REMEDIATION = ROOT / "docs/scale001/m10/turn_switch/s3/remediation"
sys.path.insert(0, str(REMEDIATION))
import cases_r2 as R2  # noqa: E402
import falsify_r2 as FR2  # noqa: E402


@pytest.fixture(scope="module")
def reaudit():
    p = subprocess.run([sys.executable, "-B", str(REMEDIATION / "cases_r2.py")], capture_output=True, text=True, timeout=600, cwd=ROOT,
                       env={**ENV, "PYTHONPATH": os.pathsep.join([str(ROOT), str(ROOT / "tests"), str(ROOT / "src")])})
    assert p.returncode == 0, p.stderr[-2000:]
    return json.loads(p.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("case", list(FR2.EXPECT))
def test_every_reaudit_case_and_control_behaves_as_required(reaudit, case):
    want = FR2.EXPECT[case][0]
    assert FR2.has(reaudit[case], want), (want, reaudit[case])


def test_the_run_record_commits_each_phase_and_starts_running(tmp_path):
    """B: the record is "running" with execution_complete False from before the first launch; a step is "intent" when the process
    boundary is reached (the pre-launch save alone admits nothing); after the run every step is "classified" with its identity,
    return code, cleanup, charge, classification and evidence hashes, and only then is the terminal record written."""
    seen = []
    with R2.attempt({"ts3r3_B2": 4}, hook=lambda lab, d: seen.append((lab, json.loads(S3.RUN_RECORD3.read_text())))) as X:
        X.run()
        rec, fin = X.record(), X.finish()
        mid = seen[3][1]                                               # inside the recovery launch's process start
        assert seen[3][0] == "ts3r3_B2_x" and mid["end"] == "running" and mid["execution_complete"] is False and "terminal" not in mid
        assert [s["phase"] for s in mid["steps"]] == ["classified"] * 3 + ["intent"] and S3.completion(mid) == "the run ended 'running'"
        assert S3.admitted(mid)[1][-1]["why"].startswith("no committed process outcome (phase 'intent'")
        assert S3.unrecorded_gpu_bound_s(mid) == 5400 + LA.TEARDOWN_RESERVE_S and S3.unrecorded_gpu_bound_s(rec) == 0
        assert rec["end"] == "complete" and rec["execution_complete"] is True and rec["terminal"]["end"] == "complete"
        for s in rec["steps"]:
            arm = s["step"][6]
            assert s["phase"] == "classified" and s["arm"] == arm and s["program"] == str(S3.PROGRAM[arm]) and s["program_sha256"] == sha(S3.PROGRAM[arm])
            assert s["pid"] == 4242 and s["t_start_wall"] <= s["t_end_wall"] and s["wall_s"] > 0 and s["rc"] in (0, 1) and s["cleanup"] == F.DONE
            assert s["evidence"] == OC.evidence(X.runs / s["step"]) and {"eval.log", "markers.txt", "record/episodes.jsonl", "record/events.jsonl"} <= set(s["evidence"])
        assert fin["execution_complete"] and fin["category"] == "improvement_supported" and fin["admitted"] == 9


def test_a_review_required_result_never_reports_a_statistical_category(tmp_path, monkeypatch):
    """C: with all 40 pairs present (12 gained, 0 lost: the frozen rule says improvement_supported), any reason for review withholds
    the category. The frozen decision() itself is unchanged: its counts, intervals and p value are still reported."""
    with R2.attempt() as X:
        X.run()
        assert X.finish()["category"] == "improvement_supported"
        rec = X.record()
        for change in (lambda r: r.update(end="stopped after ts3r3_A4: review"), lambda r: r.pop("terminal"), lambda r: r.update(execution_complete=False),
                       lambda r: r["steps"][7]["classification"].update(state="stop")):
            bad = json.loads(json.dumps(rec))
            change(bad)
            X.write(bad)
            d = S3.finish()
            assert d["decision"]["category"] == "incomplete" and d["decision"]["verdict_withheld"] and d["execution_complete"] is False
            assert d["decision"]["gained"] == (12 if d["decision"]["valid_pairs"] == 40 else 9) and d["decision"]["mcnemar_exact_p"] is not None
        (X.runs / "ts3r3_B9").mkdir()                              # an output folder the record does not account for
        X.write(rec)
        d = S3.finish()
        assert d["decision"]["valid_pairs"] == 40 and d["decision"]["category"] == "incomplete" and d["unadmitted_outputs"] == ["ts3r3_B9"]
    assert S3.decision([{"seed": s, "valid": True, "a": i >= 12, "b": True} for i, s in enumerate(S3.SEEDS)])["category"] == "improvement_supported"


def test_evidence_binding_covers_what_decides_outcomes_and_ignores_frames(tmp_path):
    plan = S3.plans("B", 0)
    F.launch(tmp_path / "L", plan, INS, ["success"] * 10)
    (tmp_path / "L/cap/ep00_x").mkdir(parents=True)
    (tmp_path / "L/cap/ep00_x/state.json").write_text("{}")
    (tmp_path / "L/rt").mkdir()
    (tmp_path / "L/rt/rt_turn_switch_seed14100_ep00.jsonl").write_text("{}\n")
    e = OC.evidence(tmp_path / "L")
    assert {"cap/ep00_x/state.json", "rt/rt_turn_switch_seed14100_ep00.jsonl", "record/ep00_seed14100/steps.jsonl", "privileged/priv_turn_switch_seed14100_ep00.jsonl"} <= set(e)
    (tmp_path / "L/record/ep00_seed14100/frames").mkdir()
    (tmp_path / "L/record/ep00_seed14100/frames/s1_head_camera.jpg").write_bytes(b"x")
    (tmp_path / "L/server.log").write_text("later line\n")
    assert OC.evidence(tmp_path / "L") == e                           # frames and the samplers' / server's text files are not outcome evidence
    (tmp_path / "L/cap/ep00_x/state.json").write_text('{"a": 1}')
    assert OC.evidence(tmp_path / "L") != e


# ------------------------------------------------------------------ turn 95 (Codex re-audit of 33db085): terminal execution record and
# one evidence snapshot. Cases: docs/.../remediation/cases_r3.py; required behaviour: falsify_r3.EXPECT (the before/after table).
import falsify_r3 as FR3  # noqa: E402


@pytest.fixture(scope="module")
def reaudit3():
    p = subprocess.run([sys.executable, "-B", str(REMEDIATION / "cases_r3.py")], capture_output=True, text=True, timeout=600, cwd=ROOT,
                       env={**ENV, "PYTHONPATH": os.pathsep.join([str(ROOT), str(ROOT / "tests"), str(ROOT / "src")])})
    assert p.returncode == 0, p.stderr[-2000:]
    return json.loads(p.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("case", list(FR3.EXPECT))
def test_terminal_record_and_snapshot_reaudit_cases(reaudit3, case):
    want = FR3.EXPECT[case][0]
    assert FR3.has(reaudit3[case], want), (case, reaudit3[case])
    assert set(reaudit3) - {"modules"} == set(FR3.EXPECT)


def _good_step(tmp_path):
    plan = S3.plans("A", 0)
    F.launch(tmp_path / "ts3r3_A1", plan, INS, ["success"] * 10)
    return F.step(S3, tmp_path, "ts3r3_A1", "A", plan)


STEP_CHANGES = {
    "label unhashable": lambda s: s.update(step=[]), "label empty": lambda s: s.update(step=""), "label a number": lambda s: s.update(step=7),
    "unknown phase": lambda s: s.update(phase="done"), "arm": lambda s: s.update(arm="C"), "seeds not integers": lambda s: s.update(seeds=["14100"]),
    "seeds Boolean": lambda s: s.update(seeds=[True]), "recovery parent a list": lambda s: s.update(recovery_of=[]), "program hash": lambda s: s.update(program_sha256="abc"),
    "timeout a string": lambda s: s.update(timeout_s="5400"), "timeout zero": lambda s: s.update(timeout_s=0), "timeout missing": lambda s: s.pop("timeout_s"),
    "reserve negative": lambda s: s.update(teardown_reserve_s=-1), "intent time missing": lambda s: s.pop("t_intent_wall"),
    "pid missing": lambda s: s.pop("pid"), "pid Boolean": lambda s: s.update(pid=True), "pid a string": lambda s: s.update(pid="4242"),
    "start time missing": lambda s: s.pop("t_start_wall"), "end time a string": lambda s: s.update(t_end_wall="later"),
    "wall a string": lambda s: s.update(wall_s="100"), "wall Boolean": lambda s: s.update(wall_s=True), "wall negative": lambda s: s.update(wall_s=-1.0),
    "wall not finite": lambda s: s.update(wall_s=float("nan")), "return code a float": lambda s: s.update(rc=0.0), "return code Boolean": lambda s: s.update(rc=False),
    "cleanup a list": lambda s: s.update(cleanup=[]), "charge total missing": lambda s: s.pop("gpu_used_s"), "storage a string": lambda s: s.update(storage_gb="0.1"),
    "classification state": lambda s: s["classification"].update(state="fine"), "evidence empty": lambda s: s.update(evidence={}),
    "evidence value not a hash": lambda s: s["evidence"].update({"eval.log": 5}),
}


@pytest.mark.parametrize("name", list(STEP_CHANGES))
def test_a_malformed_step_record_is_rejected_without_raising(tmp_path, monkeypatch, name):
    s = _good_step(tmp_path)
    assert S3.step_problem(s) is None and S3.record_problem(F.run_record([s], end="stopped after ts3r3_A1: review")) is None
    STEP_CHANGES[name](s)
    assert S3.step_problem(s)
    run = F.run_record([s], end="stopped after ts3r3_A1: review")
    assert S3.record_problem(run) and S3.completion(run)           # neither raises
    r = _finish(tmp_path, monkeypatch, run)
    assert r["admitted"] == [] and r["decision"]["category"] == "incomplete" and r["execution_complete"] is False and r["decision"]["valid_pairs"] == 0


def test_each_phase_requires_exactly_what_the_launch_commits_at_that_phase(tmp_path):
    s = _good_step(tmp_path)
    intent = {k: s[k] for k in ("step", "arm", "seeds", "recovery_of", "program", "program_sha256", "timeout_s", "teardown_reserve_s", "t_intent_wall")}
    assert S3.step_problem({**intent, "phase": "intent"}) is None
    assert S3.step_problem({**intent, "phase": "refused", "refused": "busy"}) is None and S3.step_problem({**intent, "phase": "refused"})
    assert S3.step_problem({**intent, "phase": "started"}) and S3.step_problem({**intent, "phase": "started", "pid": 4242, "t_start_wall": 1.0}) is None
    ended = {k: v for k, v in s.items() if k not in ("classification", "evidence")}
    assert S3.step_problem({**ended, "phase": "ended"}) is None and S3.step_problem({**ended, "phase": "classified"})
    assert S3.step_problem({**s, "rc": "timeout"}) is None            # the adapter's watchdog return code is a string
    assert S3.step_problem({**s, "t_end_wall": s["t_start_wall"] - 125}) is None   # the wall clock may step backwards; the charge is monotonic
    assert S3.step_problem(None) and S3.step_problem([]) and S3.record_problem(None) and S3.record_problem([])


TERMINAL_CHANGES = {
    "empty terminal": lambda r: r.update(terminal={}), "terminal a list": lambda r: r.update(terminal=[]), "terminal missing": lambda r: r.pop("terminal"),
    "terminal end differs": lambda r: r["terminal"].update(end="stopped for review"), "terminal end a number": lambda r: r["terminal"].update(end=1),
    "terminal time missing": lambda r: r["terminal"].pop("t_wall"), "terminal time a string": lambda r: r["terminal"].update(t_wall="now"),
    "end reason a list": lambda r: r.update(end=["complete"]), "execution_complete a string": lambda r: r.update(execution_complete="true"),
    "execution_complete false although the steps are complete": lambda r: r.update(execution_complete=False),
    "stopped end reason with execution_complete true": lambda r: (r.update(end="stopped after ts3r3_A4: review"), r["terminal"].update(end="stopped after ts3r3_A4: review")),
    "steps not a list": lambda r: r.update(steps={}), "a step row that is not an object": lambda r: r["steps"].append(3),
    "duplicate label": lambda r: r["steps"].append(dict(r["steps"][0])), "recoveries not a list": lambda r: r.update(recoveries=None),
    "recovery row malformed": lambda r: r["recoveries"].append({"failed": [], "recovery": {}}),
}


@pytest.mark.parametrize("name", list(TERMINAL_CHANGES))
def test_an_invalid_terminal_record_withholds_the_verdict_and_keeps_validated_outcomes(tmp_path, monkeypatch, name):
    ends = {lab: (["failure"] * 3 + ["success"] * 7 if lab[6] == "A" else ["success"] * 10) for lab in ALL}
    run = F.run_record(_launches(tmp_path, ends))
    assert S3.record_problem(run) is None
    good = _finish(tmp_path, monkeypatch, run)
    assert good["decision"]["category"] == "improvement_supported" and good["execution_complete"] is True
    TERMINAL_CHANGES[name](run)
    assert S3.record_problem(run)
    r = _finish(tmp_path, monkeypatch, run)
    assert r["decision"]["category"] == "incomplete" and r["decision"]["verdict_withheld"] and r["execution_complete"] is False
    if name not in ("steps not a list", "duplicate label"):          # the launches themselves still verify: their outcomes are kept
        assert r["decision"]["valid_pairs"] == 40 and r["decision"]["gained"] == 12 and len(r["admitted"]) == 8


def test_collection_never_reopens_evidence_after_the_snapshot(tmp_path, monkeypatch):
    """The consistency invariant, directly: each launch folder is DELETED the moment its snapshot has been read. Hash verification,
    classification and every metric are still produced, identical to an undisturbed collection: nothing is read from disk again."""
    ends = {lab: (["failure"] * 3 + ["success"] * 7 if lab[6] == "A" else ["success"] * 10) for lab in ALL}
    run = F.run_record(_launches(tmp_path, ends))
    good = _finish(tmp_path, monkeypatch, run)
    records = json.loads((tmp_path / "result.json").read_text())
    real, taken = OC.Snapshot.__init__, []

    def init(self, d):
        real(self, d)
        taken.append(Path(d).name)
        shutil.rmtree(d)

    monkeypatch.setattr(OC.Snapshot, "__init__", init)
    r = S3.finish()
    assert sorted(taken) == sorted(ALL) and not any((tmp_path / lab).exists() for lab in ALL)      # one snapshot per launch
    after = json.loads((tmp_path / "result.json").read_text())
    assert r["decision"] == good["decision"] and r["decision"]["category"] == "improvement_supported" and r["rejected"] == []
    assert after["A"] == records["A"] and after["B"] == records["B"] and len(after["B"]) == 40


def test_the_snapshot_hashes_classifies_and_reads_the_same_bytes(tmp_path):
    plan = S3.plans("B", 0)
    d = tmp_path / "L"
    F.launch(d, plan, INS, ["success"] * 10)
    snap = OC.Snapshot(d)
    before = OC.classify(d, plan, INS, {"rc": 0, "cleanup": F.DONE})
    R2.edit(d / "record/episodes.jsonl", lambda a: [{**x, "success_signal_seen": False} for x in a])
    (d / "eval.log").write_text(F.TB)
    assert snap.hashes() != OC.evidence(d) and OC.classify(d, plan, INS, {"rc": 0, "cleanup": F.DONE})["state"] == "stop"
    assert OC.classify(snap, plan, INS, {"rc": 0, "cleanup": F.DONE}) == before and before["state"] == "complete"   # the snapshot is unaffected
    assert OC.load(snap)["episodes"][0]["success_signal_seen"] is True and snap.get(d / "missing.jsonl") is None
