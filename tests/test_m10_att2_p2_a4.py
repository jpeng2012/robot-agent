"""ATT2-P2 attempt-4 runner (Amendment 1): CPU tests with fake processes, a fake clock, the P2 fake world and the recorded
attempt-3 rows. No simulator, no GPU, no policy server; nothing here starts a worker process."""
import copy
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
P2 = ROOT / "docs/scale001/m10/ddce/att2/p2"
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(P2 / "attempt4"))
import a4_run as A  # noqa: E402
import test_m10_att2_p2_deferred as DT  # noqa: E402
from test_m10_att2_p2 import TWO_REFUSALS, make_world  # noqa: E402

RUN, DF = A.RUN, A.DF
KEYS = RUN.DEFS["episodes"]["keys"]


# ================================================================== job plan and manifest
def test_planned_jobs_are_one_T_process_per_episode_then_one_U1_process_and_no_U2():
    jobs = A.plan_jobs()
    assert jobs[:11] == [("T", i, 1) for i in range(11)] and jobs[11] == ("U1", 0, 11) and len(jobs) == 12
    assert not any(m == "U2" for m, _, _ in jobs)
    assert [KEYS[i] for i in A.PLANNED][-1] == "twin_crowded_562206@clean" and KEYS[11] == "distinct_crowded_560203@nominal"


def test_manifest_agrees_with_the_runner_constants():
    m = json.loads((P2 / "attempt4/A4_MANIFEST_PROPOSED.json").read_text())
    assert [p["list_index"] for p in m["episodes"]["planned"]] == list(A.PLANNED)
    assert [p["key"] for p in m["episodes"]["planned"]] == [KEYS[i] for i in A.PLANNED]
    assert m["episodes"]["extension_T_only_in_list_order_from"] == A.PLANNED[-1] + 1
    assert [list(j) for j in A.plan_jobs()] == m["jobs"]
    assert m["resources"]["proposed_cap_gpu_worker_hours"] == A.CAP_H_MAX and m["resources"]["workers"] == 1
    assert m["resources"]["interpreter"] == RUN.DEFS["resources"]["interpreter"] and m["resources"]["env"] == RUN.DEFS["resources"]["env"]
    assert sorted(m["code_to_hash_at_GO"]) == sorted(A.CODE) and m["host_tests"]["a4"] == list(A.A4_TESTS)
    assert m["protocol"]["frozen_list_sha256"] == A.sha(ROOT / "docs/scale001/m10/ddce/att2/p2_frozen.sha256")
    assert m["isolation"]["T"] == "one worker process per episode" and m["gates"]["replay_window_steps"] == DF.REPLAY_STEPS


def test_importing_the_runner_starts_no_simulator_renderer_or_torch():
    code = ("import sys; sys.path.insert(0, %r); import a4_run; "
            "print(json.dumps(sorted(m for m in ('mujoco', 'robosuite', 'torch', 'robocasa') if m in sys.modules)))") % str(P2 / "attempt4")
    r = subprocess.run([sys.executable, "-c", "import json; " + code], capture_output=True, text=True, cwd=ROOT, env={"PATH": "/usr/bin:/bin", "CUDA_VISIBLE_DEVICES": ""})
    assert r.returncode == 0, r.stderr[-2000:]
    assert json.loads(r.stdout.strip().splitlines()[-1]) == []


# ================================================================== authorization checks
@pytest.fixture
def paths(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "GO", tmp_path / "GO_attempt4.json")
    monkeypatch.setattr(A, "STAGE", tmp_path / "out/stage0")
    monkeypatch.setattr(A, "AMEND_FROZEN", tmp_path / "p2_amendment1_frozen.sha256")
    return tmp_path


def pin_list(files=None):
    files = files or [A.AMEND] + [A.ROOT / c for c in A.CODE]
    return "".join(f"{A.sha(f)}  {os.path.relpath(f, A.ATT2)}\n" for f in files)


def _good_go(tmp, cap=0.6):
    f = A.ATT2 / "p2_frozen.sha256"
    A.AMEND_FROZEN.write_text(pin_list())
    rec = {"experiment": "ATT2-P2-A4", "frozen_sha256_file_sha256": A.sha(f), "amendment_frozen_sha256": A.sha(A.AMEND_FROZEN),
           "sha256": A.impl_hashes(), "hard_cap_gpu_worker_hours": cap}
    A.GO.write_text(json.dumps(rec))
    return rec


def test_the_real_authorization_state_gates_launch():
    """Without the user's freeze nothing can run. Once frozen, the list must verify. With the real GO and no run yet
    (launch's own preflight runs these tests), the GO must verify; after a run it is consumed. (Turn 159: the earlier
    version asserted that both were absent, so launch's preflight could never pass once authorized.)"""
    go, run = P2 / "attempt4/GO_attempt4.json", A.STAGE / "RUN.json"
    assert A.GO == go
    if not A.AMEND_FROZEN.exists():
        assert A.amendment_check()["ok"] is False and "not frozen" in A.amendment_check()["why"]
        assert not A.go_check()["ok"]
    else:
        assert A.amendment_check()["ok"], A.amendment_check()["why"]
        if not go.exists() or run.exists():
            assert not A.go_check()["ok"]
        else:
            assert A.go_check()["ok"], A.go_check()["why"]
    if not run.exists() or "finished" in json.loads(run.read_text()):
        assert not A.go_check(worker=True)["ok"]


def test_go_check_accepts_only_a_complete_matching_record(paths):
    assert not A.go_check()["ok"]
    _good_go(paths)
    assert A.go_check()["ok"], A.go_check()["why"]
    assert not A.go_check(worker=True)["ok"]                            # a worker needs a launched, unfinished run


@pytest.mark.parametrize("bad", ["cap_high", "cap_zero", "cap_bool", "experiment", "code", "amend_missing", "amend_changed", "amend_list_changed", "run_exists",
                                 "amend_empty", "amend_malformed", "amend_unpinned_code"])
def test_go_check_refuses(paths, bad):
    rec = _good_go(paths)
    if bad == "cap_high":
        rec["hard_cap_gpu_worker_hours"] = 0.61
    elif bad == "cap_zero":
        rec["hard_cap_gpu_worker_hours"] = 0
    elif bad == "cap_bool":
        rec["hard_cap_gpu_worker_hours"] = True
    elif bad == "experiment":
        rec["experiment"] = "ATT2-P2"
    elif bad == "code":
        rec["sha256"] = {**rec["sha256"], A.CODE[0]: "0" * 64}
    elif bad == "amend_missing":
        A.AMEND_FROZEN.unlink()
    elif bad == "amend_changed":
        A.AMEND_FROZEN.write_text(A.AMEND_FROZEN.read_text().replace(A.sha(A.AMEND), "0" * 64))
    elif bad == "amend_empty":
        A.AMEND_FROZEN.write_text("\n \n")
    elif bad == "amend_malformed":
        A.AMEND_FROZEN.write_text(A.AMEND_FROZEN.read_text() + "deadbeef\n")
    elif bad == "amend_unpinned_code":
        A.AMEND_FROZEN.write_text(pin_list([A.AMEND] + [A.ROOT / c for c in A.CODE[1:]]))
    elif bad == "amend_list_changed":
        A.AMEND_FROZEN.write_text(A.AMEND_FROZEN.read_text() + f"{A.sha(A.ATT2 / 'P2_PROTOCOL.md')}  P2_PROTOCOL.md\n")
    elif bad == "run_exists":
        A.STAGE.mkdir(parents=True)
        (A.STAGE / "RUN.json").write_text("{}")
    if bad.startswith("amend_") and bad != "amend_list_changed":
        rec["amendment_frozen_sha256"] = A.sha(A.AMEND_FROZEN) if A.AMEND_FROZEN.exists() else None   # the list itself must still be refused
    A.GO.write_text(json.dumps(rec))
    assert not A.go_check()["ok"]


def test_worker_refuses_without_authorization_and_T_refuses_more_than_one_episode(paths, monkeypatch):
    with pytest.raises(SystemExit, match="not authorized"):
        A.worker("T", 0, 1, 0)
    monkeypatch.setattr(A, "go_check", lambda worker=False: {"ok": True, "why": []})
    for mode, n in (("T", 2), ("U2", 1), ("T", 0)):
        with pytest.raises(SystemExit, match="one episode per process"):
            A.worker(mode, 0, n, 0)


def test_launch_refuses_without_GO_before_any_preflight_or_process(paths, monkeypatch):
    called = []
    monkeypatch.setattr(A, "preflight", lambda: called.append("preflight"))
    monkeypatch.setattr(A.Launcher, "proc", lambda *a: called.append("proc"))
    with pytest.raises(SystemExit, match="not authorized"):
        A.launch()
    assert called == [] and not A.STAGE.exists()


# ================================================================== launcher accounting (fake processes and clock)
class Clock:
    def __init__(self):
        self.t = 0.0

    def now(self):
        return self.t

    def sleep(self, s):
        self.t += s


class FakeProc:
    def __init__(self, clock, seconds, rc=0):
        self.clock, self.end, self.rc, self.returncode, self.terminated = clock, clock.t + seconds, rc, None, False

    def poll(self):
        if self.terminated or self.clock.t >= self.end:
            self.returncode = -15 if self.terminated else self.rc
        return self.returncode

    def terminate(self):
        self.terminated = True

    def wait(self, timeout=None):
        return self.poll()

    def kill(self):
        self.terminated = True


def launcher(tmp, cap=0.6, seconds=lambda cmd: 60, rc=lambda cmd: 0, gpu=None):
    c, cmds = Clock(), []

    def spawn(cmd, log):
        cmds.append(cmd)
        return FakeProc(c, seconds(cmd), rc(cmd))
    L = A.Launcher(cap, stage=tmp / "stage0", spawn=spawn, gpu=gpu or (lambda: {"used_mb": 7000, "free_mb": 9000}), now=c.now, sleep=c.sleep)
    L.stage.mkdir(parents=True)
    return L, cmds, c


def _job(cmd):
    return cmd[-4], int(cmd[-3]), int(cmd[-2])


def test_complete_run_accounts_for_every_process_and_the_frozen_gate_sees_the_launched_jobs(tmp_path):
    L, cmds, _ = launcher(tmp_path)
    assert L.execute(lambda: {"a": True}) == "complete"
    run = json.loads((L.stage / "RUN.json").read_text())
    assert [_job(c) for c in cmds] == A.plan_jobs() and [c[-1] for c in cmds] == [str(i) for i in range(12)]
    assert run["jobs"] == [list(j) for j in A.plan_jobs()] and run["planned_not_started"] == [] and run["stopped"] is None
    assert [p["returncode"] for p in run["processes"]] == [0] * 12 and all(p["seconds"] == 60 for p in run["processes"])
    assert run["worker_seconds"] == 720 and abs(run["budget_after_h"] - (1.477 - 0.2)) < 1e-9 and run["peak_gpu_used_mb"] == 7000
    assert all(c[2] == "worker" and c[1].endswith("a4_run.py") and c[0] == RUN.DEFS["resources"]["interpreter"] for c in cmds)


def test_cap_stops_the_running_process_and_records_the_jobs_not_started(tmp_path):
    L, cmds, _ = launcher(tmp_path, cap=0.05, seconds=lambda cmd: 100)   # 180 s cap: the second T process is stopped at the cap
    end = L.execute(lambda: {"a": True})
    run = json.loads((L.stage / "RUN.json").read_text())
    assert "hard cap" in end and len(cmds) == 2 and run["processes"][1]["stopped"] == "hard cap reached"
    assert run["worker_seconds"] <= 180 + 5 and run["stopped"] == end
    assert run["planned_not_started"] == [list(j) for j in A.plan_jobs()[2:]]


def test_low_GPU_memory_stops_the_worker_and_the_run(tmp_path):
    n = {"k": 0}

    def gpu():
        n["k"] += 1
        return {"used_mb": 15000, "free_mb": 1000} if n["k"] > 3 else {"used_mb": 7000, "free_mb": 9000}
    L, cmds, _ = launcher(tmp_path, gpu=gpu)
    end = L.execute(lambda: {"a": True})
    assert "GPU memory low" in end and len(cmds) == 1 and L.run["processes"][0]["returncode"] == -15


def test_no_process_starts_with_too_little_free_GPU_memory(tmp_path):
    L, cmds, _ = launcher(tmp_path, gpu=lambda: {"used_mb": 13000, "free_mb": 2000})
    end = L.execute(lambda: {"a": True})
    assert cmds == [] and "GPU before start" in end and L.run["jobs"] == []


def test_a_failing_worker_stops_the_run(tmp_path):
    L, cmds, _ = launcher(tmp_path, rc=lambda cmd: 3 if cmd[-1] == "4" else 0)
    end = L.execute(lambda: {"a": True})
    assert end.startswith("T 4+1 stopped: returncode 3") and len(cmds) == 5
    assert L.run["planned_not_started"][0] == ["T", 5, 1]


def test_extension_runs_T_only_one_process_per_episode_in_list_order_until_exercised(tmp_path):
    seen = []

    def ex():
        seen.append(1)
        return {"terminal_refusal": True, "refusal_followed_by_deployed_move": len(seen) > 2}
    L, cmds, _ = launcher(tmp_path)
    assert L.execute(ex) == "complete"
    assert [_job(c) for c in cmds[12:]] == [("T", 11, 1), ("T", 12, 1)]


def test_extension_stops_at_the_cap_and_reports_the_exercise_unmet(tmp_path):
    L, cmds, _ = launcher(tmp_path, cap=0.25)                           # 900 s: 12 planned x 60 s, then 2 extension episodes
    end = L.execute(lambda: {"refusal_followed_by_deployed_move": False})
    assert end == "cap reached during the extension: exercise not met" and [_job(c) for c in cmds[12:]] == [("T", 11, 1), ("T", 12, 1)]
    assert L.cap_s - L.used() < A.EXT_MIN_REMAINING_S
    assert L.run["stopped"] is None and L.run["exercise_unmet_at_end"] is True           # untested, not a run stop
    rows = {"T": {KEYS[i]: {} for i in range(13)}, "U1": {KEYS[i]: {} for i in range(11)}}
    assert A.run_complete(L.run, rows)["passed"]


def test_own_workers_compares_whole_process_ids(monkeypatch):
    me = str(os.getpid())
    out = f"{me} python a4_run.py worker T 0 1 0\n9{me}9 python a4_run.py worker T 1 1 1\n"
    monkeypatch.setattr(A.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout=out, stderr=""))
    assert A.own_workers() == [f"9{me}9 python a4_run.py worker T 1 1 1"]


# ================================================================== G0-TT' on fake-world rows
def fake_rows(replay=True, before_deferred=None, W=None, backend=None):
    rec, st, _, _, _ = DT.run_deferred_episode(W or make_world(TWO_REFUSALS), replay=replay, before_deferred=before_deferred, backend=backend)
    row = json.loads(json.dumps({"key": "k@clean", "episode": RUN._episode(rec), **A.deferred_fields(st)}, default=RUN._jsonable))
    return {"k@clean": row}, rec


def test_tt_prime_passes_on_the_fake_world_with_an_exercised_continuation():
    t, rec = fake_rows()
    g = A.tt_prime(t, {"k@clean": {"episode": RUN._episode(rec)}})
    assert g["status"] == "passed", g
    assert g["TT-P"]["continuation_identical"] >= 1 and g["TT-N"]["detail"]["k@clean"]["identical"] and g["TT-N"]["status"] == "descriptive"
    ex = A.exercise(t)
    assert ex["refusal_followed_by_deployed_move"] and ex["terminal_refusal"] and ex["replanned_refusal"]


def test_tt_prime_is_untested_not_passed_when_no_window_could_be_replayed():
    t, _ = fake_rows(replay=False)
    g = A.tt_prime(t, {})
    assert g["TT-P"]["status"] == "untested" and g["status"] == "untested" and g["TT-P"]["exercised"] == 0
    assert all(x[2] for x in g["TT-P"]["not_exercised"])
    assert not A.exercise(t)["refusal_followed_by_deployed_move"]


def _mutate(t, f):
    t = copy.deepcopy(t)
    f(t["k@clean"])
    return t


@pytest.mark.parametrize("case,gate", [
    ("live_chain", "TT-S"), ("missing_deferred", "TT-S"), ("capture_count", "TT-DR"), ("capture_opaque", "TT-C"),
    ("dr_failed", "TT-DR"), ("outer_auth", "TT-DR"), ("ttp_mismatch", "TT-P")])
def test_tt_prime_fails_each_gate_on_its_violation(case, gate):
    t, _ = fake_rows()

    def f(r):
        if case == "live_chain":
            r["live_chain_calls"] = 1
        elif case == "missing_deferred":
            del r["traces"][0]["gates"]["deferred"]
        elif case == "capture_count":
            r["captures"] = r["captures"][:1]
        elif case == "capture_opaque":
            r["captures"][0]["capture_transparent"] = False
        elif case == "dr_failed":
            r["traces"][1]["gates"]["deferred"]["passed"] = False
        elif case == "outer_auth":
            r["outer_auth"]["executor_restored"] = False
        elif case == "ttp_mismatch":
            r["traces"][0]["gates"]["tt_p"]["identical"] = False
    g = A.tt_prime(_mutate(t, f), {})
    assert g[gate]["status"] == "failed" and g["status"] == "failed"


def test_tt_p_counts_neither_an_empty_nor_a_trivial_replay_as_evidence():
    t, _ = fake_rows()

    def empty(r):
        for tr in r["traces"]:
            tr["gates"]["tt_p"] = {"window": {"kind": "empty", "n": 0}, "exercised": False, "identical": None, "why_not": "terminal refusal: no deployed action after S"}

    def trivial(r):
        for tr in r["traces"]:
            tr["gates"]["tt_p"].update({"nontrivial": False, "exercised": False, "why_not": None})
    for f in (empty, trivial):
        g = A.tt_prime(_mutate(t, f), {})
        assert g["TT-P"]["status"] == "untested" and g["TT-P"]["exercised"] == 0
        assert not A.exercise(_mutate(t, f))["refusal_followed_by_deployed_move"]


def test_a_surrogate_window_alone_does_not_satisfy_TT_P_or_the_continuation_exercise():
    t, _ = fake_rows()

    def surrogate(r):
        for tr in r["traces"]:
            tr["gates"]["tt_p"]["window"]["kind"] = "surrogate"
    g = A.tt_prime(_mutate(t, surrogate), {})
    assert g["TT-P"]["status"] == "untested" and g["TT-P"]["exercised"] == 2
    assert not A.exercise(_mutate(t, surrogate))["refusal_followed_by_deployed_move"]


def test_tt_p_detects_a_probe_induced_change_through_the_runner_gates():
    W = make_world(TWO_REFUSALS)
    B = DT.ReplayBackend(W)
    orig = W.W53.goto_overview

    def overview(sim):                                                 # the probe's overview leaves state outside every root
        B.hidden += 1e-3
        return orig(sim)
    W.W53.goto_overview = overview
    t, _ = fake_rows(W=W, backend=B, before_deferred=lambda s, sim, b: setattr(b, "hidden", 0.0))
    g = A.tt_prime(t, {})
    assert g["TT-P"]["status"] == "failed" and g["TT-DR"]["status"] == "passed"


def test_a_stop_in_the_deployed_phase_is_reported_as_a_TT_C_failure_without_crashing_the_gates(tmp_path):
    W = make_world(TWO_REFUSALS)
    B = DT.FakeBackend(W)
    ticks = iter(range(10 ** 6))
    B.render_calls = lambda: next(ticks)                                # a capture that is not transparent
    np.random.seed(7)
    sim = W.Sim()
    ca, cb, sw = DT.ctls()
    st = DF.DeferredStack(B, DT.DEFS, "clean", KEYS[0], DT.TASK, ctl=(ca, cb, sw), di_attempts=True)
    st.install(st.current_below())
    with pytest.raises(DF.P.SafetyStop):
        try:
            W.W59.run(sim, DT.TASK, "safe@clean", ca, cb, sw)
        finally:
            st.uninstall()
    row = json.loads(json.dumps({"key": KEYS[0], "episode": None, "safety_stop": "x", **A.deferred_fields(st)}, default=RUN._jsonable))
    assert row["traces"] == [] and row["undiagnosed_captures"] == [0] and len(row["captures"]) == 1
    g = A.tt_prime({KEYS[0]: row}, {})
    assert g["TT-C"]["status"] == "failed" and g["TT-DR"]["status"] == "failed" and g["status"] == "failed"
    stage = tmp_path / "stage0"
    stage.mkdir()
    (stage / "w00_T.jsonl").write_text(json.dumps(row) + "\n")
    (stage / "RUN.json").write_text(json.dumps({"processes": []}))
    out = A.gates(stage)
    assert out["safety_stops"] == [KEYS[0]] and not out["passed"] and out["TT_prime"]["TT-C"]["status"] == "failed"


def test_a_stop_part_way_through_the_deferred_phase_fails_TT_DR_and_keeps_every_capture():
    W = make_world(TWO_REFUSALS)
    B = DT.ReplayBackend(W)
    held = {}

    def arm(st, sim, b):
        held["st"] = st
        orig = st._restore_or_stop

        def ros(S, what):
            if S is st.captures[1]["S"] and what == "TT-P A":
                raise DF.P.SafetyStop("forced restore failure at capture 2")
            return orig(S, what)
        st._restore_or_stop = ros
    with pytest.raises(DF.P.SafetyStop, match="forced"):
        DT.run_deferred_episode(W, backend=B, replay=True, before_deferred=arm)
    row = json.loads(json.dumps({"key": "k@clean", "episode": None, **A.deferred_fields(held["st"])}, default=RUN._jsonable))
    assert len(row["captures"]) == 2 and len(row["traces"]) == 1 and row["undiagnosed_captures"] == [1]
    g = A.tt_prime({"k@clean": row}, {})
    assert g["TT-DR"]["status"] == "failed" and g["TT-DR"]["undiagnosed_capture_episodes"] == ["k@clean"] and g["status"] == "failed"


def test_the_continuation_exercise_requires_an_identical_window():
    t, _ = fake_rows()

    def differ(r):
        for tr in r["traces"]:
            tr["gates"]["tt_p"]["identical"] = False
    assert not A.exercise(_mutate(t, differ))["refusal_followed_by_deployed_move"]


def test_tt_n_reports_the_replay_against_the_deployed_digests_descriptively():
    t, _ = fake_rows()                                                 # the fake world records no live digests: inject them

    def live(r):
        r["traces"][0]["gates"]["tt_p"]["A_vs_live_first_differing_step"] = 37
    g = A.tt_prime(_mutate(t, live), {})
    assert g["TT-N"]["A_vs_deployed_digests"] == {"continuation_windows": 1, "identical": 0, "first_differing_steps": [37]} and g["status"] == "passed"


def test_tt_n_never_fails_the_qualification():
    t, rec = fake_rows()
    u = {"k@clean": {"episode": {**RUN._episode(rec), "end": "different", "moves": []}}}
    g = A.tt_prime(t, u)
    assert g["status"] == "passed" and not g["TT-N"]["detail"]["k@clean"]["outcome_equal"]


# ================================================================== frozen gate reuse on the recorded attempt-3 rows
def test_frozen_NI_PS_DI_LG_HT_and_exercise_are_reproduced_from_attempt_3_rows(tmp_path):
    src, stage = P2 / "stage0_attempt3", tmp_path / "stage0"
    stage.mkdir()
    for f in ("w0_T.jsonl", "w1_U1.jsonl", "RUN.json", "preflight.json"):
        shutil.copy(src / f, stage / f)
    held = RUN.OUT
    g = A.gates(stage)
    assert RUN.OUT is held
    rec = json.loads((src / "stage0_gates.json").read_text())
    for x in ("NI", "PS", "DI", "LG"):
        assert g[x] == rec[x], x
    assert g["HT"]["frozen"] == rec["HT"] and g["HT"]["status"] == "failed"       # attempt 3 ran no a4 host tests
    assert {k: g["exercise"][k] for k in rec["exercise"]} == rec["exercise"]
    assert g["exercise"]["refusal_followed_by_deployed_move"] is False
    assert g["safety_stops"] == rec["safety_stops"] and g["infrastructure"] == rec["infrastructure"]
    assert g["TT_prime"]["TT-S"]["status"] == "failed" and not g["run"]["passed"] and not g["passed"]   # attempt-3 rows have no deferred records
    assert (stage / "frozen_gates_raw.json").exists() and not (stage / "stage0_gates.json").exists() and (stage / "a4_gates.json").exists()


def test_run_completeness_requires_every_planned_job_and_every_row():
    rows = {"T": {KEYS[i]: {} for i in range(11)}, "U1": {KEYS[i]: {} for i in range(11)}}
    procs = [{"mode": m, "first": f, "n": n, "returncode": 0, "stopped": None} for m, f, n in A.plan_jobs()]
    run = {"finished": "x", "stopped": None, "processes": procs}
    assert A.run_complete(run, rows)["passed"]
    assert not A.run_complete({**run, "processes": procs[:-1]}, rows)["passed"]
    assert not A.run_complete({**run, "stopped": "cap"}, rows)["passed"]
    assert not A.run_complete({k: v for k, v in run.items() if k != "finished"}, rows)["passed"]
    r2 = copy.deepcopy(rows)
    del r2["U1"][KEYS[3]]
    assert A.run_complete(run, r2)["missing_rows"] == [["U1", KEYS[3]]]
    bad = copy.deepcopy(procs)
    bad[2]["returncode"] = 4
    assert not A.run_complete({**run, "processes": bad}, rows)["passed"]


# ================================================================== live instrumentation on fakes
def test_render_counter_is_a_pass_through_and_installs_once():
    class R:
        def render(self, k=1):
            return ("frame", k)
    n0 = A.RENDERS["n"]
    A.install_render_counter(R)
    A.install_render_counter(R)
    assert R().render(3) == ("frame", 3) and R().render() == ("frame", 1)
    assert A.RENDERS["n"] - n0 == 2


def test_step_recorder_records_deployed_steps_only_and_counts_deferred_phases():
    class Sim:
        def __init__(self):
            self.q = 0.0

        def step(self, a):
            self.q += float(a[0])
    sim = Sim()
    rec = A.StepRecorder(sim, lambda s: f"{s.q:.3f}")
    for a in ([1.0], [2.0]):
        sim.step(a)
    rec.active = False
    sim.step([0.5])
    DF.PHASE["name"] = "deferred"
    try:
        sim.step([0.5])
        with DF.replay_phase():
            sim.step([0.25])
    finally:
        DF.PHASE["name"] = "deployed"
    assert rec.actions == [[1.0], [2.0]] and rec.digests == ["1.000", "3.000"] and sim.q == 4.25
    assert rec.counts == {"deployed": 2, "after": 1, "deferred": 1, "replay": 1} and rec.total == 5
    rec.undo()
    assert "step" not in sim.__dict__


class FidSim:
    """Frames: depth = state + render noise from a counter (renderer history); the cached `_raw` is the deployed look's."""
    def __init__(self):
        self.state, self.renders, self._raw = 1.0, 0, None

    def raw(self):
        if self._raw is None:
            self.renders += 1
            noise = 1e-3 * (self.renders % 3)
            self._raw = [{"depth": np.full((2, 2), self.state + noise), "own": np.full((2, 2), np.inf), "rgb": np.zeros((2, 2, 3))}]
        return self._raw


class FidVO:
    def __init__(self, sim):
        self.sim, self.looks = sim, 0

    def look(self, need):
        self.looks += 1
        d = float(self.sim.raw()[0]["depth"][0, 0])
        return [(d, 0.0, 0.0)], {}


class FidStack:
    tau = 0.01

    def __init__(self, sim, vo):
        self.sim, self.obs, self.restores, self.saved = sim, [(vo, None)], [], (sim.state, sim._raw, vo.looks)

    def _restore_or_stop(self, S, what):
        self.restores.append(what)
        self.sim.state, self.sim._raw, self.obs[0][0].looks = self.saved[0], self.saved[1], self.saved[2]

    def _check_bounds(self):
        pass


def test_fidelity_separates_the_cached_deployed_frames_from_fresh_renders_and_restores_between_steps():
    sim = FidSim()
    sim.raw()                                                           # the deployed look: render 1 (noise 1e-3)
    vo = FidVO(sim)
    st = FidStack(sim, vo)

    class M:
        pass
    m = M()
    m.sim = sim
    out = A.make_fidelity(k=3)(st, {"m": m}, None, {"runtime": {"need": [0]}})
    assert out["available"] and out["deployed_frames_cached"] and len(out["fresh_vs_deployed"]) == 3
    assert [x[0]["depth"]["differing"] for x in out["fresh_vs_deployed"]] == [4, 4, 0]      # fresh renders 2, 3, 4: noise 2e-3, 0, 1e-3 vs 1e-3
    assert out["fresh_vs_deployed"][0][0]["own"]["differing"] == 0 and out["fresh_vs_fresh"][0][0]["depth"]["differing"] == 4
    assert out["estimate_shift_m"] == [pytest.approx(1e-3)] and out["max_shift_over_tau"] == pytest.approx(0.1)
    assert st.restores == ["fidelity render"] * 3 + ["fidelity look (deployed frames)", "fidelity look (fresh frames)"]
    assert not DF.auth.FLAGS["DIAGNOSTIC_ACTIVE"]


def test_fidelity_runs_inside_the_deferred_phase_and_is_never_read_by_the_arms():
    seen = []

    def fid(stack, cap, S, tr):
        seen.append((DF.PHASE["name"], tr["gates"]["tt_p"]["exercised"] is not None))
        return {"available": True, "marker": 1}
    rec, st, _, _, _ = DT.run_deferred_episode(make_world(TWO_REFUSALS), replay=True, fidelity=fid)
    assert seen == [("deferred", True)] * 2 and all(tr["fidelity"]["marker"] == 1 for tr in st.traces)
    assert all("fidelity" not in json.dumps(DF.P.runtime_view(tr)) for tr in st.traces)
