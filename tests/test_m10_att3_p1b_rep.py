"""ATT3-P1b-REP (cross-process repeatability diagnostic): CPU tests. No simulator, GPU or model call.

The diagnostic's steps run through the real P1a pilot launcher (`p1b_pilot.launch_round`: reserve, cap, RUN.json,
stop rules) with the GPU probe and the clock injected; the worker process is the boundary (it writes the row and the
sidecar the real worker writes). The truth instrumentation is tested on stand-ins for the backend, the recorder and the
capture environment, and is checked to restore every hook."""
import gzip
import json
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
P1A = ROOT / "docs/scale001/m10/ddce/att3/p1a"
P1B = ROOT / "docs/scale001/m10/ddce/att3/p1b"
for p in (ROOT / "tests", ROOT, ROOT / "src", P1A, P1B):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import test_m10_att3_p1b_core as CORE  # noqa: E402

import p1b_pilot as PI  # noqa: E402
import p1b_q0 as Q  # noqa: E402
import p1b_rep as R  # noqa: E402
import p1b_session as SE  # noqa: E402


def authorize_rep(tmp_path, monkeypatch):
    out = tmp_path / "out_rep"
    monkeypatch.setattr(R, "OUT", out)
    monkeypatch.setattr(R, "CONSUMED", out / "GO_CONSUMED.jsonl")
    monkeypatch.setattr(R, "GO", tmp_path / "GO_p1b_rep.json")
    monkeypatch.setattr(R, "preflight", lambda: {"ok": True, "stub": "the preflight runs this suite"})
    monkeypatch.setattr(PI, "OUT", tmp_path / "core_out")               # never written by the diagnostic
    monkeypatch.setattr(Q, "OUT", tmp_path / "q0_out")                  # never written by the diagnostic
    R.GO.write_text(json.dumps(R.go_template()))
    return out


# ================================================================== authorization
def test_the_rep_go_binds_scope_cap_worker_no_paid_call_design_code_and_the_development_cases(tmp_path, monkeypatch):
    authorize_rep(tmp_path, monkeypatch)
    assert R.go_check()["ok"] and R.go_check(step="capture_a", starting=True)["ok"]
    good = json.loads(R.GO.read_text())
    assert good["scope"] == ["rep"] and good["hard_cap_gpu_worker_hours"] == 1.0 and good["workers"] == 1 and good["api_usd"] == 0
    assert sorted(good["cases"]) == sorted(e["key"] for e in PI.panels()["panels"]["development"]) and len(good["cases"]) == 15
    hidden = [e["key"] for n, v in PI.panels()["panels"].items() if n != "development" for e in v]
    bad = {"experiment": "ATT3-P1B-Q0", "scope": ["rep", "q0"], "hard_cap_gpu_worker_hours": 1.5, "workers": 2, "api_usd": 1,
           "paid_authorization": "x.json", "design_sha256": "0" * 64, "cases": good["cases"][:14] + hidden[:1]}
    for k, v in bad.items():
        R.GO.write_text(json.dumps({**good, k: v}))
        assert not R.go_check(step="capture_a", starting=True)["ok"], k
    R.GO.write_text(json.dumps({**good, "sha256": {**good["sha256"], "docs/scale001/m10/ddce/att3/p1b/p1b_rep.py": "0" * 64}}))
    assert any("code differs" in w for w in R.go_check()["why"])
    R.GO.unlink()
    assert "not authorized" in R.go_check()["why"][0]


def test_the_rep_go_is_neither_a_q0_go_nor_a_core_go(tmp_path, monkeypatch):
    authorize_rep(tmp_path, monkeypatch)
    monkeypatch.setattr(Q, "GO", tmp_path / "GO_p1b_q0.json")
    Q.GO.write_text(R.GO.read_text())
    assert any("not an ATT3-P1B-Q0 record" in w for w in Q.go_check()["why"])
    monkeypatch.setattr(PI, "GO", tmp_path / "GO_p1b_pilot.json")
    monkeypatch.setattr(PI, "frozen_check", lambda: {"ok": True, "sha256": "f" * 64})
    PI.GO.write_text(R.GO.read_text())
    assert any("not an ATT3-P1B record" in w for w in PI.go_check(phase="export", starting=True)["why"])


def test_the_rep_lifecycle_runs_each_step_once_in_order():
    L = R.lifecycle
    assert L("capture_a", "g", ["rep"], [], True) == []
    assert "has not ended complete" in L("capture_b", "g", ["rep"], [], True)[0]
    rows = [{"event": "start", "step": "capture_a", "go_sha256": "g"}]
    assert L("capture_a", "g", ["rep"], rows, False) == [] and L("capture_a", "h", ["rep"], rows, False)
    assert any("already started" in w for w in L("capture_a", "g", ["rep"], rows, True))
    rows.append({"event": "end", "step": "capture_a", "go_sha256": "g", "outcome": "stopped"})
    assert L("capture_b", "g", ["rep"], rows, True)
    rows[-1]["outcome"] = "complete"
    assert L("capture_b", "g", ["rep"], rows, True) == []
    for scope in (["q0"], ["rep", "core"], "rep", None):
        assert "scope must be exactly" in L("capture_a", "g", scope, [], True)[0]
    assert L("export", "g", ["rep"], [], True) == ["unknown diagnostic step 'export'"]


def test_a_rep_worker_needs_a_rep_round_the_go_a_running_step_and_an_unfinished_round(tmp_path, monkeypatch):
    out = authorize_rep(tmp_path, monkeypatch)
    for rnd in ("0", "final", "q0e", "early"):
        with pytest.raises(SystemExit, match="not a diagnostic round"):
            R.worker_gate(rnd)
    with pytest.raises(SystemExit, match="not running under this GO"):
        R.worker_gate("repa")
    R._consume("start", "capture_a", R.sha(R.GO))
    with pytest.raises(SystemExit, match="no diagnostic round in progress"):
        R.worker_gate("repa")
    (out / "roundrepa").mkdir(parents=True)
    (out / "roundrepa" / "RUN.json").write_text(json.dumps({"processes": []}))
    assert R.worker_gate("repa") == []
    with pytest.raises(SystemExit, match="not running under this GO"):  # capture_b has not started
        R.worker_gate("repb")
    (out / "roundrepa" / "RUN.json").write_text(json.dumps({"processes": [], "finished": "t"}))
    with pytest.raises(SystemExit, match="has finished"):
        R.worker_gate("repa")


def test_the_jobs_are_the_fifteen_development_cases_in_export_mode_and_no_session_can_read_the_driver():
    dev = PI.panels()["panels"]["development"]
    for rnd in ("repa", "repb"):
        jobs = R.plan_jobs(rnd)
        assert jobs == [("export", e["list_index"], k) for k, e in enumerate(dev)] and R.phase_of(rnd) == "export"
        assert R.phase_of(rnd) not in PI.DEFERRED and R.artifacts_of(rnd) == []
    with pytest.raises(ValueError):
        R.plan_jobs("final")
    assert "p1b_rep.py" not in SE.READABLE and "p1b_rep_analysis.py" not in SE.READABLE


# ================================================================== the diagnostic's changes to the production export
def test_as_rep_points_the_worker_at_the_diagnostic_and_only_a_worker_disables_the_archive_stop():
    held = {k: getattr(PI, k) for k in ("OUT", "worker_gate", "plan_jobs", "artifacts_of", "phase_of", "EXPORT_TOL", "stop_rules", "launch_round")}
    with R.as_rep():
        assert PI.OUT == R.OUT and PI.worker_gate is R.worker_gate and PI.EXPORT_TOL == held["EXPORT_TOL"] == 1e-6
        assert PI.stop_rules is held["stop_rules"] and PI.launch_round is held["launch_round"]   # every stop rule is the production one
    with R.as_rep(worker=True):
        assert PI.EXPORT_TOL == float("inf") and PI.stop_rules is held["stop_rules"]
    assert {k: getattr(PI, k) for k in held} == held


def test_under_the_diagnostic_every_genuine_safety_and_integrity_stop_still_stops():
    with R.as_rep(worker=True):
        for row, why in (({"key": "k", "safety_stop": "monitor"}, "safety stop"), ({"key": "k", "incident": {"x": 1}}, "safety stop"),
                         ({"key": "k", "infrastructure": "crash"}, "infrastructure failure"),
                         ({"key": "k", "branches": {"stop": "some integrity stop"}}, "some integrity stop")):
            assert why in (PI.stop_rules([row], None, None, 0)["stop"] or ""), row
        assert PI.stop_rules([], None, 1.0, 1.0)["stop"] == "GPU cap reserve reached"


class _Bk:
    def __init__(self, log):
        self.log = log
        F52 = types.SimpleNamespace()
        F52.reset = lambda sim, t: (log.append("reset"), {"valid": True, "state_hash": "h0"})[1]
        self.W59 = types.SimpleNamespace(F52=F52)

    def truth(self, sim, t):
        self.log.append("truth")
        return {"obj_a": (0.1, 0.2, 0.9, 0.3)}

    def physics_digest(self, sim):
        return "d-" + str(sim["x"])


class _Rec:
    def __init__(self, sim, digest):
        self.actions, self.digests, self.counts = [[0.1]], [digest(sim)], {"deployed": 1}


class _Env:
    def __init__(self, B, N, stack, k, trace, *a, **kw):
        self.k, self.at = k, trace["privileged"]["truth_at_S"]
        self.S = types.SimpleNamespace(contacts=[("a", "b")], hash="H", parts={"physics": "P", "graph": "G", "rng": "N", "root:sim": "x"})
        self.goals_S = {"0": True}


def test_the_truth_instrumentation_records_reset_steps_and_s_and_restores_every_hook(tmp_path, monkeypatch):
    import p1a_pilot as PP
    log = []
    monkeypatch.setattr(PP.A, "make_backend", lambda: _Bk(log))
    monkeypatch.setattr(PP.A, "StepRecorder", _Rec)
    monkeypatch.setattr(PP.BR, "Env", _Env)
    held = (PP.A.make_backend, PP.A.StepRecorder, PP.BR.Env)
    diag = {}
    with R.instrumented(diag):
        B = PP.A.make_backend()
        F52 = B.W59.F52
        r0 = F52.reset({"x": 1}, {"id": "t"})
        assert r0 == {"valid": True, "state_hash": "h0"}                 # the reset's own result, unchanged
        PP.A.StepRecorder({"x": 2}, B.physics_digest)
        PP.BR.Env(B, None, None, 3, {"privileged": {"truth_at_S": {"obj_a": (1.0, 2.0, 3.0, 4.0)}}})
        F52.reset({"x": 9}, {"id": "t"})                                # a later reset (a replay) is counted, not recorded
        assert diag["n_resets"] == 2 and diag["reset"]["physics_digest"] == "d-1"
    assert (PP.A.make_backend, PP.A.StepRecorder, PP.BR.Env) == held and F52.reset({"x": 1}, {}) == {"valid": True, "state_hash": "h0"}
    assert diag["reset"] == {"valid": True, "state_hash": "h0", "truth": {"obj_a": [0.1, 0.2, 0.9, 0.3]}, "physics_digest": "d-1"}
    s = diag["at_S"]
    assert s["capture_index"] == 3 and s["truth"] == {"obj_a": [1.0, 2.0, 3.0, 4.0]} and s["parts"] == {"physics": "P", "graph": "G", "rng": "N"}
    assert s["deployed_steps_at_S"] == 1 and s["goals_S"] == {"0": True} and s["contacts"] == [["a", "b"]]
    R._write_sidecar(diag, tmp_path, 7)
    side = json.loads(gzip.open(R.sidecar(tmp_path, 7), "rt").read())
    assert side["steps"] == {"actions": [[0.1]], "digests": ["d-2"], "counts": {"deployed": 1}} and "_B" not in side and "_rec" not in side


def test_an_instrumentation_error_is_recorded_and_never_raised_into_the_run(monkeypatch):
    import p1a_pilot as PP

    class BadEnv(_Env):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.S = None                                               # the recorder's read fails

    class BadBk(_Bk):
        def truth(self, sim, t):
            raise RuntimeError("no truth here")
    monkeypatch.setattr(PP.A, "make_backend", lambda: BadBk([]))
    monkeypatch.setattr(PP.A, "StepRecorder", _Rec)
    monkeypatch.setattr(PP.BR, "Env", BadEnv)
    diag = {}
    with R.instrumented(diag):
        B = PP.A.make_backend()
        assert B.W59.F52.reset({"x": 1}, {}) == {"valid": True, "state_hash": "h0"}
        env = PP.BR.Env(B, None, None, 0, {"privileged": {"truth_at_S": {}}})
        assert env.k == 0
    assert "reset" not in diag and "at_S" not in diag and len(diag["instrumentation_errors"]) == 2


def test_the_sidecar_is_written_even_when_the_worker_exits(tmp_path, monkeypatch):
    out = authorize_rep(tmp_path, monkeypatch)

    def exits(rnd, li, job):
        raise SystemExit(3)
    monkeypatch.setattr(PI, "worker", exits)
    with pytest.raises(SystemExit):
        R.worker("repb", 5, 2)
    assert not (out / "roundrepb").exists()                             # no round: nothing written
    (out / "roundrepa").mkdir(parents=True)                             # the launcher's round directory
    with pytest.raises(SystemExit):
        R.worker("repa", 5, 2)
    side = json.loads(gzip.open(R.sidecar(out / "roundrepa", 2), "rt").read())
    assert side["round"] == "repa" and side["list_index"] == 5 and side["finished"] and "at_S" not in side


# ================================================================== the steps through the production launcher
def rep_world(monkeypatch, env, mismatch=(), safety=()):
    """The worker process boundary: passes the diagnostic gate, then writes the export row (mismatching the archive
    for `mismatch` cases) and the truth sidecar the real worker writes."""
    dev = {e["list_index"]: e for e in R.dev_panel()}

    def spawn_for(rnd):
        def spawn(cmd, log):
            job = PI.CURRENT["job"]
            spec = R.plan_jobs(rnd)[job]
            try:
                R.worker_gate(rnd)
            except SystemExit as x:
                env["refused"].append((rnd, str(x)))
                return CORE.Proc(2)
            e = dev[spec[1]]
            st = R.OUT / f"round{rnd}"
            st.mkdir(parents=True, exist_ok=True)
            off = 0.0073 if e["case"] in mismatch else 0.0
            row = {"key": e["key"], "list_index": e["list_index"], "job": job,
                   "branches": {"export": {"st_c": [[0.0, 0.0, off]], "archived_st": [[0.0, 0.0, 0.0]], "archive_match": True}}}
            if e["case"] in safety:
                row["safety_stop"] = "monitor stop"
            with open(st / f"w{job:02d}_P1A.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")
            R._write_sidecar({"round": rnd, "at_S": {"truth": {}}}, st, job)
            env["jobs"].append((rnd, e["case"]))
            return CORE.Proc(0)
        return spawn
    monkeypatch.setattr(R, "spawn_for", spawn_for)


def test_both_captures_run_all_fifteen_cases_and_archive_mismatches_are_measured_not_stopped(tmp_path, monkeypatch):
    out = authorize_rep(tmp_path, monkeypatch)
    CORE.fake_hardware(monkeypatch)
    env = {"refused": [], "jobs": []}
    rep_world(monkeypatch, env, mismatch=("D01", "D05"))
    held = {k: getattr(PI, k) for k in ("OUT", "worker_gate", "plan_jobs", "artifacts_of", "phase_of", "EXPORT_TOL")}
    R.capture("capture_a")
    R.capture("capture_b")
    assert {k: getattr(PI, k) for k in held} == held
    rows = R.consumption()
    assert [(r["event"], r["step"], r.get("outcome")) for r in rows] == [("start", "capture_a", None), ("end", "capture_a", "complete"),
                                                                       ("start", "capture_b", None), ("end", "capture_b", "complete")]
    assert env["refused"] == [] and len(env["jobs"]) == 30
    for rnd in ("repa", "repb"):
        run = json.loads((out / f"round{rnd}" / "RUN.json").read_text())
        assert run["end"] == "complete" and len(run["processes"]) == 15 and run["cap_h"] == 1.0
        assert len(list((out / f"round{rnd}").glob("w*_DIAG.json.gz"))) == 15
    assert json.loads((out / "roundrepb" / "RUN.json").read_text())["used_before_h"] > 0   # one cap over both captures
    assert not (tmp_path / "core_out").exists() and not (tmp_path / "q0_out").exists()
    with pytest.raises(SystemExit, match="not authorized"):             # a step never runs twice
        R.capture("capture_a")


def test_a_safety_stop_stops_the_capture_and_capture_b_cannot_start(tmp_path, monkeypatch):
    out = authorize_rep(tmp_path, monkeypatch)
    CORE.fake_hardware(monkeypatch)
    env = {"refused": [], "jobs": []}
    rep_world(monkeypatch, env, safety=("D03",))
    R.capture("capture_a")
    end = R.consumption()[-1]
    assert end["outcome"] == "stopped" and "safety stop" in end["launcher_end"]
    assert len(env["jobs"]) < 15 and json.loads((out / "roundrepa" / "RUN.json").read_text())["end"].startswith("stop rule")
    with pytest.raises(SystemExit, match="has not ended complete"):
        R.capture("capture_b")


def test_check_capture_requires_every_case_an_export_and_the_truth_at_s(tmp_path):
    keys = [e["key"] for e in R.dev_panel()]
    rows = [{"key": k, "job": j, "branches": {"export": {"st_c": []}}} for j, k in enumerate(keys)]
    for j in range(15):
        R._write_sidecar({"at_S": {}}, tmp_path, j)
    assert R.check_capture(rows, "complete", tmp_path)["pass"]
    assert not R.check_capture(rows, "stop rule after job 3: x", tmp_path)["pass"]
    assert R.check_capture(rows[:14], "complete", tmp_path)["missing"] == [keys[14]]
    bad = [dict(r) for r in rows]
    bad[2]["branches"] = {"capture": {"index": None}}                    # no refusal captured: no export
    assert R.check_capture(bad, "complete", tmp_path)["no_export"] == [keys[2]]
    R._write_sidecar({"round": "x"}, tmp_path, 4)                        # a worker that died before S
    assert R.check_capture(rows, "complete", tmp_path)["no_truth_at_S"] == [keys[4]]


# ================================================================== the offline analysis
import math  # noqa: E402

import p1b_rep_analysis as RA  # noqa: E402


def test_yaw_differences_are_wrapped_and_estimates_pair_by_object():
    assert RA.est_diff([[0.0, 0.0, math.pi - 0.001]], [[0.0, 0.0, -math.pi + 0.001]])[0]["yaw_rad"] == pytest.approx(0.002)
    d = RA.est_diff([[0.0, 0.0, 0.0], [0.1, 0.1, 0.0]], [[0.003, 0.004, 0.0], [0.1, 0.1, 0.01]])
    assert d[0]["pos_m"] == pytest.approx(0.005) and d[1]["yaw_rad"] == pytest.approx(0.01)
    assert RA.est_diff([[0, 0, 0]], [[0, 0, 0], [1, 1, 1]]) is None          # a different object count is not compared numerically
    assert RA.obstacle_diff([[0, 0, 0.02]], []) == {"count_equal": False, "n": [1, 0], "max_pos_m": None, "max_size_m": None}


def _diag(digests, actions, physics="P", truth=None):
    return {"reset": {"state_hash": "h", "physics_digest": "p0", "truth": {"o": [0, 0, 0, 0]}},
            "steps": {"digests": digests, "actions": actions}, "at_S": {"parts": {"physics": physics, "rng": "r", "graph": "g"}, "hash": physics,
                                                                     "truth": truth or {"o": [0, 0, 0, 0]}, "contacts": [], "deployed_steps_at_S": len(digests)}}


def test_trajectory_divergence_is_classed_action_first_or_physics_first():
    same = RA.truth_ab(_diag(["a", "b"], [[0.0], [1.0]]), _diag(["a", "b"], [[0.0], [1.0]]))
    assert same["divergence"] == "none" and same["S"]["physics_equal"] and same["reset_hash_equal"]
    act = RA.truth_ab(_diag(["a", "b", "c"], [[0.0], [1.0], [2.0]]), _diag(["a", "x", "y"], [[0.0], [1.5], [2.0]], physics="Q"))
    assert act["divergence"] == "action_first" and act["first_action_divergence"] == 1 and act["action_diff_at_first"] == 0.5
    phy = RA.truth_ab(_diag(["a", "b"], [[0.0], [1.0]]), _diag(["a", "z"], [[0.0], [1.0]], physics="Q", truth={"o": [0.003, 0.004, 0, 0.2]}))
    assert phy["divergence"] == "physics_first" and phy["first_digest_divergence"] == 1 and not phy["S"]["physics_equal"]
    assert phy["S"]["truth_max_pos_m"] == pytest.approx(0.005) and phy["S"]["truth_max_yaw_rad"] == pytest.approx(0.2)
    short = RA.truth_ab(_diag(["a"], [[0.0]]), _diag(["a", "b"], [[0.0], [1.0]]))
    assert short["first_digest_divergence"] == 1                              # a longer trajectory diverges where the shorter ends
