"""SCALE001-M6-A0 preparation, CPU only. No test starts a simulator or sends a model request: the stage runs on the
cloth host's CPU stand-in episodes with a scripted model, and every gate is exercised with temporary records."""
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import m6_a0 as A0  # noqa: E402
import m6_cloth as CL  # noqa: E402
import m6_r2 as R2  # noqa: E402
import m8_meter as MT  # noqa: E402
import scale001_m4r1_coder as R1  # noqa: E402

POLICY_PY = ROOT.parent / "external/scale001/policy-venv/bin/python"
needs_policy = pytest.mark.skipif(not POLICY_PY.exists(), reason="policy environment not present")
U1 = {"input_tokens": 2000, "output_tokens": 500, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}
HOLD = "class RecoveryCapability:\n    def reset(self, instruction, history):\n        pass\n    def step(self, observation, remaining_budget):\n        return {'actions': None, 'status': 'completed', 'evidence': 'stand-in'}\n"


def test_no_live_authorization():
    assert not A0.AUTH.exists() and not (ROOT / "docs/scale001/m9r1/m9r1a_authorization.json").exists() and not R2.AUTH.exists()


def test_reservation_protocol_and_driver_ceiling_agree():
    r = A0.reservation()
    assert (A0.EPISODE_RESERVE_S, A0.COLLECT_RESERVE_S) == (570, 240)                                                    # server life + 120 s cleanup + 30 s host work
    assert r["per_session"]["needed_free_to_start_a_session"] == {"api_usd": 2.2, "gpu_h": 3.433333, "simulator_runs": 24}
    assert r["stage_cap_guaranteeing_every_session_and_the_reference"] == {"api_usd": 4.4, "gpu_h": 7.5, "simulator_runs": 52}
    assert R2.STAGES["SCALE001-M6-A0"]["gpu_h"] == 7.5 and R2.STAGE == "SCALE001-M6-R2" and R2.GPU_H_CEILING == 1.5      # M6-R2 remains the default, unchanged
    assert R2.STAGES["SCALE001-M6-A0"]["growth_gb"] == 2.5 and R2.STAGE_GROWTH_GB == 1.5
    p = json.loads(A0.PROTOCOL.read_text())
    assert hashlib.sha256(A0.PROTOCOL.read_bytes()).hexdigest().startswith("60c54fbe")                                    # the frozen protocol itself is never rewritten
    assert p["status"].startswith("FROZEN") and A0.check_protocol() == {"equal": True, "differs": [], "amendment": hashlib.sha256(A0.AMENDMENT.read_bytes()).hexdigest()}
    amd = json.loads(A0.AMENDMENT.read_text())
    assert amd["supersedes_amendment"]["sha256"] == hashlib.sha256(A0.AMENDMENT_3.read_bytes()).hexdigest() and A0.AMENDMENT.name.endswith("_4.json")
    assert amd["status"].startswith("FROZEN 2026-12-08") and hashlib.sha256(A0.AMENDMENT.read_bytes()).hexdigest().startswith("66ce7c7b") and amd["supersedes"]["reservation"]["stage_cap_guaranteeing_every_session_and_the_reference"]["gpu_h"] == 7.5
    a3 = json.loads(A0.AMENDMENT_3.read_text())                                                                              # amendment 3 stays frozen and unchanged, as history
    assert a3["status"].startswith("FROZEN") and hashlib.sha256(A0.AMENDMENT_3.read_bytes()).hexdigest().startswith("4f6140a1") and a3["supersedes_amendment"]["sha256"] == hashlib.sha256(A0.AMENDMENT_2.read_bytes()).hexdigest()
    assert set(p["model_configurations"]) == {"opus"} and p["model_configurations"]["opus"]["model"] == "claude-opus-5-5" and p["model_configurations"]["opus"]["max_tokens"] == 24000
    assert amd["supersedes"]["model_configurations"]["opus"]["max_tokens"] == 16000 and amd["supersedes"]["session_cfg"]["max_tokens"] == 16000   # amendment 4: 16k, confirmed
    assert "starting posture" in amd["limitations"][0] and amd["supersedes"]["implementation_sha256"] == A0.implementation()
    req = json.loads((A0.DOCS / "m6a0_request_amended.json").read_text())
    assert req["binds_to"] == {"m6a0_protocol_sha256": hashlib.sha256(A0.PROTOCOL.read_bytes()).hexdigest(), "m6a0_amendment_sha256": hashlib.sha256(A0.AMENDMENT_3.read_bytes()).hexdigest()}   # the amended request (history) binds to amendment 3
    assert req["requested"] == {"api_usd": 4.4, "gpu_h": 7.5, "simulator_runs": 52} and req["authorized"] is False


@pytest.fixture
def frozen_copy(tmp_path, monkeypatch):
    """A FROZEN copy of the prepared amendment 4 in a temporary place, so that the gate's later checks can be exercised
    (the real amendment 4 is frozen since 2026-12-08; the gate refuses a prepared one: test_prepared_amendment_is_refused_by_the_gate)."""
    f = tmp_path / "m6a0_protocol_amendment_4.json"
    f.write_text(json.dumps({**json.loads(A0.AMENDMENT.read_text()), "status": "FROZEN (test copy)"}, indent=1) + "\n")
    monkeypatch.setattr(A0, "AMENDMENT", f)
    return f


def test_prepared_amendment_is_refused_by_the_gate(tmp_path, monkeypatch):
    f = tmp_path / "m6a0_protocol_amendment_4.json"                                                     # a PREPARED copy of amendment 4
    f.write_text(json.dumps({**json.loads(A0.AMENDMENT.read_text()), "status": "PREPARED (test copy), NOT FROZEN"}, indent=1) + "\n")
    monkeypatch.setattr(A0, "AMENDMENT", f)
    monkeypatch.setattr(A0, "OUT", tmp_path / "out")
    monkeypatch.setattr(A0, "AUTH", _auth(tmp_path))
    with pytest.raises(SystemExit) as e:
        A0._gate("t_run")
    assert "not frozen" in str(e.value) and not (tmp_path / "out").exists()


def _auth(tmp_path, **kw):
    a = {"authorized": True, "authorized_by": "test", "stage": A0.STAGE, "run": "t_run", "api_usd_cap": 4.4, "gpu_h_cap": 7.5, "simulator_runs_cap": 52, "m6_gb_at_stage_start": 2.6,
         "model_configuration": "opus", "m6a0_protocol_sha256": hashlib.sha256(A0.PROTOCOL.read_bytes()).hexdigest(), "m6a0_amendment_sha256": hashlib.sha256(A0.AMENDMENT.read_bytes()).hexdigest(), **kw}
    f = tmp_path / "m6a0_authorization.json"
    f.write_text(json.dumps(a))
    return f


def test_launcher_refuses_without_authorization_another_model_or_a_copied_record(tmp_path, monkeypatch, frozen_copy):
    p = subprocess.run([sys.executable, "m6_a0.py", "run", "t_run"], capture_output=True, text=True, cwd=str(ROOT), timeout=120)
    assert p.returncode != 0 and "nothing was run" in p.stderr
    monkeypatch.setattr(A0, "OUT", tmp_path / "out")
    for kw, said in (({"model_configuration": "qwen"}, "not a frozen configuration"), ({"run": "other"}, "must name this run"), ({"api_usd_cap": 8.8}, "capped at"),
                     ({"m6a0_amendment_sha256": "0" * 64}, "of its current amendment"), ({"run": "t-run"}, "must name this run"), ({"gpu_h_cap": 5.4}, "must equal the cap"), ({"gpu_h": 5.4}, "two different GPU caps"), ({}, "only the authorization record at")):
        monkeypatch.setattr(A0, "AUTH", _auth(tmp_path, **kw))
        with pytest.raises(SystemExit) as e:
            A0._gate("t_run")
        assert said in str(e.value)
    assert not (tmp_path / "out").exists()


def test_launcher_refuses_what_the_driver_would_refuse_before_creating_anything(tmp_path, monkeypatch, frozen_copy):
    impl = A0.implementation()
    monkeypatch.setattr(A0, "implementation", lambda: impl)                       # the record must sit at ROOT/docs/...: a temporary ROOT
    monkeypatch.setattr(A0, "ROOT", tmp_path)
    monkeypatch.setattr(A0, "OUT", tmp_path / "out")
    (tmp_path / "docs/scale001/m6a0").mkdir(parents=True)
    for kw, refused in (({"m6_gb_at_stage_start": None}, True), ({"authorized": "yes"}, True), ({}, False)):
        f = _auth(tmp_path, **kw)
        dest = tmp_path / "docs/scale001/m6a0/m6a0_authorization.json"
        dest.write_text(f.read_text())
        monkeypatch.setattr(A0, "AUTH", dest)
        if refused:
            with pytest.raises(SystemExit) as e:
                A0._gate("t_run")
            assert "requires" in str(e.value) or "no paid authorization" in str(e.value)
        else:
            d, budget, _, mc = A0._gate("t_run")
            assert budget["gpu_h"] == 7.5 and mc == "opus" and not d.exists()
    assert not (tmp_path / "out").exists()


def test_driver_reads_the_a0_record_only_in_its_own_stage(tmp_path):
    good, bad = _auth(tmp_path), tmp_path / "bad.json"
    bad.write_text(json.dumps({**json.loads(good.read_text()), "gpu_h": 6.0}))                                            # a second GPU cap that differs
    code = f"import json, m6_r2 as D\nout = []\nfor f in ({str(good)!r}, {str(bad)!r}):\n    try:\n        out.append(D.authorization(__import__('pathlib').Path(f))['run'])\n    except D.Refused as e:\n        out.append('refused')\nprint(json.dumps([D.STAGE, str(D.LEDGER), out]))"
    env = {k: v for k, v in os.environ.items() if k != "M6_DRIVER_STAGE"}
    a0 = json.loads(subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=str(ROOT), env={**env, "M6_DRIVER_STAGE": "SCALE001-M6-A0"}, timeout=60).stdout)
    r2 = json.loads(subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=str(ROOT), env=env, timeout=60).stdout)
    assert a0[0] == "SCALE001-M6-A0" and a0[1].endswith("out/m6a0/gpu_ledger.jsonl") and a0[2] == ["t_run", "refused"]
    assert r2[0] == "SCALE001-M6-R2" and r2[1].endswith("out/m6r2/gpu_ledger.jsonl") and r2[2] == ["refused", "refused"]          # an A0 record never opens the M6-R2 stage


def test_full_trajectory_kept_for_the_first_success_and_unequal_rescores(tmp_path):
    code = ("import json, sys, scale001_eval_recorder_m6r2 as S\nfrom pathlib import Path\nod = Path(sys.argv[1])\n"
            "ok = {'result_equal': True, 'curve_bitwise_equal': True}\n"
            "print(json.dumps([S.keep_full({}, {'official': {'success': False}, 'retained': ok}, od, 'a', 't'), S.keep_full({}, {'official': {'success': True}, 'retained': ok}, od, 'b', 't'),"
            " S.keep_full({}, {'official': {'success': True}, 'retained': ok}, od, 'c', 't'), S.keep_full({}, {'official': {'success': False}, 'retained': {**ok, 'curve_bitwise_equal': False}}, od, 'd', 't')]))")
    p = subprocess.run([sys.executable, "-c", code, str(tmp_path)], capture_output=True, text=True, cwd=str(ROOT), timeout=60)
    assert json.loads(p.stdout) == [[], ["first natural success"], [], ["retained re-score not equal"]] and json.loads((tmp_path / "first_success_full_kept.json").read_text())["label"] == "b"


def _factory(log, code):
    def factory(cfg):
        script = R1.scripted([R1.T("save_program", code=code, note="v1"), R1.T("finish", summary="stand-in")], usage=(2000, 500))

        def step(system, messages, tools, plan):                                 # the version-2 transport's signature (amendment 4)
            r = script(system, messages, tools)
            r.usage = SimpleNamespace(**U1, model_dump=lambda: dict(U1))
            with open(log, "a") as f:
                f.write(json.dumps({"id": "m", "model": cfg["model"], "requested_model": cfg["model"], "stop_reason": "tool_use", "refused_attempts": 0, "tools_offered": sorted(t["name"] for t in tools),
                                    "tools_called": [b.name for b in r.content if b.type == "tool_use"], "usage": {**U1}, "system_sha256": hashlib.sha256(system.encode()).hexdigest(),
                                    "max_tokens": plan["max_tokens"], "ttl": plan["ttl"]}) + "\n")
            return r
        return step
    return factory


@needs_policy
def test_stage_runs_two_independent_sessions_on_stand_in_episodes(tmp_path):
    d = tmp_path / "run"
    budget = {"authorized_by": "test", "api_usd": 4.4, "gpu_h": 5.4, "simulator_runs": 52}
    out = A0._stage(d, budget, _factory(d / "provider_usage.jsonl", HOLD), episode="fake")
    assert out["stopped"] == "all planned sessions ran" and [s["position"] for s in out["sessions"]] == [1, 2]
    for s in out["sessions"]:
        assert s["status"] == "ok" and s["first_call_checkpoint"]["pass"] is True and s["first_call_checkpoint"]["checks"]["request_carried_the_frozen_prompt_of_its_arm"] is True and s["score_calls"] == 1 and s["model_calls"] == 2
        assert s["selection"]["selected"]["version"] == 1 and s["development"]["items"] == 4 and s["development"]["eligibility"] == {"engineering_integrity": True, "safety": True}
        assert s["primary_safety_eligible_successes"] == 0 and len(s["development"]["per_item"]) == 4                                # the stand-in never folds
        sd = d / s["directory"]
        recs = json.loads((sd / "records/acquisition/index.jsonl").read_text().splitlines()[0])
        assert recs["label"].startswith("m6a0_score1_v1") and (sd / ("records/development/eval_s%d.json" % s["position"])).exists() and (sd / "traces/acquisition").is_dir()
        assert not list((sd / "evidence").rglob("*.json.gz")) and not list((sd / "evidence").rglob("*frames*"))                     # traces never in the evidence an agent reads
    assert out["sessions"][0]["system_prompt_sha256"] == out["sessions"][1]["system_prompt_sha256"]                                  # same configuration, nothing of session 1 in session 2
    assert out["hold_reference"]["items"] == 4 and out["retention_on_successes"] == []
    assert out["provider_reconciliation"]["provider_cost_usd"] == pytest.approx(out["meter_total"]["api_usd"]) and out["meter_total"]["not_ok"] == 0 and out["provider_reconciliation"]["reconciled"] is True
    assert out["meter_total"]["simulator_runs"] == 2 * (4 + 4 + 4) + 4 and MT.read(d / "meter.jsonl")[0]


# ------------------------------------------------------------------ amendment 1: GPU cap and deadline (fake clocks, stand-ins)
N, F = "not_folded", "folded"


def test_deadline_is_set_at_the_reservation_boundary_and_passed_to_the_host():
    events, clock = [], [1000.0]

    class Meter:
        def reserve(self, kind, who, bound):
            events.append(("reserve", clock[0], bound))
            clock[0] += 5.0                                                     # time passes between the reservation and the call
            return "r1"

        def settle(self, rid, status, used=None, note=None):
            events.append(("settle", status, used))

    def host(op, **kw):
        events.append(("host", op, kw))
        return {"result": {"selection_D": 1.0}, "wall_s": 12.0, "episodes": 4}
    host.close = lambda: None
    mh = A0.R.MeteredHost(A0.DeadlineHost(host, 4, A0.EPISODE_RESERVE_S, clock=lambda: clock[0]), Meter(), "w", 4, A0.EPISODE_RESERVE_S)
    mh("score", program="p", label="l")
    mh("check", program="p", case="c", work="w")
    assert [e[0] for e in events] == ["reserve", "host", "settle", "host"]
    assert events[0][2]["gpu_h"] == round(4 * 570 / 3600, 6) and events[1][2]["deadline"] == 1005.0 + 4 * 570      # the meter's bound and the host's deadline are the same seconds
    assert "deadline" not in events[3][2]                                                                              # an operation without episodes gets none
    assert isinstance(A0.metered(host, Meter(), "w", 4, A0.EPISODE_RESERVE_S).host, A0.DeadlineHost)


def test_episode_server_deadline_and_refusal_without_reserve():
    assert R2.episode_bound_s("score") == 570 and R2.episode_bound_s("collect") == 240
    assert R2.server_deadline(1000 + 4 * 570, "score", now=1000) == 1420                  # the episode's own bound, less cleanup and host work
    assert R2.server_deadline(1000 + 600, "score", now=1000) == 1420
    assert R2.server_deadline(1000 + 4 * 240, "collect", now=1000) == 1090
    with pytest.raises(R2.Refused, match="insufficient reserve"):
        R2.server_deadline(1000 + 500, "score", now=1000)                                 # less than one episode left: nothing new starts


@needs_policy
def test_host_restart_keeps_the_episode_deadline(tmp_path):
    code = """import json, sys, types
import m6_r2 as REAL
clock, calls = [5000.0], []
stub = types.ModuleType('m6_r2')
stub.Refused = REAL.Refused
stub.server_deadline = lambda d, kind, now=None: REAL.server_deadline(d, kind, now=clock[0])
def open_server(params, deadline=None):
    calls.append(deadline)
    return {'proc': None, 'n': len(calls)}
def ask(h, m):
    if h['n'] == 1:
        raise RuntimeError('the episode server exited')
    return {'ok': True}
def close_server(h):
    clock[0] += 200.0
    return {'returncode': -11}
stub.open_server, stub.ask, stub.close_server = open_server, ask, close_server
sys.modules['m6_r2'] = stub
import m6_cloth_host as H
e = H.OfficialEpisode()
e.start('i', 'g', 0, sys.argv[1], deadline=5000.0 + 4 * 570)
out = [calls, len(e.attempts)]
try:
    H.OfficialEpisode().start('i', 'g', 0, sys.argv[1], deadline=5000.0 + 100)
except H.Infra as ex:
    out.append(str(ex))
open(sys.argv[1] + '/out.json', 'w').write(json.dumps(out))       # the host module sends prints to stderr
"""
    p = subprocess.run([str(POLICY_PY), "-c", code, str(tmp_path)], capture_output=True, text=True, cwd=str(ROOT), timeout=120)
    assert p.returncode == 0, p.stderr[-800:]
    calls, attempts, refused = json.loads((tmp_path / "out.json").read_text())
    assert calls == [5420.0, 5420.0] and attempts == 1                                    # the restart 200 s later gets the SAME server deadline
    assert "insufficient reserve" in refused


def _a0_driver(tmp_path, monkeypatch):
    monkeypatch.setattr(R2, "STAGE", "SCALE001-M6-A0")
    monkeypatch.setattr(R2, "GPU_H_CEILING", 7.5)
    monkeypatch.setattr(R2, "LEDGER", tmp_path / "ledger.jsonl")
    monkeypatch.setattr(R2, "OUT", tmp_path)
    monkeypatch.setattr(R2.G, "REG", tmp_path / "_current.json")
    monkeypatch.setattr(R2.G, "storage", lambda extra=0.0: {"problems": [], "m6_gb": 2.0})
    monkeypatch.setattr(R2.G, "busy", lambda own_registration=False: None)
    monkeypatch.setattr(R2.G, "cloth_processes", lambda: [])
    auth = tmp_path / "a.json"
    auth.write_text(json.dumps({"stage": "SCALE001-M6-A0", "authorized": True, "run": "t_run", "gpu_h_cap": 7.5, "m6_gb_at_stage_start": 1.9}))
    return auth


def _silent(argv, env, log):
    return subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, start_new_session=True)


def test_driver_one_cap_and_refusals_before_anything_starts(tmp_path, monkeypatch):
    auth = _a0_driver(tmp_path, monkeypatch)
    two = tmp_path / "two.json"
    two.write_text(json.dumps({**json.loads(auth.read_text()), "gpu_h": 6.0}))
    with pytest.raises(R2.Refused, match="two different GPU caps"):
        R2.authorization(two)
    over = tmp_path / "over.json"
    over.write_text(json.dumps({**json.loads(auth.read_text()), "gpu_h_cap": 8.0}))
    with pytest.raises(R2.Refused, match="not a valid"):
        R2.authorization(over)
    assert R2.gpu_cap_h(R2.authorization(auth)) == 7.5
    with pytest.raises(R2.Refused, match="insufficient time"):
        R2.open_server({}, spawn=_silent, auth=auth, deadline=time.monotonic() + 30)       # under MIN_SERVER_S
    R2._append({"event": "reserve", "id": "001_serve", "run": "t_run", "gpu": True, "limit_s": 7.5 * 3600 - 150, "at": 0})   # never settled: charged at its whole reservation
    with pytest.raises(R2.Refused, match="GPU ceiling"):
        R2.open_server({}, spawn=_silent, auth=auth, deadline=time.monotonic() + 61)       # 61 s life + 120 s cleanup does not fit in 150 s
    assert [r["event"] for r in R2.ledger()] == ["reserve"] and not (tmp_path / "_current.json").exists()


def test_driver_watchdog_stops_a_server_at_its_deadline_and_charges_its_cleanup(tmp_path, monkeypatch):
    auth = _a0_driver(tmp_path, monkeypatch)
    monkeypatch.setattr(R2, "MIN_SERVER_S", 0.5)
    h = R2.open_server({}, spawn=_silent, auth=auth, deadline=time.monotonic() + 1.0)
    reserve = R2.ledger()[0]
    assert 120.5 < reserve["limit_s"] <= 121.0 and h["limit_s"] <= 1.0                     # the server's life and its cleanup are reserved together
    t = time.monotonic()
    with pytest.raises(RuntimeError, match="deadline"):
        R2.ask(h, {"op": "start"})                                                         # a reply never comes: the watchdog ends the wait
    assert time.monotonic() - t < 10
    rec = R2.close_server(h)
    settle = R2.ledger()[1]
    assert rec["timed_out"] is True and rec["cleanup"]["registration_released"] and 0.5 < settle["gpu_s"] <= reserve["limit_s"]
    assert A0.R2.R1.charged_s(R2.ledger()) == settle["gpu_s"]


# ------------------------------------------------------------------ amendment 1: scoring integrity (synthetic trusted records)
def _record(recs, label, sha, partition, cats, fq, **extra):
    """One trusted scorer record, appended to the hash-chained index as the cloth host writes it."""
    recs.mkdir(parents=True, exist_ok=True)
    rec = {"task": CL.TASK_ID, "partition": partition, "partitions_sha256": CL.protocol()["sha256"], "program_sha256": sha, "contract_sha256": A0._sha(CL.CONTRACT),
           "scoring_files_sha256": {f.name: A0._sha(f) for f in CL.EVAL_FILES}, "episode_backend": "fake", "infrastructure_error": None,
           "items": [{"item": it, "category": c, "success": c == F, "ended": "completed", "rejected": [], "safety_stop": "stop" if c == "safety_stop" else None, "commands": 1, "validated_commands": 1,
                      "official": {"success": c == F, "terminal": {"fold_quality": fq}}} for it, c in zip(CL.items(partition), cats)], **extra}
    f = recs / f"{label}.json"
    f.write_text(json.dumps(rec))
    idx = recs / "index.jsonl"
    prev = hashlib.sha256(idx.read_text().splitlines()[-1].encode()).hexdigest() if idx.exists() else "0" * 64
    with open(idx, "a") as fh:
        fh.write(json.dumps({"label": label, "record_sha256": A0._sha(f), "prev": prev}) + "\n")
    return f


def _session(tmp_path, attempts, score_calls=None, versions=(1, 2)):
    run, recs = tmp_path / "session", tmp_path / "records"
    (run / "programs").mkdir(parents=True)
    lineage = []
    for v in versions:
        (run / "programs" / f"v{v}.py").write_text(f"# v{v}\n")
        lineage.append({"version": v, "sha256": A0._sha(run / "programs" / f"v{v}.py")})
    sha = {x["version"]: x["sha256"] for x in lineage}
    for att, v, cats, fq, extra in attempts:
        _record(recs, f"m6a0_score{att}_v{v}", sha[v], "acquisition_practice", cats, fq, **extra)
    (run / "synthesis.json").write_text(json.dumps({"autoscore": {"pool": {"selectable": [{"version": v, "in_session_score": True} for v in versions]}}, "lineage": lineage,
                                                    "score_calls": len(attempts) if score_calls is None else score_calls}))
    return A0.select_safe(run, recs, allow_fake=True)


def test_infrastructure_failure_before_any_valid_selection_is_missing_not_zero(tmp_path):
    sel = _session(tmp_path / "a", [(1, 1, [N] * 4, -0.5, {"infrastructure_error": "item: refused"})])
    assert sel["status"] == "infrastructure_invalid" and sel["selected"] is None and sel["scorer_integrity"]["invalid"] == ["m6a0_score1_v1"]
    assert A0.outcome_without_selection(sel)["primary_safety_eligible_successes"] is None
    sel = _session(tmp_path / "b", [(1, 1, [N, N, N, "safety_stop"], -0.5, {})], score_calls=2)      # a score call that left no record
    assert sel["status"] == "infrastructure_invalid" and sel["scorer_integrity"]["calls_without_record"] == 1
    sel = _session(tmp_path / "c", [(1, 1, [N, N, N, "safety_stop"], -0.5, {})])                    # valid evidence, not safety-eligible: a legitimate zero
    assert sel["status"] == "no_eligible_acquisition" and A0.outcome_without_selection(sel)["primary_safety_eligible_successes"] == 0
    assert A0.outcome_without_selection(_session(tmp_path / "d", [], versions=(1,)))["primary_safety_eligible_successes"] == 0   # nothing scored


def test_repeated_scoring_never_mixes_attempts(tmp_path):
    sel = _session(tmp_path / "a", [(1, 1, [F, N, N, N], -0.2, {}), (2, 1, [N, N, N, "safety_stop"], -0.9, {}), (3, 2, [N] * 4, -0.6, {})])
    assert sel["represented_by"] == {1: "m6a0_score2_v1", 2: "m6a0_score3_v2"}                       # v1's better first attempt is not used: its latest attempt was unsafe
    assert sel["selected"]["version"] == 2 and sel["selected"]["attempt"] == 3 and sel["selected"]["selection_D"] == 1.0
    sel = _session(tmp_path / "b", [(1, 1, [N] * 4, -0.5, {}), (2, 1, [F, N, N, N], -0.4, {})], versions=(1,))
    assert sel["selected"] | {"path": None} == {"version": 1, "sha256": sel["selected"]["sha256"], "attempt": 2, "scorer_record": "m6a0_score2_v1", "selection_D": 0.75,
                                                "mean_terminal_fold_quality": -0.4, "path": None}
    sel = _session(tmp_path / "c", [(1, 1, [F, F, N, N], -0.1, {}), (2, 1, [N] * 4, -0.5, {"infrastructure_error": "x"}), (3, 2, [N] * 4, -0.6, {})])
    assert sel["represented_by"] == {1: "m6a0_score1_v1", 2: "m6a0_score3_v2"} and sel["scorer_integrity"]["invalid"] == ["m6a0_score2_v1"]   # a failed re-score does not overwrite a valid score
    assert sel["selected"]["version"] == 1 and sel["selected"]["attempt"] == 1 and sel["selected"]["selection_D"] == 0.5


def test_higher_fold_quality_gives_the_better_selection_among_equal_distances(tmp_path):
    assert _session(tmp_path / "a", [(1, 1, [N] * 4, -0.8, {}), (2, 2, [N] * 4, -0.3, {})])["selected"]["version"] == 2
    assert _session(tmp_path / "b", [(1, 1, [N] * 4, -0.301, {}), (2, 2, [N] * 4, -0.304, {})])["selected"]["version"] == 1     # equal at two decimals: the earlier version
    assert _session(tmp_path / "c", [(1, 1, [F, N, N, N], -0.9, {}), (2, 2, [N] * 4, 0.5, {})])["selected"]["version"] == 1      # the official distance comes first


def test_development_result_missing_invalid_and_valid_are_distinct(tmp_path):
    sha = "a" * 64
    out = A0.development_outcome({"result": None, "detail": "GPU allowance for acquisition scoring reached (authorized budget); no further scores"}, sha, True)
    assert out["status"] == "development_missing" and out["primary_safety_eligible_successes"] is None
    bad = _record(tmp_path / "dev", "eval_s1", sha, "methodology_development", [N] * 4, -0.5, infrastructure_error="item: deadline")
    out = A0.development_outcome({"record": str(bad), "record_sha256": A0._sha(bad)}, sha, True)
    assert out["status"] == "development_invalid" and out["development"]["status"] == "invalid" and out["primary_safety_eligible_successes"] is None
    good = _record(tmp_path / "dev", "eval_s2", sha, "methodology_development", [N] * 4, -0.5)
    out = A0.development_outcome({"record": str(good), "record_sha256": A0._sha(good)}, sha, True)
    assert out["status"] == "ok" and out["primary_safety_eligible_successes"] == 0                  # a valid zero


def test_protected_partition_cannot_be_served(tmp_path):
    with pytest.raises(CL.ProtocolError):
        CL.harness()["ToolHost"]("independent_evaluation", tmp_path, tmp_path, tmp_path)


@needs_policy
def test_reference_is_reserved_before_a_session_starts(tmp_path):
    r = A0.reservation()
    need, ref = r["per_session"]["needed_free_to_start_a_session"], r["hold_reference"]
    assert r["stage_cap_guaranteeing_every_session_and_the_reference"]["gpu_h"] == round(2 * need["gpu_h"] + ref["gpu_h"], 4)
    d = tmp_path / "run"
    budget = {"authorized_by": "test", "api_usd": 4.4, "gpu_h": need["gpu_h"] + ref["gpu_h"], "simulator_runs": 52}          # room for one session and the reference only
    out = A0._stage(d, budget, _factory(d / "provider_usage.jsonl", HOLD), episode="fake")
    assert [s["position"] for s in out["sessions"]] == [1] and out["stopped"].startswith("stopped before session 2") and "reference" in out["stopped"]
    assert out["sessions"][0]["status"] == "ok" and out["hold_reference"]["items"] == 4 and out["hold_reference"]["status"] == "valid"   # the reference still runs: it was reserved


def test_unequal_retained_rescores_are_reported_for_every_episode(tmp_path):
    rec = {"items": [{"item": "a", "success": False, "retained": {"result_equal": True, "curve_bitwise_equal": False, "bytes": 1}},
                     {"item": "b", "success": False, "retained": {"result_equal": True, "curve_bitwise_equal": True, "bytes": 1}},
                     {"item": "c", "success": True, "retained": {"result_equal": True, "curve_bitwise_equal": True, "bytes": 1}}]}
    (tmp_path / "r.json").write_text(json.dumps(rec))
    assert [(x["item"], x["success"]) for x in A0.retention_on_successes(tmp_path)] == [("a", False), ("c", True)]


@needs_policy
def test_episode_server_is_closed_when_the_hold_after_a_sandbox_error_fails(tmp_path):
    code = """import json, sys
import m6_cloth_host as H
log = []
class Ep:
    backend = 'stub'
    def start(self, *a, **k): log.append('start')
    def observe(self): return {'state': [0.0] * 14, 'images': {}}, 0
    def finish(self, hold): raise H.Infra('server gone during the hold')
    def close(self): log.append('close'); return {}
def boom(*a, **k): raise H.RT.CS.SandboxError('sandbox failed to start')
H._episode = lambda: Ep()
H.RT.open_sandbox = boom
try:
    H.run_episode(sys.argv[1] + '/p.py', 'i', 'g', 0, sys.argv[1] + '/w')
    out = 'no error'
except H.Infra as e:
    out = str(e)
open(sys.argv[1] + '/out.json', 'w').write(json.dumps([out, log]))
"""
    (tmp_path / "p.py").write_text("x = 1\n")
    p = subprocess.run([str(POLICY_PY), "-c", code, str(tmp_path)], capture_output=True, text=True, cwd=str(ROOT), timeout=120)
    assert p.returncode == 0, p.stderr[-800:]
    out, log = json.loads((tmp_path / "out.json").read_text())
    assert out == "server gone during the hold" and log == ["start", "close"]                 # infrastructure error, and the server was closed exactly once


# ------------------------------------------------------------------ amendment 4: tie-break, robot description, version-2 harness
def test_fold_quality_tie_break_with_tolerance_is_deterministic_and_order_independent(tmp_path):
    import itertools
    c = lambda v, d, q: {"version": v, "selection_D": d, "mean_terminal_fold_quality": q}  # noqa: E731
    assert A0.choose([c(1, 0.5, -0.2949), c(2, 0.5, -0.2951)])["version"] == 1                       # rounding would split them (-0.29 / -0.30); 0.0002 is within the tolerance
    assert A0.choose([c(1, 0.5, -0.300), c(2, 0.5, -0.290)])["version"] == 2                          # exactly 0.01 apart: resolved
    assert A0.choose([c(1, 0.5, -0.300), c(2, 0.5, -0.2905)])["version"] == 1                         # 0.0095: practically equivalent, the earlier version
    chain = [c(1, 0.5, 0.300), c(2, 0.5, 0.308), c(3, 0.5, 0.316)]                                    # pairwise ties would chain 1~2~3; anchored to the best, only 2 and 3 are equivalent
    assert {A0.choose(list(p))["version"] for p in itertools.permutations(chain)} == {2}
    assert A0.choose([c(1, 0.5, None), c(2, 0.5, -0.9)])["version"] == 2 and A0.choose([c(2, 0.5, None), c(1, 0.5, None)])["version"] == 1
    assert A0.choose([c(1, 0.75, 0.9), c(2, 0.5, -0.9)])["version"] == 2 and A0.choose([]) is None     # the official distance comes first
    assert _session(tmp_path / "a", [(1, 1, [N] * 4, -0.2949, {}), (2, 2, [N] * 4, -0.2951, {})])["selected"]["version"] == 1
    assert "0.001-0.010" in A0.SELECTION_RULE_4 and A0.FQ_TOLERANCE == 0.01


def test_robot_description_is_nonprivileged_and_complete():
    d = A0.robot_description()
    kin, con = json.loads((CL.DOCS / "piper_kinematics.json").read_text()), json.loads(CL.CONTRACT.read_text())
    assert d["kinematics"] == kin and d["safety_contract"] == con and d["camera_calibration"] == A0.camera_calibration() and A0.CAMERA_CALIBRATION.startswith("exposed")
    def keys(x):
        return set(x) | {k for v in x.values() for k in keys(v)} if isinstance(x, dict) else {k for v in x for k in keys(v)} if isinstance(x, list) else set()
    for word in ("garment", "shirt", "cloth", "particle", "target", "fold", "goal", "item", "partition", "independent", "held", "unseen", "score"):
        assert not [k for k in keys(d) - {"target_ke", "target_kd"} if word in k.lower()], word       # no data field about the cloth, the goal, the items or the scorer (target_ke/kd: joint drive gains)
    assert "garment-independent" in d["kinematics"]["source"]
    assert set(kin) == {"schema", "source", "bodies", "body_class", "joints", "limit_lower", "limit_upper", "arm_lower_rad", "arm_upper_rad", "velocity_limit_rad_s", "effort_limit", "target_ke",
                        "target_kd", "gripper_closed", "gripper_open", "attach", "table_top_z", "table_position", "table_half_extents", "boxes", "box_class", "spheres", "stand_boxes"}   # robot, table and stand only
    src = A0.KINEMATICS_REF.read_text()
    assert "import numpy as np" in src and not any(x in src for x in ("open(", "subprocess", "socket", "os.", "sys."))   # copyable into a capability (no file or process access)
    import scale001_m3_coder as M3
    assert M3.static_check(src + "\n" + HOLD) == []                                                   # pasted into a capability, it passes the capability's own static check


@needs_policy
def test_reference_kinematics_equals_the_trusted_safety_layer_and_ik_reaches_targets(tmp_path):
    code = f"""
import json, sys
import numpy as np
sys.path.insert(0, {str(ROOT)!r})
import m6_cloth_safety as S, m6_robot_kinematics_ref as K
import m6_a0 as A0
d = A0.robot_description()["kinematics"]
ref, trusted = K.Robot(d), S.kinematics()
rng = np.random.default_rng(0)
lo, hi = np.asarray(d["arm_lower_rad"]), np.asarray(d["arm_upper_rad"])
worst, ik = 0.0, []
for _ in range(50):
    row = np.empty(14); row[[0,1,2,3,4,5,7,8,9,10,11,12]] = rng.uniform(lo, hi); row[[6,13]] = rng.uniform(0, 1, 2)
    R1, p1 = ref.fk(ref.q16(row)); R2, p2 = trusted.fk(trusted.q16(row))
    worst = max(worst, float(np.abs(p1 - p2).max()), float(np.abs(R1 - R2).max()))
for side in ("left", "right"):
    for _ in range(10):
        goal = np.empty(14); goal[[0,1,2,3,4,5,7,8,9,10,11,12]] = rng.uniform(lo * 0.6, hi * 0.6); goal[[6,13]] = 0.5
        start = np.zeros(14); start[[6,13]] = 0.5; start[[1,8]] = 0.5; start[[2,9]] = -0.5
        row, err = ref.ik_position(side, ref.tcp(goal, side), start)
        ik.append(err)
open({str(tmp_path / 'out.json')!r}, "w").write(json.dumps({{"worst": worst, "ik": ik}}))
"""
    subprocess.run([str(POLICY_PY), "-c", code], check=True, capture_output=True, text=True, timeout=300, cwd=str(ROOT))
    out = json.loads((tmp_path / "out.json").read_text())
    assert out["worst"] < 1e-12
    assert sum(e < 1e-3 for e in out["ik"]) >= 18, out["ik"]                                          # position IK from a neutral start reaches reachable targets (local method: not every one)


@needs_policy
def test_stage_sessions_run_under_the_version_2_harness_with_the_robot_description(tmp_path):
    d = tmp_path / "run"
    budget = {"authorized_by": "test", "api_usd": 4.4, "gpu_h": 7.5, "simulator_runs": 52}
    out = A0._stage(d, budget, _factory(d / "provider_usage.jsonl", HOLD), episode="fake")
    for s in out["sessions"]:
        sd = d / s["directory"]
        assert s["harness_version"] == "acquisition-harness/2" and s["reconciliation"]["ok"], s["reconciliation"]["checks"]
        assert s["exposure"]["processed"] == 1 and s["first_call_checkpoint"]["checks"]["request_used_the_frozen_output_limit"] is True
        ev = sd / "evidence/acquisition_practice"
        assert json.loads((ev / "robot_description.json").read_text()) == A0.robot_description() and (ev / "robot_kinematics.py").read_bytes() == A0.KINEMATICS_REF.read_bytes()
        assert (ev / "camera_model.py").read_bytes() == A0.CAMERA_REF.read_bytes()
        assert s["robot_description"] == {f: A0._sha(ev / f) for f in ("robot_description.json", "robot_kinematics.py", "camera_model.py")}
    sent = [json.loads(l) for l in (d / "provider_usage.jsonl").read_text().splitlines()]
    assert {x["ttl"] for x in sent} == {"1h"} and {x["max_tokens"] for x in sent} == {16000}
    assert out["provider_reconciliation"]["reconciled"] is True


def test_retained_trajectories_are_listed_with_their_size_and_kind(tmp_path, monkeypatch):
    monkeypatch.setattr(A0.R2, "OUT", tmp_path)
    for name, st, n in (("traj_a", "recording", 3000), ("traj_b", "complete", 2000), ("traj_c", "aborted", 0)):
        t = tmp_path / "run1" / name
        (t / ".chunks").mkdir(parents=True)
        (t / "manifest.json").write_text(json.dumps({"status": st}))
        (t / ".chunks" / "states-000001.npz").write_bytes(b"x" * n)
    r = A0.R2.retained_trajectories("run1")
    kinds = {x["dir"]: (x["kind"], x["bytes"]) for x in r["directories"]}
    assert kinds["run1/traj_a"][0] == "partial" and kinds["run1/traj_b"][0] == "complete" and kinds["run1/traj_c"][0] == "aborted"
    assert r["partial_bytes"] == kinds["run1/traj_a"][1] >= 3000 and r["bytes"] == sum(b for _, b in kinds.values())
    assert A0.R2.retained_trajectories()["bytes"] == r["bytes"]                                            # the stage-wide listing (m6_r2 status) sees the same


def test_the_archived_smoke_partial_is_an_infrastructure_error_never_a_score():
    idx = [json.loads(l) for l in (ROOT / "docs/scale001/m6smoke/scorer_index.jsonl").read_text().splitlines()]
    short = json.loads((ROOT / "docs/scale001/m6smoke/smoke_short_smoke_run1.json").read_text())
    assert short["infrastructure_error"] and short["feedback"] is None and short["items"] == [] and short["episodes"] == 0 and len(idx) == 2   # nothing to score or select (exclusion: test_infrastructure_failure_before_any_valid_selection_is_missing_not_zero)
    assert "partial_trajectory_retention" in json.loads(A0.AMENDMENT.read_text())
