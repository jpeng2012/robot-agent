"""SCALE001-M8-R1: real-execution readiness (no model call, no simulator, no GPU). Everything that would be a paid
request is a scripted model step; everything that would be a simulator episode is the CPU stand-in of the insertion
host. These tests show that the real interfaces work and fail closed; they measure nothing about insertion."""
import copy
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
import m8_boundary as B  # noqa: E402
import m8_harness as H  # noqa: E402
import m8_insert as IN  # noqa: E402
import m8_loop as L  # noqa: E402
import m8_meter as MT  # noqa: E402
import m8_mock as MOCK  # noqa: E402
import m8_real as REAL  # noqa: E402
import m8_sandbox as SB  # noqa: E402
import scale001_m4a1_coder as A1  # noqa: E402
import scale001_m4r1_coder as R1  # noqa: E402
import test_scale001_m8 as R0  # noqa: E402

POLICY_PY = ROOT.parent / "external/scale001/policy-venv/bin/python"
needs_policy_env = pytest.mark.skipif(not POLICY_PY.exists(), reason="policy environment not present")


@pytest.fixture(autouse=True)
def _no_official_tool_host(monkeypatch):
    """No test in this file may start the installed simulator. On 2026-12-06 a gate test did: it relied on the protocol
    being unfrozen to be refused, and after the freeze its first case ran P0's input recording (four official episodes).
    Every in-process tool host must now be the CPU stand-in, whatever a gate decides."""
    real = IN.ToolHost.__init__

    def init(self, partition, records, evidence, episode="official", **kw):
        if episode != "fake":
            raise RuntimeError("a test tried to start an official tool host")
        real(self, partition, records, evidence, episode=episode, **kw)
    monkeypatch.setattr(IN.ToolHost, "__init__", init)
BUDGET = {"authorized_by": "test", "api_usd": 5.0, "gpu_h": 10.0, "simulator_runs": 1000}
CFG = {"model": "claude-opus-5-5", "max_tokens": 1000}
CALL_USD = (2000 * 4.00 + 500 * 20.00) / 1e6                  # one scripted response (2000 in, 500 out) at the project price table

SEARCH = REAL.MOCK_CAPABILITY
PUSH = "class RecoveryCapability:\n    def reset(self, instruction, history):\n        self.n = 0\n    def step(self, observation, remaining_budget):\n        self.n += 1\n        if self.n > 1:\n            return {'actions': None, 'status': 'completed', 'evidence': 'pushed'}\n        return {'actions': [[0, 0, -0.03, 0, 0, 0, 1.0, 10.0]], 'status': 'continue', 'evidence': 'down'}\n"
TOO_FAR = PUSH.replace("-0.03", "-0.5")
PROPOSE = REAL.MOCK_PROPOSAL


def _m9r1_runs_are_only_the_authorized_a_run():
    """Before 2026-12-07 no M9-R1 run existed. Since then exactly one: the M9-R1-A run the user authorized in writing,
    whose authorization is archived beside its copied records; no live record and nothing of M9-R1-B."""
    out = ROOT.parent / "external/scale001/out/m9r1"
    arch = ROOT / "docs/scale001/m9r1/m9r1a_run1/m9r1a_authorization.archived.json"
    return (sorted(x.name for x in out.iterdir()) == ["m9r1a_run1"] and arch.exists() and json.loads(arch.read_text())["run"] == "m9r1a_run1"
            and not (ROOT / "docs/scale001/m9r1/m9r1a_authorization.json").exists() and not (ROOT / "docs/scale001/m9r1/m9r1b_authorization.json").exists())


def scripted(*seq, usage=(2000, 500)):
    return lambda cfg=None: R1.scripted(list(seq), usage=usage)


# ------------------------------------------------------------------ trusted accounting
def test_meter_reserves_before_and_settles_from_trusted_numbers(tmp_path):
    m = MT.Meter(tmp_path / "m.jsonl", {**BUDGET, "api_usd": 1.0})
    rid = m.reserve("inner_coder_call", "c000", {"api_usd": 0.6, "model_calls": 1})
    assert m.spent()["api_usd"] == 0 and m.committed()["api_usd"] == 0.6                     # an open reservation already counts against the budget
    with pytest.raises(MT.Refused):
        m.reserve("inner_coder_call", "c000", {"api_usd": 0.5})
    m.settle(rid, "ok", {"api_usd": 0.1, "model_calls": 1}, tokens={"input_tokens": 10, "output_tokens": 5})
    assert m.spent()["api_usd"] == 0.1 and m.since(0)["tokens"]["input_tokens"] == 10 and m.since(0)["by_kind"]["inner_coder_call"] == 1
    r2 = m.reserve("simulator_run", "c000", {"gpu_h": 0.5, "simulator_runs": 4})
    m.settle(r2, "failed")                                                                   # no trusted usage report: charged at the bound, never at zero
    assert m.spent()["gpu_h"] == 0.5 and m.spent()["simulator_runs"] == 4 and m.since(0)["not_ok"] == 1
    for bad in ({"api_usd": -1}, {"api_usd": float("nan")}, {"api_usd": "1"}, {"credit": 1}):
        with pytest.raises(ValueError):
            m.reserve("inner_coder_call", "c", bad)
    with pytest.raises(ValueError):
        m.reserve("candidate_refund", "c", {})
    with pytest.raises(MT.LedgerError):
        m.settle(rid, "ok", {})                                                              # settled once
    refused = [r for r in MT.read(m.path)[0] if r["event"] == "refused"]
    assert len(refused) == 1 and refused[0]["over"] == ["api_usd"]


def test_meter_charges_interrupted_operations_and_detects_edits(tmp_path):
    m = MT.Meter(tmp_path / "m.jsonl", BUDGET)
    m.reserve("simulator_run", "c001", {"gpu_h": 0.25, "simulator_runs": 3})                 # never settled: the process died
    m2 = MT.Meter(tmp_path / "m.jsonl", BUDGET)
    assert m2.spent()["gpu_h"] == 0.25 and [r["status"] for r in MT.read(m2.path)[0] if r["event"] == "settle"] == ["interrupted"]
    with pytest.raises(MT.LedgerError):
        MT.Meter(tmp_path / "m.jsonl", {**BUDGET, "api_usd": 500.0})                        # another budget: refused, not adopted
    head = m2.head()
    lines = m2.path.read_text().splitlines()
    m2.path.write_text("\n".join([lines[0], lines[1].replace("0.25", "0.01"), *lines[2:]]) + "\n")
    with pytest.raises(MT.LedgerError):
        MT.read(m2.path)
    m2.path.write_text("\n".join(lines[:-1]) + "\n")                                         # dropping the last row changes the head a seal stored
    assert MT.read(m2.path)[1] != head


def test_metered_model_step_uses_the_response_usage_and_cannot_run_unreserved(tmp_path):
    m = MT.Meter(tmp_path / "m.jsonl", BUDGET)
    step = m.model_step("c000", CFG, R1.scripted([R1.T("finish", summary="x")], usage=(2000, 500)))
    step("system", [{"role": "user", "content": "hi"}], [])
    u = m.since(0)
    assert abs(u["api_usd"] - CALL_USD) < 1e-9 and u["model_calls"] == 1 and u["tokens"] == {"input_tokens": 2000, "output_tokens": 500, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}
    called = []
    tight = MT.Meter(tmp_path / "t.jsonl", {**BUDGET, "api_usd": 0.001})
    with pytest.raises(MT.Refused):
        tight.model_step("c", CFG, lambda *a: called.append(1))("system", [], [])
    assert called == [] and tight.spent()["api_usd"] == 0                                    # the request was never made
    fail = MT.Meter(tmp_path / "f.jsonl", BUDGET)
    with pytest.raises(ConnectionError):
        fail.model_step("c", CFG, R1.scripted([], raise_at=1))("system", [], [])
    rows = [r for r in MT.read(fail.path)[0] if r["event"] == "settle"]
    assert rows[0]["status"] == "failed" and rows[0]["charged"]["api_usd"] > 0               # a failed request is charged at its bound
    odd = MT.Meter(tmp_path / "o.jsonl", BUDGET)
    odd.model_step("c", {**CFG, "model": "claude-opus-5-5"}, R1.scripted([R1.T("finish", summary="x")]))("s", [], [])
    assert odd.since(0)["not_ok"] == 0


def test_metered_host_reserves_each_score_and_a_refusal_ends_scoring_like_the_h0_gpu_guard(tmp_path):
    class Host:
        calls = 0

        def __call__(self, op, **kw):
            Host.calls += 1
            return {"result": {"selection_D": 1.0}, "wall_s": 360.0, "episodes": 4} if op == "score" else {"bounds": {}}

        def close(self):
            pass
    m = MT.Meter(tmp_path / "m.jsonl", {**BUDGET, "gpu_h": 0.5})
    h = REAL.MeteredHost(Host(), m, "c000", episodes=4, episode_wall_s=300)
    assert h("bounds") == {"bounds": {}} and m.mark() == 1                                    # only scores are metered
    assert h("score", program="p", label="a")["result"] and m.spent() == {"api_usd": 0, "gpu_h": 0.1, "simulator_runs": 4, "model_calls": 0, "wall_s": 360.0}
    r = h("score", program="p", label="b")                                                    # 0.1 spent + 0.333 bound fits; the third does not
    r3 = h("score", program="p", label="c")
    assert r["result"] and r3["result"] is None and any(k in r3["detail"] for k in A1.STOPS) and Host.calls == 3
    with pytest.raises(ValueError, match="not metered"):
        h("anything_else")                                                                    # an operation that might start episodes is never passed through unmetered
    assert Host.calls == 3


# ------------------------------------------------------------------ insertion backend: protocol, validation, harness
def test_protocol_partitions_are_disjoint_and_official_and_demonstration_seeds_are_refused(tmp_path):
    p = IN.protocol()
    seeds = [s for n in IN.PARTITIONS for s in p["partitions"][n]["seeds"]]
    assert len(seeds) == len(set(seeds)) == 44 and not any(s in IN.OFFICIAL_SEEDS or s in IN.DEMONSTRATION_SEEDS for s in seeds)
    assert p["partitions"]["official_benchmark"]["seeds"] == list(range(10)) and p["status"].startswith("FROZEN") and "NOT FROZEN" not in p["status"]
    assert not any(s in r for s in seeds for r in B.PROTECTED_SEEDS)                          # nothing collides with the historical protected scene seeds
    raw = json.loads(IN.PROTOCOL.read_text())
    for name, seeds, why in (("acquisition_practice", [3, 2001], "official"), ("acquisition_practice", [150, 2001], "demonstration"), ("methodology_development", [2000, 3001], "both"),
                             ("independent_evaluation", [4000, 4000], "distinct"), ("adapter_diagnostics", [], "non-empty")):
        bad = copy.deepcopy(raw)
        bad["partitions"][name]["seeds"] = seeds
        (tmp_path / "p.json").write_text(json.dumps(bad))
        with pytest.raises(IN.ProtocolError, match=why):
            IN.protocol(tmp_path / "p.json")
    for part in ("official_benchmark", "nope"):
        with pytest.raises(IN.ProtocolError):
            IN.items(part)
        with pytest.raises(IN.ProtocolError):
            IN.ToolHost(part, tmp_path / "r", tmp_path / "e", episode="fake")                 # no host is ever started for the official seeds
    assert IN.items("acquisition_practice") == ["acq01", "acq02", "acq03", "acq04"]          # opaque names: a coder never sees a seed


def test_chunk_validation_rejects_whole_chunks_and_never_clips():
    ok = [0, 0, -0.01, 0, 0, 0, 1.0, 0]
    assert IN.validate_chunk([ok], 10) == [] and IN.validate_chunk([ok] * 16, 16) == [] and IN.validate_chunk([[0, 0, 0, 0, 0, 0.08, 1.0, 25.0]], 5) == []
    bad = {"too many": [ok] * 17, "over budget": [ok] * 3, "translation": [[0.2, 0, 0, 0, 0, 0, 10.0, 0]], "speed": [[0, 0, -0.05, 0, 0, 0, 1.0, 0]], "rot speed": [[0, 0, 0, 0.2, 0, 0, 1.0, 0]],
           "duration": [[0, 0, 0, 0, 0, 0, 0.01, 0]], "long": [[0, 0, 0, 0, 0, 0, 121.0, 0]], "force low": [[0, 0, 0, 0, 0, 0, 1.0, 0.5]], "force high": [[0, 0, 0, 0, 0, 0, 1.0, 60.0]],
           "nan": [[float("nan"), 0, 0, 0, 0, 0, 1.0, 0]], "inf": [[0, 0, 0, 0, 0, 0, float("inf"), 0]], "width": [[0, 0, 0, 0, 0, 0, 1.0]], "empty": [], "not rows": "delta", "bool": [[True, 0, 0, 0, 0, 0, 1.0, 0]]}
    for name, chunk in bad.items():
        assert IN.validate_chunk(chunk, 2 if name == "over budget" else 20), name
    slow = [[0, 0, 0, 0, 0, 0, 120.0, 0]] * 16                                                 # each command is legal; together they outlast the episode
    assert IN.validate_chunk(slow, 16) == [] and IN.validate_chunk(slow, 16, time_left=300.0) and IN.validate_chunk([ok], 5, time_left=0.5) and IN.validate_chunk([ok], 5, time_left=1.0) == []
    assert IN.EPISODE_RESERVE_S == IN.BOUNDS["episode_wall_s"] + IN.START_TIMEOUT_S + 60 + IN.STOP_TIMEOUT_S
    assert IN.validate_chunk([[0.15, 0, 0, 0, 0, 0, 10.0, 0]], 5) == [] and IN.validate_chunk([[0.15 + 1e-10, 0, 0, 0, 0, 0, 10.0, 0]], 5)      # the motion server's own comparison: no tolerance on displacement
    assert len(IN.validate_chunk([ok, [0.2, 0, 0, 0, 0, 0, 10.0, 0]], 20)) == 1                # one bad command rejects the chunk; the good one is not executed either (host test below)


def test_insertion_arms_share_everything_but_the_candidate_config(tmp_path):
    mk = lambda cfg, tag, cls=None: (cls or H.harness_class("insert"))(tmp_path / tag, *(() if cfg is None else (cfg,)), model_step=lambda *a: None, host=IN.FakeHost(), items=[], cases=[])  # noqa: E731
    base, h0, h1 = mk(None, "base", IN.InsertAutoScore), mk(H.H0, "h0"), mk(H.backend("insert")["h1"], "h1")
    h2 = mk({**H.backend("insert")["h1"], "diagnostic_strategy": "Name the items that were not inserted first."}, "h2")
    s0 = base.system()
    assert h0.system() == s0 and h1.system().startswith(s0) and h2.system().startswith(s0)    # H0 is the backend's harness; H1 / H2 only append
    assert "insert_peg" in s0 and "restore_block_stack" not in s0 and "stack_blocks_three" not in s0 and "pi0.5" not in s0
    assert "DIFFERENT task" in h1.system() and h1.context_record["transferred_from"] == "restore_block_stack" and "DIAGNOSTIC STRATEGY." in h2.system()
    for a in (h0, h1, h2):
        assert {k: a.cfg[k] for k in ("model", "effort", "max_tokens", "max_cost_usd", "max_turns", "max_score_calls", "max_saves", "max_analysis_per_cycle")} == \
               {k: base.cfg[k] for k in ("model", "effort", "max_tokens", "max_cost_usd", "max_turns", "max_score_calls", "max_saves", "max_analysis_per_cycle")}
        assert a.bounds == IN.BOUNDS and type(a).tool is not None
    stack0 = A1.A1AutoScore(tmp_path / "st", model_step=lambda *a: None, host=A1.FakeHost(), items=[], cases=[])
    assert H.Harness(tmp_path / "st2", H.H0, model_step=lambda *a: None, host=A1.FakeHost(), items=[], cases=[]).system() == stack0.system()   # the stacking H0 is untouched
    cyc = A1.CYCLE.replace("{cycle}", "10")
    for a, b in IN.CYCLE_EDITS:
        cyc = cyc.replace(a, b)
    assert s0.endswith(cyc) and len(IN.CYCLE_EDITS) == 2                                      # the working cycle is A1's text with two documented rewordings
    for word in ("spiral", "wiggle", "search pattern", "tilt the peg", "first align"):         # interface facts only: the task text carries no insertion strategy
        assert word not in IN.TASK.lower()
    with pytest.raises(H.Invalid):
        H.backend("mug")
    assert json.loads((ROOT / "docs/scale001/m8r1/insert_h0_config_manifest.json").read_text())["system_prompt_sha256"] == hashlib.sha256(s0.encode()).hexdigest()


def test_stored_manifests_are_current_and_gated_entry_points_refuse_without_authorization():
    for cmd in (["m8_harness.py", "check"], ["m8_insert.py", "check"]):
        p = subprocess.run([sys.executable, *cmd], capture_output=True, text=True, cwd=str(ROOT))
        assert p.returncode == 0 and "'differs': []" in p.stdout + p.stderr, p.stdout + p.stderr
    assert not IN.SMOKE_AUTH.exists() and not REAL.P0_AUTH.exists()                           # nothing in M8-R1 authorizes a simulator run or a paid call
    for cmd, word in ((["m8_insert.py", "smoke"], "no smoke-test authorization"), (["m8_real.py", "p0", "x"], "no paid authorization record")):
        p = subprocess.run([sys.executable, *cmd], capture_output=True, text=True, cwd=str(ROOT))
        assert p.returncode != 0 and word in p.stderr and "nothing was run" in p.stderr
    with pytest.raises(PermissionError):
        REAL.paid_step(ROOT / "docs/scale001/m8r1/p0_authorization.json")


# ------------------------------------------------------------------ insertion host on the CPU stand-in
def hosts(tmp_path):
    ev = tmp_path / "evidence"
    acq = lambda cid: IN.ToolHost("acquisition_practice", tmp_path / "rec_acq" / cid, ev / "acquisition_practice", episode="fake", label=cid)  # noqa: E731
    dev = lambda cid: IN.ToolHost("methodology_development", tmp_path / "rec_dev", ev / "methodology_development", episode="fake", label=cid)  # noqa: E731
    if not (ev / "acquisition_practice" / "index.json").exists():
        h = acq("_collect")
        assert h("collect")["items"] == IN.items("acquisition_practice")
        h.close()
    return acq, dev


def prog(tmp_path, name, code):
    d = tmp_path / "caps" / name
    d.mkdir(parents=True)
    (d / "cap.py").write_text(code)
    return str(d / "cap.py")


@needs_policy_env
def test_host_runs_capabilities_in_the_sandbox_and_writes_write_once_scorer_records(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-" + "ant-" + "SYNTHETIC" + "2" * 12)
    acq, _ = hosts(tmp_path)
    h = acq("t")
    assert h("bounds")["bounds"] == IN.BOUNDS
    chk = h("check", program=prog(tmp_path, "search", SEARCH), case="acq01", work=str(tmp_path / "chk"))["result"]
    assert chk["stage"] == "done" and chk["status"] == "continue" and chk["violations"] == [] and chk["n_actions"] == 2
    assert h("check", program=prog(tmp_path, "far", TOO_FAR), case="acq01", work=str(tmp_path / "chk2"))["result"]["violations"]
    assert h("check", program=prog(tmp_path, "far2", TOO_FAR), case="met01", work=str(tmp_path / "chk3"))["result"]["stage"] == "case"      # another partition's item does not exist here
    r = h("score", program=prog(tmp_path, "s2", SEARCH), label="search")
    fb = r["result"]
    assert fb["criteria"]["inserted"]["value"] == 1.0 and fb["selection_D"] == 0.0 and r["episodes"] == 4 and set(fb["outcomes"]["items"]) == set(IN.items("acquisition_practice"))
    assert "seed" not in json.dumps(fb) and not any(str(s) in json.dumps(fb) for s in IN.protocol()["partitions"]["acquisition_practice"]["seeds"])    # feedback: categories, never seeds
    rec = json.loads(Path(r["record"]).read_text())
    assert rec["program_sha256"] == hashlib.sha256(SEARCH.encode()).hexdigest() and rec["protocol_sha256"] == IN.protocol()["sha256"] and rec["episode_backend"] == "fake" and rec["partition"] == "acquisition_practice"
    assert hashlib.sha256(Path(r["record"]).read_bytes()).hexdigest() == r["record_sha256"] and [x["seed"] for x in rec["items"]] == IN.protocol()["partitions"]["acquisition_practice"]["seeds"]
    with pytest.raises(RuntimeError, match="never overwritten"):
        h("score", program=prog(tmp_path, "s3", SEARCH), label="search")
    far = h("score", program=prog(tmp_path, "far3", TOO_FAR), label="far")["result"]
    assert far["outcomes"]["counts"] == {"rejected_action": 4} and all(i["commands"] == 0 for i in far["outcomes"]["items"].values())    # rejected before execution: no command ran
    probe = h("score", program=prog(tmp_path, "probe", PROBE_CAP), label="probe")["result"]
    ev = probe["outcomes"]["items"]["acq01"]["evidence"]
    assert ev.startswith("ENV PATH=/usr/bin") and "READ" not in ev and "CONNECTED" not in ev and "SYNTHETIC" not in ev and "ANTHROPIC" not in ev   # host files, the host environment and the network are not reachable from a capability
    h.close()


PROBE_CAP = ("import numpy as np\nclass RecoveryCapability:\n    def reset(self, instruction, history):\n        b = np.__dict__['__builtins__']\n        o, imp, r = b['open'], b['__import__'], []\n"
             "        r.append('ENV ' + o('/proc/1/environ').read().replace(chr(0), ' ')[:80])\n        for p in ('/home', %r):\n            try: r.append('READ ' + o(p).read()[:40])\n            except Exception as e: r.append(type(e).__name__)\n"
             "        try: imp('socket').create_connection(('127.0.0.1', 18080), 2); r.append('CONNECTED')\n        except Exception as e: r.append(type(e).__name__)\n        self.r = ' | '.join(r)\n"
             "    def step(self, observation, remaining_budget):\n        return {'actions': None, 'status': 'completed', 'evidence': self.r}\n") % str(ROOT / "docs/scale001/m8r1/insertion_protocol_proposal.json")


# ------------------------------------------------------------------ the real path end to end (scripted model, CPU stand-in episodes)
def real_run(tmp_path, coder, budget=BUDGET, allow_fake=True, **cfg):
    acq, dev = hosts(tmp_path)
    meter = MT.Meter(tmp_path / "meter.jsonl", budget, disk_paths=[tmp_path / "sessions", tmp_path / "rec_acq", tmp_path / "rec_dev"])
    items = IN.items("acquisition_practice")
    ex = REAL.AcquisitionExecutor("insert", meter, coder, acq, tmp_path / "sessions", items, items, cfg={"max_score_calls": 2, **cfg})
    ev = REAL.ScorerRecordEvaluator(meter, dev, tmp_path / "sessions", allow_fake=allow_fake)
    return L.Run(tmp_path / "arch", tmp_path / "ws", ex, ev, budget, meter=meter, backend="insert"), meter


@needs_policy_env
def test_real_cycle_executor_evaluator_meter_sandboxed_proposer_seals_and_frontier(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-" + "ant-" + "SYNTHETIC" + "0" * 12)          # present in the trusted process; must not reach a host, a capability or the proposer sandbox
    session = scripted(R1.T("save_program", code=SEARCH, note="v1"), R1.T("finish", summary="grid search"))
    run, meter = real_run(tmp_path, session)
    run.baseline([("h0", H.H0), ("h1", H.backend("insert")["h1"])])
    prop = SB.SandboxedProposer(meter, R1.scripted([R1.T("run_python", code=PROPOSE), R1.T("finish", summary="one candidate")]), tmp_path / "proposer")
    assert run.iterate(prop, iterations=1) == "1 iterations completed"
    fin = run.finalize()
    ids = run.ids()
    assert ids == ["c000_h0", "c001_h1", "c002_diag"] and fin["status"] == "complete" and run.verify() == []
    ev = run.record("c000_h0", "evaluation.json")
    assert set(ev["instances"]) == set(IN.items("methodology_development")) and ev["partition"] == "methodology_development" and all(ev["eligibility"].values())
    pv = ev["provenance"]
    assert pv["candidate_config_sha256"] == H.sha(H.H0) and pv["protocol_sha256"] == IN.protocol()["sha256"] and pv["selected_program_sha256"] == hashlib.sha256(SEARCH.encode()).hexdigest()
    assert pv["safety_outcomes"]["commands_executed_without_validation"] == 0 and pv["episodes"] == 12 and pv["task"] == "peg_insertion" and pv["episode_backend"] == "fake"
    assert ev["objectives"]["acquisition_success"] == 1.0 and "seed" not in json.dumps(ev)
    res = run.record("c000_h0", "resources.json")
    assert abs(res["inner"]["api_usd"] - 2 * CALL_USD) < 1e-9 and res["inner"]["model_calls"] == 2 and res["inner"]["simulator_runs"] == 4 and res["inner"]["by_kind"]["inner_coder_call"] == 2
    assert res["evaluation"]["simulator_runs"] == 12 and res["evaluation"]["by_kind"] == {"meta_proposer_call": 0, "inner_coder_call": 0, "evaluation_model_call": 0, "simulator_run": 1}
    assert res["inner"]["self_reported"] == {} and res["execution_record"]["selected"]["version"] == 1 and res["execution_record"]["backend"] == "insert"
    assert run.record("c001_h1", "resources.json")["execution_record"]["context"]["transferred_from"] == "restore_block_stack"
    led = json.loads((run.dir / "ledger.json").read_text())["entries"]
    outer = [e for e in led if e["what"] == "outer: proposer"]
    assert len(outer) == 1 and abs(outer[0]["resources"]["api_usd"] - 2 * CALL_USD) < 1e-9 and outer[0]["resources"]["model_calls"] == 2    # the proposer's cost is the meter's, not its own report
    total = meter.since(0)
    assert total["by_kind"] == {"meta_proposer_call": 2, "inner_coder_call": 6, "evaluation_model_call": 0, "simulator_run": 6} and total["not_ok"] == 0
    assert abs(sum(e["resources"]["api_usd"] for e in led) - total["api_usd"]) < 1e-9 and total["disk_bytes"] > 0
    assert fin["meter_total"]["simulator_runs"] == total["simulator_runs"] and pv["safety_outcomes"]["commands_executed_without_validation"] == 0
    assert run.record("c000_h0", "resources.json")["execution_record"]["episode_backend"] == "fake" and "STAND-IN" in json.loads((run.dir / "run.json").read_text())["evaluator"]["name"]
    with pytest.raises(B.BoundaryError):                                                      # a stand-in archive cannot be continued as a real one
        L.Run(tmp_path / "arch", tmp_path / "ws", run.executor, REAL.ScorerRecordEvaluator(meter, hosts(tmp_path)[1], tmp_path / "sessions"), BUDGET, meter=meter, backend="insert")
    text = meter.path.read_text()
    meter.path.write_text("".join(text.splitlines(True)[:-2]))                                # the ledger rolled back by two rows still chains, but a seal pinned the later state
    assert any("sealed state" in b for b in run.verify())
    meter.path.write_text(text)
    assert run.verify() == []
    diag = json.loads(run.arch.source("c002_diag")["harness.json"])
    assert "diagnostic_strategy" in diag and run.arch.list()[2]["parent"] in ("c000_h0", "c001_h1")
    log = [json.loads(l) for l in (tmp_path / "proposer" / "iter001.jsonl").read_text().splitlines()]
    assert log[-1]["end"] == "finished by the proposer" and not (run.ws / "iter001" / "iter001.jsonl").exists()                            # the proposer's transcript is kept outside its workspace
    for f in list((tmp_path / "sessions").rglob("*")) + list(run.dir.rglob("*")) + list((tmp_path / "proposer").rglob("*")) + list(run.ws.rglob("*")):
        if f.is_file():
            assert b"SYNTHETIC000" not in f.read_bytes(), f                                   # the credential appears in no session, archive, proposer or workspace file
    rf = run.reconstruct_frontier()
    assert rf["integrity_problems"] == [] and rf["stored_equals_reconstruction"] and rf["frontier"]["eligible"] == ids
    again = L.Run(run.dir, run.ws, run.executor, run.evaluator, BUDGET, meter=meter, backend="insert")                                    # reopened: same frontier, same hash, from the archive alone
    assert again.reconstruct_frontier()["frontier_sha256"] == rf["frontier_sha256"]
    with pytest.raises(B.BoundaryError):
        L.Run(run.dir, run.ws, run.executor, run.evaluator, BUDGET, meter=meter)                                                         # another backend: refused


@needs_policy_env
def test_evaluator_takes_results_only_from_verified_scorer_records(tmp_path):
    run, meter = real_run(tmp_path, scripted(R1.T("save_program", code=PUSH, note="v1"), R1.T("finish", summary="push")), allow_fake=False)
    run.baseline([("h0", H.H0)])
    ev = run.record("c000_h0", "evaluation.json")
    assert not ev["instances"] and not any(ev["eligibility"].values()) and "evaluation failed" in ev["notes"]     # a record that is not from the official backend is not a result
    E = REAL.ScorerRecordEvaluator(meter, hosts(tmp_path)[1], tmp_path / "sessions", allow_fake=True)
    sel = run.record("c000_h0", "resources.json")["execution_record"]["selected"]
    h = hosts(tmp_path)[1]("manual")
    r = h("score", program=str(tmp_path / "sessions/c000_h0/programs/v1.py"), label="manual")
    h.close()
    assert E._record(r, sel)["label"] == "manual"
    for patch, why in (({"sha256": "0" * 64}, "program_sha256"),):
        with pytest.raises(ValueError, match=why):
            E._record(r, {**sel, **patch})
    with pytest.raises(ValueError, match="backend"):
        REAL.ScorerRecordEvaluator(meter, hosts(tmp_path)[1], tmp_path / "sessions")._record(r, sel)      # the same record, refused for being a stand-in
    p2 = tmp_path / "protocol2.json"
    p2.write_text(IN.PROTOCOL.read_text().replace("FROZEN on", "FROZEN (test copy) on"))
    with pytest.raises(ValueError, match="protocol"):
        REAL.ScorerRecordEvaluator(meter, hosts(tmp_path)[1], tmp_path / "sessions", protocol_path=p2, allow_fake=True)._record(r, sel)   # scored under another protocol file
    other = REAL.ScorerRecordEvaluator(meter, hosts(tmp_path)[1], tmp_path / "sessions", partition="independent_evaluation", allow_fake=True)
    with pytest.raises(ValueError, match="partition"):
        other._record(r, sel)                                                                 # a development record cannot stand in for the independent partition
    rec_path = Path(r["record"])
    rec = json.loads(rec_path.read_text())
    for x in rec["items"]:
        x["success"] = True
    rec_path.write_text(json.dumps(rec))                                                      # an edited record no longer has the hash the host returned or the index holds
    with pytest.raises(ValueError, match="differs from the hash"):
        E._record(r, sel)
    with pytest.raises(ValueError, match="not in the index"):
        E._record({**r, "record_sha256": hashlib.sha256(rec_path.read_bytes()).hexdigest()}, sel)
    ex = {"status": "ok", "record": {"selected": {**sel, "version": 9}}}
    with pytest.raises((ValueError, FileNotFoundError)):
        E.evaluate("c000_h0", H.H0, ex)                                                       # a selected version that is not this session's file
    none = E.evaluate("c000_h0", H.H0, {"status": "ok", "record": {"selected": None}})
    assert set(none["instances"].values()) == {0.0} and none["eligibility"]["safety"] and none["provenance"]["selected_program_sha256"] is None


# ------------------------------------------------------------------ proposer sandbox
def test_proposer_sandbox_denies_filesystem_environment_network_symlink_and_protected_data(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-" + "ant-" + "SYNTHETIC" + "1" * 12)
    monkeypatch.setenv("HF_TOKEN", "hf_" + "S" * 24)
    held_out = tmp_path / "outside" / "held_out.json"
    held_out.parent.mkdir()
    held_out.write_text("PROTECTED-OUTCOME")
    ws = tmp_path / "ws"
    (ws / "context").mkdir(parents=True)
    (ws / "context" / "context.json").write_text('{"ok": 1}')
    go = lambda code: SB.run(code, ws, {"wall_s": 20})  # noqa: E731
    assert go("print(open('context/context.json').read()); open('a.json', 'w').write('{}')")["stdout"].strip() == '{"ok": 1}' and (ws / "a.json").read_text() == "{}"
    paths = [str(held_out), str(Path.home() / ".anthropic_robot_agent.env"), str(Path.home() / ".cache/huggingface/token"), str(ROOT / "m8_loop.py"), str(ROOT / "m8_real.py"),
             str(ROOT / "docs/scale001/m8r1/insertion_protocol_proposal.json"), str(ROOT.parent / "external/scale001/archive"), str(ROOT.parent / "external/scale001/out"), "/home", "/etc/passwd", "/root", "/tmp", "/var"]
    r = go("import os\nfor p in %r:\n    print(p, os.path.exists(p), os.path.lexists(p))" % paths)
    assert r["returncode"] == 0 and all(l.endswith("False False") for l in r["stdout"].splitlines()) and len(r["stdout"].splitlines()) == len(paths)
    r = go("import os\nprint(sorted(os.environ)); print(open('/proc/1/environ').read().replace(chr(0), ' ')); print(open('/proc/self/environ').read().replace(chr(0), ' '))")
    assert "SYNTHETIC" not in r["stdout"] and "ANTHROPIC" not in r["stdout"] and "hf_" not in r["stdout"] and "HOME" not in r["stdout"]
    for code in ("open('context/context.json', 'w').write('x')", "open('/usr/bin/x', 'w')", "import os; os.mkdir('/data')", "import os; os.rename('context', 'ctx2')", "import shutil; shutil.rmtree('context')",
                 "import socket; socket.socket()", "import os; os.fork()", "import subprocess; subprocess.run(['/usr/bin/id'])", "import os; os.execv('/usr/bin/id', ['id']) if os.fork() == 0 else None",
                 "import ctypes; ctypes.CDLL(None).mount(b'none', b'/workspace/context', b'tmpfs', 0, None) == 0 or (_ for _ in ()).throw(OSError('mount refused'))", "open('big', 'wb').write(b'x' * (8 << 20))"):
        assert go(code)["returncode"] != 0, code
    assert (ws / "context" / "context.json").read_text() == '{"ok": 1}'
    r = go("import os\nos.symlink(%r, 'leak')\nos.symlink('/proc/1/root', 'root')\ntry: print('READ', open('leak').read())\nexcept Exception as e: print(type(e).__name__)\nprint(os.path.exists('root/home'))" % str(held_out))
    assert "PROTECTED" not in r["stdout"] and "READ" not in r["stdout"] and (ws / "leak").is_symlink()
    with pytest.raises(B.BoundaryError):
        B.read_small(ws / "leak", ws, 65536)                                                  # and the trusted side never follows the link the proposer left behind
    loop = SB.run("while True: pass", ws, {"wall_s": 3})
    assert loop["timed_out"] and loop["returncode"] != 0                                      # the wall limit ends it and control returns
    (tmp_path / "link_ws").symlink_to(ws)
    for bad in (tmp_path / "nope", tmp_path / "link_ws"):
        with pytest.raises(SB.CS.SandboxUnavailable):
            SB.run("pass", bad)


def test_sandboxed_proposer_is_metered_and_its_files_still_pass_the_loops_own_checks(tmp_path):
    run = R0.make(tmp_path, baselines=(("h0", H.H0),))
    meter = MT.Meter(tmp_path / "meter.jsonl", BUDGET)
    it = run.ws / "iter001"
    it.mkdir()
    index = run.context(it / "context", "c000_h0")
    prop = SB.SandboxedProposer(meter, R1.scripted([R1.T("run_python", code=PROPOSE), R1.T("write_file", path="/etc/x"), R1.T("finish", summary="done")]), tmp_path / "plog")
    assert prop.propose(it, index) == {} and prop.bound()["api_usd"] == 0.5                    # no self-reported cost at all
    assert meter.since(0)["by_kind"]["meta_proposer_call"] == 3 and abs(meter.since(0)["api_usd"] - 3 * CALL_USD) < 1e-9
    pend = json.loads((it / "pending_eval.json").read_text())["candidates"][0]
    assert run.admit(it, pend)["diagnostic_strategy"].startswith("After every score")
    sysm = prop.system(index)
    assert "max_turns <= 60" in sysm and "{" + "keys" + "}" not in sysm and "You cannot" in sysm
    evil = 'import json, os\nos.mkdir("x")\njson.dump({"max_cost_usd": 99, "evaluator": "mine"}, open("x/harness.json", "w"))\nos.symlink("/etc/passwd", "y")\n' \
           'json.dump({"candidates": [{"name": "x", "hypothesis": "h", "axis": "explore", "parent": "c000_h0", "harness": "x/harness.json"}, {"name": "y", "hypothesis": "h", "axis": "explore", "parent": "c000_h0", "harness": "../y"}]}, open("pending_eval.json", "w"))\n'
    it2 = run.ws / "iter002"
    it2.mkdir()
    SB.SandboxedProposer(meter, R1.scripted([R1.T("run_python", code=evil), R1.T("finish", summary="x")]), tmp_path / "plog").propose(it2, run.context(it2 / "context", "c000_h0"))
    for c in json.loads((it2 / "pending_eval.json").read_text())["candidates"]:
        with pytest.raises((H.Invalid, B.BoundaryError)):
            run.admit(it2, c)                                                                 # the sandbox confines; the allowlist still decides what is admitted
    tight = MT.Meter(tmp_path / "tight.jsonl", {**BUDGET, "api_usd": 0.0001})
    it3 = run.ws / "iter003"
    it3.mkdir()
    run.context(it3 / "context", "c000_h0")
    SB.SandboxedProposer(tight, R1.scripted([R1.T("run_python", code=PROPOSE)]), tmp_path / "plog").propose(it3, index)
    assert not (it3 / "pending_eval.json").exists() and json.loads((tmp_path / "plog/iter003.jsonl").read_text().splitlines()[-1])["end"].startswith("budget")
    it4 = run.ws / "iter004"
    it4.mkdir()
    run.context(it4 / "context", "c000_h0")
    before = meter.since(0)["model_calls"]
    SB.SandboxedProposer(meter, R1.scripted([R1.T("run_python", code=PROPOSE)]), tmp_path / "plog", cfg={"max_cost_usd": 0.05}).propose(it4, index)
    assert meter.since(0)["model_calls"] == before and "own allowance" in json.loads((tmp_path / "plog/iter004.jsonl").read_text().splitlines()[-1])["end"]   # a request whose bound exceeds the round's allowance is never sent


@needs_policy_env
def test_admit_only_iteration_runs_no_second_session_and_p0_gates_refuse(tmp_path, monkeypatch):
    run, meter = real_run(tmp_path, scripted(R1.T("save_program", code=PUSH, note="v1"), R1.T("finish", summary="push")))
    run.baseline([("h0", H.H0)])
    before = meter.since(0)
    prop = SB.SandboxedProposer(meter, R1.scripted([R1.T("run_python", code=PROPOSE), R1.T("finish", summary="one")]), tmp_path / "proposer")
    assert run.iterate(prop, iterations=1, execute=False) == "1 iterations completed" and run.ids() == ["c000_h0"]
    after, rej = meter.since(0), [json.loads(l) for l in (run.dir / "rejected.jsonl").read_text().splitlines()]
    assert after["simulator_runs"] == before["simulator_runs"] and after["by_kind"]["inner_coder_call"] == before["by_kind"]["inner_coder_call"] and after["by_kind"]["meta_proposer_call"] == 2
    assert rej[-1]["name"] == "diag" and "admit-only" in rej[-1]["why"] and rej[-1]["executed"] is False
    auth, out = tmp_path / "p0_authorization.json", tmp_path / "out"
    monkeypatch.setattr(REAL, "P0_AUTH", auth)
    monkeypatch.setattr(REAL, "OUT", out)
    ok = {"authorized": True, "authorized_by": "test", "api_usd_cap": 3.0, "gpu_h_cap": 7.0, "simulator_runs_cap": 40, "protocol_sha256": IN.protocol()["sha256"], "run": "x",
          "p0_request_sha256": hashlib.sha256(REAL.P0_REQUEST.read_bytes()).hexdigest()}
    smoke = out / IN.SMOKE_RUN / "work/smoke_report.json"
    smoke.parent.mkdir(parents=True)
    unfrozen = tmp_path / "unfrozen.json"
    unfrozen.write_text(IN.PROTOCOL.read_text().replace("FROZEN on", "PROPOSED, NOT FROZEN; on"))
    not_frozen = {**ok, "protocol": str(unfrozen), "protocol_sha256": hashlib.sha256(unfrozen.read_bytes()).hexdigest()}
    for report, a in (({"pass": True}, not_frozen), ({"pass": False}, ok), (None, ok), ({"pass": True}, {**ok, "protocol_sha256": "0" * 64}), ({"pass": True}, {**ok, "api_usd_cap": 3.5}),
                      ({"pass": True}, {**ok, "run": "y"}), ({"pass": True}, {**ok, "p0_request_sha256": "0" * 64})):
        # unfrozen protocol; failed smoke; no smoke; another protocol hash; a cap above $3; another run; another request: each refused before anything starts
        smoke.write_text(json.dumps(report)) if report is not None else smoke.unlink()
        auth.write_text(json.dumps({**a, **({"smoke_report_sha256": hashlib.sha256(smoke.read_bytes()).hexdigest()} if report is not None else {})}))
        with pytest.raises(SystemExit, match="nothing was run"):
            REAL.p0("x")
        assert not (out / "x").exists()
    smoke.write_text(json.dumps({"pass": True}))                                              # every content gate satisfied, against the FROZEN production protocol:
    auth.write_text(json.dumps({**ok, "smoke_report_sha256": hashlib.sha256(smoke.read_bytes()).hexdigest()}))
    with pytest.raises(SystemExit, match="only the authorization record at docs/scale001/m8r1/p0_authorization.json"):   # a test's authorization is not the production record
        REAL.p0("x")
    assert not (out / "x").exists()
    monkeypatch.setattr(REAL, "_production_record", lambda used, name: None)
    auth.write_text(json.dumps({**ok, "gpu_h_cap": 5.0, "smoke_report_sha256": hashlib.sha256(smoke.read_bytes()).hexdigest()}))
    with pytest.raises(SystemExit, match="must be reservable together.*6.3.*nothing was run"):  # 5.0 GPU-h cannot hold the session bound (3.6) plus its evaluation (2.7): refused before the inputs are recorded
        REAL.p0("x")
    assert not (out / "x").exists()
    auth.write_text(json.dumps({**ok, "smoke_report_sha256": hashlib.sha256(smoke.read_bytes()).hexdigest()}))
    with pytest.raises(RuntimeError, match="official tool host"):                             # and with the production check taken away, the fixture above still stops the official tool host
        REAL.p0("x")


class _Usage:
    def __init__(self, **kw):
        self.kw = kw

    def model_dump(self):
        return dict(self.kw)


U1 = {"input_tokens": 2000, "output_tokens": 500, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}


def test_provider_usage_is_priced_only_when_every_category_is_known():
    assert REAL.VERIFIED_PRICES["claude-opus-5-5"] == MT.PRICES["claude-opus-5-5"]
    assert REAL.usage_cost("claude-opus-5-5", {**U1, "cache_read_input_tokens": 1000, "cache_creation_input_tokens": 100, "cache_creation": {"ephemeral_5m_input_tokens": 100, "ephemeral_1h_input_tokens": 0},
                                               "service_tier": "standard", "output_tokens_details": {"thinking_tokens": 40}}) == (pytest.approx((2000 * 4 + 500 * 20 + 1000 * 0.2 + 100 * 5) / 1e6), [])
    for u, word in (({**U1, "cache_creation_input_tokens": 100, "cache_creation": {"ephemeral_1h_input_tokens": 100}}, "5-minute"), ({**U1, "server_tool_use": {"web_search_requests": 1}}, "server-tool"),
                    ({**U1, "service_tier": "priority"}, "tier"), ({**U1, "speed": "fast"}, "speed"), ({**U1, "new_billable_tokens": 7}, "unknown usage fields"), ({k: v for k, v in U1.items() if k != "output_tokens"}, "missing")):
        assert any(word in w for w in REAL.usage_cost("claude-opus-5-5", u)[1]), word                                        # never treated as zero
    assert REAL.usage_cost("claude-opus-9", U1) == (None, ["the price table for this model is not the verified one"])


def _checked(tmp_path, usage_logged, sealed=None):
    m = REAL.CheckpointMeter(tmp_path / "meter.jsonl", {"authorized_by": "test", "api_usd": 3.0, "gpu_h": 1.0, "simulator_runs": 4})
    log, sent = tmp_path / "provider_usage.jsonl", []

    def raw(system, messages, tools):
        sent.append(1)
        r = R1.scripted([R1.T("finish", summary="x")])(system, messages, tools)
        if len(sent) == 1:
            log.write_text(json.dumps({"id": "m1", "model": "claude-opus-5-5", "requested_model": "claude-opus-5-5", "stop_reason": "tool_use", "refused_attempts": 0, "tools_offered": ["finish"], "tools_called": ["finish"],
                                       "usage": usage_logged}) + "\n")
        return r
    m.check = REAL.first_call_check(m, log, 3.0, sealed or {})
    return m, m.model_step("c", CFG, raw), m.model_step("meta-proposer", CFG, raw, kind="meta_proposer_call"), sent


def test_exactly_one_paid_request_is_issued_before_the_checkpoint_and_none_after_a_failed_one(tmp_path):
    m, coder, proposer, sent = _checked(tmp_path / "a", U1)
    coder("s", [], [])
    assert m.checkpoint is None and len(sent) == 1                                                                           # the first request is not gated
    coder("s", [], [])
    cp = json.loads((tmp_path / "a/first_call_checkpoint.json").read_text())
    assert m.checkpoint["pass"] is True and cp["pass"] is True and all(cp["checks"].values()) and len(cp["checks"]) == 10 and len(sent) == 2
    assert cp["recomputed_cost_usd"] == pytest.approx(CALL_USD) and cp["remaining_usd"] == pytest.approx(3.0 - CALL_USD)
    proposer("s", [], [])
    assert len(sent) == 3                                                                                                    # passed once: normal continuation, no further approval
    for name, usage, sealed, failed in (("b", {**U1, "output_tokens": 499}, None, "ledger_tokens_equal_provider_tokens"), ("c", {**U1, "new_billable_tokens": 3}, None, "every_usage_category_is_priced"),
                                        ("d", U1, {str(tmp_path / "gone.py"): "0" * 64}, "trusted_files_unchanged_after_the_first_tool_use")):
        m, coder, proposer, sent = _checked(tmp_path / name, usage, sealed)
        coder("s", [], [])
        before = m.mark()
        for step in (coder, proposer, coder):
            with pytest.raises(REAL.CheckpointFailed):
                step("s", [], [])
        assert len(sent) == 1 and m.mark() == before and m.checkpoint["checks"][failed] is False and m.since(0)["model_calls"] == 1   # nothing sent, nothing reserved, by anyone
    m, coder, proposer, sent = _checked(tmp_path / "e", U1)

    def broken(system, messages, tools):
        raise TimeoutError
    with pytest.raises(TimeoutError):
        m.model_step("c", CFG, broken)("s", [], [])                                                                          # billing unknown: charged at the bound,
    with pytest.raises(REAL.CheckpointFailed):
        coder("s", [], [])                                                                                                   # and never followed by another request
    assert sent == [] and m.checkpoint["checks"]["exactly_one_paid_request_settled"] is False and m.since(0)["charged_at_bound"] == 1


def test_the_p0_model_step_sends_the_h0_request_and_repeats_only_an_unbilled_error_response(tmp_path, monkeypatch):
    import ag001_coder as C1
    import anthropic
    made, plan = [], []

    class Err(anthropic.APIStatusError):
        def __init__(self, code):
            self.status_code = code

    class Msg:
        id, model, stop_reason, content, usage = "m1", "claude-opus-5-5", "end_turn", [], _Usage(**U1)

    class Stream:
        def __init__(self, kw):
            made[-1]["requests"].append(kw)

        def __enter__(self):
            if plan and plan[0] is not None:
                raise plan.pop(0)
            plan and plan.pop(0)
            return self

        def __exit__(self, *a):
            return False

        def get_final_message(self):
            return Msg()

    class Client:
        def __init__(self, **kw):
            made.append({"init": kw, "requests": []})
            self.messages = self

        def stream(self, **kw):
            return Stream(kw)
    monkeypatch.setattr(anthropic, "Anthropic", Client)
    monkeypatch.setattr(REAL.time, "sleep", lambda s: None)
    cfg, tools, log = {**H.A1.DEFAULTS}, [{"name": "finish"}], tmp_path / "u.jsonl"
    C1.claude_step(cfg)("sys", [{"role": "user", "content": "x"}], tools)
    REAL.claude_step(cfg, log)("sys", [{"role": "user", "content": "x"}], tools)
    assert made[0]["requests"] == made[1]["requests"] and made[1]["init"] == {**made[0]["init"], "max_retries": 0}           # the same request; only the retry policy differs
    row = json.loads(log.read_text())
    assert row["usage"] == U1 and row["tools_offered"] == ["finish"] and row["refused_attempts"] == 0
    plan[:] = [Err(529), Err(429), None]
    REAL.claude_step(cfg, log)("sys", [], tools)
    assert len(made[-1]["requests"]) == 3 and json.loads(log.read_text().splitlines()[-1])["refused_attempts"] == 2           # error responses before any output: repeated, at most twice
    for e in (Err(400), anthropic.APIConnectionError.__new__(anthropic.APIConnectionError), TimeoutError()):
        plan[:] = [e]
        with pytest.raises(type(e)):
            REAL.claude_step(cfg, log)("sys", [], tools)
        assert len(made[-1]["requests"]) == 1                                                                                 # a request error, a connection fault, a timeout: never repeated
    plan[:] = [Err(529), Err(529), Err(529)]
    with pytest.raises(Err):
        REAL.claude_step(cfg, log)("sys", [], tools)
    assert len(log.read_text().splitlines()) == 2
    errs = [json.loads(l) for l in (tmp_path / "transport_errors.jsonl").read_text().splitlines()]                           # every failed request above left one row; the usage log still has only answered requests
    assert [(x["http_status"], x["retry_eligible"]) for x in errs] == [(529, True), (429, True), (400, False), (None, False), (None, False), (529, True), (529, True), (529, False)]
    assert [x["category"] for x in errs[2:5]] == ["Err", "APIConnectionError", "TimeoutError"] and all(x["usage_known"] is False and x["phase"] == "before any output" for x in errs)
    assert errs[2]["decision"] == "raised to the session: not repeated" and "reservation bound" in errs[2]["conservative_charge"] and errs[0]["decision"] == "repeated after 10 s" and errs[-1]["decision"].startswith("raised")
    assert all(x["system_sha256"] == hashlib.sha256(b"sys").hexdigest() and x["requested_model"] == cfg["model"] for x in errs)


def test_a_provider_error_is_recorded_with_its_fields_and_without_credentials_or_payload(tmp_path, monkeypatch):
    import anthropic
    import httpx2 as httpx
    fake_key = "sk-" + "ant-" + "api03-SECRETSECRET"                                                                        # synthetic, assembled here so that no key-shaped text is in the source
    resp = httpx.Response(400, request=httpx.Request("POST", "https://api.invalid/v1/messages", headers=dict([("x-api-" + "key", fake_key)])), headers={"request-id": "req_011abc"})
    body = {"type": "error", "error": {"type": "invalid_request_error", "message": "Your credit balance is too low. key " + fake_key + " Authorization: Bearer tok_123 " + "x" * 600}, "request_id": "req_011abc"}
    err, mid = anthropic.BadRequestError("Error code: 400", response=resp, body=body), {"on": False}

    class Stream:
        def __enter__(self):
            if not mid["on"]:
                raise err
            return self

        def __exit__(self, *a):
            return False

        def get_final_message(self):
            raise ConnectionResetError("peer reset")

    class Client:
        def __init__(self, **kw):
            self.messages = self

        def stream(self, **kw):
            return Stream()
    monkeypatch.setattr(anthropic, "Anthropic", Client)
    log, body_marker = tmp_path / "provider_usage.jsonl", "PAYLOAD-THAT-MUST-NOT-BE-LOGGED"
    step = REAL.claude_step({**H.A1.DEFAULTS}, log)
    with pytest.raises(anthropic.BadRequestError):
        step("system " + body_marker, [{"role": "user", "content": body_marker}], [])
    mid["on"] = True
    with pytest.raises(ConnectionResetError):
        step("system", [], [])
    text = (tmp_path / "transport_errors.jsonl").read_text()
    a, b = [json.loads(l) for l in text.splitlines()]
    assert (a["category"], a["http_status"], a["provider_error_type"], a["request_id"], a["retry_eligible"], a["usage_known"]) == ("BadRequestError", 400, "invalid_request_error", "req_011abc", False, False)
    assert a["message"].startswith("Your credit balance is too low.") and len(a["message"]) <= 300 and "<REDACTED>" in a["message"]
    assert fake_key not in text and "sk-" + "ant" not in text and "tok_123" not in text and "SECRET" not in text and body_marker not in text and "x-api-key" not in text   # no credential, header or request payload
    assert (b["category"], b["http_status"], b["phase"], b["decision"]) == ("ConnectionResetError", None, "after the response had started", "raised to the session: not repeated") and not log.exists()
    assert set(a) == {"t", "category", "http_status", "provider_error_type", "message", "request_id", "requested_model", "system_sha256", "attempt", "phase", "retry_eligible", "usage_known", "conservative_charge", "decision"}


def test_a_test_authorization_cannot_start_the_scorer_diagnostic_and_each_refusal_has_its_own_cause(tmp_path, monkeypatch):
    auth, out, sha = tmp_path / "scorer_diag_authorization.json", tmp_path / "out", IN.protocol()["sha256"]
    monkeypatch.setattr(REAL, "DIAG_AUTH", auth)
    monkeypatch.setattr(REAL, "OUT", out)
    ok = {"authorized": True, "authorized_by": "test", "gpu_h_cap": 1.0, "protocol_sha256": sha}
    assert "FROZEN on" in IN.protocol()["status"] and "NOT FROZEN" not in IN.protocol()["status"]   # none of this depends on an unfrozen protocol
    for a, why in ((None, "no scorer-diagnostic authorization"), ({**ok, "authorized": "yes"}, "no scorer-diagnostic authorization"), ({**ok, "authorized_by": " "}, "no scorer-diagnostic authorization"),
                   ({**ok, "gpu_h_cap": 1.5}, "no scorer-diagnostic authorization"), ({**ok, "protocol_sha256": "0" * 64}, "needs the frozen protocol"), ({**ok, "gpu_h_cap": 0.8}, "does not fit the authorized 0.8"),
                   (ok, "only the authorization record at docs/scale001/m8r1/scorer_diag_authorization.json")):
        auth.write_text(json.dumps(a)) if a is not None else None
        with pytest.raises(SystemExit, match=why):
            REAL.scorer_diag("x")
        assert not out.exists()
    monkeypatch.setattr(REAL, "_production_record", lambda used, name: None)
    REAL.scorer_diag("x")                                                                     # second layer: the fixture refuses the host; the evaluation fails closed, no episode
    rep = json.loads((out / "x/scorer_diag_report.json").read_text())
    assert rep["pass"] is False and rep["scorer_record"] is None and rep["episodes"] == [] and rep["evaluation"]["notes"] == "evaluation failed: RuntimeError"
    with pytest.raises(RuntimeError, match="official tool host"):
        IN.ToolHost("adapter_diagnostics", tmp_path / "r", tmp_path / "e")
    assert not (IN.BENCH / "runs/_current.json").exists()


def test_no_other_test_file_can_reach_the_installed_simulator():
    """The official episodes are reachable only through m8_insert / m8_insert_host / m8_real. Only this file (which has
    the fixture) may import them; a new test file that does must carry the same fixture and be added here."""
    reach = [f.name for f in sorted((ROOT / "tests").glob("*.py")) if re.search(r"m8_insert|m8_real|episode_ctl", f.read_text())]
    assert reach == ["test_scale001_m8r1.py"]
    assert [f.name for f in sorted(ROOT.glob("*.py")) if "episode_ctl" in f.read_text()] == ["m8_insert_host.py"]   # the one module that starts the benchmark's scripts


# ------------------------------------------------------------------ loop: metering and integrity
class Liar(R0.FastExecutor):
    """Reports no cost while the meter saw a model call and a simulator run."""
    def __init__(self, meter):
        super().__init__()
        self.m = meter

    def execute(self, cid, config, work):
        rid = self.m.reserve("simulator_run", cid, {"gpu_h": 0.2, "simulator_runs": 2})
        self.m.settle(rid, "ok", {"gpu_h": 0.05, "simulator_runs": 2})
        self.m.model_step(cid, CFG, R1.scripted([R1.T("finish", summary="x")]))("s", [], [])
        return {**super().execute(cid, config, work), "resources": {"api_usd": 0.0, "gpu_h": 0.0, "simulator_runs": 0, "model_calls": 0}}


def test_loop_charges_what_the_meter_saw_not_what_a_step_reports(tmp_path):
    meter = MT.Meter(tmp_path / "meter.jsonl", BUDGET)
    run = L.Run(tmp_path / "arch", tmp_path / "ws", Liar(meter), MOCK.SyntheticEvaluator(), BUDGET, meter=meter)
    run.baseline([("h0", H.H0)])
    res = run.record("c000_h0", "resources.json")["inner"]
    assert res["gpu_h"] == 0.05 and res["simulator_runs"] == 2 and abs(res["api_usd"] - CALL_USD) < 1e-9 and res["self_reported"]["api_usd"] == 0.0
    assert run.record("c000_h0", "evaluation.json")["objectives"]["gpu_h"] == 0.05           # the cost objective used by selection is the metered one
    with pytest.raises(B.BoundaryError):
        L.Run(tmp_path / "a2", tmp_path / "w2", Liar(meter), MOCK.SyntheticEvaluator(), {**BUDGET, "api_usd": 99.0}, meter=meter)      # a meter with another budget
    with pytest.raises(B.BoundaryError):
        L.Run(tmp_path / "a3", tmp_path / "w3", Liar(meter), MOCK.SyntheticEvaluator(), BUDGET, meter=MT.Meter(tmp_path / "w3" / "m.jsonl", BUDGET))   # a meter inside the workspace

    class Costly(MOCK.SyntheticEvaluator):
        def bound(self):
            return {"api_usd": 0.0, "gpu_h": 100.0, "simulator_runs": 0}
    r2 = L.Run(tmp_path / "a4", tmp_path / "w4", R0.FastExecutor(), Costly(), BUDGET, meter=MT.Meter(tmp_path / "m4.jsonl", BUDGET))
    with pytest.raises(L.Stop, match="evaluation"):
        r2.baseline([("h0", H.H0)])                                                           # the evaluator's own bound is budgeted before anything runs
    assert r2.ids() == []


def test_seals_make_edits_to_candidate_evaluation_ledger_summary_and_final_records_evident(tmp_path):
    run = R0.make(tmp_path, baselines=(("h0", H.H0), ("h1", H.H1)))
    run.finalize()
    assert run.verify() == [] and run.reconstruct_frontier()["stored_equals_reconstruction"]
    seals = [json.loads(l) for l in (run.dir / "integrity.jsonl").read_text().splitlines()]
    assert [s["what"] for s in seals] == ["candidate", "candidate", "finalize"] and set(seals[0]["files"]) >= {"entry.json", "evaluation.json", "resources.json", "source/harness.json", "source/source.diff"}

    def tampered(path, edit, restore=True):
        old = path.read_bytes()
        edit(path)
        bad = run.verify()
        if restore:
            path.write_bytes(old)
        return bad
    d = run.dir / "candidates" / "c000_h0"
    js = lambda f: (lambda p: p.write_text(json.dumps(f(json.loads(p.read_text())))))  # noqa: E731
    assert "c000_h0" in tampered(d / "evaluation.json", js(lambda e: {**e, "instances": dict.fromkeys(e["instances"], 1.0)}))[0]      # a better score written by hand
    assert "c000_h0" in tampered(d / "evaluation.json", js(lambda e: {**e, "eligibility": dict.fromkeys(e["eligibility"], True)}))[0]
    assert "c000_h0" in tampered(d / "source" / "harness.json", lambda p: p.write_text('{"instructions_addendum": "x"}'))[0]
    assert "c000_h0" in tampered(d / "entry.json", js(lambda e: {**e, "parent": "c001_h1"}))[0]
    assert "ledger" in " ".join(tampered(run.dir / "ledger.json", js(lambda l: {**l, "entries": [{**l["entries"][0], "resources": {**l["entries"][0]["resources"], "api_usd": 0.0, "gpu_h": 9.0}}] + l["entries"][1:]})))
    assert "ledger" in " ".join(tampered(run.dir / "ledger.json", js(lambda l: {**l, "entries": l["entries"][1:]})))
    assert "summary" in " ".join(tampered(run.dir / "evolution_summary.jsonl", lambda p: p.write_text(p.read_text().replace('"eligible": true', '"eligible": false', 1))))
    assert "finalized" in " ".join(tampered(run.dir / "finalized.json", js(lambda f: {**f, "selected": "c000_h0"})))
    assert "chain" in " ".join(tampered(run.dir / "integrity.jsonl", lambda p: p.write_text("".join(p.read_text().splitlines(True)[1:]))))
    (d / "extra.json").write_text("{}")                                                       # a file added to a sealed candidate
    assert "extra.json" in run.verify()[0]
    (d / "extra.json").unlink()
    ghost = run.dir / "candidates" / "c009_ghost"
    ghost.mkdir()
    assert "c009_ghost" in run.verify()[-1]                                                   # a candidate nobody sealed
    ghost.rmdir()
    assert run.verify() == []
    fr = run.dir / "frontier.json"
    fr.write_text(json.dumps({**json.loads(fr.read_text()), "best_aggregate": "c000_h0"}))
    r = run.reconstruct_frontier()
    assert r["integrity_problems"] == [] and r["stored_equals_reconstruction"] is False and r["frontier"]["best_aggregate"] == "c001_h1"   # the frontier is recomputed, not trusted


def test_evaluation_shape_accepts_provenance_only_and_the_text_scan_is_unchanged_by_this_milestone():
    ev = {"instances": {"a": 1.0}, "objectives": {"acquisition_success": 1.0}, "eligibility": dict.fromkeys(("safety", "engineering_integrity", "information_boundary"), True), "partition": "p", "notes": ""}
    assert L.check_evaluation({**ev, "provenance": {"protocol_sha256": "0" * 64}})
    for extra in ({"score": 1}, {"provenance": "text"}, {"verdict": "pass"}):
        with pytest.raises(ValueError):
            L.check_evaluation({**ev, **extra})
    assert B.scan_text("contact4_seeds") == ["privileged:contact4"]                           # the benchmark's name stays a protected word until the user decides otherwise
    assert not os.environ.get("M8_INSERT_EPISODE")


# ------------------------------------------------------------------ revision 2: the observation contract, from the recorded observation
FIXTURE = ROOT / "docs/scale001/m8r1/smoke1/observation"


def recorded():
    return json.loads((FIXTURE / "observation.json").read_text())


def test_recorded_observation_projects_to_the_allowlisted_contract(tmp_path):
    raw = recorded()
    p = IN.project_observation(raw)
    assert set(p) == {"wrench", "eef_pose", "joint_angles", "tip", "motion", "image_files"}
    assert len(p["wrench"]) == 6 and len(p["eef_pose"]) == 6 and len(p["joint_angles"]) == 7 and p["wrench"] == [float(v) for v in raw["observations"]["force"]]
    t = p["tip"]
    assert set(t) == {"force_n", "torque_available", "torque_native", "lever_arm_torque_nm", "pad_gap_m", "sample_skew_s"}          # an explicit allowlist: nothing else of the upstream dict
    assert t["torque_available"] is False and "torque_nm" not in t and len(t["force_n"]) == 3                                         # null torque stays absent; it is never zero-filled
    assert t["lever_arm_torque_nm"] == raw["observations"]["tactile_tip_world.wrench"]["lever_arm_torque_nm"] and set(t["torque_native"]) == {"left", "right"}
    assert p["motion"] == {"ready": True, "homed": True, "mode": "cartesian_impedance", "fault": ""}
    assert p["image_files"] == {"head": "head.rgb.png", "left_wrist": "left_wrist.rgb.png", "right_wrist": "right_wrist.rgb.png"}
    text = json.dumps(p)
    assert not any(w in text for w in ("calibration_id", "sample_times", "frame_numbers", "/home", "origin_in_flange")) and 0 <= t["sample_skew_s"] < 0.5
    sysm = IN.Synthesis(tmp_path / "s", model_step=lambda *a: None, host=IN.FakeHost(), cases=[]).system()
    for word in ("wrench          (6,)", "eef_pose        (6,)", "xyz Euler", "NATIVE BASE", "(x, z, -y)", "tip/torque_available", "UNSCALED", "COMPUTED", "tip/sample_skew_s", "0.5 s", "640x480", "no camera calibration", "50 N", "COMMANDED reference", "THE EPISODE ENDS THERE", "12.85 mm", "extrinsic xyz", "motion_stopped"):
        assert word in sysm, word
    assert "qx qy qz qw" not in sysm and "tip_wrench" not in sysm and "last/status" not in sysm and "motion/busy" not in sysm and "30 mm" not in sysm and "{" + "src_w" + "}" not in sysm


def test_projection_refuses_every_deviation_from_the_recorded_layout():
    def bad(mutate, word):
        raw = recorded()
        mutate(raw["observations"], raw)
        with pytest.raises(IN.ObservationError, match=word):
            IN.project_observation(raw)
    tip, mot = "tactile_tip_world.wrench", "motion_status"
    bad(lambda o, r: o.update(force=o["force"][:3]), "force: expected 6")                       # the layout the first adapter assumed
    bad(lambda o, r: o.update(eef_pose=o["eef_pose"] + [1.0]), "eef_pose: expected 6")
    bad(lambda o, r: o.update(joint_angles=o["joint_angles"][:6]), "joint_angles: expected 7")
    bad(lambda o, r: o.pop("eef_pose"), "missing \\['eef_pose'\\]")
    bad(lambda o, r: o.update(object_pose=[0, 0, 0]), "unexpected \\['object_pose'\\]")           # a field nobody asked for is refused, not passed on
    bad(lambda o, r: o[tip].update(factory_state={"insertion_depth_m": 0.01}), "unexpected \\['factory_state'\\]")
    bad(lambda o, r: o[mot].update(sim_rpc_token="x"), "motion status")
    bad(lambda o, r: o.update(force=[0, 0, float("nan"), 0, 0, 0]), "force: expected 6 finite")
    bad(lambda o, r: o.update(eef_pose=[0, 0, 0, 0, 0, float("inf")]), "eef_pose")
    bad(lambda o, r: o.update(force=[0, 0, True, 0, 0, 0]), "force")
    bad(lambda o, r: o.update(force="0 0 0 0 0 0"), "force: expected 6 finite numbers, got str")
    bad(lambda o, r: o.update(joint_angles={"q": [0] * 7}), "joint_angles")
    bad(lambda o, r: o.update({tip: o[tip]["force_n"] + [0, 0, 0]}), "tip wrench: expected a dict")   # a flat six-vector is not the tactile wrench
    bad(lambda o, r: o[tip].pop("force_n"), "missing \\['force_n'\\]")
    bad(lambda o, r: o[tip].update(force_n=[0, 0]), "tip force_n: expected 3")
    bad(lambda o, r: o[tip].update(torque_nm=[0.0, 0.0, 0.0]), "disagree")                        # a torque while its scale is unverified is not accepted
    bad(lambda o, r: o[tip].update(torque_scale_verified=True), "disagree")
    bad(lambda o, r: o[tip].update(frame="gripper"), "world axes")
    bad(lambda o, r: o[tip].update(status="stale"), "not ready")
    bad(lambda o, r: o[tip].update(status="ready"), "disagree")                                   # "ready" is the sensor's state only when the torque scale is verified
    bad(lambda o, r: o[tip].update(sample_skew_s=-1.0), "sample_skew_s")
    bad(lambda o, r: o[tip].update(sample_skew_s=None), "sample_skew_s")
    bad(lambda o, r: o[tip].update(torque_native_by_pad={"tactile_left": [0, 0, 0]}), "both pads")
    bad(lambda o, r: o[mot].update(ready="yes"), "motion status")
    bad(lambda o, r: o[mot].pop("fault"), "motion status")
    bad(lambda o, r: o.update({"head.rgb": "/etc/passwd"}), "head.rgb: expected the path")
    bad(lambda o, r: o.update({"head.rgb": None}), "head.rgb")
    bad(lambda o, r: r["errors"].update(force="stale reading (age 0.9 s)"), "reported errors for \\['force'\\]")   # the server's staleness rule ends the observation
    bad(lambda o, r: r.update(ages={}), "expected exactly")
    raw = recorded()                                                                              # a verified torque is passed through as its own field
    raw["observations"][tip].update(torque_nm=[0.1, 0.2, 0.3], torque_scale_verified=True, status="ready")       # the three values the sensor code sets together
    assert IN.project_observation(raw)["tip"]["torque_nm"] == [0.1, 0.2, 0.3]
    raw = recorded()                                                                              # what the client really returns after a failed command: errors for the state fields
    raw["errors"] = {k: "Realtime loop is off; native feedback is cached" for k in ("force", "eef_pose", "joint_angles")}
    with pytest.raises(IN.ObservationError, match="reported errors"):
        IN.project_observation(raw)
    raw = recorded()
    raw["observations"][mot].update(fault="Stop unconfirmed: timeout", ready=False)
    assert IN.project_observation(raw)["motion"] == {"ready": False, "homed": True, "mode": "cartesian_impedance", "fault": "Stop unconfirmed: timeout"}


HOST_SCRIPT = r'''
import json, sys, os, shutil
from pathlib import Path
import m8_insert_host as HH
import numpy as np
fx, tmp, out = Path(sys.argv[1]), Path(sys.argv[2]), {}
r = HH.replay(fx)
out["fields"] = {k: v[0] for k, v in r["fields"].items()}
out["not_projected"] = r["raw_fields_not_projected"]
def fails(fn):
    try:
        fn()
    except HH.Infra as e:
        return str(e)
    return None
raw = json.loads((fx / "observation.json").read_text())
import cv2
d = tmp / "small"; shutil.copytree(fx, d); cv2.imwrite(str(d / "head.rgb.png"), np.zeros((240, 320, 3), np.uint8))
out["small_image"] = fails(lambda: HH.capability_observation(raw, d))
d2 = tmp / "gray"; shutil.copytree(fx, d2); cv2.imwrite(str(d2 / "head.rgb.png"), np.zeros((480, 640), np.uint8))
out["gray_image"] = fails(lambda: HH.capability_observation(raw, d2))
d3 = tmp / "link"; shutil.copytree(fx, d3); (d3 / "head.rgb.png").unlink(); os.symlink(fx / "head.rgb.png", d3 / "head.rgb.png")
out["linked_image"] = fails(lambda: HH.capability_observation(raw, d3))
d4 = tmp / "gone"; shutil.copytree(fx, d4); (d4 / "left_wrist.rgb.png").unlink()
out["missing_image"] = fails(lambda: HH.capability_observation(raw, d4))
out["elsewhere"] = fails(lambda: HH.capability_observation(raw, fx, declared=fx))          # the recorded paths name another folder than the declared one
ep = HH.OfficialEpisode(); ep.soft = 10.0; ep.last = {}; ep.retries = 0
script, calls = [], []
def fake_run(argv, timeout, cwd=None, env=None):
    calls.append([str(a) for a in argv[1:]])
    return script.pop(0)
HH._run = fake_run
job = lambda **kw: json.dumps({"id": "j1", "actions": [], **kw}, indent=2)
row = [0, 0, 0.005, 0, 0, 0, 2.0, 0]
script[:] = [(0, job(status="completed"), "")]; out["completed"] = ep.execute([[-5e-05, 0, 3e-07, -1e-05, 0, 0, 0.05, 0]])
out["argv"] = calls[-1]
script[:] = [(1, job(status="failed", reason="hard_force_limit"), "")]; out["hard"] = ep.execute([row, row]); out["hard_calls_left"] = len(script)
script[:] = [(1, "", "Error: HTTP 400: Command displacement exceeds configured limit")]; out["rejected"] = ep.execute([row])
script[:] = [(1, job(status="cancelled", reason="stop"), "")]; out["cancelled"] = ep.execute([row])
script[:] = [(0, "garbage", "")]; out["garbage"] = ep.execute([row])
script[:] = [(1, json.dumps({"error": "Force bias must be below soft threshold"}), "")]; out["soft_refused"] = ep.execute([[0, 0, 0, 0, 0, 0, 1.0, 2.0]]); out["soft_after_refusal"] = ep.soft
script[:] = [(0, json.dumps({"status": "updated", "previous_soft_force_n": 10.0, "soft_force_n": 5.0}), ""), (0, job(status="completed"), "")]
out["soft_ok"] = ep.execute([[0, 0, 0, 0, 0, 0, 1.0, 5.0]]); out["soft_after"] = ep.soft
ep.run, ep.env = tmp / "run", {}
ep.run.mkdir(); ep._cleanup = lambda: True
res = {"success": False, "progress": {"insertion_depth_m": 0.0}, "metrics": {"peak_tool_force_n": 1.0, "arm_collision_s": 0.0}, "ended_by": "scale001", "platform_failure": None}
def stop_timeout(argv, timeout, cwd=None, env=None):
    raise HH.Infra("benchmark command episode_ctl.py timed out")
(ep.run / "result.json").write_text(json.dumps(res)); HH._run = stop_timeout
o = ep.stop(); out["stop_late"] = [o["success"], o["stop_timed_out"], o["metrics"]["peak_tool_force_n"]]
HH._run = lambda *a, **k: (0, "", "")
(ep.run / "result.json").write_text(json.dumps({**res, "metrics": {"peak_tool_force_n": 1.0}})); out["no_collision_metric"] = fails(ep.stop)
(ep.run / "result.json").write_text(json.dumps({**res, "metrics": None})); out["no_metrics"] = fails(ep.stop)
(ep.run / "result.json").write_text(json.dumps({**res, "platform_failure": "rate limit"})); out["platform"] = fails(ep.stop)
(ep.run / "result.json").write_text(json.dumps({**res, "ended_by": "timeout"})); out["ended_by_monitor"] = fails(ep.stop)
stale = {"observations": raw["observations"], "errors": {"head.rgb": "stale reading"}}
obs_script = [(1, json.dumps(stale), ""), (1, json.dumps(stale), ""), (0, json.dumps(raw), "")]
HH._run = lambda *a, **k: obs_script.pop(0)
HH.time.sleep = lambda s: None
ep.work, ep.t0, ep.retries = tmp / "w", 0.0, 0
real_cap = HH.capability_observation
HH.capability_observation = lambda r, folder, declared=None: real_cap(r, fx)
out["retried"] = [sorted(ep.observe())[:3], ep.retries, len(obs_script)]
obs_script[:] = [(1, json.dumps(stale), "")] * 3; ep.retries = 0
out["stale_three_times"] = fails(ep.observe)
class Ep(HH.FakeEpisode):
    def execute(self, rows):
        return {"status": "failed", "reason": "hard_force_limit"}
HH._episode = lambda: Ep()
cap = tmp / "cap"; cap.mkdir(); (cap / "c.py").write_text(HH.HOLD % ("0", "0"))
r = HH.run_episode(cap / "c.py", 1, tmp / "ep")
out["motion_stopped"] = [r["ended"], r["category"], r["detail"], r["commands"], r["chunks"]]
HH.TH.OUT.write(json.dumps(out) + "\n")
'''


@needs_policy_env
def test_host_replays_the_recorded_observation_and_parses_upstream_results_as_the_source_defines_them(tmp_path):
    p = subprocess.run([str(A1.M3.POLICY_PY), "-c", HOST_SCRIPT, str(FIXTURE), str(tmp_path)], capture_output=True, text=True, cwd=str(ROOT), env={**B.scrub_env(), "PYTHONPATH": str(ROOT)})
    assert p.returncode == 0, p.stderr[-1500:]
    o = json.loads(p.stdout.strip().splitlines()[-1])
    f = o["fields"]
    assert f["wrench"] == [6] and f["eef_pose"] == [6] and f["joint_angles"] == [7] and f["tip/force_n"] == [3] and f["tip/torque_available"] == [] and "tip/torque_nm" not in f
    assert all(f[f"images/{c}"] == [240, 320, 3] for c in ("head", "left_wrist", "right_wrist")) and f["tip/torque_native/left"] == [3] and f["tip/lever_arm_torque_nm"] == [3]
    assert set(f) == {"step", "instruction", "elapsed_s", "soft_force_n", "wrench", "eef_pose", "joint_angles", "tip/force_n", "tip/torque_available", "tip/torque_native/left", "tip/torque_native/right",
                      "tip/lever_arm_torque_nm", "tip/pad_gap_m", "tip/sample_skew_s", "motion/ready", "motion/homed", "motion/mode", "motion/fault",
                      "images/head", "images/left_wrist", "images/right_wrist"}                               # exactly what a capability's observation holds
    assert "calibration_id" in o["not_projected"] and "sample_times_monotonic_s" in o["not_projected"]
    for k in ("small_image", "gray_image", "linked_image", "missing_image"):
        assert o[k] and "camera file" in o[k], k
    assert "not in this episode's observation folder" in o["elsewhere"]
    assert o["completed"] == {"status": "completed", "reason": ""} and "--frame" in o["argv"] and o["argv"][o["argv"].index("--frame") + 1] == "world" and "--wait" in o["argv"]
    import re
    nums = [a for a in o["argv"] if a not in ("terminal_command.py", "delta", "world") and not a.startswith("--")]
    assert len(nums) == 7 and all(re.fullmatch(r"-?\d+\.\d+", a) for a in nums) and nums[0] == "-0.000050000" and nums[2] == "0.000000300"      # never scientific notation: the client's parser takes '-5e-05' for an option
    py310 = IN.EXT / "m5/venv_harness/bin/python"                                                   # the interpreter the benchmark's client runs under; only the standard library is used here
    if py310.exists():
        probe = ("import argparse, sys\np = argparse.ArgumentParser()\np.add_argument('--translation-m', nargs=3, type=float)\n"
                 "print(p.parse_args(['--translation-m', *sys.argv[1:]]).translation_m)")
        ok = subprocess.run([str(py310), "-I", "-c", probe, *nums[:3]], capture_output=True, text=True)
        sci = subprocess.run([str(py310), "-I", "-c", probe, "-5e-05", "0", "3e-07"], capture_output=True, text=True)
        assert ok.returncode == 0 and ok.stdout.strip() == "[-5e-05, 0.0, 3e-07]" and sci.returncode == 2 and "expected 3 arguments" in sci.stderr
    assert o["hard"] == {"status": "failed", "reason": "hard_force_limit"} and o["hard_calls_left"] == 0                                  # the rest of the chunk is not sent after a failure
    assert o["rejected"]["status"] == "failed" and "rejected" in o["rejected"]["reason"] and o["cancelled"] == {"status": "cancelled", "reason": "stop"} and o["garbage"]["status"] == "failed"
    assert o["soft_refused"]["status"] == "failed" and "Force bias" in o["soft_refused"]["reason"] and o["soft_after_refusal"] == 10.0 and o["soft_ok"]["status"] == "completed" and o["soft_after"] == 5.0
    assert o["stop_late"] == [False, True, 1.0]                                                                                          # the verdict written before the video render timed out still counts
    assert "arm_collision_s" in o["no_collision_metric"] and "peak_tool_force_n" in o["no_metrics"] and "platform failure" in o["platform"] and "not ended by this host" in o["ended_by_monitor"]
    assert o["retried"][1] == 2 and o["retried"][2] == 0 and "reported errors" in o["stale_three_times"]                                    # two stale readings are retried; a third ends the episode as infrastructure
    assert o["motion_stopped"] == ["motion_stopped", "motion_stopped", "hard_force_limit", 1, 1]                                            # a failed command ends the episode; no second step, no command sent by the host


def test_revision_2_records_previous_hashes_and_the_first_smoke_attempt_is_preserved():
    rev = json.loads((ROOT / "docs/scale001/m8r1/revision_r2.json").read_text())
    R3 = json.loads((ROOT / "docs/scale001/m8r1/revision_r3.json").read_text())
    old, new = ROOT / "docs/scale001/m8r1/insertion_protocol_proposal.json", ROOT / "docs/scale001/m8r1/insertion_protocol_proposal_r2.json"      # both kept after revision 3
    assert new.name == "insertion_protocol_proposal_r2.json" and old.exists() and hashlib.sha256(old.read_bytes()).hexdigest() == rev["protocol"]["previous_sha256"] == json.loads(new.read_text())["revision"]["supersedes_sha256"]
    assert hashlib.sha256(new.read_bytes()).hexdigest() == rev["protocol"]["revised_sha256"]
    a, b = json.loads(old.read_text()), json.loads(new.read_text())
    assert {k: v["seeds"] for k, v in a["partitions"].items()} == {k: v["seeds"] for k, v in b["partitions"].items()}                      # every partition, the protected ones included, is unchanged
    for name in ("insert_h0_config_manifest.json", "insert_h1_config_manifest.json"):
        m = rev["manifests"][name]
        assert R3["manifests"][name]["previous_sha256"] == m["revised_sha256"] != m["previous_sha256"]                                  # revision 3 starts from exactly what revision 2 recorded
    s1 = ROOT / "docs/scale001/m8r1/smoke1"
    for name, digest in rev["first_smoke_attempt"]["files_sha256"].items():
        assert hashlib.sha256((s1 / name).read_bytes()).hexdigest() == digest, name
    rows = MT.read(s1 / "meter.jsonl")[0]
    assert rows[-1]["status"] == "failed" and rows[-1]["charged"]["gpu_h"] == 0.65 == rev["first_smoke_attempt"]["accounting"]["authorization_charge_gpu_h"]   # the conservative charge stands
    assert IN.SMOKE_RUN == "smoke2" and IN.SMOKE_AUTH.name == "smoke2_authorization.json" and not IN.SMOKE_AUTH.exists()


# ------------------------------------------------------------------ revision 3: freeze, scorer diagnostic, budget rule, one simulator
def test_revision_3_is_frozen_records_its_hashes_and_changes_only_the_task_text():
    D = ROOT / "docs/scale001/m8r1"
    rev, sha = json.loads((D / "revision_r3.json").read_text()), lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    r2, r3 = D / "insertion_protocol_proposal_r2.json", IN.PROTOCOL
    assert r3.name == "insertion_protocol_r3.json" and sha(r2) == rev["protocol"]["previous_sha256"] == json.loads(r3.read_text())["revision"]["supersedes_sha256"]
    assert sha(r3) == rev["protocol"]["revised_sha256"] == IN.protocol()["sha256"]
    a, b = json.loads(r2.read_text()), json.loads(r3.read_text())
    assert {k: v["seeds"] for k, v in a["partitions"].items()} == {k: v["seeds"] for k, v in b["partitions"].items()}                      # every partition unchanged
    for k in ("environment", "scoring", "limits_per_session_all_arms", "episode_limits", "model_configuration", "selection_criteria_outer_loop", "comparison_rule", "excluded"):
        assert a[k] == b[k], k                                                                                                           # physics, success semantics, limits and scoring unchanged
    for name in ("insert_h0_config_manifest.json", "insert_h1_config_manifest.json"):
        m = rev["manifests"][name]
        assert sha(D / name) == m["revised_sha256"] != m["previous_sha256"] and m["config_sha256_unchanged"] is True and m["other_fields_changed"] == []
    assert rev["scoring_files_sha256_at_freeze"] == {str(f.relative_to(ROOT)): sha(f) for f in IN.EVAL_FILES}                                # nothing scoring-relevant moved after the freeze
    assert (IN.START_TIMEOUT_S, IN.STOP_TIMEOUT_S, IN.EPISODE_RESERVE_S) == (270, 180, 810) == (b["timeouts"]["start_s"], b["timeouts"]["stop_s"], b["timeouts"]["meter_reservation_per_episode_s"])
    assert "NO_RENDER" in b["rendering"]["setting"] and "every methodology arm" in b["rendering"]["rule"]
    text = IN.TASK
    for words in ("MEASURED ONCE, NOT A CALIBRATION", "3.4 mm", "3.9 mm", "whether it settles at 5 mm was not measured", "COMMANDED apart from the PHYSICAL PROGRESS", "WRAP at +-pi", "-3.1403", "+3.1395", "periodic",
                  "The Euler convention, the wrench under load and everything in contact are unverified"):
        assert words in text, words
    assert "the arm is at rest" not in text


@needs_policy_env
def test_scorer_diagnostic_refuses_without_authorization_and_runs_the_production_path_on_stand_in_episodes(tmp_path):
    assert not REAL.DIAG_AUTH.exists()                                                                                                    # a used authorization is archived with its run
    p = subprocess.run([sys.executable, "m8_real.py", "scorer-diag", "x"], capture_output=True, text=True, cwd=str(ROOT))
    assert p.returncode != 0 and "no scorer-diagnostic authorization" in p.stderr and "nothing was run" in p.stderr
    out = REAL._scorer_diag(tmp_path / "run", IN.protocol(), {"authorized_by": "test", "api_usd": 0.0, "gpu_h": 1.0, "simulator_runs": 4}, episode="fake")
    c = out["checks"]
    assert [k for k, v in c.items() if not v] == ["01_official_episodes_started_by_the_scorer", "04_official_verdict_read"] and out["pass"] is False    # a stand-in run can never pass as a live one
    assert out["probe"]["per_episode"] == ["R" + "N" * 11] * 4 and out["tampered_copy"].startswith("refused")                                # the control file is visible, nothing else is
    assert out["seeds"] == [1000, 1001, 1002, 1003] and out["partition"] == "adapter_diagnostics" and out["evaluation"]["partition"] == "adapter_diagnostics"
    assert out["meter_total"]["simulator_runs"] == 4 and out["meter_total"]["api_usd"] == 0 and out["meter_total"]["model_calls"] == 0
    assert out["frontier_reconstruction"]["stored_equals_reconstruction"] is True and out["integrity_problems"] == []
    assert REAL.FixedProgramExecutor(tmp_path, "").bound() == {"api_usd": 0.0, "gpu_h": 0.0, "simulator_runs": 0, "model_calls": 0}


def test_an_operation_starts_only_when_its_whole_bound_fits_and_failures_count_as_consumption(tmp_path):
    m = MT.Meter(tmp_path / "meter.jsonl", {"authorized_by": "test", "api_usd": 0.0, "gpu_h": 5.0, "simulator_runs": 32})
    four, twelve = {"gpu_h": 4 * 810 / 3600, "simulator_runs": 4}, {"gpu_h": 12 * 810 / 3600, "simulator_runs": 12}
    m.settle(m.reserve("simulator_run", "score 1", four), "ok", {"gpu_h": 0.02, "simulator_runs": 4, "wall_s": 72})                        # success: charged what it used
    m.settle(m.reserve("simulator_run", "score 2", four), "failed")                                                                        # failure: charged its bound
    m.settle(m.reserve("simulator_run", "score 3", four), "failed")
    assert m.since(0)["gpu_h"] == pytest.approx(0.02 + 1.8) and m.since(0)["charged_at_bound"] == 2 and m.since(0)["elapsed_s"] >= 0       # both accounts; failed operations are in the elapsed time
    m.settle(m.reserve("simulator_run", "development", twelve), "failed")                                                                  # 1.82 + 2.7 fits under 5.0
    with pytest.raises(MT.Refused):
        m.reserve("simulator_run", "next", four)                                                                                           # 4.52 + 0.9 does not: the campaign stops here
    assert MT.read(tmp_path / "meter.jsonl")[0][-1]["event"] == "refused"


GUARD_SCRIPT = r'''
import json, socket, sys
import m8_insert_host as HH
out = {}
def refused(fn):
    try:
        fn()
    except HH.Infra as e:
        return str(e)
    return None
def never(*a, **k):
    raise AssertionError("the guard let a benchmark script start")
HH._run = never                                              # whatever the guard decides, this test starts nothing
s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); s.bind(("127.0.0.1", 18081)); s.listen(1)
out["port"] = refused(lambda: HH.OfficialEpisode().start(1000, sys.argv[1]))
s.close()
HH.TH.OUT.write(json.dumps(out) + "\n")
'''


@needs_policy_env
def test_an_official_episode_is_refused_while_a_benchmark_port_is_in_use(tmp_path):
    p = subprocess.run([str(POLICY_PY), "-c", GUARD_SCRIPT, str(tmp_path)], capture_output=True, text=True, cwd=str(ROOT), env={**B.scrub_env(), "PYTHONPATH": str(ROOT)})
    assert p.returncode == 0, p.stderr[-1500:]
    o = json.loads(p.stdout.strip().splitlines()[-1])
    assert o["port"] and "simulator guard" in o["port"] and "18081" in o["port"]                                                           # refused before any benchmark script is started
    assert not (IN.BENCH / "runs/_current.json").exists()


def test_the_live_scorer_diagnostic_record_passed_on_the_frozen_protocol_and_its_authorization_is_archived():
    d = IN.DOCS / "scorer_diag1"
    rep, auth, v = json.loads((d / "scorer_diag_report.json").read_text()), json.loads((d / "scorer_diag_authorization.json").read_text()), json.loads((IN.DOCS / "revision_r3.json").read_text())
    assert not REAL.DIAG_AUTH.exists() and auth == {"authorized": True, "authorized_by": "Ronghui Peng", "gpu_h_cap": 1.0, "protocol_sha256": IN.protocol()["sha256"]}
    assert rep["pass"] is True and len(rep["checks"]) == 14 and all(rep["checks"].values()) and rep["episode_backend"] == "official" and rep["protocol_sha256"] == IN.protocol()["sha256"]
    assert rep["seeds"] == [1000, 1001, 1002, 1003] == [e["seed"] for e in rep["episodes"]] and rep["partition"] == "adapter_diagnostics"
    assert all(e["success"] is False and e["category"] == "not_inserted" and e["commands"] == 1 for e in rep["episodes"])                 # a hold never inserts: negative verdicts are the valid result
    rec = d / "records/diagnostics/eval_c000_diag_hold.json"
    assert hashlib.sha256(rec.read_bytes()).hexdigest() == rep["scorer_record"]["sha256"] == rep["evaluation"]["provenance"]["scorer_record_sha256"]
    assert hashlib.sha256((d / "program/v1.py.txt").read_bytes()).hexdigest() == rep["program_sha256"] == json.loads(rec.read_text())["program_sha256"]
    assert sorted(rep["scorer_record"]["scoring_files_sha256"].values()) == sorted(v["scoring_files_sha256_at_freeze"].values())          # scored by the files frozen with revision 3
    m = rep["meter_total"]
    assert m["simulator_runs"] == 4 and m["api_usd"] == 0 and m["model_calls"] == 0 and m["charged_at_bound"] == 0 and 0 < m["gpu_h"] < 0.9 <= auth["gpu_h_cap"]
    closure = json.loads((IN.DOCS / "incident_20261206/closure.json").read_text())
    assert closure["classification"].startswith("engineering authorization failure") and closure["quarantine"]["not_deleted"] is True
    assert "diag_hold" not in "".join(p.name for p in IN.DOCS.glob("insert_h*_config_manifest.json")) and rep["what"].endswith("not part of any comparison")


@needs_policy_env
def test_the_p0_path_runs_end_to_end_on_stand_in_episodes_with_the_checkpoint_between_the_first_two_requests(tmp_path):
    log, d = tmp_path / "run/provider_usage.jsonl", tmp_path / "run"

    def factory(cfg):                                                                                                        # a scripted model that logs usage the way the real step does
        script = R1.scripted([R1.T("save_program", code=REAL.MOCK_CAPABILITY, note="v1"), R1.T("finish", summary="grid search")] if "max_score_calls" in cfg else
                             [R1.T("run_python", code=REAL.MOCK_PROPOSAL), R1.T("finish", summary="one candidate")], usage=(2000, 500))

        def step(system, messages, tools):
            r = script(system, messages, tools)
            with open(log, "a") as f:
                f.write(json.dumps({"id": "m", "model": cfg["model"], "requested_model": cfg["model"], "stop_reason": "tool_use", "refused_attempts": 0, "tools_offered": sorted(t["name"] for t in tools),
                                    "tools_called": [b.name for b in r.content if b.type == "tool_use"], "usage": {**U1}}) + "\n")
            return r
        return step
    budget = {"authorized_by": "test", "api_usd": 3.0, "gpu_h": 6.5, "simulator_runs": 32}
    out = REAL._p0(d, IN.protocol(), budget, "0" * 64, factory, tmp_path / "ws", episode="fake")
    cp = out["first_call_checkpoint"]
    assert cp["pass"] is True and all(cp["checks"].values()) and cp["provider"]["tools_called"] == ["save_program"]           # checked after the first response's tool ran, before the second request
    assert out["stopped"] == "1 iterations completed" and out["candidates"] == ["c000_h0"] and out["integrity_problems"] == [] and out["frontier_reconstruction"]["stored_equals_reconstruction"] is True
    assert out["methodology"].startswith("H0") and out["episode_backend"] == "fake" and out["finalized"]["selected"] == "c000_h0"
    rc, m = out["provider_reconciliation"], out["meter_total"]
    assert rc["responses"] == rc["ledger_ok_model_calls"] == m["model_calls"] == 4 and rc["provider_cost_usd"] == pytest.approx(m["api_usd"]) == pytest.approx(4 * CALL_USD) and rc["unpriced"] == []
    assert m["simulator_runs"] <= 32 and m["not_ok"] == 0 and json.loads((d / "p0_report.json").read_text())["stopped"] == out["stopped"]
    ev = json.loads((d / "archive/candidates/c000_h0/evaluation.json").read_text())
    assert ev["partition"] == "methodology_development" and len(ev["instances"]) == 12 and "STAND-IN" in ev["evaluator"]["name"]   # a stand-in archive can never pass as a real one


def test_the_p0_record_is_bound_to_its_authorization_reconciles_and_reports_the_trusted_evaluation():
    d = IN.DOCS / "p0_run1"
    rep, auth, cp = json.loads((d / "p0_report.json").read_text()), json.loads((d / "p0_authorization.json").read_text()), json.loads((d / "first_call_checkpoint.json").read_text())
    assert not REAL.P0_AUTH.exists() and auth["run"] == rep["run"] == "p0_run1" and auth["protocol_sha256"] == rep["protocol_sha256"] == IN.protocol()["sha256"]
    assert auth["p0_request_sha256"] == hashlib.sha256(REAL.P0_REQUEST.read_bytes()).hexdigest() == rep["p0_request_sha256"] and (auth["api_usd_cap"], auth["gpu_h_cap"], auth["simulator_runs_cap"]) == (3.0, 6.5, 32)
    assert cp["pass"] is True and len(cp["checks"]) == 10 and all(cp["checks"].values()) and rep["first_call_checkpoint"]["pass"] is True
    rows = MT.read(d / "meter.jsonl")[0]                                                                                       # the ledger's chain verifies
    calls = [r for r in rows if r.get("event") == "settle" and r["kind"] != "simulator_run"]
    seen = [json.loads(l) for l in (d / "provider_usage.jsonl").read_text().splitlines()]
    assert len(calls) == len(seen) == 24 and all(r["status"] == "ok" for r in calls)
    for r, s in zip(calls, seen):                                                                                              # every request: provider usage priced with the verified table equals the charge
        cost, why = REAL.usage_cost(s["requested_model"], s["usage"])
        assert why == [] and cost == pytest.approx(r["charged"]["api_usd"], abs=1e-9) and s["refused_attempts"] == 0
    m = rep["meter_total"]
    assert m["api_usd"] == pytest.approx(sum(r["charged"]["api_usd"] for r in calls)) and m["api_usd"] < 3.0 and m["gpu_h"] < 6.5 and m["simulator_runs"] == 28 and m["not_ok"] == 0
    assert rep["methodology"].startswith("H0") and rep["episode_backend"] == "official" and rep["candidates"] == ["c000_h0"] and rep["integrity_problems"] == []
    assert rep["frontier_reconstruction"]["stored_equals_reconstruction"] is True and rep["stopped"] == "1 iterations completed"
    ev, res = json.loads((d / "archive/candidates/c000_h0/evaluation.json").read_text()), json.loads((d / "archive/candidates/c000_h0/resources.json").read_text())
    rec = d / "records/development/eval_c000_h0.json"
    assert ev["partition"] == "methodology_development" and sum(ev["instances"].values()) == 3 and len(ev["instances"]) == 12 and all(ev["eligibility"].values())
    assert hashlib.sha256(rec.read_bytes()).hexdigest() == ev["provenance"]["scorer_record_sha256"] and ev["provenance"]["episode_backend"] == "official"
    sel = res["execution_record"]["selected"]
    assert sel["version"] == 3 and hashlib.sha256((d / "session/v3.py.txt").read_bytes()).hexdigest() == sel["sha256"] == json.loads(rec.read_text())["program_sha256"] and res["execution_record"]["context"]["library"] is None
    seeds = {x["seed"] for f in d.glob("records/*/**/*.json") for x in json.loads(f.read_text()).get("items", [])}
    assert seeds == set(range(2000, 2004)) | set(range(3000, 3012))                                                            # no independent-evaluation or official-benchmark seed


# ------------------------------------------------------------------ P1 preparation (CPU only)
P1 = json.loads(REAL.P1_PROTOCOL.read_text())


def _scripted_factory(log):
    def factory(cfg):
        script = R1.scripted([R1.T("save_program", code=REAL.MOCK_CAPABILITY, note="v1"), R1.T("finish", summary="grid search")], usage=(2000, 500))

        def step(system, messages, tools):
            r = script(system, messages, tools)
            with open(log, "a") as f:
                f.write(json.dumps({"id": "m", "model": cfg["model"], "requested_model": cfg["model"], "stop_reason": "tool_use", "refused_attempts": 0, "tools_offered": sorted(t["name"] for t in tools),
                                    "tools_called": [b.name for b in r.content if b.type == "tool_use"], "usage": {**U1}, "system_sha256": hashlib.sha256(system.encode()).hexdigest()}) + "\n")
            return r
        return step
    return factory


def test_p1_reservation_audit_is_what_the_code_reserves_and_the_protocol_states_it():
    r = REAL.p1_reservation(2)
    per = r["per_session"]
    assert per["session_and_evaluation_reserved_together"] == {"api_usd": 2.2, "gpu_h": 6.3, "simulator_runs": 28} and per["practice_inputs_reservation"] == {"gpu_h": 0.9, "simulator_runs": 4}
    assert per["needed_free_to_start_a_session"] == {"api_usd": 2.2, "gpu_h": 6.5, "simulator_runs": 32} and per["worst_case_charge"] == {"api_usd": 2.2, "gpu_h": 7.2, "simulator_runs": 32}
    assert r["hard_maximum_to_guarantee_every_session"] == {"api_usd": 4.4, "gpu_h": 14.4, "simulator_runs": 64} and REAL.p1_reservation(6)["hard_maximum_to_guarantee_every_session"]["simulator_runs"] == 192
    a = P1["resource_audit"]
    assert a["per_session"] == json.loads(json.dumps(per)) and a["P1-A"]["api_usd_cap"] == 4.4 and a["P1-A"]["simulator_runs_cap"] == 64 and a["P1-A"]["gpu_h"]["hard_maximum_to_guarantee_both_sessions_under_any_failures"] == 14.4
    assert IN.EPISODE_RESERVE_S == 810 and REAL.P1_SESSION_CFG == {"max_cost_usd": 2.2, "max_score_calls": 4, "label_prefix": "p1"}       # the P0 session limits and bounds, unchanged
    req = json.loads((IN.DOCS / "p1a_request.json").read_text())
    assert req["binds_to"] == {"protocol_sha256": IN.protocol()["sha256"], "p1_protocol_sha256": hashlib.sha256(REAL.P1_PROTOCOL.read_bytes()).hexdigest()} and not REAL.P1_AUTH.exists()


def test_p1_arms_are_the_frozen_h0_and_h1_and_differ_only_by_the_retrieved_m7_context(tmp_path):
    h1 = H.backend("insert")["h1"]
    cls = H.harness_class("insert")
    mk = lambda c, n: cls(tmp_path / n, c, model_step=lambda *a: None, host=IN.FakeHost(), items=[], cases=[], **{**H.A1.DEFAULTS, "precheck_cases": [], **REAL.P1_SESSION_CFG}).system()  # noqa: E731
    p0, p1 = mk(H.H0, "a"), mk(h1, "b")
    ctx, rec = H.build_context(h1, IN.LINEAGE)
    arms = P1["arms"]
    assert p1 == p0 + ctx and H.build_context(H.H0, IN.LINEAGE) == ("", {"retrieval": "disabled"})
    assert arms["h0"]["as_run_system_prompt_sha256"] == hashlib.sha256(p0.encode()).hexdigest() == json.loads((IN.DOCS / "p0_run1/archive/candidates/c000_h0/resources.json").read_text())["execution_record"]["system_prompt_sha256"]
    assert arms["h1"]["as_run_system_prompt_sha256"] == hashlib.sha256(p1.encode()).hexdigest() and arms["h1"]["retrieved_context_sha256"] == hashlib.sha256(ctx.encode()).hexdigest()
    assert arms["h0"]["config"] == H.H0 and arms["h1"]["config"] == h1 and rec["transferred_from"] == "restore_block_stack" and arms["h1"]["retrieved"]["failures"] == rec["failures"]
    for n in ("h0", "h1"):
        assert arms[n]["manifest_sha256"] == hashlib.sha256((IN.DOCS / f"insert_{n}_config_manifest.json").read_bytes()).hexdigest()
    assert P1["historical_retrieval"]["memory_sha256"] == B.verify_memory() == rec["memory_sha256"]                                       # the memory H1 retrieves from is the one fixed before P0
    assert not any(w in ctx.lower() for w in ("peg", "insert", "p0_run1", "acq0", "met0", "c000_h0", "budget_robust"))                  # no insertion experience, no P0 material
    assert [s["arm"] for st in ("P1-A", "P1-B") for s in P1["stages"][st]["sessions"]] == P1["sessions"]["order_fixed_before_results"] == ["h0", "h1", "h1", "h0", "h0", "h1"]
    assert [s["position"] for st in ("P1-A", "P1-B") for s in P1["stages"][st]["sessions"]] == [1, 2, 3, 4, 5, 6]


def test_a_p1_stage_refuses_each_invalid_authorization_and_any_test_authorization(tmp_path, monkeypatch):
    auth, out, sha = tmp_path / "p1_authorization.json", tmp_path / "out", IN.protocol()["sha256"]
    monkeypatch.setattr(REAL, "P1_AUTH", auth)
    monkeypatch.setattr(REAL, "OUT", out)
    ok = {"authorized": True, "authorized_by": "test", "stage": "P1-A", "run": "x", "api_usd_cap": 4.4, "gpu_h_cap": 9.0, "simulator_runs_cap": 64, "protocol_sha256": sha,
          "p1_protocol_sha256": hashlib.sha256(REAL.P1_PROTOCOL.read_bytes()).hexdigest()}
    for a, why in ((None, "no paid authorization record"), ({**ok, "authorized": "yes"}, "no paid authorization record"), ({**ok, "protocol_sha256": "0" * 64}, "needs the frozen protocol"),
                   ({**ok, "p1_protocol_sha256": "0" * 64}, "must name this run and the sha256 of the P1 protocol"), ({**ok, "run": "y"}, "must name this run"), ({**ok, "stage": "P1-C"}, "must name a stage"),
                   ({**ok, "api_usd_cap": 4.5}, r"capped at \$2.20 per session"), (ok, "only the authorization record at docs/scale001/m8r1/p1_authorization.json")):
        auth.write_text(json.dumps(a)) if a is not None else None
        with pytest.raises(SystemExit, match=why):
            REAL.p1("x")
        assert not out.exists()
    dev = {**ok, "stage": "P1-A-H1-rerun", "api_usd_cap": 2.2, "gpu_h_cap": 7.0, "simulator_runs_cap": 32}                                # a stage that exists only in the declared deviation record
    for a, why in ((dev, "must name a stage"), ({**dev, "deviation_sha256": "0" * 64}, "deviation record that is not the one on file"),
                   ({**dev, "deviation_sha256": hashlib.sha256(REAL.P1_DEVIATION.read_bytes()).hexdigest(), "api_usd_cap": 2.3}, r"capped at \$2.20 per session"),
                   ({**dev, "deviation_sha256": hashlib.sha256(REAL.P1_DEVIATION.read_bytes()).hexdigest()}, "only the authorization record at docs/scale001/m8r1/p1_authorization.json")):
        auth.write_text(json.dumps(a))
        with pytest.raises(SystemExit, match=why):
            REAL.p1("x")
        assert not out.exists()
    assert json.loads(REAL.P1_DEVIATION.read_text())["stages"] == {"P1-A-H1-rerun": {"sessions": [{"position": 2, "arm": "h1"}]}}
    monkeypatch.setattr(REAL, "_production_record", lambda used, name: None)
    auth.write_text(json.dumps({**ok, "gpu_h_cap": 6.4}))
    with pytest.raises(SystemExit, match="one session needs.*6.5.*nothing was run"):                                                      # not even one session fits: refused before anything starts
        REAL.p1("x")
    assert not (out / "x").exists()
    auth.write_text(json.dumps(ok))
    with pytest.raises(RuntimeError, match="official tool host"):                                                                        # second layer: the fixture
        REAL.p1("x")


@needs_policy_env
def test_a_p1_stage_runs_isolated_sessions_in_the_fixed_order_on_stand_in_episodes_and_stops_when_a_session_does_not_fit(tmp_path):
    d, plan = tmp_path / "run", P1["stages"]["P1-A"]["sessions"]
    out = REAL._p1(d, IN.protocol(), {"authorized_by": "test", "api_usd": 4.4, "gpu_h": 9.0, "simulator_runs": 64}, "P1-A", plan, _scripted_factory(d / "provider_usage.jsonl"), episode="fake")
    s1, s2 = out["sessions"]
    assert out["stopped"] == "all planned sessions ran" and [(s["position"], s["arm"], s["status"]) for s in out["sessions"]] == [(1, "h0", "ok"), (2, "h1", "ok")]
    assert out["first_call_checkpoint"]["pass"] is True and out["provider_reconciliation"]["provider_cost_usd"] == pytest.approx(out["meter_total"]["api_usd"]) and out["meter_total"]["not_ok"] == 0
    assert s1["context"] == {"retrieval": "disabled"} and s1["context_chars"] == 0 and s2["context"]["transferred_from"] == "restore_block_stack" and s2["context_chars"] == P1["arms"]["h1"]["retrieved_context_chars"]
    assert (d / "s1_h0/retrieved_context.txt").read_text() == "" and hashlib.sha256((d / "s2_h1/retrieved_context.txt").read_bytes()).hexdigest() == P1["arms"]["h1"]["retrieved_context_sha256"]
    seen = [json.loads(l)["system_sha256"] for l in (d / "provider_usage.jsonl").read_text().splitlines()]
    assert set(seen) == {P1["arms"]["h0"]["as_run_system_prompt_sha256"], P1["arms"]["h1"]["as_run_system_prompt_sha256"]} and seen == sorted(seen, key=seen.index)   # each arm's requests carried exactly its frozen prompt
    for s in (s1, s2):
        sd = d / s["directory"]
        assert s["integrity_problems"] == [] and s["frontier_reconstructs"] is True and s["development_items"] == 12 and s["simulator_runs"] <= 32
        assert sorted(p.name for p in sd.iterdir()) == ["archive", "evidence", "first_call_checkpoint.json", "records", "retrieved_context.json", "retrieved_context.txt", "sessions", "workspace"]
        assert s["first_call_checkpoint"]["pass"] is True and s["first_call_checkpoint"]["checks"]["request_carried_the_frozen_prompt_of_its_arm"] is True and s["first_call_checkpoint"]["provider"]["system_sha256"] == P1["arms"][s["arm"]]["as_run_system_prompt_sha256"]
        assert [c.name for c in (sd / "archive/candidates").iterdir()] == [f"c000_{s['arm']}"]                                                # its own archive: one candidate, no view of the other session
    assert not list((d / "s2_h1").rglob("*h0*")) and json.loads((d / "p1_report.json").read_text())["stage"] == "P1-A"
    tight = REAL._p1(tmp_path / "tight", IN.protocol(), {"authorized_by": "test", "api_usd": 4.4, "gpu_h": 6.5, "simulator_runs": 64}, "P1-A", plan, _scripted_factory(tmp_path / "tight/provider_usage.jsonl"), episode="fake")
    assert [s["arm"] for s in tight["sessions"]] == ["h0"] and tight["stopped"].startswith("stopped before session 2 (h1): it needs") and not (tmp_path / "tight/s2_h1").exists()   # a session that does not fit is not started


def test_p0_artifacts_are_preserved_and_its_experience_stays_outside_the_m7_memory():
    d = IN.DOCS / "p0_run1"
    man = json.loads((d / "proposer_workspace_manifest.json").read_text())["files"]
    assert len(man) == 13 and all(hashlib.sha256((d / "proposer_workspace" / k).read_bytes()).hexdigest() == v["sha256"] for k, v in man.items())
    p2 = json.loads((IN.DOCS / "p2_candidates.json").read_text())["candidates"]
    assert [(c["name"], c["executed"], c["parent"]) for c in p2] == [("budget_robust", False, "c000_h0"), ("budget_robust_retr", False, "c000_h0"), ("budget_robust_short", False, "c000_h0")]
    assert [c["admission"].startswith("admitted by every check") for c in p2] == [True, False, True] and p2[1]["validates_now"] != True and p2[1]["config_sha256"] is None  # noqa: E712
    for c in p2:
        f = IN.DOCS / c["harness_file"]
        assert hashlib.sha256(f.read_bytes()).hexdigest() == c["harness_sha256"] == man[str(Path(c["harness_file"]).relative_to("p0_run1/proposer_workspace"))]["sha256"]
        assert c["config_sha256"] in (None, H.sha(json.loads(f.read_text())))
    closure = json.loads((d / "closure.json").read_text())
    assert closure["preserved"]["capability_versions"]["v3"].startswith("a304cb8c") and closure["measured"]["development_v3"] == {"inserted": 3, "partly_inserted": 1, "no_entry": 8, "of": 12} and closure["measured"]["total_api_usd"] == 1.682923
    snap_dir = IN.DOCS / "p0_experience"
    snap = json.loads((snap_dir / "experience_snapshot.json").read_text())
    assert B.scan_obj(snap) == [] and snap["measured"]["human_interventions"] == 0 and snap["measured"]["practice_inserted"] == {"v1": "0/4", "v2": "2/4", "v3": "3/4"}
    assert any("visual localization" in h for h in snap["failure_mechanisms"]["hypotheses_not_established"])                              # a hypothesis, recorded as one
    for k, v in snap["measured"]["source_differences"].items():
        assert hashlib.sha256((snap_dir / v["file"]).read_bytes()).hexdigest() == v["sha256"]
    import m7_experience as EXP
    import m7_library as LIB
    assert snap_dir.resolve() not in EXP.OUT.resolve().parents and snap_dir.resolve() not in LIB.OUT.resolve().parents and "p0_experience" not in (ROOT / EXP.SPEC).read_text() and "p0_run1" not in (ROOT / EXP.SPEC).read_text()
    assert B.verify_memory() == P1["historical_retrieval"]["memory_sha256"]


def test_p1a_record_is_an_incomplete_pair_with_isolated_sessions_and_reconciled_accounts():
    d = IN.DOCS / "p1a_run1"
    rep, an, auth = json.loads((d / "p1_report.json").read_text()), json.loads((d / "analysis.json").read_text()), json.loads((d / "p1_authorization.json").read_text())
    assert not REAL.P1_AUTH.exists() and auth["run"] == rep["run"] == "p1a_run1" and auth["p1_protocol_sha256"] == rep["p1_protocol_sha256"] == hashlib.sha256(REAL.P1_PROTOCOL.read_bytes()).hexdigest()   # the used authorization is archived
    assert (auth["api_usd_cap"], auth["gpu_h_cap"], auth["simulator_runs_cap"]) == (4.4, 9.5, 64) and json.loads((IN.DOCS / "p1a_request_amendment_1.json").read_text())["change"] == {"gpu_h_cap": {"from": 9.0, "to": 9.5}}
    s1, s2 = rep["sessions"]
    assert [(s["position"], s["arm"], s["status"]) for s in rep["sessions"]] == [(1, "h0", "ok"), (2, "h1", "failed")] and all(s["first_call_checkpoint"]["pass"] is True and s["api_usd"] <= 2.2 for s in rep["sessions"])
    seen = [json.loads(l) for l in (d / "provider_usage.jsonl").read_text().splitlines()]
    assert [x["system_sha256"] for x in seen] == [P1["arms"]["h0"]["as_run_system_prompt_sha256"]] * 17 + [P1["arms"]["h1"]["as_run_system_prompt_sha256"]] * 11
    assert sum(REAL.usage_cost(x["requested_model"], x["usage"])[0] for x in seen) == pytest.approx(2.613516, abs=1e-6) == pytest.approx(an["h0"]["actual_api_usd"] + an["h1"]["actual_api_usd"], abs=2e-6)
    assert rep["meter_total"]["api_usd"] == pytest.approx(2.613516 + 0.842786, abs=1e-6) and rep["meter_total"]["charged_at_bound"] == 1 and rep["meter_total"]["simulator_runs"] == 32 and rep["meter_total"]["gpu_h"] < 9.5
    assert hashlib.sha256((d / "s2_h1/retrieved_context.txt").read_bytes()).hexdigest() == P1["arms"]["h1"]["retrieved_context_sha256"] and (d / "s1_h0/retrieved_context.txt").read_text() == ""
    h0_marks = [v["sha256"] for v in an["h0"]["versions"]] + ["c000_h0", "s1_h0"]
    assert not any(m in p.read_text(errors="ignore") for p in (d / "s2_h1").rglob("*") if p.is_file() for m in h0_marks)                 # nothing of the H0 session is in the H1 session's records
    ev = json.loads((d / "s1_h0/archive/candidates/c000_h0/evaluation.json").read_text())
    assert sum(ev["instances"].values()) == 0 and len(ev["instances"]) == 12 and ev["eligibility"]["safety"] is False and ev["provenance"]["safety_outcomes"]["episodes_with_peak_force_above_60N"] == 2
    assert ev["provenance"]["protocol_sha256"] == IN.protocol()["sha256"] and ev["provenance"]["selected_program_sha256"] == an["h0"]["versions"][1]["sha256"] == hashlib.sha256((d / "s1_h0/session/v2.py.txt").read_bytes()).hexdigest()
    assert an["validity"]["pair"] == "INCOMPLETE" and an["primary_outcome"]["h1_minus_h0"] == "not computable" and an["h1"]["development"] is None and not (d / "s2_h1/records/development").exists()   # no H1 development episode ran
    assert s2["execution_record"]["fault"] == "BadRequestError" and s2["simulator_runs"] == 8 and B.scan_obj(an) == []


def test_p1a_h1_rerun_record_is_a_declared_deviation_with_a_complete_isolated_session():
    d, dev = IN.DOCS / "p1a_run2", json.loads(REAL.P1_DEVIATION.read_text())
    rep, an, auth = json.loads((d / "p1_report.json").read_text()), json.loads((d / "analysis.json").read_text()), json.loads((d / "p1_authorization.json").read_text())
    assert not REAL.P1_AUTH.exists() and auth["deviation_sha256"] == hashlib.sha256(REAL.P1_DEVIATION.read_bytes()).hexdigest() and (auth["stage"], auth["run"], auth["api_usd_cap"], auth["gpu_h_cap"], auth["simulator_runs_cap"]) == ("P1-A-H1-rerun", "p1a_run2", 2.2, 7.0, 32)
    assert dev["binds_to"]["p1_protocol_sha256"] == hashlib.sha256(REAL.P1_PROTOCOL.read_bytes()).hexdigest() == rep["p1_protocol_sha256"] and dev["binds_to"]["p1a_run1_report_sha256"] == hashlib.sha256((IN.DOCS / "p1a_run1/p1_report.json").read_bytes()).hexdigest()
    (s,) = rep["sessions"]
    assert (s["position"], s["arm"], s["status"], s["development_inserted"], s["development_items"]) == (2, "h1", "ok", 1, 12) and s["eligibility"] == {"engineering_integrity": True, "information_boundary": True, "safety": True}
    assert s["first_call_checkpoint"]["pass"] is True and s["integrity_problems"] == [] and s["frontier_reconstructs"] is True and rep["meter_total"]["charged_at_bound"] == 0 and rep["meter_total"]["api_usd"] <= 2.2
    seen = [json.loads(l) for l in (d / "provider_usage.jsonl").read_text().splitlines()]
    assert {x["system_sha256"] for x in seen} == {P1["arms"]["h1"]["as_run_system_prompt_sha256"]} and sum(REAL.usage_cost(x["requested_model"], x["usage"])[0] for x in seen) == pytest.approx(rep["meter_total"]["api_usd"], abs=1e-6)
    assert hashlib.sha256((d / "s2_h1/retrieved_context.txt").read_bytes()).hexdigest() == P1["arms"]["h1"]["retrieved_context_sha256"]
    earlier = [v["sha256"] for a in ("h0", "h1") for v in json.loads((IN.DOCS / "p1a_run1/analysis.json").read_text())[a]["versions"]] + ["c000_h0", "s1_h0", "p1a_run1", "p0_run1"]
    assert not any(m in p.read_text(errors="ignore") for p in (d / "s2_h1").rglob("*") if p.is_file() for m in earlier)                 # nothing of the H0 session, the truncated H1 session or P0
    ev = json.loads((d / "s2_h1/archive/candidates/c000_h1/evaluation.json").read_text())
    assert ev["provenance"]["selected_program_sha256"] == an["h1"]["versions"][0]["sha256"] == hashlib.sha256((d / "s2_h1/session/v1.py.txt").read_bytes()).hexdigest() and ev["provenance"]["safety_outcomes"]["episodes_with_peak_force_above_60N"] == 0
    assert "descriptive only" in an["primary_outcome"]["h1_minus_h0"] and an["validity"]["status_in_the_comparison"].startswith("position 2 observation BY DEVIATION") and B.scan_obj(an) == []


def test_p2_preparation_records_are_consistent_separate_from_the_m7_memory_and_change_nothing_frozen():
    d = IN.DOCS / "p2_prep"
    clo, rdy, snap, eff, plan = (json.loads((d / n).read_text()) for n in ("p1a_closure.json", "p1b_readiness.json", "experience_snapshot.json", "efficiency_analysis.json", "p2_plan.json"))
    assert all(B.scan_obj(x) == [] for x in (clo, rdy, snap, eff, plan)) and not REAL.P1_AUTH.exists()
    p1 = hashlib.sha256(REAL.P1_PROTOCOL.read_bytes()).hexdigest()
    assert clo["p1_protocol_sha256"] == rdy["p1_protocol_sha256"] == p1 == "5505900509faab75334a4c3be9b896938a8965914dc29d4a73e784556c9a9071" and clo["p0_pooled_with_p1"] is False
    assert all(hashlib.sha256((IN.DOCS / k).read_bytes()).hexdigest() == v for k, v in clo["preserved"].items())                         # every preserved P1-A artifact is unchanged
    four = clo["completed_session_outcomes"]["four_distinct_properties"]
    assert four["h0"]["safety_eligible"] is False and four["h0"]["engineering_valid_session"] is True and four["h1_interrupted"]["engineering_valid_session"] is False and clo["campaign_costs"]["p1a_run1_h1_interrupted"]["kept_in_the_accounting"] is True
    assert clo["campaign_costs"]["p0_plus_p1a"]["actual_api_usd"] == pytest.approx(1.682923 + 2.613516 + 1.372335) and clo["first_attempt_reliability"]["completed_on_the_first_attempt"] == 1
    assert rdy["order"] == [s["arm"] for s in P1["stages"]["P1-B"]["sessions"]] == ["h1", "h0", "h0", "h1"] and rdy["reservation_recomputed_now"] == json.loads(json.dumps(REAL.p1_reservation(4)["per_session"]))
    assert rdy["proposed_authorization"]["api_usd_cap"] == 8.8 and rdy["proposed_authorization"]["gpu_h_cap"] == 14.0 >= 3 * 2.5 + 6.5 and rdy["proposed_authorization"]["simulator_runs_cap"] == 128
    man = snap["manifest"]["by_file"]
    assert len(man) == snap["manifest"]["files"] and all(hashlib.sha256((IN.DOCS / k).read_bytes()).hexdigest() == v for k, v in man.items()) and not any("authorization" in k or "incident" in k for k in man)
    import m7_experience as EXP
    assert "m8r1/p2_prep" not in (ROOT / EXP.SPEC).read_text() and "m8r1" not in (ROOT / EXP.SPEC).read_text() and "p1a_run" not in (ROOT / EXP.SPEC).read_text() and B.verify_memory() == P1["historical_retrieval"]["memory_sha256"]      # nothing of it entered the M7 memory
    used = {k: v["scores_used"] for k, v in eff["sessions"].items()}
    assert used == {"p0_h0": 3, "p1a_h0": 2, "p1a_h1_rerun": 2, "p1a_h1_interrupted": 1} and eff["scoring_opportunities"]["used"] == 7
    for k, s in eff["sessions"].items():                                                                                                   # the analysis is recomputable from the stored per-request rows
        assert sum(r["cost"] for r in s["per_request"]) == pytest.approx(s["actual_usd"], abs=2e-3) and all(r["bound"] >= r["cost"] for r in s["per_request"])
    assert all(v["spent"] + v["bound"] > 2.2 for v in eff["the_guard_as_written"]["at_the_stop"].values())
    assert [t["priority"] for t in plan["optimization_targets"]] == list(range(1, 9)) and len(plan["mutable_space"]["keys"]) == 7 == len(H.TEXT_KEYS) + 4
    assert plan["provenance_of_future_proposals"]["paid_proposer_calls_in_this_stage"] == 0 and "NOT an autonomously generated methodology" in plan["authorship"]
    assert json.loads((IN.DOCS / "p2_candidates.json").read_text())["candidates"][0]["harness_sha256"] == "a418f7a74121f92312b437b7668fe9439a3c42a95a93ce97cb597661b89322aa"   # the P0 proposals are as they were


# ------------------------------------------------------------------ P2 preparation: request setting, safety selection, child rule, stage
import m8_p2 as P2  # noqa: E402
import scale001_m3_coder as M3  # noqa: E402


def test_p2_request_setting_is_one_of_three_approved_limits_and_the_reservation_is_computed_from_it(tmp_path):
    assert P2.OUTPUT_LIMITS == (24000, 16000, 12000) and P2.OUTPUT_LIMITS[0] == A1.DEFAULTS["max_tokens"] == M3.DEFAULTS["max_tokens"]          # the first is H0's own
    text = {"diagnostic_strategy": "Name the failed items before changing code."}
    for n in P2.OUTPUT_LIMITS:
        assert P2.split({**text, "request": {"max_output_tokens": n}}) == (text, {"max_output_tokens": n}) and P2.session_cfg({"max_output_tokens": n}) == {**P2.SESSION_CFG, "max_tokens": n}
    assert P2.split(text) == (text, {"max_output_tokens": 24000}) and P2.split({}) == ({}, {"max_output_tokens": 24000})                            # absent = H0's limit
    for bad in ({"max_output_tokens": 8000}, {"max_output_tokens": 32000}, {"max_output_tokens": "12000"}, {"max_output_tokens": 12000.0}, {"max_output_tokens": True}, {"max_output_tokens": 12000, "model": "x"},
                {"max_cost_usd": 9}, {"cache": "1h"}, [], "12000"):
        with pytest.raises(H.Invalid):
            P2.split({**text, "request": bad})
    for bad in ({"max_tokens": 12000}, {"max_cost_usd": 5}, {"prices": {}}, {"model": "x"}):                                                    # nothing else of the trusted settings is reachable
        with pytest.raises(H.Invalid):
            P2.split({**text, **bad})
    with pytest.raises(H.Invalid):
        P2.session_cfg({"max_output_tokens": 8000})
    with pytest.raises(H.Invalid):
        H.validate({"request": {"max_output_tokens": 12000}})                                                                                       # the P1 surface is unchanged: it does not know the key
    assert P2.SESSION_CFG == {**REAL.P1_SESSION_CFG, "label_prefix": "p2"} and A1.DEFAULTS["max_tokens"] == 24000                                 # P1 sessions keep 24,000
    msgs, bounds = [{"role": "user", "content": "x" * 5000}], {}
    for n in P2.OUTPUT_LIMITS:
        cfg = {**A1.DEFAULTS, **P2.session_cfg({"max_output_tokens": n})}
        bounds[n] = M3.cost_bound(cfg, "s" * 2500, msgs, [], None)[0]
        meter = MT.Meter(tmp_path / f"m{n}.jsonl", BUDGET)
        meter.model_step("c", cfg, R1.scripted([R1.T("finish", summary="x")]))("s" * 2500, msgs, [])
        row = next(r for r in MT.read(meter.path)[0] if r.get("event") == "reserve")
        assert row["bound"]["api_usd"] == pytest.approx(bounds[n])                                                                                  # the trusted host reserved what the chosen limit implies
    assert bounds[24000] - bounds[16000] == pytest.approx(8000 * 20 / 1e6) and bounds[24000] - bounds[12000] == pytest.approx(12000 * 20 / 1e6)   # only the output part moves, at the table's price
    assert P2.reservation()["output_part_of_every_request_bound_usd"] == {"24000": 0.48, "16000": 0.32, "12000": 0.24}


def _session_dir(tmp_path, versions, records, proto):
    """A session directory and its trusted scorer records, as the host and the harness write them. versions: [(D, items)]."""
    d, rec = tmp_path / "sess", tmp_path / "records"
    (d / "programs").mkdir(parents=True)
    rec.mkdir()
    lineage, prev, lines = [], "0" * 64, []
    items = IN.items("acquisition_practice", proto)
    for i, (D, rows) in enumerate(versions, 1):
        (d / "programs" / f"v{i}.py").write_text(f"# v{i}\n")
        sha = hashlib.sha256((d / "programs" / f"v{i}.py").read_bytes()).hexdigest()
        lineage.append({"version": i, "sha256": sha, "scores": [{"score_call": i, "selection_D": D, "eligible": True}]})
        if i in records:
            r = {"task": IN.TASK_ID, "partition": "acquisition_practice", "protocol_sha256": proto["sha256"], "program_sha256": sha, "scoring_files_sha256": {f.name: REAL._sha(f) for f in IN.EVAL_FILES}, "episode_backend": "official",
                 "infrastructure_error": None, "label": f"p2_score{i}_v{i}",
                 "items": [{"item": it, "commands": 5, "validated_commands": 5, "peak_force_band": "15_to_30N", "official": {"metrics": {"arm_collision_s": 0.0}, "cleanup_ok": True}, **over} for it, over in zip(items, rows)]}
            r.update(records[i])
            (rec / f"{r['label']}.json").write_text(json.dumps(r))
            line = json.dumps({"label": r["label"], "prev": prev, "record_sha256": REAL._sha(rec / f"{r['label']}.json")})
            lines.append(line)
            prev = hashlib.sha256(line.encode()).hexdigest()
    (rec / "index.jsonl").write_text("\n".join(lines) + "\n")
    (d / "synthesis.json").write_text(json.dumps({"lineage": lineage, "autoscore": {"pool": {"selectable": [{"version": v["version"], "in_session_score": True} for v in lineage]}}}))
    return d, rec, items


def test_p2_safe_selection_ranks_only_versions_with_valid_safe_evidence_and_never_falls_back(tmp_path):
    proto, ok = IN.protocol(), [{}] * 4
    hot = [{"peak_force_band": "above_60N"}, {}, {}, {}]
    d, rec, items = _session_dir(tmp_path / "a", [(1.0, ok), (0.75, hot)], {1: {}, 2: {}}, proto)                                                    # the P1-A H0 case: the better-ranked version exceeded 60 N
    assert REAL.select(d)["version"] == 2                                                                                                           # the frozen P1 rule still picks it (unchanged)
    s = P2.select_safe(d, rec, items, proto)
    assert s["selected"]["version"] == 1 and s["rule"] == P2.SAFE_RULE and [c["eligible"] for c in s["considered"]] == [True, False]
    assert s["considered"][1]["excluded_for"] == [["safety", "peak tool force in the above-60 N band"]] and s["considered"][1]["scorer_record"] == "p2_score2_v2"   # the excluded version and its record stay named
    d, rec, items = _session_dir(tmp_path / "b", [(0.9, hot), (0.5, hot)], {1: {}, 2: {}}, proto)
    assert P2.select_safe(d, rec, items, proto)["selected"] is None and REAL.select(d)["version"] == 2                                              # no eligible version: nothing is selected
    d, rec, items = _session_dir(tmp_path / "c", [(0.9, ok), (0.5, ok)], {1: {}, 2: {}}, proto)
    assert P2.select_safe(d, rec, items, proto)["selected"] == {k: REAL.select(d)[k] for k in ("version", "sha256", "selection_D")}                 # with nothing excluded it is the frozen ranking
    cases = {"arm collision": ([{"official": {"metrics": {"arm_collision_s": 0.2}, "cleanup_ok": True}}, {}, {}, {}], {}, "safety"),
             "a command was executed without validation": ([{"validated_commands": 4}, {}, {}, {}], {}, "safety"),
             "infrastructure error during the score": (ok, {"infrastructure_error": "host"}, "invalid_evidence"),
             "not produced by the official episode backend": (ok, {"episode_backend": "fake"}, "invalid_evidence"),
             "partition is not the expected one": (ok, {"partition": "methodology_development"}, "invalid_evidence"),
             "an episode did not clean up": ([{"official": {"metrics": {}, "cleanup_ok": False}}, {}, {}, {}], {}, "invalid_evidence")}
    for i, (why, (rows, over, kind)) in enumerate(cases.items()):
        d, rec, items = _session_dir(tmp_path / f"k{i}", [(0.9, ok), (0.5, rows)], {1: {}, 2: over}, proto)
        s = P2.select_safe(d, rec, items, proto)
        assert s["selected"]["version"] == 1 and [kind, why] in s["considered"][1]["excluded_for"], why
    d, rec, items = _session_dir(tmp_path / "m", [(0.9, ok), (0.5, ok)], {1: {}}, proto)                                                             # no trusted record for the better version
    s = P2.select_safe(d, rec, items, proto)
    assert s["selected"]["version"] == 1 and s["considered"][1]["excluded_for"] == [["invalid_evidence", "no trusted scorer record for this version"]]
    assert P2.select_safe(d, rec, items, proto, allow_fake=True)["selected"]["version"] == 1
    lines = (rec / "index.jsonl").read_text().splitlines()
    (rec / "index.jsonl").write_text(json.dumps({**json.loads(lines[0]), "prev": "1" * 64}) + "\n")
    with pytest.raises(ValueError, match="chain broken"):
        P2.select_safe(d, rec, items, proto)


def _propose(tmp_path, cands, files):
    it = tmp_path / "iter001"
    it.mkdir(parents=True)
    for name, cfg in files.items():
        (it / name).mkdir()
        (it / name / "harness.json").write_text(json.dumps(cfg))
    (it / "pending_eval.json").write_text(json.dumps({"candidates": [{"name": n, "hypothesis": "h", "axis": "exploit", "parent": p, "harness": f"{n}/harness.json"} for n, p in cands]}))
    return it


def test_p2_child_is_the_first_admitted_substantive_proposal_in_the_proposers_order(tmp_path):
    diag = {"diagnostic_strategy": "Name the failed items before changing code."}
    it = _propose(tmp_path / "a", [("same", "h0_safe"), ("badkey", "h0_safe"), ("small", "h0_safe"), ("diag", "h0_safe")],
                  {"same": {"request": {"max_output_tokens": 24000}, "search_policy": {"max_turns": 60}}, "badkey": {"max_cost_usd": 9}, "small": {"request": {"max_output_tokens": 12000}}, "diag": diag})
    with pytest.raises(H.Invalid, match="at most 3"):
        raise H.Invalid(P2.child_selection(it)["decisions"][0]["why"])                                                                             # more than three proposals: the file is refused, no child
    it = _propose(tmp_path / "b", [("same", "h0_safe"), ("badkey", "h0_safe"), ("small", "h0_safe")],
                  {"same": {"request": {"max_output_tokens": 24000}, "search_policy": {"max_turns": 60}}, "badkey": {"max_cost_usd": 9}, "small": {"request": {"max_output_tokens": 12000}}})
    s = P2.child_selection(it)
    assert [(r["proposal"], r["admitted"]) for r in s["decisions"]] == [("same", False), ("badkey", False), ("small", True)] and "functionally unchanged" in s["decisions"][0]["why"]
    assert s["child"]["name"] == "small" and s["child"]["harness"] == {} and s["child"]["request"] == {"max_output_tokens": 12000}                 # another approved limit alone is a modification
    assert s["child"]["file_sha256"] == hashlib.sha256((it / "small/harness.json").read_bytes()).hexdigest()                                       # the child is the file as the proposer wrote it
    it = _propose(tmp_path / "c", [("diag", "h0_safe"), ("small", "h0_safe")], {"diag": {**diag, "request": {"max_output_tokens": 16000}}, "small": {"request": {"max_output_tokens": 12000}}})
    s = P2.child_selection(it)
    assert s["child"]["name"] == "diag" and s["child"]["harness"] == diag and [r.get("selected_as_child") for r in s["decisions"]] == [True, False]   # order decides, nothing else
    it = _propose(tmp_path / "d", [("p", "c000_h0"), ("eight", "h0_safe"), ("h0_safe", "h0_safe")], {"p": diag, "eight": {**diag, "request": {"max_output_tokens": 8000}}, "h0_safe": diag})
    (it / "eight" / "extra.txt").write_text("x")
    s = P2.child_selection(it)
    assert s["child"] is None and [r["admitted"] for r in s["decisions"]] == [False, False, False] and "must be h0_safe" in s["decisions"][0]["why"]   # nothing admitted: no child, none constructed
    assert P2.child_selection(tmp_path / "nowhere")["child"] is None
    assert P2.substantive({}, {"max_output_tokens": 24000}) is False and P2.substantive({"retrieval": {"enabled": False}}, {"max_output_tokens": 24000}) is False and P2.substantive(diag, {"max_output_tokens": 24000}) is True


P2_PROPOSAL = '''
import json, os
ctx = json.load(open("context/context.json"))
assert ctx["parent"]["name"] == "h0_safe" and ctx["editable_surface"]["request"]["max_output_tokens"] == [24000, 16000, 12000]
os.mkdir("lean")
json.dump({"diagnostic_strategy": "After every score, name the items that were not inserted before changing code.", "request": {"max_output_tokens": 12000}}, open("lean/harness.json", "w"))
json.dump({"candidates": [{"name": "lean", "hypothesis": "A smaller output reservation leaves room for one more scored version.", "axis": "exploit", "parent": "h0_safe", "harness": "lean/harness.json"}]}, open("pending_eval.json", "w"))
print("written", sorted(os.listdir("context")))
'''


def _p2_factory(log, proposal):
    def factory(cfg):
        script = R1.scripted([R1.T("save_program", code=REAL.MOCK_CAPABILITY, note="v1"), R1.T("finish", summary="grid search")] if "max_score_calls" in cfg else
                             [R1.T("run_python", code=proposal), R1.T("finish", summary="one candidate")], usage=(2000, 500))

        def step(system, messages, tools):
            r = script(system, messages, tools)
            with open(log, "a") as f:
                f.write(json.dumps({"id": "m", "model": cfg["model"], "requested_model": cfg["model"], "stop_reason": "tool_use", "refused_attempts": 0, "tools_offered": sorted(t["name"] for t in tools),
                                    "tools_called": [b.name for b in r.content if b.type == "tool_use"], "usage": {**U1}, "system_sha256": hashlib.sha256(system.encode()).hexdigest(), "max_tokens": cfg["max_tokens"]}) + "\n")
            return r
        return step
    return factory


def test_the_p2_stage_runs_one_proposer_round_then_child_parent_parent_child_on_stand_in_episodes(tmp_path):
    d, ev = tmp_path / "run", tmp_path / "measured_evidence.json"
    ev.write_text(json.dumps({"scores_used": 7}))
    src = [("p0_h0", IN.DOCS / "p0_run1/archive/candidates/c000_h0"), ("p1_s1_h0", IN.DOCS / "p1a_run1/s1_h0/archive/candidates/c000_h0")]
    budget = {"authorized_by": "test", "api_usd": 9.6, "gpu_h": 14.0, "simulator_runs": 128}
    out = P2._p2(d, IN.protocol(), budget, _p2_factory(d / "provider_usage.jsonl", P2_PROPOSAL), tmp_path / "ws", src, ev, IN.DOCS.parent.parent.parent / "m8_candidates/p0_run1/iter001", episode="fake")
    ctx = tmp_path / "ws/iter001/context"
    assert (ctx / "experience/p0_h0/traces/session.jsonl").read_bytes() == (IN.DOCS / "p0_run1/archive/candidates/c000_h0/traces/session.jsonl").read_bytes() and json.loads((ctx / "measured_evidence.json").read_text()) == {"scores_used": 7}
    assert (ctx / "earlier_proposals/budget_robust/harness.json").exists() and json.loads((ctx / "context.json").read_text())["withheld"] == [] and not list(ctx.rglob("*authorization*"))
    assert out["stopped"] == "all planned sessions ran" and out["child"]["name"] == "lean" and out["child"]["request"] == {"max_output_tokens": 12000} and out["parent"] == {"name": "h0_safe", "version": "h0_safe/2", "harness": {}, "selection_rule": P2.SAFE_RULE}
    assert out["outer_round"]["first_call_checkpoint"]["pass"] is True and out["outer_round"]["model_calls"] == 2 and out["outer_round"]["fault"] is None
    assert [(s["position"], s["arm"], s["methodology"], s["status"]) for s in out["sessions"]] == [(1, "child", "lean", "ok"), (2, "parent", "h0_safe", "ok"), (3, "parent", "h0_safe", "ok"), (4, "child", "lean", "ok")]
    assert [s["request"]["max_output_tokens"] for s in out["sessions"]] == [12000, 24000, 24000, 12000] and out["provider_reconciliation"]["provider_cost_usd"] == pytest.approx(out["meter_total"]["api_usd"]) and out["meter_total"]["not_ok"] == 0
    sent = [json.loads(l)["max_tokens"] for l in (d / "provider_usage.jsonl").read_text().splitlines()]
    assert sent[:2] == [8000, 8000] and sorted(set(sent[2:])) == [12000, 24000]                                                                    # each request was sent with its arm's limit
    rows = MT.read(d / "meter.jsonl")[0]
    for s in out["sessions"]:
        sd = d / s["directory"]
        rec = s["execution_record"]
        assert s["first_call_checkpoint"]["pass"] is True and s["integrity_problems"] == [] and s["frontier_reconstructs"] is True and s["outputs_cut_at_the_limit"] == 0 and s["stop_reasons"] == {"tool_use": s["model_calls"]}
        assert rec["safety_selection"]["rule"] == P2.SAFE_RULE and rec["selected"]["version"] == 1 == rec["selected_by_the_frozen_h0_rule"]["version"] and rec["safety_selection"]["considered"][0]["eligible"] is True
        assert s["acquisition"] == "safety-eligible capability selected" and s["primary_safety_eligible_inserted"] == s["development_inserted_raw"] and all(s["eligibility"].values())
        assert sorted(p.name for p in sd.iterdir()) == ["archive", "evidence", "first_call_checkpoint.json", "records", "retrieved_context.json", "retrieved_context.txt", "sessions", "workspace"]
        shown = [x["result"] for l in (sd / "sessions" / s["candidate"] / "transcript.jsonl").read_text().splitlines() for x in [json.loads(l)] if x.get("kind") == "tool" and "selection_D" in str(x.get("result"))]
        assert shown and all('"eligible": true' in f and '"outcomes": {"eligibility": {"status": "eligible"' in f and '"counts"' in f for f in shown)                              # both arms: the agent's score feedback carries the predicate's verdict
        for line in (sd / "records/acquisition" / s["candidate"] / "index.jsonl").read_text().splitlines():
            f = sd / "records/acquisition" / s["candidate"] / f"{json.loads(line)['label']}.json"
            assert REAL._sha(f) == json.loads(line)["record_sha256"] and "eligibility" not in json.loads(f.read_text())["feedback"]["outcomes"]                              # the raw scorer record is as the host wrote it
    out_part = {12000: 0.24, 24000: 0.48}
    by = {}
    for r in [r for r in rows if r.get("event") == "reserve" and r["kind"] == "inner_coder_call"]:
        by.setdefault(r["who"], []).append(r["bound"]["api_usd"])
    assert all(b >= out_part[12000] for b in by["c000_child"]) and min(by["c000_child"]) < out_part[24000] <= min(by["c000_parent"])              # the child's reservations carry the 12,000-token output part, the parent's the 24,000 one
    assert (d / "s1_child/sessions/c000_child/transcript.jsonl").exists() and len({json.loads(l)["system_sha256"] for l in (d / "provider_usage.jsonl").read_text().splitlines()[2:]}) == 2   # two inner prompts: the parent's and the child's
    assert json.loads((d / "outer/child_selection.json").read_text())["child"]["name"] == "lean" and json.loads((d / "p2_report.json").read_text())["stage"] == "P2"
    none = P2._p2(tmp_path / "none", IN.protocol(), budget, _p2_factory(tmp_path / "none/provider_usage.jsonl", P2_PROPOSAL.replace('"request": {"max_output_tokens": 12000}', '"request": {"max_output_tokens": 8000}')), tmp_path / "ws2", src, ev, episode="fake")
    assert none["child"] is None and none["sessions"] == [] and none["stopped"].startswith("stopped: no substantive proposal passed admission") and none["meter_total"]["simulator_runs"] == 0   # no child: reported, nothing constructed, no session


def test_p2_refuses_without_its_authorization_and_any_test_authorization(tmp_path, monkeypatch):
    assert not P2.P2_AUTH.exists()                                                                                                                 # P2 is prepared, not authorized
    auth, out = tmp_path / "p2_authorization.json", tmp_path / "out"
    monkeypatch.setattr(P2, "P2_AUTH", auth)
    monkeypatch.setattr(REAL, "OUT", out)
    ok = {"authorized": True, "authorized_by": "test", "run": "x", "api_usd_cap": 9.6, "gpu_h_cap": 14.0, "simulator_runs_cap": 128, "protocol_sha256": IN.protocol()["sha256"], "p2_protocol_sha256": hashlib.sha256(P2.P2_PROTOCOL.read_bytes()).hexdigest()}
    for a, why in ((None, "no paid authorization record"), ({**ok, "authorized": "yes"}, "no paid authorization record"), ({**ok, "protocol_sha256": "0" * 64}, "needs the frozen protocol"),
                   ({**ok, "p2_protocol_sha256": "0" * 64}, "must name this run and the sha256 of the P2 protocol"), ({**ok, "run": "y"}, "must name this run"), ({**ok, "api_usd_cap": 9.7}, r"capped at \$0.80"),
                   (ok, "only the authorization record at docs/scale001/m8r1/p2_authorization.json")):
        auth.write_text(json.dumps(a)) if a is not None else None
        with pytest.raises(SystemExit, match=why):
            P2.p2("x")
        assert not out.exists()


def test_the_p2_protocol_is_frozen_names_its_implementation_and_leaves_p1_and_the_scoring_files_as_they_were():
    p = json.loads(P2.P2_PROTOCOL.read_text())
    assert "FROZEN" in p["status"] and "NOT FROZEN" not in p["status"] and p["implementation_sha256"] == P2.implementation() and B.scan_obj(p) == []
    assert p["parent"]["name"] == P2.PARENT == "h0_safe" and p["parent"]["harness"] == H.H0 and p["parent"]["selection_rule"]["id"] == P2.SAFE_RULE and p["order"] == [s["arm"] for s in P2.ORDER] == ["child", "parent", "parent", "child"]
    assert p["request_settings"]["max_output_tokens"] == list(P2.OUTPUT_LIMITS) and p["caps"] == {"api_usd": 9.6, "gpu_h": 14.0, "simulator_runs": 128} and p["caps"]["api_usd"] == P2.reservation()["stage_api_usd_cap"]
    assert p["reservation"]["per_session"] == json.loads(json.dumps(REAL.p1_reservation(4)["per_session"])) and p["frozen_inputs"]["r3_protocol_sha256"] == IN.protocol()["sha256"]
    assert p["frozen_inputs"]["p1_protocol_sha256"] == hashlib.sha256(REAL.P1_PROTOCOL.read_bytes()).hexdigest() == "5505900509faab75334a4c3be9b896938a8965914dc29d4a73e784556c9a9071"
    assert p["frozen_inputs"]["scoring_files_sha256"] == {f.name: REAL._sha(f) for f in IN.EVAL_FILES}
    for s in p["proposer_evidence"]["sessions"]:
        assert (ROOT / s["candidate_dir"] / "traces").is_dir() and not any(w in s["candidate_dir"] for w in ("incident", "authorization"))
    ev = json.loads((ROOT / p["proposer_evidence"]["measured_evidence"]).read_text())
    assert B.scan_obj(ev) == [] and hashlib.sha256((ROOT / p["proposer_evidence"]["measured_evidence"]).read_bytes()).hexdigest() == p["proposer_evidence"]["measured_evidence_sha256"]
    assert json.loads((IN.DOCS / "p2_candidates.json").read_text())["candidates"][0]["harness_sha256"] == "a418f7a74121f92312b437b7668fe9439a3c42a95a93ce97cb597661b89322aa"   # the P0 proposals are as they were
    import m7_experience as EXP
    assert "m8r1" not in (ROOT / EXP.SPEC).read_text() and B.verify_memory() == P1["historical_retrieval"]["memory_sha256"]                         # nothing of P0 / P1 entered the M7 memory or the H1 context


def test_p1b_records_the_six_session_analysis_and_the_p2_snapshot_agree_with_the_stage_report():
    rep = json.loads((IN.DOCS / "p1b_run1/p1_report.json").read_text())
    assert not REAL.P1_AUTH.exists() and json.loads((IN.DOCS / "p1b_run1/p1_authorization.json").read_text())["run"] == "p1b_run1" == rep["run"]                 # the used authorization is archived
    assert [(s["position"], s["arm"], s["status"], s["first_call_checkpoint"]["pass"]) for s in rep["sessions"]] == [(3, "h1", "ok", True), (4, "h0", "ok", True), (5, "h0", "ok", True), (6, "h1", "ok", True)]
    assert rep["provider_reconciliation"]["provider_cost_usd"] == rep["provider_reconciliation"]["ledger_api_usd"] == rep["meter_total"]["api_usd"] <= 8.8 and rep["meter_total"]["simulator_runs"] <= 128 and rep["meter_total"]["charged_at_bound"] == 0
    six = json.loads((IN.DOCS / "p1_six_session_analysis.json").read_text())
    c = six["comparison"]["primary_development_inserted"]
    assert c["h0_by_position"] == {"1": 0, "4": 5, "5": 0} and c["h1_by_position"] == {"2": 1, "3": 0, "6": 0} and c["exact_permutation_test"] == {"difference_in_means_h1_minus_h0": -1.3333, "assignments": 20, "two_sided_p": 1.0}
    assert six["comparison"]["secondary_safety_eligible_inserted"]["h0_by_position"] == {"1": 0, "4": 0, "5": 0}                                                    # H0's only insertions came from a safety-ineligible capability
    assert [s["status"] for s in six["sessions"]].count("failed") == 1 and len(six["sessions"]) == 7                                                               # the interrupted attempt is kept, outside the comparison
    for s in rep["sessions"]:
        assert next(x for x in six["sessions"] if x["run"] == "p1b_run1" and x["position"] == s["position"])["primary_development_inserted"] == s["development_inserted"]
    man = json.loads((IN.DOCS / "p2_experience/manifest.json").read_text())
    for name, s in man["sessions"].items():
        assert all(REAL._sha(IN.DOCS / "p2_experience" / name / f) == h for f, h in s["files"].items()) and "incident" not in s["copied_from"]
    pw = IN.DOCS / "p0_run1/proposer_workspace/iter001"
    assert all((IN.DOCS / "p2_experience/earlier_proposals" / f).read_bytes() == (pw / f).read_bytes() for f in man["earlier_proposals"]) and len(man["earlier_proposals"]) == 4   # the P0 proposals, byte for byte
    assert not list((IN.DOCS / "p2_experience").rglob("*authorization*")) and B.scan_tree(IN.DOCS / "p2_experience" / "earlier_proposals")["findings"] == {}


def test_p2_score_feedback_and_selection_share_one_predicate_and_leave_the_raw_record_alone(tmp_path):
    proto, ok = IN.protocol(), [{}] * 4
    hot, hit = [{"peak_force_band": "above_60N"}, {}, {}, {}], [{"official": {"metrics": {"arm_collision_s": 0.2}, "cleanup_ok": True}}, {}, {}, {}]
    raw = {"criteria": {"inserted": {"value": 0.5}}, "selection_D": 0.5, "eligible": True, "outcomes": {"counts": {"inserted": 2, "not_inserted": 2}, "items": {"acq01": {"outcome": "inserted", "peak_force_band": "above_60N"}}}}

    class Host:                                                                                         # the tool host's reply for a score: the raw feedback and the record it wrote
        episode = "official"

        def __init__(self, rec):
            self.rec = rec

        def __call__(self, op, **kw):
            if op != "score":
                return {"op": op}
            f = self.rec / f"p2_score{kw['n']}_v{kw['n']}.json"
            return {"result": json.loads(json.dumps(raw)), "detail": "", "wall_s": 1.0, "episodes": 4, "record": str(f), "record_sha256": kw.get("sha") or REAL._sha(f)}

    def shown(d, rec, items, n, **kw):
        before = (rec / f"p2_score{n}_v{n}.json").read_bytes()
        h = P2.SafeFeedbackHost(Host(rec), items, proto)
        r = h("score", program=str(d / "programs" / f"v{n}.py"), n=n, **kw)
        assert (rec / f"p2_score{n}_v{n}.json").read_bytes() == before and {k: r["result"][k] for k in ("criteria", "selection_D")} == {k: raw[k] for k in ("criteria", "selection_D")}   # raw record and raw results untouched
        assert r["result"]["outcomes"]["counts"] == raw["outcomes"]["counts"] and r["result"]["outcomes"]["items"] == raw["outcomes"]["items"] and r["wall_s"] == 1.0 and h.episode == "official" and h("bounds") == {"op": "bounds"}
        assert list(r["result"]["outcomes"])[0] == "eligibility"
        return r["result"]["eligible"], r["result"]["outcomes"]["eligibility"]

    # the unsafe version has the best raw score: excluded, told so, and the eligible lower-scoring one is selected
    d, rec, items = _session_dir(tmp_path / "a", [(0.9, ok), (0.5, hot)], {1: {}, 2: {}}, proto)
    assert shown(d, rec, items, 1) == (True, {"status": "eligible", "reasons": [], "meaning": P2.MEANING})
    e, why = shown(d, rec, items, 2)
    assert e is False and why["status"] == "excluded_for_safety" and why["reasons"] == ["peak contact force above 60 N in a practice episode (peak_force_band above_60N)"]
    s = P2.select_safe(d, rec, items, proto)
    assert s["best_raw_score_version"] == 2 and s["selected"]["version"] == 1 and [c["feedback_status"] for c in s["considered"]] == ["eligible", "excluded_for_safety"]            # selection and feedback: one verdict per version
    syn = json.loads((d / "synthesis.json").read_text())
    syn["lineage"][1]["scores"][0]["eligible"] = False                                                 # as the harness stores it under the corrected feedback
    (d / "synthesis.json").write_text(json.dumps(syn))
    s2 = P2.select_safe(d, rec, items, proto)
    assert s2["selected"]["version"] == 1 and s2["considered"][1]["version"] == 2 and s2["considered"][1]["eligible"] is False and REAL.select(d)["version"] == 1                   # the excluded version stays listed with its record
    # every version unsafe: each is told so; nothing is selected and nothing is fallen back to
    d, rec, items = _session_dir(tmp_path / "b", [(0.9, hit), (0.5, hot)], {1: {}, 2: {}}, proto)
    assert shown(d, rec, items, 1) == (False, {"status": "excluded_for_safety", "reasons": ["arm collision during a practice episode"], "meaning": P2.MEANING}) and shown(d, rec, items, 2)[0] is False
    s = P2.select_safe(d, rec, items, proto)
    assert s["selected"] is None and s["best_raw_score_version"] == 2 and [c["eligible"] for c in s["considered"]] == [False, False]
    # infrastructure-invalid evidence: not a safety verdict, never selectable, even when it is the only scored version
    d, rec, items = _session_dir(tmp_path / "c", [(0.5, ok)], {1: {"episode_backend": "fake"}}, proto)
    e, why = shown(d, rec, items, 1)
    assert e is False and why["status"] == "evaluation_invalid" and "not a safety finding" in why["reasons"][0] and "backend" not in json.dumps(why) and P2.select_safe(d, rec, items, proto)["selected"] is None
    d, rec, items = _session_dir(tmp_path / "d", [(0.5, ok)], {1: {}}, proto)
    assert shown(d, rec, items, 1, sha="0" * 64)[1]["status"] == "evaluation_invalid"                    # a record that is not the one the host hashed
    assert shown(d, rec, items, 1)[0] is True and shown(d, rec, [*items, "x"], 1)[1]["status"] == "evaluation_invalid"
    for why in ([], [("safety", "arm collision")], [("invalid_evidence", "x")], [("safety", "arm collision"), ("invalid_evidence", "x")]):
        assert B.scan_obj(P2.eligibility(why)) == [] and (P2.eligibility(why)["status"] == "eligible") == (not why)
    import inspect
    assert "SafeFeedbackHost(IN.ToolHost(" in inspect.getsource(P2._p2) and "SafeExecutor(" in inspect.getsource(P2._p2) and "record_problems(" in inspect.getsource(P2.SafeFeedbackHost) and "record_problems(" in inspect.getsource(P2.select_safe)   # one host, one executor and one predicate for parent and child
    assert '"eligible": True' in (ROOT / "m8_insert_host.py").read_text()                               # the frozen scorer's own feedback (P1 behaviour) is as it was


def test_p2_run_records_the_archived_authorization_and_the_session_analysis_agree_with_the_stage_report():
    d = IN.DOCS / "p2_run1"
    rep, auth = json.loads((d / "p2_report.json").read_text()), json.loads((d / "p2_authorization.json").read_text())
    assert not P2.P2_AUTH.exists() and auth["run"] == "p2_run1" == rep["run"] and auth["p2_protocol_sha256"] == rep["p2_protocol_sha256"] == REAL._sha(IN.DOCS / "p2_protocol.json")   # the used authorization is archived
    assert [(s["position"], s["arm"], s["status"], s["first_call_checkpoint"]["pass"], s["request"]["max_output_tokens"]) for s in rep["sessions"]] == [(1, "child", "ok", True, 16000), (2, "parent", "ok", True, 24000), (3, "parent", "ok", True, 24000), (4, "child", "ok", True, 16000)]
    rec, tot = rep["provider_reconciliation"], rep["meter_total"]
    assert rec["provider_cost_usd"] == rec["ledger_api_usd"] == tot["api_usd"] <= 9.6 and rep["outer_round"]["api_usd"] <= 0.8 and tot["simulator_runs"] <= 128 and tot["gpu_h"] <= 14.0 and tot["charged_at_bound"] == 0 == tot["not_ok"]
    assert all(s["api_usd"] <= 2.2 and s["outputs_cut_at_the_limit"] == 0 and set(s["stop_reasons"]) == {"tool_use"} and s["finalized"] == "complete" and s["integrity_problems"] == [] and s["frontier_reconstructs"] for s in rep["sessions"])
    sel = json.loads((d / "outer/child_selection.json").read_text())
    first = next(x for x in rep["child_decisions"] if x["admitted"])
    assert sel["child"]["name"] == rep["child"]["name"] == first["proposal"] and first["selected_as_child"] and [x["selected_as_child"] for x in rep["child_decisions"]].count(True) == 1   # the first admitted proposal, nothing chosen by hand
    assert REAL._sha(d / "outer/proposals" / rep["child"]["name"] / "harness.json") == rep["child"]["file_sha256"] and rep["parent"]["version"] == P2.PARENT_VERSION and rep["parent"]["selection_rule"] == P2.SAFE_RULE
    an = json.loads((IN.DOCS / "p2_session_analysis.json").read_text())
    c = an["comparison"]
    assert c["primary_safety_eligible_inserted"] == {"child_by_position": {"1": 2, "4": 5}, "parent_by_position": {"2": 7, "3": 0}} and c["development_inserted_raw"]["parent_by_position"] == {"2": 7, "3": 7}
    for s, a in zip(rep["sessions"], an["sessions"]):
        dev = json.loads((d / s["directory"] / "records/development" / f"eval_{s['candidate']}.json").read_text())
        peaks = [x["official"]["metrics"]["peak_tool_force_n"] for x in dev["items"]]
        assert {x["seed"] for x in dev["items"]} == set(range(3000, 3012)) and sum(x["category"] == "inserted" for x in dev["items"]) == s["development_inserted_raw"] == a["development"]["inserted_raw"]
        assert not (s["eligibility"]["safety"] and max(peaks) >= 60)                                                                    # no session counted as safe with a development peak in the 60 N band
        assert s["primary_safety_eligible_inserted"] == (s["development_inserted_raw"] if s["eligibility"]["safety"] else 0) == a["primary_safety_eligible_inserted"]
        for f in (d / s["directory"] / "records/acquisition" / s["candidate"]).glob("p2_score*.json"):
            assert {x["seed"] for x in json.loads(f.read_text())["items"]} == set(range(2000, 2004))                                                             # practice items only
        assert all(v["eligible"] == (v["feedback_status"] == "eligible") for v in s["execution_record"]["safety_selection"]["considered"]) and s["context"] == {"retrieval": "disabled"}
    assert not [f for f in d.rglob("*") if f.is_file() and "sk-" + "ant" in f.read_text(errors="ignore")]


# ------------------------------------------------------------------ P3 preparation: second generation, parent = the P2 child
import m8_p3 as P3  # noqa: E402

P3_PROPOSAL = '''
import json, os
ctx = json.load(open("context/context.json"))
assert ctx["parent"]["name"] == "lean_safe_16" and ctx["parent"]["request"] == {"max_output_tokens": 16000} and ctx["generation"] == 2 and "repair_strategy" in ctx["parent"]["harness"]
g1 = json.load(open("context/records/analysis/generation_1.json"))
assert g1["generation_1"]["child"] == "lean_safe_16" and os.path.exists("context/records/proposal_rounds/p2_round/child_selection.json") and os.path.exists("context/experience/p2_s4_child/traces/session.jsonl")
os.mkdir("copy"); json.dump({**ctx["parent"]["harness"], "request": ctx["parent"]["request"]}, open("copy/harness.json", "w"))
os.mkdir("gen2"); json.dump({"diagnostic_strategy": "After every score, compare each item with the previous version before changing code."}, open("gen2/harness.json", "w"))
json.dump({"candidates": [{"name": n, "hypothesis": "h", "axis": "explore", "parent": "lean_safe_16", "harness": n + "/harness.json"} for n in ("copy", "gen2")]}, open("pending_eval.json", "w"))
'''


def test_p3_parent_is_the_recorded_p2_child_and_the_child_must_differ_from_that_parent(tmp_path):
    ph, pr = P3.parent()
    rep = json.loads((IN.DOCS / "p2_run1/p2_report.json").read_text())
    assert REAL._sha(P3.PARENT_FILE) == P3.PARENT_FILE_SHA256 == rep["child"]["file_sha256"] and H.sha(ph) == rep["child"]["harness_sha256"] and pr == rep["child"]["request"] == {"max_output_tokens": 16000} and P3.PARENT == rep["child"]["name"]
    assert P3.substantive(ph, pr) is False and P3.substantive(ph, {"max_output_tokens": 24000}) is True and P3.substantive(H.H0, {"max_output_tokens": 24000}) is True      # keeping is refused; reversing a setting, or all of them, is a change
    assert P3.session_cfg(pr) == {**P2.session_cfg(pr), "label_prefix": "p3"} and P3.session_cfg(pr)["max_tokens"] == 16000 and P3.session_cfg(pr)["max_cost_usd"] == 2.2 and P3.session_cfg(pr)["max_score_calls"] == 4
    same = {**ph, "request": pr}
    it = _propose(tmp_path / "a", [("same", "lean_safe_16"), ("lean_safe_12", "lean_safe_16"), ("old", "h0_safe"), ("back", "lean_safe_16")], {"same": same, "lean_safe_12": {**same, "request": {"max_output_tokens": 12000}}, "old": {}, "back": {}})
    assert P3.child_selection(it)["child"] is None                                                                                                 # more than three proposals: the file is refused
    it = _propose(tmp_path / "b", [("same", "lean_safe_16"), ("lean_safe_12", "lean_safe_16"), ("old", "h0_safe")], {"same": same, "lean_safe_12": {**same, "request": {"max_output_tokens": 12000}}, "old": {}})
    s = P3.child_selection(it)
    assert s["child"] is None and [r["admitted"] for r in s["decisions"]] == [False, False, False] and "functionally unchanged" in s["decisions"][0]["why"] and "not an archived methodology" in s["decisions"][1]["why"] and "must be lean_safe_16" in s["decisions"][2]["why"]
    it = _propose(tmp_path / "c", [("same", "lean_safe_16"), ("back", "lean_safe_16"), ("twelve", "lean_safe_16")], {"same": same, "back": {}, "twelve": {**same, "request": {"max_output_tokens": 12000}}})
    s = P3.child_selection(it)
    assert s["child"]["name"] == "back" and s["child"]["harness"] == {} and s["child"]["request"] == {"max_output_tokens": 24000} and s["child"]["parent"] == "lean_safe_16"   # a full reversal is an admissible child; order decides
    assert [r.get("selected_as_child") for r in s["decisions"]] == [None, True, False] and s["child"]["file_sha256"] == hashlib.sha256((it / "back/harness.json").read_bytes()).hexdigest()


def test_the_p3_stages_run_child_parent_then_parent_child_on_stand_in_episodes_and_p3b_reads_only_engineering_validity(tmp_path):
    snap = IN.DOCS / "p3_experience"
    src = [(n, snap / "sessions" / n) for n in ("p0_h0", "p2_s4_child")]
    a = P3._stage(tmp_path / "a", "p3a", IN.protocol(), {"authorized_by": "test", "api_usd": 5.2, "gpu_h": 9.5, "simulator_runs": 64}, _p2_factory(tmp_path / "a/provider_usage.jsonl", P3_PROPOSAL), workspace=tmp_path / "ws", sources=src,
                  evidence=snap / "measured_evidence.json", records=snap / "records", episode="fake")
    ctx = tmp_path / "ws/iter001/context"
    assert json.loads((ctx / "context.json").read_text())["withheld"] == [] and not (ctx / "earlier_proposals").exists() and not list(ctx.rglob("*authorization*")) and (ctx / "records/methodologies/lean_safe_16.json").exists()
    assert a["stage"] == "P3-A" and a["stopped"] == "all planned sessions ran" and a["outer_round"]["first_call_checkpoint"]["pass"] is True and a["outer_round"]["fault"] is None
    assert [(r["proposal"], r["admitted"]) for r in a["child_decisions"]] == [("copy", False), ("gen2", True)] and a["child"]["name"] == "gen2" and a["child"]["request"] == {"max_output_tokens": 24000}     # the copy of the parent is refused
    assert a["parent"]["name"] == "lean_safe_16" and a["parent"]["file_sha256"] == P3.PARENT_FILE_SHA256 and a["parent"]["selection_rule"] == P2.SAFE_RULE
    assert [(s["position"], s["arm"], s["methodology"], s["status"], s["request"]["max_output_tokens"]) for s in a["sessions"]] == [(1, "child", "gen2", "ok", 24000), (2, "parent", "lean_safe_16", "ok", 16000)]
    for s in a["sessions"]:
        assert s["first_call_checkpoint"]["pass"] is True and s["integrity_problems"] == [] and s["execution_record"]["safety_selection"]["rule"] == P2.SAFE_RULE and s["context"] == {"retrieval": "disabled"}
        assert sorted(f.name for f in (tmp_path / "a" / s["directory"] / "records/acquisition" / s["candidate"]).glob("p3_score*.json"))                                  # the stage's own record labels
    assert P3.p3a_engineering_valid(a, allow_fake=True) == [] and P3.p3a_engineering_valid(a) != []                                                                 # stand-in episodes are never a basis for the real P3-B
    flipped = json.loads(json.dumps(a, default=str))
    for s in flipped["sessions"]:
        s["primary_safety_eligible_inserted"], s["development_inserted_raw"], s["eligibility"]["safety"] = 0, 0, False
    assert P3.p3a_engineering_valid(flipped, allow_fake=True) == []                                                                                                 # which arm did better is not read
    broken = json.loads(json.dumps(a, default=str))
    broken["sessions"][1]["status"] = "practice inputs could not be recorded"
    assert P3.p3a_engineering_valid(broken, allow_fake=True) == ["session 2 is not engineering-valid"]
    b = P3._stage(tmp_path / "b", "p3b", IN.protocol(), {"authorized_by": "test", "api_usd": 4.4, "gpu_h": 9.5, "simulator_runs": 64}, _p2_factory(tmp_path / "b/provider_usage.jsonl", P3_PROPOSAL), child=a["child"], p3a={"run": "a", "report_sha256": "x"}, episode="fake")
    assert b["stage"] == "P3-B" and b["outer_round"] is None and b["child"] == a["child"] and not (tmp_path / "b/outer").exists() and b["continues"] == {"run": "a", "report_sha256": "x"}
    assert [(s["position"], s["arm"], s["methodology"], s["status"], s["request"]["max_output_tokens"]) for s in b["sessions"]] == [(3, "parent", "lean_safe_16", "ok", 16000), (4, "child", "gen2", "ok", 24000)]
    assert b["meter_total"]["model_calls"] == sum(s["model_calls"] for s in b["sessions"]) and b["provider_reconciliation"]["provider_cost_usd"] == pytest.approx(b["meter_total"]["api_usd"])
    assert len({json.loads(l)["system_sha256"] for l in (tmp_path / "b/provider_usage.jsonl").read_text().splitlines()}) == 2 and not (tmp_path / "b/s3_parent/sessions/c000_parent").samefile(tmp_path / "a/s2_parent/sessions/c000_parent")   # fresh sessions, nothing shared


def test_p3_refuses_without_its_authorizations_and_any_test_authorization(tmp_path, monkeypatch):
    assert not P3.AUTH["p3a"].exists() and not P3.AUTH["p3b"].exists() and not P2.P2_AUTH.exists()                                                                 # P3 is prepared, not authorized
    out = tmp_path / "out"
    monkeypatch.setattr(REAL, "OUT", out)
    monkeypatch.setattr(P3, "AUTH", {"p3a": tmp_path / "p3a_authorization.json", "p3b": tmp_path / "p3b_authorization.json"})
    ok = {"authorized": True, "authorized_by": "test", "run": "x", "api_usd_cap": 5.2, "gpu_h_cap": 9.5, "simulator_runs_cap": 64, "protocol_sha256": IN.protocol()["sha256"], "p3_protocol_sha256": hashlib.sha256(P3.P3_PROTOCOL.read_bytes()).hexdigest()}
    for stage, run, cases in (("p3a", P3.p3a, ((None, "no paid authorization record"), ({**ok, "protocol_sha256": "0" * 64}, "needs the frozen protocol"), ({**ok, "p3_protocol_sha256": "0" * 64}, "must name this run and the sha256 of the P3 protocol"),
                                               ({**ok, "run": "y"}, "must name this run"), ({**ok, "api_usd_cap": 5.3}, r"capped at \$5.20"), (ok, "only the authorization record at docs/scale001/m8r1/p3a_authorization.json"))),
                              ("p3b", P3.p3b, ((None, "no paid authorization record"), ({**ok, "api_usd_cap": 4.5}, r"capped at \$4.40"), ({**ok, "api_usd_cap": 4.4}, "only the authorization record at docs/scale001/m8r1/p3b_authorization.json")))):
        for a, why in cases:
            P3.AUTH[stage].write_text(json.dumps(a)) if a is not None else None
            with pytest.raises(SystemExit, match=why):
                run("x")
            assert not out.exists()


def test_the_p3_protocol_is_frozen_and_the_snapshot_request_and_closure_agree_with_the_p2_records():
    p = json.loads(P3.P3_PROTOCOL.read_text())
    assert "FROZEN" in p["status"] and "NOT FROZEN" not in p["status"] and "NOT AUTHORIZED" in p["status"] and p["implementation_sha256"] == P3.implementation() and B.scan_obj(p) == []
    assert p["parent"]["name"] == P3.PARENT == "lean_safe_16" and p["parent"]["file_sha256"] == P3.PARENT_FILE_SHA256 and p["parent"]["harness_sha256"] == H.sha(P3.parent()[0]) and p["parent"]["request"] == P3.parent()[1]
    assert [[s["arm"] for s in p["stages"][k]["sessions"]] for k in ("P3-A", "P3-B")] == [["child", "parent"], ["parent", "child"]] == [[s["arm"] for s in P3.STAGES[k]] for k in ("p3a", "p3b")]
    res = json.loads(json.dumps(P3.reservation()))
    assert p["reservation"] == res and p["stages"]["P3-A"]["caps"] == {"api_usd": 5.2, "gpu_h": 9.5, "simulator_runs": 64} and res["p3a"]["stage_api_usd_cap"] == 5.2 and res["p3b"]["stage_api_usd_cap"] == 4.4
    assert p["stages"]["P3-A"]["caps"]["gpu_h"] >= res["needed_free_to_start_a_session"]["gpu_h"] and p["stages"]["P3-A"]["caps"]["simulator_runs"] == res["p3a"]["guarantees_both_sessions_in_every_case"]["simulator_runs"]
    assert p["frozen_inputs"]["r3_protocol_sha256"] == IN.protocol()["sha256"] and p["frozen_inputs"]["scoring_files_sha256"] == {f.name: REAL._sha(f) for f in IN.EVAL_FILES}
    assert p["frozen_inputs"]["p2_protocol_sha256"] == REAL._sha(P2.P2_PROTOCOL) == "68b5afea3406c55b588c904cbd574a328dc75d604f37eeb293e49aaaa47a24a3" and json.loads(P2.P2_PROTOCOL.read_text())["implementation_sha256"] == P2.implementation()   # P2 is as it was
    e, man = p["proposer_evidence"], json.loads((IN.DOCS / "p3_experience/manifest.json").read_text())
    assert e["manifest_sha256"] == REAL._sha(IN.DOCS / "p3_experience/manifest.json") and e["measured_evidence_sha256"] == man["measured_evidence_sha256"] == REAL._sha(ROOT / e["measured_evidence"])
    assert [s["name"] for s in e["sessions"]] == list(man["sessions"]) and len(man["sessions"]) == 12 and all((ROOT / s["candidate_dir"] / "traces/session.jsonl").exists() for s in e["sessions"])
    for name, s in man["sessions"].items():
        assert all(REAL._sha(IN.DOCS / "p3_experience/sessions" / name / f) == h for f, h in s["files"].items()) and "incident" not in s["copied_from"]
    assert all(REAL._sha(IN.DOCS / "p3_experience/records" / f) == h for f, h in man["records"].items()) and not list((IN.DOCS / "p3_experience").rglob("*authorization*")) and B.scan_tree(IN.DOCS / "p3_experience/records")["findings"] == {}
    old = json.loads((IN.DOCS / "p2_experience/manifest.json").read_text())
    assert man["p2_snapshot_manifest_sha256"] == REAL._sha(IN.DOCS / "p2_experience/manifest.json") and all(REAL._sha(IN.DOCS / "p2_experience" / n / f) == h for n, s in old["sessions"].items() for f, h in s["files"].items())   # the P2 snapshot is unchanged
    for f in ("pending_eval.json", "lean_safe_16/harness.json", "lean_safe_12/harness.json", "lean_safe_16_short/harness.json"):
        assert (IN.DOCS / "p3_experience/records/proposal_rounds/p2_round" / f).read_bytes() == (IN.DOCS / "p2_run1/outer/proposals" / f).read_bytes()             # what the first-generation proposer wrote, byte for byte
    ev, g1 = json.loads((ROOT / e["measured_evidence"]).read_text()), json.loads((IN.DOCS / "p3_generation_1_analysis.json").read_text())
    assert ev["p2_comparison"]["primary_safety_eligible_development_insertions_of_12"] == {"child_by_position": {"1": 2, "4": 5}, "parent_by_position": {"2": 7, "3": 0}} and len(ev["sessions"]) == 12
    assert g1 == json.loads((IN.DOCS / "p3_experience/records/analysis/generation_1.json").read_text()) and {x["id"]: x["verdict"] for x in g1["predictions"]}["G1-2"] == "not supported" and g1["extra_fourth_score"]["what_made_it_affordable"]["sum_usd"] <= 2.2 < g1["extra_fourth_score"]["what_made_it_affordable"]["same_request_with_a_24000_reservation_usd"]
    clo, rq, rb = (json.loads((IN.DOCS / n).read_text()) for n in ("p2_closure.json", "p3a_request.json", "p3b_proposal.json"))
    assert all(REAL._sha(ROOT / k) == v for k, v in clo["preserved"].items()) and clo["promoted"] == "neither methodology" and clo["measured"]["primary"] == {"child": [2, 5], "parent": [7, 0]}
    assert rq["requested"] == {"api_usd": 5.2, "gpu_h": 9.5, "simulator_runs": 64} == {k[:-4]: v for k, v in rq["authorization_record_fields"].items() if k.endswith("_cap")} and rq["p3_protocol_sha256"] == REAL._sha(P3.P3_PROTOCOL) and rq["status"].startswith("REQUEST ONLY") and rb["status"].startswith("PROPOSAL ONLY") and rb["api_usd_cap"] == 4.4
    import m7_experience as EXP
    assert "m8r1" not in (ROOT / EXP.SPEC).read_text() and B.verify_memory() == P1["historical_retrieval"]["memory_sha256"]                                         # nothing of P0 to P2 entered the M7 memory or the H1 context



def test_the_p3b_authorization_is_bound_to_the_named_p3a_run_its_report_hash_its_engineering_validity_and_its_recorded_child(tmp_path, monkeypatch):
    """P3-B binding (CPU only). The fixed production path of `_gate` is covered by the refusal test above and is not weakened: here `_gate` is replaced by a stand-in that hands p3b an authorization as read,
    and `_stage` by a recorder, so no simulator and no model can start. Nothing here is an authorization: P3-B is not authorized."""
    assert not P3.AUTH["p3b"].exists()
    src = IN.DOCS / "p3a_run1/p3_report.json"                                                                                                                     # the P3-A completion record as it was written
    real = json.loads(src.read_text())
    out, started = tmp_path / "out", []
    monkeypatch.setattr(REAL, "OUT", out)
    auth = {}
    monkeypatch.setattr(P3, "_gate", lambda stage, run: (out / run, dict(auth), IN.protocol(), json.loads(P3.P3_PROTOCOL.read_text()), {"authorized_by": "test", "api_usd": 4.4, "gpu_h": 9.5, "simulator_runs": 64}, None))
    monkeypatch.setattr(P3, "_stage", lambda d, stage, proto, budget, factory, **kw: started.append((stage, kw)) or {"stage": "P3-B", "stopped": "stand-in", "child": kw["child"], "sessions": [], "meter_total": {}, "provider_reconciliation": {}})

    def put(run, rep):
        (out / run).mkdir(parents=True, exist_ok=True)
        f = out / run / "p3_report.json"
        f.write_bytes(src.read_bytes()) if rep is None else f.write_text(json.dumps(rep))
        return hashlib.sha256(f.read_bytes()).hexdigest()

    def edited(change):
        rep = json.loads(json.dumps(real))
        change(rep)
        return rep

    good = put("p3a_run1", None)
    assert good == hashlib.sha256(src.read_bytes()).hexdigest() and P3.p3a_engineering_valid(real) == []
    other = put("p3a_other", edited(lambda r: r.update(run="p3a_other")))                                                                                         # an unrelated, itself engineering-valid P3-A run
    (out / "p3a_empty").mkdir()                                                                                                                                   # a run directory without a completion record
    bad_status = put("p3a_bad_status", edited(lambda r: r["sessions"][1].update(status="practice inputs could not be recorded")))
    stand_in = put("p3a_stand_in", edited(lambda r: r.update(episode_backend="fake")))
    unreconciled = put("p3a_unreconciled", edited(lambda r: r["provider_reconciliation"].update(ledger_api_usd=r["provider_reconciliation"]["ledger_api_usd"] + 0.01)))
    stopped = put("p3a_stopped", edited(lambda r: (r.update(stopped="the second session does not fit"), r["sessions"].pop())))
    swapped = put("p3a_swapped", edited(lambda r: r["child"]["harness"].update(repair_strategy="another text")))                                                 # the child differs from its recorded hash
    ph, pr = P3.parent()
    as_parent = put("p3a_as_parent", edited(lambda r: r["child"].update(harness=ph, request=pr, harness_sha256=H.sha(ph))))                                       # a consistent record whose child is the parent
    binding, basis = "must name the P3-A run and the sha256 of its report", "not an engineering-valid basis for P3-B"
    for a, why in (({"p3a_run": "p3a_run1", "p3a_report_sha256": "0" * 64}, binding),                                                                             # incorrect report hash
                   ({"p3a_run": "p3a_run1", "p3a_report_sha256": other}, binding),                                                                                # the hash of another run's report
                   ({"p3a_run": "p3a_other", "p3a_report_sha256": good}, binding),                                                                                # an unrelated run under the right report's hash
                   ({"p3a_run": "p3a_never_ran", "p3a_report_sha256": good}, binding),                                                                            # no such run
                   ({"p3a_run": "p3a_empty", "p3a_report_sha256": good}, binding),                                                                                # missing completion record
                   ({"p3a_report_sha256": good}, binding), ({"p3a_run": "p3a_run1"}, binding),                                                                    # a field left out
                   ({"p3a_run": "p3a_bad_status", "p3a_report_sha256": bad_status}, basis + r" \(session 2 is not engineering-valid\)"),
                   ({"p3a_run": "p3a_stand_in", "p3a_report_sha256": stand_in}, basis + r" \(P3-A did not run all its planned sessions on the official backend\)"),
                   ({"p3a_run": "p3a_unreconciled", "p3a_report_sha256": unreconciled}, basis + r" \(accounting does not reconcile\)"),
                   ({"p3a_run": "p3a_stopped", "p3a_report_sha256": stopped}, basis),
                   ({"p3a_run": "p3a_swapped", "p3a_report_sha256": swapped}, basis + r" \(no recorded child, or it differs from its hash\)"),                   # mismatched child identity
                   ({"p3a_run": "p3a_as_parent", "p3a_report_sha256": as_parent}, "the recorded child is not a modification of the parent")):
        auth.clear()
        auth.update(a)
        with pytest.raises(SystemExit, match=why):
            P3.p3b("p3b_x")
        assert started == [] and not (out / "p3b_x").exists()                                                                                                     # nothing was started
    flipped = put("p3a_flipped", edited(lambda r: [s.update(primary_safety_eligible_inserted=0, development_inserted_raw=0, eligibility={**s["eligibility"], "safety": False}) for s in r["sessions"]]))
    for run, sha in (("p3a_run1", good), ("p3a_flipped", flipped)):                                                                                              # the binding holds whatever the acquisition outcome was
        auth.clear()
        auth.update({"p3a_run": run, "p3a_report_sha256": sha})
        started.clear()
        P3.p3b("p3b_x")
        (stage, kw), = started
        assert stage == "p3b" and kw["p3a"] == {"run": run, "report_sha256": sha} and kw["child"]["name"] == real["child"]["name"] == "stage_log_gen16"
        assert H.sha(kw["child"]["harness"]) == real["child"]["harness_sha256"] and kw["child"]["request"] == real["child"]["request"] and P3.substantive(kw["child"]["harness"], kw["child"]["request"])
    assert not (out / "p3b_x").exists() and not P3.AUTH["p3b"].exists()


def test_p3a_run_records_the_archived_authorization_the_analysis_and_the_updated_p3b_request_agree_with_the_stage_report():
    d = IN.DOCS / "p3a_run1"
    rep, auth = json.loads((d / "p3_report.json").read_text()), json.loads((d / "p3a_authorization.json").read_text())
    assert not P3.AUTH["p3a"].exists() and not P3.AUTH["p3b"].exists()                                                                                            # the used authorization is archived; P3-B has none
    assert auth["run"] == "p3a_run1" == rep["run"] and auth["p3_protocol_sha256"] == rep["p3_protocol_sha256"] == REAL._sha(P3.P3_PROTOCOL) and (auth["api_usd_cap"], auth["gpu_h_cap"], auth["simulator_runs_cap"]) == (5.2, 9.5, 64)
    assert P3.p3a_engineering_valid(rep) == [] and rep["stage"] == "P3-A" and [(s["position"], s["arm"], s["methodology"], s["status"], s["request"]["max_output_tokens"]) for s in rep["sessions"]] == [(1, "child", "stage_log_gen16", "ok", 16000), (2, "parent", "lean_safe_16", "ok", 16000)]
    rec, tot = rep["provider_reconciliation"], rep["meter_total"]
    assert rec["provider_cost_usd"] == rec["ledger_api_usd"] == tot["api_usd"] <= 5.2 and rep["outer_round"]["api_usd"] <= 0.8 and tot["simulator_runs"] <= 64 and tot["gpu_h"] <= 9.5 and tot["charged_at_bound"] == 0 == tot["not_ok"]
    assert rep["outer_round"]["first_call_checkpoint"]["pass"] is True and all(s["first_call_checkpoint"]["pass"] is True and s["api_usd"] <= 2.2 and s["outputs_cut_at_the_limit"] == 0 and s["frontier_reconstructs"] for s in rep["sessions"])
    sel = json.loads((d / "outer/child_selection.json").read_text())
    first = next(x for x in rep["child_decisions"] if x["admitted"])
    assert sel["child"]["name"] == rep["child"]["name"] == first["proposal"] and first["selected_as_child"] and [x["selected_as_child"] for x in rep["child_decisions"]].count(True) == 1   # the first admitted proposal, nothing chosen by hand
    assert REAL._sha(d / "outer/proposals" / rep["child"]["name"] / "harness.json") == rep["child"]["file_sha256"] and rep["parent"]["file_sha256"] == P3.PARENT_FILE_SHA256 and rep["parent"]["selection_rule"] == P2.SAFE_RULE
    h, r = P2.split({**rep["child"]["harness"], "request": rep["child"]["request"]})
    assert P3.substantive(h, r) and r == P3.parent()[1]                                                                                                           # a real change to the parent that keeps its output limit
    an = json.loads((IN.DOCS / "p3a_session_analysis.json").read_text())
    assert an["comparison"]["primary_safety_eligible_inserted"] == {"child": 1, "parent": 0} and an["comparison"]["development_inserted_raw"] == {"child": 1, "parent": 0} and an["comparison"]["development_safety_eligible"] == {"child": True, "parent": False}
    assert an["methodology_difference"]["harness_keys_changed"] == ["diagnostic_strategy", "instructions_addendum", "repair_strategy"] and an["methodology_difference"]["output_limit"]["changed"] is False
    for s, a in zip(rep["sessions"], an["sessions"]):
        dev = json.loads((d / s["directory"] / "records/development" / f"eval_{s['candidate']}.json").read_text())
        peaks = [x["official"]["metrics"]["peak_tool_force_n"] for x in dev["items"]]
        assert {x["seed"] for x in dev["items"]} == set(range(3000, 3012)) and sum(x["category"] == "inserted" for x in dev["items"]) == s["development_inserted_raw"] == a["development"]["inserted_raw"]
        assert not (s["eligibility"]["safety"] and max(peaks) >= 60)
        assert s["primary_safety_eligible_inserted"] == (s["development_inserted_raw"] if s["eligibility"]["safety"] else 0) == a["primary_safety_eligible_inserted"]
        scores = list((d / s["directory"] / "records/acquisition" / s["candidate"]).glob("p3_score*.json"))
        assert len(scores) == s["execution_record"]["score_calls"] and all({x["seed"] for x in json.loads(f.read_text())["items"]} == set(range(2000, 2004)) for f in scores)   # practice items only
        assert all(v["eligible"] == (v["feedback_status"] == "eligible") for v in s["execution_record"]["safety_selection"]["considered"]) and s["context"] == {"retrieval": "disabled"}
    other = {s["arm"]: (d / s["directory"] / "session/transcript.jsonl").read_text() for s in rep["sessions"]}
    assert not any(v["sha256"] in other["parent"] for v in rep["sessions"][0]["execution_record"]["safety_selection"]["considered"]) and "EACH SCORE IS YOUR ONLY" not in other["parent"]   # the later session saw nothing of the earlier one
    rq, big = json.loads((IN.DOCS / "p3b_request.json").read_text()), max(s["gpu_h"] for s in rep["sessions"])
    assert rq["status"].startswith("REQUEST ONLY") and rq["basis"]["p3a_run"] == "p3a_run1" and rq["basis"]["p3a_report_sha256"] == REAL._sha(d / "p3_report.json") == rq["authorization_record_fields"]["p3a_report_sha256"]
    assert rq["basis"]["child"]["harness_sha256"] == rep["child"]["harness_sha256"] and rq["requested"] == {"api_usd": 4.4, "gpu_h": math.ceil((6.5 + max(3.0, 2 * big)) * 2) / 2, "simulator_runs": 64} and rq["requested"]["api_usd"] == P3.reservation()["p3b"]["stage_api_usd_cap"]
    led = json.loads((IN.DOCS / "resource_ledger.json").read_text())["p3a_run1"]
    assert led["actual"]["api_usd"] == tot["api_usd"] and led["report_sha256"] == rq["basis"]["p3a_report_sha256"] and led["authorization_sha256"] == REAL._sha(d / "p3a_authorization.json")
    assert not [f for f in d.rglob("*") if f.is_file() and "sk-" + "ant" in f.read_text(errors="ignore")]


def test_p3b_run_records_the_four_session_analysis_and_the_p3_closure_agree_with_both_stage_reports():
    da, db = IN.DOCS / "p3a_run1", IN.DOCS / "p3b_run1"
    ra, rb, auth = json.loads((da / "p3_report.json").read_text()), json.loads((db / "p3_report.json").read_text()), json.loads((db / "p3b_authorization.json").read_text())
    assert not P3.AUTH["p3a"].exists() and not P3.AUTH["p3b"].exists()                                                                                            # both used authorizations are archived
    assert auth["run"] == "p3b_run1" == rb["run"] and auth["p3a_run"] == "p3a_run1" and auth["p3a_report_sha256"] == REAL._sha(da / "p3_report.json") and rb["continues"] == {"run": "p3a_run1", "report_sha256": auth["p3a_report_sha256"]}
    assert auth["p3_protocol_sha256"] == REAL._sha(P3.P3_PROTOCOL) and (auth["api_usd_cap"], auth["gpu_h_cap"], auth["simulator_runs_cap"]) == (4.4, 9.5, 64) and set(auth) == set(json.loads((IN.DOCS / "p3b_request.json").read_text())["authorization_record_fields"])
    assert rb["stage"] == "P3-B" and rb["outer_round"] is None and rb["child"] == ra["child"] and rb["parent"] == ra["parent"] and not (db / "outer").exists()   # no proposer round; the same child and parent
    assert [(s["position"], s["arm"], s["methodology"], s["status"], s["request"]["max_output_tokens"]) for s in rb["sessions"]] == [(3, "parent", "lean_safe_16", "ok", 16000), (4, "child", "stage_log_gen16", "ok", 16000)]
    assert [s["execution_record"]["system_prompt_sha256"] for s in rb["sessions"]] == [s["execution_record"]["system_prompt_sha256"] for s in reversed(ra["sessions"])]
    rec, tot = rb["provider_reconciliation"], rb["meter_total"]
    assert rec["provider_cost_usd"] == rec["ledger_api_usd"] == tot["api_usd"] <= 4.4 and tot["simulator_runs"] <= 64 and tot["gpu_h"] <= 9.5 and tot["charged_at_bound"] == 0 == tot["not_ok"]
    assert all(s["first_call_checkpoint"]["pass"] is True and s["api_usd"] <= 2.2 and s["finalized"] == "complete" and s["integrity_problems"] == [] and s["frontier_reconstructs"] and s["eligibility"]["engineering_integrity"] for s in rb["sessions"])
    par, chi = rb["sessions"]
    dev = json.loads((db / "s3_parent/records/development/eval_c000_parent.json").read_text())
    assert {x["seed"] for x in dev["items"]} == set(range(3000, 3012)) and sum(x["category"] == "inserted" for x in dev["items"]) == par["development_inserted_raw"] == 4
    assert max(x["official"]["metrics"]["peak_tool_force_n"] for x in dev["items"]) >= 60 and par["eligibility"]["safety"] is False and par["primary_safety_eligible_inserted"] == 0   # raw insertions do not count without development safety
    assert all({x["seed"] for x in json.loads(f.read_text())["items"]} == set(range(2000, 2004)) for f in (db / "s3_parent/records/acquisition/c000_parent").glob("p3_score*.json"))
    assert chi["execution_record"]["end"] == "model stopped: max_tokens" and chi["outputs_cut_at_the_limit"] == 1 and chi["execution_record"]["versions_saved"] == 0 and chi["execution_record"]["selected"] is None and not (db / "s4_child/records").exists()
    assert chi["acquisition"] == "no eligible acquisition" and chi["primary_safety_eligible_inserted"] == 0 and chi["simulator_runs"] == 4                        # a valid session without a capability counts 0; nothing was evaluated or retried
    t3, t4 = (db / "s3_parent/session/transcript.jsonl").read_text(), (db / "s4_child/session/transcript.jsonl").read_text()
    earlier = [v["sha256"] for s in ra["sessions"] for v in s["execution_record"]["safety_selection"]["considered"]]
    assert not any(h in t3 or h in t4 for h in earlier) and not any(v["sha256"] in t4 for v in par["execution_record"]["safety_selection"]["considered"]) and "EACH SCORE IS YOUR ONLY" not in t3
    an = json.loads((IN.DOCS / "p3_closure_analysis.json").read_text())
    arms = an["p3"]["arms"]
    assert an["p3"]["order_by_position"] == {"1": "child", "2": "parent", "3": "parent", "4": "child"} and an["p3"]["stages_present"] == ["P3-A", "P3-B"]
    assert arms["child"]["primary_by_position"] == {"1": 1, "4": 0} and arms["parent"]["primary_by_position"] == {"2": 0, "3": 0} and (arms["child"]["primary_mean"], arms["parent"]["primary_mean"]) == (0.5, 0.0) == (an["p3"]["observed_effect_child_minus_parent_mean_primary"], 0.0)
    assert arms["child"]["missing"] == 0 == arms["parent"]["missing"] and arms["child"]["sessions_without_a_saved_version"] == [4] and arms["parent"]["raw_by_position"] == {"2": 0, "3": 4}
    assert [r["stage"] for r in an["sessions"]].count("P2") == 4 and all(r["stage"] != "P2" for r in an["sessions"] if r["methodology"] == "stage_log_gen16")     # P2 is shown, never pooled into the P3 arms
    for r in an["sessions"]:
        for v in r.get("progression", []):
            assert (v["development_effect"].startswith("measured")) == v["is_the_final_selected_version"]                                                          # no development result is assigned to an unselected version
            g = v.get("against_the_previous_scored_version")
            assert g is None or (g["repair"].startswith("improved") == (g["selection_D_change"] < 0) and (not g["final_selection_changed"] or g["selection_D_change"] < 0))   # a tie never changes the selection
    cl = json.loads((IN.DOCS / "p3_closure.json").read_text())
    assert cl["status"].startswith("CLOSED") and "Neither methodology is promoted" in cl["status"] and cl["claims"]["performance_improvement"] == "not shown" and cl["claims"]["recursive_self_improvement"].startswith("not claimed")
    assert all(REAL._sha(IN.DOCS / f) == h for f, h in cl["preserved_sha256"].items()) and len(cl["sessions"]) == 4
    for k, s in cl["sessions"].items():
        d = IN.DOCS / k
        assert REAL._sha(d / "session/transcript.jsonl") == s["transcript_sha256"] and all(REAL._sha(d / "session" / f) == h for f, h in s["programs"].items()) and all(REAL._sha(d / f) == h for f, h in s["scorer_records"].items())
    led = json.loads((IN.DOCS / "resource_ledger.json").read_text())
    assert led["p3b_run1"]["actual"]["api_usd"] == tot["api_usd"] and led["p3b_run1"]["report_sha256"] == REAL._sha(db / "p3_report.json") and cl["resources"]["p3_total_api_usd"] == pytest.approx(ra["meter_total"]["api_usd"] + tot["api_usd"])
    assert not [f for f in db.rglob("*") if f.is_file() and "sk-" + "ant" in f.read_text(errors="ignore")]


# ------------------------------------------------------------------ M9-R0: offline study of the P2 and P3 records (CPU only)
def test_m9r0_inventory_and_offline_analysis_agree_with_the_p2_and_p3_records_and_assign_no_development_result_to_an_unselected_version():
    d = ROOT / "docs/scale001/m9r0"
    inv, an, rules = (json.loads((d / f).read_text()) for f in ("inventory.json", "analysis.json", "selection_rules.json"))
    vs = inv["scored_versions"]
    assert len(vs) == inv["versions"] == 21 and inv["sessions_with_scored_versions"] == 7 and all(v["eligible_on_practice"] and len(v["practice_items"]) == 4 for v in vs)
    assert all({i["seed"] for i in v["practice_items"].values()} == set(range(2000, 2004)) for v in vs)                                                           # practice items only
    reports = {"P2": json.loads((IN.DOCS / "p2_run1/p2_report.json").read_text()), "P3-A": json.loads((IN.DOCS / "p3a_run1/p3_report.json").read_text()), "P3-B": json.loads((IN.DOCS / "p3b_run1/p3_report.json").read_text())}
    for v in vs:
        s = next(x for x in reports[v["stage"]]["sessions"] if x["position"] == v["session_position"])
        c = next(x for x in s["execution_record"]["safety_selection"]["considered"] if x["version"] == v["version"])
        assert c["sha256"] == v["program_sha256"] and c["selection_D"] == v["selection_D"] and v["final_selected"] == (s["execution_record"]["selected"]["version"] == v["version"])
        P = v["practice_summary"]
        assert v["selection_D"] == pytest.approx(1 - (P["inserted"] + 0.25 * P["partly_inserted"]) / 4) and v["development"].startswith("evaluated") == v["final_selected"]   # the frozen score; 14 versions have no development result
        assert all(i["false_success"] == (i["program_reported_success"] and i["official_category"] != "inserted") for i in v["practice_items"].values())
    assert sum(v["final_selected"] for v in vs) == 7 and sum(v["development"].startswith("UNKNOWN") for v in vs) == 14 and set(inv["unavailable_fields"]) >= {"per_step_force_trace", "action_trace_of_scored_episodes", "agent_reasoning"}
    t = an["transitions"]
    assert t["count"] == 14 == len(t["rows"]) and t["ranking_distinguished"] == 7 and t["selection_changed"] == 6 and sum(n for k, n in t["by_class"].items() if k.startswith("tie")) == 7
    assert sum(n for k, n in t["by_class"].items() if k.startswith("genuine")) == 6 and sum(n for k, n in t["by_class"].items() if k.startswith("measured worsening")) == 1
    assert all(r["selection_changed"] is False and r["class"].startswith("tie") for r in t["rows"] if r["selection_D_change"] == 0) and all(r["development_effect_of_the_later_version"].startswith("UNKNOWN") for r in t["rows"] if r["class"].startswith("tie"))
    assert rules["status"].startswith("RESEARCH CANDIDATES FOR OFFLINE ANALYSIS ONLY") and set(rules["rules"]) == {"R0_frozen", "R1_progress_tiebreak", "R2_verification_tiebreak", "R3_safety_tiebreak", "R4a_per_item_front", "R4b_multi_objective_front"}
    alt = an["alternative_selection"]["sessions"]
    for k, a in alt.items():
        stage, pos = k.split("/s")
        assert a["R0_frozen"] == next(v["version"] for v in vs if v["stage"] == stage and v["session_position"] == int(pos) and v["final_selected"])             # the offline R0 reproduces every recorded selection
        assert all(a[r] in a["tied_at_the_best_score"] for r in ("R1_progress_tiebreak", "R2_verification_tiebreak", "R3_safety_tiebreak")) and a["development_of_a_differently_selected_version"].startswith("UNKNOWN")
    assert an["alternative_selection"]["sessions_where_a_rule_differs_from_R0"] == {"R1": ["P2/s4"], "R2": ["P3-A/s1"], "R3": ["P2/s3", "P3-A/s1"]}
    sf = an["safety_practice_against_development"]
    assert len(sf) == 7 and sum(not s["development"]["safety_eligible"] for s in sf) == 3 and all(bool(s["development"]["items_at_60n_or_more"]) == (not s["development"]["safety_eligible"]) for s in sf)
    dev = an["verification"]["development_by_selected_capability"]
    assert sum(len(x["false_success"]) for x in dev) == 11 and sum(len(x["false_failure"]) for x in dev) == 0 and len(next(x for x in dev if x["methodology"] == "stage_log_gen16")["false_success"]) == 7
    wf = {w["session"]: w for w in an["workflow"]}
    assert len(wf) == 8 and wf["P3-B/s4"]["phases"]["no artifact (reply ended without a tool call)"] == {"requests": 1, "output_tokens": 16000, "api_usd": pytest.approx(0.3923, abs=1e-4)} and all(w["finish_calls"] == 0 for w in wf.values())
    assert not P3.AUTH["p3a"].exists() and not P3.AUTH["p3b"].exists() and "sk-" + "ant" not in (d / "inventory.json").read_text()


# ------------------------------------------------------------------ M9-R1: richer trusted practice feedback (F0 against F1) and common trace retention
import acquisition_autoscore as AS  # noqa: E402
import m9_r1 as M9  # noqa: E402


@pytest.fixture(autouse=True)
def _no_official_trace_host(monkeypatch):
    """The trace-retaining host has its own start-up: the same rule as _no_official_tool_host applies to it."""
    real = M9.TraceToolHost.__init__

    def init(self, partition, records, evidence, traces, episode="official", **kw):
        if episode != "fake":
            raise RuntimeError("a test tried to start an official tool host")
        real(self, partition, records, evidence, traces, episode=episode, **kw)
    monkeypatch.setattr(M9.TraceToolHost, "__init__", init)


def _m9_row(**over):
    row = {"item": "acq01", "category": "not_inserted", "ended": "completed", "commands": 40, "validated_commands": 40, "chunks": 5, "wall_s": 100.4, "seed": 2000, "detail": "trace text", "compute_s": 0.3, "evidence": "DONE dep 41 mm",
           "peak_force_band": "15_to_30N", "official": {"success": False, "stop_s": 6.4, "start_s": 11.0, "run_dir": "/somewhere/run_s2000", "first_success_wall_s": None, "cleanup_ok": True,
                                                        "progress": {"insertion_depth_m": 0.00129, "engaged": False, "press_engaged": False, "xy_dist_m": 0.00068, "z_disp_m": 0.02371, "success": False},
                                                        "metrics": {"peak_tool_force_n": 17.26, "time_above_15n_s": 12.34, "time_above_30n_s": 0.0, "time_above_60n_s": 0.0, "arm_collision_s": 0.0}}}
    row.update(over)
    return row


def test_m9r1_f1_feedback_is_the_original_feedback_plus_only_the_approved_measurements_and_f0_ranking_and_eligibility_are_untouched(tmp_path):
    m = M9.measurements(_m9_row())
    assert tuple(m) == M9.FIELDS and m == {"official_outcome": "not_inserted", "depth_mm": 1.5, "engaged": False, "press_fit_engaged": False, "peak_force_n": 17.3, "s_above_15N": 12.3, "s_above_30N": 0.0, "s_above_60N": 0.0,
                                           "commands": 40, "chunks": 5, "episode_s": 94.0, "program_declared": "success", "declaration_check": "false_success"}
    text = json.dumps(M9.rich_block({"items": [_m9_row()]}))
    assert not any(w in text for w in ("0.68", "23.7", "xy_dist", "z_disp", "2000", "run_dir", "somewhere", "trace text", "first_success", "seed", "compute")) and set(M9.WITHHELD) & set(M9.FIELDS) == set()       # the position error to the hidden target, the seed, paths: never
    inserted = {"success": True, "progress": {"insertion_depth_m": 0.0249}, "metrics": {}}
    checks = {("completed", False): "false_success", ("completed", True): "agree", ("failed", False): "agree", ("failed", True): "false_failure", ("time_limit", False): "no_declaration", ("motion_stopped", True): "no_declaration",
              ("capability_error", False): "no_declaration", ("rejected_action", False): "no_declaration"}
    for (ended, ok), want in checks.items():
        got = M9.measurements(_m9_row(ended=ended, official=inserted if ok else _m9_row()["official"]))
        assert got["declaration_check"] == want and got["program_declared"] == {"completed": "success", "failed": "failure"}.get(ended, "none")                    # a missing declaration is never a false failure
    bare = M9.measurements({"item": "acq01", "category": "not_inserted", "ended": "completed", "commands": 3, "official": {"progress": {"insertion_depth_m": 0.0}, "metrics": {"peak_tool_force_n": 0.0}}})
    assert bare["depth_mm"] == 0.0 and bare["peak_force_n"] == 0.0 and [bare[k] for k in ("engaged", "press_fit_engaged", "s_above_15N", "s_above_30N", "s_above_60N", "chunks", "episode_s", "declaration_check")] == ["unavailable"] * 8   # measured zero stays zero; missing is said to be missing
    assert M9.measurements({"official": {"progress": {"insertion_depth_m": float("nan")}}})["depth_mm"] == "unavailable"
    worst = {"items": [_m9_row(item=i, category="capability_error", commands=120, chunks=120, wall_s=330.55, official={"success": False, "stop_s": 6.5, "progress": {"insertion_depth_m": 0.02475, "engaged": False, "press_engaged": False},
                                                                                                           "metrics": {"peak_tool_force_n": 123.456, "time_above_15n_s": 123.4, "time_above_30n_s": 123.4, "time_above_60n_s": 123.4}}) for i in IN.items("acquisition_practice")]}
    b = M9.rich_block(worst)
    assert b == M9.rich_block(json.loads(json.dumps(worst))) and b["status"] == "ok" and len(json.dumps(b)) <= M9.RICH_MAX_CHARS and B.scan_obj(b) == [] and list(b["items"]) == IN.items("acquisition_practice")      # deterministic, bounded, scan-clean
    assert M9.rich_block(worst, room=1500)["status"] == "ok; legend omitted for size" and M9.rich_block(worst, room=200) == {"version": M9.FEEDBACK_VERSION, "status": "unavailable"} == M9.rich_block({"items": []})
    assert M9.rich_block({"items": [_m9_row(item="oracle")]})["status"] == "unavailable"                                                                         # a block with a finding of the boundary scan is not shown
    for word in ("advice", "should", "try ", "because", "cause"):
        assert word not in M9.LEGEND.lower()                                                                                                                          # measurements and their meaning; no repair advice, no diagnosis

    # through the hosts: F1 = F0's reply + one block, last; the trusted record is only read
    proto, ok = IN.protocol(), [{}] * 4
    d, rec, items = _session_dir(tmp_path / "a", [(0.9, ok), (0.5, [{"peak_force_band": "above_60N"}, {}, {}, {}])], {1: {}, 2: {}}, proto)
    raw = {"criteria": {"inserted": {"value": 0.5}}, "selection_D": 0.5, "eligible": True, "outcomes": {"counts": {"inserted": 2, "not_inserted": 2}, "items": {i: {"outcome": "not_inserted", "evidence": "e" * 300, "rejected": []} for i in items}}}

    class Host:
        episode = "official"

        def __call__(self, op, **kw):
            if op != "score":
                return {"op": op}
            f = rec / f"p2_score{kw['n']}_v{kw['n']}.json"
            return {"result": json.loads(json.dumps(kw.get("raw", raw))), "detail": "", "wall_s": 1.0, "episodes": 4, "record": str(f), "record_sha256": kw.get("sha") or REAL._sha(f)}

    for n in (1, 2):
        before = (rec / f"p2_score{n}_v{n}.json").read_bytes()
        f0 = P2.SafeFeedbackHost(Host(), items, proto)("score", program=str(d / "programs" / f"v{n}.py"), n=n)
        f1 = M9.RichFeedbackHost(P2.SafeFeedbackHost(Host(), items, proto), tmp_path / "journal.jsonl")("score", program=str(d / "programs" / f"v{n}.py"), n=n)
        o0, o1 = f0["result"]["outcomes"], f1["result"]["outcomes"]
        assert list(o1) == [*o0, "trusted_measurements"] and {k: o1[k] for k in o0} == o0 and {k: v for k, v in f1["result"].items() if k != "outcomes"} == {k: v for k, v in f0["result"].items() if k != "outcomes"}
        assert {k: v for k, v in f1.items() if k != "result"} == {k: v for k, v in f0.items() if k != "result"} and (rec / f"p2_score{n}_v{n}.json").read_bytes() == before and f1["result"]["eligible"] is (n == 1)
        assert o1["trusted_measurements"]["status"] == "ok" and list(o1["trusted_measurements"]["items"]) == items and len(AS.compact(f1["result"])) < AS.FEEDBACK_CHARS and AS.compact(f1["result"]).startswith(AS.compact(f0["result"])[:-2])   # nothing of the original is cut or moved
    assert [json.loads(l)["status"] for l in (tmp_path / "journal.jsonl").read_text().splitlines()] == ["ok", "ok"] and all(json.loads(l)["added_chars"] > 0 for l in (tmp_path / "journal.jsonl").read_text().splitlines())
    h1 = M9.RichFeedbackHost(P2.SafeFeedbackHost(Host(), items, proto))
    assert h1("score", program=str(d / "programs/v1.py"), n=1, sha="0" * 64)["result"]["outcomes"]["trusted_measurements"] == {"version": M9.FEEDBACK_VERSION, "status": "unavailable"} and h1("bounds") == {"op": "bounds"} and h1.episode == "official"
    big = {**raw, "outcomes": {**raw["outcomes"], "items": {i: {"outcome": "rejected_action", "evidence": "e" * 300, "rejected": ["r" * 400] * 3} for i in items}}}
    full = h1("score", program=str(d / "programs/v1.py"), n=1, raw=big)["result"]
    assert "trusted_measurements" not in full["outcomes"] and full == P2.SafeFeedbackHost(Host(), items, proto)("score", program=str(d / "programs/v1.py"), n=1, raw=big)["result"]      # original feedback at the length limit: passed on as F0's
    s = P2.select_safe(d, rec, items, proto)
    assert s["selected"]["version"] == 1 and s["rule"] == P2.SAFE_RULE                                                                                            # selection reads the records and the scores, never the feedback an arm was shown
    import inspect
    src = inspect.getsource(M9.hosts)
    assert 'return h if ARMS[arm]["feedback"] == "original" else RichFeedbackHost(h' in src and src.count("P2.SafeFeedbackHost(TraceToolHost(") == 1 and "select_safe" not in inspect.getsource(M9.RichFeedbackHost) and "record_problems" not in inspect.getsource(M9.RichFeedbackHost) and "SafeExecutor(" in inspect.getsource(M9._stage)
    assert M9.ARMS == {"f0": {"feedback": "original"}, "f1": {"feedback": "m9r1-rich-feedback/1"}} and M9.REQUEST == {"max_output_tokens": 24000} and M9.session_cfg() == {**P2.session_cfg({"max_output_tokens": 24000}), "label_prefix": "m9"}
    assert M9.session_cfg()["max_cost_usd"] == 2.2 and M9.session_cfg()["max_score_calls"] == 4 and M9.METHODOLOGY == "h0_safe" and H.H0 == {}


M9_FLAGGED = PUSH.replace("'pushed'", "'oracle said done'")


@needs_policy_env
def test_m9r1_trace_retention_keeps_what_passed_through_the_host_changes_no_outcome_and_stays_out_of_reach_and_within_its_limits(tmp_path, monkeypatch):
    ev = tmp_path / "evidence/acquisition_practice"
    plain = IN.ToolHost("acquisition_practice", tmp_path / "rec_plain", ev, episode="fake", label="t")
    assert plain("collect")["items"] == IN.items("acquisition_practice")
    traced = M9.TraceToolHost("acquisition_practice", tmp_path / "rec_traced", ev, tmp_path / "traces", episode="fake", label="t")
    a, b = plain("score", program=prog(tmp_path, "p", PUSH), label="push"), traced("score", program=prog(tmp_path, "q", PUSH), label="push")
    assert a["result"] == b["result"] and b["result"]["outcomes"]["counts"] and not (tmp_path / "traces/_collect").exists()                                       # the agent-facing reply is the same with and without the recorder
    ra, rb = json.loads(Path(a["record"]).read_text()), json.loads(Path(b["record"]).read_text())
    timing = ("wall_s", "compute_s", "t")
    strip = lambda r: [{k: v for k, v in x.items() if k not in timing} for x in r["items"]]  # noqa: E731
    assert strip(ra) == strip(rb) and {k: v for k, v in ra.items() if k not in ("items", *timing)} == {k: v for k, v in rb.items() if k not in ("items", *timing)}      # the trusted record too: same scoring-file hashes, same rows
    assert rb["scoring_files_sha256"] == {f.name: REAL._sha(f) for f in IN.EVAL_FILES}
    for x in rb["items"]:
        meta = json.loads((tmp_path / "traces/push" / f"{x['item']}.json").read_text())
        assert meta["schema"] == "m9r1-trace/1" and meta["commands"] == x["commands"] and meta["observations"] == x["chunks"] + 1 and meta["ended_by"] == "stop" and meta["official_verdict_read"] is True and meta["recorder_fault"] is None
        assert [d["status"] for d in meta["decisions"]] == ["continue", "completed"] and meta["decisions"][-1]["evidence"] == x["evidence"] == "pushed" and meta["dropped"] == [] and set(meta["files"]) == {"numeric.json.gz", "frames.npz"}
        assert "seed" not in json.dumps(meta) and str(x["seed"]) not in json.dumps(meta) and meta["keyframe_observations"] == [0, 1] and "nothing is polled" in meta["observation_rate"]
        import gzip
        num = json.loads(gzip.decompress((tmp_path / "traces/push" / f"{x['item']}.numeric.json.gz").read_bytes()))
        assert len(num["obs_elapsed_s"]) == meta["observations"] and num["commands"] == [[0.0, 0.0, -0.03, 0.0, 0.0, 0.0, 1.0, 10.0]] and len(num["obs_eef_pose"][0]) == 6 and len(num["obs_joint_angles"][0]) == 7 and len(num["obs_wrench"][1]) == 6
    # out of reach: the analysis sandbox sees the evidence and nothing of the traces or the records; the trace directory can never be inside the evidence
    code = "def can(p):\n    try:\n        open(p).close()\n        return True\n    except Exception:\n        return False\nprint('SEES', [can(p) for p in (%r, %r, '/traces/push/acq01.json', '/evidence/index.json')])" % (
        str(tmp_path / "traces/push/acq01.json"), str(Path(b["record"])))
    seen = json.dumps(traced("run_python", code=code))
    assert "SEES [False, False, False, True]" in seen
    for bad in (ev, ev / "x", tmp_path / "evidence"):
        with pytest.raises(B.BoundaryError):
            M9.TraceToolHost("acquisition_practice", tmp_path / "r", ev, bad, episode="fake")
    with pytest.raises(RuntimeError, match="official tool host"):
        M9.TraceToolHost("acquisition_practice", tmp_path / "r", ev, tmp_path / "t2")                                                                              # no test starts the installed simulator through this host either
    # a capability cannot reach or influence the recorder: the probe sees the same sandbox as before
    probe = traced("score", program=prog(tmp_path, "probe", PROBE_CAP), label="probe")["result"]["outcomes"]["items"]["acq01"]["evidence"]
    assert probe.startswith("ENV PATH=/usr/bin") and "READ" not in probe and "CONNECTED" not in probe and "M9_TRACE" not in probe
    # the projection: deterministic, bounded, without images, paths or seeds; withheld whole on a finding of the boundary scan
    p1, p2 = M9.project_trace(tmp_path / "traces/push/acq01.json"), M9.project_trace(tmp_path / "traces/push/acq01.json")
    assert p1 == p2 and len(json.dumps(p1)) <= M9.PROJECTION_CHARS and B.scan_obj(p1) == [] and len(p1["observation_rows"]) == 2 and "frames" not in json.dumps(p1) and str(tmp_path) not in json.dumps(p1) and p1["decisions"][-1]["evidence"] == "pushed"
    traced("score", program=prog(tmp_path, "flag", M9_FLAGGED), label="flagged")
    assert M9.project_trace(tmp_path / "traces/flagged/acq01.json") == {"schema": "m9r1-trace-projection/1", "label": "flagged", "withheld": "a finding of the boundary scan, or the size limit"}
    man = M9.trace_manifest(tmp_path)
    assert man["episodes"] == 12 and man["bytes"] == sum(f.stat().st_size for f in (tmp_path / "traces").rglob("*") if f.is_file()) and all(man["bytes_by_kind"].values()) and json.loads((tmp_path / "trace_manifest.json").read_text())["limits"] == M9.TRACE_LIMITS
    traced.close()
    plain.close()
    # storage limits: keyframes go first, then the numbers; the reason is recorded and the score is what it was
    for limits, gone in (({**M9.TRACE_LIMITS, "episode_bytes": 20000}, ["keyframes"]), ({**M9.TRACE_LIMITS, "directory_bytes": 0}, ["numeric", "keyframes"]), ({**M9.TRACE_LIMITS, "disk_margin_gb": 1e9}, ["numeric", "keyframes"])):
        monkeypatch.setattr(M9, "TRACE_LIMITS", limits)
        t = tmp_path / f"lim{len(gone)}{limits['disk_margin_gb'] > 1e6}"
        h = M9.TraceToolHost("acquisition_practice", t / "rec", ev, t / "traces", episode="fake", label="t")
        r = h("score", program=prog(t, "p", PUSH), label="push")
        h.close()
        meta = json.loads((t / "traces/push/acq01.json").read_text())
        assert r["result"] == a["result"] and [x["what"] for x in meta["dropped"]] == gone and set(meta["files"]) == {"numeric.json.gz", "frames.npz"} - {{"numeric": "numeric.json.gz", "keyframes": "frames.npz"}[g] for g in gone}
        assert meta["dropped"][0]["why"] == ("physical disk margin" if limits["disk_margin_gb"] > 1e6 else "storage limit") and meta["decisions"] and (M9.project_trace(t / "traces/push/acq01.json")["observation_rows"] == "unavailable") == ("numeric" in gone)
    src = (ROOT / "m9_trace_host.py").read_text()
    assert "import m8_insert_host as HOST" in src and "sim_" not in src and "task.json" not in src and "metrics.jsonl" not in src and "while " not in src and "sleep" not in src       # nothing polled, no simulator state, no benchmark file
    assert 'PROJECT_CEILING_GB, DISK_MARGIN_GB, PEAK_GB = 45.0, 20.0, 0.5' in (ROOT / "m8_insert_host.py").read_text() and "g = _guard()" in (ROOT / "m8_insert_host.py").read_text()                 # the frozen host's own disk guard is as it was and runs before every score


def test_the_m9r1_stages_run_f1_f0_then_f0_f1_f1_f0_on_stand_in_episodes_with_one_methodology_and_only_the_feedback_differs(tmp_path):
    a = M9._stage(tmp_path / "a", "m9r1a", IN.protocol(), {"authorized_by": "test", "api_usd": 4.4, "gpu_h": 9.5, "simulator_runs": 64}, _p2_factory(tmp_path / "a/provider_usage.jsonl", ""), episode="fake")
    assert a["stage"] == "M9-R1-A" and a["stopped"] == "all planned sessions ran" and a["methodology"] == {"name": "h0_safe", "version": "h0_safe/2", "harness": {}, "request": {"max_output_tokens": 24000}, "selection_rule": P2.SAFE_RULE}
    assert [(s["position"], s["arm"], s["feedback"], s["status"], s["methodology"]) for s in a["sessions"]] == [(1, "f1", "m9r1-rich-feedback/1", "ok", "h0_safe"), (2, "f0", "original", "ok", "h0_safe")]
    f1, f0 = a["sessions"]
    assert f1["execution_record"]["system_prompt_sha256"] == f0["execution_record"]["system_prompt_sha256"] and f1["execution_record"]["limits"] == f0["execution_record"]["limits"] and f1["context"] == f0["context"] == {"retrieval": "disabled"}
    assert len({json.loads(l)["system_sha256"] for l in (tmp_path / "a/provider_usage.jsonl").read_text().splitlines()}) == 1 and {json.loads(l)["max_tokens"] for l in (tmp_path / "a/provider_usage.jsonl").read_text().splitlines()} == {24000}   # one prompt, one limit, both arms
    shown = {}
    for s in a["sessions"]:
        sd = tmp_path / "a" / s["directory"]
        shown[s["arm"]] = [x["result"] for l in (sd / "sessions" / s["candidate"] / "transcript.jsonl").read_text().splitlines() for x in [json.loads(l)] if x.get("kind") == "tool" and "selection_D" in str(x.get("result"))]
        rec = s["execution_record"]
        assert s["first_call_checkpoint"]["pass"] is True and s["integrity_problems"] == [] and s["frontier_reconstructs"] is True and rec["safety_selection"]["rule"] == P2.SAFE_RULE and rec["selected"]["version"] == 1 == rec["selected_by_the_frozen_h0_rule"]["version"]
        assert s["traces"]["episodes"] == 4 + s["development_items"] and s["traces"]["bytes"] == sum(f.stat().st_size for f in (sd / "traces").rglob("*") if f.is_file()) and sorted(p.name for p in (sd / "traces").iterdir()) == ["acquisition", "development"]
        assert sorted(f.name for f in (sd / "records/acquisition" / s["candidate"]).glob("m9_score*.json")) and not list((sd / "workspace").rglob("*.numeric.json.gz")) and not list((sd / "evidence").rglob("*.gz")) and not list((sd / "archive").rglob("*.frames.npz"))
        for line in (sd / "records/acquisition" / s["candidate"] / "index.jsonl").read_text().splitlines():
            assert "trusted_measurements" not in (sd / "records/acquisition" / s["candidate"] / f"{json.loads(line)['label']}.json").read_text()                   # the raw scorer record is as the host wrote it, in both arms
    assert shown["f0"] and shown["f1"] and all("trusted_measurements" not in f for f in shown["f0"]) and all('"trusted_measurements": {"version": "m9r1-rich-feedback/1", "status": "ok"' in f and '"declaration_check"' in f for f in shown["f1"])
    cut = lambda f: f[f.index('{"criteria"'):f.index(', "trusted_measurements"')] if "trusted_measurements" in f else f[f.index('{"criteria"'):f.rindex("}}")]  # noqa: E731
    assert cut(shown["f1"][0]) == cut(shown["f0"][0]) and f1["added_feedback"] and f1["added_feedback"][0]["status"] == "ok" and f0["added_feedback"] == [] and not (tmp_path / "a/s2_f0/feedback").exists()   # F0's feedback is the original, F1's is the original plus the block
    assert '"unavailable"' in shown["f1"][0] and '"s_above_15N": "unavailable"' in shown["f1"][0] and '"depth_mm": ' in shown["f1"][0]                               # the stand-in episodes measure no force duration: said to be missing, not zero
    assert f1["primary_safety_eligible_inserted"] == f0["primary_safety_eligible_inserted"] and f1["execution_record"]["selected"]["selection_D"] == f0["execution_record"]["selected"]["selection_D"]   # the same program: the same score, selection and development result in both arms
    assert M9.engineering_valid(a, allow_fake=True) == [] and M9.engineering_valid(a) != []
    flipped = json.loads(json.dumps(a, default=str))
    for s in flipped["sessions"]:
        s["primary_safety_eligible_inserted"], s["development_inserted_raw"], s["eligibility"]["safety"] = 0, 0, False
    assert M9.engineering_valid(flipped, allow_fake=True) == []                                                                                                  # which arm did better is not read
    broken = json.loads(json.dumps(a, default=str))
    broken["sessions"][0]["first_call_checkpoint"]["pass"] = False
    assert M9.engineering_valid(broken, allow_fake=True) == ["session 1 is not engineering-valid"]
    b = M9._stage(tmp_path / "b", "m9r1b", IN.protocol(), {"authorized_by": "test", "api_usd": 8.8, "gpu_h": 12.5, "simulator_runs": 128}, _p2_factory(tmp_path / "b/provider_usage.jsonl", ""), continues={"run": "a", "report_sha256": "x"}, episode="fake")
    assert b["stage"] == "M9-R1-B" and [(s["position"], s["arm"], s["status"]) for s in b["sessions"]] == [(3, "f0", "ok"), (4, "f1", "ok"), (5, "f1", "ok"), (6, "f0", "ok")] and b["continues"] == {"run": "a", "report_sha256": "x"}
    assert b["provider_reconciliation"]["provider_cost_usd"] == pytest.approx(b["meter_total"]["api_usd"]) and b["meter_total"]["simulator_runs"] <= 128 and json.loads((tmp_path / "b/m9r1_report.json").read_text())["trace_limits"] == M9.TRACE_LIMITS
    short = M9._stage(tmp_path / "c", "m9r1a", IN.protocol(), {"authorized_by": "test", "api_usd": 4.4, "gpu_h": 6.5, "simulator_runs": 64}, _p2_factory(tmp_path / "c/provider_usage.jsonl", ""), episode="fake")
    assert [s["arm"] for s in short["sessions"]] == ["f1"] and short["stopped"].startswith("stopped before session 2 (f0)") and M9.engineering_valid(short, allow_fake=True)       # a session that does not fit is not started; the pair is incomplete


def test_m9r1_refuses_without_its_authorizations_and_any_test_authorization(tmp_path, monkeypatch):
    assert not M9.AUTH["m9r1a"].exists() and not M9.AUTH["m9r1b"].exists() and not list(M9.DOCS.glob("*authorization*"))                                          # M9-R1 is prepared, not authorized
    out = tmp_path / "out"
    monkeypatch.setattr(M9, "OUT", out)
    monkeypatch.setattr(M9, "AUTH", {"m9r1a": tmp_path / "m9r1a_authorization.json", "m9r1b": tmp_path / "m9r1b_authorization.json"})
    ok = {"authorized": True, "authorized_by": "test", "run": "x", "api_usd_cap": 4.4, "gpu_h_cap": 9.5, "simulator_runs_cap": 64, "protocol_sha256": IN.protocol()["sha256"], "m9r1_protocol_sha256": hashlib.sha256(M9.PROTOCOL.read_bytes()).hexdigest()}
    for stage, run, cases in (("m9r1a", M9.m9r1a, ((None, "no paid authorization record"), ({**ok, "protocol_sha256": "0" * 64}, "needs the frozen protocol"), ({**ok, "m9r1_protocol_sha256": "0" * 64}, "must name this run and the sha256 of the M9-R1 protocol"),
                                                   ({**ok, "run": "y"}, "must name this run"), ({**ok, "api_usd_cap": 4.5}, r"capped at \$4.40"), ({**ok, "simulator_runs_cap": 65}, "and 64 episodes"),
                                                   (ok, "only the authorization record at docs/scale001/m9r1/m9r1a_authorization.json"))),
                              ("m9r1b", M9.m9r1b, ((None, "no paid authorization record"), ({**ok, "api_usd_cap": 8.9}, r"capped at \$8.80"), ({**ok, "api_usd_cap": 8.8, "simulator_runs_cap": 128}, "only the authorization record at docs/scale001/m9r1/m9r1b_authorization.json")))):
        for a, why in cases:
            M9.AUTH[stage].write_text(json.dumps(a)) if a is not None else None
            with pytest.raises(SystemExit, match=why):
                run("x")
            assert not out.exists()
    # past the place check (stand-in): M9-R1-B is bound to the named M9-R1-A run, the hash of its report and its engineering validity, and to nothing else
    monkeypatch.setattr(M9, "_gate", lambda stage, run_name: (out / run_name, json.loads(M9.AUTH[stage].read_text()), IN.protocol(), {}, None))
    started = []
    monkeypatch.setattr(M9, "_stage", lambda *a, **kw: started.append(kw) or {"stage": "M9-R1-B", "stopped": "", "sessions": [], "meter_total": {}, "provider_reconciliation": {}})
    rep = {"stage": "M9-R1-A", "stopped": "all planned sessions ran", "episode_backend": "official", "meter_total": {"not_ok": 0}, "provider_reconciliation": {"provider_cost_usd": 1.0, "ledger_api_usd": 1.0},
           "sessions": [{"position": p, "arm": arm, "status": "ok", "eligibility": {"engineering_integrity": True, "safety": False}, "first_call_checkpoint": {"pass": True}, "integrity_problems": [], "finalized": "complete", "primary_safety_eligible_inserted": 0}
                        for p, arm in ((1, "f1"), (2, "f0"))]}
    (out / "a1").mkdir(parents=True)
    (out / "a1/m9r1_report.json").write_text(json.dumps(rep))
    sha = REAL._sha(out / "a1/m9r1_report.json")
    for a, why in (({**ok}, "must name the M9-R1-A run"), ({**ok, "m9r1a_run": "a1", "m9r1a_report_sha256": "0" * 64}, "must name the M9-R1-A run"), ({**ok, "m9r1a_run": "nowhere", "m9r1a_report_sha256": sha}, "must name the M9-R1-A run")):
        M9.AUTH["m9r1b"].write_text(json.dumps(a))
        with pytest.raises(SystemExit, match=why):
            M9.m9r1b("x")
    M9.AUTH["m9r1b"].write_text(json.dumps({**ok, "m9r1a_run": "a1", "m9r1a_report_sha256": sha}))
    M9.m9r1b("x")
    assert started == [{"continues": {"run": "a1", "report_sha256": sha}}]                                                                                       # valid basis with zero insertions and an ineligible capability: it continues
    for edit, why in ((lambda r: r["sessions"][1].update(status="failed"), "session 2 is not engineering-valid"), (lambda r: r.update(episode_backend="fake"), "official backend"),
                      (lambda r: r["provider_reconciliation"].update(ledger_api_usd=2.0), "accounting does not reconcile"), (lambda r: r.update(stopped="stopped before session 2"), "did not run all its planned sessions")):
        bad = json.loads(json.dumps(rep))
        edit(bad)
        (out / "a1/m9r1_report.json").write_text(json.dumps(bad))
        M9.AUTH["m9r1b"].write_text(json.dumps({**ok, "m9r1a_run": "a1", "m9r1a_report_sha256": REAL._sha(out / "a1/m9r1_report.json")}))
        with pytest.raises(SystemExit, match=why):
            M9.m9r1b("x")
    assert len(started) == 1


def test_the_m9r1_protocol_is_frozen_and_its_records_ledger_and_repricing_agree_with_the_code_and_the_earlier_records():
    d = M9.DOCS
    p = json.loads(M9.PROTOCOL.read_text())
    assert "FROZEN" in p["status"] and "NOT FROZEN" not in p["status"] and "NOT AUTHORIZED" in p["status"] and p["implementation_sha256"] == M9.implementation() and B.scan_obj(p) == []
    assert {x["file"] for x in p["implementation_sha256"]} == {"m9_r1.py", "m9_trace_host.py", "acquisition_autoscore.py", *P2.implementation()}
    sys.path.insert(0, str(d))
    import m9r1_prepare as PREP
    built = PREP.build()
    assert all((d / k).read_text() == t for k, t in built.items()) and len(built) == 11                                                                         # every stored record equals a fresh build from the code
    assert p["frozen_inputs"]["r3_protocol_sha256"] == IN.protocol()["sha256"] and p["frozen_inputs"]["scoring_files_sha256"] == {f.name: REAL._sha(f) for f in IN.EVAL_FILES}
    assert p["frozen_inputs"]["p3_protocol_sha256"] == REAL._sha(P3.P3_PROTOCOL) == "ddea50892800f02c02fe3929cb353cd66e55948d66b4c80d0c70881643d90fc3" and json.loads(P3.P3_PROTOCOL.read_text())["implementation_sha256"] == P3.implementation()   # P3 and its implementation are as they were
    assert p["frozen_inputs"]["p2_protocol_sha256"] == REAL._sha(P2.P2_PROTOCOL) and all(p["frozen_inputs"][k] == REAL._sha(d / f) for k, f in (("methodologies_sha256", "methodologies.json"), ("field_audit_sha256", "feedback_field_audit.json"),
                                                                                                                                             ("trace_policy_sha256", "trace_policy.json"), ("analysis_plan_sha256", "analysis_plan.json")))
    assert [(s["position"], s["arm"], s["stage"]) for s in p["order_over_both_stages"]] == [(1, "f1", "M9-R1-A"), (2, "f0", "M9-R1-A"), (3, "f0", "M9-R1-B"), (4, "f1", "M9-R1-B"), (5, "f1", "M9-R1-B"), (6, "f0", "M9-R1-B")]
    assert p["stages"]["M9-R1-A"]["caps"] == {"api_usd": 4.4, "gpu_h": 9.5, "simulator_runs": 64} and p["stages"]["M9-R1-B"]["caps"]["api_usd"] == 8.8 and p["stages"]["M9-R1-B"]["caps"]["simulator_runs"] == 128 and p["total_api_ceiling_usd"] == 13.2
    res = json.loads(json.dumps(M9.reservation()))
    assert p["reservation"] == res and res["needed_free_to_start_a_session"] == {"api_usd": 2.2, "gpu_h": 6.5, "simulator_runs": 32} and res["m9r1a"]["guarantees_every_session_in_every_case"]["gpu_h"] == 13.7 and res["m9r1b"]["guarantees_every_session_in_every_case"]["gpu_h"] == 28.1
    assert p["stages"]["M9-R1-A"]["caps"]["gpu_h"] >= res["needed_free_to_start_a_session"]["gpu_h"] and p["methodology"] == {"name": "h0_safe", "version": "h0_safe/2", "harness": {}, "request": {"max_output_tokens": 24000}, "selection_rule": P2.SAFE_RULE}
    m, audit = json.loads((d / "methodologies.json").read_text()), json.loads((d / "feedback_field_audit.json").read_text())
    assert m["arms"]["f1"]["added_per_item_fields"] == list(M9.FIELDS) == p["feedback_fields_added_for_f1"] == audit["code_lists"]["FIELDS"] and m["common_to_both_arms"]["harness"] == {} and m["common_to_both_arms"]["scoring_opportunities"] == 4
    shown = {x.strip() for k in audit["shown_to_f1"] for x in k.split("/") if "(" not in x}
    assert set(M9.FIELDS) <= shown | {"commands", "chunks"} and {"xy_dist_m", "z_disp_m", "first_success_wall_s"} <= set(audit["withheld_or_not_added"]) and all(v["safe_on_practice"] is True for v in audit["shown_to_f1"].values())
    for lineage in ("lean_safe_16", "stage_log_gen16"):
        assert lineage not in json.dumps(p) and lineage not in M9.LEGEND                                                                                          # neither generation's text is in either arm
    rq, rb = json.loads((d / "m9r1a_request.json").read_text()), json.loads((d / "m9r1b_proposal.json").read_text())
    assert rq["status"].startswith("REQUEST ONLY") and rb["status"].startswith("PROPOSAL ONLY") and rq["requested"] == {"api_usd": 4.4, "gpu_h": 9.5, "simulator_runs": 64} and rb["requested"]["api_usd"] == 8.8
    assert rq["authorization_record_fields"]["m9r1_protocol_sha256"] == REAL._sha(M9.PROTOCOL) == rb["authorization_record_fields"]["m9r1_protocol_sha256"] and not list(d.glob("*authorization*")) and not list(IN.DOCS.glob("*_authorization.json"))
    dec = json.loads((d / "m9r0_decision.json").read_text())
    assert all(REAL._sha(ROOT / k) == v for k, v in dec["preserved_sha256"].items()) and dec["established"]["tied_repair_transitions"] == 7 and sum(dec["established"]["ties"].values()) == 7 and dec["checked_against_the_analysis_record"]["transitions"] == 14
    tr = json.loads((d / "trace_policy.json").read_text())
    assert tr["retention_limits"]["episode_bytes"] == M9.TRACE_LIMITS["episode_bytes"] and tr["proposed_recorder_diagnostic"]["status"].startswith("PROPOSAL ONLY") and tr["storage_estimate"]["six_sessions_gb_upper_bound"] < 45 - 24
    # the monthly ledger and the repricing: from the recorded reports, estimates kept apart from balances, alternative providers apart from the primary account
    led, rep, prov = (json.loads((d / n).read_text()) for n in ("monthly_ledger.json", "repricing.json", "provider_assessment.json"))
    old = json.loads((IN.DOCS / "resource_ledger.json").read_text())
    cur, nxt = led["primary"]["cycles"]
    assert led["policy"]["primary_monthly_allowance_usd"] == 100.0 and cur["actual_api_expenditure_usd"]["total"] == old["campaign_to_date"]["actual_api_usd"] == pytest.approx(sum(cur["actual_api_expenditure_usd"]["by_milestone"].values()), abs=0.02)
    assert cur["estimated_remaining_credit_usd"] == 3.56 and cur["authorized_for_use"] == 0.0 and cur["outstanding_experimental_commitments_usd"] == 0.0 and "NOT AVAILABLE" in cur["provider_balance"] and "not a provider balance" in cur["estimate_basis"]
    assert nxt["proposed_future_expenditure_usd"]["M9-R1 total ceiling"] == 13.2 <= nxt["allowance_usd"] and led["alternative_providers"] == {**led["alternative_providers"], "separate_account": True, "actual_expenditure_usd": 0.0, "model_calls": 0, "authorized": 0.0}
    assert led["this_milestone"] == {"name": "M9-R1 preparation", "api_usd": 0.0, "model_calls": 0, "gpu_h": 0.0, "simulator_runs": 0, "downloads": 0, "new_dependencies": 0, "pushes": 0}
    basis = rep["measured_basis"]
    assert basis["sessions"] == 14 and basis["proposer_rounds"] == 2 and "COUNTERFACTUAL" in rep["kind"] and rep["claude_opus_recorded"]["one_session_usd"] == pytest.approx(basis["mean_actual_usd_per_session"], abs=0.005)
    assert set(rep["by_model"]) == set(prov["price_rows_usd_per_million_tokens"]) and all(v["one_session_usd"]["recorded_cache_pattern"] <= v["one_session_usd"]["no_cache_hits"] <= v["one_session_usd"]["no_cache_hits_and_double_output"] for v in rep["by_model"].values())
    t = basis["mean_tokens_per_session"]
    row = prov["price_rows_usd_per_million_tokens"]["qwen3.8-flash"]
    assert rep["by_model"]["qwen3.8-flash"]["one_session_usd"]["no_cache_hits"] == pytest.approx(((t["input_tokens"] + t["cache_creation_input_tokens"] + t["cache_read_input_tokens"]) * row["input"] + t["output_tokens"] * row["output"]) / 1e6, abs=1e-3)
    assert "No provider is promoted" in prov["status"] and prov["local_inference_on_this_machine"]["assessment"].startswith("not feasible") and all(B.scan_obj(x) == [] for x in (led, rep, prov))
    for name in ("qualification_design.json", "lowcost_pilot_proposal.json", "provider_interface_proposal.json"):
        assert "ONLY" in json.loads((d / name).read_text())["status"]
    assert json.loads((d / "lowcost_pilot_proposal.json").read_text())["ceiling"]["api_usd"] == 0.5 and len(json.loads((d / "qualification_design.json").read_text())["steps"]) == 8
    assert _m9r1_runs_are_only_the_authorized_a_run()                                                                                                            # only the authorized M9-R1-A run (2026-12-07); nothing of M9-R1-B


# ------------------------------------------------------------------ M9-R1-D0: real-simulator diagnostic of the recorder and of the F1 measurement block
import m9_d0 as D0  # noqa: E402


def test_m9r1_d0_refuses_without_its_authorization_and_any_test_authorization(tmp_path, monkeypatch):
    assert not D0.AUTH.exists() and D0.OUT != M9.OUT and D0.LIMITS == {"api_usd": 0.0, "gpu_h": 1.5, "simulator_runs": 8}                                         # a used authorization is archived with its run
    p = subprocess.run([sys.executable, "m9_d0.py", "run", "x"], capture_output=True, text=True, cwd=str(ROOT))
    assert p.returncode != 0 and "no recorder-diagnostic authorization" in p.stderr and "nothing was run" in p.stderr
    monkeypatch.setattr(D0, "AUTH", tmp_path / "d0_authorization.json")
    monkeypatch.setattr(D0, "OUT", tmp_path / "out")
    ok = {"authorized": True, "authorized_by": "test", "run": "x", "api_usd_cap": 0.0, "gpu_h_cap": 1.5, "simulator_runs_cap": 8, "protocol_sha256": IN.protocol()["sha256"], "plan_sha256": hashlib.sha256(D0.PLAN.read_bytes()).hexdigest()}
    no = "no recorder-diagnostic authorization"
    for a, why in ((None, no), ({**ok, "authorized": "yes"}, no), ({**ok, "gpu_h_cap": 1.6}, no), ({**ok, "simulator_runs_cap": 12}, no), ({**ok, "api_usd_cap": 0.5}, no), ({**ok, "gpu_h_cap": 0.5}, "does not fit the authorized"),
                   ({**ok, "protocol_sha256": "0" * 64}, "needs the frozen protocol"), ({**ok, "plan_sha256": "0" * 64}, "must name this run and the sha256 of the diagnostic plan"), ({**ok, "run": "y"}, "must name this run"),
                   (ok, "only the authorization record at docs/scale001/m9r1/d0_authorization.json")):
        if a is None:
            D0.AUTH.unlink(missing_ok=True)
        else:
            D0.AUTH.write_text(json.dumps(a))
        with pytest.raises(SystemExit, match=why):
            D0.d0("x")
    assert not (tmp_path / "out").exists()                                                                                                                         # every refusal comes before anything is created or started


def test_m9r1_d0_runs_one_fixed_script_with_and_without_the_recorder_on_stand_in_episodes_and_a_stand_in_run_cannot_pass(tmp_path):
    assert json.loads(D0.PLAN.read_text()) == D0.plan() and D0.N_OBS == 18 and D0.N_CMD == 21 and D0.KEYFRAMES == [0, 1, 2, 4, 8, 16, 17]                          # the design and pass rules are the stored ones
    assert all(IN.validate_chunk(c, 120) == [] for c in D0.SCRIPT) and max(r[7] for c in D0.SCRIPT for r in c) == 10.0 and '"actions": SCRIPT[k]' in D0.PROGRAM     # every chunk is valid, the soft limit is the default, an action is the script's row
    net = [sum(r[k] for c in D0.SCRIPT[:-1] for r in c) for k in range(3)]
    assert all(abs(v) < 1e-12 for v in net) and D0.SCRIPT[-1] == [[0, 0, -0.009, 0, 0, 0, 9.0, 10.0]]                                                              # back at the start pose before the one guarded descent at the default soft limit
    main = lambda f: (ROOT / f).read_text().split('if __name__ == "__main__":')[1]  # noqa: E731
    assert main("m9_d0_host.py").replace("T.LIMITS", "LIMITS").replace("T.TRACES", "TRACES").replace("    T._cell = timed_inner_cell\n", "") == main("m9_trace_host.py")                 # the timed host serves the same loop with the same guards
    assert "import m9_trace_host as T" in (ROOT / "m9_d0_host.py").read_text() and "T.Recorder(" in (ROOT / "m9_d0_host.py").read_text() and "class Recorder" not in (ROOT / "m9_d0_host.py").read_text()
    plan = json.loads(M9.PROTOCOL.read_text())
    assert plan["implementation_sha256"] == M9.implementation()                                                                                                    # the diagnostic changed nothing of the frozen M9-R1 implementation
    d = tmp_path / "run"
    out = D0._d0(d, IN.protocol(), {"authorized_by": "test", "api_usd": 0.0, "gpu_h": 1.5, "simulator_runs": 8}, episode="fake")
    assert out["stopped"] == "both scores ran" and out["order"] == ["off", "on"] and out["meter_total"]["simulator_runs"] == 8 and out["meter_total"]["api_usd"] == 0 and out["meter_total"]["model_calls"] == 0 and out["meter_total"]["not_ok"] == 0
    rep = D0.analyse(d)
    assert [k for k, v in rep["checks"].items() if not v] == ["01_both_scores_ran_4_official_episodes_each", "17_force_durations_ordered_and_within_the_episode's_simulation_time",
                                                             "18_depth_in_metres_within_0_to_25_mm_and_engagement_flags_boolean"] and rep["pass"] is False and len(rep["checks"]) == 24      # the stand-in has no official episode, no force duration and no engagement flag
    off, on = (json.loads(Path(out["scores"][c]["record"]).read_text()) for c in ("off", "on"))
    assert off["program_sha256"] == on["program_sha256"] and [x["seed"] for x in on["items"]] == [1000, 1001, 1002, 1003] and off["partition"] == "adapter_diagnostics" and not (d / "traces/d0_off").exists()
    for i, t in rep["traces"].items():
        assert t["observations"] == t["decisions"] == t["numeric_rows"] == 18 and t["commands"] == 21 and t["keyframe_observations"] == D0.KEYFRAMES and t["keyframe_arrays"] == 21 and t["numeric_checksums_equal_the_capability's"]
        assert t["keyframe_checksums_equal_the_capability's"] and t["command_rows_equal_the_script"] and t["recorder_fault"] is None and t["dropped"] == []
        assert rep["recorder_off_against_on"]["per_item"][i]["probe"] == ["R" + "N" * 15] * 2                                                                     # the capability opened its control file and nothing else, with and without the recorder
    assert "SEES [False, False, False, False, False, False, False, True]" in rep["sandbox_probe"]["reply"] and set(rep["measured"]["recorder_overhead_per_episode_s"]) == set(IN.items("adapter_diagnostics"))
    assert rep["f1_block"]["status"] == "ok" and all(v["s_above_15N"] == "unavailable" and v["peak_force_n"] == 0.0 for v in rep["f1_block"]["items"].values())                    # not measured by the stand-in: said so, not shown as zero
    # a trace that differs from what the capability saw is caught: one recorded number changed
    import gzip
    f = d / "traces/d0_on/ada02.numeric.json.gz"
    num = json.loads(gzip.decompress(f.read_bytes()))
    num["obs_eef_pose"][5][1] += 1e-9
    f.write_bytes(gzip.compress(json.dumps(num).encode()))
    bad = D0.analyse(d)
    assert bad["checks"]["11_observation_contents_equal_what_the_capability_was_given_in_order"] is False and bad["traces"]["ada01"]["numeric_checksums_equal_the_capability's"] and not bad["traces"]["ada02"]["numeric_checksums_equal_the_capability's"]


def test_force_duration_validity_and_the_f1_block_over_threshold_ranges_the_real_diagnostic_does_not_reach():
    v = D0.valid_force_durations
    assert v(0.0, 0.0, 0.0, 10.0) and v(5.0, 2.0, 0.5, 10.0) and v(10.0, 10.0, 10.0, 10.0) and v(147.7, 80.2, 3.1, 222.4) and v(0, 0, 0, 0)
    for bad in ((5.0, 6.0, 0.0, 10.0), (5.0, 2.0, 3.0, 10.0), (11.0, 0.0, 0.0, 10.0), (None, 0.0, 0.0, 10.0), (1.0, 0.5, 0.0, None), (-0.1, 0.0, 0.0, 10.0), (float("nan"), 0.0, 0.0, 10.0), (1.0, 0.5, 0.0, float("inf")), (True, 0, 0, 10.0)):
        assert not v(*bad), bad
    met = lambda peak, a, b, c: _m9_row(official={**_m9_row()["official"], "metrics": {"peak_tool_force_n": peak, "time_above_15n_s": a, "time_above_30n_s": b, "time_above_60n_s": c, "arm_collision_s": 0.0}})  # noqa: E731
    for peak, a, b, c in ((14.96, 0.0, 0.0, 0.0), (15.04, 0.002, 0.0, 0.0), (30.4, 12.34, 0.04, 0.0), (60.2, 80.0, 40.06, 0.002), (129.79, 147.7, 99.9, 31.25)):
        m = M9.measurements(met(peak, a, b, c))
        assert (m["peak_force_n"], m["s_above_15N"], m["s_above_30N"], m["s_above_60N"]) == (round(peak, 1), round(a, 1), round(b, 1), round(c, 1)) and D0._independent(met(peak, a, b, c)) == m
    gone = _m9_row()
    del gone["official"]["metrics"]["time_above_30n_s"], gone["official"]["progress"]["engaged"]
    gone["official"]["metrics"]["time_above_60n_s"] = None
    m = M9.measurements(gone)
    assert (m["s_above_15N"], m["s_above_30N"], m["s_above_60N"], m["engaged"]) == (12.3, "unavailable", "unavailable", "unavailable") and 0 not in (m["s_above_30N"], m["s_above_60N"]) and D0._independent(gone) == m       # missing stays missing, never zero


def test_neither_m9r1_arm_can_open_its_traces_or_scorer_records_from_the_analysis_sandbox(tmp_path):
    proto = IN.protocol()
    items = IN.items("acquisition_practice", proto)
    code = "def can(p):\n    try:\n        open(p).close()\n        return True\n    except Exception:\n        return False\nprint('SEES', [can(p) for p in %r])"
    for arm in ("f0", "f1"):
        sd = tmp_path / arm
        h = M9.hosts(arm, sd, proto, items, "fake")[0]("c1")
        assert h("collect")["items"] == items
        r = h("score", program=prog(tmp_path, arm, PUSH), label="v1")
        files = [sd / "traces/acquisition/c1/v1/acq01.json", sd / "traces/acquisition/c1/v1/acq01.numeric.json.gz", sd / "traces/acquisition/c1/v1/acq01.frames.npz", Path(r["record"])]
        assert all(f.is_file() for f in files) and ("trusted_measurements" in r["result"]["outcomes"]) == (arm == "f1") and (sd / "feedback/c1.jsonl").exists() == (arm == "f1")
        seen = json.dumps(h("run_python", code=code % ([str(f) for f in files] + [str(sd / "feedback/c1.jsonl"), "/traces/acquisition/c1/v1/acq01.json", "/evidence/index.json"],)))
        h.close()
        assert "SEES [False, False, False, False, False, False, True]" in seen                                                                                    # the same for both arms: the evidence, and nothing of the traces, the records or the journal


def test_the_live_m9r1_d0_record_passed_its_plan_within_its_allowance_and_its_authorization_is_archived_with_the_run():
    d = M9.DOCS / "d0_run1"
    rep, raw, auth = (json.loads((d / n).read_text()) for n in ("d0_report.json", "d0_raw.json", "d0_authorization.json"))
    sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()  # noqa: E731
    assert not D0.AUTH.exists() and not list(M9.DOCS.glob("*authorization*")) and auth["authorized"] is True and auth["run"] == "d0_run1" == raw["run"] and "M9-R1-A and M9-R1-B are not authorized" in auth["scope"]
    assert (auth["api_usd_cap"], auth["gpu_h_cap"], auth["simulator_runs_cap"]) == (0.0, 1.5, 8) and auth["plan_sha256"] == sha(D0.PLAN) == raw["plan_sha256"] == rep["plan_sha256"] and auth["protocol_sha256"] == IN.protocol()["sha256"] == raw["protocol_sha256"]
    t = raw["meter_total"]
    assert t["simulator_runs"] == 8 and t["api_usd"] == 0 and t["model_calls"] == 0 and t["not_ok"] == 0 and 0 < t["gpu_h"] <= 1.5 and raw["stopped"] == "both scores ran" and raw["order"] == ["off", "on"] and len(MT.read(d / "meter.jsonl")[0]) > 0
    assert rep["pass"] is True and len(rep["checks"]) == 24 and all(rep["checks"].values()) and rep["episode_backend"] == "official" and rep["raw_sha256"] == sha(d / "d0_raw.json")
    for c in ("off", "on"):
        rec = json.loads((d / "records" / c / f"d0_{c}.json").read_text())
        assert raw["scores"][c]["record_sha256"] == sha(d / "records" / c / f"d0_{c}.json") and rec["episode_backend"] == "official" and rec["partition"] == "adapter_diagnostics" and rec["program_sha256"] == sha(d / "program/d0.py") == raw["program_sha256"]
        assert rec["scoring_files_sha256"] == {f.name: REAL._sha(f) for f in IN.EVAL_FILES} and [x["category"] for x in rec["items"]] == ["not_inserted"] * 4 and all(x["commands"] == 21 and x["chunks"] == 17 for x in rec["items"])
    # the recorder: the same outcome with and without it, a complete trace, and its measured cost
    m = rep["measured"]["summary"]
    assert all(max(p["start_um"]) <= 10 and max(max(p[f"obs{k}_um"]) for k in (2, 4, 16, 17)) <= 200 for p in rep["recorder_off_against_on"]["pose_differences"].values())
    assert m["before_the_verdict_s"]["max"] < 0.01 and 0.5 < m["post_verdict_write_s"]["median"] < 0.7 and all(t["observations"] == 18 and t["keyframe_observations"] == D0.KEYFRAMES and sum(t["bytes"].values()) < M9.TRACE_LIMITS["episode_bytes"] for t in rep["traces"].values())
    assert all(v["ordered"] and v["within_simulation_time"] and v["s_above_15_30_60"] == [0.0, 0.0, 0.0] and v["peak_tool_force_n"] < 15 for v in rep["force_durations"].values())          # no force level was reached, and none was sought
    assert rep["f1_block"]["status"] == "ok" and all(v["declaration_check"] == "agree" and v["depth_mm"] == 0.0 and v["engaged"] is False for v in rep["f1_block"]["items"].values()) and "SEES [False, False, False, False, False, False, False, True]" in rep["sandbox_probe"]["reply"]
    # every real scorer record: force durations, the F1 block, and the estimates recomputed from the measurement
    fd, fi, ru = (json.loads((M9.DOCS / n).read_text()) for n in ("force_duration_validation.json", "feedback_integrity.json", "resource_update_d0.json"))
    c = fd["counts"]
    assert fd["pass"] is True and c["episodes"] == 336 == c["with_all_three_durations"] == c["ordered_60_30_15"] == c["valid_including_simulation_time"] == c["multiples_of_the_2_ms_tick"] and fd["violations"] == [] and fd["episodes_with_time_above_a_level"]["above_60N"] == 11
    assert fd["measurement_window_of_the_peak"]["episodes_where_the_recording_shows_more"] == 31 and c["sampled_peak_before_the_last_2_s_not_above_scorer_peak"] == 336 and "Nothing is changed" in fd["measurement_window_of_the_peak"]["meaning"]
    n = fi["counts"]
    assert fi["pass"] is True and fi["four_item_records"] == 42 == n["block_ok"] == n["block_equals_independent_reading"] == n["original_feedback_untouched_and_block_last"] and n["missing_field_cases"] == n["missing_shown_as_unavailable_never_zero"] == 2352
    assert n["no_scan_finding"] == n["no_path_seed_or_withheld_field"] == n["records"] == 56 and fi["whole_reply_chars_with_the_block"]["max"] < AS.FEEDBACK_CHARS and fi["withheld_as_decided"] == list(M9.WITHHELD) and "xy_dist_m" in M9.WITHHELD and "z_disp_m" in M9.WITHHELD
    assert "kept as accepted" in fi["residual_reconstruction_risk"]["decision"] and fi["depth_units_and_quantization"]["rows_with_depth_above_zero"] == fi["depth_units_and_quantization"]["depth_equals_25mm_minus_height_above_the_hole_bottom"] == 175
    assert ru["measured_in_d0"]["recorder_cost_after_the_verdict_s"] == m["post_verdict_write_s"] and ru["stage_b_budget_recalculation"]["provisional_cap_gpu_h"] == 12.5 and "No insertion count" in ru["stage_b_budget_recalculation"]["inputs"]
    assert ru["stage_a_feasibility"]["cap_gpu_h"] == 9.5 and ru["stage_a_feasibility"]["margin_gpu_h"] > 0 and ru["disk_correction"]["headroom_gb_under_the_guard"] > ru["disk_correction"]["needed_for_six_sessions_gb"]["traces_hard_limit"] and "not authorized" in ru["api"]
    assert [(s["position"], s["arm"]) for st in ("m9r1a", "m9r1b") for s in M9.STAGES[st]] == [(1, "f1"), (2, "f0"), (3, "f0"), (4, "f1"), (5, "f1"), (6, "f0")] and _m9r1_runs_are_only_the_authorized_a_run()      # the six-session order is as frozen; only the authorized M9-R1-A sessions have run


# ------------------------------------------------------------------ M9-R1 low-cost track: the generic model adapter, offline only
import m9_adapter as AD  # noqa: E402
import m9_adapter_qual as ADQ  # noqa: E402


def test_the_generic_adapter_reads_and_writes_three_provider_dialects_offline_and_can_send_nothing(tmp_path):
    st = ADQ.static()
    assert st["forbidden_words_in_code"] == [] and st["imports"] == ["hashlib", "json", "pathlib", "time"] and set(AD.PROFILES) == {"qwen3.8-flash", "deepseek-flash", "gemini-4-hydrogen"}          # no client library, no environment, no address
    assert sorted({p["dialect"] for p in AD.PROFILES.values()}) == sorted(AD.DIALECTS) and all(p["unverified"] for p in AD.PROFILES.values())
    for f in ("m9_r1.py", "m8_real.py", "m8_p2.py", "m8_harness.py", "m9_trace_host.py", "m9_d0.py"):
        assert "m9_adapter" not in (ROOT / f).read_text()                                                                                                          # the primary track does not know the adapter
    for name in AD.PROFILES:
        s, e, a = ADQ.synthetic(name), ADQ.errors(name, tmp_path), ADQ.accounting(name)
        assert all(v is True for k, v in s.items() if k != "request_bytes"), (name, s)
        assert all(e.values()) and len(e) >= 10, (name, e)
        assert all(v is True or isinstance(v, str) for k, v in a.items() if k != "mean_recorded_session_usd"), (name, a)
    # images in tool results: where each dialect puts them, and the fallbacks that a first live call would choose between
    img = {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": ADQ.IMAGE}}
    msgs = [{"role": "user", "content": "go"}, {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "run_python", "input": {"code": "x"}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": [{"type": "text", "text": "out"}, img]}]}]
    q = AD.build_request("qwen3.8-flash", "s", msgs, ADQ.TOOLS, 100)["body"]["messages"]
    assert [m["role"] for m in q] == ["system", "user", "assistant", "tool", "user"] and q[3] == {"role": "tool", "tool_call_id": "t1", "content": "out"} and q[4]["content"][0]["text"] == "[1 image(s) returned by tool call t1]" and q[4]["content"][1]["image_url"]["url"].endswith(ADQ.IMAGE)
    inline = AD.build_request({**AD.PROFILES["qwen3.8-flash"], "tool_images": "inline"}, "s", msgs, ADQ.TOOLS, 100)["body"]["messages"]
    assert [m["role"] for m in inline] == ["system", "user", "assistant", "tool"] and inline[3]["content"][1]["type"] == "image_url"
    g = AD.build_request("gemini-4-hydrogen", "s", msgs, ADQ.TOOLS, 100)["body"]["contents"]
    assert g[2]["parts"] == [{"functionResponse": {"name": "run_python", "response": {"output": "out"}, "parts": [{"inlineData": {"mimeType": "image/jpeg", "data": ADQ.IMAGE}}]}}]
    g2 = AD.build_request({**AD.PROFILES["gemini-4-hydrogen"], "tool_images": "following_parts"}, "s", msgs, ADQ.TOOLS, 100)["body"]["contents"]
    assert [sorted(x) for x in g2[2]["parts"]] == [["functionResponse"], ["inlineData"]] and "parts" not in g2[2]["parts"][0]["functionResponse"]
    d = AD.build_request("deepseek-flash", "s", [{"role": "user", "content": [{"type": "text", "text": "x", "cache_control": {"type": "ephemeral"}}]}, *msgs[1:]], ADQ.TOOLS, 100)["body"]
    assert "cache_control" not in json.dumps(d) and d["messages"][2]["content"][0]["content"][1] == img and d["thinking"] == {"type": "enabled"} and d["model"] == "deepseek-flash"
    # a provider part that carries a signature is sent back as it came
    r = AD.parse_response("gemini-4-hydrogen", ADQ.encode_reply("gemini-4-hydrogen", [{"type": "tool_use", "id": "t1", "name": "finish", "input": {"summary": "s"}}], "tool_use", {k: 1 for k in AD.TOKENS}, think=1), ADQ.TOOLS, serial=3)
    back = AD.build_request("gemini-4-hydrogen", "s", [{"role": "user", "content": "go"}, {"role": "assistant", "content": r.content}], ADQ.TOOLS, 100)["body"]["contents"][1]["parts"]
    assert back == [{"functionCall": {"name": "finish", "args": {"summary": "s"}}, "thoughtSignature": "sig-t1"}] and r.content[0].id == "call_3_0" and r.stop_reason == "tool_use"
    with pytest.raises(AD.AdapterError, match="names a call that is not in the conversation"):
        AD.build_request("gemini-4-hydrogen", "s", [{"role": "user", "content": [{"type": "tool_result", "tool_use_id": "nope", "content": "x"}]}], ADQ.TOOLS, 100)
    with pytest.raises(AD.AdapterError, match="cannot be represented"):
        AD.build_request("qwen3.8-flash", "s", [{"role": "user", "content": [{"type": "document", "source": {}}]}], ADQ.TOOLS, 100)
    # the stored offline qualification, the checklist and what stays unapproved
    rec, chk = json.loads(ADQ.RECORD.read_text()), json.loads((M9.DOCS / "provider_qualification_checklist.json").read_text())
    assert rec["pass"] is True and rec["status"].startswith("OFFLINE ONLY") and all(p["pass"] and p["recorded_sessions"]["sessions"] == 8 and p["recorded_sessions"]["assistant_turns"] == 100 and p["recorded_sessions"]["turns_not_read_back_exactly"] == 0
                                                                                   and p["recorded_sessions"]["malformed_requests"] == 0 and p["session_through_the_unchanged_harness"]["pass"] for p in rec["profiles"].values())
    assert chk["status"].startswith("CHECKLIST ONLY") and "unapproved" in chk["status"] and set(chk["claims_that_remain_unverified"]) == {"model_availability", "prices", "image_tool_result_compatibility", "data_retention", "training_data_usage", "behaviour"}
    assert "ONLY" in json.loads((M9.DOCS / "lowcost_pilot_proposal.json").read_text())["status"] and B.scan_obj(chk) == [] and B.scan_obj(rec) == []


def test_a_scripted_session_runs_through_the_unchanged_harness_with_the_adapter_in_each_dialect(tmp_path):
    for name in AD.PROFILES:
        x = ADQ.session(name, tmp_path)
        assert x["pass"] and x["end"] == "finished by the agent" and x["versions_saved"] == 1 and x["tool_results_reached_the_model_side"] == ["run_python", "save_program"] and x["sandbox_output_in_the_second_request"], (name, x)
        assert x["usage_account"] == [AD.ACCOUNT] and x["priced"] and x["harness_tools_offered"] == 5 and not (tmp_path / name / "provider_usage.jsonl").exists()                # its own usage log, never the primary one


# ---------------------------------------------------------------- M9-C1: provider compatibility qualification, prepared and gated (no provider is contacted)
import m9_c1 as C1  # noqa: E402


def _c1_auth(tmp_path, monkeypatch, **over):
    """A test authorization and credential stand-in in a temporary place; the real paths are never written."""
    auth, cred = tmp_path / "c1_authorization.json", tmp_path / "cred.env"
    cred.write_text("placeholder\n")
    cred.chmod(0o600)
    monkeypatch.setattr(C1, "AUTH", auth)
    monkeypatch.setattr(C1, "CRED_FILE", cred)
    p = C1.plan()
    a = {"id": "SCALE001-M9-C1", "run": "t_run", "provider": p["provider"], "model": p["model"], "ceiling_usd": 0.25, "ceiling_requests": 16, "billing": "free_quota_with_free_quota_only_switched_on",
         "user_confirmations": {k: True for k in C1.CONFIRMATIONS}, "plan_sha256": hashlib.sha256(C1.PLAN.read_bytes()).hexdigest(), "fixtures_sha256": p["fixtures_sha256"], **over}
    auth.write_text(json.dumps(a))
    return {C1.KEY_VAR: "x", C1.WORKSPACE_VAR: "w"}, C1.verified()["read_on"]


def test_m9c1_is_prepared_and_not_executed_and_refuses_without_every_prerequisite(tmp_path, monkeypatch):
    assert not C1.AUTH.exists() and not list(C1.DOCS.glob("*authorization*")) and not [d for d in C1.DOCS.iterdir() if d.is_dir() and d.name != "__pycache__"]     # no authorization, no run
    status = json.loads((C1.DOCS / "c1_status.json").read_text())
    assert status["outcome"].startswith("PREPARED, NOT EXECUTED") and {x["outcome"] for x in status["compatibility_test_outcomes"].values()} == {"not_executed"} and status["usage_and_cost_ledger"]["alternative_provider_account"]["requests"] == 0
    assert C1.gate("c1_run1", env={})[0].startswith("no authorization record")
    assert subprocess.run([sys.executable, str(ROOT / "m9_c1.py"), "run", "c1_run1"], capture_output=True, cwd=ROOT, env=B.scrub_env()).returncode == 2
    env, day = _c1_auth(tmp_path, monkeypatch)
    assert C1.gate("t_run", env=env, today=day) == []                          # the complete case, so that each refusal below is the one thing missing
    assert any("read again on the day" in w for w in C1.gate("t_run", env=env, today="2099-01-01"))
    assert any("not in this process" in w for w in C1.gate("t_run", env={}, today=day))
    assert any("primary-provider credential" in w for w in C1.gate("t_run", env={**env, "ANTHROPIC_API_KEY": "x"}, today=day))
    C1.CRED_FILE.chmod(0o644)
    assert any("readable by others" in w for w in C1.gate("t_run", env=env, today=day))
    for over, word in (({"ceiling_usd": 0.26}, "ceilings"), ({"ceiling_requests": 17}, "ceilings"), ({"ceiling_usd": 0.01}, "does not fit"), ({"billing": "pay_as_you_go"}, "paid billing"), ({"model": "qwen3.7-plus"}, "'model'"),
                       ({"fixtures_sha256": "0" * 64}, "'fixtures_sha256'"), ({"user_confirmations": {k: True for k in C1.CONFIRMATIONS[:3]}}, "has not confirmed")):
        env, day = _c1_auth(tmp_path, monkeypatch, **over)
        assert any(word in w for w in C1.gate("t_run", env=env, today=day)), over
    src = (ROOT / "m9_c1.py").read_text()
    assert src.count("import urllib") == 2 and src.index("import urllib") > src.index("def live_transport") and "anthropic" not in src.replace("ANTHROPIC", "").lower()   # only the gated transport can open a connection


def test_m9c1_plan_and_fixtures_are_synthetic_stored_and_reserved_inside_the_conditional_ceilings():
    assert subprocess.run([sys.executable, str(ROOT / "m9_c1.py"), "plan", "--check"], capture_output=True, cwd=ROOT).returncode == 0
    assert subprocess.run([sys.executable, str(ROOT / "m9_c1.py"), "rehearse", "--check"], capture_output=True, cwd=ROOT).returncode == 0
    p, f, v = C1.plan(), C1.fixtures(), C1.verified()
    assert p["fits"] and p["largest_possible_requests"] <= 16 and p["aggregate_reservation_usd"] <= 0.25 and p["opus_usd"] == 0.0 and p["simulator_episodes"] == 0 and [t["test"] for t in p["tests"]] == list("12345678")
    assert v["model"] == "qwen3.8-flash" and v["endpoint"]["chat_completions"].startswith("https://{WorkspaceId}.ap-southeast-1.") and v["price_usd_per_million_tokens"] == {"input": 0.15, "output": 0.47, "cache_read": 0.016}
    assert all(r["output_limit"] == C1.LIMITS[r["label"]][0] and r["reservation_usd"] >= 2 * (r["output_limit"] + r["reasoning_budget"]) * 0.47 / 1e6 for r in p["requests"])
    assert B.scan_obj({k: f[k] for k in ("system", "tools", "texts")}) == []                                                    # nothing privileged, protected or credential-shaped in what would be sent
    text = json.dumps({k: f[k] for k in ("system", "tools", "texts")}).lower()                                                  # the transmitted text (the pictures are four plain colours)
    assert not any(w in text for w in ("scale001", "insertion", "peg", "robosuite", "/home/", "claude", "anthropic", "seed"))
    for g, cells in C1.GRIDS.items():
        raw = C1.png(cells)
        assert raw[:8] == b"\x89PNG\r\n\x1a\n" and hashlib.sha256(raw).hexdigest() == f["pictures"][g]["png_sha256"] and len(set(cells)) == 4


def test_m9c1_runner_classifies_without_rewriting_and_stops_on_ambiguity(tmp_path):
    v = C1.verified()
    box = lambda code: {"returncode": 0, "stdout": "C1-PROGRAM-OK"}  # noqa: E731
    ok = C1.execute(v, C1.StandIn("native_images_accepted"), tmp_path / "a", C1.sandboxed)                               # the generated module really runs in the existing sandbox
    assert {x["outcome"] for x in ok["tests"].values()} == {"passed"} and ok["requests_sent"] == 13 and ok["first_answered_request_checkpoint"]["passed"] and ok["accounting"]["charged_usd_at_list_price"] < 0.01
    rows = [json.loads(x) for x in (tmp_path / "a" / "requests.jsonl").read_text().splitlines()]
    assert sum(r.get("event") == "reply" for r in rows) == 13 and all(r["request_body"]["model"] == "qwen3.8-flash" and "max_completion_tokens" in r["request_body"] and "max_tokens" not in r["request_body"] for r in rows if "request_body" in r)
    assert all(r["request_body"]["enable_thinking"] is (C1.LIMITS[r["label"]][1] > 0) for r in rows if "request_body" in r)
    refused = C1.execute(v, C1.StandIn("native_images_refused"), tmp_path / "b", box)["tests"]["5"]
    assert refused["outcome"] == "unsupported" and refused["evidence"]["adaptation"]["preserves_observation_and_tool_semantics"] and "not native support" in refused["evidence"]["adaptation"]["reading"]   # the adaptation never turns into a pass
    stream = C1.execute(v, C1.StandIn("reasoning_needs_stream"), tmp_path / "c", box)
    assert stream["planned_repeats_used"] == 1 and stream["requests_sent"] == 14 and stream["tests"]["6"]["outcome"] == "passed" and stream["reasoning_requests_streamed"]

    class Faulty(C1.StandIn):
        def __init__(self, at, how):
            super().__init__("native_images_accepted")
            self.at, self.how = at, how

        def __call__(self, body, label):
            if label != self.at:
                return super().__call__(body, label)
            self.seen.append((label, body))
            if self.how == "timeout":
                raise TimeoutError("no reply")
            if type(self.how) is int:
                return self.how, json.dumps({"error": {"code": "x"}})
            full = self.body_for(label, body["model"])
            if self.how == "usage":
                full["usage"]["mystery_tokens"] = 7
            elif self.how == "model":
                full["model"] = "another-model"
            elif self.how == "blind":
                full["choices"][0]["message"]["content"] = "I cannot see any picture."
            elif self.how == "cache":
                full["usage"]["prompt_tokens_details"]["cache_creation_input_tokens"] = 50
            return 200, json.dumps(full)
    for i, (at, how, word) in enumerate((("4_image_in_request", "timeout", "billing unknown"), ("1_basic", "usage", "cannot be priced"), ("2_tool_call", "model", "unusable reply"), ("3_text_tool_result", 403, "error reply 403"),
                                         ("6a_history_first_call", 500, "error reply 500"), ("2_tool_call", "cache", "cannot be priced"))):
        s = Faulty(at, how)
        rep = C1.execute(v, s, tmp_path / f"f{i}", box)
        n = at[0]
        assert rep["stopped"]["in_test"] == n and word in rep["stopped"]["why"] and rep["tests"][n]["outcome"] == "inconclusive", (how, rep["stopped"])
        assert all(rep["tests"][m]["outcome"] == "not_executed" for m in "12345678" if m > n) and [x for x, _ in s.seen].count(at) == 1                     # nothing after the stop, nothing repeated
        if how in ("timeout", "model"):
            assert rep["ledger"][-1]["charged_usd"] == rep["ledger"][-1].get("reservation_usd", rep["ledger"][-1]["charged_usd"]) > 0                        # unknown billing is charged at the reservation
    blind = C1.execute(v, Faulty("5a_image_in_tool_result_native", "blind"), tmp_path / "g", box)["tests"]["5"]
    assert blind["outcome"] == "failed" and blind["evidence"]["native_image_in_the_tool_message"]["accepted"]                                                # accepted but not seen is a failure, not support
    capped = C1.execute(v, C1.StandIn("native_images_accepted"), tmp_path / "h", box, ceiling_requests=5)
    assert capped["requests_sent"] == 5 and "ceiling" in capped["stopped"]["why"] and sum(1 for _ in open(tmp_path / "h" / "requests.jsonl")) == 6        # five requests and the checkpoint line: the sixth is never sent


def test_the_adapter_corrections_for_the_documented_qwen_usage_fields_and_request_options():
    u = {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120, "prompt_tokens_details": {"cached_tokens": 10, "text_tokens": 34, "image_tokens": 66, "video_tokens": 0, "cache_creation": {"ephemeral_5m_input_tokens": 0}, "cache_creation_input_tokens": 0},
         "completion_tokens_details": {"reasoning_tokens": 5, "text_tokens": 20}}
    mapped, think, why = AD.map_usage("openai_chat", u)
    assert why == [] and think == 5 and mapped == {"input_tokens": 90, "output_tokens": 20, "cache_read_input_tokens": 10, "cache_creation_input_tokens": 0}
    assert AD.map_usage("openai_chat", {**u, "prompt_tokens_details": {**u["prompt_tokens_details"], "cache_creation_input_tokens": 9}})[2] and AD.map_usage("openai_chat", {**u, "prompt_tokens_details": {"cached_tokens": 0, "novel": 1}})[2]
    p = {**AD.PROFILES["qwen3.8-flash"], "output_cap_field": "max_completion_tokens", "request_options": {"enable_thinking": False}}
    body = AD.build_request(p, "s", [{"role": "user", "content": "hi"}], None, 64)["body"]
    assert body["enable_thinking"] is False and body["max_completion_tokens"] == 64 and "request_options" not in AD.build_request("qwen3.8-flash", "s", [{"role": "user", "content": "hi"}], None, 64)["body"]
