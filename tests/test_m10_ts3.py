"""SCALE001-M10 turn_switch S3 preparation (turn 86): plans, frozen candidate, decision rule, guards, refusal, client,
launcher and metrics on synthetic records. CPU only; no simulator, no GPU, no model request."""
import ast
import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import m10_acq as ACQ  # noqa: E402
import m10_ts3 as S3  # noqa: E402
import m10_ts_s1 as TS  # noqa: E402


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ------------------------------------------------------------------ seeds and plans
def test_all_forty_reserved_seeds_each_once_per_arm_in_abba_blocks():
    assert S3.SEEDS == list(range(14100, 14140))
    assert [s for b in S3.BLOCKS for s in b] == S3.SEEDS and all(len(b) == 10 for b in S3.BLOCKS)
    assert sorted(S3.ORDER) == sorted([(a, b) for a in "AB" for b in range(4)])
    for b in range(4):                                        # each block's two launches are adjacent
        i = [k for k, x in enumerate(S3.ORDER) if x[1] == b]
        assert i[1] - i[0] == 1
    for arm in "AB":
        assert sorted(p["env_seed"] for a, b in S3.ORDER if a == arm for p in S3.plans(a, b)) == S3.SEEDS
    assert len({S3.label(a, b) for a, b in S3.ORDER}) == 8


def test_arms_differ_only_in_the_program():
    for b in range(4):
        for x, y in zip(S3.plans("A", b), S3.plans("B", b)):
            assert {k: v for k, v in x.items() if k not in ("capability", "ts")} == {k: v for k, v in y.items() if k not in ("capability", "ts")}
            assert x["capability"] == str(S3.ABSTAIN) and y["capability"] == str(S3.V3)
            assert x["ts"] == {"stage": "S3", "rule": "m10ts/1", "arm": "A"} and y["ts"]["arm"] == "B"
            assert x["calling"] == "m10ho" and x["arm"] == "F" and x["policy_seed"] == 0 and "replay" not in x and "budget_after_trigger" not in x


def test_reserved_seeds_appear_in_no_agent_folder_or_development_file():
    for p in (ROOT / "docs/scale001/m10/turn_switch/s2/agent_instructions.txt", ROOT / "docs/scale001/m10/turn_switch/instructions_ts_s1.json"):
        t = p.read_text()
        assert not any(str(s) in t for s in S3.SEEDS)


# ------------------------------------------------------------------ frozen candidate
def test_frozen_v3_is_the_submitted_version_and_its_provenance_reproduces_it():
    rec = json.loads(S3.FROZEN.read_text())
    assert sha(S3.V3) == S3.V3_SHA256 == rec["sha256"] == sha(ROOT / "docs/scale001/m10/turn_switch/s2/session/programs/v3.py")
    ed = json.loads((S3.CAND / "v3.edits.json").read_text())
    new, bad = ACQ.apply_edits((S3.CAND / "v2.py").read_text(), ed["edits"])
    assert not bad and hashlib.sha256(new.encode()).hexdigest() == S3.V3_SHA256
    assert rec["provenance"]["base"]["sha256"] == sha(S3.CAND / "v2.py") and rec["provenance"]["agent_submitted"] is True
    assert rec["dependencies"]["imports"] == ["math", "numpy", "scale001_m3_kin"]
    assert all(sha(ROOT / f) == h for f, h in rec["dependencies"]["files_sha256"].items())
    assert rec["execution"]["total_calls_max"] == 6 and rec["execution"]["physical_calls_max"] == 2
    assert "not promoted" in rec["status"]


def test_freeze_refuses_a_second_write():
    with pytest.raises(SystemExit):
        S3.freeze_v3()


# ------------------------------------------------------------------ decision rule
def test_wilson_and_exact_mcnemar():
    lo, hi = S3.wilson(7, 10)
    assert abs(lo - 0.3968) < 1e-3 and abs(hi - 0.8922) < 1e-3
    assert S3.mcnemar_exact(7, 0) == 2 / 128 and S3.mcnemar_exact(0, 7) == 2 / 128
    assert abs(S3.mcnemar_exact(6, 2) - 0.2890625) < 1e-12 and S3.mcnemar_exact(0, 0) == 1.0 and S3.mcnemar_exact(3, 3) == 1.0


def test_newcombe_interval_contains_the_estimate_and_is_antisymmetric():
    for a, b, c, d in ((20, 2, 7, 11), (25, 0, 0, 15), (10, 5, 1, 24), (0, 0, 40, 0)):
        n = a + b + c + d
        lo, hi = S3.newcombe_paired(a, b, c, d)
        t = (c - b) / n
        assert -1 <= lo <= t <= hi <= 1
        lo2, hi2 = S3.newcombe_paired(a, c, b, d)
        assert abs(lo + hi2) < 1e-12 and abs(hi + lo2) < 1e-12
    lo, hi = S3.newcombe_paired(25, 0, 0, 15)
    assert lo < 0 < hi and hi - lo < 0.2


def _pairs(gain, loss, kept=20, invalid=0):
    seeds = iter(S3.SEEDS)
    out = [{"seed": next(seeds), "valid": True, "a": False, "b": True} for _ in range(gain)]
    out += [{"seed": next(seeds), "valid": True, "a": True, "b": False} for _ in range(loss)]
    out += [{"seed": next(seeds), "valid": True, "a": True, "b": True} for _ in range(kept)]
    rest = 40 - len(out)
    out += [{"seed": next(seeds), "valid": k >= invalid, "a": False, "b": False} for k in range(rest)]
    return out


def test_decision_categories():
    assert S3.decision(_pairs(7, 0))["category"] == "improvement_supported"
    assert S3.decision(_pairs(6, 2))["category"] == "no_distinguishable_net_change"
    assert S3.decision(_pairs(0, 7))["category"] == "harm_supported"
    r = S3.decision(_pairs(7, 0, invalid=1))
    assert r["category"] == "incomplete" and r["valid_pairs"] == 39 and len(r["invalid_pairs"]) == 1
    r = S3.decision(_pairs(5, 1))
    assert (r["gained"], r["lost"], r["kept"], r["persistent_failures"]) == (5, 1, 20, 14) and r["success"] == {"A": 21, "B": 25} and r["net"] == 4


# ------------------------------------------------------------------ guards, refusal, resources
def test_guard_order_and_refusals():
    ok = dict(used_s=0, need_s=3300, footprint_gb=43.9, free_gb=26.0, storage_gb=0.0, need_gb=0.086, busy=None, libs_ok=True)
    assert S3.guard(**ok) is None
    assert S3.guard(**{**ok, "used_s": 8 * 3600 - 100}).startswith("GPU limit")
    assert S3.guard(**{**ok, "footprint_gb": 44.6}).startswith("disk guard")
    assert S3.guard(**{**ok, "storage_gb": 0.65}).startswith("storage limit")
    assert S3.guard(**{**ok, "libs_ok": False}).startswith("GPU libraries")
    assert S3.guard(**{**ok, "busy": "simulator busy"}) == "simulator busy"


def test_resource_estimates_fit_the_caps():
    e = S3.estimates()
    assert e["episodes"] == 80 and e["launches"] == 8
    assert e["gpu_h"]["worst"] <= S3.GPU_CAP_H and e["storage_gb"]["worst"] <= S3.STORAGE_CAP_GB and e["wall_h"]["worst"] <= S3.WALL_CAP_H
    assert S3.launch_worst_s() < 5400 - TS.EP_WORST_S                      # every launch ends before the client timeout
    # the storage model upper-bounds the measured S1 and S2 launches (episodes, steps, bytes)
    for n, steps, gb in ((20, 10130, 0.0492), (8, 7834, 0.0526), (5, 2698, 0.0216), (13, 11173, 0.0680), (13, 7303, 0.0479), (13, 6789, 0.0451)):
        assert n * S3.GB_EP + steps * S3.GB_STEP >= gb


def test_refusal_without_authorization_and_runs_once(tmp_path, monkeypatch):
    monkeypatch.setattr(S3, "AUTH", tmp_path / "none.json")
    assert S3.refusal() == "no S3 authorization from the user"
    with pytest.raises(SystemExit):
        S3.run()
    monkeypatch.setattr(S3, "manifest", lambda: {"m": 1})
    (tmp_path / "a.json").write_text(json.dumps({"authorized": True, "authorized_by": "user (test)", "manifest": {"m": 2}}))
    monkeypatch.setattr(S3, "AUTH", tmp_path / "a.json")
    assert S3.refusal() == "the authorization is for different files or limits"
    (tmp_path / "a.json").write_text(json.dumps({"authorized": True, "authorized_by": "user (test)", "manifest": {"m": 1}}))
    monkeypatch.setattr(S3, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(S3, "RUN_RECORD", tmp_path / "run.json")
    monkeypatch.setattr(S3, "INSTR", tmp_path / "instr.json")
    assert S3.refusal() is None
    (tmp_path / "runs" / "ts3_A1").mkdir(parents=True)
    assert "runs once" in S3.refusal()


def test_an_unexpected_error_is_recorded_and_never_reported_as_complete(tmp_path, monkeypatch):
    """Turn 88 self-review: the generator's subprocess timeout is not a SystemExit; the run record must say so and launch nothing."""
    import subprocess
    import types

    def gen(seeds, tag):
        raise subprocess.TimeoutExpired(["docker", "run"], 3000)

    launched = []
    V = types.SimpleNamespace(CLIENT_TIMEOUT_S=5400, V3=None, _generate=gen, run_process=lambda *a: launched.append(a))
    monkeypatch.setattr(S3, "refusal", lambda: None)
    monkeypatch.setattr(S3, "configure", lambda: V)
    monkeypatch.setattr(S3, "_measure", lambda: (0.0, 43.751, 26.4, 0.0, None, True))
    monkeypatch.setattr(S3, "gpu_used_s", lambda: 0.0)
    for k, v in {"RUNS": tmp_path / "runs", "WORK": tmp_path / "w", "RUN_RECORD": tmp_path / "w/run.json", "INSTR": tmp_path / "instr.json"}.items():
        monkeypatch.setattr(S3, k, v)
    with pytest.raises(subprocess.TimeoutExpired):
        S3.run()
    rec = json.loads((tmp_path / "w/run.json").read_text())
    assert rec["end"].startswith("stopped by an error: TimeoutExpired") and not launched


def test_manifest_binds_files_plans_and_rule():
    m = S3.manifest()
    assert "missing" not in m["files_sha256"].values() and m["arms"]["B"]["sha256"] == S3.V3_SHA256
    assert m["seeds"] == S3.SEEDS and m["order"] == ["ts3_A1", "ts3_B1", "ts3_B2", "ts3_A2", "ts3_A3", "ts3_B3", "ts3_B4", "ts3_A4"]
    assert m["caps"]["replacement_seeds"] == 0 and m["caps"]["api_usd"] == 0 and m["decision_rule"]["alpha"] == 0.05
    assert m == S3.manifest()


# ------------------------------------------------------------------ client and launcher
def test_client_adds_only_the_S3_stage():
    t = ast.parse((ROOT / "m10_ts3_client.py").read_text())
    assigns = [n for n in t.body if isinstance(n, ast.Assign)]
    assert [ast.unparse(n) for n in assigns] == ["T2.STAGES = T2.STAGES + ('S3',)", "REC = T2.REC"]


def test_launcher_is_the_s2_launcher_except_header_and_client():
    a = (ROOT / "docs/scale001/m10/turn_switch/s2/run_ts2.sh").read_text().splitlines()
    b = S3.LAUNCHER.read_text().splitlines()
    assert b[0] == a[0] and b[1].startswith("# SCALE001-M10 turn_switch S3") and len(b) == len(a) + 1
    diff = [(x, y) for x, y in zip(a[1:], b[2:]) if x != y]
    assert len(diff) == 1 and diff[0][1] == diff[0][0].replace("m10_ts2_client.py", "m10_ts3_client.py")


# ------------------------------------------------------------------ turn 90: effective launch configuration (attempt-1 defect)
PY = ROOT.parent / "external/scale001/policy-venv/bin/python"
ENV = {**{k: v for k, v in __import__("os").environ.items() if not k.startswith("ANTHROPIC")}, "CUDA_VISIBLE_DEVICES": ""}


def _effective(tmp_path, entry, *fail):
    """tests/m10_ts3_effective_drive.py: the REAL configure() and _measure() (real library check) through run(), run_attempt2() or
    run_attempt3(); only the container-starting driver functions are recorders."""
    import subprocess
    p = subprocess.run([str(PY), "-B", str(ROOT / "tests/m10_ts3_effective_drive.py"), str(tmp_path), entry, *fail], capture_output=True, text=True,
                       timeout=600, cwd=str(ROOT), env=ENV)
    assert p.returncode == 0, p.stderr[-2000:]
    return json.loads(p.stdout.strip().splitlines()[-1])


def _assert_effective(r, labels, used0):
    seen, launches = r["seen"], [s for s in r["seen"] if s["kind"] == "launch"]
    assert r["log"]["end"] == "complete" and [s["label"] for s in launches] == labels, r["log"]
    for s in seen:                                                   # every boundary: generator (attempt 1 only) and each launch
        assert s["INSTR"] == r["instr"], s
        assert s["LAUNCHER"] == r["launcher"] == str(S3.LAUNCHER) and s["client_ts3"], s
        assert s["LEDGER"] == s["DRV_LEDGER"] == r["ledger"] and s["CAP_S"] == s["DRV_CAP_S"] == S3.GPU_CAP_H * 3600, s
    used = used0
    for s, (arm, b) in zip(launches, S3.ORDER):
        assert s["program"] == str(S3.PROGRAM[arm]) and s["plan_programs"] == [s["program"]], s
        assert s["program_sha256"] == (S3.V3_SHA256 if arm == "B" else sha(S3.ABSTAIN)), s
        assert s["seeds"] == S3.BLOCKS[b], s
        assert s["used_s"] == used and s["timeout_s"] == min(5400, S3.GPU_CAP_H * 3600 - used), s
        used += 3000.0
    assert not r["s1_ledger_written"], "resource accounting reverted to S1's ledger"
    assert r["s3_ledger_s"] == used


def test_attempt1_run_effective_configuration_at_every_launch(tmp_path):
    """Reproduces the attempt-1 defect: the library check inside _measure() reset the driver to S1's instructions, launcher,
    ledger and GPU cap after configure(). Must fail on the code of 77a81fa and pass after the correction."""
    r = _effective(tmp_path, "run")
    assert [s["kind"] for s in r["seen"]].count("instructions") == 1
    _assert_effective(r, [S3.label(a, b) for a, b in S3.ORDER], 700.0)


def test_attempt2_effective_configuration_at_every_launch_and_attempt1_counted(tmp_path):
    """Attempt 2 through the same real configure()/_measure() path: no generator, attempt 1's instruction file, new labels in the
    frozen order, attempt 1's exact 886.0 ledger seconds counted against the 8.0 h cap."""
    r = _effective(tmp_path, "run_attempt2")
    assert "instructions" not in [s["kind"] for s in r["seen"]] and r["instr"] == str(S3.INSTR)
    a1 = sum(e["wall_s"] for e in S3.attempt1_ledger())
    assert a1 == 886.0
    _assert_effective(r, [S3.label(a, b, 2) for a, b in S3.ORDER], a1)


def test_attempt2_reuses_attempt1_instructions_and_attempt1_left_no_outcome():
    ins = S3.instructions_check()
    assert ins["ok"] and ins["sha256"] == S3.INSTR_SHA256 and ins["pairs"] == 40
    a1 = S3.attempt1_check()
    assert a1["ok"], a1


def test_attempt2_manifest_changes_only_labels_and_attempt_bookkeeping():
    m1, m2 = S3.manifest(), S3.manifest_attempt2()
    assert list(m1["plans"].values()) == list(m2["plans"].values())
    assert m2["order"] == ["ts3r2_A1", "ts3r2_B1", "ts3r2_B2", "ts3r2_A2", "ts3r2_A3", "ts3r2_B3", "ts3r2_B4", "ts3r2_A4"]
    assert not set(m2["order"]) & set(m1["order"])
    for k in ("seeds", "blocks", "arms", "episode_steps", "calling", "policy", "decision_rule", "modules_sha256", "task"):
        assert m1[k] == m2[k], k
    assert m2["remaining"]["gpu_s"] == 28800 - 886.0 and m2["caps"]["instruction_runs"] == 0
    assert {k: v for k, v in m2["caps"].items() if k in m1["caps"] and k != "instruction_runs"} == {k: v for k, v in m1["caps"].items() if k != "instruction_runs"}


def test_attempt2_ledger_carryover_is_written_once_and_refusals(tmp_path, monkeypatch):
    monkeypatch.setattr(S3, "WORK", tmp_path)
    monkeypatch.setattr(S3, "LEDGER", tmp_path / "l.jsonl")
    r = S3.prepare_attempt2()
    assert r["gpu_s"] == 886.0 and S3.TS.jl(tmp_path / "l.jsonl") == S3.attempt1_ledger()
    assert S3.prepare_attempt2()["already"]
    (tmp_path / "l.jsonl").write_text('{"label": "x", "wall_s": 1.0}\n')
    with pytest.raises(SystemExit):
        S3.prepare_attempt2()
    monkeypatch.setattr(S3, "AUTH2", tmp_path / "none.json")
    assert S3.refusal_attempt2() == "no S3 attempt-2 authorization from the user"
    with pytest.raises(SystemExit):
        S3.run_attempt2()
    monkeypatch.setattr(S3, "manifest_attempt2", lambda: {"m": 1})
    (tmp_path / "a.json").write_text(json.dumps({"authorized": True, "authorized_by": "user (test)", "manifest": {"m": 1}}))
    monkeypatch.setattr(S3, "AUTH2", tmp_path / "a.json")
    monkeypatch.setattr(S3, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(S3, "RUN_RECORD2", tmp_path / "run2.json")
    assert "does not hold exactly attempt 1" in S3.refusal_attempt2() or "attempt 1" in S3.refusal_attempt2()
    S3.LEDGER.write_text("".join(json.dumps(e) + "\n" for e in S3.attempt1_ledger()))
    monkeypatch.setattr(S3, "attempt1_check", lambda: {"ok": True})
    assert S3.refusal_attempt2() is None
    (tmp_path / "runs" / "ts3r2_A1").mkdir(parents=True)
    assert "runs once" in S3.refusal_attempt2()


# ------------------------------------------------------------------ turn 92 finding, kept for attempt 2 (attempt 3: tests/test_m10_ts3_remediation.py)
def test_the_attempt2_no_retry_rule_misses_a_crash_in_the_last_episode(tmp_path, monkeypatch):
    """The defect the attempt-2 diagnosis exposed (turn 92): attempts 1-2's no-retry rule counts an episode closed by an evaluator
    exit as recorded, so a crash in a launch's 10th episode passes unnoticed. Attempts 1-2 are historical and keep their rule;
    attempt 3 validates every outcome (m10_ts3_outcome.py)."""
    import types
    monkeypatch.setattr(S3, "RUNS", tmp_path)
    monkeypatch.setattr(S3, "_measure", lambda *a: (0.0, 43.751, 26.4, 0.0, None, True))

    def run_process(lab, plan, timeout_s, kind):
        rec = tmp_path / lab / "record"
        rec.mkdir(parents=True)
        rows = [{"episode": i, "seed": p["env_seed"], "closed_by": "truncated" if i < 9 else "evaluator exit", "steps": 1200 if i < 9 else 23,
                 "success_signal_seen": False, "capability": {"invocations": [], "steps_under_capability": 0}} for i, p in enumerate(plan)]
        (rec / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        return 100.0, 0, {"container_removed": True, "clients_left": []}

    log = {"end": "complete", "steps": []}
    S3._launches(types.SimpleNamespace(CLIENT_TIMEOUT_S=5400, V3=None, run_process=run_process), log, 2)
    assert log["end"] == "complete" and len(log["steps"]) == 8          # the gap: 10 of 10 "recorded", one of them a crash
