"""SCALE001-M3 targeted regression tests: spending enforcement, coder adapter (static check, pre-call bound, one session,
credential separation), action validation, sandbox isolation, kinematics. Parts that need numpy run in the policy
environment as subprocesses (the project .venv has no numpy); they are skipped if that environment is absent."""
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
sys.path.insert(0, str(ROOT / "src"))
POLICY_PY = Path("/home/user/workspace/robot_policy/external/scale001/policy-venv/bin/python")
needs_policy_env = pytest.mark.skipif(not POLICY_PY.exists(), reason="policy environment not present")


def _budget(tmp_path, cap=10.0, status="open"):
    b = tmp_path / "budget.json"
    b.write_text(json.dumps({"campaign_cap_usd": cap, "campaign_status": status, "ceilings_usd": {"SCALE001M3": cap}, "historical_ceilings_usd": {"SCALE001M3": cap}}))
    return b, tmp_path / "ledger.json"


def test_m3_budget_guard_cap_and_closure(tmp_path):
    import campaign_budget as cb
    import ag005_coder as C5
    b, l = _budget(tmp_path)
    assert cb.authorize("SCALE001M3", 10.0, ledger=l, budget=b)["remaining_usd"] == 10.0
    with pytest.raises(SystemExit):
        cb.authorize("SCALE001M3", 10.01, ledger=l, budget=b)
    with pytest.raises(SystemExit):
        cb.authorize("AG006", 0.01, ledger=l, budget=b)                  # no ceiling for any other experiment
    C5.record_cost(l, "SCALE001M3 M3-B capability acquisition session", 3.5, tmp_path, {"usage": {}, "turns": 1, "end": "x"})
    with pytest.raises(SystemExit):
        cb.authorize("SCALE001M3", 7.0, ledger=l, budget=b)
    b2, _ = _budget(tmp_path / "c" if (tmp_path / "c").mkdir() is None else tmp_path, status="closed")
    with pytest.raises(SystemExit):
        cb.authorize("SCALE001M3", 1.0, ledger=l, budget=b2)


def test_real_m3_budget_file_is_consistent_and_november_untouched():
    import campaign_budget as cb
    a = cb.audit(ledger=ROOT / "traces/scale001_m3/ledger.json", budget=ROOT / "docs/scale001/m3/budget.json")
    assert a["violations"] == [] and a["campaign_cap_usd"] == 10.0
    nov = json.loads((ROOT / "docs/agent_campaign/budget.json").read_text())
    assert nov["campaign_status"] == "closed" and nov["ceilings_usd"] == {}


def test_static_check():
    import scale001_m3_coder as M
    assert M.static_check("import numpy as np\nimport scale001_m3_kin\nclass RecoveryCapability:\n    pass\n") == []
    assert any("socket" in x for x in M.static_check("import socket\nclass RecoveryCapability: pass\n"))
    assert any("os" in x for x in M.static_check("from os import path\nclass RecoveryCapability: pass\n"))
    assert any("relative" in x or "None" in x or "not allowed" in x for x in M.static_check("from . import x\nclass RecoveryCapability: pass\n"))
    assert M.static_check("x = 1\n") == ["no top-level class RecoveryCapability"]
    assert M.static_check("def (:\n")[0].startswith("syntax error")


def test_cost_bound_is_pessimistic_and_prices_cache_expiry():
    import scale001_m3_coder as M
    from robot_agent.coding_agent import estimate_cost
    cfg = {"model": "claude-opus-5-5", "max_tokens": 24000}
    msgs = [{"role": "user", "content": "x" * 25000}, {"role": "user", "content": [{"type": "image", "source": {"type": "base64", "data": "A" * 400000}}]}]
    b_cold, toks = M.cost_bound(cfg, "s" * 2500, msgs, M.TOOLS, None)
    assert 11000 < toks < 13500                                        # 10k text tokens + one image ceiling, base64 not counted as text
    worst_real = estimate_cost("claude-opus-5-5", {"cache_creation_input_tokens": int(toks * 0.99), "output_tokens": 24000})
    assert b_cold >= worst_real
    warm, _ = M.cost_bound(cfg, "s" * 2500, msgs, M.TOOLS, {"tokens": toks, "t": time.time()})
    stale, _ = M.cost_bound(cfg, "s" * 2500, msgs, M.TOOLS, {"tokens": toks, "t": time.time() - M.GAP_S - 1})
    assert warm < stale == pytest.approx(b_cold)


class _Host:
    def __call__(self, op, **kw):
        if op == "bounds":
            return {"bounds": {"invocation_steps": 300, "max_chunk": 50, "lo": [0] * 14, "hi": [1] * 14, "max_arm_step_rad": 0.25, "min_tcp_z_m": 0.745, "call_timeout_s": 30.0,
                               "invocation_compute_s": 240.0, "max_invocations": 2}}
        raise AssertionError(op)

    def close(self):
        pass


def test_precall_guard_stops_before_a_request_that_might_not_fit(tmp_path):
    import scale001_m3_coder as M
    calls = []

    def step(system, messages, tools):
        calls.append(1)
        r = M.C1.fake_response(("tool", "save_program", {"code": "class RecoveryCapability: pass\n"}))
        r.usage = SimpleNamespace(input_tokens=3000, output_tokens=20000, cache_read_input_tokens=0, cache_creation_input_tokens=0)   # $0.412 per turn
        return r
    syn = M.Synthesis(tmp_path / "run", model_step=step, host=_Host(), max_cost_usd=1.5)
    out = syn.autonomous()
    assert out["end"].startswith("cost limit (projected)")
    assert len(calls) == 3 and syn.cost <= 1.5                          # a fourth request might not have fit
    assert all(g["actual"] <= g["bound"] for g in out["guard_log"] if "actual" in g)
    assert all(g["spent"] + g["bound"] <= 1.5 for g in out["guard_log"] if "actual" in g)


def test_turn_limit(tmp_path):
    import scale001_m3_coder as M
    syn = M.Synthesis(tmp_path / "run", model_step=lambda s, m, t: M.C1.fake_response(("tool", "save_program", {"code": "class RecoveryCapability: pass\n"})), host=_Host(), max_turns=3)
    assert syn.autonomous()["end"] == "turn limit" and syn.turns == 3


def test_one_session_rule(tmp_path, monkeypatch):
    import scale001_m3_coder as M
    import ag005_coder as C5
    b, l = _budget(tmp_path)
    C5.record_cost(l, "SCALE001M3 M3-B capability acquisition session", 0.5, tmp_path, {"usage": {}, "turns": 1, "end": "x"})
    monkeypatch.setattr(M, "BUDGET", b)
    monkeypatch.setattr(M, "LEDGER", l)
    monkeypatch.setattr(sys, "argv", ["scale001_m3_coder.py", "synthesize", str(tmp_path / "new_run")])
    src = (ROOT / "scale001_m3_coder.py").read_text()
    main = src[src.index('if __name__ == "__main__":'):].replace('if __name__ == "__main__":', "if True:")
    with pytest.raises(SystemExit) as e:
        exec(compile(main, "main", "exec"), vars(M))
    assert "already run" in str(e.value)


@needs_policy_env
def test_toolhost_refuses_credentials():
    env = {**os.environ, "ANTHROPIC_API_KEY": "not-a-key"}
    p = subprocess.run([str(POLICY_PY), str(ROOT / "scale001_m3_toolhost.py")], input="", capture_output=True, text=True, env=env, cwd=str(ROOT))
    assert p.returncode != 0 and "must not hold API credentials" in p.stderr


VALIDATOR_SCRIPT = r"""
import sys, json, numpy as np
sys.path.insert(0, sys.argv[1])
import scale001_m3_runtime as RT, scale001_m3_kin as K
kin = K.Kinematics(str(RT.URDF), [0, -0.65, 0, 0.707, 0, 0, 0.707])
q = np.array([0, 1.0, 1.0, 0, 0, 0, 1, 0, 1.0, 1.0, 0, 0, 0, 1], float)
ok = np.repeat(q[None], 3, 0)
res = {"ok": RT.validate_chunk(ok, q, kin, 300)}
j = ok.copy(); j[1, 1] += 0.3; res["jump"] = RT.validate_chunk(j, q, kin, 300)
b = ok.copy(); b[:, 0] = 0.6; res["bounds"] = RT.validate_chunk(b, np.r_[0.6, q[1:]], kin, 300)
res["nan"] = RT.validate_chunk(np.full((2, 14), np.nan), q, kin, 300)
res["shape"] = RT.validate_chunk(np.zeros((2, 13)), q, kin, 300)
res["long"] = RT.validate_chunk(np.repeat(q[None], 51, 0), q, kin, 300)
res["budget"] = RT.validate_chunk(ok, q, kin, 2)
low = q.copy()
for _ in range(60):                                                   # walk joint 2 down until the left TCP is under the floor
    low[1] += 0.05
    if kin.fk("left", low[:6])["tcp"][2, 3] < RT.BOUNDS["min_tcp_z_m"]:
        break
res["tcp_low_z"] = float(kin.fk("left", low[:6])["tcp"][2, 3])
res["tcp_low"] = RT.validate_chunk(low[None], low, kin, 300)
print(json.dumps(res))
"""


@needs_policy_env
def test_action_validator():
    p = subprocess.run([str(POLICY_PY), "-c", VALIDATOR_SCRIPT, str(ROOT)], capture_output=True, text=True, cwd=str(ROOT))
    assert p.returncode == 0, p.stderr[-2000:]
    r = json.loads(p.stdout.strip().splitlines()[-1])
    assert r["ok"] == []
    assert any("exceeds 0.25" in x for x in r["jump"])
    assert any("outside the joint bounds" in x for x in r["bounds"])
    assert r["nan"] == ["non-finite action values"]
    assert r["shape"][0].startswith("actions must have shape")
    assert any("exceeds 50" in x for x in r["long"])
    assert any("remaining budget" in x for x in r["budget"])
    if r["tcp_low_z"] < 0.745:
        assert any("TCP height" in x for x in r["tcp_low"])


@needs_policy_env
def test_sandbox_selftest(tmp_path):
    p = subprocess.run([str(POLICY_PY), str(ROOT / "scale001_m3_runtime.py"), "selftest", str(tmp_path / "st")], capture_output=True, text=True, cwd=str(ROOT), timeout=600)
    assert p.returncode == 0, (p.stdout + p.stderr)[-3000:]
    r = json.loads((tmp_path / "st" / "selftest.json").read_text())
    # M4-R0 security fix: these three probes reach __import__ through np.__dict__['__builtins__'], which the corrected
    # import gate now refuses before the syscall layer is reached (strictly earlier refusal). The syscall layer itself
    # (socket and fork EPERM, simulator/policy/API modules absent) is covered through a remaining gate-bypass route in
    # tests/test_scale001_sandbox_import_gate.py::test_sandbox_boundary_holds_even_when_the_import_gate_is_bypassed.
    gate_first = {"socket syscall blocked": "network_lib", "fork blocked": "fork", "simulator, policy and API modules absent": "sim_import"}
    failed = {k for k, v in r["checks"].items() if not v}
    assert failed <= set(gate_first), json.dumps(r["checks"])
    for k in failed:
        d = r[gate_first[k]]["log_end"][0]
        assert d["why"] == "reset_error" and ("is not allowed in a capability" in d["detail"] or d["detail"].strip().endswith("importable:")), (k, d)
