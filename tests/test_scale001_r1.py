"""SCALE001-M3-P1-R1: frozen candidate selection, phase labelling and diagnostics (no truth leakage), repair-request
content, lineage start and the closed-budget refusal. numpy code runs in the policy environment as a subprocess."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
POLICY_PY = Path("/home/user/workspace/robot_policy/external/scale001/policy-venv/bin/python")
needs_policy_env = pytest.mark.skipif(not POLICY_PY.exists(), reason="policy environment not present")

import scale001_r1_select as SEL  # noqa: E402

GOOD = {"runner_error_rate": 0.0, "frame_errors": 0, "privileged_violations": 0, "latency_p95_s": 0.05, "visible_coverage": 1.0, "absent_abstention": 1.0}


def row(v, med, p90, **kw):
    return {"version": v, "static_ok": True, "checks": {**GOOD, "visible_median_m": med, "visible_p90_m": p90, **kw}}


def test_selection_prefers_the_tail_and_requires_a_real_gain_over_v3():
    v3 = row(3, 0.0097, 0.0466)                                        # J = 1.864
    # better median but worse tail does not win against a version with a better tail
    s = SEL.select([v3, row(4, 0.006, 0.040), row(5, 0.011, 0.024)])
    assert s["selected"] == 5 and s["table"][1]["J"] > s["table"][2]["J"]
    # gain below 0.05 in J -> nothing selected
    assert SEL.select([v3, row(4, 0.0097, 0.0460)])["selected"] is None
    # ineligible versions are excluded (coverage gaming, absent false positives, runner errors, privileged access, static)
    for bad in ({"visible_coverage": 0.79}, {"absent_abstention": 0.5}, {"runner_error_rate": 0.05}, {"privileged_violations": 1}, {"latency_p95_s": 3.0}):
        assert SEL.select([v3, row(4, 0.005, 0.010, **bad)])["selected"] is None
    assert SEL.select([v3, {**row(4, 0.005, 0.010), "static_ok": False}])["selected"] is None
    # ties within 0.02 in J -> smaller p90 first
    s = SEL.select([v3, row(4, 0.0100, 0.0200), row(5, 0.0101, 0.0150)])
    assert s["selected"] == 5


@needs_policy_env
def test_phases_stale_runs_and_agent_feedback_never_contain_true_coordinates():
    code = r'''
import json, sys
sys.path.insert(0, ".")
import numpy as np
import scale001_r1_diag as DG
SENT = [0.123456, -0.654321, 0.777777]          # a distinctive true centre
T, P, per, est = {}, {}, {}, {}
traj = [(0, SENT, 0.40), (10, SENT, 0.10), (20, [0.15, -0.65, 0.80], 0.05), (30, [0.20, -0.60, 0.90], 0.05), (40, [0.25, -0.55, 0.78], 0.05),
        (50, [0.25, -0.55, 0.78], 0.40), (60, [0.25, -0.55, 0.78], 0.40), (70, [0.25, -0.55, 0.78], 0.40), (80, [0.25, -0.55, 0.78], 0.40), (90, [0.3, -2.0, 0.1], 0.9)]
for s, c, d in traj:
    i = f"c/ep/s{s:04d}"
    T[i] = {"present": True, "episode": "ep", "step": s, "centre": [round(x, 6) for x in c], "scene": "x|1"}
    P[i] = {"gripper": [1.0, 0.2 if s in (60, 70) else 1.0], "tcp_left": [c[0] + d, c[1], c[2]], "tcp_right": [5, 5, 5]}
    stale = s >= 50 and s < 90
    pos = [0.6, -0.1, 0.8] if stale else [c[0] + 0.004, c[1], c[2]]
    est[i] = {"status": "localized", "position": pos, "frame": "world", "uncertainty_m": 0.01, "note": "x"}
    per[i] = {"vis": "visible", "kind": "report", "scene": "x|1", "episode": "ep", "step": s, "err": float(np.linalg.norm(np.subtract(pos, c))), "pos_w": pos}
ph = DG.phases(T, P)
d = DG.analyse(T, per, ph, P, est)
seq = DG.sequence(T, per, ph, P, est, "ep", d["_runs"])
fb = json.dumps(DG.feedback(d)) + json.dumps([{k: v for k, v in r.items() if k not in ("position", "tcp_left", "tcp_right")} for r in seq])
print(json.dumps({"phases": [ph[f"c/ep/s{s:04d}"] for s, _, _ in traj], "stale": d["stale"], "leak": any(str(x) in fb or str(round(x, 3)) in fb for x in SENT),
                  "keys": sorted(seq[0]), "flags": [r["flags"] for r in seq]}))
'''
    r = subprocess.run([str(POLICY_PY), "-c", code], capture_output=True, text=True, cwd=str(ROOT), timeout=120)
    assert r.returncode == 0, r.stderr[-800:]
    o = json.loads(r.stdout.strip().splitlines()[-1])
    assert o["phases"] == ["untouched", "approach", "carried", "carried", "carried", "released", "released", "released", "released", "off_table"]
    assert o["stale"]["runs"] == 1 and o["stale"]["max_len"] == 4
    assert not o["leak"]
    assert not {"centre", "truth", "offset", "true_position", "model_id"} & set(o["keys"])
    assert "stale_run" in o["flags"][6] and "gripper_change" in o["flags"][6]


def test_repair_request_is_acquisition_only_and_lineage_starts_after_v3():
    import scale001_r1_coder as R
    text = R.task_text(R.DEFAULTS)
    assert "=== REPAIR REQUEST" in text and "J = max(median / 10 mm, p90 / 25 mm)" in text
    assert "the last saved version is the result" not in text
    for leak in ("9300", "9305", "9307", "9309", "9310", "9312", "seed93", "internal_confirmation", "model_id"):
        assert leak not in text
    assert R.DEFAULTS["max_cost_usd"] == 4.0 and R.DEFAULTS["max_turns"] == 60 and R.DEFAULTS["max_score_calls"] == 12
    assert [t["name"] for t in R.TOOLS][-1] == "finish" and {"sequence", "catalogue"} <= {t["name"] for t in R.TOOLS}
    import scale001_p1_coder as P1                                     # P1 tool definitions are not mutated
    assert next(t for t in P1.TOOLS if t["name"] == "score_program")["description"].startswith("Score the latest saved version on all")


def test_r1_paid_session_is_refused_after_the_one_session_and_while_the_budget_is_closed(tmp_path):
    import campaign_budget
    b = json.loads((ROOT / "docs/scale001/p1r1/budget.json").read_text())
    assert b["campaign_status"] == "closed" and b["campaign_cap_usd"] == 4.0 and b["max_sessions"] == 1
    ledger = ROOT / "traces/scale001_p1r1/ledger.json"
    before = ledger.read_bytes() if ledger.exists() else None
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)}
    r = subprocess.run([sys.executable, str(ROOT / "scale001_r1_coder.py"), "synthesize", str(tmp_path / "run")], capture_output=True, text=True, cwd=str(ROOT), env=env, timeout=120)
    out = r.stdout + r.stderr
    assert r.returncode != 0 and "nothing was run" in out and ("campaign is closed" in out or "has already run" in out)
    assert not (tmp_path / "run").exists() and (ledger.read_bytes() if ledger.exists() else None) == before
    with pytest.raises(SystemExit, match="campaign is closed"):         # the closed budget refuses independently of the ledger
        campaign_budget.authorize("SCALE001P1R1", 0.01, ledger=tmp_path / "none.json", budget=ROOT / "docs/scale001/p1r1/budget.json")


R1 = ROOT / "docs/scale001/p1r1"


@pytest.mark.skipif(not (R1 / "results/selection.json").exists(), reason="R1 session not run")
def test_r1_recorded_selection_registry_and_untouched_confirmation():
    import hashlib
    s = json.loads((R1 / "results/selection.json").read_text())
    rows = [{"version": t["version"], "static_ok": t["eligible"] or "static check failed" not in t["why_not"],
             "checks": {**GOOD, **{k: t[k] for k in ("visible_median_m", "visible_p90_m", "visible_coverage", "absent_abstention")}}} for t in s["table"]]
    assert SEL.select(rows)["selected"] == s["selected"] == 6                    # the frozen rule reproduces the recorded choice
    sel = R1 / f"results/selected_v{s['selected']}.py"
    assert hashlib.sha256(sel.read_bytes()).hexdigest() == s["sha256"] == hashlib.sha256((R1 / "session/programs/v6.py").read_bytes()).hexdigest()
    assert hashlib.sha256((R1 / "session/programs/v3.py").read_bytes()).hexdigest() == json.loads((R1 / "frozen_protocol_r1.json").read_text())["inherited"]["sha256"]
    dev = json.loads((R1 / "results/dev/eval_dev_validation_rgbd.json").read_text())
    assert dev["gate"]["pass"] is False and dev["provider_sha256"] == s["sha256"]
    assert not (R1 / "results/confirm").exists()                                 # internal confirmation untouched after a dev failure
    reg = json.loads((ROOT / "traces/scale001_m3/registry/lifecycle.json").read_text())["providers"] if (ROOT / "traces/scale001_m3/registry/lifecycle.json").exists() \
        else json.loads((R1 / "registry_lifecycle.json").read_text())["providers"]
    new = reg["cap_" + s["sha256"][:12]]
    assert new["state"] == "rejected" and new["parent"] == "cap_b08ea4845d47"
    assert reg["cap_b08ea4845d47"]["state"] == "rejected" and reg["cap_b34f2d2ecb13"]["state"] == "candidate"
    # the session transcript never names protected partitions, scenes or label fields
    t = (R1 / "session/transcript.jsonl").read_text()
    for leak in ("seed9300", "seed9305", "seed9307", "seed9309", "seed9310", "seed9312", "dev_validation", "internal_confirmation", "model_id", "mug_pose"):
        assert leak not in t
