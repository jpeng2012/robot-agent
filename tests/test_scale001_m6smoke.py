"""SCALE001-M6 smoke stage guards (m6_r2 stage SCALE001-M6-SMOKE, m6_smoke.py, the episode server's read-only camera
request). CPU only: stand-in processes, temporary ledgers; no simulator, no model, no credential, no authorization."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import m6_r2 as R2  # noqa: E402

POLICY_PY = ROOT.parent / "external/scale001/policy-venv/bin/python"
needs_policy = pytest.mark.skipif(not POLICY_PY.exists(), reason="policy environment not present")
SMOKE = "SCALE001-M6-SMOKE"


def _smoke_driver(tmp_path, monkeypatch):
    monkeypatch.setattr(R2, "STAGE", SMOKE)
    monkeypatch.setattr(R2, "GPU_H_CEILING", 0.25)
    monkeypatch.setattr(R2, "STAGE_GROWTH_GB", 1.0)
    monkeypatch.setattr(R2, "LEDGER", tmp_path / "ledger.jsonl")
    monkeypatch.setattr(R2, "OUT", tmp_path)
    monkeypatch.setattr(R2.G, "REG", tmp_path / "_current.json")
    monkeypatch.setattr(R2.G, "storage", lambda extra=0.0: {"problems": [], "m6_gb": 2.0})
    monkeypatch.setattr(R2.G, "busy", lambda own_registration=False: None)
    monkeypatch.setattr(R2.G, "cloth_processes", lambda: [])
    auth = tmp_path / "a.json"
    auth.write_text(json.dumps({"stage": SMOKE, "run": "t_smoke", "api_usd": 0, "model_calls": 0, "gpu_h": 0.25, "m6_gb_at_stage_start": 1.9}))
    return auth


def _quick(argv, env, log):
    assert "PXR_WORK_THREAD_LIMIT" in env and not any(w in k.upper() for k in env for w in ("API_KEY", "TOKEN", "SECRET", "ANTHROPIC"))
    return subprocess.Popen([sys.executable, "-c", f"import json; open({argv[-2]!r}, 'w').write(json.dumps({{'ok': True}}))"], stdout=log, stderr=subprocess.STDOUT)


def _silent(argv, env, log):
    return subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, start_new_session=True)


def test_the_smoke_stage_has_its_own_record_ledger_and_ceilings():
    code = ("import json, pathlib, sys, m6_r2 as D\nout = []\nfor f in sys.argv[1:]:\n    try:\n        out.append(D.authorization(pathlib.Path(f))['run'])\n    except D.Refused:\n        out.append('refused')\n"
            "print(json.dumps([D.STAGE, str(D.AUTH), str(D.LEDGER), D.GPU_H_CEILING, D.STAGES[D.STAGE]['max_starts'], D.STAGES[D.STAGE]['paid'], out]))")
    env = {k: v for k, v in os.environ.items() if k != "M6_DRIVER_STAGE"}
    d = Path(os.environ.get("TMPDIR", "/tmp")) / f"smoke_auth_{os.getpid()}"
    d.mkdir(exist_ok=True)
    ok = {"stage": SMOKE, "run": "t_smoke", "api_usd": 0, "model_calls": 0, "gpu_h": 0.25, "m6_gb_at_stage_start": 1.9}
    files = []
    for k, rec in enumerate((ok, {**ok, "gpu_h": 0.3}, {**ok, "api_usd": 1}, {**ok, "stage": "SCALE001-M6-A0", "authorized": True, "gpu_h_cap": 0.25})):
        files.append(d / f"{k}.json")
        files[-1].write_text(json.dumps(rec))
    out = json.loads(subprocess.run([sys.executable, "-c", code, *map(str, files)], capture_output=True, text=True, cwd=str(ROOT), env={**env, "M6_DRIVER_STAGE": SMOKE}, timeout=60).stdout)
    assert out[0] == SMOKE and out[1].endswith("docs/scale001/m6smoke/m6smoke_authorization.json") and out[2].endswith("out/m6smoke/gpu_ledger.jsonl")
    assert out[3] == 0.25 and out[4] == 3 and out[5] is False
    assert out[6] == ["t_smoke", "refused", "refused", "refused"]          # over 0.25 GPU-h, a nonzero API budget, another stage's record


def test_the_fourth_start_is_refused_before_anything_starts(tmp_path, monkeypatch):
    auth = _smoke_driver(tmp_path, monkeypatch)
    for _ in range(3):
        assert R2.start("kin", {}, limit_s=30, spawn=_quick, auth=auth)["cleanup"]["registration_released"]
    with pytest.raises(R2.Refused, match="simulator-start ceiling: 3 of 3"):
        R2.open_server({}, spawn=_silent, auth=auth, deadline=time.monotonic() + 100)
    rows = R2.ledger()
    assert [r["event"] for r in rows] == ["reserve", "settle"] * 3 and not (tmp_path / "_current.json").exists()


def test_an_unsettled_start_counts_and_the_gpu_ceiling_includes_the_cleanup_reserve(tmp_path, monkeypatch):
    auth = _smoke_driver(tmp_path, monkeypatch)
    R2._append({"event": "reserve", "id": "001_serve", "run": "t_smoke", "gpu": True, "limit_s": 900 - 150, "at": 0})       # never settled: charged whole
    with pytest.raises(R2.Refused, match="GPU ceiling"):
        R2.open_server({}, spawn=_silent, auth=auth, deadline=time.monotonic() + 61)       # 61 s + 120 s cleanup > 150 s left
    assert [r["event"] for r in R2.ledger()] == ["reserve"]


def test_the_watchdog_kill_is_a_start_settled_at_its_wall_time(tmp_path, monkeypatch):
    auth = _smoke_driver(tmp_path, monkeypatch)
    monkeypatch.setattr(R2, "MIN_SERVER_S", 0.5)
    h = R2.open_server({}, spawn=_silent, auth=auth, deadline=time.monotonic() + 1.0)
    with pytest.raises(RuntimeError, match="deadline"):
        R2.ask(h, {"op": "start"})
    rec = R2.close_server(h)
    rows = R2.ledger()
    assert rec["timed_out"] is True and rec["cleanup"]["registration_released"] and rec["cleanup"]["cloth_processes_left"] == []
    assert [r["event"] for r in rows] == ["reserve", "settle"] and 0.5 < rows[1]["gpu_s"] < 30 and R2.R1.charged_s(rows) == rows[1]["gpu_s"]


def test_the_smoke_runner_refuses_without_its_stage_or_its_record(tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "M6_DRIVER_STAGE" and not any(w in k.upper() for w in ("ANTHROPIC", "API_KEY", "TOKEN", "SECRET"))}
    p = subprocess.run([sys.executable, "m6_smoke.py", "run"], capture_output=True, text=True, cwd=str(ROOT), env={**env, "M6_DRIVER_STAGE": SMOKE, "SOME_TOKEN": "x"}, timeout=60)
    assert p.returncode != 0 and "must not hold credentials" in p.stderr
    p = subprocess.run([sys.executable, "m6_smoke.py", "run"], capture_output=True, text=True, cwd=str(ROOT), env=env, timeout=60)
    assert p.returncode != 0 and "M6_DRIVER_STAGE=SCALE001-M6-SMOKE" in p.stderr
    if not R2.STAGES[SMOKE]["auth"].exists():                                               # no live record: the driver refuses before anything starts
        p = subprocess.run([sys.executable, "m6_smoke.py", "run"], capture_output=True, text=True, cwd=str(ROOT), env={**env, "M6_DRIVER_STAGE": SMOKE}, timeout=60)
        assert p.returncode != 0 and "no authorization record" in p.stderr
    src = (ROOT / "m6_smoke.py").read_text()
    for w in ("import anthropic", "anthropic_robot_agent", "acquisition_harness", "model_step", "claude_step", "messages.create"):
        assert w not in src


@needs_policy
def test_camera_measurement_recovers_the_legacy_pinhole_and_flags_the_usd_difference(tmp_path):
    """camera_config on a stand-in session whose rays follow the renderer's legacy 4:3 kernel (vertical FOV computed
    from the HORIZONTAL aperture): the measured fx = fy = H f / h_ap, not the USD W f / h_ap."""
    code = r'''
import json, sys, numpy as np
from types import SimpleNamespace as N
sys.path.insert(0, sys.argv[1])
import scale001_eval_recorder_m6r2 as S
W, H, f, ha = 64, 48, 1.93, 3.6
va = ha * H / W
h = np.tan(np.arctan(ha / (2 * f)))
u = (np.arange(W) + 0.5) / W - 0.5
v = (np.arange(H) + 0.5) / H - 0.5
d = np.stack(np.broadcast_arrays(u[None, :] * 2 * h * W / H, -v[:, None] * 2 * h, -np.ones((H, W))), -1)
d = d / np.linalg.norm(d, axis=-1, keepdims=True)
rays = np.stack([np.zeros_like(d), d], -2)[None]
P = np.eye(4); P[:3, 3] = [0.1, 0.2, 1.0]
cam = N(robot_profile=N(cameras=[N(name="cam_high", parent_body=None, parent_from_camera=P.tolist(), focal_length=f, horizontal_aperture=ha, vertical_aperture=va, near_clip=0.0)]),
        _rays=N(numpy=lambda: rays), _transforms=N(numpy=lambda: np.array([[[0.1, 0.2, 1.0, 0, 0, 0, 1.0]]])), width=W, height=H, camera_names=("cam_high",))
s = N(np=np, camera=cam, runtime=N(state_0=N(body_q=N(numpy=lambda: np.zeros((1, 7))))), scene=N(world_offsets=[[0.0, 0.0, 0.0]]), model=None)
c = S.camera_config(s)["cameras"]["cam_high"]
open(sys.argv[2], "w").write(json.dumps(c))
'''
    out = tmp_path / "c.json"
    p = subprocess.run([str(POLICY_PY), "-c", code, str(ROOT), str(out)], capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stderr[-2000:]
    c = json.loads(out.read_text())
    m, usd = c["measured_from_rays"], c["usd"]["pinhole_from_usd"]
    assert abs(m["fx"] - 48 * 1.93 / 3.6) < 1e-6 and abs(m["fy"] - m["fx"]) < 1e-6 and abs(m["cx"] - 32) < 1e-6 and abs(m["cy"] - 24) < 1e-6 and m["max_residual"] < 1e-9
    assert abs(usd["fx"] - 64 * 1.93 / 3.6) < 1e-9 and abs(m["fx"] / usd["fx"] - 0.75) < 1e-9
    assert c["used_vs_recomputed_max_abs"] < 1e-9


def test_the_archived_smoke_evidence_is_consistent():
    """The executed smoke test (2026-12-08): 3 starts, every one settled and cleaned up, the short one killed at its
    deadline and recorded as an infrastructure error, the next one scored; the record archived, nothing live."""
    D = ROOT / "docs/scale001/m6smoke"
    rows = [json.loads(x) for x in (D / "gpu_ledger.jsonl").read_text().splitlines()]
    assert [r["event"] for r in rows] == ["reserve", "settle"] * 3 and R2.R1.charged_s(rows) <= 0.25 * 3600
    recs = [json.loads((D / f"00{k}_serve.record.json").read_text()) for k in (1, 2, 3)]
    assert [r["timed_out"] for r in recs] == [False, True, False] and recs[1]["returncode"] == -9
    assert all(r["cleanup"]["cloth_processes_left"] == [] and r["cleanup"]["registration_released"] and r["cleanup"]["pid_in_gpu_list_after"] is False for r in recs)
    short, normal = json.loads((D / "smoke_short_smoke_run1.json").read_text()), json.loads((D / "smoke_normal_smoke_run1.json").read_text())
    assert "stopped at its deadline" in short["infrastructure_error"] and short["feedback"] is None and normal["infrastructure_error"] is None and normal["feedback"] is not None
    close = json.loads((D / "close.json").read_text())
    assert close["starts"] == 3 and close["registration_after"] is None and close["cloth_processes_after"] == [] and not R2.STAGES[SMOKE]["auth"].exists()
    a = json.loads((D / "m6smoke_authorization.archived.json").read_text())
    assert a["api_usd"] == 0 and a["model_calls"] == 0 and a["gpu_h"] == 0.25 and a["simulator_runs_max"] == 3
