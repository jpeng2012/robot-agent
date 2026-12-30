"""OS3 controlled door-angle renders (turn 134): CPU checks of the prepared launch. Nothing here starts a simulator.
The geometry tests run the synthetic self-test under the policy interpreter (numpy, OpenCV); they skip if it is missing."""
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

import pytest

import m10_os3 as O

PY = O.ROOT.parent / "external/scale001/policy-venv/bin/python"
GEO = O.DOCS / "os3_geo.py"


def _auth(tmp_path, monkeypatch, **over):
    a = {"authorized": True, "authorized_by": "user (test)", "stage": O.EXPERIMENT, "run": O.LABEL, "manifest_sha256": O.manifest_sha256(), "manifest": O.manifest(), **over}
    p = tmp_path / "auth.json"
    p.write_text(json.dumps(a))
    monkeypatch.setattr(O, "AUTH", p)
    for k in ("CLAIM", "RECORD", "LEDGER"):
        monkeypatch.setattr(O, k, tmp_path / k.lower())
    monkeypatch.setattr(O, "RUNS", tmp_path / "runs")
    return a


def test_os3_ran_once_and_cannot_run_again():
    """Turn 135: the user's authorization was consumed by the one launch. The record, claim, ledger and launch folder stay."""
    a = json.loads(O.AUTH.read_text())
    assert a["manifest_sha256"] == O.manifest_sha256() == O.sha(O.MANIFEST) == "bb3f6f37b877dcedb99c359cc8c1bdd6b223dd47f818c261f158ea9f117397c9" and a["manifest"] == O.manifest()
    assert O.traces() == ["claim", "run record", "launch folder", "GPU ledger"]
    assert O.launch_refusal() == "OS3 has already run; it runs once"
    with pytest.raises(SystemExit, match="nothing was run"):
        O.launch()
    run = json.loads(O.RECORD.read_text())
    assert run["phase"] == "ended" and run["rc"] == 0 and run["wall_s"] <= O.CAPS["gpu_s_cap"] and run["cleanup"]["container_removed"] is True
    assert len(O.LEDGER.read_text().splitlines()) == 1


def test_authorization_is_bound_to_the_manifest_and_runs_once(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    monkeypatch.setattr(O, "MANIFEST", tmp_path / "m.json")
    (tmp_path / "m.json").write_text(O.manifest_text())
    assert O.launch_refusal() is None
    _auth(tmp_path, monkeypatch, manifest_sha256="0" * 64)
    assert O.launch_refusal() == "the authorization is for different files or limits"
    _auth(tmp_path, monkeypatch, authorized_by="someone")
    assert O.launch_refusal() == "no OS3 authorization from the user"
    _auth(tmp_path, monkeypatch, run="other")
    assert O.launch_refusal() == "the authorization record is not this launch's"
    _auth(tmp_path, monkeypatch)
    (tmp_path / "claim").write_text("x")
    assert O.launch_refusal() == "OS3 has already run; it runs once"


def test_split_is_the_fixed_hash_rule_disjoint_and_covers_both_models():
    s = O.split()
    assert set(s["cal"]).isdisjoint(s["eval"]) and sorted(s["cal"] + s["eval"]) == O.SEEDS
    for m, seeds in O.MODELS.items():
        ranked = sorted(seeds, key=lambda x: hashlib.sha256(f"m10os3|{x}".encode()).hexdigest())
        assert sorted(ranked[:3]) == sorted(x for x in s["cal"] if x in seeds) and any(x in s["eval"] for x in seeds)
    proto = json.loads(O.CRITERIA.read_text())
    assert proto["scenes"]["cal"] == s["cal"] and proto["scenes"]["eval"] == s["eval"] and proto["angles_rad"] == O.ANGLES


def test_models_match_the_committed_e0_record_and_only_development_seeds():
    text = O.E0_MODELS.read_text()
    seen = {int(a): b for a, b in re.findall(r"^\| (150\d\d) \| (7167|7310) \|", text, re.M)}
    assert seen == {s: O.model_of(s) for s in O.SEEDS}
    assert all(15000 <= r["env_seed"] <= 15019 for r in O.schedule())


def test_schedule_has_a_reference_then_the_thirteen_angles_per_scene_with_boundary_samples():
    rows = O.schedule()
    assert len(rows) == 20 * 14 == O.CAPS["resets"] and [r["row"] for r in rows] == list(range(280))
    for s in O.SEEDS:
        mine = [r for r in rows if r["env_seed"] == s]
        assert mine[0]["role"] == "reference" and mine[0]["door_qpos"] is None and [r["door_qpos"] for r in mine[1:]] == O.ANGLES
    assert sum(abs(a - 0.10) <= 0.05 + 1e-9 for a in O.ANGLES) >= 4 and sum(abs(a - 0.93) <= 0.07 + 1e-9 for a in O.ANGLES) >= 4
    assert all(0 <= a < 1.5708 for a in O.ANGLES)
    assert {c: sum((a < 0.10, 0.10 <= a < 0.93, a >= 0.93)[i] for a in O.ANGLES) for i, c in enumerate(("closed", "partial", "open"))} == {"closed": 3, "partial": 7, "open": 3}


def test_the_client_never_sees_an_angle():
    import m10_os3_client as C
    pub = C.public_rows({"rows": O.schedule()})
    assert all(set(r) == {"row", "env_seed", "partition"} for r in pub)
    src = Path(C.__file__).read_text()
    assert "door_qpos" not in src and "privileged" not in src.replace("privileged recorder", "")


SERVER_CHECK = r"""
import json, sys, types
sys.path.insert(0, sys.argv[1])
import scale001_serve_os3 as SV
calls = []
class MW:
    q = [0.0, 0.0, 0.0]
    def get_qpos(self): return list(self.q)
    def set_qpos(self, q): calls.append(["qpos", [float(x) for x in q]]); self.q = list(q)
    def set_qvel(self, v): calls.append(["qvel", [float(x) for x in v]])
class Env:
    def __init__(self): self._env = types.SimpleNamespace(microwave=MW(), scene=types.SimpleNamespace(step=lambda: calls.append(["step"])))
    def reset(self, seed=None, **kw): calls.append(["reset", seed]); return "obs0", {}
    def _get_obs(self): calls.append(["obs"]); return "obs1"
RT = types.SimpleNamespace(RoboTwinEnv=Env)
SV.install(RT, [{"env_seed": 15000, "door_qpos": None}, {"env_seed": 15000, "door_qpos": 0.5}, {"env_seed": 15001, "door_qpos": 0.2}])
e = Env(); out = {}
out["reference"] = [RT.RoboTwinEnv.reset(e, seed=15000)[0], list(calls)]; calls.clear()
out["angle"] = [RT.RoboTwinEnv.reset(e, seed=15000)[0], list(calls)]; calls.clear()
for k, s in (("wrong_seed", 15002), ("no_seed", None)):
    try: RT.RoboTwinEnv.reset(e, seed=s); out[k] = "accepted"
    except RuntimeError as x: out[k] = str(x)
print(json.dumps(out))
"""


@pytest.mark.skipif(not PY.exists(), reason="policy interpreter missing")
def test_server_variant_sets_the_door_only_on_angle_rows_and_refuses_a_wrong_seed():
    r = subprocess.run([str(PY), "-B", "-c", SERVER_CHECK, str(O.ROOT)], capture_output=True, text=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}, timeout=120)
    assert r.returncode == 0, r.stderr[-2000:]
    d = json.loads(r.stdout.strip().splitlines()[-1])
    assert d["reference"] == ["obs0", [["reset", 15000]]]
    assert d["angle"] == ["obs1", [["reset", 15000], ["qpos", [0.5, 0.0, 0.0]], ["qvel", [0.0, 0.0, 0.0]], ["step"], ["obs"]]]
    assert "schedule has 15001" in d["wrong_seed"] and "has seed None" in d["no_seed"]


def test_server_variant_wraps_the_unchanged_frozen_server():
    src = O.SERVER.read_text()
    assert 'runpy.run_path(FROZEN, run_name="__main__")' in src and "/m0/serve_m1b2.py" in src
    sh = O.LAUNCHER.read_text()
    assert "-v $R/scale001_serve_m3.py:/m0/serve_m1b2.py:ro" in sh and "python /m0/serve_os3.py" in sh
    assert "HF_TOKEN" not in sh and "--policy.path" not in sh and "CUDA_VISIBLE_DEVICES= timeout 780" in sh
    frozen = (O.ROOT / "docs/scale001/m10/turn_switch/s3/run_ts3r3.sh").read_text().splitlines()
    mine = sh.splitlines()
    assert len(mine) == len(frozen) - 4 and sum(l not in frozen for l in mine) == 6   # header, mkdir, docker run x2, sampler, client (six lines become one)


def test_estimator_reads_no_privileged_input():
    src = GEO.read_text()
    for word in ("privileged", "qpos", "urdf", "articulation", "044_microwave", "door_qpos", "get_qpos"):
        assert word not in src.lower().replace("never: the object's pose, its joint state, its urdf", "")


def test_manifest_is_complete_and_the_frozen_files_are_unchanged():
    m = O.manifest()
    assert "missing" not in json.dumps(m) and O.os1_refusals() == []
    assert m["modules_sha256"]["scale001_serve_m3.py"] == O.sha(O.ROOT / "scale001_serve_m3.py")
    assert O.sha(O.ROOT / "docs/scale001/m10/turn_switch/s3/run_ts3r3.sh") == "a951ac48713fd72347117cc034f1877cd34b99c374ab336c15ddeae2ebb34038"


def test_the_committed_manifest_is_the_live_one():
    assert O.MANIFEST.read_text() == O.manifest_text() and O.sha(O.MANIFEST) == O.manifest_sha256()


@pytest.mark.skipif(not PY.exists(), reason="policy interpreter missing")
def test_synthetic_geometry_recovers_the_angle_and_abstains_as_declared():
    out = subprocess.run([str(PY), "-B", str(O.DOCS / "os3_selftest.py")], capture_output=True, text=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    d = json.loads(out.stdout)
    for th in ("0.0", "0.05"):
        assert d[th]["value"]["quantity"] == "closed"
    for th in ("0.15", "0.3", "0.6", "0.86", "1.0", "1.3"):
        assert abs(d[th]["value"]["angle_rad"] - float(th)) <= 0.06, (th, d[th])
    assert d["occluded"] == "occluded" and d["blank_reference"] == "not_found"


CLIENT_CHECK = r"""
import json, os, sys
import numpy as np
sys.path.insert(0, sys.argv[1])
import m10_os3_client as C
class Env:
    def __init__(self): self.steps = []; self.resets = []
    def _obs(self, v): return {"observation.images.head_camera": np.full((1, 240, 320, 3), v, np.uint8), "observation.images.left_camera": np.zeros((1, 240, 320, 3), np.uint8),
                               "observation.state": np.arange(14, dtype=np.float32)[None] + v}
    def reset(self, seed=None): self.resets.append(seed); return self._obs(10), {}
    def step(self, a): self.steps.append(np.asarray(a).tolist()); return self._obs(20), 0, np.array([False]), np.array([False]), {}
env = Env()
rows = [{"row": 0, "env_seed": 15000, "partition": "cal"}, {"row": 1, "env_seed": 15000, "partition": "cal"}, {"row": 2, "env_seed": 15003, "partition": "eval"}]
log = C.run(env, rows, sys.argv[2])
print(json.dumps({"resets": env.resets, "steps": env.steps, "files": sorted(os.path.relpath(os.path.join(d, f), sys.argv[2]) for d, _, fs in os.walk(sys.argv[2]) for f in fs)}))
"""


@pytest.mark.skipif(not PY.exists(), reason="policy interpreter missing")
def test_client_resets_saves_the_head_frame_and_holds_the_robot(tmp_path):
    r = subprocess.run([str(PY), "-B", "-c", CLIENT_CHECK, str(O.ROOT), str(tmp_path)], capture_output=True, text=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}, timeout=120)
    assert r.returncode == 0, r.stderr[-2000:]
    d = json.loads(r.stdout.strip().splitlines()[-1])
    assert d["resets"] == [[15000], [15000], [15003]]
    assert d["steps"] == [[[float(i + 10) for i in range(14)]]] * 3                     # one hold step per row: the action is the robot's own state
    assert d["files"] == ["cal/r000_s15000_hold_head_camera.jpg", "cal/r000_s15000_reset_head_camera.jpg", "cal/r001_s15000_hold_head_camera.jpg",
                          "cal/r001_s15000_reset_head_camera.jpg", "cal/states.jsonl", "eval/r002_s15003_hold_head_camera.jpg", "eval/r002_s15003_reset_head_camera.jpg",
                          "eval/states.jsonl"]


@pytest.mark.skipif(not PY.exists(), reason="policy interpreter missing")
def test_scorer_dry_run_calibrates_on_cal_only_and_refuses_evaluation_before_the_freeze(tmp_path):
    frozen = ["params_os3.json", "calibration.json", "frozen.sha256", "results.json"]
    before = {f: O.sha(O.DOCS / f) for f in frozen}
    r = subprocess.run([str(PY), "-B", str(O.DOCS / "os3_dryrun.py"), str(tmp_path)], capture_output=True, text=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    d = json.loads(r.stdout.strip().splitlines()[-1])
    assert d["rows"] == 280 and d["opened_by_calibration"] == ["cal"]
    assert d["evaluate_refused_because"] == "the freeze is not committed unchanged"
    assert d["eval_metrics"]["n"] == 14 * 13 and set(d["eval_metrics"]["gates"]) == {"G1_coverage", "G2_per_class_coverage", "G3_balanced_accuracy", "G4_partial_recall",
                                                                                  "G5_false_open", "G6_mae", "all"}
    assert {f: O.sha(O.DOCS / f) for f in frozen} == before                           # the dry run leaves the frozen and result files alone
