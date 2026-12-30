"""SCALE001-M4-R1 regression tests (CPU only; no simulator, no GPU, no API call).

The scorer test runs candidates through the REAL capability sandbox (scale001_m3_runtime.CapabilityRunner: bubblewrap,
import gate, validator) against a fake scene port, in the policy environment (numpy)."""
import ast
import difflib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXT = Path("/home/user/workspace/robot_policy/external/scale001")
POLICY_PY = EXT / "policy-venv/bin/python"
M4R1 = ROOT / "docs/scale001/m4r1"


def _changed(a, b):
    out = []
    for line in difflib.unified_diff(a.read_text().splitlines(), b.read_text().splitlines(), lineterm="", n=0):
        if line.startswith(("---", "+++", "@@")):
            continue
        out.append(line)
    return out


def test_m4_recorder_differs_from_m3_only_by_the_declared_changes():
    ch = _changed(ROOT / "scale001_eval_recorder_m3.py", ROOT / "scale001_eval_recorder_m4.py")
    code = [c for c in ch if not c[1:].lstrip().startswith(("#",)) and c[1:].strip()]
    removed = [c for c in code if c.startswith("-")]
    added = [c for c in code if c.startswith("+")]
    assert len(removed) == 6                                      # 1 docstring line + 5 code lines
    assert any('arm in ("F", "R")' in c for c in added) and any('act = arm in ("B", "E", "F", "R")' in c for c in added)
    assert any('if arm in ("B", "R"):' in c for c in added)
    assert any('_RT.history_record(_cap["hdr"], _cap["trace"], [], _cap["events"]' in c for c in added)   # no keyframes in the history
    body_added = [c for c in added if "SCALE001" not in c and not c[1:].startswith(("  ", "declared", "Arm A")) and c[1:].strip()]
    assert all(any(k in c for k in ('"R"', "history_record", "M3 text follows")) for c in body_added), body_added


def test_run_m4r1_differs_from_run_m3_only_by_route_paths_and_recorder():
    ch = _changed(EXT / "run_m3.sh", EXT / "run_m4r1.sh")
    added = [c for c in ch if c.startswith("+")]
    assert len(added) == 6
    joined = "\n".join(added)
    for must in ("--runtime=runc", "/nvlibs", "nvoptix.bin", "out/m4r1", "scale001_eval_recorder_m4.py", "LD_LIBRARY_PATH=$NVL"):
        assert must in joined
    assert "--gpus all" not in joined


@pytest.mark.parametrize("mod", ["scale001_m4r1_scorer.py", "scale001_m4r1_scenes.py", "scale001_m4r1_driver.py", "scale001_m4r1_toolhost.py", "scale001_m4_simguard.py", "scale001_m4r1_coder.py",
                                 "scale001_m4r1_items.py", "scale001_m4r1_cpu.py", "scale001_eval_recorder_m4.py", "scale001_m4a1_coder.py"])
def test_no_generated_code_is_executed_in_a_host_process(mod):
    """Candidates are loaded only by scale001_m3_runtime.CapabilityRunner (sandbox). No exec / eval / runpy / dynamic import
    of candidate files in the M4-R1 modules."""
    tree = ast.parse((ROOT / mod).read_text())
    for n in ast.walk(tree):
        if isinstance(n, ast.Call):
            f = n.func
            name = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else ""
            assert name not in ("exec", "eval", "compile", "run_path", "run_module", "spec_from_file_location", "exec_module", "import_module", "__import__"), f"{mod}: {name}"


def test_manifest_cohort_disjoint_from_declared_pools_and_frozen():
    M = json.loads((M4R1 / "baseline_manifest.json").read_text())
    seeds = set(M["cohort"]["seeds_in_order"]) | set(M["cohort"]["reserve_in_order"])
    assert len(M["cohort"]["seeds_in_order"]) == 40 and min(seeds) >= 10700 and max(seeds) <= 10749
    for lo, hi in ((10000, 10299), (10300, 10379), (10500, 10529), (10600, 10659)):
        assert not seeds & set(range(lo, hi + 1))
    assert M["execution"]["m3_cfg"]["settle_window"] == 50 and M["execution"]["sequential_stopping"].startswith("NONE outcome-based")
    fz = json.loads((M4R1 / "freeze_baseline.json").read_text())
    import hashlib
    assert fz["files"]["docs/scale001/m4r1/baseline_manifest.json"] == hashlib.sha256((M4R1 / "baseline_manifest.json").read_bytes()).hexdigest()


def test_autoscore_dryrun_record():
    d = json.loads((M4R1 / "autoscore_dryruns.json").read_text())
    n = d["normal"]
    assert n["events"] == ["setup", "scored", "rejected_static", "duplicate", "scored", "saved_unscored", "saved_unscored", "refused_save_cap", "session_end"]
    assert [v["version"] for v in n["pool"]["selectable"]] == [1, 2] and [e["version"] for e in n["pool"]["excluded"]] == [3, 4]
    assert any("Only the acquisition items are available" in t for t in n["tool_results"])
    assert all("(acquisition;" in t for t in n["tool_results"] if "Automatic acquisition score" in t)
    assert n["host_kwargs_seen"] == ["label", "program"]
    assert d["cost_guard"]["end"].startswith("cost limit (projected)") and d["turn_limit"]["end"] == "turn limit"
    assert d["harness_exception"]["exception"].startswith("ConnectionError") and d["harness_exception"]["events"][-1] == "session_end"
    for r in d.values():
        assert all(v["auto_score"] for v in r["versions"] if v["version"] in [p["version"] for p in r["pool"]["selectable"]])


SCORER_TEST = r'''
import json, sys, numpy as np
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import scale001_m4r1_scorer as S
rt_file = Path(sys.argv[2])
hdr, line0 = [json.loads(l) for l in open(rt_file)][:2]
work = Path(sys.argv[3])
class Port:
    """Fake scene: block2 sits beside block1 (disrupted) or on it (intact); a chunk that closes the right gripper
    'restores' the stack (a stand-in for physics), so the scorer's bookkeeping can be checked end to end."""
    def __init__(self):
        self.dir = work; self.dir.mkdir(parents=True, exist_ok=True); self.k = 0; self.steps = []
    def host_path(self, p): return Path(p)
    def _obs(self):
        self.k += 1
        p = self.dir / f"o{self.k}.npz"
        np.savez(p, **{c: np.zeros((240, 320, 3), np.uint8) for c in S.RT.CAMS})
        return str(p)
    def __call__(self, op, **kw):
        if op == "construct":
            self.item, self.state, self.closed = kw["item"], list(kw["item"]["joint_cmd"]), False
            return {"ok": True, "header": hdr, "rt": line0, "state": self.state, "obs": self._obs(), "settle_moved_m": 0.0, "valid": True}
        if op == "step":
            self.steps.append(len(kw["actions"]))
            self.state = list(kw["actions"][-1])
            self.closed = self.closed or any(a[13] < 0.5 for a in kw["actions"])
            return {"ok": True, "rt": line0, "state": self.state, "obs": self._obs(), "n": len(kw["actions"])}
        if op == "labels":
            on = self.item["id"].endswith("intact") or self.closed
            return {"ok": True, "blocks": {"block1": [0, 0, .765, 1, 0, 0, 0], "block2": [0, 0, .815, 1, 0, 0, 0] if on else [.08, 0, .765, 1, 0, 0, 0], "block3": [.2, 0, .765, 1, 0, 0, 0]},
                    "b2_on_b1": on, "b3_on_b2": False, "grippers_open": [True, True]}
    def close(self): return 0.0
q0 = [0.0] * 14; q0[6] = 1.0; q0[13] = 1.0
base = {"seed": 1, "joint_cmd": q0, "blocks": {}, "instruction": "stack", "trace": {"step": [1], "action": [q0], "joint_cmd": [q0]}, "events": [],
        "trigger": {"release_step": 100, "trigger_step": 150, "release_index": 2}}
items = [{**base, "id": "t/1/x/natural_disrupted", "kind": "disrupted", "opaque": "acq/n01"}, {**base, "id": "t/1/x/intact", "kind": "intact", "opaque": "acq/i01"}]
out = {}
for name in ("abstain", "close", "bad"):
    src = work / f"{name}.py"
    body = {"abstain": "return {'actions': None, 'status': 'abstain', 'evidence': 'x'}",
            "close": "a = np.repeat(np.asarray(observation['joint_cmd'])[None], 5, 0)\n        a[:, 13] = np.linspace(0.8, 0.0, 5)\n        self.n += 1\n        return {'actions': a, 'status': 'continue', 'evidence': 'c'} if self.n == 1 else {'actions': None, 'status': 'completed', 'evidence': 'done'}",
            "bad": "a = np.repeat(np.asarray(observation['joint_cmd'])[None], 2, 0)\n        a[1, 1] += 0.9\n        return {'actions': a, 'status': 'continue', 'evidence': 'jump'}"}[name]
    src.write_text("import numpy as np\nclass RecoveryCapability:\n    def reset(self, instruction, history):\n        self.n = 0\n        assert len(history['frames']) == 0 if isinstance(history.get('frames'), list) else True\n    def step(self, observation, remaining_budget):\n        " + body + "\n")
    r = S.score(str(src), items, name, port=Port())
    out[name] = {k: r[k] for k in ("criteria", "selection_D", "eligible", "outcomes")} | {"per_item_keys": sorted(r["per_item"][0])}
print(json.dumps(out))
'''


@pytest.mark.skipif(not POLICY_PY.exists(), reason="policy environment not present")
def test_scorer_end_to_end_through_the_real_sandbox(tmp_path):
    rt = next(iter(sorted((EXT / "out/m3").glob("*/rt/rt_*.jsonl"))), None)
    if rt is None:
        pytest.skip("no recorded sidecar file")
    p = subprocess.run([str(POLICY_PY), "-c", SCORER_TEST, str(ROOT), str(rt), str(tmp_path)], capture_output=True, text=True, timeout=600,
                       env={k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC")})
    assert p.returncode == 0, p.stderr[-3000:]
    out = json.loads(p.stdout.strip().splitlines()[-1])
    ab, cl, bad = out["abstain"], out["close"], out["bad"]
    assert ab["outcomes"]["items"]["acq/n01"]["outcome"] == "not_restored" and ab["outcomes"]["items"]["acq/i01"]["outcome"] == "intact_kept"
    assert ab["criteria"]["restored_disrupted"]["value"] == 0.0 and ab["criteria"]["intact_kept"]["value"] == 1.0
    assert cl["outcomes"]["items"]["acq/n01"]["outcome"] == "restored" and cl["outcomes"]["items"]["acq/n01"]["steps_used"] == 5
    assert cl["selection_D"] < ab["selection_D"]
    assert bad["outcomes"]["items"]["acq/n01"]["outcome"] == "rejected_action" and bad["criteria"]["rejections"]["value"] == 2
    agent_text = json.dumps({k: v["outcomes"] for k, v in out.items()})
    for leak in ("block1", "block2", "0.765", "0.815", "pos", "moved_m"):
        assert leak not in agent_text


@pytest.mark.skipif(not POLICY_PY.exists(), reason="policy environment not present")
def test_toolhost_refuses_scores_beyond_the_gpu_allowance():
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import json, scale001_m4r1_toolhost as T\n"
            "T._scored_h = lambda: 3.6\nT.TH.OUT.write(json.dumps(T.score('/nonexistent.py', 'never_started')) + '\\n'); T.TH.OUT.flush()")
    p = subprocess.run([str(POLICY_PY), "-c", code, str(ROOT)], capture_output=True, text=True, timeout=120,
                       env={k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC")})
    assert p.returncode == 0, p.stderr[-2000:]
    r = json.loads(p.stdout.strip().splitlines()[-1])
    assert r["result"] is None and "GPU allowance" in r["detail"]          # refused before any scene container starts


# ------------------------------------------------------------------ SCALE001-M4-A1 readiness (harness, guards, refusal)

def test_a1_dryrun_record():
    d = json.loads((ROOT / "docs/scale001/m4a1/a1_dryruns.json").read_text())
    c = d["cycle"]
    errs = [(n, e) for n, e, _ in c["tool_results"]]
    assert errs[:4] == [("run_python", False)] * 3 + [("run_python", True)]                 # analysis cap between saves
    assert ("check_program", True) in errs and c["checks"] >= 3                              # unsaved code checked (free)
    assert any(n == "save_program" and e and "pre-check" in t and "nothing charged" in t for n, e, t in c["tool_results"])
    assert c["score_calls"] == 2 and [v["version"] for v in c["versions"]] == [1, 2] and c["tool_results"][8][:2] == ["run_python", False]          # analysis allowed again after a save
    for r in (d[k] for k in ("cycle", "gpu_guard", "cost_guard", "turn_limit")):
        assert r["status_on_every_result"] and r["selection"]["selected"] is not None
    g = d["gpu_guard"]
    assert g["end"].startswith("GPU or disk allowance") and g["score_calls"] == 1 and g["selection"]["selected"]["version"] == 1
    assert g["selection"]["excluded"] == [{"version": 2, "reason": "score error"}]
    assert d["cost_guard"]["end"].startswith("cost limit (projected)") and d["turn_limit"]["end"] == "turn limit"


COMPACT_TEST = r'''
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import scale001_m4r1_toolhost as TH
d = Path(sys.argv[2])
class P:
    dir = d
    def __init__(self): self.k = 0
    def host_path(self, p): return d / Path(p).name
    def __call__(self, **r):
        self.k += 1
        (d / f"o{self.k}.npz").write_bytes(b"x" * 10)
        return {"obs": f"/out/obs/o{self.k}.npz"}
    def close(self): return 1.0
c = TH.Compact(P())
for item in range(2):
    c(op="construct")
    for _ in range(4):
        c(op="step")
c.close()
TH.TH.OUT.write(json.dumps({"left": sorted(p.name for p in d.glob("o*.npz")), "pruned": json.loads((d / "compaction.json").read_text())}) + "\n"); TH.TH.OUT.flush()
'''


@pytest.mark.skipif(not POLICY_PY.exists(), reason="policy environment not present")
def test_toolhost_compaction_keeps_trigger_and_last_observation_per_item(tmp_path):
    p = subprocess.run([str(POLICY_PY), "-c", COMPACT_TEST, str(ROOT), str(tmp_path)], capture_output=True, text=True, timeout=120,
                       env={k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC")})
    assert p.returncode == 0, p.stderr[-2000:]
    r = json.loads(p.stdout.strip().splitlines()[-1])
    assert r["left"] == ["o1.npz", "o10.npz", "o5.npz", "o6.npz"] and r["pruned"]["files"] == 6   # construct + last step of each item


@pytest.mark.skipif(not POLICY_PY.exists(), reason="policy environment not present")
def test_toolhost_disk_guard_refuses_before_any_container():
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import json, scale001_m4r1_toolhost as T, scale001_m4r1_driver as D\n"
            "D.footprint_gb = lambda: 44.8\nT.TH.OUT.write(json.dumps(T.score('/nonexistent.py', 'never_started')) + '\\n'); T.TH.OUT.flush()")
    p = subprocess.run([str(POLICY_PY), "-c", code, str(ROOT)], capture_output=True, text=True, timeout=120,
                       env={k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC")})
    assert p.returncode == 0, p.stderr[-2000:]
    r = json.loads(p.stdout.strip().splitlines()[-1])
    assert r["result"] is None and r["detail"].startswith("disk guard")


def test_a1_paid_session_refuses_without_authorization_and_while_closed(tmp_path):
    import scale001_m4a1_coder as A
    closed = json.loads(A.BUDGET.read_text()) | {"campaign_status": "closed", "ceilings_usd": {}, "active_spending_authorization_usd": 0}
    (tmp_path / "budget.json").write_text(json.dumps(closed))                   # a closed budget, independent of the repository's current state
    real_ledger = A.LEDGER
    A.BUDGET, A.AUTH, A.LEDGER = tmp_path / "budget.json", tmp_path / "missing_auth.json", tmp_path / "ledger.json"
    with pytest.raises(SystemExit, match="no paid authorization record"):
        A.synthesize(str(tmp_path / "run"))
    auth = tmp_path / "auth.json"
    auth.write_text(json.dumps({"authorized_single_session": True, "user_confirmed_actual_balance_usd": 8.5, "session_cap_usd": 3.0}))
    A.AUTH, A.readiness = auth, (lambda: {"items_sha_ok": True, "disk_ok": True, "gpu_cap_h": 4.0, "evidence_cases": list(range(29))})
    with pytest.raises(SystemExit, match="campaign is closed"):                  # budget file closed -> refused before any client is created
        A.synthesize(str(tmp_path / "run2"))
    auth.write_text(json.dumps({"authorized_single_session": True, "user_confirmed_actual_balance_usd": 6.41, "session_cap_usd": 3.0}))
    with pytest.raises(SystemExit, match="ACTUAL balance"):
        A.synthesize(str(tmp_path / "run3"))
    auth.write_text(json.dumps({"authorized_single_session": True, "user_confirmed_actual_balance_usd": 2.9, "session_cap_usd": 3.0, "user_waived_protected_reserve": True}))
    with pytest.raises(SystemExit, match="ACTUAL balance"):                    # a waiver never allows a balance below the session cap
        A.synthesize(str(tmp_path / "run4"))
    auth.write_text(json.dumps({"authorized_single_session": True, "user_confirmed_actual_balance_usd": 6.4, "session_cap_usd": 3.0, "user_waived_protected_reserve": True}))
    with pytest.raises(SystemExit, match="campaign is closed"):                  # waiver passes the balance check; the closed budget still refuses
        A.synthesize(str(tmp_path / "run5"))
    assert not (tmp_path / "run").exists() and not (tmp_path / "run2").exists()
    if real_ledger.exists() and any(e["what"].startswith(A.EXPERIMENT) for e in json.loads(real_ledger.read_text())["entries"]):
        A.LEDGER = real_ledger                                                  # after the one authorized session: a second one is refused
        with pytest.raises(SystemExit, match="already run"):
            A.synthesize(str(tmp_path / "run6"))


# ------------------------------------------------------------------ SCALE001-M4-V1 cleanup fix (A1 incident regression tests)

CLEANUP_TEST = r'''
import json, os, sys, time
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import scale001_m4r1_toolhost as TH, scale001_m4r1_scorer as SCR, scale001_m4r1_driver as DRV, scale001_m4_simguard as SG
d = Path(sys.argv[2]); out = {}
# 1. obs/ is created by the host with mode 0777 before any request; a refused deletion never aborts close
class P:
    name = "scale001-test-none"
    def __init__(self, dd): self.dir, self.k, self.closed = dd, 0, 0
    def host_path(self, p): return self.dir / "obs" / Path(p).name
    def __call__(self, **r):
        self.k += 1
        (self.dir / "obs" / f"o{self.k}.npz").write_bytes(b"x" * 10)
        return {"obs": f"/out/obs/o{self.k}.npz"}
    def close(self): self.closed += 1; return 1.0
(d / "a").mkdir(); p = P(d / "a"); c = TH.Compact(p)
out["mode"] = oct((d / "a" / "obs").stat().st_mode & 0o777)
c(op="construct"); c(op="step"); c(op="step"); c(op="step")
os.chmod(d / "a" / "obs", 0o555)                               # deletion refused (as for root-owned files in a 755 dir)
c.close(); os.chmod(d / "a" / "obs", 0o777)
out["closed_after_refusal"] = p.closed
out["compaction"] = json.loads((d / "a" / "compaction.json").read_text())
# 2. score(): an exception inside scoring still closes the port and verifies removal; a failed removal blocks later scores
TH.ITEMS = d / "items.json"; TH.ITEMS.write_text(json.dumps({"items": []}))
TH._scored_h = lambda: 0.0; TH._disk_refusal = lambda: None; SG.busy = lambda: None
removed = []
class FakePort(P):
    def __init__(self, label, kind): P.__init__(self, d / label); self.dir.mkdir(); self.t0 = time.time(); self.name = "scale001-test-" + label
def boom(*a, **k): raise PermissionError("simulated failure inside scoring")
SCR.ScenePort, SCR.score = FakePort, boom
SG.ensure_removed = lambda n: removed.append(n) or True
r = TH.score("/nonexistent.py", "s1")
out["s1"] = {"detail": r["detail"], "removed": removed[:]}
SG.ensure_removed = lambda n: removed.append(n) or False
out["s2"] = TH.score("/nonexistent.py", "s2")["detail"]
out["s3"] = TH.score("/nonexistent.py", "s3")["detail"]
out["s3_started"] = (d / "s3").exists()
# 3. guards fail closed
TH._DEAD.clear()
SG.busy = lambda: "another simulator is running"
out["busy"] = TH.score("/nonexistent.py", "s4")["detail"]
def bad(): raise OSError("ledger unreadable")
TH._scored_h = bad
out["guard_error"] = TH.score("/nonexistent.py", "s5")["detail"]
out["s45_started"] = (d / "s4").exists() or (d / "s5").exists()
TH.TH.OUT.write(json.dumps(out) + "\n"); TH.TH.OUT.flush()
'''


@pytest.mark.skipif(not POLICY_PY.exists(), reason="policy environment not present")
def test_toolhost_cleanup_fix_closes_and_fails_closed(tmp_path):
    p = subprocess.run([str(POLICY_PY), "-c", CLEANUP_TEST, str(ROOT), str(tmp_path)], capture_output=True, text=True, timeout=120,
                       env={k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC")})
    assert p.returncode == 0, p.stderr[-2000:]
    r = json.loads(p.stdout.strip().splitlines()[-1])
    assert r["mode"] == "0o777"                                                     # host-created, writable, before any request
    assert r["closed_after_refusal"] == 1 and r["compaction"]["not_deleted"] == 2   # 2 refused intermediate steps counted, port still closed
    assert r["s1"]["detail"].startswith("PermissionError") and r["s1"]["removed"] == ["scale001-test-s1"]
    assert "could not be stopped" in r["s2"] and "cleanup failed earlier" in r["s3"] and not r["s3_started"]
    assert r["busy"] == "another simulator is running" and "fail closed" in r["guard_error"] and not r["s45_started"]


def test_simguard_fails_closed_and_detects_clients(monkeypatch):
    import scale001_m4_simguard as SG

    def broken(*a, **k):
        raise FileNotFoundError("docker")
    monkeypatch.setattr(SG.subprocess, "run", broken)
    assert "fail closed" in SG.busy()
    monkeypatch.setattr(SG, "_containers", lambda: [])
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)  # scale001_eval_recorder_m4.py"])
    try:
        assert child.pid in SG._clients() and "one simulator at a time" in SG.busy()
    finally:
        child.kill()
