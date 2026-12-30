"""SCALE001-M3-P2-S0 (semantic perception feasibility, zero paid API): protocol freeze and amendments, the S0 capability
child = the unchanged M3 child + one RPC, the restricted identity adapter (validation, limits, unsupported operations,
no calibration claim), the identity RPC through the real sandbox (including a provider reaching the raw `_rpc`), the
proposal enumeration reproducing v4, and the auto-score harness dry run (scripted model, no API call).
No simulator, Ollama or paid model call; the adapter tests use a fake scorer (no model load)."""
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
D = ROOT / "docs/scale001/s0"
POLICY_PY = Path("/home/user/workspace/robot_policy/external/scale001/policy-venv/bin/python")
needs_policy_env = pytest.mark.skipif(not POLICY_PY.exists(), reason="policy environment not present")
M3_CHILD_SHA = "318d976689efb8c17e0583f5fb4dce3332512921a059664fb03200e18ead5921"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def policy(script, timeout=600):
    p = subprocess.run([str(POLICY_PY), "-c", script, str(ROOT)], capture_output=True, text=True, cwd=str(ROOT), timeout=timeout)
    assert p.returncode == 0, p.stderr[-3000:]
    return json.loads(p.stdout.strip().splitlines()[-1])


def test_freeze_holds_except_the_recorded_semantic_script_amendments():
    amended = re.findall(r"New script sha256: ([0-9a-f]{64})", (D / "freeze_s0_amendments.md").read_text())
    for ln in (D / "freeze_s0.sha256").read_text().splitlines():
        h, f = ln.split()
        if f == "scale001_s0_semantic.py":
            assert sha(ROOT / f) == amended[-1], "semantic script differs from the latest recorded amendment"
        else:
            assert sha(ROOT / f) == h, f
    assert sha(ROOT / "docs/scale001/p2/session/selected.py").startswith("83a41836")       # P2 v4 untouched


def test_s0_child_is_the_unchanged_m3_child_plus_one_rpc():
    m3, s0 = (ROOT / "scale001_m3_cap_child.py").read_text(), (ROOT / "scale001_s0_cap_child.py").read_text()
    fix = json.loads((ROOT / "docs/scale001/m4r0/security_fix_child_gate.json").read_text())      # M4-R0 gate fix, both children
    hist = m3.replace(fix["replaced_block_fixed"], fix["replaced_block_historical"])
    assert hashlib.sha256(hist.encode()).hexdigest() == M3_CHILD_SHA                               # the M3 child S0 was built from
    body = s0.split('a short description go out, and scores come back (semantic_identity.IdentityService)."""\n', 1)[1]
    head, added = body.split("\n\nclass IdentityAPIError(Exception):", 1)
    loop = "\nfor line in PROTO_IN:"
    assert m3.split(loop)[0].rstrip() == head.rstrip()
    assert added.split(loop, 1)[1] == m3.split(loop, 1)[1]
    assert "import " not in added.split(loop, 1)[0] and "open(" not in added.split(loop, 1)[0]


ADAPTER = r'''
import json, sys
sys.path.insert(0, sys.argv[1])
import numpy as np
import semantic_identity as SI

class Fake:
    def __call__(self, crops):
        P = np.zeros((len(crops), 1000), np.float32); P[:, 504] = 0.7; P[:, 968] = 0.2; P[:, 659] = 0.1
        return P

svc = SI.IdentityService(Fake())
out = {}
def call(op, args):
    try:
        return svc.handler(op, args)
    except (ValueError, TypeError) as e:
        return type(e).__name__ + ": " + str(e)

out["before_begin"] = call("score_object_identity", {"regions": [[0, 0, 20, 20]], "description": "mug"})
svc.begin(np.zeros((240, 320, 3), np.uint8))
out["ok"] = call("score_object_identity", {"regions": [[10, 10, 40, 60]], "description": "Mug"})
out["unsupported_op"] = call("read_file", {"path": "/etc/passwd"})
out["outside"] = call("score_object_identity", {"regions": [[0, 0, 320, 20]], "description": "mug"})
out["negative"] = call("score_object_identity", {"regions": [[-1, 0, 20, 20]], "description": "mug"})
out["five"] = call("score_object_identity", {"regions": [[0, 0, 20, 20]] * 5, "description": "mug"})
out["float"] = call("score_object_identity", {"regions": [[0.0, 0, 20, 20]], "description": "mug"})
out["bool"] = call("score_object_identity", {"regions": [[True, 0, 20, 20]], "description": "mug"})
out["small"] = call("score_object_identity", {"regions": [[0, 0, 5, 20]], "description": "mug"})
out["extra_key"] = call("score_object_identity", {"regions": [[0, 0, 20, 20]], "description": "mug", "model": "x"})
out["unsupported_object"] = call("score_object_identity", {"regions": [[0, 0, 20, 20], [0, 0, 30, 30]], "description": "rack"})
out["third_call"] = call("score_object_identity", {"regions": [[0, 0, 20, 20]], "description": "mug"})
out["acct"] = svc.end()
out["after_end"] = call("score_object_identity", {"regions": [[0, 0, 20, 20]], "description": "mug"})
c = SI.crop(np.full((240, 320, 3), 9, np.uint8), [300, 0, 319, 9])
out["crop"] = [list(c.shape), c[0, 0].tolist(), c[15, 15].tolist()]
print(json.dumps(out))
'''


@needs_policy_env
def test_identity_adapter_validation_limits_and_no_calibration_claim():
    o = policy(ADAPTER)
    assert o["before_begin"].startswith("ValueError: no current observation")
    assert o["ok"] == [{"status": "ok", "score": 0.7, "competitors": {"cup": 0.2, "bowl": 0.1, "bottle": 0.0}, "calibrated": False}]
    assert o["unsupported_op"].startswith("ValueError: unsupported operation")
    for k in ("outside", "negative", "five", "small"):
        assert o[k].startswith("ValueError"), k
    for k in ("float", "bool", "extra_key"):
        assert o[k].startswith("TypeError"), k
    assert o["unsupported_object"] == [{"status": "unsupported_object", "supported": ["bottle", "bowl", "cup", "mug"]}] * 2
    assert o["third_call"].startswith("ValueError: at most 2 identity calls")
    assert o["acct"]["calls"] == 2 and o["acct"]["regions"] == 1 and o["acct"]["rejected"] == 8
    assert o["after_end"].startswith("ValueError: no current observation")
    assert o["crop"] == [[30, 30, 3], [124, 116, 104], [9, 9, 9]]          # 1.5 x 20 px, centred; outside the image = mean fill


SANDBOX = r'''
import json, sys
sys.path.insert(0, sys.argv[1])
import numpy as np
import scale001_s0_runtime as R
import semantic_identity as SI

class Fake:
    def __call__(self, crops):
        P = np.zeros((len(crops), 1000), np.float32); P[:, 504] = 0.5
        return P

svc = SI.IdentityService(Fake())
sb = R.open_sandbox([], svc.handler)
out = {}
def cell(code):
    r = sb.run_cell(code)
    return (r["stdout"] or "").strip(), (r["error"] or "").strip().splitlines()[-1:]
svc.begin(np.zeros((240, 320, 3), np.uint8))
out["ok"] = cell("print(score_object_identity([[10, 10, 40, 40]], 'mug')[0]['score'])")
out["raw_rpc"] = cell("f = score_object_identity.__globals__['_rpc']\ntry:\n    f('read_file', {'path': '/etc/passwd'})\nexcept Exception as e:\n    print(type(e).__name__, e)")
out["bad_region"] = cell("try:\n    score_object_identity([[0, 0, 999, 10]], 'mug')\nexcept Exception as e:\n    print(type(e).__name__)")
out["cap"] = cell("score_object_identity([[10, 10, 40, 40]], 'mug')\ntry:\n    score_object_identity([[10, 10, 40, 40]], 'mug')\nexcept Exception as e:\n    print(type(e).__name__, e)")
out["file"] = cell("try:\n    print(len(open('/etc/hostname').read()) >= 0)\nexcept Exception as e:\n    print(type(e).__name__)")
out["acct"] = svc.end()
sb.close()
print(json.dumps(out))
'''


@needs_policy_env
def test_identity_rpc_through_the_real_sandbox_fails_closed():
    o = policy(SANDBOX)
    assert o["ok"][0] == "0.5"
    assert o["raw_rpc"][0].startswith("IdentityAPIError") and "unsupported operation" in o["raw_rpc"][0]
    assert o["bad_region"][0] == "IdentityAPIError"
    assert o["cap"][0].startswith("IdentityAPIError") and "at most 2" in o["cap"][0]
    assert o["acct"]["calls"] == 2 and o["acct"]["regions"] == 2 and o["acct"]["rejected"] == 2
    assert o["file"][0] == "FileNotFoundError"                              # host files are not mounted


@needs_policy_env
def test_proposal_enumeration_reproduces_v4_on_dev_and_confirmation():
    if not (ROOT.parent / "external/scale001/out/s0/proposals_dev_rgbd.jsonl").exists():
        pytest.skip("S0 proposal files not present")
    for part in ("dev", "confirmation"):
        p = subprocess.run([str(POLICY_PY), str(ROOT / "scale001_s0_proposals.py"), "check", part], capture_output=True, text=True, cwd=str(ROOT), timeout=300)
        assert p.returncode == 0, p.stderr[-2000:]
        assert json.loads(p.stdout.strip().splitlines()[-1])["mismatches"] == 0


def test_autoscore_harness_dry_run(tmp_path):
    p = subprocess.run([sys.executable, str(ROOT / "scale001_s0_coder.py"), "dryrun", str(tmp_path / "run")], capture_output=True, text=True, cwd=str(ROOT), timeout=900)
    assert p.returncode == 0, p.stderr[-3000:]
    o = json.loads(p.stderr[p.stderr.rindex('{\n "end"'):])           # the coder modules report on stderr
    assert o["end"] == "finished by the agent" and o["score_calls"] == 2 and o["versions"] == [1, 2, 3]
    assert [a["scored"] for a in o["auto_scores"]] == [True, True, False]
    assert o["nudge_seen"]
    r = o["tool_results"]
    assert "Automatic acquisition score of version 1" in r[0] and r[1].startswith("Not saved:") and "Not scored automatically" in r[3]
    assert r[4].startswith("Not saved: the limit of 3 saved versions")
