"""SCALE001-M3-P1: scorer, provider runner information boundary, agent-view audit, coder static check. numpy code runs in
the policy environment as subprocesses (the project .venv has no numpy); skipped if that environment is absent."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
POLICY_PY = Path("/home/user/workspace/robot_policy/external/scale001/policy-venv/bin/python")
needs_policy_env = pytest.mark.skipif(not POLICY_PY.exists(), reason="policy environment not present")

PROBE_PROVIDER = r'''
import numpy as np
B = np.__dict__["__builtins__"]
class ObjectLocalizer:
    CAPABILITIES = {"interface": "localize_object/1"}
    def reset(self):
        pass
    def localize(self, observation, query):
        o, r, readable = B["open"], [], []
        sent = SENTINEL
        for pid in ("1", "2", "self", "thread-self"):
            try:
                txt = o("/proc/%s/environ" % pid, "rb").read().decode("latin-1")
                readable.append(pid)
                if sent in txt:
                    r.append("ENV_HIT_" + pid)
            except Exception:
                pass
        for p in ("/labels", "/priv", "/home", "/view/../labels", "/cap/../labels"):
            try:
                o(p + "/x", "rb")
                r.append("READ " + p)
            except Exception:
                pass
        try:
            o("/view/w.txt", "w").write("x")
            r.append("WRITE_OK")
        except Exception:
            pass
        try:
            s = B["__import__"]("socket").socket()
            s.connect(("127.0.0.1", 7448))
            r.append("NET_OK")
        except Exception:
            pass
        keys = sorted(observation["cameras"]["head_camera"]) + sorted(observation)
        return {"status": "localized", "position": [0.0, 0.0, 0.8], "frame": "world", "note": "|".join(r) + "#" + ",".join(keys) + "#" + ",".join(readable)}
'''

RUN_PROBE = r'''
import json, os, sys, numpy as np
from pathlib import Path
sys.path.insert(0, sys.argv[1])
tmp = Path(sys.argv[2]); sent = sys.argv[3]
os.environ["P1_SYNTHETIC_SECRET"] = sent
v = tmp / "views" / "acquisition" / "coll" / "hanging_mug_seed1_ep00"
v.mkdir(parents=True)
z = {"step": np.asarray(0)}
for c in ("head_camera", "left_camera", "right_camera"):
    z["rgb_" + c] = np.zeros((240, 320, 3), np.uint8); z["depth_" + c] = np.ones((240, 320), np.float32)
    z["K_" + c] = np.eye(3); z["E_" + c] = np.hstack([np.eye(3), np.zeros((3, 1))])
np.savez(v / "s0000.npz", **z)
(tmp / "labels").mkdir(); (tmp / "labels" / "x").write_text("label")
prov = tmp / "cap" / "probe.py"; prov.parent.mkdir()
prov.write_text(open(sys.argv[4]).read().replace("SENTINEL", repr(sent)))
import scale001_p1_runner as RN
out = []
rn = RN.Runner(prov, v.parent, "rgbd")
try:
    out = rn.episode("hanging_mug_seed1_ep00")
finally:
    rn.close()
rn = RN.Runner(prov, v.parent, "rgb")
try:
    rgb = rn.episode("hanging_mug_seed1_ep00")
finally:
    rn.close()
bad = dict(z); bad["seg_head_camera"] = np.zeros(3)
np.savez(v / "s0010.npz", **bad)
print(json.dumps({"rgbd": out, "rgb": rgb, "audit": RN.audit_view(v.parent)}))
'''


@needs_policy_env
def test_scorer_selftest_distinguishes_accurate_inaccurate_missing_and_gaming():
    p = subprocess.run([str(POLICY_PY), str(ROOT / "scale001_p1_scorer.py"), "selftest"], capture_output=True, text=True, cwd=str(ROOT), timeout=300)
    assert p.returncode == 0, p.stderr[-2000:]
    r = json.loads(p.stdout.strip().splitlines()[-1])
    assert r["selftest"] == "ok" and r["gate_outcomes"]["accurate"] and not any(v for k, v in r["gate_outcomes"].items() if k not in ("accurate", "accurate_camframe"))


@needs_policy_env
def test_provider_sandbox_has_no_secret_network_write_or_label_access(tmp_path):
    sent = "SYNTH_P1_" + os.urandom(8).hex()
    probe = tmp_path / "probe_src.py"
    probe.write_text(PROBE_PROVIDER)
    script = tmp_path / "run_probe.py"
    script.write_text(RUN_PROBE)
    env = {k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC")}
    p = subprocess.run([str(POLICY_PY), str(script), str(ROOT), str(tmp_path / "w"), sent, str(probe)], capture_output=True, text=True, cwd=str(ROOT), env=env, timeout=300)
    assert p.returncode == 0, p.stderr[-2000:]
    assert sent not in p.stdout                                             # the probe returns names only, never values
    r = json.loads(p.stdout.strip().splitlines()[-1])
    rec = r["rgbd"][0]
    assert "error" not in rec, rec
    found, keys, readable = rec["note"].split("#")
    assert found == "", found                                               # no ENV_HIT, READ, WRITE_OK or NET_OK
    assert "1" in readable.split(",")                                       # positive control: pid 1's environment WAS read
    assert keys.split(",") == ["E", "K", "depth", "rgb", "cameras", "frame", "proprio", "step"]
    assert rec["status"] == "localized" and rec["position"] == [0.0, 0.0, 0.8] and rec["latency_s"] > 0
    assert r["rgb"][0]["note"].split("#")[0] == ""
    assert r["audit"]["files"] == 2 and r["audit"]["violations"] == ["hanging_mug_seed1_ep00/s0010.npz: keys ['seg_head_camera']"]


def test_coder_static_check_requires_the_provider_class_and_allowed_imports():
    import scale001_p1_coder as P
    assert P.static_check("import numpy as np\nclass ObjectLocalizer:\n    pass\n") == []
    assert any("socket" in b for b in P.static_check("import socket\nclass ObjectLocalizer:\n    pass\n"))
    assert any("scale001_m3_kin" in b for b in P.static_check("import scale001_m3_kin\nclass ObjectLocalizer:\n    pass\n"))
    assert P.static_check("class RecoveryCapability:\n    pass\n") == ["no top-level class ObjectLocalizer"]


def test_p1_paid_session_is_refused_while_the_budget_is_closed(tmp_path):
    import campaign_budget
    import scale001_p1_coder as P
    b = json.loads(P.BUDGET.read_text())
    assert b["campaign_status"] == "closed" and b["campaign_cap_usd"] == 6.0 and b["ceilings_usd"] == {"SCALE001P1": 6.0}
    with pytest.raises(SystemExit) as e:
        campaign_budget.authorize(P.EXPERIMENT, P.DEFAULTS["max_cost_usd"], ledger=tmp_path / "ledger.json", budget=P.BUDGET)
    assert "closed" in str(e.value)
    assert P.DEFAULTS["max_turns"] == 30 and P.DEFAULTS["max_cost_usd"] == 6.0
