"""M10 turn 76: E1 compatibility rules (R2, R4-R7, R11) and the frozen-rule hash, on synthetic inputs (no simulator, no model)."""
import hashlib
import json
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PY = ROOT.parent / "external/scale001/policy-venv/bin/python"
COMPAT = ROOT / "docs/scale001/m10/handover/compat"
needs_policy = pytest.mark.skipif(not PY.exists(), reason="policy environment not present")

CODE = r"""
import json, sys
sys.path.insert(0, sys.argv[1])
import m10_compat_e1 as E
box = [[-1.0, 1.0]] * 12
sup = {"tasks": {"t": {"phases": {
    "Lopen_Ropen": {"steps": 500, "joint_support": box, "contact_support": ["none|none", "fingers|none"]},
    "Lclosed_Rclosed": {"steps": 50}}}}}
s = [0.0] * 6 + [1.0] + [0.0] * 6 + [1.0]
wrist = list(s); wrist[5] = -2.6
closed = list(s); closed[6] = 0.2; closed[13] = 0.49
objs = {"box"}
rec = {"contacts": [["fl_link7", "box"], ["table", "fr_link3"], ["box", "fr_link2"]]}
out = {
  "phase_open": E.phase(s), "phase_closed": E.phase(closed),
  "pair": E.contact_pair(rec, objs), "pair_none": E.contact_pair(None, objs),
  "ok": E.verdicts("t", s, ("none", "none"), sup),
  "wrist": E.verdicts("t", wrist, ("none", "none"), sup),
  "contact": E.verdicts("t", s, ("arm", "none"), sup),
  "fingers": E.verdicts("t", s, ("fingers", "none"), sup),
  "nopriv": E.verdicts("t", s, None, sup),
  "thin": E.verdicts("t", closed, ("none", "none"), sup),
}
evs = [{"outcome": "success", "rules": out["ok"]}, {"outcome": "success", "rules": out["wrist"]},
       {"outcome": "failure", "rules": out["wrist"]}, {"outcome": "failure", "rules": out["ok"]},
       {"outcome": "failure", "rules": out["thin"]}]
out["table_joint"] = E.table(evs, "joint")
out["table_combined"] = E.table(evs, "combined")
print(json.dumps(out))
"""


def run():
    p = subprocess.run([str(PY), "-B", "-c", CODE, str(ROOT)], capture_output=True, text=True, timeout=120, cwd=str(ROOT),
                       env={**{k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC")}, "CUDA_VISIBLE_DEVICES": ""})
    assert p.returncode == 0, p.stderr[-3000:]
    return json.loads(p.stdout.strip().splitlines()[-1])


def test_rules_frozen_hash_matches():
    f = json.loads((COMPAT / "freeze.json").read_text())
    assert hashlib.sha256((COMPAT / f["rules_file"]).read_bytes()).hexdigest() == f["rules_sha256"]
    for name in ("support.json", "evaluation.json"):
        assert json.loads((COMPAT / name).read_text())["rules_sha256"] == f["rules_sha256"]


@needs_policy
def test_rules_on_synthetic_states():
    o = run()
    assert o["phase_open"] == "Lopen_Ropen" and o["phase_closed"] == "Lclosed_Rclosed"     # open means >= 0.5
    assert o["pair"] == ["fingers", "arm"]                     # table contact ignored; any non-finger link is "arm"
    assert o["pair_none"] == ["none", "none"]
    assert o["ok"]["combined"] == "compatible"
    w = o["wrist"]
    assert w["joint"]["verdict"] == "incompatible" and w["joint"]["outside"][0]["joint"] == 5 and w["combined"] == "incompatible"
    assert o["contact"]["contact"]["verdict"] == "incompatible" and o["contact"]["joint"]["verdict"] == "compatible"
    assert o["fingers"]["combined"] == "compatible"                                        # contact is not forbidden
    assert o["nopriv"]["contact"]["verdict"] == "undetermined" and o["nopriv"]["combined"] == "undetermined"
    assert o["thin"]["joint"]["verdict"] == "undetermined" and o["thin"]["combined"] == "undetermined"   # < 200 steps


@needs_policy
def test_confusion_table():
    t = run()["table_joint"]
    assert (t["success"], t["failure"]) == (2, 3)
    assert (t["correct_accept"], t["false_alarm"], t["true_alarm"], t["missed_failure"], t["undetermined_failure"]) == (1, 1, 1, 1, 1)
    assert run()["table_combined"] == t
