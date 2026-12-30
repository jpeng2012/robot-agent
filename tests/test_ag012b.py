"""AG012-B: the one controlled change (36 replies) and nothing else; AG012's frozen files untouched. No model call, no simulator."""
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
bwrap = pytest.mark.skipif(shutil.which("bwrap") is None, reason="bubblewrap not installed")
CODE = """
import json, sys
sys.path.insert(0, 'tests'); sys.path.insert(0, '.'); sys.path.insert(0, 'src')
import ag012b_direct as B, ag012_direct as D
from test_ag012 import FakeStorage, scripted, ACTS
out = {"limits_changed": sorted(k for k in B.LIMITS if B.LIMITS[k] != %r[k]), "max_turns": B.LIMITS["max_turns"], "order": B.ORDER == D.ORDER, "provider": B.PROVIDER == D.PROVIDER, "experiment": D.EXPERIMENT,
       "briefing_36": "at most 36 replies" in D.briefing(ACTS), "briefing_12": "at most 12 replies" in D.briefing(ACTS)}
import tempfile, pathlib
t = pathlib.Path(tempfile.mkdtemp())
(t / "budget.json").write_text(json.dumps({"campaign_cap_usd": 75.0, "ceilings_usd": {"AG012B": 0.7}}))
rows = B.series(FakeStorage(blocks=2), [(2, 6000), (2, 6001)], scripted(["print(1)"] * 20, usage=(200, 50)), t / "s", str(t / "ledger.json"), budget=str(t / "budget.json"))
out["turns"] = rows[0]["turns"]; out["end"] = rows[0]["end"]; out["second_executed"] = rows[1]["executed"]
out["ledger"] = [e["what"] for e in json.loads((t / "ledger.json").read_text())["entries"]]
sys.stderr.write("RESULT" + json.dumps(out) + "\\n")
"""


@bwrap
def test_only_the_reply_allowance_changes_and_the_harness_is_ag012s(tmp_path):
    import ag012_direct as D
    base = dict(D.LIMITS)                                                       # read before ag012b is imported anywhere in this process
    r = subprocess.run([sys.executable, "-c", CODE % base], cwd=str(ROOT), capture_output=True, text=True)
    line = next(x for x in (r.stderr + r.stdout).splitlines() if x.startswith("RESULT"))
    o = json.loads(line[6:])
    assert o["limits_changed"] == ["max_turns"] and o["max_turns"] == 36 and o["order"] and o["provider"] and o["experiment"] == "AG012B"
    assert o["briefing_36"] and not o["briefing_12"]
    assert o["turns"] == 21 and o["end"] == "finished by the model"            # twenty cells and the finish: past AG012's twelve
    assert o["second_executed"] is True and o["ledger"][0].startswith("AG012B direct execution")
    assert base["max_turns"] == 12 and D.LIMITS["max_turns"] == 12              # importing AG012 alone is unchanged


def test_ag012s_frozen_files_and_records_are_untouched_and_the_paid_run_needs_a_freeze():
    p = json.loads((ROOT / "docs/agent_ag012/protocol.json").read_text())
    for f, h in p["files_sha256"].items():
        assert hashlib.sha256((ROOT / f).read_bytes()).hexdigest() == h, f
    src = (ROOT / "ag012b_direct.py").read_text()
    assert src.count("C1.claude_step(") == 1 and "frozen_protocol()\n        if (OUT" in src and '"max_turns": 36' in src
    assert "ag012/pilot" not in src and "transcript" not in src                 # nothing of AG012's conversations or outcomes is read
