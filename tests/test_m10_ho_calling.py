"""M10 handover calling rule (m10_ho_calling, scale001_eval_recorder_m10ho): pure rules, and the frozen recorder driven
through the new client on CPU (tests/m10_ho_calling_drive.py: stand-ins for the simulator client, pi0.5 and the program)."""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import m10_ho_calling as CR  # noqa: E402

PY = ROOT.parent / "external/scale001/policy-venv/bin/python"
SCENARIOS = ("none", "decline", "move", "partial", "failed_start", "mixed", "old_rule")


# ------------------------------------------------------------------ rules
def test_classify():
    assert CR.classify("abstain", 0, 0) == CR.classify("completed", 0, 0) == CR.classify("handoff", 0, 0) == CR.OBSERVATION
    assert CR.classify("rejected_action", 0, 0) == CR.classify("load_error", 0, 0) == CR.classify("timeout_or_sandbox_error", 0, 0) == CR.FAILED
    assert CR.classify("abstain", 30, 30) == CR.classify("step_budget", 300, 300) == CR.PHYSICAL
    assert CR.classify("rejected_action", 20, 20) == CR.classify("episode_end", 50, 10) == CR.PARTIAL
    assert CR.classify("abstain", 5, 0) == CR.PHYSICAL                      # accepted but not yet executed is not unchanged
    assert CR.classify("abstain", None, 0) != CR.OBSERVATION and CR.classify("abstain", 0, None) != CR.OBSERVATION


def test_limits():
    obs, att = {"kind": CR.OBSERVATION}, {"kind": CR.PHYSICAL}
    assert CR.refusal([obs] * 5) is None and CR.refusal([obs] * 6) == "invocation limit"
    assert CR.refusal([att]) is None and CR.refusal([att, obs, {"kind": CR.PARTIAL}]) == "physical attempt limit"
    assert CR.refusal([{"end": "load_error"}, att]) == "physical attempt limit"          # a call that could not start counts
    assert CR.refusal([obs] * 2, max_interventions=2) == "invocation limit"
    assert [k for k in (CR.OBSERVATION, *CR.ATTEMPTS) if CR.keeps_policy_queue(k)] == [CR.OBSERVATION]


# ------------------------------------------------------------------ the recorder, driven
@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    if not PY.exists():
        pytest.skip("policy interpreter not present")
    out = {}
    for s in SCENARIOS:
        d = tmp_path_factory.mktemp(s)
        p = subprocess.run([str(PY), "-B", str(ROOT / "tests/m10_ho_calling_drive.py"), str(d), s], capture_output=True, text=True, timeout=300,
                           env={**{k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC")}, "CUDA_VISIBLE_DEVICES": ""})
        assert p.returncode == 0, p.stderr[-2000:]
        out[s] = json.loads(p.stdout.strip().splitlines()[-1])
    return out


def kinds(r):
    return [i.get("kind") for i in r["invocations"]]


def test_pure_decline_keeps_pending_chunk_and_cursor(runs):
    d, n = runs["decline"], runs["none"]
    assert kinds(d) == [CR.OBSERVATION] * 6
    assert d["predicted_at"] == n["predicted_at"] == list(range(0, 900, 50))      # no extra prediction at any call
    assert [x["planned_for"] for x in d["trace"]] == [x["planned_for"] for x in n["trace"]]  # every executed action is pi0.5's, in order
    assert all(e["policy_queue_kept"] for e in d["calling_log"] if e["kind"] == "call_end")


def test_physical_call_hands_back_with_a_fresh_prediction(runs):
    m = runs["move"]
    assert kinds(m) == [CR.PHYSICAL] * 2
    for i in m["invocations"]:                                   # pi0.5 predicts at the hand-back step, from that step's observation
        assert i["start_step"] + 30 in m["predicted_at"]
    assert not any(e["policy_queue_kept"] for e in m["calling_log"] if e["kind"] == "call_end")
    assert all(c["release_step"] % 60 == 1 for c in m["candidates"])                  # the program's own openings never trigger a call
    assert any(e["kind"] == "internal_gripper_event" for e in m["calling_log"])


def test_partial_or_failed_call_is_not_an_unchanged_state(runs):
    p, f = runs["partial"], runs["failed_start"]
    assert kinds(p)[0] == CR.PARTIAL and 6 + 20 in p["predicted_at"]
    assert kinds(f)[0] == CR.FAILED and 6 in f["predicted_at"]                        # fail closed: hand back with a queue clear
    assert kinds(p)[1:] == kinds(f)[1:] == [CR.OBSERVATION] * 5                       # one attempt used, the second still free
    assert p["remaining"][0] == 900 - p["calls"][0]["step"]                          # no episode budget: the frozen count to the episode limit


def test_calls_stay_bounded(runs):
    d, m, x = runs["decline"], runs["move"], runs["mixed"]
    assert len(runs["decline"]["calls"]) == CR.TOTAL_MAX
    assert {c["not_acted_because"] for c in d["candidates"] if not c["acted"]} == {"invocation limit"}
    assert {c["not_acted_because"] for c in m["candidates"] if not c["acted"]} == {"physical attempt limit"}
    assert kinds(x) == [CR.OBSERVATION, CR.PHYSICAL, CR.OBSERVATION, CR.PHYSICAL] and len(x["calls"]) == 4
    assert all(len(r["invocations"]) <= CR.TOTAL_MAX for r in runs.values())


def test_plans_without_the_new_rule_run_as_before(runs):
    o = runs["old_rule"]
    assert kinds(o) == [None] * len(o["invocations"]) and o["calling_log"] == []
    assert all(i["start_step"] in o["predicted_at"] for i in o["invocations"])         # a decline still makes pi0.5 predict again
    assert runs["none"]["invocations"] == [] and o["max_invocations_frozen"] == 2


def test_frozen_clients_unchanged():
    sha = lambda p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()  # noqa: E731
    assert sha("scale001_eval_recorder_m4.py").startswith("e5f757fc3bb2")
    assert sha("scale001_eval_recorder_m4rc.py").startswith("6778ef29fe0c")
    assert sha("scale001_eval_recorder_m4rc_e2e.py").startswith("39515042cf11")
    assert sha("scale001_m3_runtime.py").startswith("3e92ccf7e4d2")
