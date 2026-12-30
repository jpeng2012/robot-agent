"""AG014 (Claude-to-Qwen operational memory transfer): the three briefings, the frozen notes' hash, the Ollama adapter,
the context guard, episode isolation and the evaluation refusal. No model call and no simulator: scripted Ollama
replies and the stand-in server of test_ag012. The harness changes AG012's module state, so it runs in a subprocess."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(shutil.which("bwrap") is None, reason="bubblewrap not installed")
CODE = r"""
import json, sys, tempfile, pathlib, hashlib
sys.path.insert(0, 'tests'); sys.path.insert(0, '.'); sys.path.insert(0, 'src')
import ag014_qwen as Q, ag012_direct as D, ag012b_direct as DB, ag013_memory as M
from test_ag012 import FakeStorage, ACTS
out, t = {}, pathlib.Path(tempfile.mkdtemp())
base = M._BASE_BRIEFING(ACTS)
notes = (Q.NOTES_DIR / "notes_frozen.txt").read_text()
texts = {}
for arm in ("Q0", "Q1", "QP"):
    sha = Q.set_arm(arm)
    texts[arm] = D.briefing(ACTS); out["sha_" + arm] = sha
out.update(q0_is_base=texts["Q0"] == Q.M._BASE_BRIEFING(ACTS) + Q.INTERFACE_DOC.format(), doc_is_generic=not any(w in Q.INTERFACE_DOC for w in ("0.7", "-0.8", "unload", "vertical", "depth")), q1_starts_with_q0=texts["Q1"].startswith(texts["Q0"]), q1_has_notes=notes in texts["Q1"], qp_starts_with_q0=texts["QP"].startswith(texts["Q0"]),
           same_length=len(texts["Q1"]) == len(texts["QP"]), qp_has_notes=notes[:200] in texts["QP"], qp_only_restates=(base * 5).startswith(texts["QP"][len(texts["Q0"]) + len(Q.PLACEBO_BLOCK.format(text="")):]),
           notes_sha=hashlib.sha256(notes.encode()).hexdigest(), limits={k: Q.LIMITS[k] == DB.LIMITS[k] for k in ("max_turns", "cell_s", "max_episode_steps", "decisions", "result_chars", "op_timeout_s", "episode_cap_usd")},
           model=Q.LIMITS["model"], dev=[Q.DEV_RANGE, Q.DEV_CASES], practice=M.PRACTICE, pilot=D.ORDER)
bodies = []
CELL = "print('CARRY', 'memo' in globals())\nmemo = 1\nprint(sim.observe()['steps_used'])"
def scripted():
    n = {"i": 0}
    def post(body):
        bodies.append(body); n["i"] += 1
        if n["i"] == 1:
            return {"message": {"content": "", "tool_calls": [{"function": {"name": "run_python", "arguments": "{broken"}}]}, "prompt_eval_count": 900, "eval_count": 40}
        if n["i"] == 2:
            return {"message": {"content": "", "thinking": "hm", "tool_calls": [{"function": {"name": "run_python", "arguments": {"code": CELL}}}]}, "prompt_eval_count": 1100, "eval_count": 60, "done_reason": "stop"}
        return {"message": {"content": "```python\nsim.observe()\n```"}, "prompt_eval_count": 1300, "eval_count": 30}
    return Q.qwen_step(post=post)
srv = FakeStorage(blocks=2)
rows = [Q.run_episode(srv, arm, 2, 6000, t, scripted) for arm in ("Q0", "Q1")]
out["rows"] = [{k: r[k] for k in ("arm", "end", "turns", "cells", "malformed_tool_calls", "code_in_text_replies", "replies_without_tool_call", "prompt_tokens_max", "notes_sha256", "estimated_cost_usd", "success")} for r in rows]
out["carry"] = [("CARRY True" in l) for r in ("Q0", "Q1") for l in open(t / r / "transcript_2_6000.jsonl") if "CARRY" in l and "\"kind\": \"tool\"" in l]
out["first_bodies"] = [{"system_is_briefing": b["messages"][0]["content"] == texts[a], "n": len(b["messages"]), "opts": b["options"], "think": b["think"], "tools": [x["function"]["name"] for x in b["tools"]], "model": b["model"]} for a, b in zip(("Q0", "Q1"), (bodies[0], bodies[3]))]
out["third_body_roles"] = [m["role"] for m in bodies[2]["messages"]]
out["third_body_call"] = bodies[2]["messages"][-2].get("tool_calls")
made = []
r = Q.run_episode(srv, "Q1", 2, 6001, t / "ctx", lambda: Q.qwen_step({**Q.QWEN, "num_ctx": 5000}, post=lambda b: made.append(1) or {}))
out["context"] = {"end": r["end"], "turns": r["turns"], "calls_made": len(made)}
trunc = Q.run_episode(srv, "Q0", 2, 6002, t / "trunc", lambda: Q.qwen_step(post=lambda b: {"message": {"content": "", "tool_calls": [{"function": {"name": "run_python", "arguments": {"code": "print(1)"}}}]}, "prompt_eval_count": Q.QWEN["num_ctx"], "eval_count": 5}))
out["truncated"] = {"end": trunc["end"], "cells": trunc["cells"]}
try:
    Q.frozen_protocol(); out["evaluate"] = "ran"
except SystemExit as e:
    out["evaluate"] = str(e)
sys.stderr.write("RESULT" + json.dumps(out, default=str) + "\n")
"""


@pytest.fixture(scope="module")
def o():
    r = subprocess.run([sys.executable, "-c", CODE], cwd=str(ROOT), capture_output=True, text=True)
    lines = [x for x in (r.stderr + r.stdout).splitlines() if x.startswith("RESULT")]
    assert lines, (r.stderr + r.stdout)[-3000:]
    return json.loads(lines[0][6:])


def test_arms_differ_only_in_the_text_after_the_generic_briefing(o):
    assert o["q0_is_base"] and o["doc_is_generic"] and o["q1_starts_with_q0"] and o["q1_has_notes"] and o["qp_starts_with_q0"]
    assert o["same_length"] and not o["qp_has_notes"] and o["qp_only_restates"]                 # the placebo adds length and no experience
    assert o["sha_Q1"] == o["notes_sha"] == "29597e6f5a4cb0f84da1b703e07014ec12198a277337084a3448933abc4a75f0" and o["sha_Q0"] is None and o["sha_QP"] is None


def test_ag012bs_physical_limits_are_kept_and_feasibility_seeds_are_unused_development_seeds(o):
    assert all(o["limits"].values()) and o["model"] == "qwen3:8b"
    seeds = {s for _, s in o["dev"][1]}
    assert o["dev"][0] == "6040-6049" and not seeds & {s for _, s in o["practice"]} and not seeds & {s for _, s in o["pilot"]}


def test_the_adapter_passes_the_briefing_tools_and_fixed_options_and_measures_interface_failures(o):
    for b in o["first_bodies"]:
        assert b["system_is_briefing"] and b["n"] == 2 and b["tools"] == ["run_python", "finish"] and b["model"] == "qwen3:8b"
        assert b["opts"] == {"num_ctx": 32768, "num_predict": 4096, "temperature": 0.0, "seed": 0}
    assert o["third_body_roles"] == ["system", "user", "assistant", "tool", "assistant", "tool"] and o["third_body_call"][0]["function"]["name"] == "run_python"
    for r in o["rows"]:
        assert r["turns"] == 3 and r["cells"] == 2 and r["malformed_tool_calls"] == 1 and r["code_in_text_replies"] == 1 and r["replies_without_tool_call"] == 1
        assert r["end"] == "the model ended its turn without finishing" and r["prompt_tokens_max"] == 1300 and r["estimated_cost_usd"] == 0.0 and r["success"] is False
    assert o["rows"][0]["notes_sha256"] is None and o["rows"][1]["notes_sha256"]


def test_each_episode_starts_with_a_new_interpreter(o):
    assert o["carry"] == [False, False]


def test_a_prompt_that_would_not_fit_the_context_is_never_sent_and_a_truncated_one_is_not_used(o):
    assert o["context"] == {"end": "context limit", "turns": 0, "calls_made": 0}
    assert o["truncated"] == {"end": "context limit", "cells": 0}


def test_the_protected_evaluation_refuses_without_a_frozen_protocol(o):
    assert "not frozen" in o["evaluate"]
