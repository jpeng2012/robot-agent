"""AG014 per-skill alternative: the three system texts, the token-matched placebo, the native Ollama client, the
context guard and the restriction to three tools. No model call and no simulator."""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
import ag006_agent as G6  # noqa: E402
import ag014_perskill as PS  # noqa: E402
from robot_agent.llm import ToolCall  # noqa: E402
from test_ag012 import ACTS  # noqa: E402

NOTES = (PS.NOTES_DIR / "notes_frozen.txt").read_text()


def test_arms_share_the_generic_text_and_differ_only_in_the_memory_block():
    p0, s0 = PS.system_text("P0", ACTS, 3)
    p1, s1 = PS.system_text("P1", ACTS, 3)
    pp, sp = PS.system_text("PP", ACTS, 3)
    assert p1.startswith(p0) and pp.startswith(p0) and NOTES in p1 and NOTES[:200] not in pp and s0 is None
    assert s1 == hashlib.sha256(NOTES.encode()).hexdigest() == "29597e6f5a4cb0f84da1b703e07014ec12198a277337084a3448933abc4a75f0"
    assert "INTERFACE REMINDERS" in p0 and "60 tool calls" in p0 and "108 tool calls" in PS.system_text("P0", ACTS, 7)[0]
    for word in ("run_python", "interpreter", "planner", "capabilit"):                         # the generic text names no tool that is not offered
        assert word not in p0


def test_the_placebo_has_the_notes_token_length_and_holds_no_experience():
    info, text = json.loads((PS.PLACEBO.parent / "placebo.json").read_text()), PS.PLACEBO.read_text()
    assert info["sha256"] == hashlib.sha256(text.encode()).hexdigest() == PS.system_text("PP", ACTS, 3)[1]
    assert abs(info["placebo_tokens"] - info["notes_tokens"]) <= 0.01 * info["notes_tokens"]
    for forbidden in ("0.7", "-0.8", "Scene 1", "vertical", "upright", "worked", "practice", "stuck", "slot", "wasted", "unload", "depth 0"):   # no parameter advice, strategy or experience
        assert forbidden not in text, forbidden
    assert text.count("\n- ") > 20 and "RESTATED" in text                                       # bullets and section headers, like the notes
    built, meta = PS.build_placebo(ACTS, count=lambda t: len(t.split()))                        # deterministic stand-in tokenizer
    assert abs(meta["placebo_tokens"] - meta["notes_tokens"]) <= 12 and built.startswith("DOCUMENTATION, RESTATED (copy 1)")


def test_the_client_sets_the_context_explicitly_and_only_offered_tools_reach_the_loop():
    bodies = []

    def post(body):
        bodies.append(body)
        return {"message": {"content": "", "tool_calls": [{"function": {"name": "run_planner", "arguments": {}}}, {"function": {"name": "execute_skill", "arguments": "{broken"}}]}, "prompt_eval_count": 900, "eval_count": 30}
    llm = PS.NativeQwen(post=post)
    tools = [t for t in G6.tools_for({}, ACTS, None) if t["name"] in PS.TOOLS_OFFERED]
    msgs = [{"role": "user", "content": "Task"}, {"role": "assistant", "text": "", "tool_calls": [ToolCall(id="a", name="observe_scene", args={})]}, {"role": "tool", "tool_call_id": "a", "name": "observe_scene", "content": {"status": "ok"}}]
    turn = llm.step("SYS", msgs, tools)
    b = bodies[0]
    assert b["options"] == {"num_ctx": 32768, "num_predict": 2048, "temperature": 0.0, "seed": 0} and b["think"] is False and b["model"] == "qwen3:8b"
    assert [m["role"] for m in b["messages"]] == ["system", "user", "assistant", "tool"] and b["messages"][0]["content"] == "SYS"
    assert sorted(t["function"]["name"] for t in b["tools"]) == ["execute_skill", "finish", "observe_scene"]
    assert [tc.name for tc in turn.tool_calls] == ["not_offered:run_planner", "execute_skill"] and turn.tool_calls[1].args == "{broken"
    assert llm.calls[0]["malformed_tool_calls"] == 1 and llm.calls[0]["tool_calls"] == 2


def test_a_prompt_that_would_not_fit_is_never_sent_and_a_cut_prompt_is_not_used():
    made = []
    small = PS.NativeQwen({**PS.QWEN, "num_ctx": 2500}, post=lambda b: made.append(1) or {})
    assert small.step("S" * 4000, [{"role": "user", "content": "x"}], []).tool_calls == [] and small.context_limit and not made
    cut = PS.NativeQwen(post=lambda b: {"message": {"tool_calls": [{"function": {"name": "finish", "arguments": {}}}]}, "prompt_eval_count": PS.QWEN["num_ctx"], "eval_count": 1})
    assert cut.step("S", [{"role": "user", "content": "x"}], []).tool_calls == [] and cut.context_limit
    assert cut.step("S", [{"role": "user", "content": "x"}], []).meta == {"context_limit": True}           # stays ended
