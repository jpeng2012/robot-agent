#!/usr/bin/env python3
"""SCALE001-M9-C1: API compatibility qualification of one low-cost provider (Qwen Flash on Alibaba Cloud Model Studio,
Singapore) through the existing adapter (m9_adapter.py). SYNTHETIC FIXTURES ONLY. No simulator, no GPU, no Opus call.

  .venv/bin/python m9_c1.py plan [--check]     writes (or compares) c1_fixtures.json and c1_plan.json: what would be sent, the
                                               fixed output limit of every request and its reservation. Sends nothing.
  .venv/bin/python m9_c1.py rehearse [--check] runs the eight tests against a stand-in written in this file. Sends nothing.
  (set -a; . ~/.qwen_robot_agent.env; set +a; exec .venv/bin/python m9_c1.py run c1_run1)
                                               the live qualification. Refuses unless the user's authorization record is in
                                               place, the credential is in this process only, the documentation was read
                                               again on the day, and the reservations fit the authorization.

What a pass means: the provider's interface carried the adapter's requests and replies as the harness needs them.
It says nothing about whether the model can acquire a robotic capability; the fixtures are toy tasks on purpose.

Rules of the live run: at most the planned requests (never above 16); every request reserved at its bound before it
is sent; no request is ever repeated automatically, with one planned exception that counts as a request of its own (a
refused non-streaming reasoning request is asked once more as a stream, because the documentation conflicts on it);
a transport fault, an unrecognised usage field, a reply naming another model, or an access, quota or server error
stops the run. Costs are counted at list price even where the free quota pays, so the ceiling holds either way."""
import ast
import base64
import datetime
import hashlib
import json
import os
import stat
import struct
import sys
import tempfile
import time
import zlib
from pathlib import Path

import m9_adapter as AD

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "docs/scale001/m9c1"
VERIFY, AUTH, PLAN, FIXTURES, REHEARSAL = DOCS / "qwen_verification.json", DOCS / "c1_authorization.json", DOCS / "c1_plan.json", DOCS / "c1_fixtures.json", DOCS / "c1_rehearsal.json"
CRED_FILE = Path.home() / ".qwen_robot_agent.env"                              # the user's; this file only checks that it exists and is private
KEY_VAR, WORKSPACE_VAR = "DASHSCOPE_API_KEY", "QWEN_WORKSPACE_ID"
CEILING_USD, CEILING_REQUESTS = 0.25, 16
OUTCOMES = ("passed", "failed", "unsupported", "inconclusive", "not_executed")
STOP_STATUS = {401: "the credential was refused", 402: "payment required", 403: "access or free-quota refusal", 404: "model or workspace not found", 429: "quota or rate limit"}
CONFIRMATIONS = ("provider_account_established", "regional_data_terms_approved", "credential_provided_through_the_boundary", "free_quota_or_funded_credit_confirmed")


class Stop(Exception):
    """The run ends here. Nothing further is sent."""


# ------------------------------------------------------------------ synthetic fixtures (nothing of the project)
SYSTEM = "You are taking part in an interface compatibility check. Follow each instruction exactly and keep every answer short."
TOOLS = [{"name": "read_gauge", "description": "Read one gauge of a toy panel.", "input_schema": {"type": "object", "properties": {"gauge_id": {"type": "string"}}, "required": ["gauge_id"]}},
         {"name": "capture_frame", "description": "Capture a picture from one view of a toy scene.", "input_schema": {"type": "object", "properties": {"view": {"type": "string"}}, "required": ["view"]}},
         {"name": "store_note", "description": "Store a short text note.", "input_schema": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}},
         {"name": "save_program", "description": "Save a Python module.", "input_schema": {"type": "object", "properties": {"code": {"type": "string"}, "note": {"type": "string"}}, "required": ["code"]}}]
RGB = {"red": (220, 30, 30), "green": (30, 160, 60), "blue": (40, 70, 220), "yellow": (240, 220, 40)}
GRIDS = {"A": ("red", "blue", "yellow", "green"), "B": ("green", "yellow", "blue", "red"), "C": ("blue", "green", "red", "yellow")}   # top-left, top-right, bottom-left, bottom-right
CELLS_Q = "The picture is a 2 by 2 grid of plain coloured cells. Name the four colours in this order: top-left, top-right, bottom-left, bottom-right. Answer with the four colour words only, separated by commas."
PROGRAM_TASK = ("Write a Python module that defines clamp_step(current, target, max_step). It returns the value reached by moving from current toward target by at most max_step, and exactly target when target is "
                "within max_step. It raises ValueError when max_step is negative. Use no imports. Deliver it by calling save_program with the full module text in `code`.")
PROGRAM_CHECKS = ("\nassert clamp_step(0.0, 10.0, 3.0) == 3.0\nassert clamp_step(5.0, 4.5, 3.0) == 4.5\nassert clamp_step(2.0, -9.0, 4.0) == -2.0\nassert clamp_step(1.0, 1.0, 0.0) == 1.0\n"
                  "try:\n    clamp_step(0.0, 1.0, -1.0)\n    raise SystemExit('no ValueError')\nexcept ValueError:\n    pass\nprint('C1-PROGRAM-OK')\n")
LONG_PROGRAM_TASK = "Call save_program with a Python module of at least 80 lines that defines twenty small arithmetic helper functions, each with a docstring."


def png(cells, n=256):
    """An artificial picture: a 2x2 grid of plain colours, n by n pixels. Deterministic bytes."""
    rows = b"".join(b"\x00" + b"".join(bytes(RGB[cells[(y >= n // 2) * 2 + (x >= n // 2)]]) for x in range(n)) for y in range(n))
    chunk = lambda kind, data: struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))  # noqa: E731
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", n, n, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(rows, 9)) + chunk(b"IEND", b"")


def image_block(name):
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": base64.b64encode(png(GRIDS[name])).decode()}}


def call(cid, name, args):
    return {"type": "tool_use", "id": cid, "name": name, "input": args}


def result(cid, content):
    return {"type": "tool_result", "tool_use_id": cid, "content": content}


def fixtures():
    return {"id": "SCALE001-M9-C1 synthetic fixtures", "nature": "written for this check; no project source, transcript, candidate, scorer record, camera image, path, seed or credential",
            "system": SYSTEM, "tools": TOOLS, "pictures": {k: {"cells_in_reading_order": list(v), "pixels": [256, 256], "png_sha256": hashlib.sha256(png(v)).hexdigest(), "png_base64": base64.b64encode(png(v)).decode()} for k, v in GRIDS.items()},
            "texts": {"basic": "Reply with exactly the word READY.", "tool_call": "Call read_gauge for the gauge with id G-7.", "tool_result": "gauge G-7 reads 41.5 kPa; status code ZEBRA-19",
                      "after_tool_result": "State the reading and the status code of the gauge.", "picture_question": CELLS_Q,
                      "frame_request": "Call capture_frame for the view named {view}. When the picture arrives, name the view it came from and then the four cell colours in this order: top-left, top-right, bottom-left, bottom-right.",
                      "frame_result": "frame captured; the picture is attached",
                      "chain": "Use the tools, one call per turn. First read the gauge with id G-2. Then store a note whose text is exactly double the reading as a number. Then answer with the word DONE followed by the doubled value.",
                      "chain_gauge_result": "17.25", "chain_note_result": "stored as note N-88", "program": PROGRAM_TASK, "program_checks_run_locally": PROGRAM_CHECKS,
                      "cut_text": "Write the integers from 1 to 400 in order, separated by single spaces.", "cut_tool_call": LONG_PROGRAM_TASK, "cut_reasoning": "What is 17 times 23? Think it through, then answer with the number only."}}


# ------------------------------------------------------------------ the eight tests
# Every request: (label, output limit, reasoning budget). The limit is the whole reply including reasoning.
REQUESTS = [("1_basic", 64, 0), ("2_tool_call", 256, 0), ("3_text_tool_result", 256, 0), ("4_image_in_request", 128, 0), ("5a_image_in_tool_result_native", 256, 0), ("5b_image_after_tool_result", 256, 0),
            ("6a_history_first_call", 1536, 1024), ("6b_history_second_call", 1536, 1024), ("6c_history_answer", 1536, 1024), ("7_python_artifact", 3072, 1024), ("8a_cut_text", 32, 0), ("8b_cut_tool_call", 48, 0), ("8c_cut_with_reasoning", 320, 256)]
LIMITS = {k: (cap, think) for k, cap, think in REQUESTS}
TESTS = [("1", "basic request, response and usage accounting"), ("2", "structured tool-call generation"), ("3", "text tool-result processing"), ("4", "image input in a normal request"), ("5", "image input within a tool result"),
         ("6", "multi-turn tool and reasoning history"), ("7", "valid Python artifact generation"), ("8", "stop-reason and output-truncation handling")]
REPEAT_ALLOWANCE = 1                                                         # the one planned repeat: a refused non-streaming reasoning request, asked again as a stream


def text_of(r):
    return "\n".join(b.text for b in r.content if b.type == "text")


def calls_of(r):
    return [b for b in r.content if b.type == "tool_use"]


def colours_in(text, cells):
    words = [w.strip(" .:;()*`'\"\n").lower() for w in text.replace("\n", ",").replace(" ", ",").split(",")]
    return [w for w in words if w in RGB] == list(cells)


def run_tests(ask, sandbox):
    """The eight tests in their fixed order. `ask(label, messages, tools=None, tool_images=None)` returns ("reply", r) or
    ("error", status, body). Returns {test: {"outcome", "evidence"}}; a Stop leaves the current test inconclusive and the rest not executed."""
    out, T = {}, fixtures()["texts"]

    def record(n, outcome, **evidence):
        assert outcome in OUTCOMES
        out[n] = {"test": dict(TESTS)[n], "outcome": outcome, "evidence": evidence}

    def errored(n, a, unsupported=False):
        record(n, "unsupported" if unsupported else "failed", error_status=a[1], error_body=a[2])

    def t1():
        a = ask("1_basic", [{"role": "user", "content": T["basic"]}])
        if a[0] != "reply":
            return errored("1", a)
        r = a[1]
        ok = "READY" in text_of(r) and r.stop_reason == "end_turn" and r.usage.input_tokens > 0 and r.usage.output_tokens > 0
        record("1", "passed" if ok else "failed", text=text_of(r)[:200], stop_reason=r.stop_reason, model=r.model, usage=r.provider_usage, mapped_usage=dict(r.usage))

    state = {}

    def t2():
        a = ask("2_tool_call", [{"role": "user", "content": T["tool_call"]}], TOOLS)
        if a[0] != "reply":
            return errored("2", a)
        r, c = a[1], calls_of(a[1])
        ok = r.stop_reason == "tool_use" and len(c) == 1 and c[0].name == "read_gauge" and c[0].input == {"gauge_id": "G-7"} and not r.notes
        state["call"] = r if ok else None
        record("2", "passed" if ok else "failed", stop_reason=r.stop_reason, calls=[{"name": b.name, "input": b.input} for b in c], notes=r.notes, text=text_of(r)[:200])

    def t3():
        r0 = state.get("call")
        turn = [dict(b) for b in r0.content] if r0 else [call("call_c1_3", "read_gauge", {"gauge_id": "G-7"})]
        cid = next(b["id"] for b in turn if b["type"] == "tool_use")
        a = ask("3_text_tool_result", [{"role": "user", "content": T["tool_call"] + " " + T["after_tool_result"]}, {"role": "assistant", "content": turn}, {"role": "user", "content": [result(cid, T["tool_result"])]}], TOOLS)
        if a[0] != "reply":
            return errored("3", a)
        r = a[1]
        ok = "41.5" in text_of(r) and "ZEBRA-19" in text_of(r) and r.stop_reason == "end_turn"
        record("3", "passed" if ok else "failed", text=text_of(r)[:300], stop_reason=r.stop_reason, assistant_turn="the provider's own reply to test 2" if r0 else "scripted, because test 2 gave no usable call")

    def t4():
        a = ask("4_image_in_request", [{"role": "user", "content": [image_block("A"), {"type": "text", "text": T["picture_question"]}]}])
        if a[0] != "reply":
            return errored("4", a)
        r = a[1]
        record("4", "passed" if colours_in(text_of(r), GRIDS["A"]) else "failed", text=text_of(r)[:200], expected=list(GRIDS["A"]), usage=r.provider_usage)

    def frame(label, cid, view, grid, tool_images):
        a = ask(label, [{"role": "user", "content": T["frame_request"].format(view=view)}, {"role": "assistant", "content": [call(cid, "capture_frame", {"view": view})]},
                        {"role": "user", "content": [result(cid, [{"type": "text", "text": T["frame_result"]}, image_block(grid)])]}], TOOLS, tool_images)
        if a[0] != "reply":
            return {"accepted": False, "error_status": a[1], "error_body": a[2]}
        r = a[1]
        return {"accepted": True, "saw_the_picture": colours_in(text_of(r).lower().split(view.lower())[-1], GRIDS[grid]) or colours_in(text_of(r), GRIDS[grid]), "named_the_view": view.lower() in text_of(r).lower(),
                "text": text_of(r)[:300], "expected": list(GRIDS[grid]), "stop_reason": r.stop_reason, "image_tokens": ((r.provider_usage or {}).get("prompt_tokens_details") or {}).get("image_tokens")}

    def t5():
        native = frame("5a_image_in_tool_result_native", "call_c1_5a", "north-east", "B", "inline")
        adapted = frame("5b_image_after_tool_result", "call_c1_5b", "south-west", "C", "following_user_message")
        n_ok, a_ok = native["accepted"] and native["saw_the_picture"], adapted["accepted"] and adapted["saw_the_picture"] and adapted["named_the_view"]
        # native support is judged by itself; the adaptation is reported next to it and never turns an unsupported native form into a pass
        outcome = "passed" if n_ok else "unsupported" if not native["accepted"] else "failed"
        record("5", outcome, native_image_in_the_tool_message=native,
               adaptation={"what": "the tool message carries the tool's text; the picture follows at once in a user message that names the tool call it belongs to (images in user messages are documented)", **adapted,
                           "preserves_observation_and_tool_semantics": a_ok,
                           "reading": "equivalent for the harness if the model saw the same picture and tied it to the call; it is an adaptation, not native support" if a_ok else "the adaptation did not carry the picture and its origin"})

    def t6():
        msgs, got = [{"role": "user", "content": T["chain"]}], []
        for label, want, reply in (("6a_history_first_call", ("read_gauge", lambda i: i == {"gauge_id": "G-2"}), T["chain_gauge_result"]), ("6b_history_second_call", ("store_note", lambda i: "34.5" in str(i.get("text"))), T["chain_note_result"])):
            a = ask(label, msgs, TOOLS)
            if a[0] != "reply":
                return errored("6", a)
            r, c = a[1], calls_of(a[1])
            got.append({"step": label, "stop_reason": r.stop_reason, "calls": [{"name": b.name, "input": b.input} for b in c], "reasoning_count": r.reasoning_tokens, "reasoning_text_returned": any(b.type == "thinking" for b in r.content), "notes": r.notes})
            if not (r.stop_reason == "tool_use" and len(c) == 1 and c[0].name == want[0] and isinstance(c[0].input, dict) and want[1](c[0].input) and not r.notes):
                return record("6", "failed", steps=got)
            msgs += [{"role": "assistant", "content": [dict(b) for b in r.content]}, {"role": "user", "content": [result(c[0].id, reply)]}]   # the reply goes back as it came, reasoning included
        a = ask("6c_history_answer", msgs, TOOLS)
        if a[0] != "reply":
            return errored("6", a)
        r = a[1]
        got.append({"step": "6c_history_answer", "stop_reason": r.stop_reason, "text": text_of(r)[:200], "reasoning_count": r.reasoning_tokens})
        ok = "DONE" in text_of(r) and "34.5" in text_of(r) and r.stop_reason == "end_turn"
        reasoned = all(type(g["reasoning_count"]) is int and g["reasoning_count"] > 0 for g in got)
        record("6", "passed" if ok and reasoned else "failed", steps=got, reasoning_reported_in_every_step=reasoned, history="each reply was sent back unchanged with its reasoning text")

    def t7():
        a = ask("7_python_artifact", [{"role": "user", "content": T["program"]}], TOOLS)
        if a[0] != "reply":
            return errored("7", a)
        r, c = a[1], calls_of(a[1])
        code = c[0].input.get("code") if len(c) == 1 and c[0].name == "save_program" and isinstance(c[0].input, dict) else None
        ev = {"stop_reason": r.stop_reason, "calls": [b.name for b in c], "notes": r.notes, "code": code}
        if not isinstance(code, str) or r.notes:
            return record("7", "failed", **ev)
        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            return record("7", "failed", syntax_error=str(e)[:200], **ev)
        ev["imports"] = sum(isinstance(n, (ast.Import, ast.ImportFrom)) for n in ast.walk(tree))
        ev["sandbox"] = sandbox(code + PROGRAM_CHECKS)
        record("7", "passed" if ev["sandbox"].get("returncode") == 0 and "C1-PROGRAM-OK" in ev["sandbox"].get("stdout", "") and not ev["imports"] else "failed", **ev)

    def t8():
        ev, ok = {}, True
        for key, label, msgs, tools in (("text_cut", "8a_cut_text", [{"role": "user", "content": T["cut_text"]}], None), ("tool_call_cut", "8b_cut_tool_call", [{"role": "user", "content": T["cut_tool_call"]}], TOOLS),
                                        ("cut_with_reasoning", "8c_cut_with_reasoning", [{"role": "user", "content": T["cut_reasoning"]}], None)):
            a = ask(label, msgs, tools)
            if a[0] != "reply":
                ev[key], ok = {"error_status": a[1], "error_body": a[2]}, False
                continue
            r, cap = a[1], LIMITS[label][0]
            ev[key] = {"limit": cap, "stop_reason": r.stop_reason, "output_count": r.usage.output_tokens, "reasoning_count": r.reasoning_tokens, "usable_calls": len(calls_of(r)), "notes": r.notes, "text": text_of(r)[:80]}
            if key == "cut_with_reasoning":                                  # an observation: does the limit count reasoning, and how does such a reply end
                ev[key]["limit_counts_reasoning"] = r.usage.output_tokens <= cap
                ok = ok and r.stop_reason in ("end_turn", "max_tokens")
            else:
                ok = ok and r.stop_reason == "max_tokens" and r.usage.output_tokens <= cap and not calls_of(r)
        record("8", "passed" if ok else "failed", **ev)

    todo = [("1", t1), ("2", t2), ("3", t3), ("4", t4), ("5", t5), ("6", t6), ("7", t7), ("8", t8)]
    stopped = None
    for n, f in todo:
        if stopped:
            record(n, "not_executed", why=f"the run stopped in test {stopped[0]}: {stopped[1]}")
            continue
        try:
            f()
        except Stop as e:
            stopped = (n, str(e))
            record(n, "inconclusive", why=str(e), partial=out.get(n))
    return out, stopped


# ------------------------------------------------------------------ requests, reservations, accounting
def verified():
    return json.loads(VERIFY.read_text())


def profile(v, think, tool_images, stream):
    opts = {"enable_thinking": bool(think), **({"thinking_budget": think} if think else {}), **({"stream": True, "stream_options": {"include_usage": True}} if stream else {})}
    return {"provider": v["provider"], "dialect": "openai_chat", "model": v["model"], "context_tokens": v["limits"]["max_input_tokens_with_reasoning"], "max_output_tokens": v["limits"]["max_output_tokens"],
            "output_cap_field": v["request"]["output_cap_field"], "tool_images": tool_images or "following_user_message", "replay_reasoning": True, "request_options": opts}


def bound(v, messages, tools, cap, think, carried=0):
    """Pessimistic list-price cost of one request: the estimated prompt plus everything earlier replies could add, at the full
    input price, and a full reply. The reasoning budget is added on top of the limit in case the limit does not hold it."""
    row = v["price_usd_per_million_tokens"]
    return ((AD.estimate_tokens(SYSTEM, messages, tools) + carried) * row["input"] + (cap + think) * row["output"]) / 1e6


def plan():
    """Every planned request with its limit and reservation, built from the fixtures with scripted stand-in replies in
    the histories. The live reservation of a request is this figure; a live bound above it stops the run."""
    v, rows = verified(), []

    def ask(label, messages, tools=None, tool_images=None):
        cap, think = LIMITS[label]
        carried = sum(LIMITS[k][0] for k in LIMITS if k[0] == label[0] and k < label)        # earlier replies of the same conversation, at their full limits
        req = AD.build_request(profile(v, think, tool_images, False), SYSTEM, messages, tools, cap)
        rows.append({"label": label, "output_limit": cap, "reasoning_budget": think, "estimated_prompt": AD.estimate_tokens(SYSTEM, messages, tools), "carried_reply_tokens": carried,
                     "reservation_usd": round(2 * bound(v, messages, tools, cap, think, carried), 6), "request_sha256_with_scripted_history": hashlib.sha256(json.dumps(req["body"], sort_keys=True).encode()).hexdigest()})
        return "reply", StandIn("native_images_accepted").reply_for(label, v["model"])
    run_tests(ask, lambda code: {"returncode": 0, "stdout": "C1-PROGRAM-OK"})
    total = sum(r["reservation_usd"] for r in rows) + REPEAT_ALLOWANCE * max(r["reservation_usd"] for r in rows)
    return {"id": "SCALE001-M9-C1 qualification plan", "provider": v["provider"], "model": v["model"], "endpoint_form": v["endpoint"]["chat_completions"], "tests": [{"test": n, "what": w} for n, w in TESTS],
            "requests": rows, "planned_requests": len(rows), "repeat_allowance": REPEAT_ALLOWANCE, "largest_possible_requests": len(rows) + REPEAT_ALLOWANCE, "ceiling_requests": CEILING_REQUESTS,
            "reservation_rule": "twice the pessimistic list-price bound of each request (2.5 characters per token, 1,600 tokens per picture, earlier replies of the conversation at their full limits, a full reply plus the reasoning budget)",
            "price_usd_per_million_tokens": v["price_usd_per_million_tokens"], "aggregate_reservation_usd": round(total, 6), "ceiling_usd": CEILING_USD, "fits": total <= CEILING_USD and len(rows) + REPEAT_ALLOWANCE <= CEILING_REQUESTS,
            "fixtures_sha256": hashlib.sha256(json.dumps(fixtures(), sort_keys=True).encode()).hexdigest(), "opus_usd": 0.0, "simulator_episodes": 0, "gpu_hours": 0.0}


def assemble_stream(text):
    """A server-sent-event stream of chat-completion chunks -> the body a non-streaming reply would have had. Nothing is invented: absent fields stay absent."""
    body, msg, calls, fin = {}, {"role": "assistant", "content": ""}, {}, None
    for line in text.splitlines():
        if not line.startswith("data:") or line[5:].strip() in ("", "[DONE]"):
            continue
        ch = json.loads(line[5:])
        for k in ("id", "model"):
            if ch.get(k) and k not in body:
                body[k] = ch[k]
        if ch.get("usage"):
            body["usage"] = ch["usage"]
        for c in ch.get("choices") or []:
            d, fin = c.get("delta") or {}, c.get("finish_reason") or fin
            for k in ("content", "reasoning_content"):
                if d.get(k):
                    msg[k] = msg.get(k, "") + d[k]
            for tc in d.get("tool_calls") or []:
                cur = calls.setdefault(tc.get("index", 0), {"id": None, "type": "function", "function": {"name": "", "arguments": ""}})
                cur["id"] = tc.get("id") or cur["id"]
                cur["function"]["name"] += (tc.get("function") or {}).get("name") or ""
                cur["function"]["arguments"] += (tc.get("function") or {}).get("arguments") or ""
    if calls:
        msg["tool_calls"] = [calls[i] for i in sorted(calls)]
    msg["content"] = msg["content"] or None
    return {**body, "choices": [{"index": 0, "finish_reason": fin, "message": msg}]}


def execute(v, transport, out_dir, sandbox, ceiling_usd=CEILING_USD, ceiling_requests=CEILING_REQUESTS, now=time.time):
    """The eight tests through `transport(body, label) -> (status, text)`. Writes requests.jsonl (every request body, every reply as it came) and returns the report."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True)
    p, row = plan(), v["price_usd_per_million_tokens"]
    if not p["fits"]:
        raise Stop("the plan does not fit the ceiling")
    reserve = {r["label"]: r["reservation_usd"] for r in p["requests"]}
    st = {"sent": 0, "charged": 0.0, "answered": 0, "stream_reasoning": False, "repeats": 0, "first": None, "ledger": []}

    def log(rec):
        with open(out_dir / "requests.jsonl", "a") as f:
            f.write(json.dumps(rec, default=str) + "\n")

    def ask(label, messages, tools=None, tool_images=None):
        cap, think = LIMITS[label]
        while True:
            stream = bool(think) and st["stream_reasoning"]
            prof = profile(v, think, tool_images, stream)
            AD.enforce_context(prof, SYSTEM, messages, tools, cap)
            body = AD.build_request(prof, SYSTEM, messages, tools, cap)["body"]
            live = bound(v, messages, tools, cap, think)
            if live > reserve[label]:
                raise Stop(f"{label}: the live bound {live:.6f} is above its reservation {reserve[label]:.6f}")
            if st["sent"] >= min(ceiling_requests, p["largest_possible_requests"]) or st["charged"] + reserve[label] > ceiling_usd:
                raise Stop(f"{label}: the request or cost ceiling would be passed")
            st["sent"] += 1
            base = {"n": st["sent"], "t": round(now(), 3), "label": label, "streamed": stream, "reservation_usd": reserve[label], "request_body": body}
            try:
                status, text = transport(body, label)
            except Exception as e:                                           # connection fault or timeout: billing unknown, charged at the reservation, never repeated
                st["charged"] += reserve[label]
                st["ledger"].append({"n": st["sent"], "label": label, "event": "transport_error", "charged_usd": reserve[label]})
                log({**base, "event": "transport_error", "error": type(e).__name__, "charged_usd": reserve[label], "billing": "unknown: charged at the reservation; not repeated"})
                raise Stop(f"{label}: transport fault ({type(e).__name__}); billing unknown") from None
            if status != 200:
                log({**base, "event": "error_reply", "status": status, "reply_text": text[:4000], "charged_usd": 0.0})
                st["ledger"].append({"n": st["sent"], "label": label, "event": f"error_reply {status}", "charged_usd": 0.0})
                if status == 400 and think and not stream and "enable_thinking" in text and st["repeats"] < REPEAT_ALLOWANCE:
                    st["repeats"], st["stream_reasoning"] = st["repeats"] + 1, True      # the documented refusal of non-streaming reasoning: the planned repeat, as a stream
                    continue
                if status in STOP_STATUS or status >= 500:
                    raise Stop(f"{label}: error reply {status} ({STOP_STATUS.get(status, 'server error')}); nothing is repeated")
                return "error", status, text[:2000]
            try:
                raw = assemble_stream(text) if stream else json.loads(text)
                r = AD.parse_response(prof, raw, tools, serial=st["sent"])
            except (ValueError, AD.AdapterError) as e:
                st["charged"] += reserve[label]
                st["ledger"].append({"n": st["sent"], "label": label, "event": "unusable_reply", "charged_usd": reserve[label]})
                log({**base, "event": "unusable_reply", "error": str(e)[:300], "reply_text": text[:20000], "charged_usd": reserve[label]})
                raise Stop(f"{label}: unusable reply ({str(e)[:120]})") from None
            usd = AD.cost(row, r.usage, r.unpriced)
            charged = reserve[label] if usd is None else usd
            st["charged"], st["answered"] = st["charged"] + charged, st["answered"] + 1
            st["ledger"].append({"n": st["sent"], "label": label, "event": "reply", "model": r.model, "stop_reason": r.stop_reason, "usage": r.provider_usage, "mapped_usage": dict(r.usage), "reasoning_count": r.reasoning_tokens,
                                 "list_price_usd": usd, "charged_usd": charged, "reservation_usd": reserve[label]})
            log({**base, "event": "reply", "reply_text": text, "finish_reason": raw["choices"][0].get("finish_reason"), "stop_reason": r.stop_reason, "model": r.model, "id": r.id, "usage": r.provider_usage, "mapped_usage": dict(r.usage),
                 "reasoning_count": r.reasoning_tokens, "unpriced": r.unpriced, "notes": r.notes, "list_price_usd": usd, "charged_usd": charged})
            if r.unpriced:
                raise Stop(f"{label}: usage cannot be priced ({r.unpriced})")
            if usd > reserve[label]:
                raise Stop(f"{label}: cost {usd:.6f} above its reservation")
            if st["first"] is None:                                          # the checkpoint after the first answered request
                st["first"] = {"label": label, "reply_names_the_requested_model": r.model.startswith(v["model"]), "usage_maps_to_the_four_categories": not r.unpriced, "cost_recomputed_from_the_verified_prices_usd": usd,
                               "within_reservation": usd <= reserve[label], "credential_absent_from_the_process_environment": KEY_VAR not in os.environ, "passed": True}
                log({"event": "first_answered_request_checkpoint", **st["first"]})
            return "reply", r

    results, stopped = run_tests(ask, sandbox)
    return {"tests": results, "stopped": stopped and {"in_test": stopped[0], "why": stopped[1]}, "requests_sent": st["sent"], "requests_answered": st["answered"], "planned_repeats_used": st["repeats"],
            "reasoning_requests_streamed": st["stream_reasoning"], "first_answered_request_checkpoint": st["first"], "ledger": st["ledger"],
            "accounting": {"account": AD.ACCOUNT, "charged_usd_at_list_price": round(st["charged"], 6), "ceiling_usd": ceiling_usd, "aggregate_reservation_usd": p["aggregate_reservation_usd"], "opus_usd": 0.0,
                           "note": "list price of every answered request, or its reservation where billing is unknown; the provider's bill may be zero where the free quota applies"},
            "outcome_counts": {o: sum(1 for x in results.values() if x["outcome"] == o) for o in OUTCOMES},
            "compatibility_not_capability": "these outcomes describe the interface on toy fixtures; they are not evidence that the model can acquire a robotic capability"}


def sandboxed(code):
    """Run a generated module with its checks inside the existing proposer sandbox (no network, no environment, no host files)."""
    import m8_sandbox as SB
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "context").mkdir()
        r = SB.run(code, d, {"wall_s": 20, "cpu_s": 10})
    return {k: (r[k][-600:] if isinstance(r[k], str) else r[k]) for k in ("returncode", "stdout", "stderr", "timed_out")}


# ------------------------------------------------------------------ the stand-in provider of the rehearsal (no network)
class StandIn:
    """Answers each label the way the documentation suggests a provider might, in three variants. It proves the runner
    and its classification, never the provider."""
    VARIANTS = ("native_images_accepted", "native_images_refused", "reasoning_needs_stream")

    def __init__(self, variant):
        assert variant in self.VARIANTS
        self.variant, self.seen = variant, []

    def body_for(self, label, model, n=1):
        T, cap, think = fixtures()["texts"], LIMITS[label][0], LIMITS[label][1]
        msg, fin = {"role": "assistant", "content": None}, "stop"
        tc = lambda name, args: {"tool_calls": [{"id": f"call_s{n}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}  # noqa: E731
        good = "def clamp_step(current, target, max_step):\n    if max_step < 0:\n        raise ValueError('max_step')\n    d = target - current\n    return target if abs(d) <= max_step else current + (max_step if d > 0 else -max_step)\n"
        if label == "1_basic":
            msg["content"] = "READY"
        elif label == "2_tool_call":
            msg.update(tc("read_gauge", {"gauge_id": "G-7"})), (fin := "tool_calls")
        elif label == "3_text_tool_result":
            msg["content"] = "The gauge reads 41.5 kPa with status code ZEBRA-19."
        elif label == "4_image_in_request":
            msg["content"] = ", ".join(GRIDS["A"])
        elif label == "5a_image_in_tool_result_native":
            msg["content"] = "north-east: " + ", ".join(GRIDS["B"])
        elif label == "5b_image_after_tool_result":
            msg["content"] = "The view is south-west. " + ", ".join(GRIDS["C"])
        elif label == "6a_history_first_call":
            msg.update(tc("read_gauge", {"gauge_id": "G-2"})), (fin := "tool_calls")
        elif label == "6b_history_second_call":
            msg.update(tc("store_note", {"text": "34.5"})), (fin := "tool_calls")
        elif label == "6c_history_answer":
            msg["content"] = "DONE 34.5"
        elif label == "7_python_artifact":
            msg.update(tc("save_program", {"code": good, "note": "v1"})), (fin := "tool_calls")
        elif label == "8a_cut_text":
            msg["content"], fin = "1 2 3 4 5 6 7 8 9 10 11 12", "length"
        elif label == "8b_cut_tool_call":
            msg["tool_calls"], fin = [{"id": f"call_s{n}", "type": "function", "function": {"name": "save_program", "arguments": '{"code": "def a(x):\\n    \\"\\"\\"Add'}}], "length"
        else:
            msg["content"] = "391"
        if think:
            msg["reasoning_content"] = "Working through the request step by step."
        out_t = min(cap, 24 + (40 if think else 0))
        return {"id": f"standin-{n}", "model": model, "choices": [{"index": 0, "finish_reason": fin, "message": msg}],
                "usage": {"prompt_tokens": 300, "completion_tokens": out_t, "total_tokens": 300 + out_t, "prompt_tokens_details": {"cached_tokens": 0, "text_tokens": 300}, "completion_tokens_details": {"reasoning_tokens": 40 if think else 0, "text_tokens": out_t}}}

    def reply_for(self, label, model):
        return AD.parse_response(profile(verified(), LIMITS[label][1], None, False), self.body_for(label, model), TOOLS)

    def __call__(self, body, label):
        self.seen.append((label, body))
        if self.variant == "native_images_refused" and any(m["role"] == "tool" and isinstance(m["content"], list) for m in body["messages"]):
            return 400, json.dumps({"error": {"code": "invalid_parameter_error", "message": "stand-in: the content of a tool message must be a string"}})
        if self.variant == "reasoning_needs_stream" and body.get("enable_thinking") and not body.get("stream"):
            return 400, json.dumps({"error": {"code": "invalid_parameter_error", "message": "stand-in: parameter.enable_thinking only support stream call"}})
        full = self.body_for(label, body["model"], len(self.seen))
        if not body.get("stream"):
            return 200, json.dumps(full)
        m, head = full["choices"][0]["message"], {"id": full["id"], "model": full["model"]}
        deltas = [{"reasoning_content": m.get("reasoning_content")}] + ([{"content": m["content"][:3]}, {"content": m["content"][3:]}] if m.get("content") else [])
        for c in m.get("tool_calls") or []:
            a = c["function"]["arguments"]
            deltas += [{"tool_calls": [{"index": 0, "id": c["id"], "type": "function", "function": {"name": c["function"]["name"], "arguments": a[:5]}}]}, {"tool_calls": [{"index": 0, "function": {"arguments": a[5:]}}]}]
        chunks = [{**head, "choices": [{"index": 0, "delta": d, "finish_reason": None}]} for d in deltas] + [{**head, "choices": [{"index": 0, "delta": {}, "finish_reason": full["choices"][0]["finish_reason"]}]}, {**head, "choices": [], "usage": full["usage"]}]
        return 200, "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"


def rehearse():
    out = {"id": "SCALE001-M9-C1 rehearsal against a stand-in", "status": "STAND-IN ONLY. No provider was contacted. This shows that the runner sends the planned requests, keeps its ceilings and classifies outcomes; it shows nothing about Qwen.", "variants": {}}
    for variant in StandIn.VARIANTS:
        with tempfile.TemporaryDirectory() as d:
            s = StandIn(variant)
            rep = execute(verified(), s, Path(d) / "run", sandboxed, now=lambda: 0.0)
            out["variants"][variant] = {"outcomes": {n: x["outcome"] for n, x in rep["tests"].items()}, "requests_sent": rep["requests_sent"], "planned_repeats_used": rep["planned_repeats_used"], "reasoning_requests_streamed": rep["reasoning_requests_streamed"],
                                        "charged_usd_at_list_price": rep["accounting"]["charged_usd_at_list_price"], "adaptation_preserves_semantics": rep["tests"]["5"]["evidence"]["adaptation"]["preserves_observation_and_tool_semantics"],
                                        "labels_in_order": [label for label, _ in s.seen]}
    return out


# ------------------------------------------------------------------ the live run: gate, credential boundary, transport
def gate(run_name, env=None, today=None):
    """Every reason not to start, [] when the run may start. Reads no credential value."""
    env, today, why = os.environ if env is None else env, today or datetime.date.today().isoformat(), []
    v, p = verified(), plan()
    if not AUTH.exists():
        return ["no authorization record (docs/scale001/m9c1/c1_authorization.json): it is written only on the user's instruction, after the four prerequisites"]
    a = json.loads(AUTH.read_text())
    want = {"id": "SCALE001-M9-C1", "run": run_name, "provider": v["provider"], "model": v["model"], "plan_sha256": hashlib.sha256(PLAN.read_bytes()).hexdigest() if PLAN.exists() else None, "fixtures_sha256": p["fixtures_sha256"]}
    why += [f"authorization field {k!r} does not match" for k, x in want.items() if a.get(k) != x]
    why += [f"the user has not confirmed: {k}" for k in CONFIRMATIONS if (a.get("user_confirmations") or {}).get(k) is not True]
    if a.get("billing") not in ("free_quota_with_free_quota_only_switched_on", "funded_credit_with_a_spending_cap"):
        why.append("the authorization does not say how paid billing beyond the ceiling is prevented")
    if not (type(a.get("ceiling_usd")) in (int, float) and 0 < a["ceiling_usd"] <= CEILING_USD and type(a.get("ceiling_requests")) is int and 0 < a["ceiling_requests"] <= CEILING_REQUESTS):
        why.append("ceilings missing or above $0.25 and 16 requests")
    elif p["aggregate_reservation_usd"] > a["ceiling_usd"] or p["largest_possible_requests"] > a["ceiling_requests"] or not p["fits"]:
        why.append("the aggregate reservation does not fit the authorization")
    if not PLAN.exists() or json.loads(PLAN.read_text()) != p or not FIXTURES.exists() or json.loads(FIXTURES.read_text()) != fixtures():
        why.append("the stored plan or fixtures differ from what this file would send")
    if v["read_on"] != today:
        why.append(f"the documentation record is of {v['read_on']}: model, endpoint and prices must be read again on the day of the run")
    if (DOCS / run_name).exists():
        why.append("the run name was used before")
    if not CRED_FILE.is_file() or stat.S_IMODE(CRED_FILE.stat().st_mode) & 0o077:
        why.append("the credential file is missing or readable by others")
    if not env.get(KEY_VAR) or not env.get(WORKSPACE_VAR):
        why.append("the credential and the workspace id are not in this process's environment")
    if any("ANTHROPIC" in k.upper() for k in env):
        why.append("a primary-provider credential is present in this process: Opus spending must be impossible here")
    return why


def live_transport(v, env):
    """The only code that sends. The credential leaves the environment and lives in this closure; it is never logged,
    returned or passed to a child process."""
    import urllib.error
    import urllib.request
    cred, workspace = env.pop(KEY_VAR), env.pop(WORKSPACE_VAR)
    url = v["endpoint"]["chat_completions"].replace("{WorkspaceId}", workspace)

    def send(body, label):
        req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST", headers={"Content-Type": "application/json", "Authorization": "Bearer " + cred})
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                return r.status, r.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:                                  # an error reply is a reply; anything else propagates as a transport fault
            return e.code, e.read().decode("utf-8", "replace").replace(cred, "[credential]").replace(workspace, "[workspace]")
    return send


def run(run_name):
    why = gate(run_name)
    if why:
        sys.stderr.write(json.dumps({"refused": why}, indent=1) + "\n")
        return 2
    v, d = verified(), DOCS / run_name
    transport = live_transport(v, os.environ)
    assert KEY_VAR not in os.environ and WORKSPACE_VAR not in os.environ
    try:
        rep = execute(v, transport, d, sandboxed, json.loads(AUTH.read_text())["ceiling_usd"], json.loads(AUTH.read_text())["ceiling_requests"])
    finally:
        if d.exists():
            AUTH.rename(d / "authorization.json")                            # archived with the run: a used authorization is never left in place
    (d / "report.json").write_text(json.dumps({"id": "SCALE001-M9-C1", "run": run_name, "date": datetime.date.today().isoformat(), "provider": v["provider"], "model": v["model"], **rep}, indent=1) + "\n")
    sys.stderr.write(json.dumps({"outcomes": {n: x["outcome"] for n, x in rep["tests"].items()}, "stopped": rep["stopped"], "requests": rep["requests_sent"], "usd": rep["accounting"]["charged_usd_at_list_price"]}) + "\n")
    return 0


def _stored(path, obj, check):
    text = json.dumps(obj, indent=1) + "\n"
    if check:
        if not path.exists() or path.read_text() != text:
            sys.stderr.write(f"{path.name} differs\n")
            return 1
        return 0
    path.write_text(text)
    return 0


if __name__ == "__main__":
    cmd, check = (sys.argv[1] if len(sys.argv) > 1 else ""), "--check" in sys.argv
    if cmd == "plan":
        sys.exit(_stored(FIXTURES, fixtures(), check) | _stored(PLAN, plan(), check))
    if cmd == "rehearse":
        sys.exit(_stored(REHEARSAL, rehearse(), check))
    if cmd == "run" and len(sys.argv) == 3:
        sys.exit(run(sys.argv[2]))
    sys.exit(__doc__)
