#!/usr/bin/env python3
"""SCALE001-M9-R1 offline qualification of the generic model adapter (m9_adapter.py). CPU only, provider-free:
no connection is opened, no credential is read, nothing is sent anywhere and nothing is downloaded.

The "provider" here is a stand-in written in this file: it checks that a request is well formed in the provider's
dialect and answers with a scripted reply encoded in that dialect. What this can show is that the adapter represents
the harness's conversation faithfully in each dialect and reads such replies back without loss. What it cannot show is
how a real provider behaves; those points are listed in provider_qualification_checklist.json.

  .venv/bin/python m9_adapter_qual.py            writes docs/scale001/m9r1/adapter_qualification.json
  .venv/bin/python m9_adapter_qual.py --check    recomputes it and compares with the stored record

Material: synthetic messages, and the recorded sessions of P2 and P3 (practice partition; the assistant turns and tool
results as the trusted transcript kept them; no development result, no protected partition, no scorer archive)."""
import base64
import json
import sys
import tempfile
from pathlib import Path

import m9_adapter as AD

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "docs/scale001/m9r1"
RECORD = DOCS / "adapter_qualification.json"
RUNS = ("p2_run1", "p3a_run1", "p3b_run1")
IMAGE = base64.b64encode(bytes(range(256)) * 4).decode()                   # 1,024 synthetic bytes standing for a camera image; never a recorded one
TOOLS = [{"name": "run_python", "description": "Run analysis code.", "input_schema": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}},
         {"name": "save_program", "description": "Save a program version.", "input_schema": {"type": "object", "properties": {"code": {"type": "string"}, "note": {"type": "string"}}, "required": ["code"]}},
         {"name": "finish", "description": "End the session.", "input_schema": {"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"]}}]
NASTY = 'def f(x):\n    return "\\"quoted\\" \\\\ back\\tslash" + \'单引号 ünï €\' + str({"a": [1, 2.5, None, True]})  # {"not": "json"}\n'


# ------------------------------------------------------------------ the stand-in provider
def encode_reply(profile, blocks, stop, usage, think=0, rid="r1"):
    """An internal reply (blocks, stop in AD.STOPS, the four token categories) as the provider's dialect would word it."""
    p, d = AD.PROFILES[profile], AD.PROFILES[profile]["dialect"]
    u_in, u_out, u_cr, u_cw = (usage[k] for k in AD.TOKENS)
    if d == "anthropic_compatible":
        return {"id": rid, "model": p["model"], "content": blocks, "stop_reason": stop, "usage": {"input_tokens": u_in + u_cw, "output_tokens": u_out, "cache_read_input_tokens": u_cr, "cache_creation_input_tokens": 0}}
    if d == "openai_chat":
        calls = [{"id": b["id"], "type": "function", "function": {"name": b["name"], "arguments": json.dumps(b["input"], ensure_ascii=False)}} for b in blocks if b["type"] == "tool_use"]
        return {"id": rid, "model": p["model"], "choices": [{"index": 0, "finish_reason": {"tool_use": "tool_calls", "end_turn": "stop", "max_tokens": "length", "refusal": "content_filter"}[stop],
                                                             "message": {"role": "assistant", "content": "\n".join(b["text"] for b in blocks if b["type"] == "text") or None, **({"tool_calls": calls} if calls else {})}}],
                "usage": {"prompt_tokens": u_in + u_cw + u_cr, "completion_tokens": u_out, "total_tokens": u_in + u_cw + u_cr + u_out, "prompt_tokens_details": {"cached_tokens": u_cr}, "completion_tokens_details": {"reasoning_tokens": think}}}
    parts = [{"text": b["text"]} if b["type"] == "text" else {"functionCall": {"name": b["name"], "args": b["input"]}, "thoughtSignature": f"sig-{b['id']}"} for b in blocks]
    return {"responseId": rid, "modelVersion": p["model"], "candidates": [{"content": {"role": "model", "parts": parts}, "finishReason": "STOP" if stop in ("tool_use", "end_turn") else "MAX_TOKENS" if stop == AD.CUT else "SAFETY"}],
            "usageMetadata": {"promptTokenCount": u_in + u_cw + u_cr, "cachedContentTokenCount": u_cr, "candidatesTokenCount": u_out - think, "thoughtsTokenCount": think, "totalTokenCount": u_in + u_cw + u_cr + u_out}}


def request_problems(req):
    """What a provider of this dialect would have to reject or would misread. [] for a well-formed request."""
    d, b, bad = req["dialect"], req["body"], []
    json.dumps(b)                                                            # serializable as it stands
    if d == "anthropic_compatible":
        open_ids, last = set(), None
        for m in b["messages"]:
            if m["role"] == last:
                bad.append("two messages of the same role in a row")
            last = m["role"]
            for x in m["content"] if isinstance(m["content"], list) else []:
                if "cache_control" in x:
                    bad.append("a cache setting was sent")
                if x.get("type") == "tool_use":
                    open_ids.add(x["id"])
                if x.get("type") == "tool_result":
                    bad += [] if x["tool_use_id"] in open_ids else ["a tool result without its call"]
                    open_ids.discard(x["tool_use_id"])
        bad += ["a tool call without a result"] if open_ids and last != "assistant" else []
    elif d == "openai_chat":
        ms, open_ids = b["messages"], set()
        if ms[0]["role"] != "system" or any(m["role"] not in ("system", "user", "assistant", "tool") for m in ms):
            bad.append("roles")
        for m in ms:
            if m["role"] == "assistant":
                if open_ids:
                    bad.append("an assistant message before every tool call was answered")
                for c in m.get("tool_calls", []):
                    open_ids.add(c["id"])
                    if not isinstance(json.loads(c["function"]["arguments"]), dict) or c["type"] != "function":
                        bad.append("tool call arguments are not a JSON object string")
            elif m["role"] == "tool":
                if m["tool_call_id"] not in open_ids:
                    bad.append("a tool message without its call")
                open_ids.discard(m["tool_call_id"])
            elif m["role"] == "user" and open_ids:
                bad.append("a user message before every tool call was answered")
        if any(t["type"] != "function" or t["function"]["parameters"].get("type") != "object" for t in b.get("tools", [])):
            bad.append("tool definitions")
    else:
        last, called = None, []
        for c in b["contents"]:
            if c["role"] == last or c["role"] not in ("user", "model"):
                bad.append("turns do not alternate between user and model")
            last = c["role"]
            if c["role"] == "model":
                called = [x["functionCall"]["name"] for x in c["parts"] if "functionCall" in x]
            else:
                got = [x["functionResponse"]["name"] for x in c["parts"] if "functionResponse" in x]
                if got and got != called:
                    bad.append("function responses do not answer the calls of the turn before, in order")
        if not b["systemInstruction"]["parts"][0]["text"] or "maxOutputTokens" not in b["generationConfig"]:
            bad.append("system instruction or output limit")
    return bad


class Replay:
    """The stand-in transport: refuses a malformed request, otherwise answers with the next scripted reply. Keeps what it was sent."""

    def __init__(self, profile, script):
        self.profile, self.script, self.seen = profile, list(script), []

    def __call__(self, req):
        self.seen.append(req)
        bad = request_problems(req)
        if bad:
            return 400, {"error": bad}
        x = self.script.pop(0)
        if isinstance(x, BaseException):
            raise x
        return x if isinstance(x, tuple) else (200, x)


def _images(body):
    """Every image payload of a request body, wherever the dialect puts it."""
    out = []

    def walk(x):
        if isinstance(x, dict):
            if x.get("type") == "image" and "source" in x:
                out.append(x["source"]["data"])
            elif x.get("type") == "image_url":
                out.append(x["image_url"]["url"].split(";base64,", 1)[1])
            elif "inlineData" in x:
                out.append(x["inlineData"]["data"])
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(body)
    return out


# ------------------------------------------------------------------ the checks
def synthetic(profile):
    """Tool calls and results, a multimodal tool result, image bytes, structured output, on invented messages."""
    U = {"input_tokens": 12, "output_tokens": 300, "cache_read_input_tokens": 5000, "cache_creation_input_tokens": 700}
    calls = [{"type": "text", "text": "I will look, then save."}, {"type": "tool_use", "id": "t1", "name": "run_python", "input": {"code": NASTY}}, {"type": "tool_use", "id": "t2", "name": "save_program", "input": {"code": "x = 1\n", "note": "v1"}}]
    r = AD.parse_response(profile, encode_reply(profile, calls, "tool_use", U, think=120), TOOLS, serial=1)
    got = [(b.name, b.input) for b in r.content if b.type == "tool_use"]
    msgs = [{"role": "user", "content": "Begin."}, {"role": "assistant", "content": r.content},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": r.content[-2].id, "content": [{"type": "text", "text": "printed"}, {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": IMAGE}}]},
                                         {"type": "tool_result", "tool_use_id": r.content[-1].id, "content": "refused: no class", "is_error": True}]}]
    req = AD.build_request(profile, "system text", msgs, TOOLS, 24000)
    again = AD.build_request(profile, "system text", msgs, TOOLS, 24000)
    flat = json.dumps(req["body"])
    end = AD.parse_response(profile, encode_reply(profile, [{"type": "text", "text": "done"}], "end_turn", U), TOOLS)
    cut = AD.parse_response(profile, encode_reply(profile, [{"type": "text", "text": "def f(:"}], "max_tokens", U), TOOLS)
    bad = AD.parse_response(profile, encode_reply(profile, [{"type": "tool_use", "id": "t9", "name": "save_program", "input": {"note": 3}}, {"type": "tool_use", "id": "t8", "name": "delete_all", "input": {}}], "tool_use", U), TOOLS)
    return {"tool_calls_read_back_exactly": got == [("run_python", {"code": NASTY}), ("save_program", {"code": "x = 1\n", "note": "v1"})] and r.stop_reason == "tool_use" and [b.text for b in r.content if b.type == "text"] == ["I will look, then save."],
            "request_well_formed": request_problems(req) == [], "request_deterministic": req == again, "image_bytes_unchanged_and_sent_once": _images(req["body"]) == [IMAGE],
            "tool_error_marked": ("[tool error]" in flat) or ('"is_error": true' in flat) or ('"error": "refused: no class"' in flat), "tool_result_text_present": "printed" in flat and "refused: no class" in flat,
            "stops_mapped": (end.stop_reason, cut.stop_reason) == ("end_turn", "max_tokens"), "usage_read_back": dict(r.usage) == {"input_tokens": 712, "output_tokens": 300, "cache_read_input_tokens": 5000, "cache_creation_input_tokens": 0} and r.unpriced == [],
            "schema_problems_reported_not_repaired": bad.notes == ["tool 'save_program': required argument 'code' is missing", "tool 'save_program': argument 'note' is not a string", "tool 'delete_all' was not offered"] and bad.content[0].input == {"note": 3},
            "request_bytes": len(flat)}


def errors(profile, tmp):
    """Refusals and faults: nothing is guessed, nothing is repeated when billing is unknown, and a request that does not fit is never sent."""
    U = {"input_tokens": 10, "output_tokens": 5, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}
    ok, p, out, cfg = encode_reply(profile, [{"type": "text", "text": "hi"}], "end_turn", U), AD.PROFILES[profile], {}, {"max_tokens": 1000}
    msgs = [{"role": "user", "content": "x"}]

    def run(script, name, cfg=cfg, msgs=msgs):
        t, slept = Replay(profile, script), []
        step = AD.step_factory(profile, t, Path(tmp) / f"{profile}_{name}.jsonl", sleep=slept.append, now=lambda: 1.0e9)(cfg)
        try:
            r = step("s", msgs, TOOLS)
            res = r.stop_reason
        except Exception as e:  # noqa: BLE001
            res = f"{type(e).__name__}: {e}"[:90]
        f = Path(tmp) / f"{profile}_{name}.jsonl"
        return res, len(t.seen), slept, [json.loads(l) for l in f.read_text().splitlines()] if f.exists() else []
    r = run([(529, {}), (429, {}), ok], "retry")
    out["error_reply_before_output_is_repeated_twice_at_most"] = r[:3] == ("end_turn", 3, [10, 20]) and [x["event"] for x in r[3]] == ["error_reply", "error_reply", "reply"]
    r = run([(503, {}), (503, {}), (503, {}), ok], "give_up")
    out["third_error_reply_ends_the_request"] = r[0].startswith("AdapterError: provider error reply 503") and r[1] == 3
    r = run([(400, {})], "client_error")
    out["other_error_reply_is_not_repeated"] = r[0].startswith("AdapterError: provider error reply 400") and r[1] == 1 and r[2] == []
    r = run([ConnectionError("x"), ok], "fault")
    out["transport_fault_is_never_repeated_and_is_charged_at_the_bound"] = r[0].startswith("ConnectionError") and r[1] == 1 and r[3][0]["billing"].startswith("unknown")
    d = p["dialect"]
    odd = json.loads(json.dumps(ok))
    if d == "anthropic_compatible":
        odd["stop_reason"] = "pause_turn"
    elif d == "openai_chat":
        odd["choices"][0]["finish_reason"] = "insufficient_system_resource"
    else:
        odd["candidates"][0]["finishReason"] = "MALFORMED_FUNCTION_CALL"
    r = run([odd], "odd_stop")
    out["unmapped_stop_reason_fails_and_its_usage_is_kept"] = r[0].startswith("AdapterError: unmapped") and r[3][0]["event"] == "unusable_reply" and r[3][0]["usage"] is not None
    other = json.loads(json.dumps(ok))
    other["modelVersion" if d == "gemini" else "model"] = "another-model"
    r = run([other], "other_model")
    out["reply_naming_another_model_fails"] = "names model 'another-model'" in r[0]
    extra = json.loads(json.dumps(ok))
    extra["usageMetadata" if d == "gemini" else "usage"]["surprise_tokens"] = 7
    r = run([extra], "extra_usage")
    out["unknown_usage_field_refuses_a_price"] = r[0] == "end_turn" and r[3][0]["cost_usd"] is None and r[3][0]["unpriced"] == ["unknown usage fields: ['surprise_tokens']"]
    big = [{"role": "user", "content": "y" * int(2.5 * p["context_tokens"])}]
    r = run([ok], "too_big", msgs=big)
    out["request_over_the_context_is_refused_before_the_transport"] = r[0].startswith("ContextBudgetExceeded") and r[1] == 0 and r[3] == []
    r = run([ok], "too_long", cfg={"max_tokens": p["max_output_tokens"] + 1})
    out["output_limit_over_the_model's_is_refused_before_the_transport"] = r[0].startswith("ContextBudgetExceeded") and r[1] == 0
    try:
        AD.step_factory(profile, None, Path(tmp) / "provider_usage.jsonl")
        out["primary_usage_log_refused"] = False
    except AD.AdapterError:
        out["primary_usage_log_refused"] = True
    if d == "openai_chat":
        cutcall = json.loads(json.dumps(encode_reply(profile, [{"type": "tool_use", "id": "t1", "name": "save_program", "input": {"code": "x"}}], "max_tokens", U)))
        cutcall["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = '{"code": "def f('
        c = AD.parse_response(profile, cutcall, TOOLS)
        out["tool_call_cut_at_the_output_limit_is_not_run"] = c.stop_reason == "max_tokens" and c.content == [] and "cut at the output limit" in c.notes[0]
    return out


def accounting(profile):
    """Token and cost accounting against the stored repricing of recorded usage, and the peak / off-peak rule."""
    rep = json.loads((DOCS / "repricing.json").read_text())
    mean = rep["measured_basis"]["mean_tokens_per_session"]
    u = {k: mean[k] for k in AD.TOKENS}
    p = AD.PROFILES[profile]
    r = AD.parse_response(profile, encode_reply(profile, [{"type": "text", "text": "x"}], "end_turn", u, think=mean["thinking_tokens_within_output"]))
    row = AD.price(profile)
    c = AD.cost(row, r.usage, r.unpriced)
    want = rep["by_model"][p["price_row"]]["one_session_usd"]["recorded_cache_pattern"]
    out = {"mean_recorded_session_usd": round(c, 4), "equals_the_stored_repricing": round(c, 4) == want, "reasoning_tokens_kept_apart": (r.reasoning_tokens == mean["thinking_tokens_within_output"]) if p["dialect"] != "anthropic_compatible" else "not reported by this dialect's usage object: thinking is inside output_tokens",
           "cache_writes_become_plain_input": r.usage.input_tokens == u["input_tokens"] + u["cache_creation_input_tokens"] and r.usage.cache_creation_input_tokens == 0,
           "bound_not_below_the_cost_of_a_full_request": AD.cost_bound(profile, "s" * 2500, [], [], 1000) >= (1000 * row["input"] + 1000 * row["output"]) / 1e6}
    if p.get("off_peak_row"):                                                # 2026-12-07 is a Monday: 02:00 UTC is peak, 12:00 UTC and any Saturday hour are not
        import calendar
        t = lambda day, hour: calendar.timegm((2026, 12, day, hour, 0, 0))  # noqa: E731
        rows = AD.price_rows()
        out["peak_and_off_peak_rows_by_utc_hour"] = (AD.price(profile, t(7, 2)), AD.price(profile, t(7, 7)), AD.price(profile, t(7, 12)), AD.price(profile, t(5, 2)), AD.price(profile)) == (
            rows[p["price_row"]], rows[p["price_row"]], rows[p["off_peak_row"]], rows[p["off_peak_row"]], rows[p["price_row"]])
    return out


def recorded(profile, out_root):
    """The recorded P2 and P3 sessions, turn by turn: each recorded assistant turn is worded as this provider would word
    it, read back, and compared; the growing conversation is built as a request before every turn and checked."""
    n = {"sessions": 0, "assistant_turns": 0, "tool_calls": 0, "tool_results": 0, "images_in_tool_results": 0, "turns_not_read_back_exactly": 0, "malformed_requests": 0, "largest_request_bytes": 0, "largest_tool_argument_chars": 0, "usage_rows_not_read_back": 0}
    for f in sorted(p for run in RUNS for p in (Path(out_root) / run).glob("s*/sessions/*/transcript.jsonl")):
        rows = [json.loads(l) for l in f.read_text().splitlines()]
        n["sessions"] += 1
        msgs, pending, k = [{"role": "user", "content": "Begin."}], [], 0
        for row in rows:
            if row.get("kind") == "assistant":
                if pending:                                               # a turn whose results were not all recorded: answered so that the conversation stays well formed
                    msgs.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": i, "content": "(no recorded result)"} for i in pending]})
                    pending = []
                req = AD.build_request(profile, "system text", msgs, None, 24000)
                n["malformed_requests"] += bool(request_problems(req))
                n["largest_request_bytes"] = max(n["largest_request_bytes"], len(json.dumps(req["body"])))
                k += 1
                blocks = [{"type": "text", "text": t} for t in row.get("text") or [] if t] + [{"type": "tool_use", "id": f"t{k}_{i}", "name": c["name"], "input": c["input"] if isinstance(c["input"], dict) else {}} for i, c in enumerate(row.get("tool_calls") or [])]
                if not blocks:
                    continue
                u = {x: int((row.get("usage") or {}).get(x, 0)) for x in AD.TOKENS}
                stop = row.get("stop_reason") if row.get("stop_reason") in AD.STOPS else "end_turn"
                r = AD.parse_response(profile, encode_reply(profile, blocks, stop, u, rid=f"r{k}"), None, serial=k)
                same = ("\n".join(b.text for b in r.content if b.type == "text") == "\n".join(b["text"] for b in blocks if b["type"] == "text") and [(b.name, b.input) for b in r.content if b.type == "tool_use"] == [(b["name"], b["input"]) for b in blocks if b["type"] == "tool_use"]
                        and r.stop_reason == ("tool_use" if stop == "end_turn" and any(b["type"] == "tool_use" for b in blocks) and AD.PROFILES[profile]["dialect"] != "anthropic_compatible" else stop))
                n["turns_not_read_back_exactly"] += not same
                n["usage_rows_not_read_back"] += dict(r.usage) != {"input_tokens": u["input_tokens"] + u["cache_creation_input_tokens"], "output_tokens": u["output_tokens"], "cache_read_input_tokens": u["cache_read_input_tokens"], "cache_creation_input_tokens": 0}
                n["assistant_turns"] += 1
                calls = [b for b in r.content if b.type == "tool_use"]
                n["tool_calls"] += len(calls)
                n["largest_tool_argument_chars"] = max([n["largest_tool_argument_chars"]] + [len(json.dumps(b.input)) for b in calls])
                msgs.append({"role": "assistant", "content": r.content})
                pending = [b.id for b in calls]
            elif row.get("kind") == "tool" and pending:
                text, imgs = str(row.get("result")), 0
                try:
                    parsed = json.loads(text)
                    if isinstance(parsed, list) and all(isinstance(x, dict) for x in parsed):
                        imgs = sum(x.get("type") == "image" for x in parsed)
                        text = "\n".join(x.get("text", "") for x in parsed if x.get("type") == "text")
                except ValueError:
                    pass
                content = [{"type": "text", "text": text}] + [{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": IMAGE}}] * imgs if imgs else text
                res = {"type": "tool_result", "tool_use_id": pending.pop(0), "content": content, **({"is_error": True} if row.get("is_error") else {})}
                if msgs[-1]["role"] == "user" and isinstance(msgs[-1]["content"], list):
                    msgs[-1]["content"].append(res)
                else:
                    msgs.append({"role": "user", "content": [res]})
                n["tool_results"] += 1
                n["images_in_tool_results"] += imgs
        if msgs[-1]["role"] == "assistant" and pending:
            msgs.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": i, "content": "(session ended)"} for i in pending]})
        req = AD.build_request(profile, "system text", msgs, None, 24000)
        n["malformed_requests"] += bool(request_problems(req))
        n["largest_request_bytes"] = max(n["largest_request_bytes"], len(json.dumps(req["body"])))
    n["pass"] = n["sessions"] == 8 and n["assistant_turns"] > 0 and n["turns_not_read_back_exactly"] == 0 and n["malformed_requests"] == 0 and n["usage_rows_not_read_back"] == 0
    return n


def session(profile, tmp):
    """Interface compatibility: one scripted acquisition session through the UNCHANGED harness, tool host, sandboxes and
    stand-in episodes, with the adapter and the stand-in provider in the place of the model."""
    import m8_harness as H
    import m8_insert as IN
    import m8_real as R
    import m9_r1 as M9
    tmp = Path(tmp) / profile
    items = IN.items("acquisition_practice")
    host = IN.ToolHost("acquisition_practice", tmp / "records", tmp / "evidence", episode="fake", label="q")
    U = {"input_tokens": 9, "output_tokens": 200, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}
    script = [encode_reply(profile, b, "tool_use", U, rid=f"r{i}") for i, b in enumerate((
        [{"type": "tool_use", "id": "t1", "name": "run_python", "input": {"code": "import json\nprint(sorted(json.load(open('/evidence/index.json'))['items']))"}}],
        [{"type": "text", "text": "Saving a first version."}, {"type": "tool_use", "id": "t2", "name": "save_program", "input": {"code": R.MOCK_CAPABILITY, "note": "v1"}}],
        [{"type": "tool_use", "id": "t3", "name": "finish", "input": {"summary": "one version saved"}}]))]
    t = Replay(profile, script)
    cfg = {**H.A1.DEFAULTS, "precheck_cases": items[:2], **M9.session_cfg()}
    try:
        got = host("collect")["items"] == items
        h = H.harness_class("insert")(tmp / "session", H.H0, model_step=AD.step_factory(profile, t, tmp / "alternative_usage.jsonl")(cfg), host=host, items=items, cases=items, **cfg)
        end = h.autonomous().get("end")
    finally:
        try:
            host.close()
        except Exception:  # noqa: BLE001
            pass
    rows = [json.loads(l) for l in (tmp / "session/transcript.jsonl").read_text().splitlines()]
    log = [json.loads(l) for l in (tmp / "alternative_usage.jsonl").read_text().splitlines()]
    tools_sent = t.seen[0]["body"].get("tools") or []
    return {"practice_inputs_recorded": got, "end": end, "turns": h.turns, "versions_saved": len(h.versions), "requests_sent_to_the_stand_in": len(t.seen), "every_request_well_formed": all(request_problems(r) == [] for r in t.seen),
            "tool_results_reached_the_model_side": [r["name"] for r in rows if r.get("kind") == "tool"], "sandbox_output_in_the_second_request": "acq01" in json.dumps(t.seen[1]["body"]),
            "harness_tools_offered": len(tools_sent[0]["functionDeclarations"]) if tools_sent and "functionDeclarations" in tools_sent[0] else len(tools_sent), "usage_rows": len(log),
            "usage_account": sorted({r["account"] for r in log}), "priced": all(r["cost_usd"] is not None for r in log), "no_tool_problem": all(r["notes"] == [] for r in log),
            "pass": got and end == "finished by the agent" and len(h.versions) == 1 and len(t.seen) == 3 and all(request_problems(r) == [] for r in t.seen) and len(log) == 3}


def static():
    """What the adapter's own source cannot do."""
    src = (ROOT / "m9_adapter.py").read_text()
    code = "\n".join(l for l in src.split('"""', 2)[2].splitlines() if not l.strip().startswith("#"))
    words = ("import os", "environ", "getenv", "socket", "urllib", "http.client", "requests", "httpx", "aiohttp", "anthropic.", "import anthropic", "import openai", "openai.", "google.", "subprocess", "open(\"/", "base_url", "https://", "http://")
    return {"forbidden_words_in_code": [w for w in words if w in code], "imports": sorted({l.split()[1] for l in code.splitlines() if l.startswith(("import ", "from "))}),
            "profiles": {k: {"dialect": v["dialect"], "unverified": len(v["unverified"])} for k, v in AD.PROFILES.items()}}


def qualify(out_root=None):
    import m8_real as R
    out_root = Path(out_root) if out_root else R.OUT
    res = {"id": "SCALE001-M9-R1 offline qualification of the generic model adapter", "date": "2026-12-07",
           "status": "OFFLINE ONLY. No provider was called, no credential was read, nothing was transmitted or downloaded. The provider is a stand-in in m9_adapter_qual.py. No provider is promoted and no live pilot is approved.",
           "what_this_shows": "the adapter represents the harness's conversation in each dialect and reads replies of that dialect back without loss, on synthetic messages and on the recorded P2 and P3 sessions",
           "what_this_cannot_show": "that a real provider accepts these requests, answers in these shapes, counts tokens as documented, or that any cheaper model can acquire a capability",
           "static": static(), "profiles": {}}
    with tempfile.TemporaryDirectory() as tmp:
        for name in AD.PROFILES:
            s, e, a, r, x = synthetic(name), errors(name, tmp), accounting(name), recorded(name, out_root), session(name, tmp)
            ok = all(v is True for k, v in s.items() if k != "request_bytes") and all(e.values()) and all(v is True or isinstance(v, str) for k, v in a.items() if k != "mean_recorded_session_usd") and r["pass"] and x["pass"]
            res["profiles"][name] = {"dialect": AD.PROFILES[name]["dialect"], "synthetic_messages": s, "error_handling": e, "accounting": a, "recorded_sessions": r, "session_through_the_unchanged_harness": x, "pass": ok}
    res["pass"] = not res["static"]["forbidden_words_in_code"] and all(p["pass"] for p in res["profiles"].values())
    return res


if __name__ == "__main__":
    out = qualify()
    text = json.dumps(out, indent=1) + "\n"
    if sys.argv[1:] == ["--check"]:
        sys.exit(0 if RECORD.read_text() == text else "adapter_qualification.json differs from a fresh run")
    RECORD.write_text(text)
    sys.stderr.write(json.dumps({k: {"pass": v["pass"], "recorded": {x: v["recorded_sessions"][x] for x in ("sessions", "assistant_turns", "tool_calls", "turns_not_read_back_exactly", "malformed_requests")}} for k, v in out["profiles"].items()} | {"pass": out["pass"]}, indent=1) + "\n")
