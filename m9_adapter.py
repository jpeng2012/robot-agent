#!/usr/bin/env python3
"""SCALE001-M9-R1 secondary low-cost track: a generic model adapter, OFFLINE ONLY.

The acquisition harness speaks one internal form: step(system, messages, tools) -> a reply with .content blocks
(text, tool_use), .stop_reason and .usage, in the shapes of the Anthropic Messages API. This file translates that form
to and from three provider dialects so that a low-cost model could later take the place of the model in a session of
the SEPARATE low-cost track, without any change to the harness, the tool hosts, the sandboxes or the scorer:

  anthropic_compatible   an Anthropic-Messages-compatible endpoint (blocks pass through; no cache setting is sent)
  openai_chat            chat completions with function tools
  gemini                 native generateContent with function declarations

THIS FILE SENDS NOTHING. It opens no connection, imports no client library and reads no credential or environment
variable: `step_factory` takes a `transport(request) -> (status, body)` callable from its caller, and the only
transports that exist are the replaying stand-ins of the offline qualification and the tests. A live transport, its
credential and its authorization record are not written.

Every wire shape here is taken from the providers' documentation as read on 2026-12-07 (provider_assessment.json) and
from the general form of these interfaces. NONE has been checked against a live reply; PROFILES marks what must be
checked first (docs/scale001/m9r1/provider_qualification_checklist.json).

Not here, on purpose: routing between models, switching inside a session, escalation, lower reasoning effort for the
primary track, any use by m9_r1.py. Results of this track are never pooled with Claude results; its usage log and
its prices are its own."""
import hashlib
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ASSESSMENT = ROOT / "docs/scale001/m9r1/provider_assessment.json"
DIALECTS = ("anthropic_compatible", "openai_chat", "gemini")
STOPS = ("tool_use", "end_turn", "max_tokens", "refusal")                  # the cases the harness distinguishes
CUT = STOPS[2]
TOKENS = ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
CHARS_PER_TOKEN, IMG_TOKENS = 2.5, 1600                                    # the pre-call estimate of scale001_m3_coder.cost_bound
RETRY_STATUS = (429, 500, 502, 503, 529)                                   # an error reply before any output: not billed, may be repeated twice
ACCOUNT = "alternative-provider track (never pooled with the primary ledger)"
# What is documented and what is not, per model. `unverified` lists what only a first live call can settle.
PROFILES = {
    "qwen3.8-flash": {"provider": "Alibaba Cloud Model Studio (Singapore)", "dialect": "openai_chat", "model": "qwen3.8-flash", "price_row": "qwen3.8-flash", "context_tokens": 10 ** 6, "max_output_tokens": 128_000,
                      "output_cap_field": "max_tokens", "tool_images": "following_user_message",
                      "unverified": ["whether a tool message may carry images (the documentation conflicts): until checked, images follow in a user message", "the cache-hit price", "which field caps output and whether it counts reasoning",
                                     "the finish reason at the output limit when a tool call is cut"]},
    "deepseek-flash": {"provider": "DeepSeek", "dialect": "anthropic_compatible", "model": "deepseek-flash", "price_row": "deepseek-flash (peak hours)", "off_peak_row": "deepseek-flash (off-peak)", "context_tokens": 10 ** 6,
                       "max_output_tokens": 384_000, "thinking": {"type": "enabled"},
                       "unverified": ["the stop_reason values of the Anthropic-shape endpoint for a tool call and at the output limit", "whether max_tokens counts reasoning (documented as not a strict cap)",
                                      "that the reply names the requested model", "the cache-hit count actually reported", "data retention and training use (not stated in the terms read)"]},
    "gemini-4-hydrogen": {"provider": "Google Gemini API", "dialect": "gemini", "model": "gemini-4-hydrogen", "price_row": "gemini-4-hydrogen", "context_tokens": 10 ** 6, "max_output_tokens": 64_000,
                          "tool_images": "function_response_parts", "schema_field": "parameters",
                          "unverified": ["the exact form of an image inside a function response", "which JSON-schema keywords of the tool definitions are accepted", "thought signatures returned unchanged are accepted on replay",
                                         "free-tier quotas; unpaid use lets the provider use content, so only the paid tier is considered"]},
}


class AdapterError(Exception):
    """The request or the reply cannot be represented faithfully. Nothing is guessed."""


class ContextBudgetExceeded(AdapterError):
    """Raised BEFORE the transport is called: the request would not fit the model's context or output limit."""


class Block(dict):
    """A dict with attribute access, so that a parsed reply serves both the harness (b.type, b.name) and json.dumps."""

    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError:
            raise AttributeError(k) from None


def _d(b):
    """A content block in any of its forms (dict, SDK object, test stand-in) as a plain dict."""
    if isinstance(b, dict):
        return b
    if hasattr(b, "model_dump"):
        return b.model_dump()
    return dict(vars(b))


def _blocks(content):
    return [{"type": "text", "text": content}] if isinstance(content, str) else [_d(b) for b in content]


def _text_and_images(content):
    """A tool result's content -> (its text, its images as (media_type, base64))."""
    bl = _blocks(content if content is not None else "")
    bad = [b.get("type") for b in bl if b.get("type") not in ("text", "image")]
    if bad:
        raise AdapterError(f"tool result block of type {bad[0]!r} cannot be represented")
    for b in bl:
        if b["type"] == "image" and (b.get("source") or {}).get("type") != "base64":
            raise AdapterError("only base64 images are represented")
    return "\n".join(b["text"] for b in bl if b["type"] == "text"), [(b["source"]["media_type"], b["source"]["data"]) for b in bl if b["type"] == "image"]


# ------------------------------------------------------------------ internal form -> provider request
def build_request(profile, system, messages, tools, max_tokens):
    """The request body for one provider. Deterministic; nothing is added that the harness did not say, except the
    one marker line that introduces images moved out of a tool message (openai_chat, `following_user_message`)."""
    p = PROFILES[profile] if isinstance(profile, str) else profile
    if type(max_tokens) is not int or not 0 < max_tokens <= p["max_output_tokens"]:
        raise ContextBudgetExceeded(f"output limit {max_tokens!r} is outside this model's 1..{p['max_output_tokens']}")
    return {"dialect": p["dialect"], "body": {"anthropic_compatible": _to_anthropic, "openai_chat": _to_openai, "gemini": _to_gemini}[p["dialect"]](p, system, messages, tools or [], max_tokens)}


def _to_anthropic(p, system, messages, tools, cap):
    out = []
    for m in messages:
        out.append({"role": m["role"], "content": m["content"] if isinstance(m["content"], str) else [{k: v for k, v in _d(b).items() if k != "cache_control"} for b in m["content"]]})
    return {"model": p["model"], "max_tokens": cap, "system": system, "messages": out, **({"tools": [{k: t[k] for k in ("name", "description", "input_schema")} for t in tools]} if tools else {}),
            **({"thinking": p["thinking"]} if p.get("thinking") else {})}


def _data_url(media, data):
    return {"type": "image_url", "image_url": {"url": f"data:{media};base64,{data}"}}


def _to_openai(p, system, messages, tools, cap):
    out = [{"role": "system", "content": system}]
    for m in messages:
        bl = _blocks(m["content"])
        if m["role"] == "assistant":
            msg = {"role": "assistant", "content": "\n".join(b["text"] for b in bl if b["type"] == "text") or None}
            calls = [{"id": b["id"], "type": "function", "function": {"name": b["name"], "arguments": json.dumps(b["input"] if isinstance(b.get("input"), dict) else {})}} for b in bl if b["type"] == "tool_use"]
            if calls:
                msg["tool_calls"] = calls
            if p.get("replay_reasoning") and any(b["type"] == "thinking" for b in bl):
                msg["reasoning_content"] = "\n".join(b.get("thinking", "") for b in bl if b["type"] == "thinking")
            out.append(msg)
            continue
        later, parts = [], []
        for b in bl:
            if b["type"] == "tool_result":
                text, imgs = _text_and_images(b.get("content"))
                text = ("[tool error]\n" + text) if b.get("is_error") else text
                if imgs and p.get("tool_images") == "inline":
                    out.append({"role": "tool", "tool_call_id": b["tool_use_id"], "content": [{"type": "text", "text": text}, *[_data_url(*i) for i in imgs]]})
                else:
                    out.append({"role": "tool", "tool_call_id": b["tool_use_id"], "content": text})
                    if imgs:
                        later += [{"type": "text", "text": f"[{len(imgs)} image(s) returned by tool call {b['tool_use_id']}]"}, *[_data_url(*i) for i in imgs]]
            elif b["type"] == "text":
                parts.append({"type": "text", "text": b["text"]})
            elif b["type"] == "image":
                parts.append(_data_url(b["source"]["media_type"], b["source"]["data"]))
            else:
                raise AdapterError(f"user block of type {b['type']!r} cannot be represented")
        if later or parts:
            out.append({"role": "user", "content": later + parts if (later or len(parts) != 1 or parts[0]["type"] != "text") else parts[0]["text"]})
    return {"model": p["model"], "messages": out, p.get("output_cap_field", "max_tokens"): cap, **p.get("request_options", {}),   # request_options: documented provider settings (reasoning on or off, its budget, one call per turn)
            **({"tools": [{"type": "function", "function": {"name": t["name"], "description": t.get("description", ""), "parameters": t["input_schema"]}} for t in tools]} if tools else {})}


def _to_gemini(p, system, messages, tools, cap):
    out, name_of = [], {}
    for m in messages:
        parts = []
        for b in _blocks(m["content"]):
            if m["role"] == "assistant":
                if b["type"] == "tool_use":
                    name_of[b["id"]] = b["name"]
                if isinstance(b.get("_part"), dict):                       # a part this provider returned (it may carry a thought signature): sent back as it came
                    parts.append(b["_part"])
                elif b["type"] == "text":
                    parts.append({"text": b["text"]})
                elif b["type"] == "tool_use":
                    parts.append({"functionCall": {"name": b["name"], "args": b["input"] if isinstance(b.get("input"), dict) else {}}})
            elif b["type"] == "tool_result":
                if b["tool_use_id"] not in name_of:
                    raise AdapterError("a tool result names a call that is not in the conversation")
                text, imgs = _text_and_images(b.get("content"))
                inline = [{"inlineData": {"mimeType": mt, "data": data}} for mt, data in imgs]
                fr = {"name": name_of[b["tool_use_id"]], "response": {"error" if b.get("is_error") else "output": text}}
                if inline and p.get("tool_images") == "function_response_parts":
                    fr["parts"] = inline
                parts.append({"functionResponse": fr})
                if inline and p.get("tool_images") != "function_response_parts":
                    parts += inline
            elif b["type"] == "text":
                parts.append({"text": b["text"]})
            elif b["type"] == "image":
                parts.append({"inlineData": {"mimeType": b["source"]["media_type"], "data": b["source"]["data"]}})
            else:
                raise AdapterError(f"user block of type {b['type']!r} cannot be represented")
        if parts:
            out.append({"role": "model" if m["role"] == "assistant" else "user", "parts": parts})
    return {"model": p["model"], "systemInstruction": {"parts": [{"text": system}]}, "contents": out, "generationConfig": {"maxOutputTokens": cap},
            **({"tools": [{"functionDeclarations": [{"name": t["name"], "description": t.get("description", ""), p.get("schema_field", "parameters"): t["input_schema"]} for t in tools]}]} if tools else {})}


# ------------------------------------------------------------------ provider reply -> internal form
def map_usage(dialect, u):
    """The provider's usage object -> (the four token categories the meter knows, reasoning tokens or None, why it
    cannot be priced). An unknown field that is not zero is a reason, never ignored."""
    u, why = dict(u or {}), []
    n = lambda v: v if type(v) is int and v >= 0 else None  # noqa: E731
    if dialect == "anthropic_compatible":
        known, out = set(TOKENS), {k: n(u.get(k, 0 if k.startswith("cache") else None)) for k in TOKENS}
        think = None
    elif dialect == "openai_chat":
        known = {"prompt_tokens", "completion_tokens", "total_tokens", "prompt_tokens_details", "completion_tokens_details", "prompt_cache_hit_tokens", "prompt_cache_miss_tokens", "cache_creation_input_tokens"}
        pd, cd = u.get("prompt_tokens_details") or {}, u.get("completion_tokens_details") or {}
        hits = [v for v in (pd.get("cached_tokens"), u.get("prompt_cache_hit_tokens")) if v is not None]
        if len(set(hits)) > 1:
            why.append("two different cache-hit counts")
        cached, prompt = n(hits[0]) if hits else 0, n(u.get("prompt_tokens"))
        out = {"input_tokens": None if prompt is None or cached is None or cached > prompt else prompt - cached, "output_tokens": n(u.get("completion_tokens")), "cache_read_input_tokens": cached, "cache_creation_input_tokens": n(u.get("cache_creation_input_tokens", 0))}
        think = cd.get("reasoning_tokens")
        if u.get("total_tokens") is not None and None not in (prompt, out["output_tokens"]) and u["total_tokens"] != prompt + out["output_tokens"]:
            why.append("total_tokens is not prompt plus completion")
        if u.get("prompt_cache_miss_tokens") is not None and out["input_tokens"] is not None and u["prompt_cache_miss_tokens"] != out["input_tokens"]:
            why.append("cache-miss count is not prompt minus cache hits")
        if set(pd) - {"cached_tokens", "text_tokens", "image_tokens", "audio_tokens", "video_tokens", "cache_creation", "cache_creation_input_tokens", "cache_type"} or set(cd) - {"reasoning_tokens", "text_tokens", "audio_tokens"}:
            why.append("unknown token detail fields")
        if pd.get("cache_creation_input_tokens") or any((pd.get("cache_creation") or {}).values()):   # documented by Alibaba (read 2026-12-07) for explicit caching, which this adapter never asks for
            why.append("cache creation reported although no cache setting was sent")
    elif dialect == "gemini":
        known = {"promptTokenCount", "cachedContentTokenCount", "candidatesTokenCount", "thoughtsTokenCount", "totalTokenCount", "toolUsePromptTokenCount", "promptTokensDetails", "cacheTokensDetails", "candidatesTokensDetails"}
        prompt, cached, cand, think = n(u.get("promptTokenCount")), n(u.get("cachedContentTokenCount", 0)), n(u.get("candidatesTokenCount", 0)), n(u.get("thoughtsTokenCount", 0))
        out = {"input_tokens": None if prompt is None or cached is None or cached > prompt else prompt - cached, "output_tokens": None if cand is None or think is None else cand + think, "cache_read_input_tokens": cached, "cache_creation_input_tokens": 0}
        if u.get("toolUsePromptTokenCount"):
            why.append("tool-use prompt tokens are billed separately")
        if u.get("totalTokenCount") is not None and None not in (prompt, out["output_tokens"]) and u["totalTokenCount"] != prompt + out["output_tokens"]:
            why.append("totalTokenCount is not prompt plus candidates plus thoughts")
    else:
        raise AdapterError(f"unknown dialect {dialect!r}")
    if any(v is None for v in out.values()):
        why.append("a token category is missing")
    extra = sorted(k for k, v in u.items() if k not in known and v not in (None, 0, {}, [], ""))
    if extra:
        why.append(f"unknown usage fields: {extra}")
    return out, think, why


def parse_response(profile, body, tools=None, serial=0):
    """One provider reply -> a reply in the internal form. An unmapped stop reason, a missing message or a reply that
    names another model raises; a tool call whose arguments are not a JSON object is kept with input None and noted."""
    p = PROFILES[profile] if isinstance(profile, str) else profile
    d, notes = p["dialect"], []
    if not isinstance(body, dict):
        raise AdapterError("the reply is not a JSON object")
    if d == "anthropic_compatible":
        content = [Block(b) for b in body.get("content") or []]
        stop, rid, model, usage = body.get("stop_reason"), body.get("id"), body.get("model"), body.get("usage")
        if stop not in STOPS:
            raise AdapterError(f"unmapped stop reason {stop!r}")
    elif d == "openai_chat":
        ch = (body.get("choices") or [None])[0]
        if not isinstance(ch, dict) or not isinstance(ch.get("message"), dict):
            raise AdapterError("the reply has no message")
        msg, fin, content = ch["message"], ch.get("finish_reason"), []
        if msg.get("reasoning_content"):
            content.append(Block(type="thinking", thinking=msg["reasoning_content"], origin=d))
        if isinstance(msg.get("content"), str) and msg["content"]:
            content.append(Block(type="text", text=msg["content"]))
        for c in msg.get("tool_calls") or []:
            f = c.get("function") or {}
            try:
                args = json.loads(f.get("arguments") or "")
            except ValueError:
                args = None
            if not isinstance(args, dict):
                if fin == "length":                                       # cut inside the arguments: not a call
                    notes.append(f"tool call {f.get('name')!r} was cut at the output limit and is dropped")
                    continue
                notes.append(f"tool call {f.get('name')!r}: arguments are not a JSON object")
                args = None
            content.append(Block(type="tool_use", id=c.get("id") or f"call_{serial}_{len(content)}", name=f.get("name"), input=args))
        called = any(b.type == "tool_use" for b in content)
        stop = {"tool_calls": "tool_use", "stop": "tool_use" if called else "end_turn", "length": "max_tokens", "content_filter": "refusal"}.get(fin)
        if stop is None or (fin == "tool_calls" and not called):
            raise AdapterError(f"unmapped finish reason {fin!r}" if stop is None else "finish reason tool_calls without a usable tool call")
        rid, model, usage = body.get("id"), body.get("model"), body.get("usage")
    else:
        cand = (body.get("candidates") or [None])[0]
        if not isinstance(cand, dict):
            raise AdapterError("the reply has no candidate")
        fin, content = cand.get("finishReason"), []
        for part in (cand.get("content") or {}).get("parts") or []:
            if isinstance(part.get("functionCall"), dict):
                fc = part["functionCall"]
                args = fc.get("args") if isinstance(fc.get("args"), dict) else None
                if args is None:
                    notes.append(f"tool call {fc.get('name')!r}: arguments are not a JSON object")
                content.append(Block(type="tool_use", id=fc.get("id") or f"call_{serial}_{len(content)}", name=fc.get("name"), input=args, _part=part))
            elif isinstance(part.get("text"), str):
                content.append(Block(type="thinking", thinking=part["text"], origin=d, _part=part) if part.get("thought") else Block(type="text", text=part["text"], _part=part))
            else:
                raise AdapterError(f"reply part with keys {sorted(part)} cannot be represented")
        called = any(b.type == "tool_use" for b in content)
        stop = {"STOP": "tool_use" if called else "end_turn", "MAX_TOKENS": CUT, "SAFETY": "refusal", "RECITATION": "refusal", "PROHIBITED_CONTENT": "refusal", "BLOCKLIST": "refusal", "SPII": "refusal"}.get(fin)
        if stop is None:
            raise AdapterError(f"unmapped finish reason {fin!r}")
        rid, model, usage = body.get("responseId"), body.get("modelVersion"), body.get("usageMetadata")
    if not isinstance(model, str) or not model.startswith(p["model"]):
        raise AdapterError(f"the reply names model {str(model)[:40]!r}, not the requested {p['model']!r}")
    for b in content:
        if b.type == "tool_use":
            notes += check_tool_input(tools, b.name, b.input)
    mapped, think, why = map_usage(d, usage)
    return Block(content=content, stop_reason=stop, usage=Block({k: (v or 0) for k, v in mapped.items()}), id=rid, model=model, provider_usage=usage, reasoning_tokens=think, unpriced=why, notes=notes)


JSON_TYPES = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "array": list, "object": dict}


def check_tool_input(tools, name, args):
    """Structured-output check of one tool call against the tool's own schema (top level only). Returns problems; changes nothing."""
    if tools is None:
        return []
    t = next((t for t in tools if t["name"] == name), None)
    if t is None:
        return [f"tool {name!r} was not offered"]
    if not isinstance(args, dict):
        return [f"tool {name!r}: no argument object"]
    s = t.get("input_schema") or {}
    out = [f"tool {name!r}: required argument {k!r} is missing" for k in s.get("required", []) if k not in args]
    for k, v in args.items():
        want = (s.get("properties") or {}).get(k)
        if want is None:
            out.append(f"tool {name!r}: argument {k!r} is not in the schema")
        elif want.get("type") in JSON_TYPES and (not isinstance(v, JSON_TYPES[want["type"]]) or (isinstance(v, bool) and want["type"] in ("integer", "number"))):
            out.append(f"tool {name!r}: argument {k!r} is not a {want['type']}")
    return out


# ------------------------------------------------------------------ context budget, prices
def estimate_tokens(system, messages, tools):
    """The pessimistic pre-call estimate the primary track uses: 2.5 characters per token of everything but image data, 1,600 tokens per image."""
    n_img = [0]

    def strip(x):
        if isinstance(x, (dict, list)) or hasattr(x, "model_dump") or hasattr(x, "__dict__"):
            x = x if isinstance(x, (dict, list)) else _d(x)
        if isinstance(x, dict):
            if x.get("type") == "image":
                n_img[0] += 1
                return None
            return {k: strip(v) for k, v in x.items() if k != "_part"}
        if isinstance(x, list):
            return [strip(v) for v in x]
        return x
    text = json.dumps([system, strip(messages), tools or []], default=str)
    return int(len(text) / CHARS_PER_TOKEN) + IMG_TOKENS * n_img[0]


def enforce_context(profile, system, messages, tools, max_tokens):
    p = PROFILES[profile] if isinstance(profile, str) else profile
    est = estimate_tokens(system, messages, tools)
    if est + max_tokens > p["context_tokens"]:
        raise ContextBudgetExceeded(f"estimated {est} prompt tokens + {max_tokens} output tokens exceed the context of {p['context_tokens']}")
    return est


def price_rows():
    return json.loads(ASSESSMENT.read_text())["price_rows_usd_per_million_tokens"]


def price(profile, t=None):
    """USD per million tokens for a request at UTC time `t` (seconds). Documentation prices of 2026-12-07; a row with
    peak hours (weekdays 01:00-04:00 and 06:00-10:00 UTC) is charged at its off-peak row outside them. With no time, the peak row."""
    p = PROFILES[profile] if isinstance(profile, str) else profile
    rows = price_rows()
    if t is not None and p.get("off_peak_row"):
        g = time.gmtime(t)
        if g.tm_wday >= 5 or not (1 <= g.tm_hour < 4 or 6 <= g.tm_hour < 10):
            return rows[p["off_peak_row"]]
    return rows[p["price_row"]]


def cost(row, usage, why=()):
    """USD of one reply from the four token categories, or None when it cannot be priced with this row."""
    if why or any(type(usage.get(k)) is not int for k in TOKENS) or (usage["cache_creation_input_tokens"] and "cache_write" not in row):
        return None
    return (usage["input_tokens"] * row["input"] + usage["cache_read_input_tokens"] * row["cache_read"] + usage["output_tokens"] * row["output"] + usage["cache_creation_input_tokens"] * row.get("cache_write", 0.0)) / 1e6


def cost_bound(profile, system, messages, tools, max_tokens):
    """Pessimistic cost of the next request: the whole estimated prompt at the full input price of the peak row, plus a full output."""
    row = price(profile)
    return (estimate_tokens(system, messages, tools) * row["input"] + max_tokens * row["output"]) / 1e6


# ------------------------------------------------------------------ the step the harness calls
def step_factory(profile, transport, log, sleep=time.sleep, now=time.time):
    """factory(cfg) -> step(system, messages, tools), the same contract as m8_real.claude_step. `transport(request)`
    returns (status, body) and is the caller's: none exists in this file. One row per reply goes to `log`, this
    track's own usage log. An error reply before any output (RETRY_STATUS) is repeated at most twice; a transport that
    raises (connection fault, timeout: billing unknown) is never repeated."""
    p, log = PROFILES[profile], Path(log)
    if log.name == "provider_usage.jsonl":
        raise AdapterError("the alternative-provider usage log is kept apart from the primary provider log")

    def write(row):
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "a") as f:
            f.write(json.dumps({"t": round(now(), 3), "account": ACCOUNT, "profile": profile, "provider": p["provider"], "requested_model": p["model"], **row}, default=str) + "\n")

    def factory(cfg):
        state = {"n": 0}

        def step(system, messages, tools):
            est = enforce_context(p, system, messages, tools, cfg["max_tokens"])                # raises before anything could be sent
            req = build_request(p, system, messages, tools, cfg["max_tokens"])
            state["n"] += 1
            for attempt in range(3):
                try:
                    status, body = transport(req)
                except BaseException as e:
                    write({"event": "transport_error", "error": type(e).__name__, "attempt": attempt, "repeated": False, "billing": "unknown: charge at the bound"})
                    raise
                if status != 200:
                    again = status in RETRY_STATUS and attempt < 2
                    write({"event": "error_reply", "status": status, "attempt": attempt, "repeated": again})
                    if again:
                        sleep(10 * (attempt + 1))
                        continue
                    raise AdapterError(f"provider error reply {status}")
                try:
                    r = parse_response(p, body, tools, serial=state["n"])
                except AdapterError as e:
                    write({"event": "unusable_reply", "error": str(e)[:200], "usage": (body or {}).get("usage") or (body or {}).get("usageMetadata") if isinstance(body, dict) else None, "billing": "the reply was billed; its usage is kept"})
                    raise
                row = price(p, now())
                write({"event": "reply", "id": r.id, "model": r.model, "stop_reason": r.stop_reason, "refused_attempts": attempt, "tools_offered": sorted(t["name"] for t in tools or []),
                       "tools_called": [b.name for b in r.content if b.type == "tool_use"], "usage": r.provider_usage, "mapped_usage": dict(r.usage), "reasoning_count": r.reasoning_tokens, "price_row": row,
                       "cost_usd": cost(row, r.usage, r.unpriced), "unpriced": r.unpriced, "notes": r.notes, "estimated_prompt_tokens": est, "max_tokens": cfg["max_tokens"],
                       "system_sha256": hashlib.sha256(system.encode()).hexdigest() if isinstance(system, str) else None})
                return r
        return step
    return factory
