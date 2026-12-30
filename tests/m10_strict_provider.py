"""A STRICT mocked Messages API for the SCALE001-M10 C1 acquisition tests (user turn 25 B). It sits behind the real
anthropic SDK as an httpx transport, so it sees the exact JSON body the production transport
(acquisition_harness_v2.claude_step_v2) serializes, and it answers with a real event stream that the SDK parses into
its own content-block objects, which the session then sends back. Nothing leaves the process; no credential is read.

It rejects a request the way the provider documents (preserved-thinking prefix checks):
- a thinking or redacted_thinking block is accepted only at the position it was issued for, unchanged, after exactly
  the system text, tool definitions and earlier messages it was produced after; otherwise HTTP 400 with the provider's
  message "messages.<i>.content.<j>: Invalid `signature` in `thinking` block. The block is bound to a different
  conversation." (cache_control markers and key order do not count, as documented);
and, stricter than the provider, it rejects any request whose system text or tool definitions differ from the
previous request, whose earlier messages (and the previous response) are not repeated byte for byte, or whose tool
results do not come first, in tool_use order, in the message after a tool_use turn."""
import hashlib
import json

import anthropic
import httpx2 as httpx                                                         # the HTTP library of the installed anthropic SDK

_REAL = anthropic.Anthropic                                                  # the SDK class, whatever a test has patched since


def _canon(x):
    if isinstance(x, dict):
        return {k: _canon(v) for k, v in x.items() if k != "cache_control"}
    if isinstance(x, list):
        return [_canon(v) for v in x]
    return x


def _h(*parts):
    return hashlib.sha256(json.dumps(_canon(list(parts)), sort_keys=True).encode()).hexdigest()


def _error(msg):
    return httpx.Response(400, json={"type": "error", "error": {"type": "invalid_request_error", "message": msg}})


class StrictServer:
    """script: one entry per accepted request (or a callable (n, body) -> entry, a model that reads the conversation), a list of blocks: ("thinking", text) | ("redacted",) | ("text", s) |
    ("tool", name, input). usage: None (small typical numbers), "cold" (the plan-free worst case is not known here:
    the whole serialized prompt at 2.5 characters per token written at 1 hour, and 8,000 output tokens), or a dict."""

    def __init__(self, script, usage=None, model="claude-opus-5-5", effort="medium"):
        self.script, self.usage, self.model, self.effort = script if callable(script) else list(script), usage, model, effort
        self.issued, self.bodies, self.accepted, self.rejected, self.responses = {}, [], [], [], []

    # ------------------------------------------------------------------ checks
    def check(self, b):
        sys_, tools, msgs = b.get("system"), b.get("tools", []), b["messages"]
        for i, m in enumerate(msgs):                                      # the provider's binding check, first
            if m["role"] != "assistant" or not isinstance(m["content"], list):
                continue
            for j, blk in enumerate(m["content"]):
                if blk.get("type") not in ("thinking", "redacted_thinking"):
                    continue
                iss = self.issued.get(blk.get("signature") if blk["type"] == "thinking" else blk.get("data"))
                if iss is None or iss["prefix"] != _h(sys_, tools, msgs[:i]) or iss["block"] != blk or iss["position"] != j:
                    return (f"messages.{i}.content.{j}: Invalid `signature` in `thinking` block. The block is bound to a different conversation. Remove the block, "
                            "or set `thinking.block_binding.prefix_mismatch_behavior` to \"drop_block\".")
        if self.accepted:                                                  # stricter than the provider: an append-only prefix
            prev = self.accepted[-1]
            if _canon(sys_) != _canon(prev["system"]):
                return "strict mock: the system text changed"
            if _canon(tools) != _canon(prev["tools"]):
                return "strict mock: the tool definitions changed"
            want = prev["messages"] + [{"role": "assistant", "content": self.responses[-1]}]
            if _canon(msgs[:len(want)]) != _canon(want):
                k = next((i for i, (a, w) in enumerate(zip(msgs, want)) if _canon(a) != _canon(w)), len(msgs))
                return f"strict mock: messages.{k} differs from what was sent or received before"
        for i, m in enumerate(msgs):                                      # tool results first, in tool_use order
            if m["role"] != "assistant" or not isinstance(m["content"], list):
                continue
            ids = [blk["id"] for blk in m["content"] if blk.get("type") == "tool_use"]
            if ids and i + 1 < len(msgs):
                nxt = msgs[i + 1]["content"] if isinstance(msgs[i + 1]["content"], list) else []
                got = [blk.get("tool_use_id") for blk in nxt[:len(ids)] if blk.get("type") == "tool_result"]
                if msgs[i + 1]["role"] != "user" or got != ids:
                    return f"messages.{i + 1}: tool_result blocks must come first and answer every tool_use id of messages.{i} in order"
        if b.get("thinking") != {"type": "adaptive"} or b.get("model") != self.model or (b.get("output_config") or {}).get("effort") != self.effort:
            return "strict mock: the model, thinking or effort configuration differs from C1"
        return None

    # ------------------------------------------------------------------ the stream
    def handle(self, request):
        b = json.loads(request.content)
        self.bodies.append(b)
        bad = self.check(b)
        if bad:
            self.rejected.append(bad)
            return _error(bad)
        n, prefix = len(self.accepted) + 1, _h(b.get("system"), b.get("tools", []), b["messages"])
        spec = self.script(n, b) if callable(self.script) else self.script.pop(0)
        blocks = []
        for j, s in enumerate(spec):
            sig = hashlib.sha256(f"{prefix}:{n}:{j}".encode()).hexdigest()
            if s[0] == "thinking":
                blocks.append({"type": "thinking", "thinking": s[1], "signature": "sig" + sig})
            elif s[0] == "redacted":
                blocks.append({"type": "redacted_thinking", "data": "red" + sig})
            elif s[0] == "text":
                blocks.append({"type": "text", "text": s[1]})
            else:
                blocks.append({"type": "tool_use", "id": "toolu_" + hashlib.sha256(f"{n}:{j}".encode()).hexdigest()[:24], "name": s[1], "input": s[2]})
        for j, blk in enumerate(blocks):
            if blk["type"] in ("thinking", "redacted_thinking"):
                self.issued[blk.get("signature") or blk.get("data")] = {"prefix": prefix, "block": blk, "position": j}
        self.accepted.append(b)
        self.responses.append(blocks)
        chars = len(json.dumps(b))
        if self.usage == "cold":
            u = {"input_tokens": 0, "output_tokens": 8000, "cache_read_input_tokens": 0, "cache_creation_input_tokens": chars // 3}
        elif isinstance(self.usage, dict):
            u = dict(self.usage)
        else:
            u = {"input_tokens": 20, "output_tokens": 600, "cache_read_input_tokens": 0, "cache_creation_input_tokens": chars // 4}
        w = u["cache_creation_input_tokens"]
        u.setdefault("cache_creation", {"ephemeral_1h_input_tokens": w, "ephemeral_5m_input_tokens": 0})
        stop = "tool_use" if any(x["type"] == "tool_use" for x in blocks) else "end_turn"
        ev = [("message_start", {"type": "message_start", "message": {"id": f"msg_cpu_{n:02d}", "type": "message", "role": "assistant", "model": self.model, "content": [],
                                                                       "stop_reason": None, "stop_sequence": None, "usage": {**u, "output_tokens": 1}}})]
        for j, blk in enumerate(blocks):
            if blk["type"] == "thinking":
                ev += [("content_block_start", {"type": "content_block_start", "index": j, "content_block": {"type": "thinking", "thinking": "", "signature": ""}}),
                       ("content_block_delta", {"type": "content_block_delta", "index": j, "delta": {"type": "thinking_delta", "thinking": blk["thinking"]}}),
                       ("content_block_delta", {"type": "content_block_delta", "index": j, "delta": {"type": "signature_delta", "signature": blk["signature"]}})]
            elif blk["type"] == "redacted_thinking":
                ev += [("content_block_start", {"type": "content_block_start", "index": j, "content_block": blk})]
            elif blk["type"] == "text":
                ev += [("content_block_start", {"type": "content_block_start", "index": j, "content_block": {"type": "text", "text": ""}}),
                       ("content_block_delta", {"type": "content_block_delta", "index": j, "delta": {"type": "text_delta", "text": blk["text"]}})]
            else:
                ev += [("content_block_start", {"type": "content_block_start", "index": j, "content_block": {**blk, "input": {}}}),
                       ("content_block_delta", {"type": "content_block_delta", "index": j, "delta": {"type": "input_json_delta", "partial_json": json.dumps(blk["input"])}})]
            ev += [("content_block_stop", {"type": "content_block_stop", "index": j})]
        ev += [("message_delta", {"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None}, "usage": {"output_tokens": u["output_tokens"]}}),
               ("message_stop", {"type": "message_stop"})]
        body = "".join(f"event: {e}\ndata: {json.dumps(d)}\n\n" for e, d in ev).encode()
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body)


def install(monkeypatch, server):
    """Route the production transport's anthropic.Anthropic(...) through the strict server (a dummy key, no network)."""
    import anthropic
    monkeypatch.setattr(anthropic, "Anthropic", lambda **kw: _REAL(api_key="x", http_client=httpx.Client(transport=httpx.MockTransport(server.handle)), **kw))
    return server
