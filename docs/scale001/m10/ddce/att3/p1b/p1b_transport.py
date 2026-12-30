"""ATT3-P1b model transport: acquisition_harness_v2.claude_step_v2 (the frozen version-2 transport) plus, only when the
session config sets `context_editing` (decision D18), the provider's server-side context editing. Without it the
request is byte-for-byte what claude_step_v2 sends, and claude_step_v2 itself is returned.

Why server-side editing and not trimming: Opus 5.5 keeps earlier thinking blocks bound to the exact history before
them, so client-side trimming of old tool results would drop that reasoning or fail the request; the provider
documents that "server-side context management never invalidates thinking blocks" (checked 2026-12-20,
platform.claude.com/docs/en/build-with-claude/context-editing; beta `context-management-2025-06-27`; strategies
`clear_thinking_20251015` with keep {"type": "thinking_turns"} and `clear_tool_uses_20250919` with trigger
{"type": "input_tokens"}, keep {"type": "tool_uses"}, clear_at_least {"type": "input_tokens"}). Not verified on that
page, so checked by the paid first-call checkpoint before any session continues: the order of the two strategies
(clear_thinking first, as the page's summary reported), the response field that reports applied edits, and
streaming support. The client keeps the unmodified history (the page: no sync with the edited version is needed)."""
import hashlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

BETA = "context-management-2025-06-27"


def edits(ce):
    """The context_management parameter for a session's `context_editing` config."""
    return {"edits": [
        {"type": "clear_thinking_20251015", "keep": {"type": "thinking_turns", "value": int(ce["keep_thinking_turns"])}},
        {"type": "clear_tool_uses_20250919", "trigger": {"type": "input_tokens", "value": int(ce["trigger_tokens"])},
         "keep": {"type": "tool_uses", "value": int(ce["keep_tool_uses"])},
         "clear_at_least": {"type": "input_tokens", "value": int(ce["clear_at_least_tokens"])}}]}


def claude_step_p1b(cfg, log, client=None):
    """The session transport. `client`: injected in tests (an object with .beta.messages.stream); built from the
    anthropic SDK otherwise, exactly as claude_step_v2 builds its own."""
    import acquisition_harness_v2 as HV
    ce = cfg.get("context_editing")
    if not ce:
        return HV.claude_step_v2(cfg, log)
    import m8_real as R
    if client is None:
        import anthropic
        client = anthropic.Anthropic(timeout=cfg["request_timeout_s"], max_retries=0)
    cm_param = edits(ce)

    def retryable(e):
        code = getattr(e, "status_code", None)
        return code in (429, 500, 502, 503, 529)

    def step(system, messages, tools, plan):
        if plan["max_tokens"] != cfg["max_tokens"]:
            raise ValueError("the request plan's output limit differs from the frozen limit")
        kw = {"tools": tools} if tools else {}
        for attempt in range(3):                                         # claude_step_v2's retry rule, unchanged
            t_start = time.time()
            cm = client.beta.messages.stream(model=cfg["model"], max_tokens=plan["max_tokens"], system=system, messages=messages, thinking={"type": "adaptive"},
                                             output_config={"effort": cfg["effort"]}, cache_control={"type": "ephemeral", "ttl": plan["ttl"]},
                                             betas=[BETA], context_management=cm_param, **kw)
            try:
                stream = cm.__enter__()
            except BaseException as e:
                again = retryable(e) and attempt < 2
                R._transport_error(log, e, cfg, system, attempt, "before any output", again)
                if again:
                    time.sleep(10 * (attempt + 1))
                    continue
                raise
            try:
                r = stream.get_final_message()
            except BaseException as e:
                R._transport_error(log, e, cfg, system, attempt, "after the response had started", False)
                raise
            finally:
                cm.__exit__(None, None, None)
            applied = getattr(r, "context_management", None)
            with open(log, "a") as f:
                f.write(json.dumps({"t": round(time.time(), 3), "t_start": round(t_start, 3), "id": r.id, "model": r.model, "requested_model": cfg["model"], "stop_reason": r.stop_reason,
                                    "refused_attempts": attempt, "max_tokens": plan["max_tokens"], "ttl": plan["ttl"], "bound_usd": plan["bound_usd"],
                                    "tools_offered": sorted(t["name"] for t in tools or []), "tools_called": [b.name for b in r.content if b.type == "tool_use"], "usage": r.usage.model_dump(),
                                    "system_sha256": hashlib.sha256(system.encode()).hexdigest() if isinstance(system, str) else None,
                                    "context_management": cm_param, "applied_edits": applied.model_dump() if hasattr(applied, "model_dump") else applied}, default=str) + "\n")
            return r
    return step
