#!/usr/bin/env python3
"""Acquisition budget accounting, version 2 (approved for implementation 2026-12-08; prospective methodology, CPU only).
Used only by acquisition_harness_v2.py and its successor protocols. The frozen M8/M9/M6-A0 paths keep
scale001_m3_coder.cost_bound (GAP_S = 270 s, 5-minute cache) and m8_real.usage_cost unchanged.

This revises the proposal committed in cc75583 (which was never used) to the approved rules:
  1. 1-hour prompt cache. Both cache-write durations are priced (1-hour writes at 2x base input, confirmed on the
     provider's published price table); a usage object with a 1-hour write is priced, not "unpriced".
  2. Cache age is measured from the START of the previous request and recorded, but it is a diagnostic only: a cache
     hit is never assumed, even within the lifetime. Every request bound prices the whole prompt as a 1-hour write
     (the highest input rate) plus the full output limit, so the bound is an upper bound whatever the cache does.
  3. One output limit, frozen in the protocol and identical for every arm: the same value goes to the cost guard, the
     meter's reservation and the provider request's max_tokens. It is never shrunk to fit a budget.
  4. Post-score reservation: an acquisition score may start only if, after it, the session can still pay the cold
     bound of the request that carries its feedback (the current prompt, the bounded feedback, the bounded results of
     the turn's remaining tool calls, and the full output limit).
Estimated prompt sizes are scale001_m3_coder's (2.5 characters per token on the JSON form, fixed tokens per image)."""
import math

# USD per million tokens. Checked against the provider's published price table (platform.claude.com pricing page,
# confirmed by the user 2026-12-08): 1-hour cache writes cost 2x base input, 5-minute writes 1.25x, reads 0.1x.
PRICES_V2 = {"claude-opus-5-5": {"input": 4.0, "output": 20.0, "cache_read": 0.2, "cache_write_5m": 5.0, "cache_write_1h": 8.0}}
TTL_S = {"5m": 300, "1h": 3600}
CHARS_PER_TOKEN = 2.5                         # scale001_m3_coder.cost_bound's estimate
VERSION = "acquisition-budget/2.1"                # 2 = the superseded proposal below


def worst_input_rate(model, ttl="1h"):
    """The highest price any input token can have under this cache setting (USD per token)."""
    p = PRICES_V2[model]
    return max(p["input"], p[f"cache_write_{ttl}"]) / 1e6


def cache_age_s(prev_start, now):
    """Age of the cache entry the next request could read, from the previous request's START (None before the first)."""
    return None if prev_start is None else round(now - prev_start, 3)


def request_bound_usd(model, prompt_tokens, max_tokens, ttl="1h"):
    """Cold bound of one request: every prompt token at the worst input rate, plus the full output limit."""
    return prompt_tokens * worst_input_rate(model, ttl) + max_tokens * PRICES_V2[model]["output"] / 1e6


def plan_request(model, cap_usd, spent_usd, prompt_tokens, max_tokens, prev_start, now, ttl="1h"):
    """One decision for one request. `send` is False when spent + the cold bound would exceed the session cap.
    `within_ttl` is recorded for analysis only and never lowers the bound."""
    bound = request_bound_usd(model, prompt_tokens, max_tokens, ttl)
    age = cache_age_s(prev_start, now)
    return {"version": VERSION, "send": spent_usd + bound <= cap_usd + 1e-12, "max_tokens": int(max_tokens), "bound_usd": round(bound, 6), "est_prompt_tokens": int(math.ceil(prompt_tokens)),
            "ttl": ttl, "cache_age_s": age, "within_ttl": age is not None and age <= TTL_S[ttl], "cache_assumed": "none (cold bound)"}


def tokens_for_chars(chars):
    return int(math.ceil(chars / CHARS_PER_TOKEN))


def post_score_plan(model, cap_usd, spent_usd, prompt_tokens, result_tokens_bound, max_tokens, ttl="1h"):
    """Whether an acquisition score may start: after it, the request carrying its feedback must still fit.
    `prompt_tokens` is the estimate of everything already in the next request (conversation and the results of this
    turn so far); `result_tokens_bound` bounds what this score and the turn's remaining tool calls can add."""
    need = request_bound_usd(model, prompt_tokens + result_tokens_bound, max_tokens, ttl)
    return {"version": VERSION, "allowed": spent_usd + need <= cap_usd + 1e-12, "reserved_for_the_feedback_request_usd": round(need, 6), "spent_usd": round(spent_usd, 6),
            "cap_usd": cap_usd, "est_prompt_tokens": int(math.ceil(prompt_tokens)), "result_tokens_bound": int(result_tokens_bound), "max_tokens": int(max_tokens)}


def usage_cost_v2(model, usage):
    """Cost of one response from the provider's usage object with both cache durations priced: (cost, reasons).
    Cost is None whenever any reason exists (the caller charges the request's bound instead, never zero)."""
    p, u, why = PRICES_V2.get(model), dict(usage or {}), []
    if p is None:
        return None, ["no price table for this model"]
    if any(type(u.get(k)) is not int or u[k] < 0 for k in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")):
        return None, ["a token category is missing"]
    cc = u.get("cache_creation") or {}
    w5, w1 = int(cc.get("ephemeral_5m_input_tokens", 0) or 0), int(cc.get("ephemeral_1h_input_tokens", 0) or 0)
    if not cc and u["cache_creation_input_tokens"]:
        why.append("cache writes without a duration breakdown")      # the duration decides the price: not assumed
    elif cc and w5 + w1 != u["cache_creation_input_tokens"]:
        why.append("the cache-write breakdown does not add up")
    if any(v for v in (u.get("server_tool_use") or {}).values()):
        why.append("server-tool use is billed separately")
    if u.get("service_tier") not in (None, "standard") or u.get("speed") not in (None, "standard"):
        why.append("service tier or speed is not standard")
    known = {"input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens", "cache_creation", "server_tool_use", "service_tier", "speed", "inference_geo", "output_tokens_details"}
    extra = sorted(k for k, v in u.items() if k not in known and v not in (None, 0, {}, [], ""))
    if extra:
        why.append(f"unknown usage fields: {extra}")
    cost = (u["input_tokens"] * p["input"] + u["output_tokens"] * p["output"] + u["cache_read_input_tokens"] * p["cache_read"] + w5 * p["cache_write_5m"] + w1 * p["cache_write_1h"]) / 1e6
    return (None if why else round(cost, 9)), why


# ------------------------------------------------------------------ superseded proposal (cc75583), kept unchanged
# Never used by any session. Kept only so that the committed historical analysis docs/scale001/m9r1/cache_analysis.py
# reproduces its output. It assumed a warm cache within the lifetime and shrank the output limit to fit the budget;
# the approved rules above do neither. acquisition_harness_v2 must not call these.
SAFETY_MARGIN_S = 30
MIN_USEFUL_OUTPUT = 4000


def input_bound_usd(model, prompt_tokens, prev, now, ttl="1h"):
    p = PRICES_V2[model]
    warm = prev is not None and now - prev["t_start"] <= TTL_S[ttl] - SAFETY_MARGIN_S
    cached = min(prev["tokens"], prompt_tokens) if warm else 0.0
    return (cached * p["cache_read"] + (prompt_tokens - cached) * p[f"cache_write_{ttl}"]) / 1e6


def reserve_usd(valid_scores, post_score_reserve):
    return post_score_reserve if valid_scores == 0 else 0.0


def effective_max_tokens(model, cap_usd, spent_usd, input_usd, reserve, limit):
    room = cap_usd - spent_usd - input_usd - reserve
    n = min(int(limit), math.floor(room * 1e6 / PRICES_V2[model]["output"])) if room > 0 else 0
    return n if n >= MIN_USEFUL_OUTPUT else 0


def request_plan(model, cap_usd, spent_usd, prompt_tokens, prev, now, limit, valid_scores, post_score_reserve, ttl="1h"):
    inp = input_bound_usd(model, prompt_tokens, prev, now, ttl)
    n = effective_max_tokens(model, cap_usd, spent_usd, inp, reserve_usd(valid_scores, post_score_reserve), limit)
    return {"version": "acquisition-budget/2", "send": n > 0, "max_tokens": n, "bound_usd": round(inp + n * PRICES_V2[model]["output"] / 1e6, 6), "input_bound_usd": round(inp, 6), "ttl": ttl}
