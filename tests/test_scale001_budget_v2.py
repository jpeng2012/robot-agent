"""Proposed acquisition budget accounting v2 (acquisition_budget_v2.py), CPU only, fake clocks. Used by no live path."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import acquisition_budget_v2 as B  # noqa: E402

M = "claude-opus-5-5"


def test_cache_age_counts_from_the_previous_request_start():
    prev = {"tokens": 80_000, "t_start": 1000.0}                      # dispatched at 1000, reply at 1200 (200 s generation)
    warm = B.input_bound_usd(M, 90_000, prev, now=1000.0 + 260, ttl="5m")
    cold = B.input_bound_usd(M, 90_000, prev, now=1200.0 + 100, ttl="5m")   # 100 s after the reply but 300 s after the start: expired
    assert round(warm, 4) == round((80_000 * 0.2 + 10_000 * 5.0) / 1e6, 4) and round(cold, 4) == round(90_000 * 5.0 / 1e6, 4)
    assert round(B.input_bound_usd(M, 90_000, prev, now=1000.0 + 1000, ttl="1h"), 4) == round((80_000 * 0.2 + 10_000 * 8.0) / 1e6, 4)   # a 17-minute score: still warm at 1 h
    assert B.input_bound_usd(M, 90_000, None, now=0, ttl="1h") == 90_000 * 8.0 / 1e6                                                # unknown state: a full write


def test_one_effective_limit_with_a_post_score_reserve_and_a_floor():
    p = B.request_plan(M, 2.2, 0.7, 50_000, None, 0, 24000, valid_scores=0, post_score_reserve=0.8)                        # input bound 0.40 (cold, 1 h rate)
    assert p["send"] and p["max_tokens"] == 15000 and p["bound_usd"] <= 2.2 - 0.7 - 0.8 + 1e-9                                 # the reserve stays unspendable before the first score
    assert B.request_plan(M, 2.2, 0.7, 50_000, None, 0, 24000, valid_scores=1, post_score_reserve=0.8)["max_tokens"] == 24000     # after it the configured limit applies again
    assert not B.request_plan(M, 2.2, 2.1, 50_000, None, 0, 24000, valid_scores=1, post_score_reserve=0.8)["send"]               # below the floor: not sent
    assert B.request_plan(M, 2.2, 0.0, 1000, None, 0, 24000, valid_scores=0, post_score_reserve=0.8)["max_tokens"] == 24000       # the configured limit is never raised


def test_usage_priced_with_both_cache_durations_and_unpriced_use_refused():
    u = {"input_tokens": 10, "output_tokens": 100, "cache_read_input_tokens": 1000, "cache_creation_input_tokens": 3000,
         "cache_creation": {"ephemeral_5m_input_tokens": 1000, "ephemeral_1h_input_tokens": 2000}}
    assert B.usage_cost_v2(M, u) == (round((10 * 4 + 100 * 20 + 1000 * 0.2 + 1000 * 5 + 2000 * 8) / 1e6, 6), [])
    assert B.usage_cost_v2(M, {**u, "server_tool_use": {"web_search_requests": 1}})[0] is None
    assert B.usage_cost_v2(M, {**u, "cache_creation": {"ephemeral_5m_input_tokens": 1, "ephemeral_1h_input_tokens": 1}})[0] is None
    assert B.usage_cost_v2(M, {"input_tokens": 1})[0] is None


def test_m9r1a_f1_would_have_continued_under_v2():
    # archived figures: spent 1.4831, prompt estimate 87,308 -> 94,510, turn-17 request start 480.5, next request at 789.7 (after the 272.18 s score)
    p = B.request_plan(M, 2.2, 1.4831, 94_510, {"tokens": 87_308, "t_start": 480.5}, 789.7, 24000, valid_scores=1, post_score_reserve=0.8)
    assert p["send"] and p["max_tokens"] == 24000 and 1.4831 + p["bound_usd"] <= 2.2
