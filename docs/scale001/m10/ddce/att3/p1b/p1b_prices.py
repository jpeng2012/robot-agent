"""ATT3-P1b session model and its prices (changed by the user 2026-12-21 from Claude Sonnet 5.5, core attempt 1): Claude Sonnet 5.6 for all four
sessions (two B, two C; never mixed across conditions), $16.20 per session, $64.80 stage (attempt 2), four rounds, D19 allowances,
compact feedback with on-demand detail, no server-side context editing.

The price is REGISTERED in the centralized table (acquisition_budget_v2.PRICES_V2, the one table the cold-bound guard,
the usage pricing, the meter's settlement, the first-call checkpoint and the reconciliation read) when this module is
imported. The file acquisition_budget_v2.py itself is not edited: it is frozen infrastructure of earlier stages
(tests/test_tree_backend.py::test_the_frozen_infrastructure_is_unchanged; earlier authorization records pin its hash).
A registration that disagrees with an entry already in the table is refused, never overwritten.

Verified 2026-12-21 against the provider's documentation (no inference request):
  pricing        platform.claude.com/docs/en/about-claude/pricing: Claude Sonnet 5.6 base input $2, 5-minute cache
                 write $2.50, 1-hour cache write $4, cache hits and refreshes $0.10 (0.05x base input), output $10 per
                 million tokens; the full 1M context window at standard pricing (no long-context premium)
  identifier     platform.claude.com/docs/en/about-claude/models/overview: API ID `claude-sonnet-5-6`
                 (dateless IDs are pinned snapshots)
  limits         context window 1M tokens, maximum output 128K tokens; minimum cacheable prompt 512 tokens
  thinking       adaptive accepted (`disabled` and `budget_tokens` are not); effort low..max, default medium (the sessions send
                 `high` explicitly); a history edited before a returned thinking block is an error (the sessions only append)
  caching        top-level automatic cache_control and the 1-hour lifetime supported
NOT verified here: the account's access to the model through the Models endpoint (GET /v1/models/claude-sonnet-5-6).
This machine holds no API credential; `p1b_model_check.py` makes that one free request when the user runs it, and
the core freeze requires its record (MODEL_CHECK below)."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import acquisition_budget_v2 as BV  # noqa: E402
import scale001_m3_coder as M3  # noqa: E402  (its cost bound sizes every request; it reads coding_agent.PRICES)

MODEL = "claude-sonnet-5-6"
PRICE = {"input": 2.0, "output": 10.0, "cache_read": 0.1, "cache_write_5m": 2.5, "cache_write_1h": 4.0}   # USD per million tokens
VERIFIED = {"date": "2026-12-21", "pricing": "https://platform.claude.com/docs/en/about-claude/pricing",
            "models": "https://platform.claude.com/docs/en/about-claude/models/overview",
            "context_window_tokens": 1_000_000, "max_output_tokens": 128_000, "min_cacheable_prompt_tokens": 512,
            "thinking": {"type": "adaptive"}, "effort_levels": ["low", "medium", "high", "xhigh", "max"], "effort_default": "medium",
            "cache_ttl": ["5m", "1h"], "long_context_premium": None}
MODEL_CHECK = HERE / "p1b_model_check_att2.json"                             # written by p1b_model_check.py (the user's credential)


def register(table=None):
    """Put the session model's price into the centralized table; refuse a conflicting entry."""
    table = BV.PRICES_V2 if table is None else table
    if table.setdefault(MODEL, dict(PRICE)) != PRICE:
        raise RuntimeError(f"the centralized price table already holds a different price for {MODEL}")
    return table[MODEL]


def register_bound(table=None):
    """The same price in the older table the prompt-size bound reads (`scale001_m3_coder.cost_bound`, 5-minute cache
    write): without an entry the first request of a session raises KeyError. Conflicts are refused."""
    table = M3.PRICES if table is None else table
    want = {"input": PRICE["input"], "output": PRICE["output"], "cache_read": PRICE["cache_read"], "cache_write": PRICE["cache_write_5m"]}
    if table.setdefault(MODEL, dict(want)) != want:
        raise RuntimeError(f"the request-bound price table already holds a different price for {MODEL}")
    return table[MODEL]


def check_problems(rec):
    """Why a Models-endpoint record (p1b_model_check.py) does not confirm the session model (empty: it does)."""
    if not isinstance(rec, dict):
        return ["no model check record"]
    m = rec.get("model") or {}
    bad = []
    if rec.get("requested") != MODEL or m.get("id") != MODEL:
        bad.append(f"the endpoint did not return {MODEL}")
    if m.get("max_input_tokens") != VERIFIED["context_window_tokens"]:
        bad.append("max_input_tokens differs from the documented context window")
    if not isinstance(m.get("max_tokens"), int) or m["max_tokens"] < 32000:
        bad.append("max_tokens is below the frozen output limit (32000)")
    if rec.get("inference_requests") != 0:
        bad.append("the record does not state that no inference request was made")
    return bad


register()
register_bound()
