#!/usr/bin/env python3
"""ATT3-P1b: which model fits the approved API budget, at the MEASURED Q0 feedback sizes (CPU; no model call).

  python3 p1b_model_budget.py [Q0_EVIDENCE_DIR] [write]

Fixed by the user (2026-12-21): $17 per session, four sessions (two B, two C), $68 hard stage cap, four submission
rounds, the D19 phase allowances (0.30 / 0.20), the same model for B and C. Nothing here changes a cap or a
verification rule; this file only compares models and feedback representations.

Reused, unchanged: p1b_api_budget.simulate (the turn-by-turn session model with the frozen cold-bound guard and the
serialized feedback reservation) and its two scenarios. The model's price is the only thing swapped per candidate.

Measured (from the Q0 execute round's real rows, through the production path p1b_rounds.session_feedback and
p1b_evidence.compact, exactly as Q0.10 does): the full feedback characters per case and the compact first page's
header and per-case line, per condition, over every host-authored arm, on the cases the round actually ran (a case
without a row is a "not run" stub of about 1 KB and is left out). Per case: the mean over arms (expected scenario;
most arms decline) and the largest, an executed three-move run (conservative scenario: every one of the 15 cases at
that size).

Feedback representations compared:
  full        the agent reads every case's detailed feedback each round (15 cases)
  compact+K   the production delivery: the compact first page (all 15 outcomes, the reason, the status codes), then
              the detailed page of K cases on demand through the `feedback` tool (K = 4 expected, 8 conservative)
Sensitivity: the per-case size multiplied by 1.0, 1.5 and 2.0 (the measurement has two cases and host-authored arms),
and the cache expiring during every GPU round (cold) or surviving it.

Prices: the provider's price page, read 2026-12-21 (PRICES below; USD per million tokens). Claude Haiku 5.5 charges
its higher rates for any request whose prompt exceeds 100,000 tokens; both rates are simulated."""
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p1b_api_budget as AB  # noqa: E402

BV = AB.BV
SOURCE = "https://platform.claude.com/docs/en/about-claude/pricing (read 2026-12-21)"
PRICES = {
    "claude-opus-5-5": {"input": 4.0, "output": 20.0, "cache_read": 0.2, "cache_write_5m": 5.0, "cache_write_1h": 8.0},
    "claude-sonnet-5-5": {"input": 2.0, "output": 10.0, "cache_read": 0.1, "cache_write_5m": 2.5, "cache_write_1h": 4.0},
    "claude-sonnet-5": {"input": 2.0, "output": 10.0, "cache_read": 0.2, "cache_write_5m": 2.5, "cache_write_1h": 4.0},
    "claude-haiku-5-5 (prompt <= 100K)": {"input": 0.1, "output": 0.5, "cache_read": 0.01, "cache_write_5m": 0.125, "cache_write_1h": 0.2},
    "claude-haiku-5-5 (prompt > 100K)": {"input": 0.5, "output": 2.5, "cache_read": 0.05, "cache_write_5m": 0.625, "cache_write_1h": 1.0},
}
CAP, SESSIONS, STAGE, MAX_TOKENS, ALLOWANCE, ROUNDS = 17.0, 4, 68.0, 32000, (0.30, 0.20), 4
ON_DEMAND = {"expected": 4, "conservative": 8}
MULTS = (1.0, 1.5, 2.0)
N_CASES = 15


def measured(evidence):
    """Characters, per condition, from the execute round's rows: full feedback per case, compact header and line."""
    import p1b_evidence as EV
    import p1b_pilot as PI
    import p1b_q0 as Q
    import p1b_rounds as RD
    import p1a_pilot as PP
    evidence = Path(evidence)
    arts = json.loads((evidence / "roundq0x" / "artifacts.json").read_text())
    dev = Q.dev_panel()
    keys, case_of = {e["key"] for e in dev}, {e["key"]: e["case"] for e in dev}
    rows = [r for r in PP.rows(evidence / "roundq0x") if r.get("key") in keys]
    ran = {case_of[r["key"]] for r in rows}
    out = {}
    for cond in EV.CONDITIONS:
        full, line, head = [], [], []
        for a in arts:
            if a.get("q0_role") not in ("witness", "positive_control", "host_control"):
                continue
            cases = RD.session_feedback(rows, a["label"], cond, case_of)
            fb = {"artifact": a["label"], "round": 1, "summary": PI.round_summary(cases), "cases": cases}
            full += [len(json.dumps({c: x}, default=str)) for c, x in cases.items() if c in ran]   # a case without a row is a 1 KB "not run" stub
            page = EV.compact(fb, cond)
            per = {c: len(json.dumps({c: x}, default=str)) for c, x in page["cases"].items()}
            line += [n for c, n in per.items() if c in ran]
            head.append(len(json.dumps(page, default=str)) - sum(per.values()))
        out[cond] = {"cases_measured": sorted({case_of[r["key"]] for r in rows}), "arms": len(head),
                     "full_per_case": {"mean": round(statistics.mean(full)), "max": max(full), "min": min(full)},
                     "compact_line": {"mean": round(statistics.mean(line)), "max": max(line)}, "compact_header": max(head),
                     "full_round_15_cases": {"expected": round(statistics.mean(full) * N_CASES), "conservative": max(full) * N_CASES},
                     "compact_page_15_cases": max(head) + max(line) * N_CASES}
    return out


def run(model, sz, sc, fb_chars, mult, survives):
    held = (BV.PRICES_V2[AB.MODEL], AB.PRICE)
    BV.PRICES_V2[AB.MODEL] = AB.PRICE = PRICES[model]           # simulate names its model by this key: the price is swapped, nothing else
    try:
        r = AB.simulate({**sz, "feedback_round": fb_chars}, sc, CAP, MAX_TOKENS, None, ALLOWANCE, ROUNDS, fb_mult=mult, cache_survives=survives)
    finally:
        BV.PRICES_V2[AB.MODEL], AB.PRICE = held
    return {"submissions": r["submissions"], "feedback_processed": r["feedback_processed"], "revisions_completed": max(0, min(r["submissions"] - 1, r["feedback_processed"])),
            "meaningful_revision": r["meaningful_revision"], "spent_usd": r["spent_usd"], "turns": r["turns"], "final_prompt_tokens": r["final_prompt_tokens"], "end": r["end"]}


def main(evidence):
    sz, ms = AB.sizes(), measured(evidence)
    res = {"schema": "att3.p1b.model_budget.v1", "prices_usd_per_mtok": PRICES, "price_source": SOURCE, "evidence": str(Path(evidence).name),
           "fixed": {"session_cap_usd": CAP, "sessions": SESSIONS, "stage_cap_usd": STAGE, "max_tokens": MAX_TOKENS, "phase_allowances": ALLOWANCE, "rounds": ROUNDS},
           "measured_chars": ms, "modelled_feedback_round_chars": {c: sz[c]["feedback_round"] for c in sz}, "scenarios": AB.SCENARIOS,
           "on_demand_cases": ON_DEMAND, "results": {}}
    for model in PRICES:
        for cond in sz:
            for sname, sc in AB.SCENARIOS.items():
                per_case = ms[cond]["full_per_case"]["mean" if sname == "expected" else "max"]
                reps = {"full": ms[cond]["full_round_15_cases"][sname],
                        f"compact+{ON_DEMAND[sname]}": ms[cond]["compact_page_15_cases"] + ON_DEMAND[sname] * per_case}
                for rep, chars in reps.items():
                    for m in MULTS:
                        for surv in (True, False):
                            res["results"].setdefault(model, {}).setdefault(cond, {}).setdefault(sname, {}).setdefault(rep.split("+")[0], {})[
                                f"x{m} {'warm' if surv else 'cold'}"] = {"feedback_chars_per_round": round(chars * m), **run(model, sz[cond], sc, chars, m, surv)}
    summ = {}
    for model, d in res["results"].items():
        for sname in AB.SCENARIOS:
            for rep in ("full", "compact"):
                cells = [d[c][sname][rep] for c in d]
                summ.setdefault(model, {})[f"{sname} / {rep}"] = {
                    k: {"revisions_completed_min": min(x[k]["revisions_completed"] for x in cells), "submissions_min": min(x[k]["submissions"] for x in cells),
                        "session_usd_max": max(x[k]["spent_usd"] for x in cells), "stage_usd_4_sessions": round(2 * sum(x[k]["spent_usd"] for x in cells), 2),
                        "final_prompt_tokens_max": max(x[k]["final_prompt_tokens"] for x in cells)} for k in cells[0]}
    res["summary_worst_condition"] = summ
    return res


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "write"]
    r = main(args[0] if args else HERE / "q0_evidence/run4_execute_stopped")
    if "write" in sys.argv[1:]:
        (HERE / "p1b_model_budget.json").write_text(json.dumps(r, indent=1) + "\n")
    print(json.dumps({"measured": r["measured_chars"], "modelled": r["modelled_feedback_round_chars"]}, indent=1))
    for model, d in r["summary_worst_condition"].items():
        print(model)
        for k, cells in d.items():
            print("  ", k.ljust(24), " | ".join(f"{c}: rev {v['revisions_completed_min']} sub {v['submissions_min']} ${v['session_usd_max']:.2f} stage ${v['stage_usd_4_sessions']:.0f}" for c, v in cells.items()))
