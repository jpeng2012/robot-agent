#!/usr/bin/env python3
"""ATT3-P1b agent-session API budget feasibility (CPU; no model call; prints JSON).

  python3 p1b_api_budget.py            the expected and conservative session trajectories under each configuration

Question (the user's pre-freeze item 3): does a session cap permit an initial investigation, a first submission,
receipt of its execution feedback, at least one meaningful revision (a second submission after that feedback), and
the final artifact selection (host-side, no API cost, needs at least one executed submission)?

Inputs, all measured or frozen:
  prices       acquisition_budget_v2.PRICES_V2 for the session model (p1b_prices: Claude Sonnet 5.6, input 2, 1-hour cache
               write 4, cache read 0.1, output 10 USD per million tokens; verified on the provider's price page 2026-12-21)
  guard        the frozen cold bound: prompt estimate at 2.5 characters per token, every prompt token at the 1-hour
               write rate, plus the full max_tokens output; a request is sent only if spent + bound <= cap; a
               submission is accepted only if the request that carries its feedback can still be paid afterwards
               (post_score_plan, the M9-R1-A lesson)
  sizes        measured from the archives with p1b_session / p1b_evidence: system prompt and tools, the 15 development
               bundles per condition, the read-only sources, one round's feedback for one artifact on 15 cases
               (an archived B1 arm stands in for the artifact)
Assumptions (stated, not measured; varied between the scenarios):
  real characters per token of JSON-heavy text (3.0 expected, 2.6 conservative), output tokens per turn including
  adaptive thinking at effort high (2,500 / 6,000; a submission turn 8,000 / 16,000), earlier thinking kept in the
  context (preserved thinking; billed as input), turns and reads per phase, and whether the 1-hour cache
  survives a GPU round (expected: yes, the round takes about 40 min; conservative: the whole context is written
  again after each round).

Remediation (R-04, F3; the model follows the actual orchestration of p1b_pilot.develop_rounds and p1b_session):
  - the feedback text is JSON inside the request JSON: its characters are counted with the measured escape factor
    (len(json.dumps(text)) / len(text)) in the request size and the guard's estimate;
  - the submission's reservation is the session's: the request after the submission turn plus a worst-case page
    (tool_result_chars characters that all escape, i.e. twice as many) and the status line;
  - the first feedback page arrives with the submission's tool result; further pages are `feedback` tool turns;
  - the final (4th) round has no revision: its feedback is delivered but never read (develop closes after it);
  - sensitivity: feedback 1.0x, 1.5x and 2x the measured size, and a scheduling delay that outlives the 1-hour
    cache (the whole context is written again after every round)."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
for p in (ROOT, HERE, HERE.parent / "p1a"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import acquisition_budget_v2 as BV  # noqa: E402
import p1b_prices as PR  # noqa: E402

MODEL = PR.MODEL                                                        # the session model (p1b_prices: Claude Sonnet 5.6)
PRICE = BV.PRICES_V2[MODEL]
GUARD_CPT = BV.CHARS_PER_TOKEN                                          # 2.5: the frozen guard's estimate
VIEW_CHARS = 4000                                                       # a decision view (3 objects, candidates); estimate
PLAN_CHECK_CHARS = 2500                                                 # one plan_check result (sandbox + plan + checks)
TOOL_RESULT_CHARS = 20000                                               # the session's page size
SCENARIOS = {
    "expected": {"cpt": 3.0, "out_turn": 2500, "out_submit": 8000, "inv_turns": 14, "inv_sources": 3, "inv_checks": 8,
                 "rev_turns": 7, "rev_checks": 5, "feedback_read": 1.0, "cache_survives_round": True},
    "conservative": {"cpt": 2.6, "out_turn": 6000, "out_submit": 16000, "inv_turns": 24, "inv_sources": 6, "inv_checks": 20,
                     "rev_turns": 12, "rev_checks": 10, "feedback_read": 1.0, "cache_survives_round": False},
}
CONFIGS = {"frozen: $8, max_tokens 32000": (8.0, 32000, None), "$10, max_tokens 32000": (10.0, 32000, None),
           "$8, max_tokens 16000": (8.0, 16000, None), "$10, max_tokens 16000": (10.0, 16000, None),
           "$8, max_tokens 32000, server-side context editing": (8.0, 32000, (100000, 40000)),
           "$10, max_tokens 32000, server-side context editing": (10.0, 32000, (100000, 40000)),
           "$10, max_tokens 16000, server-side context editing": (10.0, 16000, (100000, 40000)),
           "$8, max_tokens 32000, phase allowances": (8.0, 32000, None, (0.40, 0.25)),
           "$10, max_tokens 32000, phase allowances": (10.0, 32000, None, (0.40, 0.25)),
           "$10, max_tokens 32000, phase allowances, server-side context editing": (10.0, 32000, (100000, 40000), (0.40, 0.25)),
           "$10, max_tokens 16000, phase allowances, server-side context editing": (10.0, 16000, (100000, 40000), (0.40, 0.25)),
           "$12, max_tokens 32000, phase allowances, server-side context editing": (12.0, 32000, (100000, 40000), (0.40, 0.25)),
           "D18 approved: $17, max_tokens 32000, frozen transport": (17.0, 32000, None)}
MIN_CAP_SEARCH = (6.0, 60.0, 0.5)                                       # USD: the smallest cap (on this grid) reaching a goal
# phase allowances (proposed host rule, p1b_session): (first, revision) fractions of the cap. Once the investigation has
# spent `first` x cap without a submission, or a revision has spent `revision` x cap since the last feedback, every
# tool except submit and finish returns "allowance spent: submit or finish" (an appended tool result; no history edit).
# server-side context editing (beta context-management-2025-06-27: clear_tool_uses_20250919 and clear_thinking_20251015):
# when the prompt passes the trigger (tokens), the provider clears old tool results and thinking down to the target;
# the cleared prefix is written to the cache again; the guard's prompt bound follows the provider's reported input
# tokens of the previous request plus the new characters (the request JSON still carries the cleared content).


def sizes():
    """Measured characters (B and C) from the archives and the session's own texts."""
    import p1b_evidence as EV
    import p1b_gap_analysis as GA
    import p1b_panels as PN
    import p1b_session as SE
    dev = {e["key"]: e["case"] for e in PN.load()["panels"]["development"]}
    rows = GA.rows()
    out = {}
    for cond in EV.CONDITIONS:
        ev = [len(json.dumps(EV.bundle(rows[k], c, cond))) + VIEW_CHARS for k, c in dev.items()]
        fb = 0
        for k, c in dev.items():
            runs = rows[k]["branches"]["refusal"]["runs"]
            rr = {"C0": {int(x): v for x, v in runs["C0"].items()}, "G_x": {int(x): v for x, v in runs["B1"].items()}}
            fb += len(json.dumps(EV.feedback(c, "G_x", rr, cond)))
        txt = json.dumps({c: EV.feedback(c, "G_x", {"C0": {int(x): v for x, v in rows[k]["branches"]["refusal"]["runs"]["C0"].items()},
                                                    "G_x": {int(x): v for x, v in rows[k]["branches"]["refusal"]["runs"]["B1"].items()}}, cond)
                          for k, c in dev.items()}, default=str)
        out[cond] = {"system": len(SE.session_header("s1") + SE.task_text(cond, sorted(dev.values()), SE.CFG)), "tools": len(json.dumps(SE.TOOLS)),
                     "evidence_total": sum(ev), "feedback_round": fb, "escape_factor": round(len(json.dumps(txt)) / len(txt), 4),
                     "source_mean": sum(len((ROOT / p).read_text()) for p in SE.READABLE) / len(SE.READABLE)}
    return out


def simulate(sz, sc, cap, max_tokens, editing=None, allowance=None, rounds=4, fb_mult=1.0, cache_survives=None):
    """One session, turn by turn. Returns the milestones reached, the spend at each, and how the session ends."""
    cpt = sc["cpt"]
    esc = sz.get("escape_factor", 1.0)
    survives = sc["cache_survives_round"] if cache_survives is None else cache_survives
    ctx_chars = sz["system"] + sz["tools"] + 200                       # what the request carries, as characters
    ctx_real = ctx_chars / cpt                                          # real prompt tokens (adds thinking, which has no characters)
    cached, spent, log = 0.0, 0.0, []
    state = {"end": None}

    def turn(results_chars, out_tokens, label):
        nonlocal ctx_chars, ctx_real, cached, spent
        if editing and ctx_real > editing[0]:                           # the provider clears down to the target; cache rewritten
            ctx_chars, ctx_real, cached = ctx_chars * editing[1] / ctx_real, editing[1], 0.0
        est = ctx_real / sc["cpt"] * sc["cpt"] if editing else max(ctx_chars / GUARD_CPT, ctx_real)
        est = max(est, ctx_real * sc["cpt"] / GUARD_CPT) if editing else est   # with editing: provider tokens rescaled to the guard's 2.5 ratio
        bound = BV.request_bound_usd(MODEL, est, max_tokens)
        if spent + bound > cap + 1e-12:
            state["end"] = f"cost guard before '{label}': {spent:.2f} + bound {bound:.2f} > {cap:.2f}"
            return False
        cost = (cached * PRICE["cache_read"] + (ctx_real - cached) * PRICE["cache_write_1h"] + out_tokens * PRICE["output"]) / 1e6
        spent += cost
        cached = ctx_real
        ctx_real += out_tokens + results_chars / cpt                    # the reply (with its thinking) and the tool results stay
        ctx_chars += out_tokens * cpt * 0.5 + results_chars             # thinking is omitted in the request JSON: half the reply has characters
        log.append({"turn": len(log) + 1, "label": label, "prompt_tokens": round(est), "bound_usd": round(bound, 3), "cost_usd": round(cost, 3), "spent_usd": round(spent, 3)})
        return True

    def phase(n_turns, results_chars, label, limit=None):
        start = spent
        for k in range(n_turns):
            if limit is not None and spent - start >= limit * cap:
                return True                                             # allowance spent: the host asks for the submission
            if not turn(results_chars / n_turns, sc["out_turn"], f"{label} {k + 1}/{n_turns}"):
                return False
        return True

    def submit(r):
        if not turn(0, sc["out_submit"], f"submission {r}"):
            return False
        base = ctx_real * sc["cpt"] / GUARD_CPT if editing else max(ctx_chars / GUARD_CPT, ctx_real)
        est_after = base + (2 * TOOL_RESULT_CHARS + 300) / GUARD_CPT   # p1b_session.feedback_request: a page that all escapes
        need = BV.request_bound_usd(MODEL, est_after, max_tokens)
        if spent + need > cap + 1e-12:
            state["end"] = f"submission {r} refused: the feedback request could not be paid ({spent:.2f} + {need:.2f} > {cap:.2f})"
            return False
        return True

    miles = {}
    inv = sz["evidence_total"] + sc["inv_sources"] * min(sz["source_mean"], 60000) + sc["inv_checks"] * PLAN_CHECK_CHARS
    ok = phase(sc["inv_turns"], inv, "investigation", allowance[0] if allowance else None)
    if ok:
        miles["investigation"] = round(spent, 2)
    for r in range(1, rounds + 1 if ok else 1):
        if not submit(r):
            break
        miles[f"submission_{r}"] = round(spent, 2)
        if r == rounds:                                                 # develop closes: the last feedback is never read
            miles[f"feedback_{r}_unread"] = round(spent, 2)
            break
        if not survives:
            cached = 0.0                                                # the GPU round outlives the cache: written again
        fb = sz["feedback_round"] * fb_mult * sc["feedback_read"]
        pages = max(1, -(-int(fb) // TOOL_RESULT_CHARS))                # page 1 with the submission's result, then tool turns
        if not phase(pages, fb * esc, f"feedback {r} (pages)"):
            break
        miles[f"feedback_{r}_processed"] = round(spent, 2)
        if not phase(sc["rev_turns"], sc["rev_checks"] * PLAN_CHECK_CHARS, f"revision {r + 1}", allowance[1] if allowance else None):
            break
        miles[f"revision_{r + 1}_work"] = round(spent, 2)
    if state["end"] is None:
        turn(0, sc["out_turn"], "finish")
        state["end"] = "all rounds used; finished"
    subs = sum(1 for k in miles if k.startswith("submission_"))
    fbs = sum(1 for k in miles if k.startswith("feedback_") and k.endswith("_processed"))
    return {"milestones": miles, "end": state["end"], "spent_usd": round(spent, 2), "turns": len(log),
            "submissions": subs, "feedback_processed": fbs,
            "meaningful_revision": subs >= 2 and fbs >= 1, "selection_possible": subs >= 1,
            "final_prompt_tokens": round(max(ctx_chars / GUARD_CPT, ctx_real)), "turn_log_tail": log[-3:]}


def min_cap(sz, sc, mt, ed, al, goal):
    """{"first": the smallest cap on the MIN_CAP_SEARCH grid at which `goal` holds, "from": the smallest cap from which
    it holds at EVERY larger grid cap} ("revision": a second submission after a processed feedback; "all_rounds": four
    submissions and four processed feedbacks). Both are reported because the outcome is not monotonic in the cap when
    phase allowances scale with it (a larger cap funds a longer investigation). None: not within the grid.
    ("all_rounds": four submissions and the three feedbacks that precede a revision; the 4th is never read.)"""
    lo, hi, step = MIN_CAP_SEARCH
    caps = [lo + k * step for k in range(int(round((hi - lo) / step)) + 1)]
    ok = []
    for c in caps:
        r = simulate(sz, sc, c, mt, ed, al)
        ok.append(r["meaningful_revision"] if goal == "revision" else r["submissions"] == 4 and r["feedback_processed"] == 3)
    first = next((c for c, o in zip(caps, ok) if o), None)
    frm = next((caps[k] for k in range(len(caps)) if all(ok[k:])), None)
    return {"first": first, "from": frm}


def main():
    sz = sizes()
    res = {"schema": "att3.p1b.api_budget.v1", "prices_usd_per_mtok": PRICE, "guard_chars_per_token": GUARD_CPT, "sizes_chars": sz,
           "scenarios": SCENARIOS, "results": {}, "minimum_caps_usd": {}}
    for cname, cfg in CONFIGS.items():
        cap, mt, ed = cfg[:3]
        al = cfg[3] if len(cfg) > 3 else None
        for cond in sz:
            for sname, sc in SCENARIOS.items():
                res["results"].setdefault(cname, {}).setdefault(cond, {})[sname] = simulate(sz[cond], sc, cap, mt, ed, al)
                key = cname.split(", ", 1)[1]                           # the configuration without its cap
                if not cname.startswith("D18"):                         # D18 = the frozen-transport row at $17
                    res["minimum_caps_usd"].setdefault(key, {}).setdefault(cond, {})[sname] = {g: min_cap(sz[cond], sc, mt, ed, al, g) for g in ("revision", "all_rounds")}
    res["d18_sensitivity"] = sensitivity(sz)
    return res


def sensitivity(sz, cap=17.0, max_tokens=32000):
    """D18 ($17, frozen transport): each scenario at 1.0x, 1.5x and 2x feedback, with and without a scheduling delay
    that outlives the cache; and the stage total over four sessions against $68."""
    out = {}
    for cond in sz:
        for sname, sc in SCENARIOS.items():
            for m in (1.0, 1.5, 2.0):
                for surv in (True, False):
                    r = simulate(sz[cond], sc, cap, max_tokens, fb_mult=m, cache_survives=surv)
                    out.setdefault(cond, {}).setdefault(sname, {})[f"feedback x{m}, cache {'survives' if surv else 'expires'}"] = {
                        k: r[k] for k in ("submissions", "feedback_processed", "meaningful_revision", "spent_usd", "turns", "end")}
    worst = {s: max(v["spent_usd"] for c in out for v in out[c][s].values()) for s in SCENARIOS}
    out["stage_usd_4_sessions_worst_cell"] = {s: round(4 * w, 2) for s, w in worst.items()}
    return out


if __name__ == "__main__":
    r = main()
    if sys.argv[1:] == ["write"]:
        (HERE / "p1b_api_budget.json").write_text(json.dumps(r, indent=1) + "\n")
    print(json.dumps({c: {k: {s: {x: v[x] for x in ("submissions", "feedback_processed", "meaningful_revision", "spent_usd", "end")} for s, v in d.items()}
                          for k, d in cc.items()} for c, cc in r["results"].items()}, indent=1))
    print(json.dumps(r["minimum_caps_usd"], indent=1))
