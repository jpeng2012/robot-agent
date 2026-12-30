#!/usr/bin/env python3
"""AG013: tables of D2-N (frozen notes) beside AG012-B (primary direct baseline), AG012 and the frozen provider (no model call).

  uv run python ag013_study.py replay     zero API: exact replays of the evaluation and practice episodes, then progress files
  uv run python ag013_study.py            writes docs/agent_ag013/results.json and prints the tables

A subsequent analysis of frozen records: one memory-development run, ten reused configurations, one trial each."""
import json
import sys
from pathlib import Path

import ag012_progress as P
import ag012_study as S
import ag012b_study as SB

ROOT = Path(__file__).resolve().parent
RUNS = {"AG012": ("traces/ag012/pilot/rows.jsonl", "traces/ag012/replay/states.jsonl"), "AG012B": ("traces/ag012b/pilot/rows.jsonl", "traces/ag012b/replay/states.jsonl"),
        "AG013": ("traces/ag013/evaluation/rows.jsonl", "traces/ag013/replay/states.jsonl")}
PRACTICE = ("traces/ag013/practice/rows.jsonl", "traces/ag013/replay_practice/states.jsonl")
PRICE = {"input": 4.0, "output": 20.0, "cache_read": 0.20, "cache_write": 5.0}                 # coding_agent.PRICES["claude-opus-5-5"], $ per million tokens
BOUND_PER_CHAR = 4.0 / 2.5 / 1e6                                                               # the guard's pre-call bound: 2.5 characters per token at the uncached input price
CAP = 0.60


def replay():
    import ag012_direct as D
    import ag012_replay as R
    R.main("traces/ag013/evaluation", "replay")
    D.PILOT_RANGE = D.DEV_RANGE                                                                # the practice scenes are development seeds
    R.main("traces/ag013/practice", "replay_practice")


def states(path):
    return {(r["size"], r["seed"]): r for r in map(json.loads, (ROOT / path).read_text().splitlines()) if r.get("reproduced")}


def discovery(rec):
    """Requests before the first physical effect and before the first completed pick that held (same definitions as ag012_progress)."""
    acts, prev, first_move, mv_all = rec["after"], rec["start"], None, []
    for i, a in enumerate(acts):
        mv = [k for k in a["state"]["blocks"] if P.moved(prev["blocks"][k], a["state"]["blocks"][k])]
        mv_all.append(mv)
        if mv and first_move is None:
            first_move = i + 1
        prev = a["state"]
    first_held = None
    for i, a in enumerate(acts):
        if a["status"] == "completed" and a["action"]["skill"].startswith("pick"):
            blk, held = a["action"]["objects"][1], False
            for j in range(i, len(acts)):
                if j > i and acts[j]["status"] == "completed" and acts[j]["action"]["skill"].startswith("pick"):
                    break
                if blk in mv_all[j]:
                    held = True
                    break
            if held:
                first_held = i + 1
                break
    return {"request_of_first_block_moved": first_move, "request_of_first_pick_that_held": first_held}


def effect(rows, st):
    eps = []
    for r in rows:
        k = (r["size"], r["seed"])
        if r.get("executed") and k in st:
            eps.append({**P.episode(st[k]), **discovery(st[k]), "success": r["success"]})
    return eps


def totals(eps, size=None):
    e = [x for x in eps if size in (None, x["size"])]
    keys = ("requests", "invalid", "failed", "completed", "completed_block_moved", "picks_completed", "picks_held", "places_completed", "places_moved_block", "productive", "regressive", "repeats_of_ineffective")
    t = {k: sum(x[k] for x in e) for k in keys}
    share = lambda a, b: round(t[a] / t[b], 3) if t[b] else None  # noqa: E731
    med = lambda k: sorted(x[k] if x[k] is not None else 10 ** 6 for x in e)[len(e) // 2] if e else None  # noqa: E731
    return {**t, "picks_held_share": share("picks_held", "picks_completed"), "places_moved_share": share("places_moved_block", "places_completed"), "completed_with_effect_share": share("completed_block_moved", "completed"),
            "repeats_share_of_requests": share("repeats_of_ineffective", "requests"), "episodes": len(e), "episodes_with_a_held_pick": sum(1 for x in e if x["request_of_first_pick_that_held"]),
            "median_request_of_first_pick_that_held": med("request_of_first_pick_that_held"), "median_request_of_first_net_gain": med("request_of_first_net_gain"),
            "episodes_with_a_net_gain": sum(1 for x in e if x["request_of_first_net_gain"]), "episodes_that_unloaded_first": sum(1 for x in e if x["stored_min"] < x["stored_start"])}


def calls(run_dir, r):
    t = [json.loads(x) for x in (ROOT / run_dir / f"transcript_{r['size']}_{r['seed']}.jsonl").read_text().splitlines()]
    return [x for x in t if x.get("kind") == "assistant"]


def guard(rows, notes_block_chars, base):
    """What the notes did to the cost guard, per executed evaluation episode, from logged prompt sizes and per-call usage.
    Notes tokens: first-call cached tokens minus the same configuration's first call in AG012-B (same briefing without notes)."""
    out = []
    for r in rows:
        if not r.get("executed"):
            continue
        cs, chars = calls("traces/ag013/evaluation", r), r["prompt_chars"]
        b0 = calls("traces/ag012b/pilot", base[(r["size"], r["seed"])])[0]["usage"]
        first = cs[0]["usage"]
        tok = (first["cache_creation_input_tokens"] + first["cache_read_input_tokens"]) - (b0["cache_creation_input_tokens"] + b0["cache_read_input_tokens"])
        notes_cost = [(first["cache_creation_input_tokens"] and tok * PRICE["cache_write"] / 1e6) or tok * PRICE["cache_read"] / 1e6] + [tok * PRICE["cache_read"] / 1e6] * (len(cs) - 1)
        cum, lhs = 0.0, []
        for i, c in enumerate(cs):                                                             # the guard's left side before each call that was made
            lhs.append(cum + 0.16 + chars[i] * BOUND_PER_CHAR)
            cum += c["cost_usd"]
        step = (lhs[-1] - lhs[-4]) / 3 if len(lhs) >= 4 else None                              # how fast the left side rose over the last three replies
        contrib = notes_block_chars * BOUND_PER_CHAR + sum(notes_cost)
        out.append({"size": r["size"], "seed": r["seed"], "end": SB.end_of(r), "replies": r["turns"], "notes_tokens_measured": tok, "notes_actual_cost_usd": round(sum(notes_cost), 5), "notes_in_bound_usd": round(notes_block_chars * BOUND_PER_CHAR, 5),
                    "notes_share_of_guard_at_last_call_usd": round(contrib, 5), "guard_left_side_at_last_call_usd": round(lhs[-1], 4), "left_side_rise_per_reply_usd": round(step, 4) if step else None,
                    "replies_displaced_estimate": round(contrib / step, 2) if step and r["end"] == "cost cap" else None, "first_prompt_chars": chars[0], "last_prompt_chars": chars[-1]})
    return out


def main():
    rows = {n: S.rows(ROOT / p) for n, (p, _) in RUNS.items()}
    st = {n: states(s) for n, (_, s) in RUNS.items()}
    eff = {n: effect(rows[n], st[n]) for n in RUNS}
    prac, pst = S.rows(ROOT / PRACTICE[0]), states(PRACTICE[1])
    peff = effect(prac, pst)
    prom, inc = S.old("promoted"), S.old("incumbent")
    on = lambda rs: {(r["size"], r["seed"]): r for r in rs if r["seed"] in S.SEEDS and r["size"] in S.SIZES}  # noqa: E731
    pm = on(prom)
    by = {n: {(r["size"], r["seed"]): r for r in rows[n]} for n in RUNS}
    ek = {n: {(e["size"], e["seed"]): e for e in eff[n]} for n in RUNS}
    out = lambda r: "not executed" if not r.get("executed") else "success" if r["success"] else "failure"  # noqa: E731
    paired, trans = [], {"AG012B -> AG013": {}, "AG012 -> AG013": {}}
    for size, seed in [(r["size"], r["seed"]) for r in rows["AG012"]]:
        k = (size, seed)
        row = {"size": size, "seed": seed, "provider": bool(pm[k]["success"])}
        for n in RUNS:
            r, e = by[n][k], ek[n].get(k, {})
            row[n] = {"outcome": out(r), "end": SB.end_of(r), "replies": r.get("turns"), "requests": r.get("decisions"), "steps": r.get("simulator_steps"), "cost_usd": r.get("estimated_cost_usd"), "wall_s": r.get("wall_s"), "stored_end": r.get("blocks_in_shelf"),
                      **{q: e.get(q) for q in ("stored_start", "stored_max", "stored_min", "picks_completed", "picks_held", "places_completed", "places_moved_block", "repeats_of_ineffective", "request_of_first_block_moved", "request_of_first_pick_that_held", "request_of_first_net_gain")}}
        for a in ("AG012B", "AG012"):
            t = f"{out(by[a][k])} -> {out(by['AG013'][k])}"
            trans[f"{a} -> AG013"][t] = trans[f"{a} -> AG013"].get(t, 0) + 1
        paired.append(row)
    sel = lambda rs, k: [r for r in rs if k == "all" or r["size"] == int(k)]  # noqa: E731
    res = {"label": "exploratory AMP-inspired comparison; ONE memory-development run; ten reused configurations, one trial each; not AMP1 or AMP1+; no causal separation of descriptive and executable knowledge under equal development budgets",
           "summary": {n: {k: S.d1_summary(sel(rows[n], k)) for k in ("3", "7", "all")} for n in RUNS}, "latency": {n: {k: SB.lat(sel(rows[n], k)) for k in ("3", "7", "all")} for n in RUNS},
           "provider_same_configurations": {k: S.p_summary([r for r in pm.values() if k == "all" or r["size"] == int(k)]) for k in ("3", "7", "all")},
           "transitions": trans, "paired": paired, "physical_effect": {n: {k: totals(eff[n], None if k == "all" else int(k)) for k in ("3", "7", "all")} for n in RUNS}}
    ex = [r for r in rows["AG013"] if r.get("executed")]
    res["limits_reached_AG013"] = {"at_reply_limit": sum(1 for r in ex if r["end"] == "turn limit"), "at_decision_limit": sum(1 for r in ex if r["end"] == "decision limit"), "at_cost_cap": sum(1 for r in ex if r["end"] == "cost cap"),
                                   "at_conversation_deadline": sum(1 for r in ex if r["end"] == "conversation deadline"), "not_executed": len(rows["AG013"]) - len(ex), "max_replies": max((r["turns"] for r in ex), default=None),
                                   "share_of_decision_allowance_used_mean": round(sum(r["decisions"] / r["decision_limit"] for r in ex) / len(ex), 3) if ex else None}
    # practice and memory
    pe = {(e["size"], e["seed"]): e for e in peff}
    res["practice"] = [{"scene": r.get("scene"), "size": r["size"], "seed": r["seed"], "executed": r.get("executed"), "success": r.get("success"), "end": SB.end_of(r) if r.get("executed") else r.get("not_executed_because"), "replies": r.get("turns"), "requests": r.get("decisions"),
                        "steps": r.get("simulator_steps"), "episode_cost_usd": r.get("estimated_cost_usd"), "notes_in_chars": r.get("notes_in_chars"), "consolidation": {k: (r.get("consolidation") or {}).get(k) for k in ("end", "saved", "replies", "refused", "estimated_cost_usd", "notes_chars", "notes_sha256", "usage")},
                        **{q: pe.get((r["size"], r["seed"]), {}).get(q) for q in ("stored_start", "stored_max", "stored_min", "stored_final", "picks_completed", "picks_held", "places_completed", "places_moved_block", "repeats_of_ineffective", "request_of_first_pick_that_held", "request_of_first_net_gain")}} for r in prac]
    freeze = json.loads((ROOT / "traces/ag013/notes_freeze.json").read_text()) if (ROOT / "traces/ag013/notes_freeze.json").exists() else None
    res["notes_freeze"] = freeze
    if freeze and ex:
        import ag013_memory as M
        notes = (ROOT / "traces/ag013/notes_frozen.txt").read_text()
        block = len(M.EVALUATION_BLOCK.format(notes=notes))
        g = guard(rows["AG013"], block, by["AG012B"])
        capped = [x for x in g if x["replies_displaced_estimate"] is not None]
        res["notes_and_the_guard"] = {"notes_chars": len(notes), "block_chars_added_to_every_prompt": block, "added_to_every_pre_call_bound_usd": round(block * BOUND_PER_CHAR, 5), "notes_tokens_measured_mean": S.mean([x["notes_tokens_measured"] for x in g]),
                                      "notes_actual_cost_total_usd": round(sum(x["notes_actual_cost_usd"] for x in g), 4), "notes_actual_cost_share_of_evaluation": round(sum(x["notes_actual_cost_usd"] for x in g) / sum(r["estimated_cost_usd"] for r in ex), 4),
                                      "cost_capped_episodes": len(capped), "replies_displaced_estimate_mean": S.mean([x["replies_displaced_estimate"] for x in capped]), "episodes": g,
                                      "method": "left side of the guard before each made call = booked cost so far + 0.16 + prompt characters x 1.6e-6; the notes' part of it at the last call (bound share plus their booked cache cost) divided by the measured rise per reply over the last three replies"}
    # economics
    up = round(sum((r.get("estimated_cost_usd") or 0) + ((r.get("consolidation") or {}).get("estimated_cost_usd") or 0) for r in prac), 4)
    p_prom = sum(r["success"] for r in prom if r["size"] in S.SIZES) / 200
    eco = {"D2N_upfront_usd": {"practice_episodes": round(sum(r.get("estimated_cost_usd") or 0 for r in prac), 4), "consolidations": round(sum((r.get("consolidation") or {}).get("estimated_cost_usd") or 0 for r in prac), 4), "total": up},
           "provider_lineage_usd": S.COST, "provider_success_full_reserve": round(p_prom, 3)}
    for n in RUNS:
        d = res["summary"][n]["all"]
        if d["executed"]:
            p = d["completed"] / d["executed"]
            eco[n] = {"recurring_cost_per_attempted_usd": d["cost_per_attempted_usd"], "success_rate": round(p, 3), "recurring_cost_per_success_usd": d["cost_per_success_usd"],
                      "provider_break_even_complete_lineage_attempted_tasks": S.break_even(S.COST["complete_lineage"] - (up if n == "AG013" else 0.0), d["cost_per_attempted_usd"], p, p_prom) if n != "AG013" else None}
    if "AG013" in eco and "AG012B" in eco:
        a, b = eco["AG013"], eco["AG012B"]
        if a["success_rate"] and b["success_rate"]:
            gain = b["recurring_cost_per_attempted_usd"] / b["success_rate"] - a["recurring_cost_per_attempted_usd"] / a["success_rate"]      # $ per success saved by the notes
            eco["D2N_against_AG012B"] = {"cost_per_success_saved_usd": round(gain, 4), "successes_to_repay_upfront": round(up / gain, 1) if gain > 0 else None,
                                         "attempted_tasks_to_repay_upfront": round(up / (gain * a["success_rate"]), 1) if gain > 0 else None}
            # provider (A = lineage, c = 0) against D2-N (upfront `up`, recurring c): (A)/(N p_P) <= (up + N c)/(N p)  ->  N >= (A p / p_P - up) / c
            c, p = a["recurring_cost_per_attempted_usd"], a["success_rate"]
            eco["provider_against_D2N"] = {"complete_lineage_attempted_tasks": max(0.0, round((S.COST["complete_lineage"] * p / p_prom - up) / c, 1)), "original_acquisition_incumbent_attempted_tasks": max(0.0, round((S.COST["original_acquisition"] * p / (sum(r["success"] for r in inc if r["size"] in S.SIZES) / 200) - up) / c, 1)),
                                           "note": "attempted tasks after which the provider's API cost per success is below D2-N's with its upfront cost included; point estimate from ten single trials"}
    res["economics"] = eco
    led = json.loads((ROOT / "traces/campaign/ledger.json").read_text())
    mine = [e for e in led["entries"] if e["what"].startswith("AG013 ")]
    res["ledger"] = {"campaign_total_usd": led["total_estimated_usd"], "AG013_usd": round(sum(e["estimated_cost_usd"] for e in mine), 4), "AG013_practice_usd": round(sum(e["estimated_cost_usd"] for e in mine if "practice" in e["what"]), 4),
                     "AG013_evaluation_usd": round(sum(e["estimated_cost_usd"] for e in mine if "frozen notes" in e["what"]), 4), "entries": len(mine)}
    (ROOT / "docs/agent_ag013/results.json").write_text(json.dumps(res, indent=1) + "\n")
    (ROOT / "docs/agent_ag013/progress.json").write_text(json.dumps({"definitions": P.__doc__, "evaluation": eff["AG013"], "practice": peff}, indent=1) + "\n")
    for n in RUNS:
        for k in ("3", "7", "all"):
            d = res["summary"][n][k]
            print(n, k, {q: d[q] for q in ("executed", "completed", "ends", "cost_usd", "cost_per_attempted_usd", "cost_per_success_usd", "turns_mean", "decisions_mean", "simulator_steps_mean", "model_s_mean", "physical_s_mean", "wall_s_mean", "tokens")})
            print("   effect", res["physical_effect"][n][k])
        print("   latency", res["latency"][n]["all"])
    print(res["transitions"], res["limits_reached_AG013"])
    for p in paired:
        print(p["size"], p["seed"], "P", p["provider"], *[f"| {n} " + str({q: p[n].get(q) for q in ("outcome", "end", "replies", "requests", "cost_usd", "stored_start", "stored_min", "stored_max", "stored_end", "picks_held", "picks_completed", "request_of_first_pick_that_held", "request_of_first_net_gain")}) for n in RUNS])
    for p in res["practice"]:
        print("practice", p)
    print(json.dumps(res.get("notes_and_the_guard"), indent=1))
    print(json.dumps(eco, indent=1))
    print(res["ledger"])


if __name__ == "__main__":
    replay() if sys.argv[1:] == ["replay"] else main()
