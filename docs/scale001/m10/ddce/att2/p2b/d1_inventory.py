"""ATT2-P2b-D1: CPU-only inventory of intervention branches in the archived P2 development evidence, and the
deterministic pilot-panel selection (design study; nothing is executed).

For each eligible refusal, from the archive only:
  C0  continue the deployed policy unchanged. Terminal refusal: the deployed loop stopped (outcome known: no further
      progress). Nonterminal refusal: the deployed replan was executed and archived (episode outcome known).
  C1  an existing alternative plan: the nominal replan on the decision estimate (P_same 1b). Behaviorally identical to
      C0 when the deployed loop already executed that replan (nonterminal, equals_deployed_replan).
  C2  reobserve and replan under deployed constraints. With matched randomness, the first fresh look from the restored
      snapshot is P_look[0], so its plan is the C2 plan. Later looks and the overview are reported separately.
  C3  the predefined planner revision (the frozen P_relax delta on the blocking bound). Planned only, as a
      diagnostic; never executed. Executing it needs an isolated, separately authorized branch.
Availability is "a plan exists"; execution outcomes are unknown for C1-C3 and are what the pilot would measure.
Labels (privileged) are used only to describe the panel, never to select branches."""
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p2b_d0_analysis as P  # noqa: E402

S, ARMS = P.S, P.ARMS


def sel(plan):
    return bool(plan) and plan.get("action") == "SELECT"


def branches(t):
    rt = P.runtime_view(t)
    term = "terminal" in t["caller"]
    same = rt["p_same"]
    l0 = rt["p_look"][0]
    c1 = sel(same["replan"])
    c1_is_c0 = c1 and not term and same.get("equals_deployed_replan") is True
    c2 = bool(l0.get("valid")) and sel(l0.get("plan"))
    later = [x for x in rt["p_look"][1:] if x.get("valid")] + ([rt["p_view"]] if rt["p_view"].get("valid") else [])
    return {
        "terminal": term,
        "C0": "stopped (known failure to progress)" if term else "deployed replan executed (archived outcome)",
        "C1": "identical to C0" if c1_is_c0 else ("available" if c1 else "none"),
        "C2": ("available, same plan as C1" if c2 and c1 and l0["plan"].get("signature") == same["replan"].get("signature")
               else "available" if c2 else "none"),
        "C2_later_looks_select": any(sel(x.get("plan")) for x in later),
        "C3": "available (diagnostic plan only)" if P.relax_selects(rt) else "none",
    }


CELLS = [   # (name, predicate, k): fixed before selection; within a cell the first k keys in sorted order, distinct episodes
    ("P1 near-boundary, passive = active = REOBSERVE, C2 plan exists (nominal, terminal)",
     lambda t, b, a0, a3: b["terminal"] and a0 == a3 == "REOBSERVE_REPLAN" and b["C2"] != "none", 2),
    ("P2 near-boundary, passive REOBSERVE vs active REVISE, no C2 plan, nominal, terminal",
     lambda t, b, a0, a3: b["terminal"] and t["level"] == "nominal" and (a0, a3) == ("REOBSERVE_REPLAN", "REVISE_PLAN_BOUND") and b["C2"] == "none", 2),
    ("P3 near-boundary, passive REOBSERVE vs active REVISE, clean, terminal",
     lambda t, b, a0, a3: b["terminal"] and t["level"] == "clean" and (a0, a3) == ("REOBSERVE_REPLAN", "REVISE_PLAN_BOUND"), 2),
    ("P4 bound-too-tight: passive abstains, active REVISE, C3 only, terminal",
     lambda t, b, a0, a3: b["terminal"] and (a0, a3) == ("ABSTAIN", "REVISE_PLAN_BOUND") and b["C2"] == "none", 2),
    ("P5 existing alternative plan: nonterminal (C1 = C0), C2 plan differs from C1",
     lambda t, b, a0, a3: not b["terminal"] and b["C2"] == "available", 2),
    ("P5b existing alternative plan on a terminal refusal (C1 available, not executed by the deployed loop)",
     lambda t, b, a0, a3: b["terminal"] and b["C1"] == "available", 1),
    ("P6 relaxed probe found no plan and no branch is available (active DIAGNOSE), terminal",
     lambda t, b, a0, a3: b["terminal"] and b["C1"] == "none" and b["C2"] == "none" and b["C3"] == "none", 2),
    ("P7 nonterminal, continuing is available, active REVISE (C3 against C0)",
     lambda t, b, a0, a3: not b["terminal"] and a3 == "REVISE_PLAN_BOUND" and b["C2"] != "available", 1),
]


def run():
    el = sorted((t for t in P.load() if S.eligible(t)), key=lambda t: t["key"])
    recs = []
    for t in el:
        rt, tau = P.runtime_view(t), S.tau_of(t)
        b = branches(t)
        recs.append({"key": t["key"], "task": t["task"], "level": t["level"], "caller": t["caller"], "core_label": P.core(t),
                     "A0": ARMS.a0(rt, tau)["intervention"], "A3": ARMS.a3(rt, tau)["intervention"],
                     "passive_margin": P.feats(rt, tau)["margin"], "steps_left": ARMS.OFFICIAL_HORIZON - rt["e0"]["steps_spent"],
                     "moves_left": rt["e0"]["moves_left"], **b})
    by_key = {t["key"]: t for t in el}
    panel, used_eps = [], set()
    for name, pred, k in CELLS:
        got = []
        for r in recs:
            t = by_key[r["key"]]
            ep = t["key"]
            if len(got) < k and ep not in used_eps and r["key"] not in {p["key"] for p in panel} and pred(t, r, r["A0"], r["A3"]):
                got.append(r)
                used_eps.add(ep)
        if got:
            levels = {g["level"] for g in got}
            if len(got) > 1 and len(levels) == 1:       # prefer both levels when the cell has them: swap the second
                other = next((r for r in recs if r["key"] not in used_eps and r["level"] not in levels and pred(by_key[r["key"]], r, r["A0"], r["A3"])), None)
                if other:
                    used_eps.discard(got[1]["key"])
                    got[1] = other
                    used_eps.add(other["key"])
        panel += [{"cell": name, **g} for g in got]
    term = [r for r in recs if r["terminal"]]
    a0_reob = [r for r in recs if r["A0"] == "REOBSERVE_REPLAN"]
    out = {
        "schema": "att2.p2b.d1.inventory.v1", "exploratory": True, "n_eligible": len(recs),
        "terminal": len(term), "nonterminal": len(recs) - len(term),
        "availability": {
            "terminal": dict(Counter((r["C1"], r["C2"], r["C3"]) and f"C1 {r['C1']} | C2 {r['C2']} | C3 {r['C3']}" for r in term)),
            "nonterminal": dict(Counter(f"C1 {r['C1']} | C2 {r['C2']} | C3 {r['C3']}" for r in recs if not r["terminal"])),
        },
        "terminal_no_branch_available": sum(r["C1"] == "none" and r["C2"] == "none" and r["C3"] == "none" for r in term),
        "terminal_any_branch_by_level": {lv: f"{sum(r['C1'] != 'none' or r['C2'] != 'none' or r['C3'] != 'none' for r in term if r['level'] == lv)} of {sum(r['level'] == lv for r in term)}" for lv in ("clean", "nominal")},
        "a0_reobserve_with_c2_plan": {f"{lv}, {'terminal' if tm else 'nonterminal'}": f"{sum(r['C2'] != 'none' for r in a0_reob if r['level'] == lv and r['terminal'] == tm)} of {sum(1 for r in a0_reob if r['level'] == lv and r['terminal'] == tm)}"
                                      for lv in ("clean", "nominal") for tm in (True, False)},
        "terminal_c2_only_in_later_looks": sum(r["C2"] == "none" and r["C2_later_looks_select"] for r in term),
        "refusals": recs, "panel": panel,
    }
    return out


if __name__ == "__main__":
    res = run()
    (HERE / "d1_inventory.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k not in ("refusals", "panel")}, indent=1))
    for p in res["panel"]:
        print(p["cell"][:3], p["key"], p["level"], p["core_label"], p["A0"][:8], p["A3"][:8], "C1", p["C1"], "| C2", p["C2"], "| C3", p["C3"][:9], "| steps left", p["steps_left"])
