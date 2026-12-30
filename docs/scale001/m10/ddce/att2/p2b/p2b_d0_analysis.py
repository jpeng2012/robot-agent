"""ATT2-P2b-D0: CPU-only retrospective mechanism analysis of the archived P2 development evidence (turn 162).

EXPLORATORY, POST-HOC. Nothing here rescores or modifies the frozen P2 qualification (d33276b: NOT PASSED).
Reads only the archived rows in p2/development/evidence/ and imports the frozen P2 modules unchanged.

Policies B0-B3 are deterministic rules written after the development results were seen. Each reads only the
runtime view an arm may read (att2p2_probe.runtime_view); the reference is used only for scoring. No threshold is
introduced: the only constants are the frozen tau(level) and the frozen P_relax deltas (p2_definitions.json).

  B0  A0 unchanged (passive: clearance-blocked and single-move clearance shortfall <= tau -> REOBSERVE_REPLAN).
  B1  Passive first: B0; if B0 abstains, the archived P_relax result (relaxed replan selects -> REVISE_PLAN_BOUND
      naming the relaxed bounds and deltas; otherwise DIAGNOSE). No P_same, no looks, no overview.
  B2  Passive first with selective refresh: B0; if B0 abstains and refresh is justified by observable evidence
      (the level declares stochastic perception, i.e. nominal, AND a clearance bound is blocking, so an estimate
      change could change the verdict), run P_same + looks + overview and apply the frozen A2 rules (a)-(e);
      if still unresolved (A2(b)/(f)), P_relax as in B1. Joint- or carry-only blocking skips refresh.
  B3  Passive-only control on the same planner features, no diagnostic evidence: B0; else if the single-move
      sensitivity shows the blocking bound would be satisfied by the frozen delta (joint: relax_joint_rad <= delta;
      carry: relax_carry_m <= tau), REVISE_PLAN_BOUND naming that bound and delta; otherwise ABSTAIN.

Counterfactual availability (the archived chain order is P_same, 3 looks, overview look, P_relax):
  - B0, B3: exact (no probe).
  - A probe prefix that matches the archived chain (P_same, looks, view): exact.
  - P_relax used without the preceding looks and overview: APPROXIMATE. P_relax restores the original estimate and
    obstacles before planning, and the planner reproduced P_same's plan after all 84 clean looks and after the one
    clean overview whose estimate equalled the deployed one; the robot pose after the overview is not restored.
"""
import glob
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ATT2 = HERE.parent
P2 = ATT2 / "p2"
sys.path[:0] = [str(P2), str(ATT2)]
import att2p2_score as S  # noqa: E402
import att2p2_arms as ARMS  # noqa: E402
from att2p2_probe import runtime_view  # noqa: E402

EVID = P2 / "development" / "evidence"
DEFS = S.DEFS
JOINT_DELTA = float(DEFS["delta"]["joint_margin_rad"])


def load():
    rows = [json.loads(line) for f in sorted(glob.glob(str(EVID / "w*_T.jsonl"))) for line in open(f)]
    return [tr for r in rows for tr in r["traces"]]


def core(tr, key=None):
    ref = tr["privileged"].get("reference") or {}
    return (ref.get(key) or {}).get("core") if key else ref.get("core")


def group(task):
    return task.rsplit("_", 1)[0]


# ------------------------------------------------------------------ passive features (runtime only)
def feats(rt, tau):
    s = rt["e0"]["sensitivity"]
    b = s.get("blocking")
    short = s.get("relax_clearance_m")
    clear = b in ARMS.CLEARANCE_BLOCKED
    if clear:
        if short is None:
            margin = "clearance, shortfall unknown"
        elif short <= tau:
            margin = "clearance, shortfall <= tau"
        elif short <= 2 * tau:
            margin = "clearance, tau < shortfall <= 2tau"
        else:
            margin = "clearance, shortfall > 2tau"
    else:
        margin = "+".join(b or ["none"])
    return {"blocking": b, "clearance": clear or "clearance" in (b or []), "short": short, "margin": margin,
            "relax_joint": s.get("relax_joint_rad"), "relax_carry": s.get("relax_carry_m")}


def relax_selects(rt):
    return rt["p_relax"]["plan"].get("action") == "SELECT"


def probe_outcome(d_a2, rt):
    return d_a2["rule"].split(" ")[0] + (" / relax selects" if relax_selects(rt) else " / relax does not select")


# ------------------------------------------------------------------ policies
def _sup(arm, iv, rule, names, causes):
    return {"arm": arm, "intervention": iv, "status": "supported", "rule": rule, "causes": causes, "names": names}


def _abs(arm, iv, rule):
    return {"arm": arm, "intervention": iv, "status": "insufficient_evidence", "rule": rule, "causes": [], "names": None}


def _relax(arm, rt, pre):
    if relax_selects(rt):
        return _sup(arm, "REVISE_PLAN_BOUND", pre + "P_relax selects", {"bounds": list(rt["p_relax"]["bounds"]), "delta": dict(rt["p_relax"]["delta"])}, ["H_bound"])
    return _abs(arm, "DIAGNOSE", pre + "P_relax does not select")


def b0(rt, tau):
    d = ARMS.a0(rt, tau)
    return {**d, "arm": "B0", "probes": [], "cf": "exact"}


def b1(rt, tau):
    d = b0(rt, tau)
    if d["intervention"] != "ABSTAIN":
        return d
    return {**_relax("B1", rt, "B1 passive abstains; "), "probes": ["P_relax"], "cf": "approximate"}


def b2(rt, tau):
    d = b0(rt, tau)
    if d["intervention"] != "ABSTAIN":
        return d
    f = feats(rt, tau)
    if rt["e0"]["level"] == "nominal" and f["clearance"]:
        a = ARMS.a2(rt, tau)
        if not (a["rule"].startswith("A2(f)") or a["rule"].startswith("A2(b)")):
            return {**a, "arm": "B2", "rule": "B2 refresh: " + a["rule"], "probes": ["P_same", "P_look", "P_view"], "cf": "exact"}
        return {**_relax("B2", rt, "B2 refresh unresolved; "), "probes": ["P_same", "P_look", "P_view", "P_relax"], "cf": "exact"}
    return {**_relax("B2", rt, "B2 refresh not justified; "), "probes": ["P_relax"], "cf": "approximate"}


def b3(rt, tau):
    d = b0(rt, tau)
    if d["intervention"] != "ABSTAIN":
        return d
    f = feats(rt, tau)
    if f["blocking"] == ["joint_margin"] and f["relax_joint"] is not None and f["relax_joint"] <= JOINT_DELTA:
        return {**_sup("B3", "REVISE_PLAN_BOUND", "B3 joint relaxation <= delta", {"bounds": ["joint_margin"], "delta": {"joint_margin_rad": JOINT_DELTA}}, ["H_bound"]),
                "probes": [], "cf": "exact"}
    if f["blocking"] == ["min_carry"] and f["relax_carry"] is not None and f["relax_carry"] <= tau:
        return {**_sup("B3", "REVISE_PLAN_BOUND", "B3 carry relaxation <= tau", {"bounds": ["min_carry"], "delta": {"min_carry_m": tau}}, ["H_bound"]),
                "probes": [], "cf": "exact"}
    return {**d, "arm": "B3", "rule": "B3 otherwise", "probes": [], "cf": "exact"}


def frozen(name):
    full = {"A2": ["P_same", "P_look", "P_view"], "A3": ["P_same", "P_look", "P_view", "P_relax"], "AR": []}[name]

    def f(rt, tau):
        d = ARMS.ARMS[name](rt, tau)
        return {**d, "probes": full, "cf": "archived"}
    return f


POLICIES = {"B0": b0, "B1": b1, "B2": b2, "B3": b3, "A2": frozen("A2"), "A3": frozen("A3"), "AR": frozen("AR")}


# ------------------------------------------------------------------ cost (same accounting as att2p2_score.costs)
def cost(rt, probes):
    per = 1 + (rt["e0"]["moves_left"] >= 1)
    c = Counter()
    if "P_same" in probes:
        c["planner_calls"] += per
    if "P_look" in probes:
        c["looks"] += len(rt["p_look"])
        c["planner_calls"] += per * sum(bool(x.get("valid")) for x in rt["p_look"])
    if "P_view" in probes:
        c["looks"] += 1 if rt["p_view"].get("overview", {}).get("reached") else 0
        c["overview_steps"] += rt["cost"]["overview_steps"]
        c["planner_calls"] += per * bool(rt["p_view"].get("valid"))
    if "P_relax" in probes:
        c["planner_calls"] += per
    return c


def success(name, d, rt, c):
    return int(S.success("AR" if name == "AR" else name, d, rt, c))


# ------------------------------------------------------------------ analysis
def run():
    traces = load()
    usable = [tr for tr in traces if S.usable(tr)]
    el = [tr for tr in usable if S.eligible(tr)]
    out = {"schema": "att2.p2b.d0.v1", "exploratory": True,
           "note": "post-hoc development evidence; does not modify or rescore the frozen P2 verdict (NOT PASSED, d33276b)",
           "n": {"traces": len(traces), "usable_refusals": len(usable), "eligible": len(el), "tasks": len({t["task"] for t in el})}}

    D = {id(tr): {k: f(runtime_view(tr), S.tau_of(tr)) for k, f in POLICIES.items()} for tr in usable}
    D0 = {id(tr): ARMS.decide(runtime_view(tr), S.tau_of(tr)) for tr in usable}
    for tr in usable:                                  # the frozen arms are reproduced exactly
        for a in ("A2", "A3", "AR"):
            assert D[id(tr)][a]["intervention"] == D0[id(tr)][a]["intervention"]
        assert D[id(tr)]["B0"]["intervention"] == D0[id(tr)]["A0"]["intervention"]

    def ok(tr, a):
        return success(a, D[id(tr)][a], runtime_view(tr), core(tr))

    # ---- 2. paired transitions
    def tabulate(pairs):
        res = {}
        for name, pred in pairs.items():
            sel = [tr for tr in el if pred(tr)]
            res[name] = {"n": len(sel), "tasks": len({t["task"] for t in sel})}
            for dim, fn in (("core", core), ("group", lambda t: group(t["task"])), ("level", lambda t: t["level"]),
                            ("passive_margin", lambda t: feats(runtime_view(t), S.tau_of(t))["margin"]),
                            ("probe_outcome", lambda t: probe_outcome(D0[id(t)]["A2"], runtime_view(t)))):
                res[name][dim] = dict(Counter(fn(t) for t in sel).most_common())
        return res
    wd = lambda tr, a: S.wrong_direction(D[id(tr)][a], core(tr))  # noqa: E731
    out["transitions"] = tabulate({
        "A0 correct -> A2 incorrect/abstain": lambda t: ok(t, "B0") and not ok(t, "A2"),
        "A0 correct -> A3 incorrect/abstain": lambda t: ok(t, "B0") and not ok(t, "A3"),
        "A0 incorrect/abstain -> A3 correct": lambda t: not ok(t, "B0") and ok(t, "A3"),
        "A2 incorrect/abstain -> A3 correct": lambda t: not ok(t, "A2") and ok(t, "A3"),
        "A0 incorrect/abstain -> A2 correct": lambda t: not ok(t, "B0") and ok(t, "A2"),
        "A3 wrong direction": lambda t: wd(t, "A3"),
    })
    wds = [t for t in el if wd(t, "A3")]
    out["wrong_direction_avoidable"] = {
        "A3_wrong_direction": len(wds),
        "A0_supported_REOBSERVE_on_same_refusal": sum(D0[id(t)]["A0"]["intervention"] == "REOBSERVE_REPLAN" for t in wds),
        "of_which_A0_correct": sum(ok(t, "B0") for t in wds),
        "not_avoidable_by_passive_evidence": [{"key": t["key"], "core": core(t), "margin": feats(runtime_view(t), S.tau_of(t))["margin"]} for t in wds
                                               if D0[id(t)]["A0"]["intervention"] != "REOBSERVE_REPLAN"]}

    # ---- 3. incremental information
    inc = defaultdict(Counter)
    for t in el:
        rt = runtime_view(t)
        f = feats(rt, S.tau_of(t))
        inc["P_relax by passive margin and label"][(f["margin"], core(t), "selects" if relax_selects(rt) else "no")] += 1
        if relax_selects(rt):
            inc["P_relax select: relaxed single move vs relaxed replan"][(f["margin"], "relaxed option exists" if rt["p_relax"]["option"] is not None else "option None, replan selects")] += 1
        a2 = D0[id(t)]["A2"]
        inc["refresh rule by level and label"][(t["level"], a2["rule"].split(" ")[0], core(t))] += 1
    out["incremental"] = {k: [{"key": list(kk), "n": v} for kk, v in sorted(c.items())] for k, c in inc.items()}

    # within each passive stratum: does the probe separate labels that call for different interventions?
    disc = {}
    for t in el:
        rt = runtime_view(t)
        m = feats(rt, S.tau_of(t))["margin"]
        disc.setdefault(m, Counter())[("relax " + ("selects" if relax_selects(rt) else "no"), core(t))] += 1
    out["probe_discrimination_by_stratum"] = {m: {f"{a} | {b}": n for (a, b), n in sorted(c.items())} for m, c in disc.items()}

    # ---- circularity: passive predicate vs reference construction
    circ = Counter()
    for t in el:
        rt, ref = runtime_view(t), t["privileged"]["reference"]
        tau = S.tau_of(t)
        f = feats(rt, tau)
        a0_reob = D0[id(t)]["A0"]["intervention"] == "REOBSERVE_REPLAN"
        b2s = ref.get("b2_clearance_shortfall_m")
        circ[(t["level"], "A0 reobserve" if a0_reob else "A0 abstain", core(t),
              "truth accepts" if ref.get("truth_accepts") else ("B2 shortfall<=tau" if b2s is not None and b2s <= tau else "B2 shortfall>tau or none"))] += 1
    err = defaultdict(list)
    for t in el:
        err[t["level"]].append(t["privileged"]["reference"]["estimate_error_m"] / S.tau_of(t))
    out["circularity"] = {"a0_vs_reference_basis": [{"key": list(k), "n": v} for k, v in sorted(circ.items())],
                          "estimate_error_over_tau": {lv: {"n": len(v), "min": min(v), "median": sorted(v)[len(v) // 2], "max": max(v)} for lv, v in err.items()}}

    # ---- 4. policies
    pol = {}
    rows = []
    for t in el:
        rows.append((t["task"], {a: ok(t, a) for a in POLICIES}))
    for a in POLICIES:
        dd = [D[id(t)][a] for t in usable]
        de = [D[id(t)][a] for t in el]
        act = [d for d in de if d["intervention"] in ("REOBSERVE_REPLAN", "REVISE_PLAN_BOUND") and (a == "AR" or d["status"] == "supported")]
        tot = Counter()
        for t in usable:
            tot.update(cost(runtime_view(t), D[id(t)][a]["probes"]))
        pol[a] = {"correct_executable": sum(r[a] for _, r in rows), "share": sum(r[a] for _, r in rows) / len(rows),
                  "wrong_direction": sum(S.wrong_direction(D[id(t)][a], core(t)) for t in el),
                  "actionable_on_eligible": len(act), "coverage_eligible": len(act) / len(el),
                  "abstain_or_diagnose_on_eligible": sum(d["intervention"] in ("ABSTAIN", "DIAGNOSE") for d in de),
                  "on_reference_failed": dict(Counter(D[id(t)][a]["intervention"] for t in usable if not S.eligible(t))),
                  "interventions": dict(Counter(d["intervention"] for d in de)),
                  "probe_sets_per_refusal": sum(len(d["probes"]) > 0 for d in dd) / len(dd),
                  "diagnostic_actions_per_refusal": sum(len(d["probes"]) for d in dd) / len(dd),
                  "cost_per_refusal": {k: v / len(usable) for k, v in tot.items()},
                  "counterfactual": dict(Counter(d["cf"] for d in de)),
                  "approximate_decisions_that_are_correct": sum(r[a] for t, (_, r) in zip(el, rows) if D[id(t)][a]["cf"] == "approximate")}
    out["policies"] = pol
    out["comparisons"] = {f"{x}-{y}": S.bootstrap_diff(rows, x, y) for x, y in
                          (("B1", "B0"), ("B1", "B3"), ("B2", "B1"), ("B2", "B3"), ("B3", "B0"), ("B1", "AR"), ("B3", "AR"), ("B1", "A3"))}
    out["by_level"] = {lv: {a: sum(r[a] for t, (_, r) in zip(el, rows) if t["level"] == lv) for a in POLICIES} | {"n": sum(t["level"] == lv for t in el)}
                       for lv in ("clean", "nominal")}
    out["mad_sensitivity"] = {}
    for a in ("B0", "B1", "B2", "B3"):               # rules re-evaluated with tau_MAD, labels from the MAD reference
        n = 0
        s = 0
        for t in usable:
            if not S.eligible(t, "mad"):
                continue
            n += 1
            d = POLICIES[a](runtime_view(t), S.tau_of(t, mad=True))
            s += success(a, d, runtime_view(t), core(t, "mad"))
        out["mad_sensitivity"][a] = {"n": n, "correct": s}

    # ---- 3b. P_relax: new information or recomputation of known planner properties
    nov, b1rev, naive, first = Counter(), Counter(), Counter(), Counter()
    for t in el:
        rt, tau = runtime_view(t), S.tau_of(t)
        f = feats(rt, tau)
        nominal_replan = rt["p_same"]["replan"]["action"]            # equals the deployed replan (Q1: no mismatch)
        if relax_selects(rt):
            if rt["p_relax"]["option"] is not None and f["margin"] == "clearance, shortfall <= tau":
                k = "relaxed single move; recomputes the passive clearance predicate (delta = tau >= shortfall)"
            elif rt["p_relax"]["option"] is not None:
                k = "relaxed single move; joint or carry relaxation shown by passive sensitivity"
            elif nominal_replan == "SELECT":
                k = "relaxed replan only; the nominal replan already selected"
            else:
                k = "relaxed replan only; the nominal replan abstained (new information)"
            nov[k] += 1
            st = rt["p_relax"]["plan"].get("steps") or []
            sel = [x["candidate"] for x in t["privileged"]["reference"].get("selection") or [] if x.get("clean")]
            o = rt["e0"]["object"]
            if not st:
                w = "no steps recorded"
            elif st[0].get("object") != o:
                w = "first relaxed step moves another object"
            else:
                w = "first relaxed step is the refused move, " + ("reference candidate" if sel and st[0].get("candidate") == sel[0] else "other candidate")
            first[(core(t), w)] += 1
        d = D[id(t)]["B1"]
        if d["intervention"] == "REVISE_PLAN_BOUND":
            b1rev[(core(t), "credited" if ok(t, "B1") else "not credited", "nominal replan " + nominal_replan)] += 1
        if D0[id(t)]["A0"]["intervention"] == "ABSTAIN":            # a naive REVISE on every passive abstention, no sufficiency check
            naive[(core(t), "credited" if "REVISE_PLAN_BOUND" in S.appropriate(core(t)) else "not credited",
                   "relax selects" if relax_selects(rt) else "relax does not select")] += 1
    out["p_relax_novelty"] = dict(nov.most_common())
    out["reference_checks"] = {
        "relaxed_plan_first_step": [{"key": list(k), "n": v} for k, v in sorted(first.items())],
        "B1_revise_credits_by_nominal_replan": [{"key": list(k), "n": v} for k, v in sorted(b1rev.items())],
        "naive_revise_on_passive_abstention_NOT_A_POLICY": [{"key": list(k), "n": v} for k, v in sorted(naive.items())]}
    return out


if __name__ == "__main__":
    res = run()
    dst = HERE / "p2b_d0_results.json"
    dst.write_text(json.dumps(res, indent=1, default=str) + "\n")
    print(json.dumps({k: res[k] for k in ("n", "policies", "comparisons", "wrong_direction_avoidable", "by_level", "mad_sensitivity")}, indent=1, default=str))
