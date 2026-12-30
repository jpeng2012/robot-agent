#!/usr/bin/env python3
"""ATT3-P1b API affordability replay (Codex D6; CPU; no model call; prints JSON, writes p1b_api_replay.json).

  python3 p1b_api_replay.py            every scenario x condition x feedback size x cache state

What is REAL here (the production code, unchanged): p1b_session.Session (the frozen cold-bound guard before every
request, the feedback reservation before a submission is accepted, the compact first feedback page, paging, the
feedback(round, case) detail, the termination record and budget state), the B and C evidence bundles of the 15
development cases (p1b_evidence.bundle over the P1a archive), the feedback (p1b_rounds.session_feedback over archived
B1 runs relabelled as the artifact, with a sandbox record per repeat, and p1b_pilot.round_summary), the serialized
request JSON whose size the fake provider prices, the prices (acquisition_budget_v2.PRICES_V2) and usage pricing
(usage_cost_v2, 1-hour cache writes).

What is ASSUMED (the scripted agent and the provider): characters per token of the real tokenizer, output tokens per
turn (adaptive thinking at effort high, preserved in the context and billed as input), tool calls per turn, how many
sources, plan checks and per-case feedback details are read, the size of the decision view (as p1b_api_budget) and of
the code, and the cache state. Cache: within one session's phase the prefix is warm; between rounds the cache is COLD
when the scheduling delay (the three other sessions' phases plus the GPU round) exceeds the 1-hour TTL, which it does
in both scenarios (computed and reported); "warm" is reported as a sensitivity only.

Per run it reports: submissions, changed revisions, feedback pages delivered and carried by a successful request
(with the delivered case and offset ranges), the termination reason and kind, spend, remaining budget and whether a
revision was affordable after each feedback delivery. A budget-limited session is not failed learning."""
import copy
import json
import math
import re
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
for p in (ROOT, ROOT / "src", HERE, HERE.parent / "p1a"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import acquisition_budget_v2 as BV  # noqa: E402

VIEW_CHARS, PLAN_CHECK_CHARS = 4000, 2500                              # as p1b_api_budget (estimates)
FB_MULT = (1.0, 1.1, 1.5, 2.0)
CACHE = ("cold_between_rounds", "warm")
SCENARIOS = {
    "expected": {"cpt": 3.0, "out_turn": 2500, "out_submit": 8000, "calls_per_turn": 3, "sources": 3, "checks": 8, "detail_cases": 5,
                 "rev_checks": 5, "code_chars": 4000, "turn_latency_s": 45},
    "conservative": {"cpt": 2.6, "out_turn": 6000, "out_submit": 16000, "calls_per_turn": 1, "sources": 6, "checks": 20, "detail_cases": 15,
                     "rev_checks": 10, "code_chars": 12000, "turn_latency_s": 90},
}
OPTIONS = {                                                             # $17, 4 rounds, no context editing kept (the user's limits)
    "D18 (no allowances)": {"allowance_first": None, "allowance_revision": None},
    "allowance_first 0.40": {"allowance_first": 0.40, "allowance_revision": None},
    "allowance_first 0.30": {"allowance_first": 0.30, "allowance_revision": None},
    "allowance_first 0.40, max_tokens 16000": {"allowance_first": 0.40, "allowance_revision": None, "max_tokens": 16000},
    "D19 approved: allowance_first 0.30, allowance_revision 0.20": {"allowance_first": 0.30, "allowance_revision": 0.20},
}
GOOD = '''
def intervene(view):
    o = view["objects"][0]
    g = o["goal"]
    return {"schema": "att3.p1b.intervention.v1", "view_id": view["view_id"], "apply": True,
            "targets": [{"object": 0, "kind": "goal", "x": g[0] + 0.005, "y": g[1], "yaw": g[2]}], "partial": True}
'''


def code(k, n):
    """The k-th submission's code: valid, `n` characters, a different executable each round (a changed revision)."""
    body = GOOD + f"\nREVISION = {k}\n"
    return body + "".join(f"# note {i}: rationale for the targets and the candidate order\n" for i in range(max(0, n - len(body)) // 56))


def artifact():
    return {"id": "p1b.replay", "type": "I_composition",
            "preconditions": [{"field": "refused_move_checks.binding.phase", "op": "==", "value": "place", "evidence_level": "E0"}],
            "failure_signature": {"description": "placement clearance short by a few mm",
                                  "predicates": [{"field": "binding.deficit", "op": "<", "value": 0.006, "evidence_level": "E0"}], "not_case_specific": True},
            "intervention": {"entry_point": "intervene", "output_kinds": ["target_set"], "sites": ["refusal"]},
            "dependencies": [], "expected_effects": ["a goal target inside the predicate with more clearance"],
            "safety_requirements": {"deployed_checks_unchanged": True, "dispatch_revalidation_unchanged": True, "reads_privileged": False,
                                    "modifies_protected": False, "within_trained_envelope": True},
            "falsification_test": {"statement": "s", "procedure": "p", "refutes_if": "r", "result": "not_run"},
            "verification": {"static": "t", "contract_tests": "t", "cpu_replay": "t", "matched": []},
            "lifecycle": {"status": "generated", "history": []},
            "rollback": {"previous_active": None, "procedure": "ag007r_lifecycle.rollback (byte-exact, hash-checked)"}}


def view(case):
    v = {"view_id": f"v-{case}", "site": "refusal", "moves_left": 3, "objects": [{"goal": [0.1, 0.2, 0.0], "satisfied_on_estimate": False}]}
    v["padding"] = "x" * max(0, VIEW_CHARS - len(json.dumps(v)))
    return v


HINT = re.compile(r"call (\w+) with (.*?)offset=(\d+)\]")


class Agent:
    """The scripted agent: investigation (every case's evidence with its pages, sources, plan checks), a submission,
    then per round: the compact page arrives with the submission's result, `detail_cases` cases' detail with their
    pages, plan checks and a changed submission. Paging continuations are followed first."""

    def __init__(self, sc, cases):
        self.sc, self.cases, self.k, self.handled = sc, cases, 0, 0
        self.queue = ([("evidence", {"case": c}) for c in cases] + [("read_file", {"path": p}) for p in _readable()[:sc["sources"]]]
                      + [("plan_check", {"case": cases[i % len(cases)], "code": code(0, sc["code_chars"])}) for i in range(sc["checks"])] + [("submit", None)])

    def calls(self, messages):
        last = messages[-1]["content"] if messages and messages[-1]["role"] == "user" and isinstance(messages[-1]["content"], list) else []
        if any("allowance spent" in str(r.get("content", "")) for r in last):   # only submit and finish are answered now
            self.queue = [q for q in self.queue if q[0] == "submit"] or [("submit", None)]
        for r in reversed(last):                                       # page continuations first
            m = HINT.search(str(r.get("content", "")))
            if m and "allowance spent" not in str(r.get("content", "")):
                args = {"offset": int(m.group(3))}
                for k, v in re.findall(r"(\w+)=('[^']*'|\d+)", m.group(2)):
                    args[k] = v.strip("'") if v.startswith("'") else int(v)
                self.queue.insert(0, (m.group(1), args))
        if self.k > self.handled and any(r.get("tool_use_id") == f"submit{self.k}" for r in last):   # the feedback arrived
            self.handled = self.k
            sc = self.sc
            self.queue += ([("feedback", {"round": self.k, "case": c}) for c in self.cases[:sc["detail_cases"]]]
                          + [("plan_check", {"case": self.cases[i % len(self.cases)], "code": code(self.k, sc["code_chars"])}) for i in range(sc["rev_checks"])]
                          + [("submit", None)])
        out = []
        while self.queue and len(out) < self.sc["calls_per_turn"]:
            name, args = self.queue[0]
            if name == "submit" and out:
                break
            self.queue.pop(0)
            if name == "submit":
                self.k += 1
                out.append(types.SimpleNamespace(type="tool_use", id=f"submit{self.k}", name="submit",
                                                 input={"artifact": artifact(), "code": code(self.k, self.sc["code_chars"])}))
                break
            out.append(types.SimpleNamespace(type="tool_use", id=f"t{len(messages)}_{len(out)}", name=name, input=args))
        return out


def _readable():
    import p1b_session as SE
    return list(SE.READABLE)


class Provider:
    """Prices each request from its serialized size: prompt tokens = request characters / cpt + the thinking kept in
    the context; a warm request reads the previous prompt from the cache and writes the rest (1-hour TTL); a cold one
    writes everything."""

    def __init__(self, sc, agent):
        self.sc, self.agent, self.thinking, self.prev, self.cold, self.turns = sc, agent, 0, 0, True, 0

    def step(self, system, messages, tools, plan):
        import p1b_session as SE
        chars = len(system) + len(json.dumps(tools)) + len(json.dumps(SE._plain(messages), default=str))
        prompt = math.ceil(chars / self.sc["cpt"]) + self.thinking
        read = 0 if self.cold else min(self.prev, prompt)
        self.cold, self.prev = False, prompt
        calls = self.agent.calls(messages)
        out = self.sc["out_submit"] if any(c.name == "submit" for c in calls) else self.sc["out_turn"]
        visible = sum(len(json.dumps(c.input)) for c in calls) / self.sc["cpt"]
        self.thinking += max(0, int(out - visible))                    # preserved thinking: in the context, no characters
        self.turns += 1
        u = types.SimpleNamespace(input_tokens=0, output_tokens=out, cache_read_input_tokens=read, cache_creation_input_tokens=prompt - read,
                                  cache_creation={"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": prompt - read})
        content = calls or [types.SimpleNamespace(type="text", text="done")]
        return types.SimpleNamespace(id=f"req{self.turns}", content=content, stop_reason="tool_use" if calls else "end_turn", usage=u)


def feedback_for(label, rnd, cond, mult, dev, rows_arch):
    """The real feedback of one round for one artifact (archived B1 runs relabelled), padded to `mult` x its size
    through the sandbox record (a long traceback), the agent-visible field that grows with real G failures."""
    import p1b_branch as GB
    import p1b_pilot as PI
    import p1b_rounds as RD

    def rows(pad):
        out = []
        for e in dev:
            runs = copy.deepcopy(rows_arch[e["key"]]["branches"]["refusal"]["runs"])
            g = {int(r): {**x, "branch": label, "decision": {**(x.get("decision") or {}), "sandbox": GB.sandbox_record(
                {"stage": "valid", "static": [], "error": ("Traceback (most recent call last):\n" + "  line\n" * (pad // 7)) if pad else None,
                 "seconds": 0.21, "rpcs": 3})}} for r, x in runs["B1"].items()}
            out.append({"key": e["key"], "branches": {"refusal": {"key": e["key"], "runs": {"C0": {int(r): x for r, x in runs["C0"].items()}, label: g}}}})
        return out
    dev_case_of = {e["key"]: e["case"] for e in dev}

    def build(pad):
        cases = RD.session_feedback(rows(pad), label, cond, dev_case_of)
        return {"artifact": label, "round": rnd, "summary": PI.round_summary(cases), "cases": cases}
    base = build(0)
    if mult <= 1.0:
        return base
    n = len(json.dumps(base, default=str))
    return build(int((mult - 1.0) * n / (len(dev) * 3)))


def replay(scenario, cond, mult, cache, cap=None, overrides=None):
    import tempfile
    import p1b_evidence as EV
    import p1b_gap_analysis as GA
    import p1b_panels as PN
    import p1b_session as SE
    sc = SCENARIOS[scenario]
    dev = PN.load()["panels"]["development"]
    arch = GA.rows()
    cases = [e["case"] for e in dev]
    agent = Agent(sc, cases)
    prov = Provider(sc, agent)
    cfg = dict(SE.CFG, **({"max_cost_usd": cap} if cap else {}), **(overrides or {}))
    with tempfile.TemporaryDirectory() as d:
        s = SE.Session("s1" if cond.startswith("B") else "s3", cond, prov.step, {e["case"]: EV.bundle(arch[e["key"]], e["case"], cond) for e in dev},
                       {c: view(c) for c in cases}, {c: "snap" for c in cases}, Path(d) / "s", cfg=cfg,
                       plan_checker=lambda snap, out: {"valid": True, "action": "SELECT", "detail": "p" * PLAN_CHECK_CHARS},
                       runner=lambda c, v, protected=(): {"stage": "valid", "static": [], "error": None, "interface_error": None, "stdout": "",
                                                          "output": {"apply": True}})
        log, codes = [], []
        for rnd in range(1, cfg["max_rounds"] + 1):
            kind, x = s.advance()
            if kind != "submit":
                break
            codes.append(x["code_sha256"])
            if cache == "cold_between_rounds":
                prov.cold = True
            s.deliver(feedback_for(x["label"], rnd, cond, mult, dev, arch))
            log.append({"round": rnd, "after_delivery": s.budget_state(), "turns": s.turns})
        s.close()
        tr = [json.loads(line) for line in (Path(d) / "s" / "transitions.jsonl").read_text().splitlines()]
    end = next((r for r in tr if r["kind"] == "end"), None)
    consumed = [p for r in tr if r["kind"] == "consumed" for p in r["pages"]]
    fb_pages = [p for p in consumed if p.get("kind") == "feedback_page"]
    return {"scenario": scenario, "condition": cond, "feedback_x": mult, "cache": cache, "cap_usd": cfg["max_cost_usd"],
            "submissions": len(codes), "changed_revisions": sum(1 for a, b in zip(codes, codes[1:]) if a != b),
            "feedback_delivered": sum(1 for r in tr if r["kind"] == "feedback_generated"),
            "feedback_rounds_read": sorted({p["round"] for p in fb_pages}),
            "feedback_ranges_read": sorted({(p["round"], p.get("case"), p.get("offset", 0)) for p in fb_pages}, key=str)[:60],
            "revision_after_feedback": [r for r in range(1, len(codes)) if any(p["round"] == r for p in fb_pages)],
            "termination": {k: (end or {}).get(k) for k in ("reason", "end_kind")} if end else {"reason": "closed after the last delivery", "end_kind": "closed"},
            "spent_usd": round(s.cost, 4), "remaining_usd": round(cfg["max_cost_usd"] - s.cost, 4), "turns": s.turns,
            "per_round": log, "refused_submissions": len(s.refusals),
            "phase_minutes": round(s.turns * sc["turn_latency_s"] / 60 / max(1, len(codes)), 1)}


def schedule_delay(scenario, phase_minutes):
    """Minutes between a session's submission and its feedback: the three other sessions' phases (they advance in
    turn) plus the development round (the panel-independent expected estimate)."""
    import p1b_budget as BU
    r = BU.estimate(panel_independent=True)["rounds"]["development_round_h"] * 60
    return round(3 * phase_minutes + r, 1)


def main():
    import p1b_session as SE
    res = []
    for scenario in SCENARIOS:
        for cond in ("B_ordinary_logs", "C_structured_evidence"):
            for mult in FB_MULT:
                for cache in CACHE:
                    res.append(replay(scenario, cond, mult, cache))
    for r in res:
        r["scheduling_delay_min"] = schedule_delay(r["scenario"], r["phase_minutes"])
        r["cache_cold_between_rounds_by_ttl"] = r["scheduling_delay_min"] > 60
    cold = [r for r in res if r["cache"] == "cold_between_rounds"]
    verdict = {
        "submission_feedback_and_changed_revision_affordable": {f"{r['scenario']}/{r['condition'][0]}/x{r['feedback_x']}":
                                                                 bool(r["changed_revisions"] >= 1 and r["revision_after_feedback"]) for r in cold},
        "rounds_with_read_feedback": {f"{r['scenario']}/{r['condition'][0]}/x{r['feedback_x']}": len(r["revision_after_feedback"]) for r in cold}}
    opts = {}
    for name, ov in OPTIONS.items():
        rows = [replay(sc, cond, mult, "cold_between_rounds", overrides=ov) for sc in SCENARIOS for cond in ("B_ordinary_logs", "C_structured_evidence")
                for mult in (1.0, 2.0)]
        opts[name] = {"overrides": ov, "runs": [{k: r[k] for k in ("scenario", "condition", "feedback_x", "submissions", "changed_revisions",
                                                                   "revision_after_feedback", "termination", "spent_usd")} for r in rows],
                      "revision_after_feedback_everywhere": all(r["revision_after_feedback"] for r in rows)}
    out = {"schema": "att3.p1b.api_replay.v1", "session_cfg": {k: SE.CFG[k] for k in ("model", "max_tokens", "max_cost_usd", "max_turns", "max_rounds",
                                                                                     "tool_result_chars", "context_editing", "allowance_first", "allowance_revision")},
           "scenarios": SCENARIOS, "feedback_multipliers": FB_MULT, "runs": res, "verdict": verdict, "configuration_options": opts,
           "note": "a budget-limited session is not failed learning; the replay drives the real Session with a scripted agent and a fake provider"}
    (HERE / "p1b_api_replay.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    return out


if __name__ == "__main__":
    o = main()
    print(json.dumps({"verdict": o["verdict"], "options": {n: [(r["scenario"], r["condition"][0], r["feedback_x"], r["submissions"], r["revision_after_feedback"],
                                                                 r["termination"]["end_kind"], r["spent_usd"]) for r in v["runs"]]
                                                           for n, v in o["configuration_options"].items()}}, indent=1))
