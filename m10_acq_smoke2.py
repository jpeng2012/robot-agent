#!/usr/bin/env python3
"""SCALE001-M10 C1 provider-integration smoke test c1_smoke2 (user turn 27). PAID when run: refuses without the record
docs/scale001/m10/c1/c1_smoke2_authorization.json. Nothing here runs a simulator, scores a candidate or reads an
experience record. c1_smoke1 (m10_acq_smoke.py, run m10c1_smoke1) is unchanged; this file reuses its recorder.

Changed against c1_smoke1, only the synthetic task and the orchestration:
- the first message is a synthetic reasoning problem (three invented records, four constraints, two disagreeing notes,
  a choice of the most informative read) instead of "retrieve two records";
- request 2 is sent only if request 1 returned a signed thinking block (a thinking block with a signature, or a
  redacted_thinking block with data) and a tool call; otherwise the session stops after request 1 (INCONCLUSIVE, $ of one
  request). The gate lowers the session's planning ceiling (cfg max_requests); it changes no request.
- the three-request path of turn 27 B does not fit $0.25 under the conservative reservation (budget(): every request at
  its cold bound, each response at the production assistant assumption), so this is the two-request test of turn 27 C.
Unchanged: m10_acq.Session (planning, production mode rule, mode note, tool enforcement), m10_c1.acq_step, the SDK call
(acquisition_harness_v2.claude_step_v2: model, adaptive thinking, medium effort, 1-hour cache, full TOOLS), m8_meter,
max_tokens 2,000 (as c1_smoke1), no transport retry (as c1_smoke1).

  .venv/bin/python m10_acq_smoke2.py budget | request | dry-run <out.json>     CPU
  (set -a; . ~/.anthropic_robot_agent.env; set +a; exec .venv/bin/python m10_acq_smoke2.py run m10c1_smoke2)   PAID"""
import json
import sys
from pathlib import Path

import acquisition_budget_v2 as BV
import acquisition_harness_v2 as H
import m10_acq as Q
import m10_c1 as C
import m8_meter as MT
from m10_acq_smoke import Recorder, _NoRetry, _TIME, _sha

ROOT = Path(__file__).resolve().parent
AUTH = C.DOCS / "c1_smoke2_authorization.json"
CFG = {**Q.CFG, "max_tokens": 2000, "max_cost_usd": 3.0, "max_requests": 3, "keep_cycles": 1}    # planning numbers: the production rule puts request 2 in submit-only mode
CAPS = {"api_usd_cap": 0.25, "model_requests_cap": 2, "simulator_runs_cap": 0, "gpu_h_cap": 0.0}
MODULES = ("m10_acq.py", "m10_c1.py", "acquisition_harness_v2.py", "acquisition_budget_v2.py", "m8_meter.py", "m10_acq_smoke.py", "m10_acq_smoke2.py")
KICKOFF = """Provider-integration check with SYNTHETIC records (invented numbers, not robot data). This is not the adaptation task: nothing will be simulated, and you must not check, write or submit code.

Problem. Three synthetic insertion records exist: syn_a, syn_b, syn_c. A record is ACCEPTABLE only if all of these hold:
 (1) its inserted flag is true;
 (2) in every phase, max_force_n <= 5.0;
 (3) its phase durations sum to at most 5.0 s;
 (4) no phase lasts longer than 3.5 s unless that phase's max_force_n is below 4.0.
Two notes disagree with each other and possibly with the data.
 Operator note: "syn_a was the clean insertion; syn_b stalled in P2; syn_c was never seated."
 Logger note: "the force channel of exactly one of syn_a or syn_b was recalibrated during P2, so that record's P2 forces read 1.5 N too high."
The store is the record of truth for flags and durations. Apply the logger correction to a record only if its data are consistent with it (its recorded P2 max_force_n is more than 1.0 N above its own P1 max_force_n) and you can tell which record it applies to.

In this response: work out what the records must show for each to be acceptable, decide which single tool call gives you the decisive data at the lowest cost (one call can return several records), and make that call. Do not answer yet.
In your next response: decide. If the data still leave a doubt you cannot resolve, request the one further read that would resolve it; otherwise call finish with choice set to the acceptable record id (or 'none') and a one-sentence rationale."""
SYN = {"syn_a": {"id": "syn_a", "origin": "synthetic", "inserted": True,
                 "phases": {"P1": {"duration_s": 1.0, "max_force_n": 3.0}, "P2": {"duration_s": 2.9, "max_force_n": 6.4}}},
       "syn_b": {"id": "syn_b", "origin": "synthetic", "inserted": True,
                 "phases": {"P1": {"duration_s": 1.0, "max_force_n": 2.8}, "P2": {"duration_s": 3.6, "max_force_n": 4.7}}},
       "syn_c": {"id": "syn_c", "origin": "synthetic", "inserted": False,
                 "phases": {"P1": {"duration_s": 0.9, "max_force_n": 2.5}, "P2": {"duration_s": 1.1, "max_force_n": 4.9}}}}
EVENTS = {("syn_a", "P2"): [{"t_s": 1.2, "event": "force channel recalibrated"}]}   # the decisive datum: only inspect_phase shows it


class SyntheticStore:
    warnings = []

    def __init__(self):
        self.reads = []

    def _r(self, what, eid=None):
        self.reads.append(what)
        if eid is not None and eid not in SYN:
            raise KeyError(eid)

    def index(self):
        self._r("index")
        return {"experiences": [{"id": k, "inserted": v["inserted"]} for k, v in SYN.items()]}

    def summary(self, eid):
        self._r("summary", eid)
        return SYN[eid]

    def phase(self, eid, phase, fields=None, first=0):
        self._r("phase", eid)
        if phase not in SYN[eid]["phases"]:
            raise KeyError(phase)
        return {"id": eid, "phase": phase, **SYN[eid]["phases"][phase], "events": EVENTS.get((eid, phase), [])}

    def compare(self, ids):
        self._r("compare")
        return {k: SYN[k] for k in ids if k in SYN}

    def keyframes(self, eid, *a):
        self._r("keyframes", eid)
        return {"id": eid, "frames": 0}, []

    def release(self, text):
        return text


def signed_with_call(rcv):
    """A provider-signed thinking block (thinking with a signature, or redacted_thinking with data) and a tool call."""
    signed = any((b["type"] == "thinking" and b.get("signature")) or (b["type"] == "redacted_thinking" and b.get("data")) for b in rcv["content"])
    return signed and "tool_use" in rcv["types"]


class Gate(Recorder):
    """The recorder of c1_smoke1 plus the conditional transition: after request 1, request 2 is planned only if request 1
    returned a signed thinking block and a tool call; after the last authorized request nothing more is planned."""
    cfg, store = None, None    # the session's planning numbers (Session.cfg) and the store, set after the session is built

    def __call__(self, system, messages, tools, plan):
        self.reads_at_dispatch = getattr(self, "reads_at_dispatch", []) + [len(self.store.reads)]
        r = super().__call__(system, messages, tools, plan)
        n = len(self.sent)
        if (n == 1 and not signed_with_call(self.received[0])) or n >= CAPS["model_requests_cap"]:
            self.cfg["max_requests"] = n
        return r


def request():
    return {"stage": "c1_smoke2", "run": "m10c1_smoke2", "model": CFG["model"], "effort": CFG["effort"], "thinking": "adaptive", "max_tokens": CFG["max_tokens"],
            "prompt_cache_ttl": CFG["ttl"], **CAPS, "storage_bytes_cap": 200_000, "training": False, "modules_sha256": {m: _sha(ROOT / m) for m in MODULES}}


def refusal(a):
    if not a:
        return ["no c1_smoke2 authorization record"]
    bad = [k for k, v in request().items() if a.get(k) != v]
    if a.get("authorized") is not True or "user" not in str(a.get("authorized_by", "")) or not a.get("prices_verified_on"):
        bad.append("authorized, authorized_by, prices_verified_on")
    return bad


def budget():
    """The conservative reservation (CPU): every request at its cold bound (production request_bound_usd: each prompt token
    at the 1-hour write rate, the full 2,000 output tokens), each earlier response at the production assistant assumption
    (2 x max_tokens estimate units), the mode note reserved. Three requests are checked with NO tool results at all."""
    b = lambda t: BV.request_bound_usd(CFG["model"], t, CFG["max_tokens"], CFG["ttl"])
    p1 = Q.est_tokens(Q.SYSTEM, [{"role": "user", "content": KICKOFF}], Q.TOOLS) + BV.tokens_for_chars(Q.NOTICE_CHARS)
    a, note = 2 * CFG["max_tokens"], BV.tokens_for_chars(Q.NOTICE_CHARS)
    three = [b(p1), b(p1 + a + note), b(p1 + 2 * (a + note))]
    two_fixed = b(p1) + b(p1 + a + note)
    room = CAPS["api_usd_cap"] - two_fixed
    results_chars = int(room / BV.worst_input_rate(CFG["model"], CFG["ttl"]) * BV.CHARS_PER_TOKEN)
    return {"request_1_prompt_estimate": p1, "assistant_assumption_units": a,
            "three_requests_cold_bounds_no_results_usd": [round(x, 6) for x in three], "three_requests_sum_usd": round(sum(three), 6),
            "three_fit": sum(three) <= CAPS["api_usd_cap"],
            "two_requests_cold_bounds_without_results_usd": round(two_fixed, 6),
            "two_requests_room_for_request_1_results_chars": results_chars,
            "request_1_result_batch_hard_cap_chars": Q.BATCH_CHARS["full"],
            "two_fit_with_results_up_to_chars": results_chars,
            "beyond_that": "the meter refuses request 2 before dispatch (its cold bound no longer fits the $0.25 left): INCONCLUSIVE, nothing overspent"}


def smoke(d, make_transport, budget_by):
    d.mkdir(parents=True)
    meter = MT.Meter(d / "api_meter.jsonl", {"authorized_by": budget_by, "api_usd": CAPS["api_usd_cap"], "gpu_h": 0.0, "simulator_runs": 0}, disk_paths=[d])
    gate = Gate(make_transport(d))
    st = SyntheticStore()

    def score(k, src):
        raise RuntimeError("c1_smoke2 never scores a candidate")
    s = Q.Session(d / "session", st, score, C.acq_step(meter, {**CFG, "max_requests": CAPS["model_requests_cap"]}, gate),
                  cfg=CFG, admit=lambda files, work: {"admitted": False, "stage": "smoke", "refusals": ["c1_smoke2: no candidate is admitted"]})
    gate.cfg, gate.store = s.cfg, st
    H.time = _NoRetry()
    try:
        rec = s.run(KICKOFF)
    finally:
        H.time = _TIME
    logs = [json.loads(x) for x in (d / "session" / "journal.jsonl").read_text().splitlines()]
    calls = {n: [x for x in logs if x["kind"] == "tool" and x["request"] == n] for n in (1, 2)}
    r2 = [r for r in rec["requests"] if r["n"] == 2]
    tot = meter.since(0)
    modes = [r["plan"]["mode"] for r in rec["requests"]]
    ev = gate.evidence()
    sent2 = len(gate.sent) >= 2
    first = gate.received[0] if gate.received else None
    prohibited = [x for x in calls[2] if x["name"] not in Q.SUBMIT_ONLY]
    checks = {"1_request_1_signed_thinking_and_tool_call": bool(first and signed_with_call(first)),
              "2_thinking_blocks_and_prefix_preserved": sent2 and not gate.violations and ev["request_2_prefix"]["request_1_messages_plus_response_sha256"] == ev["request_2_prefix"]["request_2_first_messages_sha256"]
              and all(b["resent_identical_in_place"] for b in ev["thinking_blocks"] if b["request"] == 1),
              "3_identical_system_and_tools": sent2 and len({(x["system_sha256"], x["tools_sha256"]) for x in ev["requests"]}) == 1 and ev["requests"][0]["tool_names"] == [t["name"] for t in Q.TOOLS],
              "4_full_to_submit_only": modes == ["full", "submit_only"],
              "5_request_2_accepted": bool(r2 and r2[0].get("response") is not None),
              "6_submit_only_enforced": all(x["is_error"] and x["result"].startswith("Refused: this request is in submit-only mode") for x in prohibited)
              and sent2 and len(st.reads) == gate.reads_at_dispatch[1] and not any(x["result"].startswith("Refused: this request is in submit-only") for x in calls[1]),
              "caps": tot["model_calls"] <= CAPS["model_requests_cap"] and tot["api_usd"] <= CAPS["api_usd_cap"] + 1e-9,
              "no_simulator_no_scoring": rec["scored"] == 0 and rec["episodes"] == 0 and tot["simulator_runs"] == 0}
    failed = [r for r in rec["requests"] if r.get("error")]
    inconclusive = [w for w, c in (("request 1 failed at the provider: nothing was tested", bool(failed) and failed[0]["n"] == 1),
                                   ("request 1 returned no signed thinking block with a tool call: the binding was not exercised", not failed and not checks["1_request_1_signed_thinking_and_tool_call"]),
                                   ("the session ended in request 1 (finish): no request 2", checks["1_request_1_signed_thinking_and_tool_call"] and not sent2 and not failed)) if c]
    verdict = "INCONCLUSIVE" if inconclusive else "PASS" if all(checks.values()) else "FAIL"
    out = {"schema": "m10-c1-smoke/2", "verdict": verdict, "checks": checks, "inconclusive": inconclusive,
           "enforcement_evidence": ("live: the model called " + ", ".join(sorted({x["name"] for x in prohibited})) + " in submit-only mode and the harness refused it") if prohibited
           else "cpu_only: no prohibited call in the submit-only request; refusal rests on the CPU tests (B5, strict-mock dry run)" if sent2
           else "n/a: no submit-only request was sent",
           "modes": modes, "end": rec["end"], "end_class": rec["end_class"], "response_block_types": [r["types"] for r in gate.received],
           "signature_present": [[bool(b.get("signature") or b.get("data")) for b in r["content"] if b["type"] in ("thinking", "redacted_thinking")] for r in gate.received],
           "tool_calls": {str(n): [{k: x[k] for k in ("name", "is_error")} for x in calls[n]] for n in (1, 2)},
           "store_reads": st.reads, "plans": [{k: r["plan"][k] for k in ("mode", "est_prompt_tokens", "bound_usd", "notice")} for r in rec["requests"]],
           "usage": [(r.get("response") or {}).get("usage") for r in rec["requests"]], "provider_failure": [{k: r.get(k) for k in ("n", "error")} for r in failed],
           "meter_total": tot, "meter_head": meter.head(), "violations": gate.violations, "evidence": ev, "session_version": Q.VERSION, "request": request()}
    (d / "smoke_report.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    return out


def _strict(mp, script, usage=None):
    sys.path.insert(0, str(ROOT / "tests"))
    import m10_strict_provider as SP
    return SP.install(mp, SP.StrictServer(script, usage or {"input_tokens": 4, "output_tokens": 400, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 4800}))


DRY = {"signed": [[("thinking", "plan the reads"), ("tool", "compare_experiences", {"ids": ["syn_a", "syn_b", "syn_c"]})],
                  [("thinking", "still ambiguous"), ("tool", "inspect_phase", {"id": "syn_a", "phase": "P2"}), ("tool", "finish", {"choice": "none", "rationale": "ambiguous"})]],
       "unsigned": [[("tool", "compare_experiences", {"ids": ["syn_a", "syn_b", "syn_c"]})]]}


def dry_run(out, path="signed"):
    """CPU: the same path against the strict mocked provider. 'signed': a model that thinks, compares, then tries a read
    in submit-only mode; 'unsigned': no thinking block in request 1, so nothing more is sent."""
    import tempfile

    class MP:
        def __init__(self):
            self.undo = []

        def setattr(self, o, n, v):
            self.undo.append((o, n, getattr(o, n)))
            setattr(o, n, v)
    mp = MP()
    srv = _strict(mp, DRY[path])
    try:
        d = Path(tempfile.mkdtemp()) / f"m10c1_smoke2_dry_{path}"
        rep = smoke(d, lambda x: H.claude_step_v2({**CFG}, x / "provider_log.jsonl"), "user (cpu dry run stand-in)")
    finally:
        for o, n, v in reversed(mp.undo):
            setattr(o, n, v)
    rep["strict_mock_rejections"] = srv.rejected
    rep["cold_bounds_usd"] = [p["bound_usd"] for p in rep["plans"]]
    Path(out).write_text(json.dumps(rep, indent=1, default=str) + "\n")
    return rep


def run(run_name):
    a = json.loads(AUTH.read_text()) if AUTH.exists() else None
    bad = refusal(a)
    if bad:
        sys.exit(f"no valid c1_smoke2 authorization ({'; '.join(bad)}); nothing was run")
    if not budget()["two_fit_with_results_up_to_chars"] > 0:
        sys.exit("the two-request reservation does not fit $0.25; nothing was run")
    d = C.OUT / run_name
    if d.exists():
        sys.exit(f"{d} exists; a run directory is never reused")
    return smoke(d, lambda x: H.claude_step_v2({**CFG}, x / "provider_log.jsonl"), a["authorized_by"])


if __name__ == "__main__":
    cmd = sys.argv[1:]
    if cmd[:1] == ["dry-run"] and len(cmd) in (2, 3):
        print(json.dumps(dry_run(*cmd[1:]), indent=1, default=str), file=sys.stderr)
    elif cmd[:1] == ["run"] and len(cmd) == 2 and cmd[1] == "m10c1_smoke2":
        print(json.dumps(run(cmd[1]), indent=1, default=str))
    elif cmd[:1] == ["request"]:
        print(json.dumps(request(), indent=1))
    elif cmd[:1] == ["budget"]:
        print(json.dumps(budget(), indent=1))
    else:
        print(__doc__)
