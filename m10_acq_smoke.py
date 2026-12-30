#!/usr/bin/env python3
"""SCALE001-M10 C1 provider-integration smoke test c1_smoke1 (user turn 25 D). PAID when run: refuses without the user's
written record docs/scale001/m10/c1/c1_smoke1_authorization.json. Nothing in this file runs a simulator, scores a
candidate or reads an experience record.

What it exercises, unchanged: m10_acq.Session (request planning, the mode rule, the mode note, tool enforcement, message
handling), m10_c1.acq_step (the meter's request ceiling) around acquisition_harness_v2.claude_step_v2 (the SDK call: model,
adaptive thinking, effort, 1-hour cache_control, the tool list) and m8_meter (the hash-chained dollar ledger).
What is synthetic: the first message and a two-record store with invented numbers (no seed, no task parameter, no trusted
value); admission refuses everything without running anything; the scorer raises if it is ever called.
Deviations from C1 (documented, outside the prefix binding by the provider's documentation): max_tokens 2,000 (C1: 8,000)
so that two cold bounds fit $0.25; max_requests 3 in the session's plan, so that the PRODUCTION slot rule (keep_cycles 1)
puts request 2 in submit-only mode; the meter step refuses a third request before dispatch.

Pass: request 1 returns a thinking or redacted_thinking block and a tool call; request 2 is in submit-only mode, carries the
identical system text and tool list, repeats request 1's messages and response unchanged (checked locally before
dispatch), and is accepted; every non-submit call in request 2 is refused by the harness and reads nothing; 2 requests,
at most $0.25 metered. No thinking block in request 1: INCONCLUSIVE (the binding was not exercised); no request 2 (the model
ended or called finish in request 1): INCONCLUSIVE.

  .venv/bin/python m10_acq_smoke.py dry-run <out.json>      CPU: the strict mocked provider (tests/m10_strict_provider.py)
  (set -a; . ~/.anthropic_robot_agent.env; set +a; exec .venv/bin/python m10_acq_smoke.py run m10c1_smoke1)   PAID"""
import hashlib
import json
import sys
from pathlib import Path

import acquisition_harness_v2 as H
import m10_acq as Q
import m10_c1 as C
import m8_meter as MT

ROOT = Path(__file__).resolve().parent
AUTH = C.DOCS / "c1_smoke1_authorization.json"
CFG = {**Q.CFG, "max_tokens": 2000, "max_cost_usd": 3.0, "max_requests": 3, "keep_cycles": 1}    # the session's planning numbers (mode rule)
CAPS = {"api_usd_cap": 0.25, "model_requests_cap": 2, "simulator_runs_cap": 0, "gpu_h_cap": 0.0}  # what the meter enforces
MODULES = ("m10_acq.py", "m10_c1.py", "acquisition_harness_v2.py", "acquisition_budget_v2.py", "m8_meter.py", "m10_acq_smoke.py")
KICKOFF = ("This is a short provider-integration check with two SYNTHETIC records (invented numbers, not robot data); it is not "
           "the adaptation task and nothing will be simulated. Do not write or submit edits.\n"
           "Step 1 (this response): think briefly about which records to read, then call experience_summary for syn_a and for syn_b.\n"
           "Step 2 (your next response): call experience_summary for syn_a once more, and call finish with choice 'none' and the "
           "rationale 'integration check'.")
SYN = {"syn_a": {"id": "syn_a", "origin": "synthetic", "inserted": True, "phases": {"P1": {"duration_s": 1.0, "max_force_n": 2.0}}},
       "syn_b": {"id": "syn_b", "origin": "synthetic", "inserted": False, "phases": {"P1": {"duration_s": 2.0, "max_force_n": 3.0}}}}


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
        return {"id": eid, "phase": phase, "observations": []}

    def compare(self, ids):
        self._r("compare")
        return {k: SYN[k] for k in ids if k in SYN}

    def keyframes(self, eid, *a):
        self._r("keyframes", eid)
        return {"id": eid, "frames": 0}, []

    def release(self, text):
        return text


def _ser(x):
    return json.loads(json.dumps(x, default=lambda o: o.model_dump(exclude_unset=True) if hasattr(o, "model_dump") else vars(o)))


def _h(x):
    return hashlib.sha256((x if isinstance(x, str) else json.dumps(x, sort_keys=True)).encode()).hexdigest()


class _NoRetry:
    """c1_smoke1 (user turn 26: "If any provider request fails, stop immediately. Do not retry"): stands in for the
    harness's time module during the smoke run, so the transport's wait before repeating an error response raises
    instead; the session then ends as a provider failure with no second attempt."""

    def sleep(self, s):
        raise RuntimeError("c1_smoke1: a provider error is not retried")

    def __getattr__(self, n):
        return getattr(_TIME, n)


_TIME = H.time


class Recorder:
    """Around the transport: the serialized request (system, tools, messages) of every dispatch, the local append-only
    check against the previous one BEFORE dispatch, and the block types of every response."""

    def __init__(self, transport):
        self.transport, self.sent, self.received, self.violations = transport, [], [], []

    def __call__(self, system, messages, tools, plan):
        cur = {"system": system, "tools": _ser(tools), "messages": _ser(messages), "mode": plan["mode"]}
        if self.sent:
            prev = self.sent[-1]
            want = prev["messages"] + [{"role": "assistant", "content": self.received[-1]["content"]}]
            for what, ok in (("system", cur["system"] == prev["system"]), ("tools", cur["tools"] == prev["tools"]),
                             ("messages", json.dumps(cur["messages"][:len(want)], sort_keys=True) == json.dumps(want, sort_keys=True))):
                if not ok:
                    self.violations.append(f"request {len(self.sent) + 1}: {what} differs from the previous request")
            if self.violations:
                raise RuntimeError("; ".join(self.violations) + " (not dispatched)")
        self.sent.append(cur)
        r = self.transport(system, messages, tools, plan)
        self.received.append({"content": _ser(r.content), "types": [b.type for b in r.content]})
        return r

    def evidence(self):
        """Hashes only (no thinking text): per request the system, tool list and message hashes; request 2's prefix
        against request 1's messages plus its response; every thinking block of a response by the hash of its signature
        (redacted: of its data), its length, and where request 2 carried it back."""
        reqs = [{"mode": s["mode"], "system_sha256": _h(s["system"]), "tools_sha256": _h(s["tools"]), "tool_names": [t["name"] for t in s["tools"]],
                 "messages": len(s["messages"]), "messages_sha256": _h(s["messages"])} for s in self.sent]
        blocks = []
        for i, rcv in enumerate(self.received):
            at = len(self.sent[i]["messages"])
            for j, b in enumerate(rcv["content"]):
                if b["type"] not in ("thinking", "redacted_thinking"):
                    continue
                nxt = self.sent[i + 1]["messages"] if i + 1 < len(self.sent) else None
                blocks.append({"request": i + 1, "index": j, "type": b["type"], "signature_or_data_sha256": _h(b.get("signature") or b.get("data") or ""),
                               "thinking_chars": len(b.get("thinking", "")), "block_sha256": _h(b),
                               "request_2_message_index": at if nxt is not None else None,
                               "resent_identical_in_place": None if nxt is None else len(nxt) > at and nxt[at]["role"] == "assistant"
                               and len(nxt[at]["content"]) > j and _h(nxt[at]["content"][j]) == _h(b)})
        pre = None
        if len(self.sent) >= 2:
            want = self.sent[0]["messages"] + [{"role": "assistant", "content": self.received[0]["content"]}]
            pre = {"request_1_messages_plus_response_sha256": _h(want), "request_2_first_messages_sha256": _h(self.sent[1]["messages"][:len(want)]),
                   "prefix_messages": len(want), "appended_messages": len(self.sent[1]["messages"]) - len(want)}
        return {"requests": reqs, "thinking_blocks": blocks, "request_2_prefix": pre}


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def request():
    """The exact c1_smoke1 resource request (CPU)."""
    return {"stage": "c1_smoke1", "run": "m10c1_smoke1", "model": CFG["model"], "effort": CFG["effort"], "thinking": "adaptive", "max_tokens": CFG["max_tokens"],
            "prompt_cache_ttl": CFG["ttl"], **CAPS, "storage_bytes_cap": 200_000, "training": False, "modules_sha256": {m: _sha(ROOT / m) for m in MODULES}}


def refusal(a):
    need = request()
    if not a:
        return ["no c1_smoke1 authorization record"]
    bad = [k for k, v in need.items() if a.get(k) != v]
    if a.get("authorized") is not True or "user" not in str(a.get("authorized_by", "")) or not a.get("prices_verified_on"):
        bad.append("authorized, authorized_by, prices_verified_on")
    return bad


def smoke(d, make_transport, budget_by):
    d.mkdir(parents=True)
    transport = make_transport(d)
    meter = MT.Meter(d / "api_meter.jsonl", {"authorized_by": budget_by, "api_usd": CAPS["api_usd_cap"], "gpu_h": 0.0, "simulator_runs": 0}, disk_paths=[d])
    rec_t = Recorder(transport)
    st = SyntheticStore()

    def score(k, src):
        raise RuntimeError("c1_smoke1 never scores a candidate")
    s = Q.Session(d / "session", st, score, C.acq_step(meter, {**CFG, "max_requests": CAPS["model_requests_cap"]}, rec_t),
                  cfg=CFG, admit=lambda files, work: {"admitted": False, "stage": "smoke", "refusals": ["c1_smoke1: no candidate is admitted"]})
    H.time = _NoRetry()
    try:
        rec = s.run(KICKOFF)
    finally:
        H.time = _TIME
    logs = [json.loads(x) for x in (d / "session" / "journal.jsonl").read_text().splitlines()]
    r2_calls = [x for x in logs if x["kind"] == "tool" and x["request"] == 2]
    reads_before_2 = sum(1 for x in logs if x["kind"] == "tool" and x["request"] == 1)
    tot = meter.since(0)
    modes = [r["plan"]["mode"] for r in rec["requests"]]
    think1 = any(t in ("thinking", "redacted_thinking") for t in (rec_t.received[0]["types"] if rec_t.received else []))
    checks = {"request_1_ok_with_tool_call": bool(rec["requests"] and rec["requests"][0]["response"] and "tool_use" in rec_t.received[0]["types"]),
              "request_1_thinking_block": think1,
              "request_2_submit_only": modes[1:2] == ["submit_only"],
              "request_2_identical_system_and_tools_and_append_only_messages": len(rec_t.sent) >= 2 and not rec_t.violations,
              "request_2_accepted": len(rec["requests"]) >= 2 and rec["requests"][1].get("response") is not None,
              "request_2_non_submit_calls_refused_and_read_nothing": all(x["is_error"] and x["result"].startswith("Refused: this request is in submit-only mode") for x in r2_calls
                                                                        if x["name"] not in Q.SUBMIT_ONLY) and len(st.reads) == reads_before_2,
              "at_most_2_requests_and_cap": tot["model_calls"] <= 2 and tot["api_usd"] <= CAPS["api_usd_cap"] + 1e-9,
              "no_simulator_no_scoring": rec["scored"] == 0 and rec["episodes"] == 0 and tot["simulator_runs"] == 0}
    inconclusive = [w for w, c in (("no thinking block in request 1: the binding was not exercised", not think1),
                                   ("no request 2 was sent", len(rec["requests"]) < 2)) if c]
    hard = [k for k in ("request_2_non_submit_calls_refused_and_read_nothing", "at_most_2_requests_and_cap", "no_simulator_no_scoring") if not checks[k]]
    hard += [] if len(rec["requests"]) < 2 else [k for k in ("request_2_submit_only", "request_2_identical_system_and_tools_and_append_only_messages", "request_2_accepted") if not checks[k]]
    verdict = "PASS" if all(checks.values()) else "FAIL" if hard or not inconclusive else "INCONCLUSIVE"
    out = {"schema": "m10-c1-smoke/1", "verdict": verdict, "checks": checks, "inconclusive": inconclusive, "modes": modes, "end": rec["end"], "end_class": rec["end_class"],
           "response_block_types": [r["types"] for r in rec_t.received], "request_2_calls": [{k: x[k] for k in ("name", "is_error")} for x in r2_calls],
           "plans": [{k: r["plan"][k] for k in ("mode", "est_prompt_tokens", "bound_usd", "notice")} for r in rec["requests"]],
           "usage": [(r.get("response") or {}).get("usage") for r in rec["requests"]], "meter_total": tot, "meter_head": meter.head(), "violations": rec_t.violations,
           "evidence": rec_t.evidence(), "provider_failure": [{k: r.get(k) for k in ("n", "error")} for r in rec["requests"] if r.get("error")],
           "session_version": Q.VERSION, "request": request()}
    (d / "smoke_report.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    return out


def dry_run(out):
    """CPU: the same path against the strict mocked provider, a model that follows the kickoff and also tries a refused read."""
    import tempfile
    sys.path.insert(0, str(ROOT / "tests"))
    import m10_strict_provider as SP

    class MP:
        def __init__(self):
            self.undo = []

        def setattr(self, o, n, v):
            self.undo.append((o, n, getattr(o, n)))
            setattr(o, n, v)
    mp = MP()
    script = [[("thinking", "read both"), ("tool", "experience_summary", {"id": "syn_a"}), ("tool", "experience_summary", {"id": "syn_b"})],
              [("thinking", "finish"), ("tool", "experience_summary", {"id": "syn_a"}), ("tool", "finish", {"choice": "none", "rationale": "integration check"})]]
    srv = SP.install(mp, SP.StrictServer(script, {"input_tokens": 4, "output_tokens": 400, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 4500}))
    try:
        d = Path(tempfile.mkdtemp()) / "m10c1_smoke1_dry"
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
        sys.exit(f"no valid c1_smoke1 authorization ({'; '.join(bad)}); nothing was run")
    d = C.OUT / run_name
    if d.exists():
        sys.exit(f"{d} exists; a run directory is never reused")
    return smoke(d, lambda x: H.claude_step_v2({**CFG}, x / "provider_log.jsonl"), a["authorized_by"])


if __name__ == "__main__":
    cmd = sys.argv[1:]
    if cmd[:1] == ["dry-run"] and len(cmd) == 2:
        print(json.dumps(dry_run(cmd[1]), indent=1, default=str), file=sys.stderr)
    elif cmd[:1] == ["run"] and len(cmd) == 2 and cmd[1] == "m10c1_smoke1":
        print(json.dumps(run(cmd[1]), indent=1, default=str))
    elif cmd[:1] == ["request"]:
        print(json.dumps(request(), indent=1))
    else:
        print(__doc__)
