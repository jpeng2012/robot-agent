#!/usr/bin/env python3
"""SCALE001-M10 C1 stage c1_comp2, run m10c1_comp2: execution feedback (E) against execution plus structured verification (V)
(user turns 35, 36). IMPLEMENTED, NOT RUN: run() needs the user's written authorization record. Quarantined like m10c1_comp1,
whose runner (m10_comp.py) stays byte-identical; its task, data, sandbox tools and token estimate are reused.

Three pairs. Each: one request writes the common component w1 (nothing executed); then two separate conversations revise w1.
Both have the SAME prompt, tools and limits: run_component with any test code the agent writes, and an automatic run of every
version on the development frames. In V only, the harness adds a structured consistency report (image noise, pose to pose).
Protocol: docs/scale001/m10/c1/comp2/protocol.json.

Protocol correction (m10c1_comp1 session 3): every result is tracked as generated -> appended -> dispatched -> received, and is
received only when the provider ACCEPTED a later request that carries it. A version can be revised or submitted only after its
report was received. The scorer (m10_comp2_score) is never imported.

  .venv/bin/python m10_comp2.py manifest | feasibility | run"""
import base64
import json
import math
import sys
import time
from pathlib import Path

import acquisition_budget_v2 as BV
import m10_comp as K
import m10_comp_tools as T

ROOT = Path(__file__).resolve().parent
DOCS, OUT = ROOT / "docs/scale001/m10/c1/comp2", K.OUT
STAGE, RUN = "c1_comp2", "m10c1_comp2"
AUTH = DOCS / "m10c1_comp2_authorization.json"
ORDER = (("E", "V"), ("V", "E"), ("E", "V"))
CAPS = {"pairs": 3, "common_usd_cap": 0.12, "branch_usd_cap": 0.44, "api_usd_cap": 3.0, "common_requests_cap": 1, "branch_requests_cap": 8, "model_requests_cap": 51, "simulator_runs_cap": 0,
        "gpu_h_cap": 0, "cpu_h_cap": 1.0, "storage_mb_cap": 20, "training": False, "downloads": 0}
CFG = {**K.CFG, "max_tokens": 4000, "max_requests": CAPS["model_requests_cap"]}
MAX_WRITES, RUNS_PER_REPLY, RUN_CHARS, IMAGES, SANDBOX_S = 4, 3, 6000, 2, 120                # the same in E and V; SANDBOX_S covers the agent's own runs
AUTO_S, NOISE_SD, NOISE_TRIALS = 20.0, 3, 2                                                    # the automatic run and the structured report, each

_T = {t["name"]: t for t in K.TOOLS}
COMMON_TOOLS = [_T["write_component"]]
TOOLS = [_T["run_component"], _T["write_component"], {**_T["submit_component"], "description": "Submit a stored version as your final one and end the session."}]

_COMPONENT = K.SYSTEM[K.SYSTEM.index("THE COMPONENT"):]
COMMON_SYSTEM = """You write a small software component. You have no robot and no simulator.
Your only reply must call write_component once with the complete source (under about 150 lines; the reply is at most 4,000 tokens including your reasoning). Nothing is executed before it is frozen.

""" + _COMPONENT
SYSTEM = """You revise and check a small software component. You have no robot and no simulator: only recorded observations, a sandbox and the tools below.

HOW THE SESSION WORKS (at most 8 replies from you; each reply is at most 4,000 tokens including your reasoning, and a cut-off call is lost)
You start from the component w1 below, written without executing anything. You may write up to 4 revisions (w2 to w5), one per reply.
Every version is run automatically on the recorded observations and the report comes with it. run_component additionally runs any test you want to write, on any version, whenever you like.
You can revise or submit a version only after you have READ its report, which reaches you with the next message: submit in a later reply than the one that writes or runs something.
Finish with submit_component. If the session ends before that (8 replies, or the cost limit), the latest version whose report you received is taken.
The final version is assessed later on observations you never see. Nothing about that assessment is reported to you, and no tool knows the correct answer. Agreement between results is not proof of accuracy.
Tool calls in one reply run in order. At most 3 run_component calls per reply; returned text and images are limited.

""" + _COMPONENT


def bound(tokens):
    return round(BV.request_bound_usd(CFG["model"], tokens, CFG["max_tokens"], CFG["ttl"]), 6)


def branch_message(src, report):
    return K.first_message() + [{"type": "text", "text": "The recorded observations are r01/a, r01/b, r01/c to r14/a, r14/b, r14/c.\n\nw1, your starting component:\n" + src + "\n\n" + report}]


# ------------------------------------------------------------------ automatic feedback
RECORDS = [f"r{k:02d}" for k in range(1, 15)]
IN_GRIPPER = "def quantity(out, obs): return tcp_rotation(obs['eef_pose']).T @ np.array(out['axis'], float)"


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def execution_report(tools, v):
    """Both branches: what the version returns on frames a and c of every record. Nothing is judged."""
    use = [f"{r}/{f}" for r in RECORDS for f in "ac"]
    d = T.parse(tools.worker(tools.dir, [T.cell("call", tools.source(v), tools.helpers, tools.items, use)], AUTO_S)[0])
    lines = []
    for e in d["outputs"][:len(use)] if isinstance(d.get("outputs"), list) else []:
        o = e.get("out") if isinstance(e, dict) else None
        a, s = (o.get("axis"), o.get("sigma_deg")) if isinstance(o, dict) else (None, None)
        what = f"axis [{', '.join(f'{x:.4f}' for x in a)}] sigma {f'{s:.2f}' if _num(s) else 'none'}" if isinstance(a, list) and len(a) == 3 and all(map(_num, a)) else "abstained" if isinstance(o, dict) and a is None else f"failed: {str((e or {}).get('error', 'invalid output') if isinstance(e, dict) else e)[:100]}"
        lines.append(f"{use[len(lines)]} {what}")
    return f"Automatic run of {v}:\n" + ("\n".join(lines) or f"no result ({str(d.get('error'))[:200]})")


def verification_report(tools, v):
    """Branch V only: structured consistency of the version, median and worst case apart. No pass mark, no accuracy, no calibration."""
    key = {"output": "axis", "metric": "angle_deg"}
    checks = [{"check": "perturb", "items": [r + "/a"], "noise_sd": NOISE_SD, "trials": NOISE_TRIALS, **key} for r in RECORDS] + [{"check": "invariance", "groups": [[r + "/a", r + "/c"]], "code": IN_GRIPPER, **key} for r in RECORDS]
    d = T.parse(tools.worker(tools.dir, [T.cell("verify", tools.source(v), tools.helpers, tools.items, [], f"_CHECKS={checks!r}\n")], AUTO_S)[0])
    res = d.get("results") if isinstance(d.get("results"), list) and len(d["results"]) == len(checks) else [{}] * len(checks)

    def line(rows):
        got = sorted(((x, r) for x, r in ((((c.get("difference") or {}).get("max") if isinstance(c, dict) and isinstance(c.get("difference"), dict) else None), r) for c, r in zip(rows, RECORDS)) if _num(x)), reverse=True)
        if not got:
            return f"not measurable ({str(d.get('error') or 'the component gave no value')[:200]})"
        m = [x for x, _ in got]
        return f"median {(m[(len(m) - 1) // 2] + m[len(m) // 2]) / 2:.2f} degrees; WORST CASE {m[0]:.2f} degrees; largest: " + ", ".join(f"{r} {x:.2f}" for x, r in got[:4]) + f" ({len(got)} of 14 records)"
    return (f"Structured verification of {v} (consistency only: it cannot show accuracy, and a constant error passes):\n"
            f"image noise (sd {NOISE_SD} grey levels, frame a, larger of {NOISE_TRIALS} trials): change of the axis, {line(res[:14])}\n"
            f"pose to pose (frame a against c, axis in the gripper frame, assuming the peg does not move in the grip): {line(res[14:])}")


def report(tools, kind, v):
    return execution_report(tools, v) + ("\n\n" + verification_report(tools, v) if kind == "V" else "")


class Conversation:
    """One provider conversation in its own directory. step(system, messages, tools, plan) -> response."""

    def __init__(self, out_dir, step, system, tool_defs, message, requests_cap, usd_cap, ledger=()):
        self.dir, self.step, self.system, self.tool_defs, self.message = Path(out_dir), step, system, tool_defs, message
        self.cap_n, self.cap_usd = requests_cap, usd_cap
        self.dir.mkdir(parents=True)
        self.requests, self.ledger, self.cost, self.billing_halt, self.done = [], list(ledger), 0.0, None, False

    def log(self, **kw):
        with open(self.dir / "journal.jsonl", "a") as f:
            f.write(json.dumps({"t": round(time.time(), 3), **kw}, default=str) + "\n")

    def converse(self):
        """-> why it ended. answer(calls, response, last) returns the tool results of one response."""
        messages, toks = [{"role": "user", "content": self.message}], K.content_tokens([{"system": self.system, "tools": self.tool_defs}, *self.message])
        while True:
            n = len(self.requests) + 1
            plan = {"max_tokens": CFG["max_tokens"], "ttl": CFG["ttl"], "bound_usd": bound(toks), "est_prompt_tokens": toks}
            if n > self.cap_n:
                return "request ceiling"
            if self.cost + plan["bound_usd"] > self.cap_usd:
                return "budget: the next request's bound does not fit"
            if n > 1:
                messages[-1]["content"].append({"type": "text", "text": f"[reply {n} of at most {self.cap_n}]" + (" THIS IS YOUR LAST REPLY: only submit_component is accepted." if n == self.cap_n else "")})
            req = {"n": n, "plan": plan, "t_start": round(time.time(), 3)}
            self.requests.append(req)
            sent = [f for f in self.ledger if f["appended"] and not f["dispatched"]]
            for f in sent:
                f["dispatched"] = n
            try:
                r = self.step(self.system, messages, self.tool_defs, plan)
            except BaseException as e:
                import m8_meter as MT
                refused = isinstance(e, MT.Refused)
                if refused:                                               # nothing left this machine
                    for f in sent:
                        f["dispatched"] = None
                self.cost += 0 if refused else plan["bound_usd"]
                req["error"] = type(e).__name__
                if not isinstance(e, Exception):
                    raise
                return "the meter refused; nothing was sent" if refused else f"provider failure ({type(e).__name__}), charged at its bound"
            for f in self.ledger:                                         # an accepted request: whatever it carried has been received
                if f["dispatched"] == n:
                    f["received"] = n
            u = r.usage.model_dump()
            cost, why = BV.usage_cost_v2(CFG["model"], u)
            self.cost += plan["bound_usd"] if cost is None else cost
            billed = sum(u.get(k) or 0 for k in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"))
            req["response"] = {"stop_reason": r.stop_reason, "usage": u, "charged_usd": cost, "unpriced": why, "billed_prompt_tokens": billed, "above_token_estimate": billed > toks}
            calls = [b for b in r.content if b.type == "tool_use"]
            self.log(kind="assistant", request=n, stop_reason=r.stop_reason, text=[b.text for b in r.content if b.type == "text"], tools=[b.name for b in calls])
            if cost is None or cost > plan["bound_usd"] + 1e-9:
                self.billing_halt = "billing halt: unpriced usage or a charge above its bound"
                return self.billing_halt
            if r.stop_reason == "refusal" or not any(b.type in ("text", "tool_use") for b in r.content):
                return f"model stopped ({r.stop_reason})"
            new = self.answer(calls, r, n) if calls else [{"type": "text", "text": "Please answer with a tool call."}]
            if self.done:
                return "submitted"
            for f in self.ledger:
                f["appended"] = f["appended"] or n + 1                    # the position (request) its tool result was put in
            messages += [{"role": "assistant", "content": r.content}, {"role": "user", "content": new}]
            toks = billed + u["output_tokens"] + K.content_tokens(new)

    def record(self, name, **kw):
        rec = {**kw, "requests": self.requests, "feedback": self.ledger, "cost_usd": round(self.cost, 6), "billing_halt": self.billing_halt, "stage": STAGE, "promotion_eligible": False}
        (self.dir / name).write_text(json.dumps(rec, indent=1, default=str) + "\n")
        return rec


class Common(Conversation):
    """One request: the common initial component."""

    def __init__(self, out_dir, step):
        super().__init__(out_dir, step, COMMON_SYSTEM, COMMON_TOOLS, K.first_message(), CAPS["common_requests_cap"], CAPS["common_usd_cap"])
        self.src = None

    def answer(self, calls, r, n):
        b = calls[0]
        cut = r.stop_reason == "max_tokens" and len(calls) == 1
        if b.name == "write_component" and not cut:
            try:
                self.src = T.Tools(K.DATA / "dev", [], "").write((b.input or {}).get("code") or "")["src"]
                (self.dir / "w1.py").write_text(self.src)
            except T.ToolError as e:
                self.log(kind="refused", text=str(e))
        self.done = self.src is not None
        return [{"type": "text", "text": "Not stored."}]

    def run(self):
        end = self.converse()
        self.record("common_record.json", end=end, sha256=self.src and K.sha(self.src))
        return self.src


class Branch(Conversation):
    """One revision branch (kind "E" or "V") of a frozen common component."""

    def __init__(self, out_dir, step, kind, src, tools):
        tools.write(src)
        rep = report(tools, kind, "w1")
        super().__init__(out_dir, step, SYSTEM, TOOLS, branch_message(src, rep), CAPS["branch_requests_cap"], CAPS["branch_usd_cap"], [self.feedback("report", "w1", 0, rep, 1, appended=1)])
        self.kind, self.tools, self.final, self.submitted, self.sandbox_s = kind, tools, None, False, 0.0
        (self.dir / "w1.py").write_text(src)
        self.log(kind="report", version="w1", text=rep)

    @staticmethod
    def feedback(tool, v, n, text, k, appended=None):
        return {"id": k, "tool": tool, "version": v, "chars": len(text), "generated": n, "appended": appended, "dispatched": None, "received": None}

    def ready(self, v):
        return any(f["version"] == v and f["tool"] == "report" and f["received"] for f in self.ledger)

    def call(self, b, a, ctx, n):
        t, last = self.tools, n == self.cap_n
        try:
            if b.name not in {x["name"] for x in self.tool_defs}:
                return "Unknown tool.", [], True
            if b.name == "submit_component":
                v = a.get("version")
                t.source(v)
                if not self.ready(v):
                    return f"Refused: the report on {v} was produced in this same reply and has not reached you yet. Read it, then submit in a later reply.", [], True
                if ctx["executes"] and not last:
                    return "Refused: this reply also requests results that have not reached you yet. Read them, then submit in a later reply.", [], True
                self.final, self.submitted, self.done = v, True, True
                return "Submitted.", [], False
            if last:
                return "Not run: this was the last reply; only submit_component is accepted.", [], True
            if b.name == "write_component":
                cur = t.versions[-1]["version"]
                if len(t.versions) > MAX_WRITES:
                    return f"Refused: you have written all {MAX_WRITES} revisions; submit a version.", [], True
                if not self.ready(cur):
                    return f"Refused: one revision per reply; the report on {cur} has not reached you yet.", [], True
                v = t.write(a.get("code"), a.get("base"), a.get("edits"))["version"]
                (self.dir / f"{v}.py").write_text(t.source(v))
                rep = report(t, self.kind, v)
                self.ledger.append(self.feedback("report", v, n, rep, len(self.ledger) + 1))
                return f"Stored as {v}.\n\n{rep}", [], False
            ctx["runs"] += 1
            if ctx["runs"] > RUNS_PER_REPLY or self.sandbox_s >= SANDBOX_S:
                return "Not run: the execution limit is used up.", [], True
            t0 = time.time()
            try:
                text, imgs = t.run(a.get("version"), a.get("test_code"), a.get("items"))
            finally:
                self.sandbox_s += time.time() - t0
            self.ledger.append(self.feedback("run_component", a.get("version"), n, text, len(self.ledger) + 1))
            return text, imgs, False
        except T.ToolError as e:
            return f"Refused: {e}", [], True

    def answer(self, calls, r, n):
        ctx = {"executes": any(b.name in ("run_component", "write_component") for b in calls), "runs": 0}
        blocks, left, pics = [], RUN_CHARS, IMAGES
        for i, b in enumerate(calls):
            if r.stop_reason == "max_tokens" and i == len(calls) - 1:
                text, imgs, err = "Your reply was cut off at the output limit during this call; it was not run and nothing was stored.", [], True
            else:
                text, imgs, err = self.call(b, b.input if isinstance(b.input, dict) else {}, ctx, n)
            if b.name == "run_component":
                k = max(left, 200)
                text = text if len(text) <= k else text[:k] + "\n[cut: this reply's text limit]"
                left -= len(text)
            content = [{"type": "text", "text": text}]
            for label, jpg in imgs[:pics]:
                pics -= 1
                content += [{"type": "text", "text": f"image: {label}"}, {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": base64.b64encode(jpg).decode()}}]
            blocks.append({"type": "tool_result", "tool_use_id": b.id, "content": content, **({"is_error": True} if err else {})})
            self.log(kind="tool", request=n, name=b.name, input=b.input, text=text, images=len(imgs), error=err)
            if self.done:
                break
        return blocks

    def account(self):
        """The development opportunity this branch actually had."""
        got = [f for f in self.ledger if f["received"]]
        ok = [q["response"] for q in self.requests if "response" in q]
        return {"requests_sent": len(self.requests), "requests_accepted": len(ok), "revisions": len(self.tools.versions) - 1, "reports_generated": sum(f["tool"] == "report" for f in self.ledger),
                "reports_received": sum(f["tool"] == "report" for f in got), "agent_tests_generated": sum(f["tool"] == "run_component" for f in self.ledger), "agent_tests_received": sum(f["tool"] == "run_component" for f in got),
                "output_tok": sum(x["usage"]["output_tokens"] for x in ok), "usd": round(self.cost, 6)}

    def run(self):
        end = "interrupted"
        try:
            end = self.converse()
        finally:
            if self.final is None:
                self.final = next((v["version"] for v in reversed(self.tools.versions) if self.ready(v["version"])), None)
            rec = self.record("branch_record.json", kind=self.kind, end=end, valid=self.final is not None, submitted=self.submitted, final=self.final, sandbox_s=round(self.sandbox_s, 1),
                              budget_bound=end.startswith("budget"), account=self.account(), versions=[{k: v[k] for k in ("version", "sha256")} for v in self.tools.versions])
        return rec


# ------------------------------------------------------------------ budget, manifest, authorization, run
def _first():
    return K.content_tokens([{"system": SYSTEM, "tools": TOOLS}, *branch_message("x" * 2500, "x" * 2600)])


def replay(prompt0, out, results):
    """Requests one branch completes inside its cap if every reply has `out` output and `results` new result tokens. Estimates are 1.4 times the billed new tokens (text at 1.5 characters per token)."""
    P, spent, billed, toks, n = BV.PRICES_V2[CFG["model"]], 0.0, 0, _first(), 0
    prompt = prompt0
    while n < CAPS["branch_requests_cap"] and spent + bound(toks) <= CAPS["branch_usd_cap"]:
        n += 1
        spent += (billed * P["cache_read"] + (prompt - billed) * P["cache_write_5m"] + out * P["output"]) / 1e6
        toks, billed, prompt = prompt + out + math.ceil(1.4 * results) + K.WRAP_TOKENS, prompt, prompt + out + results
    return {"requests": n, "branch_usd": round(spent, 4), "all_six_branches_usd": round(6 * spent, 3)}


def feasibility():
    first = _first()
    grow = CFG["max_tokens"] + math.ceil((RUN_CHARS * 1.1 + 2600 + 2500) / K.CPT) + IMAGES * K.IMG_TOKENS + K.WRAP_TOKENS
    c = K.content_tokens([{"system": COMMON_SYSTEM, "tools": COMMON_TOOLS}, *K.first_message()])
    w, p = [], first
    while len(w) < CAPS["branch_requests_cap"] and sum(w) + bound(p) <= CAPS["branch_usd_cap"]:
        w.append(bound(p))
        p += grow
    return {"nominal_ceiling_usd": round(CAPS["pairs"] * (CAPS["common_usd_cap"] + 2 * CAPS["branch_usd_cap"]), 4), "common_request_bound_usd": bound(c), "first_branch_request_bound_usd": bound(first),
            "guaranteed_branch_requests_worst_case": len(w), "worst_case_usd": w,
            "profiles": {"m10c1_comp1 average output, 900 result tokens (average there 630)": replay(4800, 1150, 900), "1.5 times that": replay(4800, 1725, 1350), "2 times that": replay(4800, 2300, 1800)}}


def manifest():
    mods = ["m10_comp2.py", "m10_comp2_score.py", "m10_comp.py", "m10_comp_tools.py", "m10_comp_worker.py", "m10_comp_data.py", "m10_comp_score.py", "m10_c1.py", "m8_meter.py", "acquisition_harness_v2.py",
            "acquisition_budget_v2.py", "scale001_m3_runtime.py", "scale001_m3_cap_child.py", "src/robot_agent/code_sandbox.py"]
    docs = {"dev_manifest.json": K.DOCS, "withheld_manifest.json": K.DOCS, "scoring_freeze.json": DOCS, "protocol.json": DOCS}
    return json.loads(json.dumps({"stage": STAGE, "run": RUN, "modules_sha256": {m: K.fsha(ROOT / m) for m in mods}, "documents_sha256": {d: K.fsha(p / d) for d, p in docs.items()},
                                  "prompts_sha256": K.sha(json.dumps([COMMON_SYSTEM, COMMON_TOOLS, SYSTEM, TOOLS, K.HELPERS, K.first_message()], sort_keys=True)), "cfg": CFG, "caps": CAPS, "order": ORDER,
                                  "limits": {"writes": MAX_WRITES, "runs_per_reply": RUNS_PER_REPLY, "run_chars": RUN_CHARS, "images": IMAGES, "sandbox_s": SANDBOX_S, "auto_s": AUTO_S, "noise_sd": NOISE_SD, "noise_trials": NOISE_TRIALS},
                                  "tool_limits": T.LIMITS, "quarantine_root": "external/scale001/out/m10c1_comp/runs"}))


def authorization_refusal(a):
    want = {**CAPS, "stage": STAGE, "run": RUN, "promotion_eligible": False, "launch_manifest": manifest()}
    bad = [k for k, v in want.items() if a.get(k) != v]
    if a.get("authorized") is not True or "user" not in str(a.get("authorized_by", "")) or not a.get("prices_verified_on"):
        bad.append("authorized, authorized_by, prices_verified_on")
    return bad


def run(transport=None):
    """The paid experiment. Every check precedes the run directory. transport is for the CPU tests; the CLI passes none."""
    import acquisition_harness_v2 as H
    import m10_c1 as C
    import m8_meter as MT
    if not AUTH.exists():
        sys.exit("no c1_comp2 authorization record; nothing was run")
    a, d = json.loads(AUTH.read_text()), OUT / RUN
    bad = authorization_refusal(a) + K.data_refusal()
    if bad:
        sys.exit(f"no valid c1_comp2 authorization or data ({'; '.join(bad)}); nothing was run")
    if d.exists():
        sys.exit(f"{d} exists; a run directory is never reused")
    d.mkdir(parents=True)
    (d / "QUARANTINE.json").write_text(json.dumps({"stage": STAGE, "task_selected_from_oracle_assisted_evidence": True, "promotion_eligible": False, "agent_store_eligible": False}, indent=1) + "\n")
    (d / "launch_manifest.json").write_text(json.dumps(a["launch_manifest"], indent=1) + "\n")
    meter = MT.Meter(d / "api_meter.jsonl", {"authorized_by": a["authorized_by"], "api_usd": CAPS["api_usd_cap"], "gpu_h": 0.0, "simulator_runs": 0}, disk_paths=[d])
    step = C.acq_step(meter, CFG, transport or H.claude_step_v2(CFG, d / "provider_log.jsonl"))
    pairs, end = [], "complete"
    try:
        for k, order in enumerate(ORDER, 1):
            c = Common(d / f"pair_{k}/common", step)
            src = c.run()
            row = {"pair": k, "order": order, "common_sha256": src and K.sha(src), "branches": {}}
            pairs.append(row)
            halt = c.billing_halt
            for b in order if src and not halt else ():
                r = Branch(d / f"pair_{k}/{b}", step, b, src, T.Tools(K.DATA / "dev", K.dev_index(), K.HELPERS)).run()
                row["branches"][b] = {x: r[x] for x in ("end", "valid", "submitted", "final", "budget_bound", "cost_usd", "account")}
                halt = r["billing_halt"]
                if halt:
                    break
            if halt:
                end = "billing halt"
                break
    except BaseException as e:
        end = f"interrupted ({type(e).__name__})"
        raise
    finally:
        out = {"stage": STAGE, "run": RUN, "end": end, "promotion_eligible": False, "pairs": pairs, "api_meter_total": meter.since(0), "api_meter_head": meter.head()}
        (d / "run_record.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    return out


if __name__ == "__main__":
    f = {"manifest": manifest, "feasibility": feasibility, "run": run}.get((sys.argv[1:] or [""])[0])
    print(json.dumps(f(), indent=1, default=str) if f else __doc__)
