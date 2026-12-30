#!/usr/bin/env python3
"""Acquisition harness, version 2 (approved for implementation 2026-12-08; prospective methodology; CPU tests only).
A versioned successor to the frozen acquisition harness (scale001_m4a1_coder + acquisition_autoscore and the backend
classes built on them). Every frozen file is imported and unchanged. The successor is a mixin placed IN FRONT of a
frozen harness class, so the backend's task text, tools, host, scoring and selection stay what they were:

    harness_v2(H.harness_class("insert"))       insertion (M9 successors)
    harness_v2(m6_cloth.harness()["ClothAutoScore"])   cloth (M6-A0 successors)

What changes (acquisition_budget_v2, version acquisition-budget/2.1):
  cost guard     every request bound is COLD: the whole estimated prompt at the 1-hour cache-write rate plus the full
                 output limit. Cache age from the previous request's START is recorded, never trusted.
  output limit   one frozen value (cfg max_tokens) goes to the guard, the meter's reservation and the request.
  cache          1-hour prompt cache (top-level cache_control with ttl "1h"); both write durations are priced.
  post-score     a save that would be scored (and an explicit score) is refused, before anything is saved or scored,
  reservation    when the session could not then pay the cold bound of the request that carries the feedback.
  analysis       run_python and check_program share the per-cycle allowance (max_analysis_per_cycle); once it is
  allowance      used, at most VALIDATION_CHECKS further check_program calls validate code before the next save.
                 save_program's own pre-checks are not counted (they are the essential validation path).
  exposure       every valid score's feedback is followed through four stages: generated (a valid score result was
                 returned to the harness), appended (its tool result entered the conversation), dispatched (a model
                 request containing it was sent), processed (that request returned a response).
  accounting     provider usage priced with usage_cost_v2; anything unpriced or a failed request is charged at its
                 bound; reconcile() checks responses, ledger, reservations, the harness's own total and the limits.
What does NOT change: model, effort, thinking, task text (except the sentences on the changed rules), tools (except
check_program's description), feedback content, score counts, save cap, selection, safety rule, hosts."""
import hashlib
import json
import math
import time
from pathlib import Path

import acquisition_autoscore as AS
import acquisition_budget_v2 as BV
import ag001_coder as C1
import m8_meter as MT
import scale001_m3_coder as M3
import scale001_m4a1_coder as A1

VERSION = "acquisition-harness/2"
TTL = "1h"
VALIDATION_CHECKS = 2                                   # check_program calls allowed per cycle after the shared allowance is used
RESULT_CHARS = {"score": 2 * (AS.FEEDBACK_CHARS + 2000), "other": 2 * (8000 + 600)}   # characters a tool result can add (x2: JSON escaping in the estimate)
STATUS_CHARS = 400

CYCLE_V2 = (("It is free and needs no simulator; use it to debug.",
             "It needs no simulator and costs no score, but it counts against the analysis allowance below."),
            ("run_python calls are allowed between saved versions; after that run_python is refused until you save a version.",
             "analysis calls (run_python and check_program together) are allowed between saved versions; after that run_python is refused and at most "
             f"{VALIDATION_CHECKS} further check_program calls are allowed to validate code before you save it. A save that would be scored is refused "
             "(nothing saved, nothing scored) when the session's remaining budget could not pay for the model request that carries the score; the budget "
             "guard never assumes a prompt-cache hit."))
CHECK_DESCRIPTION = ("No simulator, no score: run candidate code (it does NOT have to be saved) in the capability sandbox on one evidence case: reset(history), then the first "
                     "step(trigger observation). The returned chunk is validated exactly as at run time. Counts against the analysis allowance shared with run_python. "
                     "Returns stage, status, your evidence string, chunk length, violations, timings and your last prints.")
TOOLS = [dict(t, description=CHECK_DESCRIPTION) if t["name"] == "check_program" else t for t in A1.TOOLS]


def full_usage(r):
    """The provider's usage object as a dict (all categories, including the cache-write breakdown)."""
    u = getattr(r, "usage", None)
    if hasattr(u, "model_dump"):
        return u.model_dump()
    return {k: v for k, v in vars(u).items()} if u is not None else {}


def result_tokens_bound(names):
    """Upper estimate of the tokens the results of these tool calls can add to the next request."""
    return sum(BV.tokens_for_chars(RESULT_CHARS["score" if n in ("save_program", "score_program") else "other"] + STATUS_CHARS)
               + (4 * M3.IMG_TOKENS if n == "run_python" else 0) for n in names)


class V2Mixin:
    """Put in front of a frozen AutoScore harness class (see harness_v2). Needs cfg max_tokens, max_cost_usd, model."""
    V2_TTL, V2_VALIDATION_CHECKS = TTL, VALIDATION_CHECKS

    # ------------------------------------------------------------------ text
    def system(self):
        text = super().system()
        for a, b in CYCLE_V2:
            assert a in text, "the A1 cycle text changed; the version-2 rule sentences no longer apply"
            text = text.replace(a, b)
        return text

    def status(self):
        c = self.cfg
        left = max(0, c["max_analysis_per_cycle"] - self.analysis_in_cycle)
        return (f"\n[status: turn {self.turns}/{c['max_turns']} | saved {len(self.versions)}/{c['max_saves']} | scores {self.score_calls}/{c['max_score_calls']} | "
                f"est. ${self.cost:.2f} of ${c['max_cost_usd']:.2f} | analysis calls left before the next save {left}"
                f"{'' if left else f' | validation checks left {self.V2_VALIDATION_CHECKS - self.v2_validation_used}'}]")

    # ------------------------------------------------------------------ tools
    def _v2_reserve_ok(self, name):
        """The post-score reservation: may a score start now?"""
        system, messages, results, remaining = self._v2_ctx
        toks = M3.cost_bound(self.cfg, system, messages + [{"role": "user", "content": results}], TOOLS, None)[1]
        p = BV.post_score_plan(self.cfg["model"], self.cfg["max_cost_usd"], self.cost, toks, result_tokens_bound([name] + remaining), self.cfg["max_tokens"], self.V2_TTL)
        self.v2_reservations.append({"turn": self.turns, "tool": name, **p})
        return p

    def tool(self, name, args):
        if name == "run_python" and self.analysis_in_cycle >= self.cfg["max_analysis_per_cycle"]:
            self.counts["run_python_refused"] = self.counts.get("run_python_refused", 0) + 1
            return (f"Refused: {self.cfg['max_analysis_per_cycle']} analysis calls (run_python and check_program) since your last saved version. Save a version "
                    f"(pre-checked, then scored automatically); until then at most {self.V2_VALIDATION_CHECKS - self.v2_validation_used} check_program calls remain for validation."), True
        if name == "check_program":
            if self.analysis_in_cycle < self.cfg["max_analysis_per_cycle"]:
                self.analysis_in_cycle += 1
            elif self.v2_validation_used < self.V2_VALIDATION_CHECKS:
                self.v2_validation_used += 1
            else:
                self.counts["check_program_refused"] = self.counts.get("check_program_refused", 0) + 1
                return (f"Refused: the analysis allowance and the {self.V2_VALIDATION_CHECKS} validation checks of this cycle are used. Save a version "
                        "(save_program runs its own pre-checks)."), True
        before_scores, before_versions = self.score_calls, len(self.versions)
        if name in ("save_program", "score_program") and self.score_calls < self.cfg["max_score_calls"]:      # a score could start
            p = self._v2_reserve_ok(name)
            if not p["allowed"]:
                self.counts["refused_post_score_reservation"] = self.counts.get("refused_post_score_reservation", 0) + 1
                return (f"Not saved and not scored (nothing charged): after a score the session could not pay for the request that carries it "
                        f"(${p['spent_usd']:.2f} spent + ${p['reserved_for_the_feedback_request_usd']:.2f} cold bound > ${p['cap_usd']:.2f}). Finish the session."), True
        out, err = super().tool(name, args)
        if len(self.versions) > before_versions:
            self.v2_validation_used = 0                                   # a new cycle (A1 resets analysis_in_cycle on a successful save)
        if self.score_calls > before_scores:
            v = self.versions[-1] if self.versions else None
            valid = not err if name == "score_program" else bool(v and v.get("auto_score") and "error" not in v["auto_score"])
            self.v2_feedback.append({"id": len(self.v2_feedback) + 1, "score_call": self.score_calls, "version": v and v["version"], "tool": name, "turn": self.turns,
                                     "valid_score": valid, "generated": valid, "appended": None, "dispatched": None, "processed": None})
            self._v2_new.append(self.v2_feedback[-1])
        return out, err

    # ------------------------------------------------------------------ loop
    def autonomous(self):                                                # AS.AutoScore.autonomous's wrapper around the version-2 loop
        try:
            out = self._v2_loop()
        except BaseException as e:
            self._event("session_end", end=f"harness exception: {type(e).__name__}")
            self._journal.close()
            (self.dir / "v2_record.json").write_text(json.dumps(self.v2_record(), indent=1, default=str) + "\n")     # what was dispatched before the fault
            raise
        (self.dir / "v2_record.json").write_text(json.dumps(out["v2"], indent=1, default=str) + "\n")
        self._event("session_end", end=out.get("end"))
        self._journal.close()
        out.update(autoscore={"eval_hash": self.eval_hash, "max_saves": self.max_saves, "selection_rule": self.selection_rule,
                              "events": self.auto_events, "pool": AS.selection_pool(out.get("lineage") or self.versions, self.selection_rule)})
        (self.dir / "synthesis.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
        return out

    def _v2_loop(self):
        """A1.Synthesis.autonomous with the version-2 guard, pricing, allowance and exposure records."""
        self.v2_validation_used, self.v2_feedback, self.v2_reservations, self.v2_requests, self._v2_new = 0, [], [], [], []
        model, cap, limit = self.cfg["model"], self.cfg["max_cost_usd"], int(self.cfg["max_tokens"])
        messages = [{"role": "user", "content": "Begin. The acquisition items are listed in /evidence/index.json."}]
        end, prev_start, appended = None, None, []
        while end is None:
            end = self.over_budget()
            if end:
                break
            system = self.system()
            toks = M3.cost_bound(self.cfg, system, messages, TOOLS, None)[1]
            now = time.time()
            plan = BV.plan_request(model, cap, self.cost, toks, limit, prev_start, now, self.V2_TTL)
            self.guard_log.append({"turn": self.turns + 1, "spent": round(self.cost, 6), "bound": plan["bound_usd"], "est_prompt_tokens": plan["est_prompt_tokens"], "max_tokens": plan["max_tokens"],
                                   "cache_age_s": plan["cache_age_s"], "within_ttl": plan["within_ttl"]})
            if not plan["send"]:
                end = f"cost limit (projected, cold bound): {self.cost:.4f} spent + {plan['bound_usd']:.4f} bound > {cap}"
                break
            req = {"n": len(self.v2_requests) + 1, "t_start": round(now, 3), "plan": plan, "feedback_ids": [f["id"] for f in appended], "response": None}
            self.v2_requests.append(req)
            for f in appended:
                f["dispatched"] = req["n"]
            prev_start = now
            try:
                r = self.step(system, messages, TOOLS, plan)
            except BaseException as e:                                   # dispatched and unprocessed (or refused before its reservation)
                req["error"] = type(e).__name__
                raise
            self.turns += 1
            u = C1._usage(r)
            for k in u:
                self.usage_total[k] += u[k]
            fu = full_usage(r)
            c, why = BV.usage_cost_v2(model, fu)
            charged = plan["bound_usd"] if c is None else c               # unpriced use is charged at the bound, never zero
            self.cost += charged
            self.guard_log[-1].update(actual=round(charged, 6), unpriced=why)
            req["response"] = {"stop_reason": r.stop_reason, "id": getattr(r, "id", None), "usage": fu, "charged_usd": round(charged, 6), "unpriced": why}
            for f in appended:
                f["processed"] = req["n"]
            appended = []
            calls = [b for b in r.content if b.type == "tool_use"]
            self._record(kind="assistant", turn=self.turns, stop_reason=r.stop_reason, usage=u, cost_usd=round(charged, 6), bound_usd=plan["bound_usd"], max_tokens=plan["max_tokens"],
                         unpriced=why, text=[b.text for b in r.content if b.type == "text"], tool_calls=[{"name": b.name, "input": b.input} for b in calls])
            if r.stop_reason in ("refusal", "max_tokens") and not calls:
                end = f"model stopped: {r.stop_reason}"
                break
            messages.append({"role": "assistant", "content": r.content})
            if not calls:
                end = "the model ended its turn without finishing"
                break
            results, self._v2_new = [], []
            for i, b in enumerate(calls):
                if b.name == "finish":
                    end = "finished by the agent"
                    self._record(kind="finish", summary=str((b.input or {}).get("summary", ""))[:4000])
                    results.append({"type": "tool_result", "tool_use_id": b.id, "content": "Stopped."})
                    continue
                self._v2_ctx = (system, messages, results, [x.name for x in calls[i + 1:]])
                t0 = time.time()
                try:
                    out, is_err = self.tool(b.name, b.input if isinstance(b.input, dict) else {})
                except Exception as e:  # noqa: BLE001  (a harness fault is reported to the agent, never swallowed)
                    out, is_err = f"tool failed: {type(e).__name__}: {e}"[:400], True
                st = self.status()
                out = out + st if isinstance(out, str) else out + [{"type": "text", "text": st}]
                logged = out if isinstance(out, str) else json.dumps([x if x.get("type") != "image" else {"type": "image", "bytes_b64": len(x["source"]["data"])} for x in out])
                self._record(kind="tool", name=b.name, seconds=round(time.time() - t0, 2), is_error=is_err, result=logged[:6000])
                results.append({"type": "tool_result", "tool_use_id": b.id, "content": out, **({"is_error": True} if is_err else {})})
            messages.append({"role": "user", "content": results})
            appended = [f for f in self._v2_new if f["generated"]]
            for f in appended:
                f["appended"] = self.turns
            if self.gpu_stopped and end is None:
                end = "GPU or disk allowance for acquisition scoring reached"
        out = self._close("autonomous", end)
        out.update(guard_log=self.guard_log, score_calls=self.score_calls, lineage=self.versions, checks=self.checks, v2=self.v2_record())
        (self.dir / "synthesis.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
        return out

    def v2_record(self):
        fb = self.v2_feedback
        return {"version": VERSION, "budget_version": BV.VERSION, "ttl": self.V2_TTL, "max_tokens": int(self.cfg["max_tokens"]), "validation_checks_per_cycle": self.V2_VALIDATION_CHECKS,
                "prices_usd_per_mtok": BV.PRICES_V2[self.cfg["model"]], "cost_usd": round(self.cost, 6), "requests": self.v2_requests, "reservations": self.v2_reservations, "feedback": fb,
                "exposure": {"valid_scores": sum(f["valid_score"] for f in fb), "generated": sum(bool(f["generated"]) for f in fb), "appended": sum(f["appended"] is not None for f in fb),
                             "dispatched": sum(f["dispatched"] is not None for f in fb), "processed": sum(f["processed"] is not None for f in fb),
                             "requests_carrying_feedback": sum(bool(r["feedback_ids"]) for r in self.v2_requests),
                             "requests_carrying_feedback_and_processed": sum(bool(r["feedback_ids"]) and r["response"] is not None for r in self.v2_requests)},
                "allowance": {"max_analysis_per_cycle": self.cfg["max_analysis_per_cycle"], "run_python_refused": self.counts.get("run_python_refused", 0),
                              "check_program_refused": self.counts.get("check_program_refused", 0), "refused_post_score_reservation": self.counts.get("refused_post_score_reservation", 0)}}


def harness_v2(base):
    """The version-2 class of a frozen AutoScore harness class."""
    return type(f"V2_{base.__name__}", (V2Mixin, base), {"__doc__": f"{base.__name__} under {VERSION}."})


# ------------------------------------------------------------------ metered step and transport
def metered_step(meter, who, model, transport, kind="inner_coder_call"):
    """A version-2 model step that cannot run unreserved: reserves the plan's cold bound, sends the request with the
    plan's output limit and cache lifetime, settles from usage_cost_v2 (unpriced use or a failure: the bound)."""
    def step(system, messages, tools, plan):
        if hasattr(meter, "gate"):
            meter.gate()                                                 # CheckpointMeter: before the reservation
        rid = meter.reserve(kind, who, {"api_usd": plan["bound_usd"], "model_calls": 1})
        t = time.time()
        try:
            r = transport(system, messages, tools, plan)
        except BaseException as e:
            meter.settle(rid, "failed", note=f"request raised {type(e).__name__}; charged at the bound")
            raise
        cost, why = BV.usage_cost_v2(model, full_usage(r))
        used = C1._usage(r)
        meter.settle(rid, "ok", None if cost is None else {"api_usd": cost, "model_calls": 1, "wall_s": round(time.time() - t, 2)}, tokens=used,
                     note=None if cost is not None else f"unpriced ({'; '.join(why)[:150]}); charged at the bound")
        return r
    return step


def claude_step_v2(cfg, log):
    """m8_real.claude_step with two changes only: the output limit and the cache lifetime come from the request plan
    (max_tokens = the frozen limit; cache_control ttl "1h"), and the log row also records them and the request's start
    time. Same retry rule: only an error response before any output is repeated; a fault after that raises."""
    import anthropic
    import m8_real as R
    client = anthropic.Anthropic(timeout=cfg["request_timeout_s"], max_retries=0)

    def step(system, messages, tools, plan):
        if plan["max_tokens"] != cfg["max_tokens"]:
            raise ValueError("the request plan's output limit differs from the frozen limit")
        kw = {"tools": tools} if tools else {}
        for attempt in range(3):
            t_start = time.time()
            cm = client.messages.stream(model=cfg["model"], max_tokens=plan["max_tokens"], system=system, messages=messages, thinking={"type": "adaptive"},
                                        output_config={"effort": cfg["effort"]}, cache_control={"type": "ephemeral", "ttl": plan["ttl"]}, **kw)
            try:
                stream = cm.__enter__()
            except anthropic.APIStatusError as e:
                again = e.status_code in (429, 500, 502, 503, 529) and attempt < 2
                R._transport_error(log, e, cfg, system, attempt, "before any output", again)
                if again:
                    time.sleep(10 * (attempt + 1))
                    continue
                raise
            except BaseException as e:
                R._transport_error(log, e, cfg, system, attempt, "before any output", False)
                raise
            try:
                r = stream.get_final_message()
            except BaseException as e:
                R._transport_error(log, e, cfg, system, attempt, "after the response had started", False)
                raise
            finally:
                cm.__exit__(None, None, None)
            with open(log, "a") as f:
                f.write(json.dumps({"t": round(time.time(), 3), "t_start": round(t_start, 3), "id": r.id, "model": r.model, "requested_model": cfg["model"], "stop_reason": r.stop_reason,
                                    "refused_attempts": attempt, "max_tokens": plan["max_tokens"], "ttl": plan["ttl"], "bound_usd": plan["bound_usd"],
                                    "tools_offered": sorted(t["name"] for t in tools or []), "tools_called": [b.name for b in r.content if b.type == "tool_use"], "usage": r.usage.model_dump(),
                                    "system_sha256": hashlib.sha256(system.encode()).hexdigest() if isinstance(system, str) else None}, default=str) + "\n")
            return r
    return step


def paid_step_v2(auth_path, log):
    """step_factory for real version-2 requests: the frozen authorization check (m8_real.paid_step), then the
    version-2 transport. Refuses without the user's authorization record; reads no credential itself."""
    import m8_real as R
    _, a = R.paid_step(auth_path, log)

    def factory(cfg):
        return claude_step_v2(cfg, log)
    return factory, a


# ------------------------------------------------------------------ checkpoint and reconciliation
def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def first_call_check_v2(meter, log, cap_usd, sealed, mark=0, seen0=0, name="first_call_checkpoint.json", system_sha256=None, max_tokens=None, ttl=TTL):
    """m8_real.first_call_check with version-2 pricing (both cache durations) and two more checks: the request carried
    the frozen output limit and the 1-hour cache lifetime."""
    def check():
        rows = MT.read(meter.path)[0][mark:]
        calls = [r for r in rows if r.get("event") == "settle" and r["kind"] != "simulator_run"]
        seen = [json.loads(l) for l in Path(log).read_text().splitlines()][seen0:] if Path(log).exists() else []
        c = {"exactly_one_paid_request_settled": len(calls) == 1 and calls[0]["status"] == "ok", "provider_usage_captured_for_it": len(seen) == 1}
        out = {"version": VERSION, "ledger_row": calls[0] if calls else None, "provider": seen[0] if seen else None}
        if all(c.values()):
            row, got = calls[0], seen[0]
            cost, why = BV.usage_cost_v2(got["requested_model"], got["usage"])
            spent, total = meter.since(mark, kinds=[k for k in MT.KINDS if k != "simulator_run"])["api_usd"], meter.since(0)["api_usd"]
            c.update({"served_by_the_requested_model": str(got["model"]).startswith(got["requested_model"]), "every_usage_category_is_priced": not why,
                      "ledger_tokens_equal_provider_tokens": row.get("tokens") == {k: got["usage"].get(k) for k in MT.TOKENS},
                      "ledger_charge_equals_recomputed_cost": cost is not None and abs(row["charged"]["api_usd"] - cost) < 1e-9 and abs(spent - cost) < 1e-9,
                      "charge_within_its_reservation": row["over_bound"] == [], "no_open_reservation_and_remaining_is_cap_minus_spent": abs(meter.committed()["api_usd"] - total) < 1e-9 and total < cap_usd,
                      "tools_called_were_offered": set(got["tools_called"]) <= set(got["tools_offered"]),
                      "request_used_the_frozen_output_limit": max_tokens is not None and got.get("max_tokens") == max_tokens, "request_used_the_1h_cache": got.get("ttl") == ttl})
            out.update({"recomputed_cost_usd": cost, "unpriced": why, "remaining_usd": round(cap_usd - total, 6), "refused_attempts_before_it": got["refused_attempts"]})
            if system_sha256 is not None:
                c["request_carried_the_frozen_prompt_of_its_arm"] = got.get("system_sha256") == system_sha256
        changed = sorted(str(f) for f, h in sealed.items() if not Path(f).exists() or _sha(f) != h)
        c["trusted_files_unchanged_after_the_first_tool_use"] = not changed
        out.update({"changed_files": changed, "checks": c, "pass": all(c.values()), "t": round(time.time(), 3)})
        (Path(log).parent / name).write_text(json.dumps(out, indent=1, default=str) + "\n")
        return out
    return check


UNRESERVED = ("CheckpointFailed", "Refused")                     # raised before the meter reserved anything: no ledger row


def reconcile(meter, log, synthesis, mark=0, seen0=0, max_tokens=None, model="claude-opus-5-5"):
    """Provider responses, the ledger's model-call rows, the reservations and the harness's own record of one
    session (its synthesis.json, or v2_record.json after a fault), against each other. Every check is reported; `ok` only when all hold. Nothing is inferred as zero."""
    rows = MT.read(meter.path)[0][mark:]
    res = {r["rid"]: r for r in rows if r.get("event") == "reserve" and r["kind"] != "simulator_run"}
    st = [r for r in rows if r.get("event") == "settle" and r["kind"] != "simulator_run"]
    seen = [json.loads(l) for l in Path(log).read_text().splitlines()][seen0:] if Path(log).exists() else []
    v2 = synthesis.get("v2") or synthesis
    reqs = [q for q in v2.get("requests") or [] if q.get("error") not in UNRESERVED]
    priced = [BV.usage_cost_v2(x["requested_model"], x["usage"]) for x in seen]
    ok_rows, failed_rows = [r for r in st if r["status"] == "ok"], [r for r in st if r["status"] != "ok"]
    cats = {k: sum(int((x["usage"] or {}).get(k) or 0) for x in seen) for k in MT.TOKENS}
    cats["cache_write_5m"] = sum(int(((x["usage"] or {}).get("cache_creation") or {}).get("ephemeral_5m_input_tokens") or 0) for x in seen)
    cats["cache_write_1h"] = sum(int(((x["usage"] or {}).get("cache_creation") or {}).get("ephemeral_1h_input_tokens") or 0) for x in seen)
    charges = [r["charged"]["api_usd"] for r in ok_rows]
    expected = [c if c is not None else res[r["rid"]]["bound"]["api_usd"] for r, (c, _) in zip(ok_rows, priced)] if len(ok_rows) == len(seen) else None
    checks = {"every_reservation_settled": set(res) == {r["rid"] for r in st},
              "provider_responses_equal_ok_ledger_calls": len(seen) == len(ok_rows),
              "harness_requests_equal_ledger_calls": len(reqs) == len(st),
              "missing_responses_are_failed_ledger_rows_charged_at_bound": len(reqs) - len(seen) == len(failed_rows) and all(r["charged"]["api_usd"] == res[r["rid"]]["bound"]["api_usd"] for r in failed_rows),
              "ledger_charges_equal_recomputed_costs": expected is not None and all(abs(a - b) < 1e-9 for a, b in zip(charges, expected)),
              "no_charge_above_its_reservation": all(r["over_bound"] == [] for r in st),
              "harness_total_plus_failed_requests_equals_ledger_total": abs(sum(r["charged"]["api_usd"] for r in st) - v2.get("cost_usd", -1) - sum(r["charged"]["api_usd"] for r in failed_rows)) < 1e-6,
              "every_request_used_the_frozen_output_limit": max_tokens is not None and all(x.get("max_tokens") == max_tokens for x in seen) and all(q["plan"]["max_tokens"] == max_tokens for q in reqs),
              "reservation_bound_equals_the_guard_bound": [round(res[r["rid"]]["bound"]["api_usd"], 6) for r in st] == [q["plan"]["bound_usd"] for q in reqs]}
    out = {"version": VERSION, "responses": len(seen), "ledger_calls": len(st), "ledger_failed_calls": len(failed_rows), "harness_requests": len(reqs),
           "reserved_usd": round(sum(r["bound"]["api_usd"] for r in res.values()), 6), "charged_usd": round(sum(r["charged"]["api_usd"] for r in st), 6),
           "provider_cost_usd": None if any(c is None for c, _ in priced) else round(sum(c for c, _ in priced), 6), "unpriced_responses": sum(c is None for c, _ in priced),
           "unpriced_reasons": sorted({w for _, ws in priced for w in ws}), "usage_categories": cats, "checks": checks}
    out["ok"] = all(checks.values()) and out["unpriced_responses"] == 0
    return out
