"""Optional extension of the version-2 acquisition harness (acquisition_harness_v2): one or more recoveries after a reply
that stops at its output limit (stop_reason max_tokens). Added 2026-12-11 (SCALE001 M10 handover, turn 66).

Why a separate module: acquisition_harness_v2.py is hash-pinned by frozen protocols (M9-R2 protocol and its amendments,
M6A0 amendment 4) and by archived launch manifests, whose gates refuse a changed file. It stays byte-identical; a session
class opts in by putting RecoveryMixin in front of its harness_v2 class (with_recovery) and setting cfg
"truncation_recoveries". Classes that do not opt in keep the frozen loop.

The loop below is acquisition_harness_v2.V2Mixin._v2_loop unchanged except for the block between the RECOVERY markers
(a test checks that). After a reply that stopped at the output limit:
  - nothing of it is kept or run: it is not appended to the conversation (its reasoning is not assumed to be available),
    and none of its tool calls, complete or not, is executed;
  - its usage is priced and charged like any other response (it already was, before this point);
  - if a recovery is left, a short strategy-neutral note is added to the last user turn, and the next request is planned by
    the same cold-bound guard (BV.plan_request) and sent through the same step and meter as any other request;
  - the session ends, with the reason recorded, when no recovery is left (a second truncation), when the request limit
    leaves no request for it, or when the guard leaves no money for it. Launch and GPU limits are untouched (no tool runs).
The feedback that the truncated request carried goes out again with the recovery request (its exposure record shows that).
Feedback record (turn 67, audit F5): "processed" names the request whose RETAINED reply followed the feedback. A request whose
reply was discarded delivered the feedback to the model but did not process it: its number goes to
"delivered_to_discarded_replies" and "processed" stays empty until a retained reply follows (if one does)."""
import json
import time

import acquisition_budget_v2 as BV
import acquisition_harness_v2 as AH
import ag001_coder as C1
import scale001_m3_coder as M3

NOTE = ("[harness] Your previous reply reached its output limit before a complete tool call. Nothing from it was kept or run, "
        "and its reasoning is not available to you now. Continue with a tool call.")


class RecoveryMixin:
    """Put in front of a harness_v2 class. Needs cfg truncation_recoveries (0 = the frozen behaviour)."""

    def _v2_loop(self):
        """acquisition_harness_v2.V2Mixin._v2_loop with the recovery block (see the module text)."""
        self.v2_validation_used, self.v2_feedback, self.v2_reservations, self.v2_requests, self._v2_new = 0, [], [], [], []
        self.v2_recoveries = []
        model, cap, limit = self.cfg["model"], self.cfg["max_cost_usd"], int(self.cfg["max_tokens"])
        messages = [{"role": "user", "content": "Begin. The acquisition items are listed in /evidence/index.json."}]
        end, prev_start, appended = None, None, []
        while end is None:
            end = self.over_budget()
            if end:
                break
            system = self.system()
            toks = M3.cost_bound(self.cfg, system, messages, AH.TOOLS, None)[1]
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
                r = self.step(system, messages, AH.TOOLS, plan)
            except BaseException as e:                                   # dispatched and unprocessed (or refused before its reservation)
                req["error"] = type(e).__name__
                raise
            self.turns += 1
            u = C1._usage(r)
            for k in u:
                self.usage_total[k] += u[k]
            fu = AH.full_usage(r)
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
            # RECOVERY begin
            if r.stop_reason == "max_tokens" and int(self.cfg.get("truncation_recoveries", 0)) > 0:
                carried = [f for f in self.v2_feedback if f["processed"] == req["n"]]
                for f in carried:                                       # delivered, but the reply was discarded: not processed (turn 67, audit F5)
                    f["processed"] = None
                    f.setdefault("delivered_to_discarded_replies", []).append(req["n"])
                end = self._recover(req, calls, system, messages, model, cap, limit)
                if end:
                    break
                appended = carried                                      # its feedback goes out again with the recovery request
                continue
            # RECOVERY end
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

    def _recover(self, req, calls, system, messages, model, cap, limit):
        """None to send a recovery request (the note is now in the last user turn), else why the session ends."""
        row = {"after_request": req["n"], "turn": self.turns, "charged_usd": req["response"]["charged_usd"],
               "output_tokens": (req["response"]["usage"] or {}).get("output_tokens"), "incomplete_tool_calls_not_run": [b.name for b in calls], "recovered": False}
        done = sum(x["recovered"] for x in self.v2_recoveries)
        self.v2_recoveries.append(row)
        if done >= int(self.cfg["truncation_recoveries"]):
            row["end"] = "model stopped: max_tokens (no recovery left)"
        elif self.turns >= self.cfg["max_turns"]:
            row["end"] = "model stopped: max_tokens (no request left for a recovery)"
        else:
            last, note = messages[-1], {"type": "text", "text": NOTE}
            content = [{"type": "text", "text": last["content"]}, note] if isinstance(last["content"], str) else list(last["content"]) + [note]
            trial = messages[:-1] + [{"role": "user", "content": content}]
            plan = BV.plan_request(model, cap, self.cost, M3.cost_bound(self.cfg, system, trial, AH.TOOLS, None)[1], limit, None, time.time(), self.V2_TTL)
            if not plan["send"]:
                row["end"] = f"model stopped: max_tokens (no money for a recovery request: {self.cost:.4f} spent + {plan['bound_usd']:.4f} bound > {cap})"
            else:
                messages[-1] = {"role": "user", "content": content}
                row["recovered"], row["recovery_bound_usd"] = True, plan["bound_usd"]
        self._record(kind="truncation_recovery", **row)
        return row.get("end")

    def v2_record(self):
        out = super().v2_record()
        if self.cfg.get("truncation_recoveries"):
            out["truncation_recoveries"] = {"allowed": int(self.cfg["truncation_recoveries"]), "events": self.v2_recoveries}
            fb = self.v2_feedback
            out["exposure"]["delivered_to_discarded_replies"] = sum(bool(f.get("delivered_to_discarded_replies")) for f in fb)
            out["exposure"]["delivered_only_to_discarded_replies"] = sum(bool(f.get("delivered_to_discarded_replies")) and f["processed"] is None for f in fb)
        return out


def with_recovery(cls):
    """cls (a harness_v2 class) with the recovery loop in front."""
    return type(cls.__name__ + "R", (RecoveryMixin, cls), {})
