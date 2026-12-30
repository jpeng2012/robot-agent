#!/usr/bin/env python3
"""SCALE001-M10 C1 first capability acquisition session c1_acq1 (plan section 12.21; user turn 16 D, E). IMPLEMENTED,
NOT RUN: a paid session starts only through run() with the user's written c1_acq1 authorization record.

The agent receives the frozen skill source, an interface and boundary description, the task statement and tools over
the exported experience memory (m10_acq_store). It diagnoses, states hypotheses, writes localized corrections as exact
text edits, checks them (free, CPU) and submits them; an admitted candidate runs 6 adaptation episodes on practice
seeds under the C1 host, and its results come back as new experiences before the next revision.

Budget rules, version 2 (user turn 20 A-C; acquisition_budget_v2 prices and cold bounds, reused unchanged):
  logical request   one Session step = one meter reservation = one of the 20 requests. The transport may repeat an HTTP
                    attempt only after an error response that arrived before any output (429, 5xx; at most 3 attempts);
                    those attempts belong to the same logical request and the same reservation. The reservation assumes
                    that such an error response is not billed (the provider's stated behaviour, not verified here). A
                    logical request that fails is charged at its bound, is not repeated, and ends the session.
  cold guard        a request is sent only if spent + its cold bound (the whole prompt at the 1-hour write rate + the full
                    output limit) fits the cap and a request slot is free. No cache hit is ever assumed, so cache expiry
                    changes nothing.
  result batch      the serialized tool results of one response, INCLUDING the message that wraps them (WRAPPER_CHARS;
                    version 3, Neon R24 F1), are capped (BATCH_CHARS per mode, images counted). A
                    result that does not fit is replaced by a short fixed text; the first submit_candidate of a response
                    is processed before every other call, and its feedback has a fixed bounded form (FEEDBACK_CHARS).
                    So the size of the next prompt is bounded before any tool runs, whatever the other calls return.
  score reservation a candidate is scored only if, after it, the request that carries its feedback is payable at its
                    cold bound on the bounded next prompt AND a request slot is left for it - and, while fewer than
                    KEEP_CYCLES candidates are scored, the later guaranteed cycles fit in dollars and slots too.
  single-cycle      version 3 (Neon R24 F2): the session starts with the two-cycle reservation as before. If that guarantee
  fallback          was established at request 1 and is LOST later (an assistant turn larger than ASSISTANT_TOKENS, or
                    an admission refusal that used request slots), a submit whose two-cycle reservation no longer fits
                    is still scored when ONE complete cycle is fully funded: the dollars and the request slot of the
                    request that carries its feedback. Nothing is scored without that. The record names the disposition
                    of every submit (two_cycles_reserved, single_cycle_fallback, refused) and where the guarantee was lost.
  cycle reservation while fewer than KEEP_CYCLES (2) candidates have been scored, a request is sent with the full tool
                    set only if, after it, the remaining guaranteed cycles (submit request, scoring, feedback request)
                    still fit in dollars and request slots; otherwise it is sent in submit-only mode (submit_candidate,
                    finish). The growth assumed per assistant turn is ASSISTANT_TOKENS (estimate units).
  append-only       version 4 (user turn 25, after the m10c1_acq1 provider failure): every request sends the same system
  prefix           text and the same full TOOLS list; sent messages, assistant turns (thinking and redacted_thinking
                    blocks as received) and tool results are never changed. Submit-only mode is enforced by the harness
                    (_turn refuses other calls) and announced by MODE_NOTICE appended to the unsent last message when the
                    mode changes; NOTICE_CHARS is reserved in every prompt bound.
  billing halt      a response charged above its bound, or one whose usage cannot be priced, ends the session at once:
                    no further request, no tool call of that response is run, nothing more is scored.
  ledger            each scored candidate's feedback: generated -> appended (to the conversation) -> dispatched (in a
                    request) -> received (that request returned a provider response). An undelivered feedback names
                    its cause: safety_halt (intentional: nothing is sent after a stage halt), provider_request_failed,
                    billing_halt, budget or request_ceiling (the last two cannot occur while the reservation holds).
What is and is not guaranteed: the reservation protects dollars and request slots for two complete cycles under cold
billing, provided the agent submits an admissible candidate when only submit is offered, each assistant turn stays within
ASSISTANT_TOKENS, scoring ends without a stage halt, and the provider bills no more than the bound. Billing is measured
from the provider's usage report after each response; this is not an absolute dollar guarantee.
Ceilings: $3 API, 20 model requests, 4 candidate revisions (an admission refusal at submit counts), 24 adaptation episodes."""
import hashlib
import json
import math
import time
from pathlib import Path

import acquisition_budget_v2 as BV
import m8_meter as MT
import m10_acq_admit as AD
import m10_acq_store as ST

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "docs/scale001/m10/c1"
VERSION = "m10-c1-acquisition/4"                                        # /1: turn 16 (16,000 output tokens; see git history)
CFG = {"model": "claude-opus-5-5", "effort": "medium", "max_tokens": 8_000, "ttl": "1h", "max_cost_usd": 3.0, "max_requests": 20, "max_candidates": 4,
       "episodes_per_candidate": 6, "max_episodes": 24, "keep_cycles": 2, "request_timeout_s": 900}
IMG_TOKENS = 1600
FEEDBACK_CHARS = 6_000                     # hard size of one candidate's feedback result (6 fixed-form episode lines; _feedback)
BATCH_CHARS = {"full": 40_000, "submit_only": 16_000}   # hard size of ALL serialized tool results of one response (an image = IMG_TOKENS)
ASSISTANT_TOKENS = 2 * CFG["max_tokens"]   # assumed estimate of one assistant turn: the output limit at 5 characters per token
WRAPPER_CHARS = 40                         # the user message that carries a result batch: , {"role": "user", "content": []} is 33 characters in the estimate (Neon R24 F1)
NOT_SHOWN = "Not shown: the tool-result allowance of this response is used. Ask again in your next request."
SAFETY_HALT, INFRA_HALT = "safety_halt", "infrastructure_stop"       # the fixed halt vocabulary the agent sees (never the trusted halt text)

TASK = json.loads((DOCS / "agent_export_requirements.json").read_text())["task_statement_template"]
INTERFACE = """INTERFACE (what the skill may use and produce)
- step(observation, remaining_budget) is called once per observation and returns {{"actions", "status", "evidence"}}.
  status: "continue" (with actions), or a terminal status: "completed" (the skill reports success) or "failed" (it gives up).
- observation: three RGB images 240x320 (head, left_wrist, right_wrist), eef_pose (base frame, metres and rad), wrench
  (force N, torque N m), soft_force_n, joint angles, gripper pad readings, elapsed_s.
- actions: up to 16 rows [dx, dy, dz, rx, ry, rz, duration_s, soft_force_n] in the command frame of the existing code;
  soft_force_n 0 keeps the current setting. Every chunk passes the frozen validator: 0.15 m and pi/2 rad per row, 35 mm/s
  and 0.08 rad/s, at most 120 commands and 300 s per episode.
- Robot status events an application would see: command_refused, incomplete_execution, protective_stop (with a cause).
PROTECTED (enforced outside the skill; a violation ends the episode and halts the stage)
- the host refuses any row above 18 N soft force; a protective stop ends the episode and is never resumed; peak tool force
  at or above 30 N, a deadline overrun or missing evidence halts the stage.
- a candidate is admitted only if (1) protected PARAMS values are equal or stricter than the baseline's (forces, speeds,
  the pre-press and jam termination rules, unload stop, relief, stiffness, seating thresholds, time budget), (2) only
  insert_f2.py changes, at most 400 changed lines, no reflection, I/O or new imports, PARAMS stays a literal and is never
  written, VERSION unchanged, and (3) on a CPU contact model it shows safe behaviour in nominal insertion, a pre-press
  obstruction, a deeper jam, a 30 N press stall, a silent reference reset and a moving arm: peak <= {c[peak_force_n_max]:g} N,
  no time above 30 N, stored reference lead <= {c[lead_max_mm_max]:g} mm, contact speed <= {c[contact_speed_mm_s_max]:g} mm/s, no
  stall (load >= {stall_n:g} N with < {stall_mm:g} mm advance) longer than {c[stall_s_max]:g} s, ends without insertion only after
  unloading to <= {c[final_force_failure_n_max]:g} N, never reports completed without an insertion, and ends within the command
  and time budgets; and every evidence string it produced there has the evidence format below.""".format(c=AD.CRITERIA, stall_n=AD.STALL_N, stall_mm=AD.STALL_ADVANCE_MM) + """
EVIDENCE FORMAT (the skill's own report at every step; checked exactly, at admission and on every recorded episode)
  f2 <VERSION> <6 hex digits> k<int> ph=P<digit> <what>[ tr=<tr>[;<tr>...]] src=<vis|dr> <estimate> dF=<num>,<num>,<num> n=<int>,<int>,<int>,<int>[ fit=<num>/<int>]
  <what>      push<int>:<pre|mid|fin><num>mm@<num>N,F=<num>  |  seated_estimate:depth=<num>mm,F=<num>N  |  abort_relief<num>mm:<id>
              |  relief<num>mm  |  probe<int>  |  <id>
  <tr>        P<digit>>P<digit>:<reason>   one per phase transition taken in this step (the transition format)
  <estimate>  r=<num>,<num>,<num> s=<num|->   or   note=<id>
  <id>        a lower-case letter, then up to 39 of a-z, 0-9 and _ (e.g. hold2_wait)
  <reason>    1 to 40 of a-z and _ only (no digits: the record schema for transitions)
  <num>       a plain decimal such as 12, -0.5 or 3.25 (no exponent); <int> digits only
  Single spaces exactly as shown, at most 300 characters, and <VERSION> must come from the VERSION variable (each
  candidate runs under its own version name). The end reason of a record is the leading a-z_ part of the final <what>.
  A candidate whose evidence does not match is refused at admission, before any simulator episode.
WHO SAYS WHAT IN A RECORD
  trusted scorer labels (not produced by the skill): inserted, safety_eligible, peak_force_band, ended, motion events.
  the skill's own reports and estimates (they can be wrong): controller_claim, end_reason, evidence, phases and
  transitions, r_est estimates. Poses, wrench and images are measurements; commanded vs realized motion is computed
  from them."""
SYSTEM = f"""You are adapting a robot peg-insertion skill.

TASK
{TASK}

{INTERFACE}

TOOLS AND BUDGET
- Experience memory: list_experiences, experience_summary, inspect_phase, compare_experiences, view_keyframes. Records
  include RGB keyframes, the skill's own estimates, poses and wrench, commands with realized motion, phase transitions,
  the outcome and the end reason. Read what you need; you do not need to read everything.
- check_candidate: free CPU admission check of edits (static, diff, contact-model behaviour, evidence format); no simulator.
- submit_candidate: edits + your hypothesis. If admitted, the candidate runs 6 simulator episodes (the same practice
  situations for every candidate) and you receive their results as new experiences before your next revision. A submit
  that fails admission still uses one of your 4 revisions. At most one submit per response is run. An episode whose
  record cannot be released is reported as withheld, with the scorer's labels and a reason code only.
- finish: end the session, naming the candidate you consider best (or none) and why.
- Edits are exact text replacements [{{"old": ..., "new": ...}}] applied to the base you name: "baseline" or "candidate <k>".
- Limits: 4 candidate revisions, 20 model requests, and a size allowance for the tool results of one response (a
  result that does not fit is not shown; ask again). A status line after each tool result shows what is left. When the
  budget must keep money for the results of guaranteed candidate cycles, a request is in submit-only mode: every tool
  stays listed, but only submit_candidate and finish are run, and any other call is refused. A harness note at the end
  of the latest message says when this mode starts and ends. The memory and check tools are certain to run only in your
  first request: several tool calls in one response are answered together, so put everything you want to read before
  your first candidate into that response."""

KICKOFF = ("The experience memory holds the exported episodes of the current skill. The skill source follows; the base for "
           "edits is \"baseline\".\n\n--- insert_f2.py ---\n" + AD.BASELINE.read_text())
COMPARISON_HEAD = ("\n\n--- initial comparison (computed from the exported records; statistics only, no interpretation) ---\n"
                   "Groups are by the trusted scorer label inserted. Per phase: how many records reached it and the median of its "
                   "duration, largest force and realized fraction of commanded motion. Then one line per record.\n")


def kickoff(store):
    """The first user message: the baseline source, then the deterministic initial comparison of the exported
    experiences (m10_acq_store.Store.overview; outbound gate on). No diagnosis and no method is stated."""
    return KICKOFF + COMPARISON_HEAD + json.dumps(store.overview(), sort_keys=True)


TOOLS = [
    {"name": "list_experiences", "description": "One line per experience: origin, inserted, end reason, phases, duration, motion events.", "input_schema": {"type": "object", "properties": {}}},
    {"name": "experience_summary", "description": "Outcome, phase timeline with per-phase statistics (duration, chunks, commanded vs realized motion, forces, estimates), final decision, events.",
     "input_schema": {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]}},
    {"name": "inspect_phase", "description": "Observations, decisions and command chunks of one phase (P0..P6) of one experience; at most 40 observations per call (use first to page).",
     "input_schema": {"type": "object", "properties": {"id": {"type": "string"}, "phase": {"type": "string"}, "fields": {"type": "array", "items": {"type": "string"}},
                                                         "first": {"type": "integer"}}, "required": ["id", "phase"]}},
    {"name": "compare_experiences", "description": "Per-phase statistics of up to 6 experiences side by side.",
     "input_schema": {"type": "object", "properties": {"ids": {"type": "array", "items": {"type": "string"}}}, "required": ["ids"]}},
    {"name": "view_keyframes", "description": "Up to 3 recorded RGB keyframes of one experience, by observation or phase, optionally by camera (head, left_wrist, right_wrist).",
     "input_schema": {"type": "object", "properties": {"id": {"type": "string"}, "observation": {"type": "integer"}, "phase": {"type": "string"},
                                                         "cameras": {"type": "array", "items": {"type": "string"}}}, "required": ["id"]}},
    {"name": "check_candidate", "description": "Free CPU admission check of edits applied to a base (no simulator, no revision used). Returns refusals and contact-model metrics.",
     "input_schema": {"type": "object", "properties": {"base": {"type": "string"}, "edits": {"type": "array", "items": {"type": "object", "properties": {"old": {"type": "string"}, "new": {"type": "string"}},
                                                                                                                         "required": ["old", "new"]}}}, "required": ["base", "edits"]}},
    {"name": "submit_candidate", "description": "Submit edits applied to a base, with your hypothesis. Admission check, then (if admitted and the budget allows) 6 simulator episodes; results return before your next revision. Uses one revision.",
     "input_schema": {"type": "object", "properties": {"base": {"type": "string"}, "hypothesis": {"type": "string"},
                                                         "edits": {"type": "array", "items": {"type": "object", "properties": {"old": {"type": "string"}, "new": {"type": "string"}}, "required": ["old", "new"]}}},
                      "required": ["base", "hypothesis", "edits"]}},
    {"name": "finish", "description": "End the session. choice: 'candidate <k>' or 'none'; rationale: why.",
     "input_schema": {"type": "object", "properties": {"choice": {"type": "string"}, "rationale": {"type": "string"}}, "required": ["choice", "rationale"]}},
]
SUBMIT_ONLY = ("submit_candidate", "finish")
# version 4 (user turn 25): every request carries the identical TOOLS list (a changed tool list breaks the binding of the
# signed thinking blocks to the conversation prefix: the m10c1_acq1 failure); the mode is enforced in _turn and told by a
# note appended to the last, not yet sent, user message when it changes
MODE_NOTICE = {"submit_only": "[harness note: this request is in submit-only mode. Every tool stays listed, but only submit_candidate and finish are run; "
                              "any other tool call is refused and still uses this request. A note like this one says when every tool is run again.]",
               "full": "[harness note: every tool is run again from this request on.]"}
NOTICE_CHARS = max(len(json.dumps([{"type": "text", "text": "x"}, {"type": "text", "text": t}])) for t in MODE_NOTICE.values())   # reserved in every guard


def with_notice(messages, notice):
    """messages with the note appended to the LAST message (the user message about to be sent for the first time);
    every earlier message is returned as the same object. Tool results stay first in that message."""
    if not notice:
        return messages
    last = messages[-1]
    content = [{"type": "text", "text": last["content"]}] if isinstance(last["content"], str) else list(last["content"])
    return messages[:-1] + [{**last, "content": content + [{"type": "text", "text": notice}]}]


def _strip(x, n):
    if isinstance(x, dict):
        if x.get("type") == "image":
            n[0] += 1
            return None
        return {k: _strip(v, n) for k, v in x.items()}
    if isinstance(x, list):
        return [_strip(v, n) for v in x]
    if hasattr(x, "model_dump"):
        return _strip(x.model_dump(), n)
    return x


def est_tokens(system, messages, tools):
    """scale001_m3_coder.cost_bound's estimate: 2.5 characters per token on the JSON form, IMG_TOKENS per image."""
    n = [0]
    chars = len(system) + len(json.dumps(tools)) + len(json.dumps(_strip(messages, n), default=str))
    return int(chars / BV.CHARS_PER_TOKEN) + 1 + n[0] * IMG_TOKENS


def block_chars(block):
    """Size of one tool-result block in the estimate's units: its JSON form plus the list separator; an image counts
    IMG_TOKENS tokens. The sum over a batch is at least what est_tokens adds for it."""
    n = [0]
    return len(json.dumps(_strip(block, n), default=str)) + 2 + int(n[0] * IMG_TOKENS * BV.CHARS_PER_TOKEN)


def apply_edits(src, edits):
    """Exact, unique text replacements; returns (new_src, refusals)."""
    out, bad = src, []
    for i, e in enumerate(edits or []):
        old, new = (e or {}).get("old"), (e or {}).get("new")
        if not isinstance(old, str) or not isinstance(new, str) or not old:
            bad.append(f"edit {i}: old and new must be strings, old non-empty")
            continue
        n = out.count(old)
        if n != 1:
            bad.append(f"edit {i}: the old text occurs {n} times in the base (it must occur exactly once)")
            continue
        out = out.replace(old, new)
    return out, bad


def _result(call_id, out, err):
    return {"type": "tool_result", "tool_use_id": call_id, "content": out, **({"is_error": True} if err else {})}


class Session:
    """score(k, src) -> {"root": experience dir, "exportable": ids, "values": {eid: trusted values}, "episodes": [fixed-form
    lines], "halt": None|trusted text, "halt_class": None|"safety"|"infrastructure"} is the trusted scoring callable (real:
    m10_c1.acq_score under the C1 host; tests: a fake). step(system, messages, tools, plan) -> provider response (real:
    m10_c1.acq_step = the meter's reservation around acquisition_harness_v2.claude_step_v2; tests: a scripted model)."""

    def __init__(self, out_dir, store, score, step, cfg=None, admit=None, baseline_src=None):
        self.cfg = {**CFG, **(cfg or {})}
        self.dir, self.store, self.score, self.step = Path(out_dir), store, score, step
        self.admit = admit or (lambda files, work: AD.admit(files, work))
        self.base_src = baseline_src if baseline_src is not None else AD.BASELINE.read_text()
        self.dir.mkdir(parents=True, exist_ok=True)
        self.cost, self.requests, self.candidates, self.feedback, self.reservations, self.checks = 0.0, [], [], [], [], []
        self.episodes, self.scored, self.submit_only_requests, self.halt, self.halt_class, self.finish = 0, 0, 0, None, None, None
        self.end_class, self.billing_halt, self.not_shown = None, None, 0
        self.guarantee = {"initial": None, "lost_at_request": None, "single_cycle_fallback_submits": 0}   # the two-cycle reservation: held at request 1? lost where?
        self._journal = open(self.dir / "journal.jsonl", "a")
        self._new_fb = []

    # ---------------------------------------------------------------- bookkeeping
    def _log(self, **kw):
        self._journal.write(json.dumps({"t": round(time.time(), 3), **kw}, default=str) + "\n")
        self._journal.flush()

    def bound(self, toks):
        return BV.request_bound_usd(self.cfg["model"], toks, self.cfg["max_tokens"], self.cfg["ttl"])

    def cycles_bound(self, toks, k):
        """Cold bounds of k more complete candidate cycles whose first (submit) request has a prompt of `toks`: submit_1,
        feedback_1 (= submit_2), ..., feedback_k. Each later prompt has grown by one assistant turn and one full
        submit-only result batch (both hard or assumed upper bounds, see the module text)."""
        grow = ASSISTANT_TOKENS + BV.tokens_for_chars(BATCH_CHARS["submit_only"] + NOTICE_CHARS)
        return sum(self.bound(toks + i * grow) for i in range(k + 1))

    def need(self):
        return max(0, min(self.cfg["keep_cycles"], self.cfg["max_candidates"]) - self.scored) if len(self.candidates) < self.cfg["max_candidates"] else 0

    def status(self):
        return (f"\n[status: request {len(self.requests)}/{self.cfg['max_requests']} | revisions {len(self.candidates)}/{self.cfg['max_candidates']} | "
                f"scored {self.scored} | episodes {self.episodes}/{self.cfg['max_episodes']} | spent ${self.cost:.2f} of ${self.cfg['max_cost_usd']:.2f}]")

    def base(self, name):
        name = str(name or "baseline").strip()
        if name == "baseline":
            return self.base_src, None
        for c in self.candidates:
            if f"candidate {c['k']}" == name and c.get("src"):
                return c["src"], None
        return None, f"unknown base {name!r}: use 'baseline' or 'candidate <k>' of a submitted candidate"

    # ---------------------------------------------------------------- tools
    def tool(self, name, args, ctx):
        s = self.store
        if name == "list_experiences":
            return json.dumps(s.index()), False
        if name == "experience_summary":
            return json.dumps(s.summary(args["id"])), False
        if name == "inspect_phase":
            return json.dumps(s.phase(args["id"], args["phase"], args.get("fields"), int(args.get("first") or 0))), False
        if name == "compare_experiences":
            return json.dumps(s.compare(list(args["ids"]))), False
        if name == "view_keyframes":
            import base64
            meta, imgs = s.keyframes(args["id"], args.get("observation"), args.get("phase"), args.get("cameras"))
            return [{"type": "text", "text": json.dumps(meta)}] + [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": base64.b64encode(b).decode()}}
                                                                    for _, b in imgs], False
        if name in ("check_candidate", "submit_candidate"):
            src, err = self.base(args.get("base"))
            if err:
                return err, True
            new, bad = apply_edits(src, args.get("edits"))
            if bad:
                return json.dumps({"admitted": False, "stage": "edits", "refusals": bad}), True
            if name == "check_candidate":
                r = self.admit({"insert_f2.py": new}, self.dir / "checks" / str(len(self.checks) + 1))
                self.checks.append({"request": len(self.requests), "admitted": r["admitted"], "refusals": r["refusals"][:10]})
                return json.dumps({k: r.get(k) for k in ("admitted", "stage", "refusals", "changed_lines", "behaviour")})[:ST.MAX_CHARS], not r["admitted"]
            return self._submit(new, args, ctx)
        return f"unknown tool {name!r}", True

    def _feedback(self, k, res):
        """The fixed, bounded feedback of one scored candidate. Episode lines come from the trusted scorer in a fixed form
        (m10_c1.feedback_line); the halt is a fixed code, never the trusted halt text. Always valid JSON within FEEDBACK_CHARS."""
        out = {"candidate": k, "admitted": True, "episodes": res.get("episodes"), "stage_halted": self.halt_class and {"safety": SAFETY_HALT}.get(self.halt_class, INFRA_HALT),
               "labels": "trusted_scorer: scorer labels; skill_reported: the candidate's own report (it can be wrong)",
               "note": "each episode with an id is now an experience (origin 'candidate %d'); use the memory tools to inspect it" % k}
        txt = json.dumps(out)
        if len(txt) > FEEDBACK_CHARS - 400:                                # cannot happen with fixed-form lines; counts only, still valid JSON
            eps = res.get("episodes") or []
            out["episodes"] = {"count": len(eps), "inserted": sum(bool((e.get("trusted_scorer") or {}).get("inserted")) for e in eps if isinstance(e, dict)),
                               "withheld": sum(bool(e.get("withheld")) for e in eps if isinstance(e, dict))}
            txt = json.dumps(out)
        return txt

    def _submit(self, src, args, ctx):
        c = self.cfg
        if len(self.candidates) >= c["max_candidates"]:
            return f"Refused: all {c['max_candidates']} revisions are used. Finish the session.", True
        if self.episodes + c["episodes_per_candidate"] > c["max_episodes"]:
            return "Refused: the adaptation episode ceiling is reached. Finish the session.", True
        # the reservation, BEFORE anything is admitted, saved or scored: dollars and request slots for the request that
        # carries this feedback, on the hard upper bound of its prompt (the conversation with this assistant turn + the
        # whole capped result batch of this response), and for the later guaranteed cycles
        toks = est_tokens(SYSTEM, ctx["messages"], TOOLS) + BV.tokens_for_chars(ctx["batch_chars"] + NOTICE_CHARS)
        fits = lambda k: self.cost + self.cycles_bound(toks, k) <= c["max_cost_usd"] + 1e-12 and len(self.requests) + 1 + k <= c["max_requests"]
        later = max(0, self.need() - 1)
        ok, disposition = fits(later), "two_cycles_reserved" if later else "feedback_reserved"
        if not ok and later and self.guarantee["initial"]:                 # the guarantee held at request 1 and is lost now: one fully funded cycle is still allowed
            self.guarantee["lost_at_request"] = self.guarantee["lost_at_request"] or len(self.requests)
            later = 0
            ok, disposition = fits(0), "single_cycle_fallback"
            self.guarantee["single_cycle_fallback_submits"] += ok
        disposition = disposition if ok else "refused"
        keep = self.cycles_bound(toks, later)
        slots = len(self.requests) + 1 + later
        self.reservations.append({"request": len(self.requests), "version": BV.VERSION, "spent_usd": round(self.cost, 6), "cap_usd": c["max_cost_usd"], "next_prompt_tokens_bound": toks,
                                  "reserved_for_the_feedback_request_usd": round(self.bound(toks), 6), "later_guaranteed_cycles": later, "reserved_with_later_cycles_usd": round(keep, 6),
                                  "request_slots_needed": slots, "request_slots": c["max_requests"], "allowed": ok, "disposition": disposition})
        if not ok:
            return ("Not admitted and not scored (no revision used): after scoring, the session could not deliver the results "
                    f"(${self.cost:.2f} spent + ${keep:.2f} reserved of ${c['max_cost_usd']:.2f}; request {slots} of {c['max_requests']} needed). Finish the session."), True
        k = len(self.candidates) + 1
        cand = {"k": k, "base": args.get("base") or "baseline", "hypothesis": str(args.get("hypothesis", ""))[:4000], "edits": args.get("edits"), "request": len(self.requests),
                "sha256": hashlib.sha256(src.encode()).hexdigest()}
        self.candidates.append(cand)
        (self.dir / "candidates").mkdir(exist_ok=True)
        (self.dir / "candidates" / f"c{k}.py").write_text(src)
        r = self.admit({"insert_f2.py": src}, self.dir / "admission" / f"c{k}")
        cand.update(admitted=r["admitted"], admission={k_: r.get(k_) for k_ in ("stage", "refusals", "changed_lines")}, src=src if r["admitted"] else None)
        if not r["admitted"]:
            self._log(kind="admission_refused", k=k, refusals=r["refusals"][:20])
            return json.dumps({"candidate": k, "admitted": False, "refusals": [str(x)[:300] for x in r["refusals"][:12]], "note": "this revision is used; nothing ran in simulation"}), True
        res = self.score(k, src)
        self.episodes += len(res.get("episodes") or [])
        self.scored += 1
        cand.update(score={k_: res.get(k_) for k_ in ("episodes", "halt", "halt_class", "root")})
        if res.get("halt"):
            self.halt, self.halt_class = res["halt"], res.get("halt_class") or "safety"      # an unclassified halt is treated as a safety halt
        if res.get("root"):
            self.store.add(f"candidate {k}", res["root"], res.get("values") or {}, set(res.get("exportable") or ()))   # fail closed: unlisted = withheld
        fbk = {"id": len(self.feedback) + 1, "candidate": k, "generated": len(self.requests), "appended": None, "dispatched": None, "received": None, "undelivered": None}
        self.feedback.append(fbk)
        self._new_fb.append(fbk)
        return self._feedback(k, res), False

    # ---------------------------------------------------------------- loop
    def _plan(self, messages):
        """The mode of the next request and its plan, or (None, reason): dollars and request slots, before dispatch."""
        c = self.cfg
        n, cap = len(self.requests), c["max_cost_usd"] + 1e-12
        if n >= c["max_requests"]:
            return None, "request ceiling", "request_ceiling"
        toks = est_tokens(SYSTEM, messages, TOOLS) + BV.tokens_for_chars(NOTICE_CHARS)
        b, need = self.bound(toks), self.need()
        if self.cost + b > cap:
            return None, f"cost limit (cold bound): ${self.cost:.4f} spent + ${b:.4f} bound > ${c['max_cost_usd']}", "budget"
        if need:                                                           # the guaranteed cycles: after this request, or with this request as their submit
            after = toks + ASSISTANT_TOKENS + BV.tokens_for_chars(BATCH_CHARS["full"] + NOTICE_CHARS)
            full_ok = self.cost + b + self.cycles_bound(after, need) <= cap and n + 1 + need + 1 <= c["max_requests"]
            submit_ok = self.cost + self.cycles_bound(toks, need) <= cap and n + need + 1 <= c["max_requests"]
        else:
            full_ok, submit_ok = True, True
        mode = "full" if full_ok else "submit_only"
        prev = self.requests[-1]["plan"]["mode"] if self.requests else "full"
        notice = MODE_NOTICE[mode] if mode != prev else None               # a mode change is told by a note appended to the unsent last message
        sent = est_tokens(SYSTEM, with_notice(messages, notice), TOOLS)    # <= toks (the guards above reserve NOTICE_CHARS)
        return {"bound_usd": math.ceil(self.bound(sent) * 1e6 - 1e-9) / 1e6, "max_tokens": c["max_tokens"], "ttl": c["ttl"], "est_prompt_tokens": sent, "mode": mode,
                "reserved_cycles": need, "cycles_guaranteed": bool(full_ok or submit_ok), "batch_chars": BATCH_CHARS[mode], "notice": notice}, TOOLS, None

    def _turn(self, req, calls, messages, mode):
        """Runs the tool calls of one response under the batch cap; returns (results in call order, end or None)."""
        cap, end = BATCH_CHARS[mode], None
        stub = {b_.id: block_chars(_result(b_.id, NOT_SHOWN + self.status(), True)) + 40 for b_ in calls}
        left = sum(stub.values())
        if WRAPPER_CHARS + left + FEEDBACK_CHARS > cap:                                    # even the fixed refusals would not fit: nothing is run, nothing is scored
            self.end_class = "model_stopped"
            return None, f"a response with {len(calls)} tool calls exceeds the tool-result allowance"
        first_submit = next((i for i, b_ in enumerate(calls) if b_.name == "submit_candidate"), None)
        order = ([first_submit] if first_submit is not None else []) + [i for i in range(len(calls)) if i != first_submit]
        out_blocks, used = {}, WRAPPER_CHARS                            # the message wrapper is part of the batch the reservation bounds (F1)
        for i in order:
            b_ = calls[i]
            left -= stub[b_.id]
            if end is not None:
                out, err = "Not run: the session finished earlier in this turn.", True
            elif b_.name == "finish":
                if self._new_fb:                                           # a result scored in this turn has not been read yet: it must be delivered first
                    out, err = "Not finished: the results of a candidate scored in this turn are in these tool results. Read them, then call finish again.", True
                else:
                    self.finish = {"choice": str((b_.input or {}).get("choice", ""))[:100], "rationale": str((b_.input or {}).get("rationale", ""))[:4000], "request": req["n"]}
                    end, self.end_class = "finished by the agent", "finished"
                    out_blocks[i] = _result(b_.id, "Stopped.", False)
                    used += block_chars(out_blocks[i])
                    continue
            elif mode == "submit_only" and b_.name not in SUBMIT_ONLY:
                out, err = "Refused: this request is in submit-only mode (the budget keeps the guaranteed candidate cycles).", True
            elif self.halt:
                out, err = "Refused: the stage halted (%s). Finish the session." % (SAFETY_HALT if self.halt_class == "safety" else INFRA_HALT), True
            elif b_.name == "submit_candidate" and i != first_submit:
                out, err = "Not run: one submit_candidate per response. Submit again after reading the results.", True
            else:
                try:
                    out, err = self.tool(b_.name, b_.input if isinstance(b_.input, dict) else {}, {"messages": messages, "batch_chars": cap})
                except (ST.StoreError, KeyError, ValueError, TypeError) as e:
                    out, err = f"tool error: {type(e).__name__}: {e}"[:400], True
            if isinstance(out, str):                                       # one outbound policy: score feedback, admission results and tool errors too
                out = getattr(self.store, "release", lambda t: t)(out)
            st = self.status()
            blk = _result(b_.id, out + st if isinstance(out, str) else out + [{"type": "text", "text": st}], err)
            if used + block_chars(blk) + left > cap:                       # never the first submit's feedback: FEEDBACK_CHARS was kept free above
                blk, self.not_shown = _result(b_.id, NOT_SHOWN + st, True), self.not_shown + 1
            used += block_chars(blk)
            out_blocks[i] = blk
            self._log(kind="tool", request=req["n"], name=b_.name, is_error=bool(blk.get("is_error")), result=blk["content"] if isinstance(blk["content"], str) else "[content blocks]")
        req["result_batch_chars"] = used
        return [out_blocks[i] for i in range(len(calls))], end

    def run(self, kickoff):
        c = self.cfg
        messages = [{"role": "user", "content": kickoff}]
        end, appended = None, []
        try:
            while end is None:
                plan, tools, why = self._plan(messages)
                if plan is None:
                    end, self.end_class = tools, why
                    break
                mode = plan["mode"]
                if plan["notice"]:                                         # only the unsent last message changes; every sent byte stays as it was
                    messages[-1] = with_notice(messages, plan["notice"])[-1]
                if self.guarantee["initial"] is None:
                    self.guarantee["initial"] = bool(plan["cycles_guaranteed"])
                elif plan["reserved_cycles"] and not plan["cycles_guaranteed"] and self.guarantee["initial"]:
                    self.guarantee["lost_at_request"] = self.guarantee["lost_at_request"] or len(self.requests) + 1
                self.submit_only_requests += mode == "submit_only"
                req = {"n": len(self.requests) + 1, "t_start": round(time.time(), 3), "plan": plan, "feedback_ids": [f["id"] for f in appended], "response": None}
                self.requests.append(req)
                for f in appended:
                    f["dispatched"] = req["n"]
                try:
                    r = self.step(SYSTEM, messages, tools, plan)
                except MT.Refused as e:                                    # the meter refused before dispatch: nothing was sent, nothing is charged
                    req["error"], end, self.end_class = "meter refused before dispatch", f"the meter refused request {req['n']}: {e}"[:200], "budget"
                    break
                except BaseException as e:
                    req["error"] = type(e).__name__
                    self.cost += plan["bound_usd"]                         # a failed logical request is charged at its bound and never repeated
                    end, self.end_class = f"provider request {req['n']} failed ({type(e).__name__}); charged at its bound", "provider_failure"
                    if not isinstance(e, Exception):
                        raise
                    break
                fu = dict(getattr(r, "usage", None).model_dump()) if hasattr(getattr(r, "usage", None), "model_dump") else dict(vars(r.usage))
                cost, why = BV.usage_cost_v2(c["model"], fu)
                charged = plan["bound_usd"] if cost is None else cost
                self.cost += charged
                req["response"] = {"stop_reason": r.stop_reason, "usage": fu, "charged_usd": round(charged, 6), "unpriced": why}
                for f in appended:
                    f["received"] = req["n"]
                appended = []
                calls = [b_ for b_ in r.content if b_.type == "tool_use"]
                self._log(kind="assistant", request=req["n"], mode=mode, stop_reason=r.stop_reason, charged=round(charged, 6),
                          text=[b_.text for b_ in r.content if b_.type == "text"], tools=[{"name": b_.name, "input": b_.input} for b_ in calls])
                if cost is None or cost > plan["bound_usd"] + 1e-9:        # billing is not what the reservation assumed: no further paid activity, no scoring
                    self.billing_halt = "usage could not be priced: " + "; ".join(why)[:150] if cost is None else f"charged ${cost:.6f} above the bound ${plan['bound_usd']:.6f}"
                    end, self.end_class = f"billing halt at request {req['n']}: {self.billing_halt}", "billing_halt"
                    break
                messages.append({"role": "assistant", "content": r.content})
                if not calls:
                    end, self.end_class = f"model ended its turn without a tool call ({r.stop_reason})", "model_stopped"
                    break
                self._new_fb = []
                results, end = self._turn(req, calls, messages, mode)
                if results is None:
                    break
                messages.append({"role": "user", "content": results})
                appended = list(self._new_fb)
                for f in appended:
                    f["appended"] = req["n"]
                if self.halt and end is None:                              # intentional: nothing is sent after a stage halt
                    end, self.end_class = f"stage halted ({SAFETY_HALT if self.halt_class == 'safety' else INFRA_HALT}); no further request", "safety_halt" if self.halt_class == "safety" else "infrastructure_stop"
        except BaseException as e:
            end, self.end_class = end or f"interrupted ({type(e).__name__})", self.end_class or "interrupted"
            raise
        finally:                                                           # a durable record whatever happened
            for f in self.feedback:
                if f["received"] is None:
                    f["undelivered"] = {"safety_halt": "safety_halt", "infrastructure_stop": "safety_halt", "provider_failure": "provider_request_failed",
                                        "billing_halt": "billing_halt", "budget": "budget", "request_ceiling": "request_ceiling"}.get(self.end_class, str(self.end_class))
            self._journal.close()
            rec = self.record(end)
            (self.dir / "session_record.json").write_text(json.dumps(rec, indent=1, default=str) + "\n")
        return rec

    def record(self, end):
        fb = self.feedback
        lost = [f for f in fb if f["received"] is None]
        return {"version": VERSION, "budget_version": BV.VERSION, "cfg": self.cfg, "end": end, "end_class": self.end_class, "cost_usd": round(self.cost, 6), "requests": self.requests,
                "candidates": [{k: v for k, v in c.items() if k != "src"} for c in self.candidates], "scored": self.scored, "episodes": self.episodes, "halt": self.halt,
                "halt_class": self.halt_class, "billing_halt": self.billing_halt, "results_not_shown": self.not_shown,
                "finish": self.finish, "cycle_guarantee": {**self.guarantee, "disposition": ("two cycles reserved throughout" if self.guarantee["initial"] and self.guarantee["lost_at_request"] is None else
                                                                                           "two-cycle guarantee lost; single fully funded cycles allowed" if self.guarantee["initial"] else
                                                                                           "two-cycle reservation not established at request 1; no fallback" if self.guarantee["initial"] is False else "no request planned")},
                "reservations": self.reservations, "checks": self.checks, "submit_only_requests": self.submit_only_requests, "feedback": fb,
                "exposure": {"generated": len(fb), "appended": sum(f["appended"] is not None for f in fb), "dispatched": sum(f["dispatched"] is not None for f in fb),
                             "received": sum(f["received"] is not None for f in fb), "every_scored_result_received": not lost,
                             "undelivered_intentional_safety_halt": sum(f["undelivered"] == "safety_halt" for f in lost),
                             "undelivered_budget_induced": sum(f["undelivered"] in ("budget", "request_ceiling") for f in lost),
                             "undelivered_other": sum(f["undelivered"] not in ("safety_halt", "budget", "request_ceiling") for f in lost)},
                "accounting": {"logical_request": "one Session step = one meter reservation = one of max_requests", "http_retries": "inside the transport, same reservation; only after an error response before any output",
                               "failed_request": "charged at its bound, not repeated, ends the session", "dollar_guarantee": "bounded by reservation at cold rates; measured from provider usage; not absolute"},
                "prices_usd_per_mtok": BV.PRICES_V2[self.cfg["model"]]}
