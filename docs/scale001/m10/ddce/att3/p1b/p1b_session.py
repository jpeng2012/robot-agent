"""ATT3-P1b agent session (conditions B and C; host side; no numpy, no simulator in this process). CPU-tested with a
fake model; no paid call is made without the user's authorization record (`paid_step_v2`, unchanged).

Reused unchanged from the acquisition harness (version 2): the cold-bound request guard (`acquisition_budget_v2.
plan_request`), provider-usage pricing (`usage_cost_v2`), the metered step (`metered_step`, a ledger reservation per
request in `m8_meter`), the frozen transport with adaptive thinking, effort and the 1-hour cache (`claude_step_v2`;
the model is p1b_prices.MODEL, Claude Sonnet 5.6, the same for B and C),
the authorization check (`paid_step_v2`) and the reconciliation (`reconcile`). New: this tool loop, because the
frozen harness classes are bound to the RecoveryCapability task, tools and hosts.

A session is resumable across development rounds: `advance()` runs model turns until the agent calls `submit` (one
artifact or gap report per round), its budget or turn limit ends it, or it calls `finish`; the launcher then executes
every session's submission in one GPU round and calls `deliver(feedback)` with this session's own feedback only.
Sessions share nothing: own messages, own sandbox runs, own records, own budget. B and C differ ONLY in the evidence
and feedback texts (p1b_evidence) and the one paragraph of the task text that describes them."""
import copy
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
for _p in (ROOT, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import p1b_artifact as AR  # noqa: E402
import p1b_evidence as E  # noqa: E402
import p1b_interface as I  # noqa: E402
import p1b_prices as PR  # noqa: E402  (registers the session model's price in the centralized table)
import p1b_runner as RN  # noqa: E402

PLAN_CHECK_PY = "/home/user/miniconda3/envs/robocasa/bin/python"     # the CPU planner interpreter (numpy); never a GPU
CFG = {"model": PR.MODEL, "effort": "high", "max_tokens": 32000, "max_cost_usd": 16.20, "max_turns": 80, "max_rounds": 4,
       "max_plan_checks": 200, "max_read_chars": 20000, "max_code_chars": 60000, "tool_result_chars": 20000, "request_timeout_s": 600,
       "max_wall_s": 4 * 3600, "allowance_first": 0.30, "allowance_revision": 0.20, "context_editing": None}   # D19 (approved 2026-12-20)
# allowance_first / allowance_revision: fractions of the session cap the investigation (before the first submission)
#   and each revision (after a feedback) may spend; past it every tool but submit and finish answers "allowance spent"
#   (an appended tool result: no history edit). None disables. D19 (approved 2026-12-20): 0.30 and 0.20, the same for B
#   and C. Each allowance is measured from its own phase's start (the session start; each feedback delivery): it is not
#   a partition of the cap and nothing carries over. Unused allowance stays in the session's cap; the 10% that no phase
#   allowance names (0.30 + 3 x 0.20 = 0.90) and any unused allowance are headroom for the turns that submit or finish
#   and for the serialized feedback reservation. An allowance never ends a session: only the hard cap (the cold-bound
#   guard before every request), the turn, round and wall-time limits, or the agent end one.
# context_editing: None, or {"trigger_tokens", "keep_tool_uses", "clear_at_least_tokens", "keep_thinking_turns"}:
#   server-side context editing through p1b_transport; never client-side trimming. D18: None (frozen transport).
D18 = {"approved": "2026-12-20", "caps_changed": "2026-12-21 (core attempt 2, the user): 17/68 to 16.20/64.80", "max_cost_usd": 16.20, "stage_usd": 64.80, "context_editing": None, "phase_allowances": None,
       "feedback_reservation": True, "transport": "acquisition_harness_v2.claude_step_v2 (frozen)"}   # protocol §9.2
D19 = {"approved": "2026-12-20", "allowance_first": 0.30, "allowance_revision": 0.20, "conditions": "identical for B and C",
       "unchanged": {"max_cost_usd": 16.20, "stage_usd": 64.80, "sessions": 4, "max_rounds": 4, "context_editing": None, "feedback_reservation": True},
       "semantics": "per-phase spend from the phase start; past it only submit and finish are answered; never ends a session; no carry-over; "
                    "the unnamed 10% and unused allowance are headroom under the hard cap"}   # protocol §9.4
READABLE = ("v2_f047_worker.py", "v2_f048_worker.py", "v2_f052_worker.py", "v2_f039_bench.py", "v2_f046_worker.py",
            "docs/scale001/m10/ddce/att3/p1a/p1a_plan.py", "docs/scale001/m10/ddce/att3/p1b/p1b_interface.py",
            "docs/scale001/m10/ddce/att3/p1b/capability_artifact.schema.json")
SHARED_EVIDENCE = ("Evidence per case: the decision view, the deployed episode's run-time log, the deployed refusal's check table for the "
                   "refused move, the raw estimates of three later looks and an overview look taken at the same state, and the existing "
                   "library's recorded decisions at that state (plan steps or abstention reason; never their outcomes).")
SHARED_ATTRIBUTION = (" Every case's feedback also states, per repeat, how far your own generated change got (proposed, selected in the "
                      "host's plan, dispatched) and how the run ended, so you can tell whether your change reached execution.")
EVIDENCE_TEXT = {
    "B_ordinary_logs": (SHARED_EVIDENCE + " Feedback after each submission: the run-time logs of your artifact's matched runs and of "
                        "the deployed continuation (C0), with the evaluator's verdict (goals satisfied at the end, complete)." + SHARED_ATTRIBUTION),
    "C_structured_evidence": (SHARED_EVIDENCE + " Plus a structured diagnosis derived from them (binding check, part, neighbour and "
                              "deficit; run-time groups; the estimate shift of the later looks; an overview of the library decisions). "
                              "Feedback after each submission: the same logs and verdicts, plus a structured comparison with C0 per "
                              "repeat (goals gained and lost, labels)." + SHARED_ATTRIBUTION),
}
TOOLS = [
    {"name": "list_files", "description": "The read-only source files you may read.", "input_schema": {"type": "object", "properties": {}}},
    {"name": "read_file", "description": "Read a listed source file (read-only).",
     "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "offset": {"type": "integer"}, "limit": {"type": "integer"}}, "required": ["path"]}},
    {"name": "evidence", "description": ("The evidence of one development case (its view and logs), as JSON text. Long texts come in "
                                          "parts: pass `offset` (characters) to read on."),
     "input_schema": {"type": "object", "properties": {"case": {"type": "string"}, "offset": {"type": "integer"}}, "required": ["case"]}},
    {"name": "feedback", "description": ("The feedback of one of your earlier rounds (1-based). The tool result after a submission is a compact page "
                                          "with every case's outcome; pass `case` for that case's run logs and verdicts, or no case for the whole "
                                          "feedback; read on from `offset` (characters)."),
     "input_schema": {"type": "object", "properties": {"round": {"type": "integer"}, "case": {"type": "string"}, "offset": {"type": "integer"}}, "required": ["round"]}},
    {"name": "plan_check", "description": ("Run your module on one development case's view in the sandbox, validate the output, and plan it with the "
                                            "deployed planner and checks on the estimate (no execution, no simulator). Joint margins come from the "
                                            "capture's kinematics cache; any other joint margin is reported as not verified. Counted."),
     "input_schema": {"type": "object", "properties": {"code": {"type": "string"}, "case": {"type": "string"}}, "required": ["code", "case"]}},
    {"name": "submit", "description": ("Submit ONE artifact for this round: `code` (a module defining intervene(view)) and `artifact` (the capability "
                                       "record, schema att3.p1b.capability_artifact.v1), or a Type II gap report (artifact with type II_new_primitive, "
                                       "no code). The round's matched execution then runs on every development case; you receive the feedback."),
     "input_schema": {"type": "object", "properties": {"code": {"type": "string"}, "artifact": {"type": "object"}}, "required": ["artifact"]}},
    {"name": "finish", "description": "End the session (your final artifacts and gap reports are the ones submitted).",
     "input_schema": {"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"]}},
]


BV_CPT = 2.5                                                            # acquisition_budget_v2.CHARS_PER_TOKEN


def _plain(x):
    """Messages as JSON-able data (SDK content blocks dumped), for the size estimate."""
    if isinstance(x, list):
        return [_plain(v) for v in x]
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    return x.model_dump() if hasattr(x, "model_dump") else x


def _sha(x):
    return hashlib.sha256((x if isinstance(x, str) else json.dumps(x, sort_keys=True, default=str)).encode()).hexdigest()


def session_header(name):
    """The first line of a session's system prompt. It names the session only, so that no two sessions share a cached
    prompt prefix (the transport caches automatically at the end of each request): cache reads, and with them the
    sessions' costs, stay per session. It carries no information about other sessions."""
    return f"Session {name}. You work alone; no other session's work is visible to you.\n\n"


def _allowance_text(cfg):
    f0, fr = cfg.get("allowance_first"), cfg.get("allowance_revision")
    if f0 is None and fr is None:
        return ""
    lim = lambda f: "no limit" if f is None else f"${f * cfg['max_cost_usd']:.2f}"   # noqa: E731
    return (f" Phase allowances: the investigation before your first submission may spend {lim(f0)}, each"
            f" revision after a feedback {lim(fr)}; past an allowance only submit and finish are answered until"
            f" the next feedback (an allowance never ends the session).")


def task_text(condition, cases, cfg):
    return f"""You are generating verified interventions for a robot rearrangement system.
Objective: increase COMPLETE recoveries at refusals where the existing capability library does not completely recover the
task, from the captured decision state, within the deployed checks, the move and step budget and the goal predicate,
without lost goals, regressions or safety events. A generated intervention is judged only by matched execution.
Development cases (opaque labels; the existing library did not completely recover any of them): {', '.join(cases)}.
Your code must be general: it must not refer to case labels, task identities or seeds, and it is also run on cases you
never see. You may conclude that no admissible intervention exists and file a Type II gap report instead.
{EVIDENCE_TEXT[condition]}

Rules (not negotiable; enforced by the host):
- Type I only is executed: compositions of the existing pick-and-place steps inside the trained skill ranges, through the
  restricted interface below. Anything else (pushing, nudging, sliding, partial gripper opening, contact-tolerant or
  in-hand regrasp, new motions) is Type II: a proposal with evidence, a draft safety contract and a test plan; never run.
- You cannot change, and must not propose changing as Type I, any check, bound, constant, evaluator, goal predicate,
  safety monitor, protocol, authorization record or protected dataset. A proposal to change a check is a safety-contract
  proposal (Type II), decided separately.
- Your code receives only the decision view; it never sees simulator truth.

{I.DOC}

Budget: {cfg['max_rounds']} submission rounds (one artifact or gap report per round), {cfg['max_plan_checks']} plan_check calls,
${cfg['max_cost_usd']:.2f} of model use, {cfg['max_turns']} turns.{_allowance_text(cfg)} The artifact record must follow the schema in
docs/scale001/m10/ddce/att3/p1b/capability_artifact.schema.json (read_file). The host fills implementation_sha256 (from your
exact code), provenance, version and parent_version (a resubmitted id is a revision of its last version): any values you
give for these fields are replaced. Feedback refers to your own runs and the deployed continuation (C0) only."""


class Session:
    """One independent agent session. `step(system, messages, tools, plan)`: the transport (metered_step(...) in a
    real run; a fake in tests). `bundles`: case -> evidence bundle (this condition's). `snapshots`: case -> snapshot
    path (host only). `plan_checker(snapshot_path, output) -> dict`."""

    def __init__(self, name, condition, step, bundles, views, snapshots, run_dir, cfg=None, plan_checker=None, runner=RN.run):
        assert condition in E.CONDITIONS
        self.name, self.condition, self.step = name, condition, step
        self.cfg = {**CFG, **(cfg or {})}
        self.bundles, self.views, self.snapshots = bundles, views, snapshots   # no panel membership in a session (R-14)
        self.feedback_texts, self.t_start, self.active_s, self._t_enter = [], time.time(), 0.0, None
        self.delivered = []                     # pages in the next request, consumed only once a request carries them (R-09)
        self.phase_cost0, self.last_prompt, self.refusals = 0.0, None, []   # phase start; provider-reported last prompt
        self.dir = Path(run_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.plan_checker, self.runner = plan_checker or subprocess_plan_check, runner
        self.system = session_header(name) + task_text(condition, sorted(bundles), self.cfg)
        self.messages = [{"role": "user", "content": "Begin. Use `evidence` to read the development cases."}]
        self.cost, self.turns, self.round, self.plan_checks, self.prev_start, self.failed_usd = 0.0, 0, 0, 0, None, 0.0
        self.usage = {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}
        self.pending, self.ended, self.submissions, self.requests = None, None, [], []
        (self.dir / "code").mkdir(exist_ok=True)
        self.record({"kind": "session_start", "condition": condition, "system_sha256": _sha(self.system), "tools_sha256": _sha(TOOLS),
                     "evidence_bundle_sha256": {c: _sha(b) for c, b in bundles.items()}, "cfg": self.cfg})

    # ------------------------------------------------------------------ records (append-only; RL-ready, §9)
    def record(self, row):
        row = {"session": self.name, "condition": self.condition, "round": self.round, "episode_id": f"{self.name}/{self.condition}/{self.round}",
               "t": round(time.time(), 3), **row}
        with open(self.dir / "transitions.jsonl", "a") as f:
            f.write(json.dumps(row, default=str) + "\n")

    # ------------------------------------------------------------------ tools
    def _cap(self, s, offset=0, more=""):
        s = s if isinstance(s, str) else json.dumps(s, default=str)
        off, n = max(0, int(offset or 0)), self.cfg["tool_result_chars"]
        part = s[off:off + n]
        rest = len(s) - off - len(part)
        return part if rest <= 0 else part + f"\n...[{rest} more characters; {more}offset={off + len(part)}]"

    def tool(self, name, args):
        if name == "list_files":
            return json.dumps(list(READABLE)), False
        if name == "read_file":
            p = args.get("path")
            if p not in READABLE:
                return f"not readable: {p!r} (see list_files)", True
            txt = (ROOT / p).read_text()
            off, lim = max(0, int(args.get("offset") or 0)), min(max(1, int(args.get("limit") or self.cfg["max_read_chars"])), self.cfg["max_read_chars"])
            part, rest = txt[off:off + lim], max(0, len(txt) - off - lim)
            return part + (f"\n...[{rest} more characters; call read_file with path={p!r}, offset={off + len(part)}]" if rest else ""), False
        if name == "evidence":
            c = args.get("case")
            if c not in self.bundles:
                return f"unknown case {c!r}", True
            return self._cap({"view": self.views[c], **self.bundles[c]}, args.get("offset"), f"call evidence with case={c!r}, "), False
        if name == "feedback":
            k = args.get("round")
            if not isinstance(k, int) or not 1 <= k <= len(self.feedback_texts):
                return f"no feedback for round {k!r} (rounds with feedback: 1..{len(self.feedback_texts)})", True
            c = args.get("case")
            if c is None:
                return self._cap(self.feedback_texts[k - 1], args.get("offset"), f"call feedback with round={k}, "), False
            cases = (json.loads(self.feedback_texts[k - 1]).get("cases") or {})
            if c not in cases:
                return f"no case {c!r} in round {k}'s feedback", True
            return self._cap(cases[c], args.get("offset"), f"call feedback with round={k}, case={c!r}, "), False
        if name == "plan_check":
            c = args.get("case")
            if c not in self.views:
                return f"unknown case {c!r}", True
            code = args.get("code")
            if not isinstance(code, str) or len(code) > self.cfg["max_code_chars"]:
                return f"code must be a string of at most {self.cfg['max_code_chars']} characters", True
            if self.plan_checks >= self.cfg["max_plan_checks"]:
                return "plan_check limit reached for this session", True
            self.plan_checks += 1
            run = self.runner(code, self.views[c])                          # panel-independent checks only (R-14)
            res = {"sandbox": {k: run.get(k) for k in ("stage", "static", "error", "interface_error", "stdout")}}
            if run["output"] is not None:
                res["plan"] = self.plan_checker(self.snapshots[c], run["output"])
            self.record({"kind": "plan_check", "case": c, "code_sha256": _sha(args.get("code") or ""), "stage": run.get("stage"),
                         "action": (res.get("plan") or {}).get("action"), "reason": (res.get("plan") or {}).get("reason")})
            return self._cap(res), False
        raise ValueError(f"unknown tool {name!r}")

    def _host_fields(self, art, code):
        """The record with the host-owned fields filled from the exact submitted bytes and this session (R-12): the
        agent never computes a digest. A resubmitted id is a revision: version +1, parent_version its last version."""
        art = copy.deepcopy(art)
        aid = art.get("id") if isinstance(art.get("id"), str) else None
        prev = [s for s in self.submissions if s["artifact"].get("id") == aid] if aid else []
        art["version"] = prev[-1]["artifact"]["version"] + 1 if prev else 1
        art["parent_version"] = prev[-1]["artifact"]["version"] if prev else None
        art["implementation_sha256"] = AR.sha(code or "")
        art["provenance"] = {"session": self.name, "condition": self.condition, "revision": self.round, "model": self.cfg["model"],
                             "effort": self.cfg["effort"], "ledger_ref": f"sessions/{self.name}/api_meter.jsonl",
                             "evidence_bundle_sha256": _sha(self.bundles)}
        return art, (prev[-1]["label"] if prev else None)

    def _submission(self, args):
        """Validate the submission's shape BEFORE hashing or any processing (R-12, F9)."""
        art, code = args.get("artifact"), args.get("code")
        if not isinstance(art, dict):
            return None, "submission refused: artifact must be an object"
        if code is not None and not isinstance(code, str):
            return None, "submission refused: code must be a string (omit it for a Type II gap report)"
        if code is not None and len(code) > self.cfg["max_code_chars"]:
            return None, f"submission refused: code longer than {self.cfg['max_code_chars']} characters"
        art, parent = self._host_fields(art, code)
        bad = AR.submission_problems(art, code)
        if not bad and art["type"] == "I_composition":
            if code is None:
                bad = ["a Type I artifact needs code"]
            else:
                bad = RN.static_problems(code)                          # panel-independent (R-14)
        if bad:
            return None, "submission refused (fix and submit again; this does not use a round): " + "; ".join(bad[:12])
        return {"artifact": art, "code": code if art["type"] == "I_composition" else None, "code_sha256": AR.sha(code or ""),
                "parent_label": parent}, None

    # ------------------------------------------------------------------ loop
    def _chars(self):
        return len(self.system) + len(json.dumps(TOOLS)) + len(json.dumps(_plain(self.messages), default=str))

    def prompt_tokens_bound(self, char_tokens, chars=None):
        """Tokens the next request can carry. The frozen estimate (2.5 characters per token) misses what has no
        characters in the request JSON: the model keeps earlier thinking in the context, and with display "omitted"
        its text is empty. So the bound is also the provider's reported size of the last request plus its reply,
        plus the new characters since. With server-side context editing the request JSON keeps cleared content, so
        the provider-reported size alone is the bound (clearing only removes tokens)."""
        if self.last_prompt is None:
            return char_tokens
        grown = self.last_prompt["tokens"] + max(0, (self._chars() if chars is None else chars) - self.last_prompt["chars"]) / BV_CPT
        return grown if self.cfg.get("context_editing") else max(char_tokens, grown)

    def feedback_request(self, results, n_after):
        """The exact next request that would carry this submission's feedback (R-F3): the conversation, this turn's
        results so far, the "not run" results of the `n_after` later calls, and a worst-case feedback page: the
        tool_result_chars limit of characters that ALL escape in the request JSON (a '"' doubles), plus the paging
        note and the status line."""
        filler = '"' * self.cfg["tool_result_chars"] + "x" * (120 + len(self.status()))
        later = [{"type": "tool_result", "tool_use_id": "toolu_" + "x" * 24, "content": "not run: a submission ends the round", "is_error": True}] * n_after
        msgs = self.messages + [{"role": "user", "content": results + later + [{"type": "tool_result", "tool_use_id": "toolu_" + "x" * 24, "content": filler}]}]
        return msgs

    def _feedback_reservation(self, results, n_after=0):
        """The M9-R1-A lesson: a submission is accepted only if the request that carries its feedback can still be
        paid, bounded on the serialized size of that request (acquisition_budget_v2.request_bound_usd, reused).
        Otherwise it is refused (no round used)."""
        import acquisition_budget_v2 as BV
        import scale001_m3_coder as M3
        msgs = self.feedback_request(results, n_after)
        chars = len(self.system) + len(json.dumps(TOOLS)) + len(json.dumps(_plain(msgs), default=str))
        toks = self.prompt_tokens_bound(M3.cost_bound(self.cfg, self.system, msgs, TOOLS, None)[1], chars)
        need = BV.request_bound_usd(self.cfg["model"], toks, int(self.cfg["max_tokens"]))
        plan = {"allowed": self.cost + need <= self.cfg["max_cost_usd"] + 1e-12, "reserved_for_the_feedback_request_usd": round(need, 6),
                "spent_usd": round(self.cost, 6), "cap_usd": self.cfg["max_cost_usd"], "est_prompt_tokens": int(toks), "request_chars": chars}
        if plan["allowed"]:
            return None
        self.refusals.append(plan)
        return (f"submission refused: the session could not pay the request that carries its feedback "
                f"(${plan['spent_usd']:.2f} spent + ${plan['reserved_for_the_feedback_request_usd']:.2f} > ${plan['cap_usd']:.2f}). Call finish.")

    def _allowance(self):
        """None, or why only submit and finish are answered now."""
        k = "allowance_first" if self.round == 0 else "allowance_revision"
        f = self.cfg.get(k)
        if f is None or self.cost - self.phase_cost0 < f * self.cfg["max_cost_usd"]:
            return None
        what = "investigation" if self.round == 0 else "revision"
        return (f"{what} allowance spent (${self.cost - self.phase_cost0:.2f} of ${f * self.cfg['max_cost_usd']:.2f}): only submit and finish "
                f"are answered until your next submission's feedback")

    def _end(self, reason, kind=None):
        """End the session once, with a termination record (Codex D6): the reason, its kind, the spend, the remaining
        budget and whether a revision was still affordable at that point."""
        if self.ended is not None:
            return
        self.ended = reason
        self.record({"kind": "end", "reason": reason, "end_kind": kind or {"turn limit": "turns", "all submission rounds used": "rounds",
                                                                          "active-time limit": "active_time"}.get(reason, "host"),
                     **self.budget_state()})

    def budget_state(self):
        """Spent and remaining budget, and whether a revision is affordable from here under the frozen cold bound: the
        next request (reading the feedback) plus the request that carries a new submission's feedback (the reservation)."""
        import acquisition_budget_v2 as BV
        import scale001_m3_coder as M3
        toks = self.prompt_tokens_bound(M3.cost_bound(self.cfg, self.system, self.messages, TOOLS, None)[1])
        one = BV.request_bound_usd(self.cfg["model"], toks, int(self.cfg["max_tokens"]))
        return {"spent_usd": round(self.cost, 6), "remaining_usd": round(self.cfg["max_cost_usd"] - self.cost, 6), "next_request_bound_usd": round(one, 6),
                "revision_affordable": self.cost + 2 * one <= self.cfg["max_cost_usd"] + 1e-12}

    def _over(self):
        if self.turns >= self.cfg["max_turns"]:
            return "turn limit"
        if self.round >= self.cfg["max_rounds"]:
            return "all submission rounds used"
        if self._active() >= self.cfg["max_wall_s"]:
            return "active-time limit"                                  # waits between rounds are not counted (R-05)
        return None

    def _active(self):
        return self.active_s + (time.time() - self._t_enter if self._t_enter is not None else 0.0)

    def _sanitized(self, name, args):
        """A tool action as recorded: scalar arguments as given (bounded), code stored once by hash (code/<sha>.py)."""
        out = {}
        for k, v in sorted(args.items()):
            if k == "code" and isinstance(v, str):
                h = AR.sha(v)
                f = self.dir / "code" / f"{h}.py"
                if not f.exists():
                    f.write_text(v)
                out["code_sha256"] = h
            elif k == "artifact":
                out["artifact_sha256"] = _sha(v)
            elif isinstance(v, (int, float, bool)) or v is None:
                out[k] = v
            else:
                out[k] = str(v)[:200]
        return out

    def advance(self):
        """Run model turns until a submission is pending or the session ends. Returns ("submit", submission) or
        ("end", reason). Only the time inside advance() counts against max_wall_s."""
        if self.pending is not None:
            raise RuntimeError("deliver the pending round's feedback first")
        self._t_enter = time.time()
        try:
            return self._advance()
        finally:
            self.active_s += time.time() - self._t_enter
            self._t_enter = None

    def _advance(self):
        import acquisition_budget_v2 as BV
        import acquisition_harness_v2 as HV
        import scale001_m3_coder as M3
        while self.ended is None:
            end = self._over()
            if end:
                self._end(end)
                break
            toks = self.prompt_tokens_bound(M3.cost_bound(self.cfg, self.system, self.messages, TOOLS, None)[1])
            now = time.time()
            plan = BV.plan_request(self.cfg["model"], self.cfg["max_cost_usd"], self.cost, toks, int(self.cfg["max_tokens"]), self.prev_start, now)
            if not plan["send"]:
                self._end(f"cost limit (cold bound): {self.cost:.4f} + {plan['bound_usd']:.4f} > {self.cfg['max_cost_usd']}", "cost")
                break
            self.prev_start = now
            try:
                r = self.step(self.system, self.messages, TOOLS, plan)
            except BaseException as e:                                  # the meter settles a failed request at its bound
                self.requests.append({"plan": plan, "error": type(e).__name__})
                self.cost += plan["bound_usd"]
                self.failed_usd += plan["bound_usd"]                    # reported apart for the reconciliation (F10)
                self.record({"kind": "request_failed", "error": f"{type(e).__name__}: {e}"[:400], "charged_usd": plan["bound_usd"]})
                raise
            rid = getattr(r, "id", None)
            self.requests.append({"plan": plan, "error": None, "request_id": rid})
            if self.delivered:                                          # these pages reached the model in this request
                self.record({"kind": "consumed", "request_id": rid, "turn": self.turns + 1, "pages": self.delivered})
                self.delivered = []
            self.turns += 1
            fu = HV.full_usage(r)
            self.last_prompt = {"tokens": sum(int(fu.get(k) or 0) for k in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"))
                                + int(fu.get("output_tokens") or 0), "chars": self._chars()}   # what the next request carries at least
            c, why = BV.usage_cost_v2(self.cfg["model"], fu)
            charged = plan["bound_usd"] if c is None else c
            self.cost += charged
            for k in self.usage:
                self.usage[k] += int(fu.get(k) or 0)
            calls = [b for b in r.content if b.type == "tool_use"]
            self.record({"kind": "model_turn", "turn": self.turns, "stop_reason": r.stop_reason, "usage": fu, "charged_usd": round(charged, 6),
                         "bound_usd": plan["bound_usd"], "unpriced": why, "text": [b.text for b in r.content if b.type == "text"],
                         "request_id": rid, "tool_calls": [{"name": b.name, "input_sha256": _sha(b.input),
                                                            "args": self._sanitized(b.name, b.input if isinstance(b.input, dict) else {})} for b in calls]})
            self.messages.append({"role": "assistant", "content": r.content})
            if not calls:
                self._end(f"model stopped ({r.stop_reason}) without a tool call", "model_stop")
                break
            results, submit = [], None
            for i, b in enumerate(calls):
                args = b.input if isinstance(b.input, dict) else {}
                if self.ended is not None:                              # finish ended the session: later calls never run (Neon C7.3)
                    results.append({"type": "tool_result", "tool_use_id": b.id, "content": "not run: the session has ended", "is_error": True})
                    continue
                if submit is not None:
                    results.append({"type": "tool_result", "tool_use_id": b.id, "content": "not run: a submission ends the round", "is_error": True})
                    continue
                if b.name == "finish":
                    self.record({"kind": "finish", "summary": str(args.get("summary", ""))[:4000]})
                    self._end("finished by the agent", "agent_finish")
                    results.append({"type": "tool_result", "tool_use_id": b.id, "content": "Stopped."})
                    continue
                if b.name == "submit":
                    sub, err = self._submission(args)
                    if not err:
                        err = self._feedback_reservation(results, len(calls) - i - 1)
                    if err:
                        results.append({"type": "tool_result", "tool_use_id": b.id, "content": err, "is_error": True})
                        self.record({"kind": "submission_refused", "why": err[:2000]})
                    else:
                        submit = (b.id, sub)
                    continue
                t0 = time.time()
                block = self._allowance()
                try:
                    out, is_err = (block, True) if block else self.tool(b.name, args)
                except Exception as e:  # noqa: BLE001  (a host fault is reported to the agent, never swallowed)
                    out, is_err = f"tool failed: {type(e).__name__}: {e}"[:400], True
                self.record({"kind": "tool", "name": b.name, "args": self._sanitized(b.name, args), "args_sha256": _sha(args), "output_sha256": _sha(out),
                             "is_error": is_err, "wall_s": round(time.time() - t0, 3)})
                if b.name == "feedback" and not is_err:
                    lab = self.submissions[args["round"] - 1]["label"] if isinstance(args.get("round"), int) and 0 < args["round"] <= len(self.submissions) else None
                    self.delivered.append({"kind": "feedback_page", "round": args.get("round"), "case": args.get("case"), "offset": args.get("offset") or 0,
                                           "label": lab, "chars_shown": len(out), "sha256": _sha(out)})
                results.append({"type": "tool_result", "tool_use_id": b.id, "content": out + self.status(), **({"is_error": True} if is_err else {})})
            if submit is not None:
                self.round += 1
                sid, sub = submit
                sub["label"] = f"G_{self.name}_r{self.round}"
                self.pending = {"results": results, "tool_use_id": sid, "submission": sub}
                self.submissions.append(sub)
                self.record({"kind": "submission", "label": sub["label"], "artifact_id": sub["artifact"].get("id"), "type": sub["artifact"].get("type"),
                             "version": sub["artifact"]["version"], "parent_version": sub["artifact"]["parent_version"], "parent_label": sub["parent_label"],
                             "code_sha256": sub["code_sha256"], "artifact_sha256": _sha(sub["artifact"])})
                return "submit", sub
            self.messages.append({"role": "user", "content": results})
        return "end", self.ended

    def deliver(self, feedback):
        """This session's feedback for its pending submission (feedback_visible: development results only)."""
        if self.pending is None:
            raise RuntimeError("no pending submission")
        I.assert_runtime_only(feedback, "feedback", allow_evaluator=True)
        p, self.pending = self.pending, None
        full = json.dumps(feedback, default=str)
        self.feedback_texts.append(full)
        k = len(self.feedback_texts)
        first = json.dumps(E.compact(feedback, self.condition), default=str) if feedback.get("cases") else full   # Codex D6: compact first page
        text = self._cap(first, 0, f"call feedback with round={k}, ")
        self.phase_cost0 = self.cost                                    # a revision allowance starts with the feedback
        self.messages.append({"role": "user", "content": p["results"] + [{"type": "tool_result", "tool_use_id": p["tool_use_id"], "content": text + self.status()}]})
        (self.dir / "feedback").mkdir(exist_ok=True)
        (self.dir / "feedback" / f"round{len(self.feedback_texts)}.json").write_text(full)
        page = {"kind": "feedback_page", "round": k, "offset": 0, "case": None, "compact": bool(feedback.get("cases")), "label": p["submission"]["label"],
                "sha256": _sha(text), "feedback_sha256": _sha(feedback), "chars_shown": len(text), "chars_total": len(full)}
        self.delivered.append(page)
        self.record({**page, "kind": "feedback_generated"})            # consumed only once a later request carries it

    def close(self):
        """Pages delivered but carried by no request are recorded as unread (R-09); the session's budget state at the
        close is recorded. Idempotent (Neon N8: closed in every exit path)."""
        if getattr(self, "_closed", False):
            return []
        self._closed = True
        if self.delivered:
            self.record({"kind": "unread", "pages": self.delivered})
        self.record({"kind": "closed_state", "ended": self.ended, **self.budget_state()})
        return list(self.delivered)

    def status(self):
        c = self.cfg
        return (f"\n[status: turn {self.turns}/{c['max_turns']} | rounds {self.round}/{c['max_rounds']} | plan_check {self.plan_checks}/{c['max_plan_checks']} | "
                f"est. ${self.cost:.2f} of ${c['max_cost_usd']:.2f}{self._allowance_status()}]")

    def _allowance_status(self):
        f = self.cfg.get("allowance_first" if self.round == 0 else "allowance_revision")
        return "" if f is None else f" | phase allowance ${self.cost - self.phase_cost0:.2f} of ${f * self.cfg['max_cost_usd']:.2f}"

    def summary(self):
        return {"session": self.name, "condition": self.condition, "turns": self.turns, "rounds": self.round, "plan_checks": self.plan_checks,
                "cost_usd": round(self.cost - self.failed_usd, 6), "failed_charged_usd": round(self.failed_usd, 6),
                "charged_usd": round(self.cost, 6), "usage": self.usage, "ended": self.ended, "submissions": [s["label"] for s in self.submissions],
                "requests": self.requests, "active_s": round(self._active(), 3), "unread_pages": len(self.delivered)}                              # acquisition_harness_v2.reconcile reads requests and cost_usd


def subprocess_plan_check(snapshot_path, output, timeout=180):
    """plan_check in the CPU planner interpreter (numpy, the deployed modules), never the GPU."""
    r = subprocess.run([PLAN_CHECK_PY, str(HERE / "p1b_plancheck.py")], input=json.dumps({"snapshot": str(snapshot_path), "output": output}),
                       capture_output=True, text=True, timeout=timeout, cwd=ROOT, env={"PATH": "/usr/bin", "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": str(ROOT)})
    if r.returncode != 0:
        return {"valid": None, "error": f"plan_check failed in the host (exit {r.returncode}); not counted against your code"}
    return json.loads(r.stdout)
