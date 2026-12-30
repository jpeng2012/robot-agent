#!/usr/bin/env python3
"""SCALE001-M10 block handover, resumed acquisition (stage e2e_ho_resume, run m10ho_resume1). IMPLEMENTED 2026-12-12 (turn 72),
CPU tests only; NOT AUTHORIZED: the run needs the user's written record. Design: docs/scale001/m10/handover/RESUME_DESIGN.md;
implementation notes: RESUME_IMPLEMENTATION.md.

One session with a fresh conversation that starts from the archived version 3 of m10ho_acquire2 (sha 6e576ed3..., unmodified)
and the persistent evidence, never from that session's transcript. Reused unchanged: the Stage 2 handover session
(m10_ho.HandoverSession over m10_e2e.StackSession: session loop, cost guard, meter, truncation recovery, feedback records,
submit rules, candidate report), acquisition_harness_v2 (hash-pinned), acquisition_autoscore (every save scored in the same
tool call), the seed pattern of m10_tree.TreeSession._ask (a synthetic first reply saves the starting program, no model
request; m10_compose3.checked drops it from reconciliation), m10_acq.apply_edits, the Stage 2 tool host and the paid runner
m10_compose3.run. New here, in this module only:
  RouteHost          the automatic score of every save goes to the tool host's continuation op (panel of 15 situations); the
                     optional local_score tool goes to the local score op
  ResumeSession      version 1 = the archived v3, saved by the synthetic first reply; its tool result carries the resume
                     introduction and the earlier session's notes (so the cost guard counts exactly what is sent);
                     save_program/check_program accept code, or base + edits (resolved by m10_acq.apply_edits BEFORE the
                     unchanged pre-check and static check); the first agent save is refused unless the money remains for
                     reading its result AND one more revision (acquire2's continuation_reserve rule, for a save); local_score
                     (at most 2, never required); the continuation_score tool and the local-first rule are gone
  feasibility        the real session class under a scripted model and a fake host, at the measured acquire2 request profile

  .venv/bin/python m10_ho_resume.py prompt | feasibility | manifest | run        (prints to stderr: the shared coder modules redirect stdout)"""
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS

import acquisition_budget_v2 as BV
import acquisition_harness_v2 as AH
import m10_acq as ACQ
import m10_e2e as E
import m10_ho as HO
import m10_ho_resume_panel as RP
import m10_library as ML
import m7_library_access as ACC
import m7_library_execution as LX
import m8_harness as H
import scale001_m3_coder as M3
import scale001_m4a1_coder as A1

ROOT = Path(__file__).resolve().parent
DOCS = HO.DOCS
STAGE, RUN, EXPERIMENT = "e2e_ho_resume", "m10ho_resume1", HO.EXPERIMENT          # the library grant names the handover experiment
OUT = RP.RES / "runs"
AUTH = DOCS / "m10ho_resume1_authorization.json"
LEDGER = RP.DATA / "gpu_ledger_resume.jsonl"
CONT_MAX, LOCAL_MAX = 4, 2                                       # = m10_ho_resume_toolhost.CONT_MAX; local scores are optional
GPU_H = round(CONT_MAX * RP.worst_h(RP.panel_items()["items"]) + LOCAL_MAX * RP.LOCAL_WORST_H + 0.005, 2) if RP.SUPP_SRC.exists() else None
CFG = {**HO.CFG, "max_turns": 25, "max_requests": 24, "max_score_calls": CONT_MAX, "max_saves": CONT_MAX, "max_wall_s": 6 * 3600, "label_prefix": "ho_res",
       "local_score_max": LOCAL_MAX}
CAPS = {"sessions": 1, "session_usd_cap": 4.0, "session_requests_cap": 24, "api_usd_cap": 4.0, "model_requests_cap": 24, "simulator_runs_cap": CONT_MAX + LOCAL_MAX,
        "gpu_h_cap": GPU_H, "extra_storage_gb": 0.55, "training": False, "downloads": 0}
FEEDBACK_CHARS = AH.RESULT_CHARS["score"] // 2       # 7,000: the per-score text the harness's post-score reservation already allows for
SEED_NOTE = "The earlier session's version 3, unchanged (sha256 6e576ed3...): saved here as version 1 at the start of this session."

# ------------------------------------------------------------------ tools (as Stage 2, with the save forms, local_score, no continuation_score)
_EDITS = {"type": "array", "description": "Exact replacements applied in order to the base version; each old text must occur exactly once.",
          "items": {"type": "object", "properties": {"old": {"type": "string"}, "new": {"type": "string"}}, "required": ["old", "new"], "additionalProperties": False}}
_by = {t["name"]: t for t in HO.HO_TOOLS}
SAVE = {"name": "save_program",
        "description": "Save a version of the capability (one Python file defining class RecoveryCapability): either code (the whole file), or base (the number of a saved "
                       "version) with edits. Statically checked and pre-checked, never run on the host; saved versions never change. Every saved version is scored "
                       "automatically with the policy on the panel; the result comes back as this call's result.",
        "input_schema": {"type": "object", "properties": {"code": {"type": "string"}, "base": {"type": "integer"}, "edits": _EDITS, "note": {"type": "string"}}, "additionalProperties": False}}
CHECK = {**_by["check_program"], "description": _by["check_program"]["description"] + " Takes code, or base with edits, as save_program does.",
         "input_schema": {"type": "object", "properties": {"code": {"type": "string"}, "base": {"type": "integer"}, "edits": _EDITS, "case": {"type": "string"}},
                          "required": ["case"], "additionalProperties": False}}
LOCAL = {"name": "local_score",
         "description": f"Optional, at most {LOCAL_MAX} per session: the local score of a saved version (your program alone; the robot then holds still), as described "
                        "above. Takes about 10 to 20 minutes of simulation; the result comes back as this call's result.",
         "input_schema": {"type": "object", "properties": {"version": {"type": "integer"}}, "required": ["version"], "additionalProperties": False}}
RESUME_TOOLS = [_by["run_python"], SAVE, CHECK, LOCAL, _by["submit"]]

# ------------------------------------------------------------------ the Stage 2 text, changed where the session differs
RESUMING = """An earlier session worked on this task and saved three versions; you do not have its conversation. Its version 3,
unchanged, is your version 1: it was saved in your name at the start of this session and scored, and its result is the first
tool result you see. /evidence/resume/ holds that session's versions (programs/, provenance.json), the note it wrote with each
save, including a fourth version it could not save (notes.json), the local scores it received (local_scores/), and one
earlier continuation run of its version 3 on part of the panel (continuation_turn70/). Nobody has told you what goes wrong."""
LOCAL_SCORE = """A local score (local_score, optional) runs your
capability in the simulator in each situation, rebuilt from the recording; your capability runs under the real limits, then the robot holds
still for a moment."""
SCORES = """

SCORES. Saving a version scores it automatically with the policy (a continuation score): in each situation of the panel the
episode is replayed up to the trigger, your program is called by the runtime trigger as in a real episode, and the policy
continues after it, for {budget} steps in all from the trigger (your program's steps count against them); the task's own check
decides. The panel (/evidence/resume/panel.json) has two sets, always reported separately. Set A: 10 situations whose replay
reproduces the recorded episode; each is compared with the policy alone from the same replay. Set B: the other 5 local
situations; their replay is not exactly the recorded episode, the policy alone was run from the same replay, and a pair counts
only if both runs reached the trigger in the same state. Per situation you get the outcome (completed_by_program,
completed_after_handback, completed_by_policy or not_completed_within_budget), the outcome of the policy alone, the pair (kept,
gained, lost, not_gained, or not comparable), your calls, your steps, the policy's steps after your last actions, and the
grippers at hand-back and at the end; per set the totals. After each continuation score /evidence/continuation/<label>/<case>/
holds what the robot recorded from the trigger on: camera images named by step (frames/, frames_native/), its joint states and
actions per step with who acted (steps.jsonl), the runtime's call log and your program's own records (calls.jsonl), and the
result (outcome.json). The policy is not exactly repeatable, so one gained or lost situation can be its own variation. A
continuation score takes about 45 minutes of simulation; at most {cont} in this session, version 1's included, one per saved
version. local_score(version) is optional and never required: at most {local} in this session.

EDITS. save_program takes either code (the whole file) or base (the number of a saved version) with edits: a list of exact
replacements {"old": ..., "new": ...}, applied in order; each old text must occur exactly once. The result is checked as a whole
file and saved as a new version; saved versions never change. check_program takes the same forms.

"""
EDITS = [
    (("No program has been written for this task.", "Nobody has told you what goes wrong."), RESUMING),
    (("Every version you save\nthat passes the static check is SCORED AUTOMATICALLY", "then the robot holds\nstill for a moment."), LOCAL_SCORE),
    (("\n\nTWO KINDS OF SCORE.", "You decide whether and when to use\nthem."), SCORES.rstrip("\n")),
    (("After the session, an automatic ranking orders", "which version goes on."), "After the session a reviewer decides which version goes on, from all of its scores."),
]


class RouteHost:
    """In front of the library host: the score of the shared save path is the continuation score; local_score is the local one."""

    def __init__(self, inner):
        self.inner, self.last = inner, None

    def __call__(self, op, **kw):
        if op == "score":
            self.last = self.inner("continuation", **kw)
            return self.last
        return self.inner("score" if op == "local" else op, **kw)

    def close(self):
        return self.inner.close()


def v3_text():
    t = RP.V3.read_text()
    if hashlib.sha256(t.encode()).hexdigest() != RP.V3_SHA:
        raise SystemExit("the archived v3 is not the frozen file; nothing was run")
    return t


class ResumeSession(HO.HandoverSession):
    def __init__(self, run_dir, step, host, items, cases, evidence=None, **k):
        self.seed, self.evidence, self.locals, self.edit_log, self.first_save_reservation = v3_text(), Path(evidence or RP.AGENT), [], [], None
        super().__init__(run_dir, step, host, items, cases, **{**{x: CFG[x] for x in ("max_turns", "max_requests", "max_score_calls", "max_saves", "max_wall_s", "label_prefix")}, **k})

    def system(self):
        text = E._edit(super().system(), EDITS)
        return text.replace("{budget}", str(HO.CONT_BUDGET)).replace("{cont}", str(CONT_MAX)).replace("{local}", str(LOCAL_MAX))

    def _ask(self, system, messages, tools, plan):
        if self.seed and len(messages) == 1:                     # m10_tree.TreeSession._ask: the starting version, saved by the loop's own path
            from anthropic.types import ToolUseBlock
            return NS(id=None, stop_reason="tool_use", usage=NS(input_tokens=0, output_tokens=0, cache_read_input_tokens=0, cache_creation_input_tokens=0),
                      content=[ToolUseBlock(type="tool_use", id="toolu_start", name="save_program", input={"code": self.seed, "note": SEED_NOTE})])
        return self.model(system, messages, RESUME_TOOLS, plan)

    def autonomous(self):
        """The Stage 2 session; its cost guard and reservations count exactly the tools this session sends."""
        saved = HO.HO_TOOLS
        HO.HO_TOOLS = RESUME_TOOLS
        try:
            out = super().autonomous()
        finally:
            HO.HO_TOOLS = saved
        out["resume"] = {"seeded": {"version": 1, "sha256": RP.V3_SHA, "model_request": False}, "edits": self.edit_log, "local_scores": self.locals,
                         "first_save_reservation": self.first_save_reservation, "continuation_scores": self.continuations}
        (self.dir / "resume_record.json").write_text(json.dumps(out["resume"], indent=1, default=str) + "\n")
        (self.dir / "session_record.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
        return out

    # ------------------------------------------------------------------ tools
    def _resolve(self, args):
        """code, or base + edits -> (code, provenance, refusal). The base must be a saved version whose file is unchanged."""
        if "base" not in args and "edits" not in args:
            return str(args.get("code", "")), {"base": None}, None
        if "code" in args:
            return None, None, "give either code or base with edits, not both"
        b = args.get("base")
        v = next((x for x in self.versions if x["version"] == b), None) if isinstance(b, int) and not isinstance(b, bool) else None
        if v is None:
            return None, None, f"no saved version {b}"
        src = (self.dir / "programs" / f"v{b}.py").read_text()
        if hashlib.sha256(src.encode()).hexdigest() != v["sha256"]:
            return None, None, f"version {b} on disk is not the saved one"
        if not isinstance(args.get("edits"), list) or not args["edits"]:
            return None, None, "edits must be a non-empty list"
        code, bad = ACQ.apply_edits(src, args["edits"])
        if bad:
            return None, None, "; ".join(bad)[:600]
        return code, {"base": b, "base_sha256": v["sha256"], "edits": len(args["edits"]), "edits_sha256": hashlib.sha256(json.dumps(args["edits"], sort_keys=True).encode()).hexdigest()}, None

    def first_save_reserve(self):
        """m10_ho.HandoverSession.continuation_reserve for the first agent save: after it, the session must still pay the cold
        bound of the request that carries its continuation result AND of one more request after a revised version is saved."""
        system, messages, results, remaining = self._v2_ctx
        m, out = self.cfg["model"], self.cfg["max_tokens"]
        toks = M3.cost_bound(self.cfg, system, messages + [{"role": "user", "content": results}], RESUME_TOOLS, None)[1]
        first = toks + AH.result_tokens_bound(["save_program"] + remaining)
        second = first + out + AH.result_tokens_bound(["save_program"])
        need = BV.request_bound_usd(m, first, out) + BV.request_bound_usd(m, second, out)
        return {"allowed": self.cost + need <= self.cfg["max_cost_usd"] + 1e-12, "spent_usd": round(self.cost, 6), "reserved_usd": round(need, 6), "cap_usd": self.cfg["max_cost_usd"],
                "est_prompt_tokens": int(toks), "first_request_tokens": int(first), "revision_request_tokens": int(second)}

    def _tool(self, name, args):
        if self.submitted:
            return super()._tool(name, args)
        if name in ("continuation_score", "score_program"):
            return f"unknown tool {name}", True
        if name == "local_score":
            return self._local(args)
        if name in ("save_program", "check_program"):
            code, prov, why = self._resolve(args)
            edits = args.get("edits")
            if why:
                return f"Not {'saved' if name == 'save_program' else 'run'} (nothing charged): {why}.", True
            args = {**({"note": args.get("note", "")} if name == "save_program" else {"case": args.get("case", "")}), "code": code}
            if name == "save_program":
                return self._save(args, prov, edits)
        return super()._tool(name, args)

    def _save(self, args, prov, edits=None):
        seeding = bool(self.seed) and not self.versions
        if not seeding and len(self.versions) == 1 and self.score_calls < self.cfg["max_score_calls"] and not self.pending():
            p = self.first_save_reserve()
            self.first_save_reservation = p
            self.v2_reservations.append({"turn": self.turns, "tool": "save_program (first agent save)", **p})
            if not p["allowed"]:
                return (f"Not saved and not scored (nothing charged): after this version's continuation score the session could not pay for reading it and for one "
                        f"more revised version (${p['spent_usd']:.2f} spent + ${p['reserved_usd']:.2f} reserved > ${p['cap_usd']:.2f}). Submit, or save nothing."), True
        n, self.host.last = len(self.versions), None
        out, err = super()._tool("save_program", args)
        if len(self.versions) > n:
            v = self.versions[-1]
            v["edit"] = {"seed": "m10ho_acquire2 v3", "sha256": RP.V3_SHA} if seeding else prov
            if prov.get("base") is not None:
                (self.dir / "programs" / f"v{v['version']}.edits.json").write_text(json.dumps({**prov, "edits": edits}, indent=1) + "\n")
            self.edit_log.append({"version": v["version"], "sha256": v["sha256"], **v["edit"]})
            for s in v.get("scores") or []:
                s.setdefault("kind", "continuation")
            r = self.host.last
            if r is not None and r.get("ran"):
                res = r.get("result") or {}
                self.continuations.append({"version": v["version"], "label": f"{self.cfg['label_prefix']}_score{self.score_calls}_v{v['version']}", "turn": self.turns,
                                           "ok": r.get("result") is not None, "totals": res.get("criteria"), "items": (res.get("outcomes") or {}).get("items")})
        out = str(out)
        r = self.host.last
        if not err and r is not None and r.get("result") is not None and "Automatic acquisition score of version" in out:
            head = out[:out.index(":\n", out.index("Automatic acquisition score of version")) + 2]          # the panel result whole, not autoscore's 5,000-character cut
            out = head + json.dumps(r["result"], default=str)[:FEEDBACK_CHARS]
        out = out.replace("Automatic acquisition score of version", "Automatic continuation score of version").replace(
            f"({A1.R1.COND}; charged to the score budget, now", "(panel; continuation scores used:")
        if seeding and not err:
            out = self.introduction() + out
        return out, err

    def introduction(self):
        notes = json.loads((self.evidence / "resume/notes.json").read_text())["notes"]
        text = "\n".join(f"- {'version ' + str(x['version']) if x['saved'] else 'a fourth version (not saved)'}: {x['note']}" for x in notes)
        return ("RESUMED SESSION. /evidence/resume/ holds the earlier session's versions, notes and local scores and an earlier continuation run of its version 3; "
                "/evidence/continuation/ receives each continuation score of this session. The earlier session's notes, as it wrote them with each save:\n"
                f"{text}\n\nVersion 1 of this session (that session's version 3, unchanged): ")

    def candidate_report(self):
        """Turn 75 (Resume1 closure, audit D-2 item 3): the inherited report lists every score of a version under
        "local_scores"; here continuation and local scores are listed under their own keys. Selection is unchanged."""
        rep = super().candidate_report()
        for row, v in zip(rep["versions"], self.versions):
            s = v.get("scores") or []
            row["local_scores"] = [x for x in s if x.get("kind") == "local"]
            row["continuation_scores"] = [x for x in s if x.get("kind") == "continuation"]
        rep["note"] += "; best_local_score uses local scores only (scale001_m4a1_coder.select), so it is null when no local score was taken"
        (self.dir / "candidates.json").write_text(json.dumps(rep, indent=1, default=str) + "\n")
        return rep

    def _local(self, args):
        v = args.get("version")
        if not any(x["version"] == v for x in self.versions):
            return f"Refused: no saved version {v}.", True
        if len(self.locals) >= LOCAL_MAX:
            return f"Refused: the {LOCAL_MAX} local scores of this session are used.", True
        if self.pending():
            return "Refused: a score is outstanding. Read it first.", True
        p = self._v2_reserve_ok("local_score")                     # the request that carries its result must still fit (post-score reservation)
        if not p["allowed"]:
            return f"Not scored (nothing charged): the session could not pay for the request that carries it (${p['spent_usd']:.2f} spent + ${p['reserved_for_the_feedback_request_usd']:.2f} > ${p['cap_usd']:.2f}).", True
        label = f"{self.cfg['label_prefix']}_local{len(self.locals) + 1}_v{v}"
        r = self.host("local", program=str((self.dir / "programs" / f"v{v}.py").resolve()), label=label)
        res, detail = r.get("result"), str(r.get("detail") or r.get("host_error") or "")
        refused = res is None and (HO.LOCAL_FULL in detail or any(s in detail for s in A1.STOPS))
        if not refused:
            self.locals.append({"version": v, "label": label, "turn": self.turns, "ok": res is not None})
        self._record(kind="local_score", version=v, label=label, counted=not refused, detail=detail[:400])
        if res is None:
            return ("Not scored" + (" (not counted)" if refused else " (counted: the simulation ran)") + ": " + detail[:400]), True
        ver = next(x for x in self.versions if x["version"] == v)
        ver.setdefault("scores", []).append({"kind": "local", "local_score": len(self.locals), "selection_D": res.get("selection_D"), "eligible": res.get("eligible")})
        return f"Local score of version {v} ({len(self.locals)}/{LOCAL_MAX}):\n" + A1.AS.compact(res), False


# ------------------------------------------------------------------ hosts and the paid run (m10_compose3.run takes this module)
class ToolHost(HO.ToolHost):
    """The handover tool host with the resumed session's panel, agent folder and GPU ledger, and no API variable."""

    def __init__(self):
        import os
        env = {**{k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC")}, "M4_ACQ_ITEMS": str(HO.LOCAL), "M4_ACQ_EVIDENCE": str(RP.AGENT), "M4_ACQ_GPU_CAP_H": str(CAPS["gpu_h_cap"]),
               "M10_E2E_GPU_LEDGER": str(LEDGER), "M10_HO_CONT_ITEMS": str(RP.PANEL / "items.json"), "M10_HO_CONT_PREFIX": str(RP.PANEL / "prefix"),
               "M10_HO_CONT_BASELINE": str(RP.PANEL / "trusted/baseline.json"), "M10_HO_RES_TRACES": str(RP.PANEL / "trusted/baseline_prefix_B.json")}
        self.p = subprocess.Popen([str(M3.POLICY_PY), "-B", str(ROOT / "m10_ho_resume_toolhost.py")], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env, cwd=str(ROOT))


def names():
    return ["resume1"]


def session(name, d, step, host=None, evidence=None):
    grant = json.loads(AUTH.read_text()).get("library_execution") if AUTH.exists() else None
    its, chk, pre = HO.cases()
    inner = HO.Host(host or ToolHost(), grant, EXPERIMENT, M3.static_check, Path(d) / "composed", library=ACC.Library(ML.load()))
    return ResumeSession(d, step, RouteHost(inner), its, chk, evidence=evidence, precheck_cases=pre)


def prompt():
    with tempfile.TemporaryDirectory() as t:
        return ResumeSession(t, None, RouteHost(A1.FakeHost()), [], []).system()


# ------------------------------------------------------------------ feasibility: the real session class, scripted model, fake host
PROFILE = {"analysis_out": 1700, "analysis_result_chars": 4800, "save_out": {"edits": 9000, "full program": 14300}, "edit_chars": 6000, "submit_out": 1500,
           "actual_per_estimate": 1 / 1.2, "chars_per_output_token": 3.0}
SCENARIOS = {"short": (4, 2, 2, 1700), "long": (8, 3, 2, 1700), "long, 3k analysis replies": (8, 3, 2, 3000), "short, 3 revisions": (4, 2, 3, 1700)}


_BOUNDS = {}


class _Host:
    """CPU stand-in for the tool host: offline checks pass; a continuation returns a full-size 15-situation panel result."""

    def __init__(self, fb):
        self.fb, self.ops = fb, []

    def __call__(self, op, **kw):
        self.ops.append(op)
        if op == "bounds":
            if "b" not in _BOUNDS:
                _BOUNDS["b"] = A1.FakeHost()("bounds")              # the frozen bounds, read once in the policy environment
            return _BOUNDS["b"]
        if op == "check":
            return {"result": {"stage": "done", "status": "abstain", "evidence": "v", "n_actions": None}}
        if op == "run_python":
            return {"text": "x" * PROFILE["analysis_result_chars"], "is_error": False, "images": []}
        if op == "continuation":
            return {"result": self.fb, "ran": True, "detail": ""}
        return {"result": None, "detail": "not offered"}

    def close(self):
        pass


def panel_feedback_example():
    """A full-size panel result: every situation with the longest values its fields take."""
    p = RP.panel_items()
    row = {"outcome": "not_completed_within_budget", "baseline": "not_completed", "paired": "not_gained", "steps_under_program": 300, "policy_steps_after_handback": 600,
           "grippers_open_at_handback": [False, False], "grippers_open_at_end": [False, False],
           "calls": {"observation": 6, "physical": 1, "partial": 1, "failed": 1, "endings": {"returned": 1, "task_completed": 0, "episode_budget": 0, "error": 1, "ended_before_returning": 1}}}
    rows = {k: row for s in ("A", "B") for k in p["sets"][s]}
    comp = {k: {"comparable": k in p["sets"]["A"]} for k in rows}
    return RP.feedback(rows, p["sets"], comp, "ho_res_score1_v1")[0]


def simulate(scenario, saves="edits", cap=4.0, tmp=None):
    """One scripted session through ResumeSession, the cold-bound guard, the post-score and first-save reservations and the
    pricing of acquisition_budget_v2. Usage: the guard's estimate x actual_per_estimate, a cold cache after every
    continuation (the launch takes about as long as the cache lives), cached reads otherwise. Replies keep their output in
    the conversation (chars_per_output_token), which overstates context growth."""
    import ag001_coder as C1
    pre, mid, rev, aout = SCENARIOS[scenario]
    pr = PROFILE
    seq = [("run_python", aout)] * pre
    for _ in range(rev):
        seq += [("save_program", pr["save_out"][saves])] + [("run_python", aout)] * mid
    seq += [("submit", pr["submit_out"])]
    it, state = iter(seq), {"prev": 0, "cold": True, "k": 1}
    p = BV.PRICES_V2[CFG["model"]]

    def model(system, messages, tools, plan):
        kind, out = next(it, ("submit", pr["submit_out"]))
        n = int(plan["est_prompt_tokens"] * pr["actual_per_estimate"])
        read = 0 if state["cold"] else min(state["prev"], n)
        pad = "y" * int(out * pr["chars_per_output_token"])
        if kind == "save_program":
            body = {"note": "n", **({"base": state["k"], "edits": [{"old": "# version", "new": "# version" + pad[:pr["edit_chars"]]}]} if saves == "edits" else {"code": A1.CAP + f"# version {state['k']}\n# " + pad[:16000]})}
            state["k"] += 1
        else:
            body = {"code": "print(1) #" + pad} if kind == "run_python" else {"summary": "s"}
        r = C1.fake_response(("tool", kind, body))
        r.usage = NS(input_tokens=0, output_tokens=out, cache_read_input_tokens=read, cache_creation_input_tokens=n - read,
                     cache_creation={"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": n - read})
        state.update(prev=n, cold=kind == "save_program")
        return r
    with tempfile.TemporaryDirectory() as t:
        ev = Path(tmp or t) / "evidence"
        (ev / "resume").mkdir(parents=True, exist_ok=True)
        (ev / "resume/notes.json").write_text(json.dumps({"notes": [{"version": k, "saved": k < 4, "note": "z" * 1200} for k in (1, 2, 3, 4)]}))
        host = _Host(panel_feedback_example())
        s = ResumeSession(Path(tmp or t) / "s", model, RouteHost(host), ["case_01"], ["case_01"], evidence=ev, precheck_cases=["case_01"], max_cost_usd=cap)
        s.seed = A1.CAP + "\n# version\n" + "#" * 16000                 # the size of the archived v3 (16,158 characters)
        r = s.autonomous()
    read = sum(1 for f in r["feedback"] if f["processed"] and f["version"] and f["version"] > 1)
    return {"scenario": scenario, "saves": saves, "cap_usd": cap, "end": r["end"], "valid": r["valid"], "agent_versions_scored": len(s.continuations) - 1, "agent_results_read": read,
            "requests": s.turns - 1, "spent_usd": round(s.cost, 2), "first_save_reservation_usd": (s.first_save_reservation or {}).get("reserved_usd"),
            "first_request_estimate": s.guard_log[1]["est_prompt_tokens"] if len(s.guard_log) > 1 else None, "refused": [x["why"][:120] for x in s.refused]}


def feasibility():
    rows = [simulate(n, m, c) for c in (4.0, 3.0) for m in PROFILE["save_out"] for n in SCENARIOS]
    at4 = [r for r in rows if r["cap_usd"] == 4.0 and r["saves"] == "edits"]
    return {"cap_usd": CFG["max_cost_usd"], "profile": PROFILE, "scenarios": rows, "lowest_agent_versions_read_at_cap_with_edits": min(r["agent_results_read"] for r in at4),
            "fits": all(r["agent_results_read"] >= 1 and r["agent_versions_scored"] >= 1 for r in at4) and CFG["max_cost_usd"] <= CAPS["api_usd_cap"],
            "note": "estimates under the stated profile, not guarantees: the runtime guard decides on every request"}


def manifest():
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()  # noqa: E731
    mods = ["m10_ho_resume.py", "m10_ho_resume_toolhost.py", "m10_ho_resume_panel.py", "m10_ho_v3cont.py", "m10_acq.py", "m10_tree.py"]
    stage2 = json.loads((DOCS / "stage2_acquire2/launch_manifest.json").read_text())["modules_sha256"]
    mods += [m for m in stage2 if m not in mods]
    data = {"panel_items.json": RP.PANEL / "items.json", "plans_baseline.json": RP.PANEL / "plans_baseline.json", "baseline.json": RP.PANEL / "trusted/baseline.json",
            "baseline_prefix_B.json": RP.PANEL / "trusted/baseline_prefix_B.json", "v3.py": RP.V3, "library.json": ROOT / "docs/scale001/m10/library/library.json",
            **{f"prefix/{p.name}": p for p in sorted((RP.PANEL / "prefix").glob("*.jsonl"))}}
    agent = sorted(str(p.relative_to(RP.AGENT)) for p in RP.AGENT.rglob("*") if p.is_file()) if RP.AGENT.exists() else []
    return json.loads(json.dumps({"stage": STAGE, "run": RUN, "modules_sha256": {m: sha(ROOT / m) for m in mods}, "data_sha256": {k: sha(p) if p.exists() else "missing" for k, p in data.items()},
                                  "agent_folder_sha256": hashlib.sha256("".join(f"{r}:{sha(RP.AGENT / r)}\n" for r in agent).encode()).hexdigest() if agent else "missing",
                                  "instructions_sha256": sha(DOCS / "resume/agent_instructions.txt") if (DOCS / "resume/agent_instructions.txt").exists() else "missing",
                                  "tools_sha256": H.sha(RESUME_TOOLS), "cfg": CFG, "caps": CAPS, "pair_rule": RP.PAIR_RULE, "feasibility": feasibility()}))


def launch():
    import m10_compose3 as RUNNER
    a = json.loads(AUTH.read_text()) if AUTH.exists() else {}
    why = LX.grant_refusal(a.get("library_execution"), EXPERIMENT) or (None if (RP.PANEL / "trusted/baseline.json").exists() else "the set-B baseline is not merged (m10_ho_resume_panel.py finish)") \
        or ("; ".join(RP.check()[:5]) or None)
    if why:
        sys.exit(f"{why}; nothing was run")
    return RUNNER.run(x=sys.modules[__name__])


if __name__ == "__main__":
    cmd = (sys.argv[1:] or [""])[0]
    if cmd == "prompt":
        (DOCS / "resume").mkdir(parents=True, exist_ok=True)
        (DOCS / "resume/agent_instructions.txt").write_text(prompt() + "\n")
    f = {"prompt": prompt, "feasibility": feasibility, "manifest": manifest, "run": launch}.get(cmd)
    r = f() if f else __doc__
    print(r if isinstance(r, str) else json.dumps(r, indent=1, default=str))
