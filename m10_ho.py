#!/usr/bin/env python3
"""SCALE001-M10 block handover, Stage 2 (e2e_ho_acquire): one agent session that writes a program for a task no program has
been written for, with the capability library available. PREPARED 2026-12-11 (Stage 0), REVISED 2026-12-11 (turn 64: the
15-situation local set, continuation scoring, reuse tracing), NOT AUTHORIZED: the run needs the user's written record.
Design: docs/scale001/m10/handover/ (STAGE2.md).

Reused unchanged: the stacking session (m10_e2e.StackSession: session loop, automatic scoring, feedback records, budget,
when a session may end), the M4 tool host and scorer (through m10_ho_toolhost / m10_ho_score), stored programs
(m7_library_execution, with the M10 library product), the paid run (m10_compose3.run), continuation scoring (m10_ho_cont, as
run in Stage 1C). New here: the task text (edits of the stacking text, so actions, observations, limits and tools read the
same), the data paths (m10_ho_stage2), one tool (continuation_score: at most 2 per session, each only for a version whose
local score the agent has read, and only if the money for reading its result AND for one more revised version still fits),
and after the session the comparison of the agent's own diagnoses with the failure locator (failure_locator.locate) and with
the next score, and the trace of library reuse (reuse_trace).

  .venv/bin/python m10_ho.py prompt | feasibility | manifest | run        (prints to stderr: the shared coder modules redirect stdout)"""
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import acquisition_budget_v2 as BV
import acquisition_harness_v2 as AH
import acquisition_harness_v2_recovery as RV
import m10_e2e as E
import m7_library_access as ACC
import m7_library_execution as LX
import m10_library as ML
import m8_harness as H
import scale001_m3_coder as M3
import scale001_m4a1_coder as A1
import scale001_m4r1_coder as R1

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "docs/scale001/m10/handover"
DATA = ROOT.parent / "external/scale001/out/m10ho"
S2 = DATA / "stage2"                                            # m10_ho_stage2.py: the frozen sets and the evidence folder
OUT = DATA / "runs"
LOCAL, CONT_ITEMS = S2 / "stage1/items_agent.json", S2 / "trusted/items_cont.json"          # = m10_ho_stage2.LOCAL, .CONT (that module needs numpy)
CONT_PREFIX, CONT_BASELINE = ROOT.parent / "external/scale001/out/m10ho_r/stage1c_prep/prefix", DOCS / "stage1c/records_A.json"
STAGE, RUN, EXPERIMENT, PROGRAM = "e2e_ho_acquire", "m10ho_acquire2", "m10_ho", "cap_90284a70d9c9"
AUTH = DOCS / "m10ho_acquire2_authorization.json"          # turn 66: a new run; m10ho_acquire1 is never reused
LOCAL_FULL = "local scoring allocation reached"                # m10_ho_toolhost.LOCAL_FULL (that module needs the policy environment)
CONT_MAX, CONT_BUDGET = 2, 600                                 # m10_ho_cont.BUDGET (that module needs the policy environment)
CONTINUATION = {"name": "continuation_score",
                "description": "Score a saved version together with the policy: in each continuation situation the recorded episode runs up to the trigger, your program is "
                               "called by the runtime trigger, and the policy continues after it; the task's own check decides. At most 2 per session, each for a version "
                               "whose score has reached you. It takes about half an hour of simulation; the result comes back as this call's result.",
                "input_schema": {"type": "object", "properties": {"version": {"type": "integer"}}, "required": ["version"], "additionalProperties": False}}
SUBMIT = {**E.SUBMIT, "description": E.SUBMIT["description"] + " Optionally name the saved version you consider best (version).",          # turn 67 (audit F3)
          "input_schema": {**E.SUBMIT["input_schema"], "properties": {**E.SUBMIT["input_schema"]["properties"], "version": {"type": "integer"}}}}
HO_TOOLS = [SUBMIT if t["name"] == "submit" else t for t in E.TOOLS] + [CONTINUATION]
GPU_H = 4.0                                                     # 5 local scores at the tool host's worst case (0.5 h) + 2 continuation scores (0.73 h)
CFG = {**E.CFG, "max_tokens": 24000, "truncation_recoveries": 1, "label_prefix": "ho_acq",                       # turn 66: output limit and one recovery
       "precheck_cases": "the first situation of each kind that has offline check inputs, by case name"}
CAPS = {**E.CAPS, "simulator_runs_cap": E.CFG["max_score_calls"] + CONT_MAX, "gpu_h_cap": GPU_H}
PARTS = ("seeing", "moving", "calling", "policy", "together")

# ------------------------------------------------------------------ the stacking text (m10_e2e), changed where the task differs
EDITS = [
    (("You are extending a robot capability for a simulated bimanual robot", "Episodes are limited to 1200\nsteps."),
     "You are writing a robot capability for a simulated bimanual robot (two 6-joint arms with parallel grippers, RoboTwin\n"
     "\"aloha-agilex\", task handover_block). A frozen vision-language-action policy (pi0.5) normally controls the robot. The task:\n"
     "the left arm lifts a red block (6 x 6 x 20 cm, standing on one end at the start), passes it to the right arm, and the\n"
     "block is placed on a blue pad (10 x 10 cm, 1 cm high). The episode succeeds when the simulator's official check sees the\n"
     "end of the block that was at the bottom at the start resting on the pad (within 3 cm of its centre and 1 cm of its\n"
     "top) with the right gripper open (you cannot see that check). Episodes are limited to 1200 steps."),
    (("A stored program already helps the policy in some episodes", "Nobody has told you what is missing."),
     "No program has been written for this task. Find out, from the recorded episodes of the policy alone, where it fails;\n"
     "decide what is worth adding; and write a program. Nobody has told you what goes wrong."),
    (("Your program, like the stored one, is called by a RUNTIME trigger only:", "the policy continues from the current scene with\nits original instruction."),
     "Your program is called by a RUNTIME trigger only: 50 steps after each of the policy's gripper openings (unless another\n"
     "gripper event comes first), at most 6 calls per episode, of which at most 2 may move the robot. Nobody tells your program\n"
     "whether anything is wrong. A call that returns a status other than \"continue\" before giving any action changes nothing:\n"
     "the policy goes on with the actions it had planned, and the call does not count as one of the 2. Once your program has\n"
     "given actions, it does not have to finish the task: after it returns any status other than \"continue\", the policy\n"
     "continues from the current scene with its original instruction."),
    ("0.74 m; a cube resting on the table has its centre at about 0.765 m)", "0.74 m)"),
    ("do not sweep the arm\n                    through the stack.", "do not sweep an arm\n                    through the block, the pad or the other arm."),
    (("YOUR ACCESS (tools). /evidence (read-only, in run_python): one directory per recorded situation in which the stored program", "holds the stored program's source and record."),
     "YOUR ACCESS (tools). /evidence (read-only, in run_python): one directory per recorded situation: a moment of an episode of\n"
     "the policy alone at which your program would have been called. Where a folder has them, history.npz and trigger_obs.npz\n"
     "are the exact inputs of reset() and of the first step() in the rebuilt situation (load_npz(path) returns the nested dict);\n"
     "check_program runs on those cases only (index.json: offline_check_inputs); scores cover every situation. record.json says\n"
     "how the episode went on (whole_task_completed: whether the policy alone completed the task in that episode); the .jpg files are camera images of the recorded episode, named by camera and step; after.npz holds\n"
     "the policy's actions after the trigger. /evidence/index.json lists the situations.\n"
     "/evidence/library/ holds the capability library's programs that your program may use (source and record each)."),
    (("You get per item only a category (restored", "the number of blocks lifted and your\nown last evidence string; plus totals."),
     "You get per item only a category (for situations from episodes the policy did not complete: passed / not_passed /\n"
     "rejected_action, where passed is the official check after the robot held still; for situations from completed episodes:\n"
     "kept / disturbed / rejected_action), how your invocation ended, the steps you used, whether the block was lifted (blocks_lifted\n"
     "1 or 0) and your own last evidence string; plus totals (restored_disrupted: share passed of the first kind; intact_kept:\n"
     "share kept of the second)."),
]
SCORES = """

TWO KINDS OF SCORE. Saving a version scores it locally: in every situation the scene is rebuilt at the trigger, your program
runs once, then the robot holds still and the result is judged. This measures what your program does directly. For situations
from completed episodes, kept means the block was not disturbed: it need not meet the task's final check there, because the
policy would normally finish from that point. A program can be useful without finishing the whole task itself: it may leave
the rest to the policy, which the local score cannot show. continuation_score(version) measures the program and the policy
together, in the 10 situations listed in /evidence/continuation.json: the recorded episode runs up to the trigger, your
program is called by the runtime trigger as in a real episode, and the policy continues after it, for {budget} steps in all
from the trigger (your program's steps count against them); the task's own check decides. Per situation you get the outcome
(completed_by_program, completed_after_handback, completed_by_policy or not_completed_within_budget), the outcome of the
policy alone from the same situation and the pair (kept, gained, lost or not_gained), your calls, your steps, the policy's
steps after your last actions, and the grippers at hand-back and at the end. The policy alone is not exactly repeatable, so
one gained or lost situation can be its own variation. A continuation score takes about half an hour of simulation and costs
more than a local one: at most {cont} are allowed in this session, each for a version whose local score has reached you, and
only while the money for reading its result and for one more revised version remains. You decide whether and when to use
them.

WORK IN STEPS. Each of your replies, its reasoning included, is limited to {max_tokens} output tokens; a reply that reaches the
limit is lost. Develop the program in steps: save a small executable version early, read its score, and extend or revise it
from what the evidence and the scores show, rather than writing a complete solution in one reply."""
LIBRARY = """

THE LIBRARY. Programs acquired earlier, for other tasks, are stored in the capability library. The one your program may use is
{program}: it was acquired for stack_blocks_three, and its record lists what it offers and its limits. In your program,
library("{program}") returns an object with everything that program defines: its class RecoveryCapability (create an object of
it, call its methods, or derive a class from it) and its functions. It runs inside your program, under the same limits. It is
experimental: it is not guaranteed to be right, and nobody has checked whether any of it is useful for this task. Using it is
optional: you may call it as it is, derive from it, copy or change parts of its code in your own program, or write your own. Write the id out as text in the call. (In run_python there is no library(): read the source file there.) Scores and
checks show at the front of your evidence text which of its functions your program called and how many of its chunks of
actions you passed on.

HOW TO WORK. In the note of every version, before its score: say which recorded situations (case names) show the problem;
which part you think is at fault, as one or more of seeing (observing or estimating), moving (plan, grasp or motion), calling
(when the program is called), policy (the base policy), together (how one part hands over to the next), or "not known"; your
evidence for and against each; and what you expect the version to change. Compare that with its score before the next
version. Save one version at a time: it can be followed by another, or by submit, once its score has reached you. Every saved
version is kept. After the session, an automatic ranking orders the versions by their local scores only; continuation scores
are reported beside it, and a reviewer decides which version goes on. When you submit, you may name the version you consider
best (version) and say why in the summary. End every reply with a tool call."""


class HandoverSession(RV.RecoveryMixin, E.StackSession):                # turn 66: the optional truncation recovery
    def __init__(self, *a, **k):
        self.continuations, self.local_full, self.agent_choice = [], [], None
        super().__init__(*a, **{"max_tokens": CFG["max_tokens"], "truncation_recoveries": CFG["truncation_recoveries"], **k})

    def system(self):
        base = E._edit(super(E.StackSession, self).system(), E.EDITS)          # the stacking text without its library section
        return (E._edit(base, EDITS) + SCORES + LIBRARY).replace("{program}", PROGRAM).replace("{budget}", str(CONT_BUDGET)).replace("{cont}", str(CONT_MAX)).replace("{max_tokens}", f"{CFG['max_tokens']:,}")

    def _ask(self, system, messages, tools, plan):
        return self.model(system, messages, HO_TOOLS, plan)

    def autonomous(self):
        """The stacking loop; its cost guard and reservations count exactly the tools this session sends (HO_TOOLS), not the
        shared lists, for the whole session only."""
        saved = AH.TOOLS, E.TOOLS
        AH.TOOLS = E.TOOLS = HO_TOOLS
        try:
            out = super().autonomous()
        finally:
            AH.TOOLS, E.TOOLS = saved
        out["continuations"], out["local_scoring_allocation_reached"] = self.continuations, self.local_full
        out["best_local_score"] = out.pop("selection", None)                      # A1.select: local scores only (turn 67, audit F3)
        out["candidates"] = self.candidate_report()
        (self.dir / "session_record.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
        return out

    def candidate_report(self):
        """Turn 67 (audit F3), trusted, after the session; no new selection rule. Every saved version with its local scores;
        the best local-score version (the inherited automatic rule, local scores only); every continuation-evaluated version
        with its paired outcomes; the version the agent named at submit, if any. Stage 3 selection is a separate reviewed
        decision. The inherited selection.json is relabelled: its rule names the stacking items and its copy a stacking file."""
        sel = self.dir / "selection.json"
        best = None
        if sel.exists():
            s = json.loads(sel.read_text())
            s["rule"] = "best local score only: lowest selection_D over the 15 frozen local handover situations, ties -> earlier version (inherited automatic rule; continuation scores not considered; not a final selection)"
            s["inherited_rule_text"] = "scale001_m4a1_coder.select"
            for f in (self.dir / "selected").glob("restore_block_stack_v*.py"):
                f.rename(f.with_name(f.name.replace("restore_block_stack_", "handover_best_local_")))
            sel.write_text(json.dumps(s, indent=1) + "\n")
            best = s.get("selected")
        rep = {"versions": [{"version": v["version"], "sha256": v.get("sha256"), "local_scores": v.get("scores", []), "auto_score": v.get("auto_score")} for v in self.versions],
               "best_local_score": best, "continuation_evaluated": self.continuations, "agent_named": self.agent_choice,
               "note": "all versions are kept; local and continuation results are reported separately; Stage 3 selection is a reviewed decision"}
        (self.dir / "candidates.json").write_text(json.dumps(rep, indent=1, default=str) + "\n")
        return rep

    def _tool(self, name, args):
        if name == "continuation_score" and not self.submitted:
            return self._continuation(args)
        if name == "submit" and not self.submitted and args.get("version") is not None:
            v = args["version"]
            if not isinstance(v, int) or not any(x["version"] == v for x in self.versions):
                return f"Refused: no saved version {v}. Name a saved version, or leave version out.", True
            out, err = super()._tool(name, args)
            if not err:
                self.agent_choice = v
                self._record(kind="agent_named_version", version=v)
            return out, err
        before = self.score_calls
        out, err = super()._tool(name, args)
        if name in ("save_program", "score_program") and LOCAL_FULL in str(out) and self.score_calls > before:
            return self._local_full(name, out, err, before)
        return out, err

    def _local_full(self, name, out, err, before):
        """Turn 67 (audit F1): the tool host refused a local score before any simulation only because the rest of the GPU
        allowance is kept for the continuation scores not yet used. As the frozen coder does for its own stops, the refusal is
        not a scoring operation (the count is restored), but the session goes on: continuation_score and submit stay open."""
        detail = str(out)[str(out).index(LOCAL_FULL):][:400]
        self.score_calls = before
        for f in self.v2_feedback:
            if f["score_call"] == before + 1 and not f["valid_score"] and not f.get("refused_before_simulation"):
                f["refused_before_simulation"] = True
        if name == "save_program" and self.versions:
            self.versions[-1]["auto_score"] = {"refused_before_simulation": detail}
            out = str(out).split(" Automatic scoring failed")[0] + f" Not scored (nothing counted): {detail}."
        else:
            out = f"Not scored (nothing counted): {detail}."
        self.local_full.append({"turn": self.turns, "tool": name, "detail": detail})
        self._record(kind="local_scoring_allocation_reached", tool=name, detail=detail)
        return out, err

    def continuation_reserve(self):
        """May a continuation score start now? After it, the session must still pay the cold bound of the request that carries
        its result AND of one more request after a revised version is saved (that request carries the save's local score).
        Both bounds are cold (no cache), each with a full-length reply; nothing is charged if refused."""
        system, messages, results, remaining = self._v2_ctx
        m, out = self.cfg["model"], self.cfg["max_tokens"]
        toks = M3.cost_bound(self.cfg, system, messages + [{"role": "user", "content": results}], HO_TOOLS, None)[1]
        first = toks + AH.result_tokens_bound(["continuation_score"] + remaining)
        second = first + out + AH.result_tokens_bound(["save_program"])
        need = BV.request_bound_usd(m, first, out) + BV.request_bound_usd(m, second, out)
        return {"allowed": self.cost + need <= self.cfg["max_cost_usd"] + 1e-12, "spent_usd": round(self.cost, 6), "reserved_usd": round(need, 6), "cap_usd": self.cfg["max_cost_usd"],
                "est_prompt_tokens": int(toks), "first_request_tokens": int(first), "revision_request_tokens": int(second)}

    def _continuation(self, args):
        try:
            v = int(args.get("version"))
        except (TypeError, ValueError):
            return "Refused: give the number of a saved version.", True
        if not any(x["version"] == v for x in self.versions):
            return f"Refused: no saved version {v}.", True
        if len(self.continuations) >= CONT_MAX:
            return f"Refused: the {CONT_MAX} continuation scores of this session are used.", True
        if self.pending():
            return "Refused: a score is outstanding. Read it first.", True
        if not any(f["version"] == v for f in self.received()):
            return f"Refused: the local score of version {v} has not reached you yet.", True
        p = self.continuation_reserve()
        self.v2_reservations.append({"turn": self.turns, "tool": "continuation_score", **p})
        if not p["allowed"]:
            return (f"Refused (nothing charged): after a continuation score the session could not pay for reading it and for one more revised version "
                    f"(${p['spent_usd']:.2f} spent + ${p['reserved_usd']:.2f} reserved > ${p['cap_usd']:.2f})."), True
        prog = (self.dir / "programs" / f"v{v}.py").resolve()
        label = f"{self.cfg['label_prefix']}_cont{len(self.continuations) + 1}_v{v}"
        r = self.host("continuation", program=str(prog), label=label)
        if r.get("ran"):
            res = r.get("result") or {}
            self.continuations.append({"version": v, "label": label, "turn": self.turns, "ok": r.get("result") is not None, "totals": res.get("totals"), "items": res.get("items")})
        self._record(kind="continuation", version=v, label=label, ran=bool(r.get("ran")), detail=str(r.get("detail", ""))[:400])
        if r.get("result") is None:
            return ("Not scored" + (" (counted: the simulation ran)" if r.get("ran") else " (not counted)") + ": " + str(r.get("detail"))[:400]), True
        return json.dumps(r["result"], default=str)[:8000], False


class Host(LX.Host):
    """m7_library_execution.Host with continuation scoring among the operations whose candidate is composed with the library."""
    OPS = LX.Host.OPS + ("continuation",)


class ToolHost(M3.ToolHost):
    """The M4 tool host with only this experiment's situations, its own GPU ledger, the handover scorer, continuation scoring
    on the frozen continuation set and baseline, and no API variable."""

    def __init__(self):
        import os
        env = {**{k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC")}, "M4_ACQ_ITEMS": str(LOCAL), "M4_ACQ_EVIDENCE": str(S2 / "agent"),
               "M4_ACQ_GPU_CAP_H": str(CAPS["gpu_h_cap"]), "M10_E2E_GPU_LEDGER": str(DATA / "gpu_ledger_acquire.jsonl"),
               "M10_HO_CONT_ITEMS": str(CONT_ITEMS), "M10_HO_CONT_PREFIX": str(CONT_PREFIX), "M10_HO_CONT_BASELINE": str(CONT_BASELINE)}
        self.p = subprocess.Popen([str(M3.POLICY_PY), "-B", str(ROOT / "m10_ho_toolhost.py")], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env, cwd=str(ROOT))

    def __call__(self, op, **kw):
        r = super().__call__(op, **kw)
        return E.short(r) if op == "score" else r


# ------------------------------------------------------------------ the paid run (m10_compose3.run takes this module)
def names():
    return ["acquire2"]


def cases():
    """(all situations, the ones with offline check inputs, the pre-check cases: the first of each kind among the latter)."""
    its = json.loads(LOCAL.read_text())["items"]
    idx = {c["case"]: c for c in json.loads((S2 / "agent/index.json").read_text())["cases"]}
    chk = [i for i in its if idx[i["opaque"]]["offline_check_inputs"]]
    return [i["opaque"] for i in its], [i["opaque"] for i in chk], [min(i["opaque"] for i in chk if i["kind"] == k) for k in ("disrupted", "intact")]


def session(name, d, step, host=None):
    grant = json.loads(AUTH.read_text()).get("library_execution") if AUTH.exists() else None
    its, chk, pre = cases()
    return HandoverSession(d, step, Host(host or ToolHost(), grant, EXPERIMENT, M3.static_check, Path(d) / "composed", library=ACC.Library(ML.load())), its, chk,
                           precheck_cases=pre, label_prefix=CFG["label_prefix"])


def feasibility():
    """m10_e2e.feasibility's calculation with this experiment's output limit (every reply full-length, results read under the
    cold bound): how many versions could be saved and scored with their results read, under several stated assumptions, and
    the continuation reservation by prompt size (what must remain unspent for a continuation score to be allowed). Turn 67
    (audit F4): the counts depend on the cache and on when a truncation happens, and none of them is a guarantee: further
    analysis turns and context growth lower them. The runtime guard and the reservations use cold bounds on every request."""
    m, out, p = CFG["model"], CFG["max_tokens"], BV.PRICES_V2[CFG["model"]]
    grow = out + AH.result_tokens_bound(["save_program"])
    bound = lambda n: BV.request_bound_usd(m, n, out)  # noqa: E731
    warm = lambda n: n * p["cache_read"] / 1e6 + grow * p["cache_write_1h"] / 1e6 + out * p["output"] / 1e6  # noqa: E731

    def scored(spent, prompt, turn):
        n = 0
        while spent + bound(prompt) <= CFG["max_cost_usd"]:
            spent += turn(prompt)
            if spent + bound(prompt + grow) > CFG["max_cost_usd"]:
                break
            prompt, n = prompt + grow, n + 1
        return n
    start = BV.tokens_for_chars(40000)
    lost = lambda n: n * p["cache_read"] / 1e6 + out * p["output"] / 1e6         # a full-length truncated reply on a cached prompt (not kept)
    rows = {}
    for prompt in (start, 40000, 80000, 120000):
        first = prompt + AH.result_tokens_bound(["continuation_score"])
        need = bound(first) + bound(first + out + AH.result_tokens_bound(["save_program"]))
        rows[f"prompt_{int(prompt)}_tokens"] = {"reserved_usd": round(need, 4), "latest_spend_usd": round(CFG["max_cost_usd"] - need, 4)}
    by = {"warm_cache_no_truncation": scored(0.0, start, warm), "cold_every_request_no_truncation": scored(0.0, start, bound),
          "warm_cache_one_truncation_at_start": scored(lost(start), start, warm), "cold_every_request_one_truncation_at_start": scored(bound(start), start, bound),
          "warm_cache_one_truncation_at_40k_prompt": scored(lost(40000), 40000, warm)}
    return {"session_cap_usd": CFG["max_cost_usd"], "max_tokens": out, "scored_versions_by_assumption": by, "scored_versions_lowest": min(by.values()),
            "note": "full-length replies and no analysis turns between versions; not a guarantee: more reasoning turns and context growth lower these counts",
            "truncated_reply_usd": {"warm_at_start": round(lost(start), 4), "cold_at_start": round(bound(start), 4), "warm_at_40k_prompt": round(lost(40000), 4)},
            "fits": CFG["max_cost_usd"] <= CAPS["api_usd_cap"] and min(by.values()) >= 2,
            "continuation_reservation": rows, "continuation_max": CONT_MAX, "price_per_mtok": {k: p[k] for k in ("input", "cache_read", "cache_write_1h", "output") if k in p}}


def reuse_trace(code, sources, scores=()):
    """TRUSTED, after the session: how one saved version relates to the library. code: the version's source; sources: {id:
    stored source}; scores: its local score rows (per_item) whose evidence strings carry the runtime counts "[lib ... | acts n]".
      direct      ids asked for through library(...) and, at run time, calls into stored code and chunks passed on unchanged
      copied      stored functions or methods whose body appears in the version unchanged (same syntax tree, any name)
      similar     per stored function, the closest function of the version (difflib ratio of the unparsed code): reported, not judged
      new         functions of the version that are neither copied nor similar above 0.5 (the 0.5 only sorts the listing)
    Dependency is what ran; a transfer benefit is shown only by scoring the same version with the stored program disabled
    (m7_library_execution.compose(disabled=True)), which Stage 2 does not do."""
    import ast
    import difflib

    def funcs(src):
        out = {}
        for n in ast.walk(ast.parse(src)):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                body = ast.Module(body=n.body, type_ignores=[])
                out[n.name if n.name not in out else f"{n.name}@{n.lineno}"] = (ast.dump(body), ast.unparse(body))
        return out
    mine = funcs(code)
    trace = {"asked_for": sorted(LX.asked_for(code)), "copied": [], "similar": {}, "new": []}
    best = {}
    for pid, src in sources.items():
        for name, (dump, text) in funcs(src).items():
            same = [k for k, (d, _) in mine.items() if d == dump]
            if same:
                trace["copied"].append({"stored": f"{pid}.{name}", "as": same})
            r = max(((difflib.SequenceMatcher(None, text, t, autojunk=False).ratio(), k) for k, (_, t) in mine.items()), default=(0.0, None))
            trace["similar"][f"{pid}.{name}"] = {"closest": r[1], "ratio": round(r[0], 3)}
            for k, (_, t) in mine.items():
                best[k] = max(best.get(k, 0.0), difflib.SequenceMatcher(None, text, t, autojunk=False).ratio())
    copied = {a for c in trace["copied"] for a in c["as"]}
    trace["new"] = sorted(k for k in mine if k not in copied and best.get(k, 0.0) <= 0.5)
    runs = [re.match(r"\[lib ([^|\]]*)\| acts (\d+)\]", (r.get("decisions") or [{}])[-1].get("evidence", "") or "") for r in scores]
    trace["direct"] = {"items_with_stored_calls": sum(bool(x and x.group(1).strip() not in ("", "not called")) for x in runs), "chunks_passed_unchanged": sum(int(x.group(2)) for x in runs if x), "items": len(runs)}
    return trace


def manifest():
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()  # noqa: E731
    mods = ["m10_ho.py", "m10_ho_toolhost.py", "m10_ho_score.py", "m10_ho_scenes.py", "m10_ho_data.py", "m10_e2e.py", "m10_e2e_toolhost.py", "m10_e2e_stage1_launch.py", "m7_library_execution.py",
            "m7_library_access.py", "m10_library.py", "m8_harness.py", "acquisition_harness_v2.py", "acquisition_harness_v2_recovery.py", "acquisition_autoscore.py", "acquisition_budget_v2.py", "scale001_m4a1_coder.py", "scale001_m4r1_coder.py",
            "scale001_m3_coder.py", "ag001_coder.py", "m10_compose3.py", "failure_locator.py", "m10_ho_stage2.py", "m10_ho_cont.py", "m10_ho_calling.py", "m10_ho_fidelity.py",
            "scale001_eval_recorder_m10ho.py", "scale001_eval_recorder_m4rc_e2e.py", "scale001_eval_recorder_m4rc.py", "scale001_eval_recorder_m4.py", "scale001_m4rc_v1_driver.py", "scale001_m4r1_toolhost.py",
            "docs/scale001/m10/handover/run_ho.sh", "docs/scale001/m10/handover/instructions_ho.json", *[str(p.relative_to(ROOT)) for p in R1.EVAL_FILES]]
    data = {"partition.json": S2 / "trusted/partition.json", "items_local.json": LOCAL, "agent_files.json": S2 / "stage1/agent_files.json", "items_cont.json": CONT_ITEMS,
            "baseline_records_A.json": CONT_BASELINE, "library.json": ROOT / "docs/scale001/m10/library/library.json", **{f"prefix/{p.name}": p for p in sorted(CONT_PREFIX.glob("*.jsonl"))}}
    return json.loads(json.dumps({"stage": STAGE, "run": RUN, "modules_sha256": {m: sha(ROOT / m) for m in mods}, "data_sha256": {k: sha(p) if p.exists() else "missing" for k, p in data.items()},
                                  "instructions_sha256": sha(DOCS / "agent_instructions.txt"), "tools_sha256": H.sha(HO_TOOLS), "cfg": CFG, "caps": CAPS, "feasibility": feasibility()}))


def launch():
    import m10_compose3 as RUNNER
    a = json.loads(AUTH.read_text()) if AUTH.exists() else {}
    why = LX.grant_refusal(a.get("library_execution"), EXPERIMENT) or (None if (S2 / "stage1/items_agent.json").exists() else "the Stage 2 data are not built (m10_ho_stage2.py)")
    if why:
        sys.exit(f"{why}; nothing was run")
    return RUNNER.run(x=sys.modules[__name__])


def prompt():
    import tempfile
    with tempfile.TemporaryDirectory() as t:
        return HandoverSession(t, None, A1.FakeHost(), [], []).system()


# ------------------------------------------------------------------ after the session (trusted): diagnoses against the locator and the next score
def diagnosis(note):
    """The parts a version's note names as at fault (before its score), or ("not known",). Plain word matching on the note's own vocabulary."""
    found = tuple(p for p in PARTS if re.search(rf"\b{p}\b", note or "", re.I))
    return found or (("not known",) if re.search(r"not known|unknown", note or "", re.I) else ())


def compare(notes, scores, messages=()):
    """notes: [{"version", "note"}] in order; scores: {version: score record with per_item rows}. For each version: what its note said
    before the score, what the locator says about the failed items of the score, and whether the next version's score changed."""
    import failure_locator as FL
    out = []
    for i, n in enumerate(notes):
        s = scores.get(n["version"]) or {}
        rows = s.get("per_item", [])
        loc = [FL.locate({"success": r.get("success"), "calls": [{"step": 0, "end": r.get("end"), "says": (r.get("decisions") or [{}])[-1].get("evidence", ""), "moved": r.get("steps_used", 0), "new": False}]}, list(messages))
               for r in rows if r.get("outcome") != "invalid_construction"]
        nxt = scores.get(notes[i + 1]["version"]) if i + 1 < len(notes) else None
        out.append({"version": n["version"], "named_before_score": list(diagnosis(n["note"])), "locator": {st: sum(x is not None and x["status"] == st for x in loc) for st in ("established", "hypothesis", "undetermined")},
                    "locator_parts": sorted({x["part"] for x in loc if x and x["part"]}), "score": (s.get("criteria") or {}).get("item_success"), "next_score": ((nxt or {}).get("criteria") or {}).get("item_success")})
    return out


if __name__ == "__main__":
    cmd = (sys.argv[1:] or [""])[0]
    if cmd == "prompt":
        DOCS.mkdir(parents=True, exist_ok=True)
        (DOCS / "agent_instructions.txt").write_text(prompt() + "\n")
    f = {"prompt": prompt, "feasibility": feasibility, "manifest": manifest, "run": launch}.get(cmd)
    r = f() if f else __doc__
    print(r if isinstance(r, str) else json.dumps(r, indent=1, default=str))
