#!/usr/bin/env python3
"""SCALE001-M10 end-to-end stacking experiment, stage e2e_acquire (Stage 2): one agent session that extends the stored
stacking program. PROPOSED, NOT AUTHORIZED: run needs the user's written record. Design: docs/scale001/m10/e2e/.

Reused unchanged: the session loop, automatic scoring, feedback records and budget (acquisition_harness_v2 over m8_harness,
backend `stack`), the sandbox, validator, scorer and scene server (scale001_m4r1_*), the paid run (m10_compose3.run).
New here: the task text without the old diagnosis, stored programs (m7_library_execution), and when a session may end. As in
m10_tree: a version can be followed by another, or by submit, only once its result has reached the model.

  .venv/bin/python m10_e2e.py prompt | feasibility | manifest | run        (prints to stderr: the shared coder modules redirect stdout)"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import acquisition_harness_v2 as AH
import acquisition_budget_v2 as BV
import m7_library_execution as LX
import m8_harness as H
import scale001_m3_coder as M3
import scale001_m4a1_coder as A1
import scale001_m4r1_coder as R1

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "docs/scale001/m10/e2e"
DATA = ROOT.parent / "external/scale001/out/m10e2e"
OUT = DATA / "runs"
STAGE, RUN, EXPERIMENT = "e2e_acquire", "m10e2e_acquire1", "m10_e2e"
AUTH = DOCS / "m10e2e_acquire1_authorization.json"
PROGRAM = "cap_1efe54cf8c5d"
CFG = {"model": "claude-opus-5-5", "effort": "high", "max_tokens": 16000, "request_timeout_s": 900, "max_cost_usd": 4.0, "max_turns": 40, "max_requests": 40, "max_score_calls": 5, "max_saves": 8,
       "max_analysis_per_cycle": 8, "max_wall_s": 4 * 3600, "label_prefix": "e2e_acq", "precheck_cases": ["case_08", "case_06"]}
CAPS = {"sessions": 1, "session_usd_cap": 4.0, "session_requests_cap": 40, "api_usd_cap": 4.0, "model_requests_cap": 40, "simulator_runs_cap": 5, "gpu_h_cap": 1.5, "training": False, "downloads": 0}
# The project's failure memory is NOT given: it holds people's diagnoses, simulator labels and a held-out situation (docs: STAGE0.md 2)
CONFIG = {"search_policy": {"max_saves": CFG["max_saves"], "max_score_calls": CFG["max_score_calls"], "max_turns": CFG["max_turns"], "max_analysis_per_cycle": CFG["max_analysis_per_cycle"]}}

# ------------------------------------------------------------------ the M4 instructions, without what people had found out
EDITS = [
    ("You are writing a corrective execution capability, restore_block_stack, for", "You are extending a robot capability for"),
    (("A frequent failure: the policy places", "capability is invoked by a RUNTIME\ntrigger only:"), "A stored program already helps the policy in some episodes and not in others. Find out, from the recorded episodes, what it\ncannot do yet; decide what is worth adding; and write a better program. Nobody has told you what is missing.\n\n"
     "Your program, like the stored one, is called by a RUNTIME trigger only:"),
    (("Nobody tells you whether anything is wrong: most invocations", "then give control back. It does not have to\nfinish the task: after it returns"), "Nobody tells your program whether anything is wrong. It does not have to finish the task: after it returns"),
    (("YOUR ACCESS (tools). /evidence (read-only, in run_python): one directory per", "/evidence/index.json lists the items."),
     "YOUR ACCESS (tools). /evidence (read-only, in run_python): one directory per recorded situation in which the stored program\n"
     "was called. history.npz and trigger_obs.npz are the exact inputs of reset() and of the first step() in the rebuilt\n"
     "situation (load_npz(path) returns the nested dict); record.json says what the stored program did and how the episode went\n"
     "on; the .jpg files are camera images of the recorded episode, named by camera and step; after.npz holds the actions and\n"
     "robot measurements after the trigger. /evidence/index.json lists the situations.\n"
     "/evidence/library/{program}/ holds the stored program's source and record."),
    (("A score runs your\ncapability", "your capability runs under the real limits"), "A score runs your\ncapability in the simulator in each situation, rebuilt from the recording; your capability runs under the real limits"),
    (("intact_broken / rejected_action)", "intact_broken / rejected_action)"), "intact_broken / rejected_action; they refer to the middle block standing on the bottom block)"),
    ("When you are done, call finish with a summary of how\nthe capability works and what you verified.",
     "When you are done, call submit with a summary of what\nwas missing, what you added, and what the scores showed."),
    ("(case = a directory name in /evidence, e.g. acq_n01)", "(case = a directory name in /evidence, e.g. case_01)"),
    ("save_program first runs that check on two fixed cases (one disrupted, one intact);", "save_program first runs that check on two fixed cases;"),
]
LIBRARY = """

THE STORED PROGRAM. In your program, library("{program}") returns an object with everything the stored program defines: its
class RecoveryCapability (create an object of it, call its methods, or derive a class from it) and its functions. It runs
inside your program, under the same limits. It is experimental: it is not guaranteed to be right. Using it is optional. Write
the id out as text in the call. (In run_python there is no library(): read the source file there.) Scores and checks show at the front of your evidence text which of its functions your
program called and how many of its chunks of actions you passed on.

HOW TO WORK. In the note of every version, say which recorded situations (case names) show the problem, what you think the
cause is, and what you expect the version to change. Compare that with its score before the next version. Save one version at
a time: it can be followed by another, or by submit, once its score has reached you. The version with the best score is the one
that is kept, whichever you submit last. End every reply with a tool call."""
SUBMIT = {"name": "submit", "description": "End the session. Accepted once the score of at least one version has reached you and no score is outstanding.",
          "input_schema": {"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"], "additionalProperties": False}}
TOOLS = [t for t in AH.TOOLS if t["name"] != "finish"] + [SUBMIT]


def _edit(text, edits):
    for a, b in edits:
        if isinstance(a, tuple):                                # from the first phrase to the end of the second
            i = text.index(a[0])
            text = text[:i] + b + text[text.index(a[1], i) + len(a[1]):]
        else:
            assert a in text, f"the M4 text changed: {a[:50]!r}"
            text = text.replace(a, b)
    return text


class StackSession(AH.harness_v2(H.harness_class("stack"))):
    seed = None                                                 # m10_compose3.checked: no starting version

    def __init__(self, run_dir, step, host, items, cases, **cfg):
        self.model, self.submitted, self.could_revise, self.refused = step, False, None, []
        super().__init__(run_dir, CONFIG, model_step=self._ask, host=host, items=items, cases=cases, **{**CFG, **cfg})

    def system(self):
        return (_edit(super().system(), EDITS) + LIBRARY).replace("{program}", PROGRAM)

    def status(self):
        return "" if self.submitted else super().status()

    def over_budget(self):
        return "submitted" if self.submitted else super().over_budget()

    def _ask(self, system, messages, tools, plan):
        return self.model(system, messages, TOOLS, plan)

    # ------------------------------------------------------------------ tools
    def received(self):
        return [f for f in self.v2_feedback if f["processed"]]

    def pending(self):
        return [f for f in self.v2_feedback if f["generated"] and not f["processed"]]

    def tool(self, name, args):
        if self.received() and self.could_revise is None:       # the first reply that has read a score: could it still revise?
            c = self.cfg
            self.could_revise = self.turns < c["max_turns"] and len(self.versions) < c["max_saves"] and self.score_calls < c["max_score_calls"] and self._v2_reserve_ok("save_program")["allowed"]
        out, err = self._tool(name, args)
        if err and str(out).startswith("Refused"):
            self.refused.append({"turn": self.turns, "tool": name, "why": str(out)[:200]})
        return out, err

    def _tool(self, name, args):
        if self.submitted:
            return "Not run: the session has ended.", True
        if name == "submit":
            if not self.received():
                return "Refused: no score has reached you yet.", True
            if self.pending():
                return "Refused: a score is outstanding. Read it, then submit.", True
            self.submitted = True
            self._record(kind="submit", summary=str(args.get("summary", ""))[:4000])
            return "Submitted.", False
        if name in ("run_python", "check_program") and not self.room_for_analysis():
            return "Refused: the rest of the session's money is kept for saving a version, reading its score and revising it. Save a version now.", True
        if name in ("save_program", "score_program") and self.pending():
            return "Refused: the score of the version before this one has not reached you yet.", True
        return super().tool(name, args)

    def room_for_analysis(self):
        """Until two scores have reached the model: would one more analysis still leave the money for the rest of them? A full-length
        reply per version still to be saved, at cached prices, and the cold bound of the request that carries the last score."""
        todo = 2 - len(self.received())
        if todo <= 0:
            return True
        m, p = self.cfg["model"], BV.PRICES_V2[self.cfg["model"]]
        system, messages, results, _ = self._v2_ctx
        prompt, cost = M3.cost_bound(self.cfg, system, messages + [{"role": "user", "content": results}], TOOLS, None)[1], self.cost
        grow = self.cfg["max_tokens"] + AH.result_tokens_bound(["save_program"])
        prompt += AH.result_tokens_bound(["run_python"])
        for _ in range(todo):
            cost += (prompt * p["cache_read"] + grow * p["cache_write_1h"] + self.cfg["max_tokens"] * p["output"]) / 1e6
            prompt += grow
        return cost + BV.request_bound_usd(m, prompt, self.cfg["max_tokens"]) <= self.cfg["max_cost_usd"]

    # ------------------------------------------------------------------ record
    def autonomous(self):
        try:
            out = super().autonomous()
        finally:
            self.host.close()
        why = [w for bad, w in ((not self.received(), "no score reached the model"), (not self.could_revise, "no chance to revise after a score")) if bad]
        rec = {"end": out["end"], "valid": not why, "invalid_because": why, "versions": len(self.versions), "scores": self.score_calls, "cost_usd": round(self.cost, 6), "submitted": self.submitted, "refused": self.refused,
               "feedback": self.v2_feedback, "selection": A1.select(self.dir)["selected"], "promotion_eligible": False}
        (self.dir / "session_record.json").write_text(json.dumps(rec, indent=1, default=str) + "\n")
        return rec


def short(r):
    """One line per situation. The loop cuts a score's text at 5,000 characters; the M4 layout of 22 situations can pass that, and the last ones would be lost."""
    its = ((r.get("result") or {}).get("outcomes") or {}).get("items")
    if its:
        r["result"]["outcomes"]["items"] = {k: f"{v['outcome']}; ended: {v['end']}; {v['steps_used']} steps; lifted {v['blocks_lifted']}; {v['evidence']}"[:165] for k, v in its.items()}
    return r


class ToolHost(M3.ToolHost):
    """The M4 tool host, with only the agent's situations, this experiment's GPU ledger, and no API variable."""

    def __init__(self):
        import os
        env = {**{k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC")}, "M4_ACQ_ITEMS": str(DATA / "stage1/items_agent.json"), "M4_ACQ_EVIDENCE": str(DATA / "agent"),
               "M4_ACQ_GPU_CAP_H": str(CAPS["gpu_h_cap"]), "M10_E2E_GPU_LEDGER": str(DATA / "gpu_ledger_acquire.jsonl")}
        self.p = subprocess.Popen([str(M3.POLICY_PY), "-B", str(ROOT / "m10_e2e_toolhost.py")], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env, cwd=str(ROOT))

    def __call__(self, op, **kw):
        r = super().__call__(op, **kw)
        return short(r) if op == "score" else r


# ------------------------------------------------------------------ the paid run (m10_compose3.run takes this module)
def names():
    return ["acquire1"]


def session(name, d, step, host=None):
    grant = json.loads(AUTH.read_text()).get("library_execution") if AUTH.exists() else None
    its = [i["opaque"] for i in json.loads((DATA / "stage1/items_agent.json").read_text())["items"]]
    return StackSession(d, step, LX.Host(host or ToolHost(), grant, EXPERIMENT, M3.static_check, Path(d) / "composed"), its, its)


def feasibility():
    """The cap is hard: no request is sent whose cold bound does not fit. What full-length replies would allow (docs: BUDGET in STAGE0.md):
    n_scored is how many versions could be saved and scored, with their results read, if every reply used the whole output limit and
    the prompt grew by a whole reply plus the largest score text each time."""
    spent, prompt, scored = 0.0, BV.tokens_for_chars(40000), 0
    grow = CFG["max_tokens"] + AH.result_tokens_bound(["save_program"])
    r = lambda n: BV.request_bound_usd(CFG["model"], n, CFG["max_tokens"])  # noqa: E731
    p = BV.PRICES_V2[CFG["model"]]
    while spent + r(prompt) <= CFG["max_cost_usd"]:
        spent += prompt * p["cache_read"] / 1e6 + grow * p["cache_write_1h"] / 1e6 + CFG["max_tokens"] * p["output"] / 1e6
        if spent + r(prompt + grow) > CFG["max_cost_usd"]:
            break
        prompt, scored = prompt + grow, scored + 1
    return {"session_cap_usd": CFG["max_cost_usd"], "scored_versions_at_full_length": scored, "fits": CFG["max_cost_usd"] <= CAPS["api_usd_cap"] and scored >= 2}


def manifest():
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()  # noqa: E731
    mods = ["m10_e2e.py", "m10_e2e_toolhost.py", "m10_e2e_stage1_launch.py", "m10_e2e_stage1.py", "m10_e2e_data.py", "m7_library_execution.py", "m7_library_access.py", "m8_harness.py", "acquisition_harness_v2.py", "acquisition_autoscore.py", "acquisition_budget_v2.py",
            "scale001_m4a1_coder.py", "scale001_m4r1_coder.py", "scale001_m3_coder.py", "ag001_coder.py", "m10_compose3.py", *[str(p.relative_to(ROOT)) for p in R1.EVAL_FILES]]
    data = [DOCS / "partition.json", DATA / "stage1/items_agent.json", DATA / "stage1/agent_files.json"]
    return json.loads(json.dumps({"stage": STAGE, "run": RUN, "modules_sha256": {m: sha(ROOT / m) for m in mods}, "data_sha256": {p.name: sha(p) if p.exists() else "made by Stage 1" for p in data},
                                  "instructions_sha256": sha(DOCS / "agent_instructions.txt"), "tools_sha256": H.sha(TOOLS), "cfg": CFG, "caps": CAPS, "feasibility": feasibility()}))


def launch():
    """The paid run, after two checks of this stage's own: the user's grant to run the stored program, and Stage 1's files."""
    import m10_compose3 as RUNNER
    a = json.loads(AUTH.read_text()) if AUTH.exists() else {}
    why = LX.grant_refusal(a.get("library_execution"), EXPERIMENT) or (None if (DATA / "stage1/items_agent.json").exists() else "Stage 1 has not run")
    if why:
        sys.exit(f"{why}; nothing was run")
    return RUNNER.run(x=sys.modules[__name__])


def prompt():
    """The instructions, without a tool host, a model or a simulator."""
    import tempfile
    with tempfile.TemporaryDirectory() as t:
        return StackSession(t, None, A1.FakeHost(), [], []).system()


if __name__ == "__main__":
    cmd = (sys.argv[1:] or [""])[0]
    if cmd == "prompt":
        (DOCS / "agent_instructions.txt").write_text(prompt() + "\n")
    f = {"prompt": prompt, "feasibility": feasibility, "manifest": manifest, "run": launch}.get(cmd)
    r = f() if f else __doc__
    print(r if isinstance(r, str) else json.dumps(r, indent=1, default=str))
