#!/usr/bin/env python3
"""Behaviour trees as an ordinary artifact of the shared acquisition loop (SCALE001-M10 C1 turn 45). CPU only.

The loop, versions, automatic scoring, feedback delivery records and budget are acquisition_harness_v2 + acquisition_autoscore
+ scale001_m4a1_coder, imported and unchanged. This adapter supplies what differs for trees:
  save_program    the tree check (robot_agent.compose.parse_tree) instead of the Python check
  score           robot_agent.compose_feedback.report: the trusted runner, in mocked practice situations
  prompt, tools   the loop's are fixed, so the model step is wrapped (TreeSession._ask)
  ending          submit_tree instead of finish, which the loop would accept at any time. As in m10_comp2.Branch: a version
                  can be submitted or revised only once the model has received its result. A session is valid only if it ended
                  by submit_tree after a real chance to revise. Keeping the tree unchanged is fine.

A session can start from a given tree: it is saved and scored as version 1 through the loop's own path, as if by a first
reply, without a model request. withhold=True is the comparison arm: everything the same, the report replaced by NO_REPORT."""
import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace as NS

import acquisition_autoscore as AS
import acquisition_harness_v2 as AH
import m10_compose2 as S
import scale001_m4a1_coder as A1
import scale001_m4r1_coder as R1
from robot_agent import compose as C
from robot_agent import compose_feedback as F

ROOT = Path(__file__).resolve().parent
LOOK_EVENTS = {"look_from_new_heading": "wrist_turn", "look_from_other_side": "camera_move", "look_from_new_spot": "base_move"}
SCORED_BY = [ROOT / f for f in ("m10_tree.py", "m10_compose.py", "src/robot_agent/compose.py", "src/robot_agent/compose_feedback.py")]
CFG = {"model": "claude-opus-5-5", "effort": "medium", "max_tokens": 3000, "request_timeout_s": 600, "max_cost_usd": 0.35, "max_turns": 4, "max_saves": 3, "max_score_calls": 3, "max_analysis_per_cycle": 0, "label_prefix": "tree"}
REPORT_CHARS = AS.FEEDBACK_CHARS - 100                          # the loop cuts feedback there
NO_REPORT = "No report is given on this version."
START = "Begin."
TOOLS = [{"name": "save_program", "description": "Check a tree and save it as the next version.",
          "input_schema": {"type": "object", "properties": {"code": {"type": "string", "description": "The whole tree, as JSON."}}, "required": ["code"], "additionalProperties": False}},
         {"name": "submit_tree", "description": "End the session with one of the saved versions.",
          "input_schema": {"type": "object", "properties": {"version": {"type": "integer"}}, "required": ["version"], "additionalProperties": False}}]
HEAD = """You compose existing robot capabilities into one behaviour tree. A trusted runner will execute it later in situations you are not shown. Nothing you do here moves a robot.

HOW TO WORK
- save_program checks a tree. A rejected one is not saved, and you are told why. An accepted one becomes the next version, and you get its result, which may contain a report on it.
- A version can be revised or submitted once its result has reached you, so save at most one per reply.
- submit_tree ends the session with any version whose result you have. Keeping an earlier version is fine.
- You have {replies} replies and at most {saves} versions. The last reply can only submit. End every reply with a tool call.{seed}

"""
SEED = "\n- Version 1 already exists: a starting tree, saved in your name."
BODY = S.SYSTEM[S.SYSTEM.index("NODES\n"):]                     # stage 2's rules of the tree language, unchanged


def bare(code):
    code = (code if isinstance(code, str) else json.dumps(code)).strip()
    m = C.FENCE.match(code)
    return m.group(1).strip() if m else code


class TreeHost:
    """What a simulator host is to the other backends: runs a saved version and returns its score."""

    def __init__(self, registry, withhold=False):
        self.registry, self.withhold, self.runs = registry, withhold, {}

    def __call__(self, op, program=None, label=None):
        if op != "score":
            return {"bounds": {}}
        text = Path(program).read_text()
        report, runs = F.report(text, self.registry, look_events=LOOK_EVENTS)
        if len(report) > REPORT_CHARS:
            report, _ = F.report(text, self.registry, look_events=LOOK_EVENTS, max_chars=REPORT_CHARS)
        self.runs[label] = {k: {x: r[x] for x in ("outcome", "correct", "missed", "looks", "calls")} for k, r in runs.items()}      # trusted record
        return {"result": {"outcomes": NO_REPORT if self.withhold else report}}

    def close(self):
        pass


class _Tree(A1.Synthesis):
    def tool(self, name, args):
        if name == "score_program":
            out, err = super().tool(name, args)                  # the loop's own budget and lineage
            return (out if err else json.loads(out)["outcomes"]), err
        self.counts[name] = self.counts.get(name, 0) + 1
        code = args["code"]
        tree, reasons = C.parse_tree(code, self.host.registry)
        if tree is None:
            self.counts["saved_rejected"] += 1
            return "Not saved:\n" + "\n".join(reasons)[:S.REASON_CHARS], True
        v = len(self.versions) + 1
        (self.dir / "programs" / f"v{v}.py").write_text(code)      # the loop's fixed file name; the content is JSON
        self.versions.append({"version": v, "sha256": hashlib.sha256(code.encode()).hexdigest(), "at_s": round(time.time() - self.t0, 1), "turn": self.turns, "tests": []})
        return f"Saved as version {v}.", False


class TreeAutoScore(AS.AutoScore, _Tree):
    tasks = S                                                      # what knows the tasks: registry(task), task_text(task)

    def __init__(self, run_dir, task, step, seed=None, withhold=False, **cfg):
        self.model, self.seed, self.task = step, seed and bare(seed), task
        self.submitted, self.could_revise, self.refused = None, None, []
        _Tree.__init__(self, run_dir, model_step=self._ask, host=TreeHost(self.tasks.registry(task), withhold), cases=[], **{**CFG, **cfg})
        self.autoscore_setup(AS.evaluation_hash(SCORED_BY, [s.name for s in F.DEVELOPMENT], {"task": task, "withhold": withhold}), self.cfg["max_saves"], condition=R1.COND)


class TreeSession(AH.harness_v2(TreeAutoScore)):
    V2_TTL = "5m"

    def system(self):
        c = self.cfg
        head = HEAD.format(replies=c["max_turns"] - bool(self.seed), saves=c["max_saves"], seed=SEED if self.seed else "")
        return head + BODY + "\n\n" + self.tasks.task_text(self.task)

    def status(self):
        left = self.cfg["max_turns"] - self.turns
        return "" if self.submitted else f"\n[replies left: {left}{'; only submit_tree is accepted' if left == 1 else ''} | versions: {len(self.versions)} of {self.cfg['max_saves']}]"

    def over_budget(self):                                         # the loop asks before every request
        return "submitted" if self.submitted else super().over_budget()

    def _ask(self, system, messages, tools, plan):
        if self.seed and len(messages) == 1:
            from anthropic.types import ToolUseBlock
            return NS(id=None, stop_reason="tool_use", usage=NS(input_tokens=0, output_tokens=0, cache_read_input_tokens=0, cache_creation_input_tokens=0),
                      content=[ToolUseBlock(type="tool_use", id="toolu_start", name="save_program", input={"code": self.seed})])
        return self.model(system, [{"role": "user", "content": START}, *messages[1:]], TOOLS, plan)

    # ------------------------------------------------------------------ tools
    def received(self):
        return {f["version"] for f in self.v2_feedback if f["processed"]}

    def pending(self):
        return [f["version"] for f in self.v2_feedback if f["generated"] and not f["processed"]]

    def tool(self, name, args):
        if self.received() and self.could_revise is None:           # the first reply that has read a result: was a revision affordable here?
            c = self.cfg
            self.could_revise = self.turns < c["max_turns"] and len(self.versions) < c["max_saves"] and self._v2_reserve_ok("save_program")["allowed"]
        out, err = self._tool(name, args)
        if err:
            self.refused.append({"turn": self.turns, "tool": name, "why": str(out)[:300]})
        return out, err

    def _tool(self, name, args):
        if self.submitted:
            return "Not run: the session has ended.", True
        if name == "submit_tree":
            v = args.get("version")
            if v not in self.received():
                return f"Refused: there is no version {v} whose result has reached you.", True
            if self.pending():
                return "Refused: this reply also saved a version whose result has not reached you yet. Read it, then submit.", True
            self.submitted = v
            return "Submitted.", False
        if name != "save_program":
            return f"unknown tool {name}", True
        if self.pending():
            return "Refused: one version per reply.", True
        if self.turns >= self.cfg["max_turns"]:
            return "Refused: this was the last reply; only submit_tree is accepted.", True
        return super().tool(name, {"code": bare(args.get("code", ""))})

    # ------------------------------------------------------------------ record
    def autonomous(self):
        end, out = super().autonomous()["end"], self.usage_total["output_tokens"]
        why = [w for bad, w in ((not self.submitted, f"nothing was submitted ({end})"), (not self.could_revise, "no chance to revise after a result")) if bad]
        text = (self.dir / "programs" / f"v{self.submitted}.py").read_text() if self.submitted else None
        rec = {"task": self.task, "seeded": bool(self.seed), "report_withheld": self.host.withhold, "end": end, "valid": not why, "invalid_because": why, "final_version": self.submitted, "final_text": text,
               "revised": not why and text != (self.dir / "programs/v1.py").read_text(), "versions": len(self.versions), "requests": self.turns - bool(self.seed), "output_tokens": out,
               "cost_usd": round(self.cost, 6), "refused": self.refused, "feedback": self.v2_feedback, "practice": self.host.runs, "promotion_eligible": False}
        rec["revised_after_report"] = rec["revised"] and not rec["report_withheld"]
        (self.dir / "tree_record.json").write_text(json.dumps(rec, indent=1, default=str) + "\n")
        return rec
