#!/usr/bin/env python3
"""SCALE001-M10 turn_switch S2: one persistent acquisition session (stage ts2_acquire, run m10ts2_acquire1). IMPLEMENTED
2026-12-12 (turn 81), CPU tests only; NOT AUTHORIZED: the preparation launch and the paid session each need the user's
written record. Protocol: docs/scale001/m10/turn_switch/s2/S2_PROTOCOL.md.
Amendment 1 (turn 83, S2_AMENDMENT_1.md): the expanded scoring panel and agent folder (agent_x), pairs against each situation's
matched baseline run, at most 3 scores within the unchanged caps, and a launch gate on the frozen preservation-coverage GO.

Reused unchanged: the resumed handover session (m10_ho_resume.ResumeSession over m10_ho.HandoverSession over
m10_e2e.StackSession: session loop, cold-bound cost guard, meter, truncation recovery, feedback records, saves by code or by
base + edits (m10_acq.apply_edits), the first-save reservation, every save scored automatically through RouteHost, candidate
report, submit naming a version), acquisition_harness_v2 (hash-pinned), the library host (m7_library_execution.Host with
continuation among its composed operations; grants as before), the paid runner m10_compose3.run, the trace of library use
(m10_ho.reuse_trace). New here, in this module only:
  TsSession      no starting version (a fresh session: version 1 is the agent's first save); the first agent save is refused
                 unless the money remains for reading its score AND one more revision (ResumeSession's rule, moved to the first
                 save); no local_score tool; the turn_switch text (edits of the handover text: task, trigger schedule,
                 evidence, scores, library)
  ToolHost       m10_ts2_toolhost in the policy environment, without any API variable

  .venv/bin/python m10_ts2.py prompt | feasibility | manifest | run       (prints to stderr: the shared coder modules redirect stdout)"""
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS

import acquisition_budget_v2 as BV
import acquisition_harness_v2 as AH
import m10_e2e as E
import m10_ho as HO
import m10_ho_resume as RES
import m10_library as ML
import m7_library_access as ACC
import m7_library_execution as LX
import m8_harness as H
import scale001_m3_coder as M3
import scale001_m4a1_coder as A1

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "docs/scale001/m10/turn_switch/s2"
DATA = ROOT.parent / "external/scale001/out/m10ts2"
AGENT, PANEL_ITEMS = DATA / "agent_x", DATA / "panel/expanded/items.json"   # amendment 1: = m10_ts2_panel.XAGENT, XITEMS (expanded panel)
XBASE, XGO = DATA / "panel/expanded/baseline.json", DATA / "panel/expanded/go_no_go.json"
OUT = DATA / "runs"
STAGE, RUN, EXPERIMENT = "ts2_acquire", "m10ts2_acquire1", "m10_ts2"
AUTH = DOCS / "m10ts2_acquire1_authorization.json"
LEDGER = DATA / "gpu_ledger_session.jsonl"
CONT_MAX = 3                                                     # = m10_ts2_toolhost.CONT_MAX (amendment 1)
S_PER_STEP, START_S = 0.25, 300                                   # = m10_ts2_panel worst-case accounting


def n_items():
    """Situations of the expanded scoring panel (faithful matched baselines); before finish2, the 13 of the expanded panel."""
    if XBASE.exists():
        return sum(r["fidelity"]["ok"] for r in json.loads(XBASE.read_text())["records"].values())
    return len(json.loads(PANEL_ITEMS.read_text())["items"]) if PANEL_ITEMS.exists() else 13


N_ITEMS = n_items()
WORST_H = (N_ITEMS * 1200 * S_PER_STEP + START_S) / 3600          # 1.17 h per score with all 13
LIBRARY_IDS = ("cap_1efe54cf8c5d", "cap_58481ab9a5f1", "cap_90284a70d9c9")   # = m10_ts2_panel.library_entries() (records declaring this robot)
CFG = {**HO.CFG, "max_cost_usd": 5.0, "max_turns": 30, "max_requests": 30, "max_score_calls": CONT_MAX, "max_saves": CONT_MAX, "max_wall_s": 6 * 3600,
       "label_prefix": "ts2"}                                     # pre-check cases: the first two with offline inputs (cases())
CAPS = {"sessions": 1, "session_usd_cap": 5.0, "session_requests_cap": 30, "api_usd_cap": 5.0, "model_requests_cap": 30, "simulator_runs_cap": CONT_MAX,
        "gpu_h_cap": 3.0, "extra_storage_gb": 0.3, "training": False, "downloads": 0}   # unchanged limits (amendment 1 changes the count, not the caps)
FEEDBACK_CHARS = RES.FEEDBACK_CHARS

# ------------------------------------------------------------------ tools: the resumed session's, without local_score
TS_TOOLS = [t for t in RES.RESUME_TOOLS if t["name"] != "local_score"]

# ------------------------------------------------------------------ the handover text, changed where the task differs
TASK = """You are writing a robot capability for a simulated bimanual robot (two 6-joint arms with parallel grippers, RoboTwin
"aloha-agilex", task turn_switch). A frozen vision-language-action policy (pi0.5) normally controls the robot. The task:
turn the switch on the table, as the episode's instruction says in words. The episode succeeds when the simulator's
official check sees the switch turned (you cannot see that check). Episodes are limited to 1200 steps."""
FRESH = """No program has been written for this task. Find out, from the situations and from the scores of your own versions,
where the policy alone falls short; decide what is worth adding; and write a program. Nobody has told you what goes wrong."""
TRIGGER = """Your program is called by a RUNTIME trigger only: after step 100, 200, ..., 1100 of an episode that is still
running, unless a call of your program is still running; at most 6 calls per episode, of which at most 2 may move the robot.
The schedule is fixed: a call is not a sign that anything is wrong, and calls happen in episodes the policy would complete
as well as in others. A call that returns a status other than "continue" before giving any action changes nothing: the
policy goes on with the actions it had planned, and the call does not count as one of the 2. Once your program has given
actions, it ends the call whenever it decides, with its own status ("completed" when it judges its work done, or "handoff",
"failed", "abstain"); it does not have to use its whole step budget. After any status other than "continue", or when a call
reaches its limits, the policy continues from the current scene with its original instruction until the episode ends."""
ACCESS = """YOUR ACCESS (tools). /evidence (read-only, in run_python): one directory per situation of the panel: a moment of
an episode in which the policy had acted alone for 100 steps, at which your program is called for the first time. Where a
folder has them, history.npz and trigger_obs.npz are the exact inputs of reset() and of the first step() at that call
(load_npz(path) returns the nested dict); check_program runs on those cases only (index.json: offline_check_inputs); scores
cover every situation. /evidence/index.json lists the situations and /evidence/panel.json the panel. Nothing else about the
situations is given before your first score.
/evidence/library/ holds the programs of the capability library whose record declares this robot (source and record each);
/evidence/library/index.json lists them and, by id and family only, the library's other entries, acquired for other robots
or environments."""
SCORED = "Every version you save that passes the checks is scored automatically (SCORES below)."
SCORES = """

SCORES. Saving a version scores it automatically with the policy (a continuation score): in each of the {n} situations of the
panel the episode is replayed as recorded up to step 100, your program is called by the runtime trigger as in a real episode,
and the policy continues after it, to step 1200 or the end of the task ({budget} steps from the first call; your program's
steps count against them); the task's own check decides. Each situation is compared with one run of the policy alone from
the same replay with the same trigger and the same steps (its program declined every call). In some situations the policy
alone completes the task, in others it does not; the score says which for each. Per situation you get the outcome
(completed_by_program, completed_after_handback, completed_by_policy or not_completed_within_budget), the outcome of the
policy alone, the pair (gained or not gained where the policy alone did not complete; kept or lost where it did; or not
counted, with the reason), your calls and how the calls that moved the robot ended, your steps, the policy's steps after your
last actions, and the grippers at hand-back and at the end; plus totals. After each score
/evidence/continuation/<label>/<case>/ holds what the robot recorded from step 100 on: camera images named by step (frames/,
frames_native/), its joint states and actions per step with who acted (steps.jsonl), the runtime's call log and your
program's own records (calls.jsonl), and the result (outcome.json). An episode ends when the task's check succeeds, so the
length of a record shows when that happened; your program cannot see that check while it runs. The policy is not exactly
repeatable, so one gained or lost situation can be its own variation. A score takes about 40 to 55 minutes of simulation;
at most {cont} in this session, one per saved version. In history.npz, trigger_step and release_step are the step of the
call, release_index its place in the schedule (1 at step 100) and invocation the number of the call in the episode.

EDITS. save_program takes either code (the whole file) or base (the number of a saved version) with edits: a list of exact
replacements {"old": ..., "new": ...}, applied in order; each old text must occur exactly once. The result is checked as a whole
file and saved as a new version; saved versions never change. check_program takes the same forms.

WORK IN STEPS. Each of your replies, its reasoning included, is limited to {max_tokens} output tokens; a reply that reaches the
limit is lost. Develop the program in steps: save a small executable version early, read its score, and extend or revise it
from what the evidence and the scores show, rather than writing a complete solution in one reply."""
LIBRARY = """

THE LIBRARY. Programs acquired earlier, for other tasks, are stored in the capability library. /evidence/library/ holds the
ones whose record declares this robot: {ids}. None was acquired for this task, and nobody has checked whether any of it is
useful here. In your program, library("<id>") returns an object with everything that program defines: its class
RecoveryCapability (create an object of it, call its methods, or derive a class from it) and its functions. It runs inside
your program, under the same limits. Using it is optional: you may call it as it is, derive from it, copy or change parts of
its code in your own program, or write your own. Write the id out as text in the call. (In run_python there is no library():
read the source file there.) Scores and checks show at the front of your evidence text which of its functions your program
called and how many of its chunks of actions you passed on."""
EDITS = [
    (("You are writing a robot capability for a simulated bimanual robot", "Episodes are limited to 1200 steps."), TASK),
    (("No program has been written for this task.", "Nobody has told you what goes wrong."), FRESH),
    (("Your program is called by a RUNTIME trigger only:", "continues from the current scene with its original instruction."), TRIGGER),
    ("do not sweep an arm\n                    through the block, the pad or the other arm.", "do not sweep an arm\n                    through the switch, the table or the other arm."),
    (("YOUR ACCESS (tools). /evidence (read-only, in run_python):", "holds the capability library's programs that your program may use (source and record each)."), ACCESS),
    (("Every version you save\nthat passes the static check is SCORED AUTOMATICALLY", "share kept of the second)."), SCORED),
    (("\n\nTWO KINDS OF SCORE.", "You decide whether and when to use\nthem."), SCORES),
    (("\n\nWORK IN STEPS.", "rather than writing a complete solution in one reply."), ""),
    (("\n\nTHE LIBRARY.", "actions you passed on."), LIBRARY),
    (("After the session, an automatic ranking orders", "which version goes on."),
     "After the session a reviewer decides which version goes on, from all of its scores; a version that lost a situation the policy alone completes is not recommended."),
]


class TsSession(RES.ResumeSession):
    def __init__(self, run_dir, step, host, items, cases, evidence=None, **k):
        self.seed, self.evidence, self.locals, self.edit_log, self.first_save_reservation = None, Path(evidence or AGENT), [], [], None
        HO.HandoverSession.__init__(self, run_dir, step, host, items, cases,
                                    **{**{x: CFG[x] for x in ("max_turns", "max_requests", "max_score_calls", "max_saves", "max_wall_s", "label_prefix", "max_cost_usd")}, **k})

    def system(self):
        text = E._edit(HO.HandoverSession.system(self), EDITS)
        return (text.replace("{budget}", "1,100").replace("{cont}", str(CONT_MAX)).replace("{n}", str(N_ITEMS)).replace("{max_tokens}", f"{CFG['max_tokens']:,}")
                .replace("{ids}", ", ".join(LIBRARY_IDS)))

    def _ask(self, system, messages, tools, plan):
        return self.model(system, messages, TS_TOOLS, plan)

    def autonomous(self):
        saved = HO.HO_TOOLS
        HO.HO_TOOLS = TS_TOOLS
        try:
            out = HO.HandoverSession.autonomous(self)
        finally:
            HO.HO_TOOLS = saved
        out["ts2"] = {"seeded": None, "edits": self.edit_log, "first_save_reservation": self.first_save_reservation, "continuation_scores": self.continuations}
        (self.dir / "ts2_record.json").write_text(json.dumps(out["ts2"], indent=1, default=str) + "\n")
        (self.dir / "session_record.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
        return out

    def first_save_reserve(self):
        """ResumeSession.first_save_reserve with this session's tools."""
        system, messages, results, remaining = self._v2_ctx
        m, out = self.cfg["model"], self.cfg["max_tokens"]
        toks = M3.cost_bound(self.cfg, system, messages + [{"role": "user", "content": results}], TS_TOOLS, None)[1]
        first = toks + AH.result_tokens_bound(["save_program"] + remaining)
        second = first + out + AH.result_tokens_bound(["save_program"])
        need = BV.request_bound_usd(m, first, out) + BV.request_bound_usd(m, second, out)
        return {"allowed": self.cost + need <= self.cfg["max_cost_usd"] + 1e-12, "spent_usd": round(self.cost, 6), "reserved_usd": round(need, 6), "cap_usd": self.cfg["max_cost_usd"],
                "est_prompt_tokens": int(toks), "first_request_tokens": int(first), "revision_request_tokens": int(second)}

    def _tool(self, name, args):
        if name == "local_score" and not self.submitted:
            return "unknown tool local_score", True
        return super()._tool(name, args)

    def _save(self, args, prov, edits=None):
        """ResumeSession._save without a seed: the first-save reservation applies to the agent's first save (version 1)."""
        if not self.versions and self.score_calls < self.cfg["max_score_calls"] and not self.pending():
            p = self.first_save_reserve()
            self.first_save_reservation = p
            self.v2_reservations.append({"turn": self.turns, "tool": "save_program (first save)", **p})
            if not p["allowed"]:
                return (f"Not saved and not scored (nothing charged): after this version's score the session could not pay for reading it and for one "
                        f"more revised version (${p['spent_usd']:.2f} spent + ${p['reserved_usd']:.2f} reserved > ${p['cap_usd']:.2f}). Submit, or save nothing."), True
        n, self.host.last = len(self.versions), None
        out, err = HO.HandoverSession._tool(self, "save_program", args)
        if len(self.versions) > n:
            v = self.versions[-1]
            v["edit"] = prov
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
            head = out[:out.index(":\n", out.index("Automatic acquisition score of version")) + 2]
            out = head + json.dumps(r["result"], default=str)[:FEEDBACK_CHARS]
        out = out.replace("Automatic acquisition score of version", "Automatic continuation score of version").replace(
            f"({A1.R1.COND}; charged to the score budget, now", "(panel; continuation scores used:")
        return out, err


# ------------------------------------------------------------------ hosts and the paid run (m10_compose3.run takes this module)
class ToolHost(HO.ToolHost):
    """m10_ts2_toolhost in the policy environment with the S2 agent folder, this session's GPU cap and ledger, and no API variable."""

    def __init__(self):
        import os
        env = {**{k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC")}, "M4_ACQ_ITEMS": "/nonexistent", "M4_ACQ_EVIDENCE": str(AGENT),
               "M4_ACQ_GPU_CAP_H": str(CAPS["gpu_h_cap"]), "M10_TS2_LEDGER": str(LEDGER), "M10_TS2_STORAGE_GB": str(CAPS["extra_storage_gb"])}
        self.p = subprocess.Popen([str(M3.POLICY_PY), "-B", str(ROOT / "m10_ts2_toolhost.py")], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env, cwd=str(ROOT))


def names():
    return ["acquire1"]


def cases(agent=AGENT):
    """(all situations, the ones with offline check inputs, the two fixed pre-check cases)."""
    idx = json.loads((Path(agent) / "index.json").read_text())["cases"]
    chk = [c["case"] for c in idx if c["offline_check_inputs"]]
    return [c["case"] for c in idx], chk, chk[:2]


def session(name, d, step, host=None, evidence=None):
    grant = json.loads(AUTH.read_text()).get("library_execution") if AUTH.exists() else None
    its, chk, pre = cases(evidence or AGENT)
    inner = HO.Host(host or ToolHost(), grant, EXPERIMENT, M3.static_check, Path(d) / "composed", library=ACC.Library(ML.load()))
    return TsSession(d, step, RES.RouteHost(inner), its, chk, evidence=evidence, precheck_cases=pre)


def prompt():
    with tempfile.TemporaryDirectory() as t:
        return TsSession(t, None, RES.RouteHost(A1.FakeHost()), [], []).system()


# ------------------------------------------------------------------ feasibility: the real session class, scripted model, fake host
PROFILE = {**RES.PROFILE}
SCENARIOS = {"short": (4, 2, 2, 1700), "long": (8, 3, 2, 1700), "long, 3k analysis replies": (8, 3, 2, 3000), "short, 3 revisions": (4, 2, 3, 1700)}


def feedback_example():
    """A full-size panel result: every situation of the scoring panel with the longest values its fields take (amendment 1 totals)."""
    import m10_ho_calling as CR
    import m10_ts2_score as SC
    row = {"outcome": "not_completed_within_budget", "calls": {"observation": 6, "physical": 1, "partial": 1, "failed": 1, "endings": {e: 1 for e in CR.ENDINGS}},
           "steps_under_program": 300, "policy_steps_after_handback": 1000, "budget_steps": SC.BUDGET, "baseline": "not_completed", "paired": SC.NOT_COMPARABLE,
           "grippers_open_at_handback": [False, False], "grippers_open_at_end": [False, False], "frames": ["s0400_handback_head_camera.jpg"] * 3}
    rows = {f"case_{k:02d}": row for k in range(1, N_ITEMS + 1)}
    tot = {"matched_success": {"comparable": N_ITEMS, "kept": N_ITEMS, "lost": 0}, "matched_failure": {"comparable": N_ITEMS, "gained": N_ITEMS, "not_gained": 0},
           "invalid_reconstruction": [f"case_{k:02d}" for k in range(1, N_ITEMS + 1)]}
    return SC.feedback_x(rows, tot, f"ts2_score{CONT_MAX}_v{CONT_MAX}")


def simulate(scenario, saves="edits", cap=5.0):
    """One scripted session through TsSession, the cold-bound guard, the post-score and first-save reservations and the
    pricing of acquisition_budget_v2 (as m10_ho_resume.simulate, without a seed)."""
    import ag001_coder as C1
    pre, mid, rev, aout = SCENARIOS[scenario]
    pr = PROFILE
    seq = [("run_python", aout)] * pre
    for _ in range(rev):
        seq += [("save_program", pr["save_out"][saves])] + [("run_python", aout)] * mid
    seq += [("submit", pr["submit_out"])]
    it, state = iter(seq), {"prev": 0, "cold": True, "k": 0}

    def model(system, messages, tools, plan):
        kind, out = next(it, ("submit", pr["submit_out"]))
        n = int(plan["est_prompt_tokens"] * pr["actual_per_estimate"])
        read = 0 if state["cold"] else min(state["prev"], n)
        pad = "y" * int(out * pr["chars_per_output_token"])
        if kind == "save_program":
            body = {"note": "n", **({"base": state["k"], "edits": [{"old": "# version", "new": "# version" + pad[:pr["edit_chars"]]}]} if saves == "edits" and state["k"] else
                                   {"code": A1.CAP + f"# version {state['k']}\n# " + pad[:16000]})}
            state["k"] += 1
        else:
            body = {"code": "print(1) #" + pad} if kind == "run_python" else {"summary": "s"}
        r = C1.fake_response(("tool", kind, body))
        r.usage = NS(input_tokens=0, output_tokens=out, cache_read_input_tokens=read, cache_creation_input_tokens=n - read,
                     cache_creation={"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": n - read})
        state.update(prev=n, cold=kind == "save_program")
        return r
    with tempfile.TemporaryDirectory() as t:
        host = RES._Host(feedback_example())
        s = TsSession(Path(t) / "s", model, RES.RouteHost(host), ["case_01"], ["case_01"], evidence=Path(t), precheck_cases=["case_01"], max_cost_usd=cap)
        r = s.autonomous()
    read = sum(1 for f in r["feedback"] if f["processed"] and f["version"])
    return {"scenario": scenario, "saves": saves, "cap_usd": cap, "end": r["end"], "valid": r["valid"], "versions_scored": len(s.continuations), "results_read": read,
            "requests": s.turns, "spent_usd": round(s.cost, 2), "first_save_reservation_usd": (s.first_save_reservation or {}).get("reserved_usd"),
            "refused": [x["why"][:120] for x in s.refused]}


def feasibility():
    rows = [simulate(n, m, c) for c in (5.0, 4.0) for m in PROFILE["save_out"] for n in SCENARIOS]
    at = [r for r in rows if r["cap_usd"] == CFG["max_cost_usd"]]
    return {"cap_usd": CFG["max_cost_usd"], "profile": PROFILE, "scenarios": rows, "lowest_results_read_at_cap": min(r["results_read"] for r in at),
            "fits": all(r["results_read"] >= 2 for r in at) and CFG["max_cost_usd"] <= CAPS["api_usd_cap"],
            "note": "estimates under the stated profile, not guarantees: the runtime guard decides on every request; 'fits' asks that the first score AND one revision's score reach the agent"}


def grant_proposal():
    """The library grant a session authorization would carry (m7_library_execution.grant_refusal's fields): the programs whose
    record declares this robot, each with its implementation hash. Proposed only; nothing is granted here."""
    import m7_capability_record as CR7
    lib = ACC.Library(ML.load())
    return {"authorized": "<the user's decision>", "authorized_by": "<the user>", "scope": LX.SCOPE, "experiment": EXPERIMENT,
            "programs": {pid: CR7.value(lib.records[pid], "implementation_sha256") for pid in LIBRARY_IDS}}


def manifest():
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()  # noqa: E731
    mods = ["m10_ts2.py", "m10_ts2_toolhost.py", "m10_ts2_panel.py", "m10_ts2_score.py", "m10_ts2_client.py", "m10_ts_client.py", "m10_ts_s1.py", "m10_ho_resume.py",
            "m10_ho_resume_panel.py", "m10_acq.py", "m10_ho.py", "m10_e2e.py", "m10_ho_calling.py", "m10_compose3.py", "m7_library_execution.py", "m7_library_access.py", "m10_library.py",
            "m8_harness.py", "acquisition_harness_v2.py", "acquisition_harness_v2_recovery.py", "acquisition_autoscore.py", "acquisition_budget_v2.py", "scale001_m4a1_coder.py",
            "scale001_m4r1_coder.py", "scale001_m3_coder.py", "ag001_coder.py", "scale001_m4r1_toolhost.py", "scale001_m3_toolhost.py", "scale001_eval_recorder_m10ho.py",
            "scale001_eval_recorder_m4rc_e2e.py", "scale001_eval_recorder_m4rc.py", "scale001_eval_recorder_m4.py", "scale001_m4rc_v1_driver.py", "scale001_m4r1_driver.py",
            "scale001_m4_simguard.py", "scale001_m3_runtime.py", "src/robot_agent/code_sandbox.py", "m10_ts2_npz_audit.py"]
    data = {"expanded/items.json": PANEL_ITEMS, "expanded/baseline.json": XBASE, "expanded/go_no_go.json": XGO, "items.json": DATA / "panel/items.json",
            "baseline.json": DATA / "panel/baseline.json", "library.json": ROOT / "docs/scale001/m10/library/library.json", "run_ts2.sh": DOCS / "run_ts2.sh",
            "S2_PROTOCOL.md": DOCS / "S2_PROTOCOL.md", "S2_AMENDMENT_1.md": DOCS / "S2_AMENDMENT_1.md",
            "instructions_ts_s1.json": ROOT / "docs/scale001/m10/turn_switch/instructions_ts_s1.json",
            **{f"expanded/prefix/{p.name}": p for p in sorted((DATA / "panel/expanded/prefix").glob("*.jsonl"))}}
    agent = sorted(str(p.relative_to(AGENT)) for p in AGENT.rglob("*") if p.is_file()) if AGENT.exists() else []
    return json.loads(json.dumps({"stage": STAGE, "run": RUN, "modules_sha256": {m: sha(ROOT / m) for m in mods}, "data_sha256": {k: sha(p) if p.exists() else "missing" for k, p in data.items()},
                                  "agent_folder_sha256": hashlib.sha256("".join(f"{r}:{sha(AGENT / r)}\n" for r in agent).encode()).hexdigest() if agent else "missing",
                                  "instructions_sha256": sha(DOCS / "agent_instructions.txt") if (DOCS / "agent_instructions.txt").exists() else "missing",
                                  "tools_sha256": H.sha(TS_TOOLS), "cfg": CFG, "caps": CAPS, "library_grant_proposal": grant_proposal(), "feasibility": feasibility()}))


def launch():
    import m10_compose3 as RUNNER
    a = json.loads(AUTH.read_text()) if AUTH.exists() else {}
    go = json.loads(XGO.read_text()).get("go") if XGO.exists() else None
    why = LX.grant_refusal(a.get("library_execution"), EXPERIMENT) or (None if XBASE.exists() else "the expansion launch has not run (m10_ts2_panel.py prep2, finish2)") \
        or (None if go is True else "the frozen preservation-coverage go/no-go is not GO") or (None if AGENT.exists() else "the expanded agent folder is not built")
    if why:
        sys.exit(f"{why}; nothing was run")
    return RUNNER.run(x=sys.modules[__name__])


if __name__ == "__main__":
    cmd = (sys.argv[1:] or [""])[0]
    if cmd == "prompt":
        DOCS.mkdir(parents=True, exist_ok=True)
        (DOCS / "agent_instructions.txt").write_text(prompt() + "\n")
    f = {"prompt": prompt, "feasibility": feasibility, "manifest": manifest, "run": launch}.get(cmd)
    r = f() if f else __doc__
    print(r if isinstance(r, str) else json.dumps(r, indent=1, default=str))
