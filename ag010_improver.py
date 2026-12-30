#!/usr/bin/env python3
"""AG010: the research improver. One Claude conversation reads a digest of the recorded histories of the twelve earlier
synthesis runs (no program source) and the findings documents, and proposes a revised acquisition procedure P1 within
the mutable fields of ag010_coder.MUTABLE. No simulator, no tools. The proposal is admitted only if
ag010_coder.check_procedure accepts it; a rejected proposal is a failed proposal and is not retried.

  uv run python ag010_improver.py digest                    print the digest size and its sections (no model call)
  uv run --extra claude python ag010_improver.py propose    writes docs/agent_ag010/procedure_p1.json and traces/ag010/improver/"""
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import ag001_coder as C1  # noqa: E402
import ag006_coder as C6  # noqa: E402
import ag010_coder as C10  # noqa: E402

D = ROOT / "docs"
ARCHIVED = [("AG006 fresh (block storage; standalone; told $6)", D / "agent_ag006/synthesis/fresh"), ("AG006 memory (block storage; standalone; told $6; research memory given)", D / "agent_ag006/synthesis/memory"),
            ("AG006 on demand (block storage; in the agent's stream; told $5; research memory given)", D / "agent_ag006/synthesis/on_demand"), ("AG007 fresh A (block storage; on demand; told $5)", D / "agent_ag007/synthesis/fresh_a"),
            ("AG007 fresh B (block storage; on demand; told $5)", D / "agent_ag007/synthesis/fresh_b"), ("AG007 memory C (block storage; on demand; told $5; research memory given)", D / "agent_ag007/synthesis/memory_c"),
            ("AG007-R (block storage; started from an inadequate registered program and its recorded failures; told $5)", D / "agent_ag007r/repair"), ("AG008 fresh (hook, contact dynamics; standalone; told $6)", D / "agent_ag008/synthesis/fresh"),
            ("AG008 on demand (hook; in the agent's stream; told $6; research memory given)", D / "agent_ag008/synthesis/on_demand")]
AG005 = [("AG005 one-shot (buttons with a stick; one reply, no simulator)", D / "agent_ag005/synthesis/synth_oneshot"), ("AG005 autonomous (buttons with a stick; standalone)", D / "agent_ag005/synthesis/synth_autonomous"),
         ("AG005 on demand (buttons with a stick; in the agent's stream)", D / "agent_ag005/synthesis/on_demand")]
FINDINGS = ["agent_ag005_findings.md", "agent_ag006_findings.md", "agent_ag007_findings.md", "agent_ag007r_findings.md", "agent_ag008_findings.md"]
PRICE = {"input_tokens": 4.0, "output_tokens": 20.0, "cache_read_input_tokens": 0.2, "cache_creation_input_tokens": 5.0}
SYSTEM = """\
You are a research agent improving HOW a robot system acquires new capabilities. You are not writing a robot program.

The system: a robot agent meets a task its tools cannot do and asks a coding agent for a program tool. The coding agent
gets a task description, the skills' signatures, and a black-box development simulator; it experiments, saves program
versions, and stops. A harness then chooses one saved version on task instances the coding agent never sees, and
evaluates the chosen one on further unseen instances. That whole routine is the ACQUISITION PROCEDURE. Its current form,
P0, is described below. Your job is to propose a revised procedure, P1, that makes future acquisitions better, using the
recorded evidence of twelve earlier acquisition runs.

P1 will be compared with P0 on two task families that are new to the system (one about retrieving a block from among
other blocks; one about placing a block on an occupied surface under contact physics). You are told nothing else about
them: P1 must be about how to work, not about any task. Each acquisition run in that comparison is limited to about
$2.00 of model usage and 30 turns, much less than the earlier runs you will read about (about $4-5 and 55-70 turns).

A procedure is a JSON object with exactly these fields:
  "guidance"      text, at most 500 words, shown to the coding agent under the heading HOW TO WORK
  "regression_on_save"   true/false: after every save_program the harness scores that version on a fixed set of development
                  tasks and tells the coding agent the result and, against its parent version, which tasks were gained and lost
  "regression_cases"     how many development tasks that fixed set has (0-12; each costs simulator time, not model budget)
  "stop_after_versions_without_gain"   null, or 2-6: the harness ends the run when that many consecutive saved versions
                  did not beat the best earlier regression score
  "memory"        true/false: also give the coding agent a research memory of eight general lessons from the first task family
plus "name": "P1" and "rationale": for each change, the recorded evidence it rests on.

You cannot change anything else: not the tools, the skills, the simulator, the sandbox, the budget, the turn limit, how
the final version is chosen, or how it is evaluated. Guidance must not refer to unseen evaluation instances.

Reply with one JSON object in a ```json block and nothing after it."""


def digest():
    parts = ["P0, THE CURRENT PROCEDURE\nThe coding agent is given the task text, the skill list, and this working text (nothing under HOW TO WORK, no automatic regression feedback, no early stop, no research memory):\n" + C10.ACCESS.strip()
             + "\nTools: run_python (experiments with the simulator client), save_program (code, parent, hypothesis), test_program (score a saved version on chosen development tasks), finish."]
    runs = []
    for name, d in AG005:
        s = json.loads((d / "synthesis.json").read_text())
        sel = s.get("selection") or {}
        runs.append({"run": name, "end": s.get("end"), "turns": s.get("turns"), "estimated_cost_usd": s.get("estimated_cost_usd"), "simulator_requests": s.get("simulator_calls"), "tool_calls": s.get("tool_calls"),
                     "versions": [{"version": v.get("version"), "lines": v.get("lines"), "turn": v.get("turn"), "note": v.get("note")} for v in s.get("versions", [])],
                     "selected": sel.get("selected"), "development_validation_by_version": {k: {x: t.get(x) for x in ("completed", "of", "skills_mean", "program_errors", "invalid_actions")} for k, t in (sel.get("table") or {}).items()}})
    for name, d in ARCHIVED:
        s, a = json.loads((d / "synthesis.json").read_text()), json.loads((d / "archive.json").read_text())
        runs.append({"run": name, "end": s.get("end"), "turns": s.get("turns"), "estimated_cost_usd": s.get("estimated_cost_usd"), "simulator_requests": s.get("simulator_calls"), "tool_calls": s.get("tool_calls"), "selected": a["selected"],
                     "versions": [{"version": c["version"], "parent": c["parent"], "hypothesis": c["hypothesis"], "lines": c["lines"], "saved_at_turn": c["turn"], "simulator_requests_at_save": c["simulator_requests_at_save"], "cost_usd_at_save": c["cost_usd_at_save"],
                                   "development_validation": f"{c['validation']['completed']} of {c['validation']['of']}", "by_size": c["validation"]["by_size"], "skills_per_episode": c["validation"]["skills_mean"],
                                   "against_parent": c["paired_with_parent"] and {"gained": len(c["paired_with_parent"]["gained"]), "lost": len(c["paired_with_parent"]["lost"])}, "status": c["status"]} for c in a["candidates"]]})
    parts.append("THE TWELVE EARLIER ACQUISITION RUNS (per run: how it went, every saved version with its stated hypothesis, its score on the development validation suite, and the paired change against its parent)\n" + json.dumps(runs, indent=1))
    for f in FINDINGS:
        parts.append(f"FINDINGS DOCUMENT {f}\n" + (D / f).read_text())
    return "\n\n==========\n\n".join(parts)


def check_digest(text):
    """No program source, nothing about the new families' instances, no AG010 material."""
    bad = [w for w in ("class SkillApproach:\n    def reset(self, task):\n        self", "def act(self, observation, last_result):\n        o", "11500", "12000-12049", "ClutteredRetrieval", "DynObstruction", "procedure_p0") if w in text]
    return bad


def propose(max_cost_usd=2.0, ledger=str(ROOT / "traces/campaign/ledger.json")):
    import ag006_budget
    out_dir = ROOT / "traces/ag010/improver"
    if (out_dir / "reply.json").exists():
        sys.exit("the improver has already run; a proposal is not retried")
    text = digest()
    bad = check_digest(text)
    if bad:
        sys.exit(f"digest contains excluded material: {bad}")
    ag006_budget.authorize("AG010", float(max_cost_usd))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "system.txt").write_text(SYSTEM)
    (out_dir / "digest.txt").write_text(text)
    t0 = time.time()
    r = C1.claude_step({"model": "claude-opus-5-5", "effort": "high", "max_tokens": 16000, "request_timeout_s": 900.0})(SYSTEM, [{"role": "user", "content": text + "\n\nPropose P1."}], None)
    usage = C1._usage(r)
    cost = round(sum(usage[k] * PRICE[k] for k in usage) / 1e6, 4)
    reply = "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
    m = re.findall(r"```json\s*(.*?)```", reply, re.S)
    proc, err = None, None
    try:
        proc = json.loads(m[-1] if m else reply)
        err = C10.check_procedure(proc)
    except Exception as e:  # noqa: BLE001
        err = f"not parseable: {type(e).__name__}"
    rec = {"model": "claude-opus-5-5", "effort": "high", "usage": usage, "estimated_cost_usd": cost, "wall_s": round(time.time() - t0, 1), "stop_reason": r.stop_reason, "digest_characters": len(text), "admitted": err is None, "rejected_because": err, "reply": reply}
    (out_dir / "reply.json").write_text(json.dumps(rec, indent=1) + "\n")
    C6.C5.record_cost(ledger, "AG010 research improver (procedure proposal)", cost, str(out_dir), {"usage": usage, "turns": 1, "end": "admitted" if err is None else "rejected: " + str(err)})
    if err is None:
        (D / "agent_ag010/procedure_p1.json").write_text(json.dumps(proc, indent=1) + "\n")
    print(json.dumps({k: rec[k] for k in ("estimated_cost_usd", "wall_s", "admitted", "rejected_because", "usage")}), "\n", reply[-3500:])


if __name__ == "__main__":
    if sys.argv[1:] == ["digest"]:
        t = digest()
        print(len(t), "characters;", "excluded material found:", check_digest(t))
        for p in t.split("\n\n==========\n\n"):
            print(" ", len(p), p[:70].replace("\n", " "))
    elif sys.argv[1:] == ["propose"]:
        propose()
    else:
        sys.exit(__doc__)
