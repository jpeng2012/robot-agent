#!/usr/bin/env python3
"""AG013, arm D2-N: direct frontier-model execution with a NOTES-ONLY experience memory (exploratory, AMP-inspired; not AMP1 or AMP1+).

Extends AG012-B. The episode harness is AG012's frozen one (ag012_direct.py, imported unchanged) under AG012-B's limits
(ag012b_direct.py, imported unchanged): same model and settings, 36 replies, physical decision and step limits,
observation and action authority, deadlines and the $0.60 episode cost guard with its pessimistic pre-call bound.

  practice    four DEVELOPMENT scenes in a fixed order. Each is an ordinary direct-execution episode whose briefing also
              shows the current notes. When the scene has ended the model is asked, in the same conversation, to rewrite
              the notes in full as plain text. Nothing else is carried from scene to scene.
  freeze      the notes after the fourth scene are written once, hashed and made read-only.
  evaluation  AG012's ten configurations in AG012's order. Every episode gets the same frozen notes in its briefing, a
              fresh conversation and a fresh interpreter. There is no way to change the notes there.

What the memory is: one text string of at most NOTES_CHARS characters. It is shown in the briefing; it is never placed in
the interpreter, written to a file the interpreter can read, imported or executed. Text that contains program code is
refused when it is saved (`notes_violations`). The model is given no transcript, result, analysis or strategy of AG012 or
AG012-B and nothing of the acquired provider.

  uv run python ag013_memory.py briefing        the two briefings as the model will read them (placeholder notes)
  uv run python ag013_memory.py dryrun <name>   zero API: scripted model, development seeds, private ledger, whole path
  uv run python ag013_memory.py pilot           PAID: practice, freeze, gate, evaluation; refuses unless docs/agent_ag013/protocol.json is frozen"""
import ast
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import ag001_coder as C1  # noqa: E402
import ag005_coder as C5  # noqa: E402
import ag006_budget  # noqa: E402
import ag012_direct as D  # noqa: E402
import ag012b_direct as DB  # noqa: E402  (sets AG012-B's limits in this process)
from robot_agent.coding_agent import estimate_cost, worst_case_cost  # noqa: E402

EXPERIMENT, PROTOCOL, OUT = "AG013", ROOT / "docs/agent_ag013/protocol.json", ROOT / "traces/ag013"
LIMITS, ORDER, PROVIDER = DB.LIMITS, D.ORDER, D.PROVIDER                      # AG012-B's limits, AG012's ten configurations and order
PRACTICE = [(3, 6000), (7, 6001), (3, 6002), (7, 6003)]                       # development seeds, both sizes; disjoint from the evaluation seeds
NOTES_CHARS = 6000
CONSOLIDATION = {"cap_usd": 0.45, "max_replies": 2}                           # per practice scene, beside the episode's own $0.60; same pessimistic pre-call bound
EVALUATION_GATE_USD = 4.00                                                    # evaluation starts only with this much left under the ceiling; otherwise no evaluation episode is run
D.EXPERIMENT = EXPERIMENT
_BASE_BRIEFING = D.briefing

PRACTICE_BLOCK = """

PRACTICE AND NOTES. This is practice scene {k} of {n}. Later you will attempt other scenes of this same task with no
memory of this conversation. Only your notes are carried over, as text shown where the current notes are shown below.
Variables, functions and files of this interpreter are not carried over. When this scene has ended you will be asked
once to rewrite the notes in full: at most {chars} characters of plain descriptive text. Program code in the notes is
refused.

Your current notes:
{notes}"""
EVALUATION_BLOCK = """

NOTES. Before this scene you practised this task on other scenes and wrote the notes below for yourself. They are all
that is carried over from that practice. They cannot be changed now, and they may be incomplete or wrong.

{notes}"""
NO_NOTES = "(none yet: this is the first practice scene)"
ASK = """This practice scene has ended ({end}; goal_met is {goal}). Now rewrite your notes.

Reply with the complete new notes as plain text and nothing else: your whole reply replaces the current notes. Do not
call a tool. At most {chars} characters. You may record: effective skill parameters, what the skills physically do and
how to tell from the observation what happened, grasp and placement observations, failure signatures, geometric and
strategic reasoning, and recovery guidance. Numbers and parameter lists are fine. Write description, not program code:
notes that contain code are refused."""
REFUSED = "The notes were not saved: {why}. Reply once more with the complete notes as plain descriptive text, at most {chars} characters, with no program code and no tool call."

CODE_NODES = (ast.Call, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda, ast.For, ast.While, ast.If, ast.With, ast.Try, ast.Import, ast.ImportFrom, ast.Return,
              ast.ListComp, ast.DictComp, ast.SetComp, ast.GeneratorExp, ast.AugAssign)
CODE_TEXT = [(r"```", "a code fence"), (r"\bsim\s*\.", "a call on `sim`"), (r"\bexecute_skill\s*\(", "a skill call written as code"), (r"\bdef\s+\w+\s*\(", "a function definition"),
             (r"\blambda\b.*:", "a lambda"), (r"^\s*(from\s+\w+\s+)?import\s+\w+", "an import")]


def _is_code(s):
    s = s.strip()
    if len(s.split()) < 2 and "(" not in s:
        return False
    for cand in (s, s + " pass" if s.endswith(":") else s):
        try:
            tree = ast.parse(cand)
        except (SyntaxError, ValueError, MemoryError, RecursionError):     # not parseable as Python: not code
            continue
        if any(isinstance(n, CODE_NODES) for n in ast.walk(tree)):
            return True
    return False


def notes_violations(text):
    """Why this text may not be saved as notes ([] when it may). Deterministic; the same check for every save."""
    if not isinstance(text, str) or not text.strip():
        return ["the notes are empty"]
    bad = []
    if len(text) > NOTES_CHARS:
        bad.append(f"{len(text)} characters; the limit is {NOTES_CHARS}")
    for i, line in enumerate(text.splitlines(), 1):
        for pat, what in CODE_TEXT:
            if re.search(pat, line):
                bad.append(f"line {i}: {what}")
        body = re.sub(r"^\s*(?:[-*+•]|\d+[.)])\s+", "", line)
        if any(_is_code(c) for c in [body, *re.findall(r"`([^`]+)`", line)]):
            bad.append(f"line {i}: program code")
    return bad[:8]


def with_notes(block, **kw):
    """Point AG012's (unchanged) briefing function at briefing + block, for this process."""
    D.briefing = lambda actions: _BASE_BRIEFING(actions) + block.format(**kw)


def _capture(model_step):
    """The conversation as the model last saw it, and the size of every prompt as the cost guard measured it
    (for quantifying, afterwards, what the notes' length did to the guard)."""
    seen = {"prompt_chars": []}

    def step(system, messages, tools):
        seen.update(system=system, messages=messages)
        seen["prompt_chars"].append(len(system) + len(json.dumps(messages, default=str)))
        return model_step(system, messages, tools)
    return step, seen


def consolidate(model_step, seen, notes, rec, note):
    """After a practice scene: ask for the notes in the same conversation (same system and tools, so the cached prefix is
    reused). Returns (notes, record). The previous notes stay unless a reply passes the check."""
    out = {"replies": 0, "estimated_cost_usd": 0.0, "usage": {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}, "model_s": 0.0, "refused": [], "saved": False, "end": None}
    if "system" not in seen:                                                  # the scene made no model call (infrastructure error or a limit before the first reply)
        return notes, {**out, "end": "no conversation"}
    system, messages = seen["system"], list(seen["messages"])
    last = messages[-1]
    assert last["role"] == "user"
    content = last["content"] if isinstance(last["content"], list) else [{"type": "text", "text": last["content"]}]
    messages[-1] = {"role": "user", "content": content + [{"type": "text", "text": ASK.format(end=rec["end"], goal=str(bool(rec["success"])).lower(), chars=NOTES_CHARS)}]}
    while out["end"] is None:
        if out["replies"] >= CONSOLIDATION["max_replies"]:
            out["end"] = "reply limit"
            break
        worst = worst_case_cost(LIMITS["model"], len(system) + len(json.dumps(messages, default=str)), LIMITS["max_tokens"]) or 0.0
        if out["estimated_cost_usd"] + worst > CONSOLIDATION["cap_usd"]:      # the same pessimistic bound as the episode guard, before the call
            out["end"] = "cost cap"
            break
        t = time.monotonic()
        r = model_step(system, messages, D.TOOLS)
        out["model_s"] += time.monotonic() - t
        out["replies"] += 1
        u = C1._usage(r)
        for k in u:
            out["usage"][k] += u[k]
        c = estimate_cost(LIMITS["model"], u) or 0.0
        out["estimated_cost_usd"] += c
        text = "\n".join(b.text for b in r.content if b.type == "text").strip()
        calls = [b for b in r.content if b.type == "tool_use"]
        why = ["a tool was called; nothing was run"] if calls else ["the reply was cut off"] if r.stop_reason == "max_tokens" else notes_violations(text)
        note(kind="consolidation", reply=out["replies"], stop_reason=r.stop_reason, usage=u, cost_usd=round(c, 5), text=text, tool_calls=[b.name for b in calls], refused=why)
        if not why:
            notes, out["saved"], out["end"] = text, True, "saved"
            break
        out["refused"].append(why)
        messages.append({"role": "assistant", "content": r.content})
        say = REFUSED.format(why="; ".join(why), chars=NOTES_CHARS)
        messages.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": b.id, "content": "Not run: the scene has ended.", "is_error": True} for b in calls] + [{"type": "text", "text": say}]})
    out.update(estimated_cost_usd=round(out["estimated_cost_usd"], 5), model_s=round(out["model_s"], 2), notes_chars=len(notes), notes_sha256=hashlib.sha256(notes.encode()).hexdigest())
    return notes, out


def run_practice(server, cases, model_step, out_dir, ledger, budget=None):
    """The practice scenes in order. Each scene and its consolidation are authorized together before the scene starts and
    booked when they end. Returns (rows, notes)."""
    out_dir, notes, rows = Path(out_dir), "", []
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "rows.jsonl", "a") as f:
        for k, (size, seed) in enumerate(cases, 1):
            try:
                ag006_budget.authorize(EXPERIMENT, LIMITS["episode_cap_usd"] + CONSOLIDATION["cap_usd"], ledger=ledger, **({"budget": budget} if budget else {}))
            except SystemExit as e:
                r = {"arm": "D2-N practice", "scene": k, "size": size, "seed": seed, "executed": False, "not_executed_because": str(e)}
            else:
                with_notes(PRACTICE_BLOCK, k=k, n=len(cases), chars=NOTES_CHARS, notes=notes or NO_NOTES)
                step, seen = _capture(model_step)
                before = hashlib.sha256(notes.encode()).hexdigest()
                r = {**D.run_direct(server, size, seed, step, out_dir, LIMITS), "arm": "D2-N practice", "scene": k, "executed": True, "notes_in_sha256": before, "notes_in_chars": len(notes), "prompt_chars": seen["prompt_chars"]}
                with open(out_dir / f"transcript_{size}_{seed}.jsonl", "a") as log:
                    def note(**kw):
                        log.write(json.dumps(kw, default=str) + "\n")
                    notes, r["consolidation"] = consolidate(model_step, seen, notes, r, note)
                (out_dir / f"notes_v{k}.txt").write_text(notes)
                total = round(r["estimated_cost_usd"] + r["consolidation"]["estimated_cost_usd"], 5)
                usage = {u: r["usage"][u] + r["consolidation"]["usage"][u] for u in r["usage"]}
                C5.record_cost(ledger, f"{EXPERIMENT} practice scene {k} with notes consolidation ({D.FAMILY} {size}, seed {seed})", total, out_dir, {"usage": usage, "turns": r["turns"] + r["consolidation"]["replies"], "end": r["end"]})
            rows.append(r)
            f.write(json.dumps(r) + "\n")
            f.flush()
            c = r.get("consolidation") or {}
            print("practice", size, seed, r.get("success"), r.get("end") or r.get("not_executed_because"), "turns", r.get("turns"), "cost", r.get("estimated_cost_usd"), "| notes", c.get("end"), c.get("notes_chars"), "cost", c.get("estimated_cost_usd"), flush=True)
    return rows, notes


def freeze_notes(notes, rows, directory):
    """Write the notes once, read-only, with their hash. Refuses empty notes, unfinished practice and a second freeze."""
    d = Path(directory)
    if (d / "notes_frozen.txt").exists():
        sys.exit("the notes are already frozen")
    if len(rows) != len(PRACTICE) or not all(r.get("executed") for r in rows):
        sys.exit("practice is incomplete: the notes are not frozen and no evaluation episode is run")
    bad = notes_violations(notes)
    if bad:
        sys.exit(f"the notes cannot be frozen ({bad}): no evaluation episode is run")
    (d / "notes_frozen.txt").write_text(notes)
    os.chmod(d / "notes_frozen.txt", 0o444)
    info = {"sha256": hashlib.sha256(notes.encode()).hexdigest(), "chars": len(notes), "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "after_practice_scenes": len(rows)}
    (d / "notes_freeze.json").write_text(json.dumps(info, indent=1) + "\n")
    return info


def frozen_notes(directory):
    d = Path(directory)
    if not (d / "notes_freeze.json").exists():
        sys.exit("the notes are not frozen")
    notes, info = (d / "notes_frozen.txt").read_text(), json.loads((d / "notes_freeze.json").read_text())
    if hashlib.sha256(notes.encode()).hexdigest() != info["sha256"]:
        sys.exit("the notes do not match their frozen hash")
    return notes, info


def run_evaluation(server, cases, model_step, notes_dir, out_dir, ledger, budget=None, gate_usd=EVALUATION_GATE_USD):
    """The evaluation episodes with the frozen notes. The notes are read once, shown in every briefing and checked again
    at the end. Episodes the budget refuses are listed as not executed."""
    notes, info = frozen_notes(notes_dir)
    s = ag006_budget.status(ledger, **({"budget": budget} if budget else {}))
    left = s["remaining_by_experiment"].get(EXPERIMENT, 0.0)
    if left + 1e-9 < gate_usd:
        sys.exit(f"evaluation gate: ${left:.4f} is left under the {EXPERIMENT} ceiling and ${gate_usd:.2f} is required; no evaluation episode is run")
    with_notes(EVALUATION_BLOCK, notes=notes)
    rows, out_dir = [], Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "rows.jsonl", "a") as f:
        for size, seed in cases:
            try:
                ag006_budget.authorize(EXPERIMENT, LIMITS["episode_cap_usd"], ledger=ledger, **({"budget": budget} if budget else {}))
            except SystemExit as e:
                r = {"arm": "D2-N", "family": D.FAMILY, "size": size, "seed": seed, "executed": False, "not_executed_because": str(e)}
            else:
                step, seen = _capture(model_step)
                r = {**D.run_direct(server, size, seed, step, out_dir, LIMITS), "arm": "D2-N", "executed": True, "notes_sha256": info["sha256"], "notes_chars": info["chars"], "prompt_chars": seen["prompt_chars"]}
                C5.record_cost(ledger, f"{EXPERIMENT} direct execution with frozen notes ({D.FAMILY} {size}, seed {seed})", r["estimated_cost_usd"], out_dir, {"usage": r["usage"], "turns": r["turns"], "end": r["end"]})
            rows.append(r)
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(size, seed, r.get("success"), r.get("end") or r.get("not_executed_because"), "turns", r.get("turns"), "skills", r.get("skills"), "cost", r.get("estimated_cost_usd"), flush=True)
    frozen_notes(notes_dir)                                                   # unchanged by the evaluation
    return rows


DRY_NOTES = ["Scene 1.\nresult = sim.execute_skill('pick_block_not_on_shelf', {'objects': ['robot', 'block1', 'shelf'], 'params': [0.5, 0.25]})",
             "Dry-run notes, version {v}. Placement params [0.3, 0.5] completed without the block entering the shelf; the count in the observation is the evidence.",]


def dryrun(name):
    """Zero API: scripted model through the whole paid path on development seeds with a private ledger and budget:
    two practice scenes (a refused save, then accepted ones), the freeze, the gate and two evaluation episodes."""
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    ledger, budget = str(d / "ledger.json"), str(d / "budget.json")
    Path(budget).write_text(json.dumps({"campaign_cap_usd": 75.0, "ceilings_usd": {EXPERIMENT: 6.0}}))
    n = {"i": 0, "notes": 0}

    def step(system, messages, tools):
        last = messages[-1]["content"]
        said = " ".join(b.get("text", "") for b in last if isinstance(b, dict)) if isinstance(last, list) else last
        if "rewrite your notes" in said or "were not saved" in said:
            n["notes"] += 1
            return C1.fake_response(("text", DRY_NOTES[0] if n["notes"] == 1 else DRY_NOTES[1].format(v=n["notes"])), usage=(4000, 600))
        n["i"] += 1
        if n["i"] % 4 == 0:
            return C1.fake_response(("tool", "finish", {"summary": "dry run"}), usage=(1500, 300))
        return C1.fake_response(("tool", "run_python", {"code": "k = globals().get('k', 0) + 1\nprint(k, sim.observe()['steps_used'])"}), usage=(1500, 300))
    global PRACTICE
    PRACTICE = PRACTICE[:2]
    srv = D.Server(d / "server.jsonl", D.DEV_RANGE)
    try:
        rows, notes = run_practice(srv, PRACTICE, step, d / "practice", ledger, budget)
        info = freeze_notes(notes, rows, d)
        ev = run_evaluation(srv, [(3, 6002), (7, 6003)], step, d, d / "evaluation", ledger, budget)
    finally:
        srv.close()
    print(json.dumps({"practice": [{"end": r["end"], "notes": r["consolidation"]["end"], "refused": r["consolidation"]["refused"]} for r in rows], "freeze": info,
                      "evaluation": [{k: r.get(k) for k in ("size", "seed", "turns", "end", "notes_sha256")} for r in ev], "ledger": ag006_budget.status(ledger, budget)["by_experiment"]}))


def frozen_protocol():
    p = json.loads(PROTOCOL.read_text()) if PROTOCOL.exists() else {}
    if not str(p.get("status", "")).startswith("FROZEN"):
        sys.exit("the AG013 protocol is not frozen")
    bad = [f for f, h in p["files_sha256"].items() if hashlib.sha256((ROOT / f).read_bytes()).hexdigest() != h]
    if bad:
        sys.exit(f"changed since the freeze: {bad}")
    mine = {"limits": LIMITS, "episode_order": [list(x) for x in ORDER], "practice_order": [list(x) for x in PRACTICE], "provider": PROVIDER, "notes_chars": NOTES_CHARS, "consolidation": CONSOLIDATION, "evaluation_gate_usd": EVALUATION_GATE_USD}
    if any(p.get(k) != v for k, v in mine.items()):
        sys.exit("the code does not match the frozen protocol")
    return p


if __name__ == "__main__":
    a = sys.argv[1:]
    if a == ["briefing"]:
        s = D.Server(OUT / "briefing_server.jsonl", D.DEV_RANGE)
        try:
            s.call("reset", family=D.FAMILY, size=3, seed=6000)
            acts = s.call("available_actions")["actions"]
            with_notes(PRACTICE_BLOCK, k=1, n=len(PRACTICE), chars=NOTES_CHARS, notes=NO_NOTES)
            print(D.briefing(acts) + "\n\n" + "=" * 30 + " after a practice scene, appended to the conversation " + "=" * 30 + "\n" + ASK.format(end="<how the scene ended>", goal="<true|false>", chars=NOTES_CHARS))
            with_notes(EVALUATION_BLOCK, notes="<the frozen notes>")
            print("\n" + "=" * 30 + " evaluation briefing " + "=" * 30 + "\n" + D.briefing(acts))
        finally:
            s.close()
    elif len(a) == 2 and a[0] == "dryrun":
        dryrun(a[1])
    elif a == ["pilot"]:
        frozen_protocol()
        if (OUT / "evaluation" / "rows.jsonl").exists():
            sys.exit("AG013 has been run: it is not repeated")
        ledger = str(ROOT / "traces/campaign/ledger.json")
        step = C1.claude_step(LIMITS)
        if not (OUT / "notes_freeze.json").exists():
            if (OUT / "practice" / "rows.jsonl").exists():
                sys.exit("practice was started and did not reach the freeze: it is not repeated; report it")
            srv = D.Server(OUT / "practice" / "server.jsonl", D.DEV_RANGE)
            try:
                rows, notes = run_practice(srv, PRACTICE, step, OUT / "practice", ledger)
            finally:
                srv.close()
            print("notes frozen:", freeze_notes(notes, rows, OUT))
        srv = D.Server(OUT / "evaluation" / "server.jsonl", D.PILOT_RANGE)
        try:
            run_evaluation(srv, ORDER, step, OUT, OUT / "evaluation", ledger)
        finally:
            srv.close()
    else:
        sys.exit(__doc__)
