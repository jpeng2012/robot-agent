#!/usr/bin/env python3
"""AG007-R experiment B: harness-triggered autonomous repair of a registered but inadequate capability.

The AG006 synthesis harness is used unchanged (same task text, skill contracts, black-box development simulator, tools,
validation suite and selection rule). What is new is the context: the incumbent program is pre-saved as version 1, and
the prompt carries its source and its failed development validation episodes as recorded. Nothing else is given: no
research memory, no other program, no reference, no analysis of why it fails, no held-out or reserve seed.

  uv run python ag007r_coder.py context                      print the repair context (no model call)
  uv run --extra claude python ag007r_coder.py repair <run_dir> registry=<copy of the deficient registry> [max_cost_usd=5]"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import ag006_agent as G6  # noqa: E402
import ag006_coder as C6  # noqa: E402
import ag007r_lifecycle as L  # noqa: E402

INCUMBENT = "cap_a38b92b4eba5"
INCUMBENT_SOURCE = ROOT / "docs/agent_ag006/programs/claude_on_demand_v1.py"
INCUMBENT_VALIDATION = ROOT / "traces/ag006/stream/synthesis_1/validation_v1.jsonl"       # development seeds only (the frozen 44-episode suite)


def context():
    code = INCUMBENT_SOURCE.read_text()
    assert "cap_" + hashlib.sha256(code.encode()).hexdigest()[:12] == INCUMBENT
    rows = [r for r in map(json.loads, open(INCUMBENT_VALIDATION)) if "seed" in r]
    failed = [r for r in rows if not r["success"]]
    text = ("\n\nA PROGRAM FOR THIS TASK ALREADY EXISTS. It is registered and in use by the robot agent, and it falls short: on the fixed development "
            f"validation tasks it completes {sum(r['success'] for r in rows)} of {len(rows)}, and the agent has failed tasks while using it. "
            "It is saved here as version 1 (you can run it with test_program). Your job is to deliver a better program for the same task: you may diagnose and repair this one, "
            "or redesign it, as you judge best. Give `parent` when a version is derived from an earlier one. The final program is chosen from ALL versions, including version 1, by the rule above.\n\n"
            "Version 1 (the registered program):\n```python\n" + code + "```\n\n"
            "Its failed development validation episodes, as recorded (one line per decision: skill, objects, params -> status, simulator steps):\n")
    for r in failed:
        text += f"\n{C6.FAMILY}{r['size']}_{r['seed']}: ended by {r['end']}; blocks stored at the end {r['done_items']} of {r['size']}; {len(r['decisions'])} decisions\n"
        text += "".join(f"  {i + 1:3d} {d['action']['skill']}({', '.join(d['action']['objects'])}) {[round(p, 3) for p in d['action']['params']]} -> {d['status']}, {d['steps']}\n" for i, d in enumerate(r["decisions"]))
    return text, {"condition": "repair", "incumbent": INCUMBENT, "incumbent_validation": f"{sum(r['success'] for r in rows)} of {len(rows)}", "failed_episodes_given": [f"{C6.FAMILY}{r['size']}_{r['seed']}" for r in failed],
                  "memory_entries": [], "registry_example": None, "added_characters": len(text)}, code


def repair(run_dir, registry, max_cost_usd=5.0, ledger=str(ROOT / "traces/campaign/ledger.json")):
    import ag006_budget
    ok, why = L.repair_allowed(registry, INCUMBENT)
    if not ok:
        sys.exit("repair not allowed: " + why)
    ag006_budget.authorize("AG007R", float(max_cost_usd))
    text, given, code = context()
    srv = G6.Server(str(Path(run_dir) / "server.jsonl"), C6.DEV_RANGE)
    try:
        syn = C6.Synthesis(run_dir, srv, condition="fresh", max_cost_usd=float(max_cost_usd))
        syn.extra, syn.given, syn.condition = text, given, "repair"
        (syn.dir / "programs").mkdir(parents=True, exist_ok=True)
        (syn.dir / "programs" / "v1.py").write_text(code)                                                      # the incumbent, byte for byte, is version 1
        syn.versions.append({"version": 1, "parent": None, "hypothesis": "the registered program (incumbent), unchanged", "sha256": hashlib.sha256(code.encode()).hexdigest(), "note": "incumbent", "at_s": 0.0, "turn": 0,
                             "lines": code.count("\n") + 1, "simulator_requests_at_save": 0, "cost_usd_at_save": 0.0, "tests": []})
        L.repair_started(registry, INCUMBENT)
        out = syn.autonomous()
    finally:
        srv.close()
    total = C6.C5.record_cost(ledger, "AG007R standalone repair synthesis", float(out.get("estimated_cost_usd") or 0.0), run_dir, out)
    print(json.dumps({**{k: out.get(k) for k in ("end", "turns", "estimated_cost_usd", "wall_s", "simulator_requests", "final_program", "registrable")},
                      "selection": out["selection"] and {"selected": out["selection"]["selected"], "last_saved": out["selection"]["last_saved"], "table": {v: {k: t[k] for k in ("completed", "of", "by_size", "skills_mean", "program_errors", "invalid_actions")} for v, t in out["selection"]["table"].items()}},
                      "ledger_total_usd": total}, indent=1, default=str))


if __name__ == "__main__":
    cmd, a = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    kw = dict(x.split("=", 1) for x in a if "=" in x)
    a = [x for x in a if "=" not in x]
    if cmd == "context":
        t, g, _ = context()
        print(t[:3000], "\n...\n", t[-1200:], "\n", json.dumps(g))
    elif cmd == "repair" and len(a) == 1 and "registry" in kw:
        repair(a[0], **kw)
    else:
        sys.exit(__doc__)
