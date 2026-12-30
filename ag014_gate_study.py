#!/usr/bin/env python3
"""AG014 development gate: the frozen readiness criteria R1 to R6 (docs/agent_ag014/gate.json) computed from the gate's
records, exact replays of its skill sequences, and a diagnosis of where the context went. Zero API; no model call.

  uv run python ag014_gate_study.py            writes docs/agent_ag014/gate_results.json"""
import ast
import builtins
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
GATE, OUT = ROOT / "traces/ag014/gate", ROOT / "docs/agent_ag014/gate_results.json"
RUNTIME_ENDS = ("context limit", "model stopped: max_tokens", "the model ended its turn without finishing", "conversation deadline")
OBS_MARK = ("'type': 'target_block'", '"type": "target_block"')


def transcript(arm_dir, size, seed):
    return [json.loads(x) for x in (arm_dir / f"transcript_{size}_{seed}.jsonl").read_text().splitlines()]


def cells(tr):
    """(code, result text, is_error) of every run_python call, in order."""
    out, pending = [], []
    for e in tr:
        if e["kind"] == "assistant":
            pending = [str(c["input"].get("code", "")) for c in e["tool_calls"] if c["name"] == "run_python"]
        elif e["kind"] == "tool" and e.get("name") == "run_python" and pending:
            out.append((pending.pop(0), e.get("result", ""), bool(e.get("is_error"))))
    return out


def names(code):
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, MemoryError, RecursionError):
        return None
    defined, used = set(), set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Name):
            (defined if isinstance(n.ctx, ast.Store) else used).add(n.id)
        elif isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            defined.add(n.name)
            defined.update(a.arg for a in n.args.args) if isinstance(n, ast.FunctionDef) else None
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            defined.update((a.asname or a.name).split(".")[0] for a in n.names)
        elif isinstance(n, ast.arg):
            defined.add(n.arg)
    return defined, used


def state_reuse(cs):
    """Names a later cell read that only an earlier, error-free cell had defined."""
    known, reused = set(), set()
    for code, result, err in cs:
        nm = names(code)
        if nm is None:
            continue
        defined, used = nm
        if "NameError" not in result:
            reused |= {u for u in used if u in known and u not in defined and u != "sim" and not hasattr(builtins, u)}
        if not err:
            known |= defined
    return sorted(reused)


def context(row, cs):
    """Where the prompt tokens went: growth per reply and the share that is printed observations."""
    calls = row["model_calls"]
    growth = [b["prompt_tokens"] - a["prompt_tokens"] for a, b in zip(calls, calls[1:]) if b["prompt_tokens"] > 0]
    res = [len(r) for _, r, _ in cs]
    obs = [len(r) for _, r, _ in cs if any(m in r for m in OBS_MARK)]
    return {"prompt_tokens_first": calls[0]["prompt_tokens"] if calls else None, "prompt_tokens_max": row["prompt_tokens_max"], "replies": row["turns"], "tokens_added_per_reply_mean": round(sum(growth) / len(growth)) if growth else None,
            "output_tokens_per_reply_mean": round(sum(c["output_tokens"] for c in calls) / len(calls)) if calls else None, "tool_result_chars": sum(res), "tool_result_chars_with_printed_observation": sum(obs),
            "cells_printing_an_observation": len(obs), "cells": len(cs), "results_at_the_6000_char_cap": sum(1 for x in res if x >= 5990)}


def main():
    import ag012_direct as D
    import ag012_progress as P
    import ag012_replay as R
    g = json.loads((ROOT / "docs/agent_ag014/gate.json").read_text())
    rows = [json.loads(x) for x in (GATE / "rows.jsonl").read_text().splitlines()]
    if not (ROOT / "traces/ag014/replay/states.jsonl").exists():
        D.PILOT_RANGE = "6043-6046"
        R.main(str(GATE), "replay")
    states = {(r["size"], r["seed"]): r for r in map(json.loads, (ROOT / "traces/ag014/replay/states.jsonl").read_text().splitlines())}
    eps, n = [], len(g["cases"])
    for r in rows:
        e = {"size": r["size"], "seed": r["seed"], "executed": r["executed"]}
        if not r["executed"]:
            eps.append({**e, "not_executed_because": r["not_executed_because"]})
            continue
        cs, st = cells(transcript(GATE / "Q0", r["size"], r["seed"])), states.get((r["size"], r["seed"]))
        calls = r["model_calls"]
        valid = {"robot", "shelf", *st["start"]["blocks"]} if st else set()
        naming = sum(1 for a in r["skill_log"] if not (isinstance(a["action"]["objects"], list) and all(isinstance(o, str) and o in valid for o in a["action"]["objects"])))
        e.update(success=r["success"], end=r["end"], replies=r["turns"], well_formed_replies=sum(1 for c in calls if c["tool_calls"] and not c["malformed_tool_calls"]), model_calls=len(calls),
                 skill_requests=r["decisions"], accepted_requests=r["decisions"] - r["invalid_actions"], invalid_requests=r["invalid_actions"], failed_requests=r["failed_skills"], naming_errors=naming,
                 all_requests_refused=bool(r["decisions"] and r["decisions"] == r["invalid_actions"]), cells=r["cells"], cell_errors=r["cell_errors"], reused_names=state_reuse(cs),
                 runtime_end=r["end"] in RUNTIME_ENDS, model_s=r["model_s"], physical_s=r["physical_s"], wall_s=r["wall_s"], output_tokens=sum(c["output_tokens"] for c in calls), thinking_chars=r["thinking_chars"],
                 gpu_mib_max=r["gpu_mib_max"], blocks_in_shelf=r["blocks_in_shelf"], simulator_steps=r["simulator_steps"], context=context(r, cs), reproduced=bool(st and st["reproduced"]))
        if st and st["reproduced"]:
            p = P.episode(st)
            traj, removed_at = [st["start"]["stored"]] + [a["state"]["stored"] for a in st["after"]], None
            init = [k for k, v in st["start"]["blocks"].items() if v[3]]
            for i, a in enumerate(st["after"]):
                if removed_at is None and any(not a["state"]["blocks"][k][3] for k in init):
                    removed_at = i
            gain_after_removal = removed_at is not None and any(b > a for a, b in zip(traj[removed_at + 1:], traj[removed_at + 2:]))
            e.update(picks_completed=p["picks_completed"], picks_held=p["picks_held"], places_completed=p["places_completed"], places_moved_block=p["places_moved_block"], stored_start=traj[0], stored_final=traj[-1],
                     stored_max=max(traj), stored_min=min(traj), unloaded_then_stored=bool(gain_after_removal), progress=bool(traj[-1] > traj[0] or gain_after_removal))
        eps.append(e)
    ex = [e for e in eps if e["executed"]]
    replies, wf = sum(e["model_calls"] for e in ex), sum(e["well_formed_replies"] for e in ex)
    req, nam = sum(e["skill_requests"] for e in ex), sum(e["naming_errors"] for e in ex)
    r1 = wf / replies if replies else 0.0
    crit = {"R1": {"value": f"{wf} of {replies} replies ({100 * r1:.1f}%)", "pass": r1 >= 0.95},
            "R2": {"value": f"naming errors {nam} of {req} requests ({100 * nam / req:.1f}%); episodes with every request refused: {sum(e['all_requests_refused'] for e in ex)}" if req else "no skill request", "pass": bool(req and nam / req <= 0.10 and not any(e["all_requests_refused"] for e in ex))},
            "R3": {"value": f"{sum(1 for e in ex if e['reused_names'])} of {n} episodes", "pass": sum(1 for e in ex if e["reused_names"]) >= 4},
            "R4": {"value": f"{sum(1 for e in ex if e['runtime_end']) + (n - len(ex))} of {n} episodes ended on a runtime limit or were not executed", "pass": sum(1 for e in ex if e["runtime_end"]) + (n - len(ex)) <= 3},
            "R5": {"value": f"{sum(1 for e in ex if e['accepted_requests'] >= 10)} of {n} with 10 or more accepted requests; {sum(1 for e in ex if e.get('picks_held', 0) >= 1 and e.get('places_moved_block', 0) >= 1)} of {n} with a pick that held and a placement that moved a block",
                   "pass": sum(1 for e in ex if e["accepted_requests"] >= 10) >= 6 and sum(1 for e in ex if e.get("picks_held", 0) >= 1 and e.get("places_moved_block", 0) >= 1) >= 4},
            "R6": {"value": f"{sum(1 for e in ex if e.get('progress'))} of {n} episodes", "pass": sum(1 for e in ex if e.get("progress")) >= 2}}
    out = {"gate": "AG014 development gate (Q0, development seeds 6043-6046)", "executed": len(ex), "of": n, "goal_reached": sum(1 for e in ex if e["success"]), "gpu_time_s": round(sum(e["wall_s"] for e in ex)),
           "criteria": crit, "passed": all(c["pass"] for c in crit.values()), "episodes": eps}
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("executed", "goal_reached", "gpu_time_s", "criteria", "passed")}, indent=1), file=sys.__stderr__)


if __name__ == "__main__":
    main()
