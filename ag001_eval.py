#!/usr/bin/env python3
"""AG001 evaluation (evaluation only): the Qwen agent with its existing tools (A), plus a hand-written search helper
(B), plus the Claude coding tool (C), on identical task manifests in the mock tabletop world.

  uv run python ag001_eval.py manifests                      docs/agent_ag001/manifests.json (development and held-out)
  uv run python ag001_eval.py gap                            the built-in planner and the hand-written search on every task, no model
  uv run python ag001_eval.py run <dev|heldout> <A|B|C|Cdry> [model=qwen3:8b] [first=0] [n=all]
  uv run python ag001_eval.py summary                        docs/agent_ag001/summary.json

Arms (same agent loop, same system prompt, same skills; they differ only in the extra tools offered):
  A     plan_rearrangement                                   the existing planner, exposed as a tool
  B     plan_rearrangement + search_rearrangement            a fixed hand-written breadth-first search (ag001_reference_helper.py),
                                                             run through the same sandbox and validation; no Claude
  C     plan_rearrangement + coding_agent                    Claude generates, the pipeline validates, the registry reuses
  Cdry  as C with the generator replaced by a stand-in that returns the hand-written helper. NOT Claude: it exercises
        the integration, sandbox, validation, registry and budgets end to end, and says nothing about generated code.
Success is the loop's independent goal check on the task's gold goals. Tools never act on the robot."""
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from robot_agent import agent_tools as T, coding_agent as C, helper_validation as V, planner  # noqa: E402
from robot_agent.env import MockTabletopEnv  # noqa: E402
from robot_agent.goals import InRegion, TaskSpec  # noqa: E402
from robot_agent.llm import OllamaLLMClient  # noqa: E402
from robot_agent.loop import AgentLoop  # noqa: E402
from robot_agent.world import REGION_HALF  # noqa: E402

DOCS, TRACES = ROOT / "docs" / "agent_ag001", ROOT / "traces" / "ag001"
REFERENCE = (ROOT / "ag001_reference_helper.py").read_text()
MAX_TURNS, MAX_FAILURES = 40, 12
LETTERS = "abcdef"
# (structure, cubes, containers): control tasks have no container; gap tasks start one or two cubes inside closed boxes
DEV = [("swap", 3, 0), ("cycle", 3, 0), ("chain", 4, 0), ("two_swaps", 4, 0), ("swap", 3, 1), ("cycle", 3, 1), ("chain", 4, 1), ("two_swaps", 4, 1)]
HELD = [("swap", 4, 0), ("cycle", 4, 0), ("chain", 5, 0), ("two_swaps", 5, 0),
        ("swap", 3, 1), ("swap", 4, 1), ("cycle", 3, 1), ("cycle", 4, 1), ("chain", 4, 1), ("chain", 5, 1), ("two_swaps", 4, 1), ("two_swaps", 5, 1),
        ("cycle", 4, 2), ("two_swaps", 5, 2), ("cycle", 5, 1), ("chain", 6, 2)]


def make(seed: int, kind: str, n: int, boxes: int) -> TaskSpec:
    """n cubes, each starting on its own region (or inside a closed box), with destinations by `kind`: cycle (k -> k+1),
    swap ((0 1), the rest stay), two_swaps ((0 1)(2 3)), chain (k -> k+1, the last to a free region)."""
    r = random.Random(f"ag001-{seed}-{kind}-{n}-{boxes}")
    pts = [(round(-0.36 + 0.18 * i, 2), round(-0.30 + 0.20 * j, 2)) for i in range(5) for j in range(4)]
    r.shuffle(pts)
    regs, cubes = [f"region_{k + 1}" for k in range(n)], [f"cube_{LETTERS[k]}" for k in range(n)]
    layout = {regs[k]: ("target_region",) + pts[k] for k in range(n)}
    dest = {"cycle": {k: (k + 1) % n for k in range(n)}, "swap": {0: 1, 1: 0}, "two_swaps": {0: 1, 1: 0, 2: 3, 3: 2}, "chain": {k: k + 1 for k in range(n - 1)}}[kind]
    if kind == "chain":
        layout["region_free"] = ("target_region",) + pts[n]
        regs = regs + ["region_free"]
        dest[n - 1] = n
    for k in range(n):
        layout[cubes[k]] = ("cube",) + pts[k]
    cont = {}
    for b in range(boxes):                                               # the last cubes with a goal start inside closed boxes, off their regions
        k = sorted(dest)[-1 - b]
        box = f"box_{b + 1}"
        layout[box] = ("container",) + pts[n + 1 + b]
        layout[cubes[k]] = ("cube",) + pts[n + 1 + b]
        cont[box] = {"open": False, "contents": [cubes[k]]}
    goals = [(cubes[k], regs[d]) for k, d in sorted(dest.items())]
    text = "Rearrange the cubes: " + "; ".join(f"put {o} in {g}" for o, g in goals) + "."
    return TaskSpec(name=f"{kind}{n}_b{boxes}_{seed}", instruction=text, layout=layout, containers=cont,
                    goal=[InRegion(obj=o, region=g, half_x=REGION_HALF, half_y=REGION_HALF) for o, g in goals])


def manifests() -> dict:
    return {"development": [make(900 + i, *spec).model_dump(mode="json") for i, spec in enumerate(DEV)],
            "heldout": [make(950 + i, *spec).model_dump(mode="json") for i, spec in enumerate(HELD)]}


def load(split):
    return [TaskSpec.model_validate(t) for t in json.loads((DOCS / "manifests.json").read_text())["development" if split == "dev" else "heldout"]]


def goals_of(task):
    return [{"object_id": g.obj, "region": g.region} for g in task.goal]


# ------------------------------------------------------------------ arm B's fixed tool
def search_tool() -> T.AgentTool:
    def handler(args, ctx):
        gl = T.parse_goals(args.get("goals"))
        goals = [{"object_id": g.obj, "region": g.region} for g in gl]
        try:
            rep = V.validate(REFERENCE, ctx.task, goals, ctx.state, run_unit=False)
        except V.helper_sandbox.SandboxUnavailable as e:
            return {"status": "unavailable", "error": {"code": "SANDBOX_UNAVAILABLE", "detail": str(e)[:200]}}
        if rep["approved"]:
            return {"status": "ok", "output": {"plan": rep["candidate_plan"], "tool_calls": T.resolve_calls(rep["candidate_plan"], ctx.task, gl, ctx.state),
                                               "note": "a proposal: make the tool_calls in order and check each result"}}
        return {"status": "failed", "error": {"code": "NO_PLAN", "detail": str(rep["feedback"])[:300]}}
    return T.AgentTool(name="search_rearrangement",
                       description=("A stronger planner (exhaustive search, handles cubes inside closed containers). Returns a plan of open / pick / "
                                    "place operations to carry out from the current world state, or a failure. Use it when plan_rearrangement fails."),
                       input_schema={"type": "object", "additionalProperties": False, "required": ["goals"], "properties": {"goals": T.GOALS_SCHEMA}}, handler=handler)


class Standin:
    """Cdry only: returns the hand-written helper as if generated. Zero tokens, zero cost."""

    def prompt_chars(self, request, history):
        return 0

    def __call__(self, request, history):
        return {"code": REFERENCE, "tool_name": "plan", "purpose": "stand-in (hand-written reference helper)", "limitations": "", "model": "stand-in", "usage": {}, "request_id": None, "stop_reason": "end_turn"}


def tools_for(arm, out_dir):
    base = [T.plan_rearrangement_tool()]
    if arm == "A":
        return base, None
    if arm == "B":
        return base + [search_tool()], None
    cfg = C.CodingConfig(registry_dir=str(out_dir / "registry"), ledger_path=str(TRACES / "ledger.json" if arm == "C" else out_dir / "ledger.json"))
    agent = C.CodingAgent(cfg, generate=Standin() if arm == "Cdry" else None)
    return base + [agent.tool()], agent


# ------------------------------------------------------------------ runs
def gap():
    rows = []
    for split in ("dev", "heldout"):
        for t in load(split):
            s = MockTabletopEnv().reset(t, 0)
            p = planner.plan(t.goal, s)
            t0 = time.perf_counter()
            rep = V.validate(REFERENCE, t, goals_of(t), s, run_unit=False)
            rows.append({"split": split, "task": t.name, "cubes": sum(k == "cube" for k, _, _ in t.layout.values()), "containers": len(t.containers),
                         "builtin_planner": "ok" if isinstance(p, planner.Plan) else f"{p.code}", "builtin_physical_actions": p.physical_actions if isinstance(p, planner.Plan) else None,
                         "search_helper": "ok" if rep["approved"] else "failed", "search_physical_actions": (rep["current"] or {}).get("physical_actions"), "search_ms": round((time.perf_counter() - t0) * 1000, 1)})
    DOCS.mkdir(parents=True, exist_ok=True)
    (DOCS / "gap.json").write_text(json.dumps(rows, indent=1) + "\n")
    for r in rows:
        print(r)


def run(split, arm, model="qwen3:8b", first=0, n=None):
    out_dir = TRACES / f"{split}_{arm}"
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = load(split)[int(first):None if n is None else int(first) + int(n)]
    res_file = out_dir / "results.jsonl"
    done = {json.loads(x)["task"] for x in res_file.read_text().splitlines()} if res_file.exists() else set()
    extra, agent = tools_for(arm, out_dir)                               # one registry per arm run: reuse across its tasks
    for t in tasks:
        if t.name in done:
            continue
        loop = AgentLoop(MockTabletopEnv(), OllamaLLMClient(model=model), trace_dir=out_dir / "episodes", max_turns=MAX_TURNS, max_failures=MAX_FAILURES, extra_tools=extra)
        n0 = len(agent.calls) if agent else 0
        r = loop.run(t, 0)
        ev = loop.tracer.events
        tool_ev = [e for e in ev if e["event"] == "agent_tool"]
        steps = T.trajectory_steps(ev)
        (out_dir / "episodes" / f"{loop.tracer.episode_id}.steps.json").write_text(json.dumps(steps) + "\n")
        row = {"task": t.name, "split": split, "arm": arm, "model": model, "cubes": sum(k == "cube" for k, _, _ in t.layout.values()), "containers": len(t.containers), "success": r.success, "reason": r.reason,
               "llm_turns": r.llm_turns, "tool_calls": r.tool_calls, "skills_executed": r.skills_executed, "failures": r.failures, "llm_latency_s": r.llm_latency_s, "wall_time_s": r.wall_time_s,
               "tools_used": [e["name"] for e in tool_ev], "tool_statuses": [f"{e['name']}:{e['result']['status']}" for e in tool_ev],
               "planner_failed": any(e["name"] == "plan_rearrangement" and e["result"]["status"] == "failed" for e in tool_ev),
               "plan_source": next((e["name"] for e in reversed(tool_ev) if e["result"]["status"] == "ok"), None),
               "tool_latency_ms": round(sum(e["result"]["latency_ms"] for e in tool_ev), 1), "api_cost_usd": round(sum(e["result"].get("cost_usd") or 0.0 for e in tool_ev), 6),
               "coding_calls": agent.calls[n0:] if agent else [], "observe_calls": sum(e["event"] == "tool_call" and e["name"] == "observe" for e in ev),
               "trace": str(loop.tracer.path.relative_to(ROOT)), "steps": len(steps)}
        with open(res_file, "a") as f:
            f.write(json.dumps(row, default=str) + "\n")
        print(t.name, arm, r.success, r.reason, "turns", r.llm_turns, "skills", r.skills_executed, row["tool_statuses"], f"{r.wall_time_s:.0f}s", flush=True)


def summary():
    out = {"feature": "AG001", "arms": {}, "per_task": {}}
    for d in sorted(TRACES.glob("*_*/results.jsonl")):
        rows = [json.loads(x) for x in d.read_text().splitlines()]
        split, arm = d.parent.name.split("_", 1)
        for fam, sel in (("control", lambda r: r["containers"] == 0), ("gap", lambda r: r["containers"] > 0), ("all", lambda r: True)):
            R = [r for r in rows if sel(r)]
            if R:
                cc = [c for r in R for c in r["coding_calls"]]
                out["arms"].setdefault(split, {}).setdefault(arm, {})[fam] = {
                    "tasks": len(R), "success": sum(r["success"] for r in R), "reasons": {k: sum(r["reason"] == k for r in R) for k in sorted({r["reason"] for r in R})},
                    "llm_turns_mean": sum(r["llm_turns"] for r in R) / len(R), "skills_mean": sum(r["skills_executed"] for r in R) / len(R), "wall_s_mean": sum(r["wall_time_s"] for r in R) / len(R),
                    "llm_latency_s_mean": sum(r["llm_latency_s"] for r in R) / len(R), "tool_latency_ms_mean": sum(r["tool_latency_ms"] for r in R) / len(R), "api_cost_usd": sum(r["api_cost_usd"] for r in R),
                    "episodes_calling": {name: sum(name in r["tools_used"] for r in R) for name in ("plan_rearrangement", "search_rearrangement", "coding_agent")},
                    "coding_calls": len(cc), "coding_validated": sum(c["status"] == "validated" for c in cc), "coding_reused": sum(c["reused"] for c in cc), "generations": sum(len(c["generations"]) for c in cc),
                    "generations_rejected": sum(not g["approved"] for c in cc for g in c["generations"]), "observe_calls_mean": sum(r["observe_calls"] for r in R) / len(R)}
        for r in rows:
            out["per_task"].setdefault(split, {}).setdefault(r["task"], {})[arm] = {"success": r["success"], "reason": r["reason"], "plan_source": r["plan_source"], "skills": r["skills_executed"], "turns": r["llm_turns"], "tools": r["tool_statuses"]}
    DOCS.mkdir(parents=True, exist_ok=True)
    (DOCS / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["arms"], indent=1))


if __name__ == "__main__":
    cmd, a = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    kw = dict(x.split("=", 1) for x in a if "=" in x)
    a = [x for x in a if "=" not in x]
    if cmd == "manifests":
        DOCS.mkdir(parents=True, exist_ok=True)
        if (DOCS / "manifests.json").exists():
            sys.exit("manifests.json exists")
        (DOCS / "manifests.json").write_text(json.dumps(manifests(), indent=1) + "\n")
    elif cmd == "gap":
        gap()
    elif cmd == "run":
        run(a[0], a[1], **kw)
    elif cmd == "summary":
        summary()
    else:
        sys.exit(__doc__)
