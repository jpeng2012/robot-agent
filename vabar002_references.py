#!/usr/bin/env python3
"""VABAR-002: the benchmark's two shipped references on given episode indices. Harness-side only: nothing here, and
nothing it prints, is shown to a coding agent. Runs under VABAR's own interpreter, the benchmark's default clock and
step budget, without the adapter.

  cd ../external/vabar_study/VABAR && uv run python <this file> routine|graph <out.jsonl> <lo> <hi>

  routine   the shipped scripted routine: written from the task's source, with direct simulator access (joint-space
            trajectories, the tool's pose in the hand)
  graph     the shipped privileged reference graph ("gt") with the suite's own planning tools and grasp-station table

Success is the benchmark evaluator's. An exception raised by a reference is recorded as that episode's outcome."""
import json
import sys
import time

TASK = "tool_hanging/wrenches_level1"


def main(kind, out, lo, hi):
    import vabar
    vabar.install()
    from robosimstudio_bench.envs.env import make_env
    from robosimstudio_bench.run.runner import rollout
    from robosimstudio_bench.solutions.base import load_solution
    env, rows = make_env(TASK), []
    for e in range(int(lo), int(hi) + 1):
        t0, row = time.time(), {"reference": kind, "seed": e, "success": False, "steps": None, "error": None}
        try:
            if kind == "routine":
                sol = load_solution("vabar.routines:SolutionRoutine", env)
            else:
                from robosimstudio_policy_agent.graph_solution import SolutionGraph
                sol = SolutionGraph(env, graph="gt", privileged=True)
            r = rollout(env, sol, episode_id=e)
            row.update(success=bool(r.success), steps=int(r.steps))
        except Exception as x:  # noqa: BLE001
            row["error"] = f"{type(x).__name__}: {x}"[:200]
        row["wall_s"] = round(time.time() - t0, 1)
        rows.append(row)
        print(json.dumps(row), file=sys.stderr, flush=True)
    with open(out, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    print(json.dumps({"reference": kind, "completed": sum(r["success"] for r in rows), "of": len(rows), "errors": sum(bool(r["error"]) for r in rows)}))


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] in ("routine", "graph"):
        main(*sys.argv[1:])
    else:
        sys.exit(__doc__)
