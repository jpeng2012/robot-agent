#!/usr/bin/env python3
"""F033 phase 3: Robosuite SWAP (F016/F017 SWAP0), scripted preflight then one Swift episode (evaluation only; uncommitted).

  python f033_swap.py preflight traces/f033_swap_preflight_v1           one scripted episode (no model)
  F033_ALLOW=1 python f033_swap.py swift traces/f033_swap_swift_v1     one Swift episode (only if the preflight passed)

Task: tests/test_robosuite_multi.SWAP (= F017 SWAP0): red rests in parking (-0.08, 0.20), blue in target
(0.07, 0.20); goals red->target, blue->parking; two_cube scene, seed 0. Unchanged geometry, reach and thresholds.
Hand-written solution = the validated F018 A2s0 sequence (planner staging point (-0.10, 0.08)): never shown to Swift.
The Swift episode runs f033_swift.main unchanged with its module TASK (and the f033_eval minimum) set to SWAP in this
process only; the wrapper's own manifest records that substitution.
"""
import json
import math
import os
import sys
import time
from pathlib import Path

import f011c_eval as h
import f033_eval as f33
from robot_agent import plan_check as pc
from robot_agent.executor import MOCK_TOLERANCES, PHYSICAL_TOLERANCES
from robot_agent.loop import AgentLoop
from robot_agent.skills import PLACE_TOL
from robot_agent.world import REGION_HALF, WorldState
from test_robosuite_multi import SWAP  # noqa: E402  (f033_eval put tests/ on sys.path)

ROOT = h.ROOT
sha = h.sha
STAGE = (-0.10, 0.08)  # F018 A2s0 planner staging point (traces/f018_replay_v1, A2s0)
PK = f33.PK
PR = f33.PR
SOLUTION = [PK("cube_red"), {"op": "place", "object_id": "cube_red", "destination": {"x": STAGE[0], "y": STAGE[1]}},
            PK("cube_blue"), PR("cube_blue", "parking"), PK("cube_red"), PR("cube_red", "target"), {"op": "finish"}]
MIN_PHYSICAL = 6


def regions(task):
    return {k: (x, y) for k, (kind, x, y) in task.layout.items() if kind == "target_region"}


def place_clearances(steps):
    """For each place: distance from the commanded point to every other cube in the state the place started from."""
    out, prev = [], None
    for s in steps:
        if s["call"] == "place" and prev is not None:
            held = prev["gripper"]["holding"]
            x, y = s["args"]["x"], s["args"]["y"]
            d = {k: round(math.hypot(o["pose"]["x"] - x, o["pose"]["y"] - y), 4) for k, o in prev["objects"].items()
                 if o["kind"] == "cube" and k != held}
            land = s["actual"]["objects"][held]["pose"]
            out.append({"step": s["step"], "cube": held, "point": [x, y], "distance_to_other_cubes": d,
                        "landing_error": round(math.hypot(land["x"] - x, land["y"] - y), 4), "landing_z": round(land["z"], 5),
                        "staging": not any(abs(x - rx) < REGION_HALF and abs(y - ry) < REGION_HALF for rx, ry in regions(SWAP).values())})
        prev = s["actual"]
    return out


def preflight(out: Path):
    from robot_agent.robosuite_env import RobosuiteEnv
    if out.exists():
        sys.exit(f"{out} exists (exactly one preflight)")
    out.mkdir(parents=True)
    hashes = {p: sha((ROOT / p).read_bytes()) for p in f33.SRC}
    rec = []
    t0 = time.time()
    with RobosuiteEnv(scene="two_cube") as env:
        s_reset = env.reset(SWAP, seed=0)
        info = env.backend_info
        bounds, clearance = tuple(info["reach"]), info["place_clearance"] + PLACE_TOL
        pre = pc.check_plan(pc.parse_plan(json.dumps({"plan": SOLUTION}))[0], SWAP, s_reset, bounds=bounds, clearance=clearance)
        (out / "manifest.json").write_text(json.dumps({
            "task": SWAP.model_dump(mode="json"), "seed": 0, "solution": SOLUTION, "solution_source": "F018 A2s0 planner sequence",
            "bounds": bounds, "clearance": clearance, "tolerances": PHYSICAL_TOLERANCES.__dict__, "max_replans": 0,
            "backend_info": info, "precheck_from_reset": {"valid": pre["valid"], "failure": pre["failure"]},
            "source_sha256": hashes, "script_sha256": sha(Path(__file__).read_bytes())}, indent=1, default=str))
        if not pre["valid"]:
            print("PREFLIGHT FAILED at the checker:", json.dumps(pre["failure"], default=str))
            return

        def source(state, reason):
            c = pc.check_plan(pc.parse_plan(json.dumps({"plan": SOLUTION}))[0], SWAP, state, bounds=bounds, clearance=clearance)
            rec.append({"reason": reason, "state": state.model_dump(mode="json"), "check": c})
            return {"ops": SOLUTION, "check": c} if c["valid"] else None

        follower = pc.PlanFollower(source=source, max_replans=0, tolerances=PHYSICAL_TOLERANCES)
        loop = AgentLoop(env, follower, trace_dir=out / "episode", **h.BUDGETS)
        r = loop.run(SWAP, seed=0)
        final = env.observe().model_dump(mode="json")
    ev = loop.tracer.events
    calls = {e["call_id"]: e for e in ev if e["event"] == "tool_call"}
    outcomes = {e["call_id"]: e for e in ev if e["event"] == "env_outcome"}
    pred = rec[0]["check"]["predicted_states"]
    steps = []
    for e in ev:
        if e["event"] != "tool_result" or e["call_id"] not in follower.issued:
            continue
        k, c, o = follower.issued[e["call_id"]], calls[e["call_id"]], outcomes.get(e["call_id"])
        row = {"step": k, "call": c["name"], "args": c["args"], "ok": e["ok"], "error": e["error"], "actual": e["world_state"],
               "skill_outcome": o and {"ok": o["outcome"]["ok"], **{x: o["outcome"]["info"].get(x) for x in
                                       ("termination", "control_steps", "uninvolved_displacement")}}}
        if pred[k] is not None:
            a = WorldState.model_validate(e["world_state"])
            row |= {"diffs": f33.cube_diffs(pred[k], e["world_state"]),
                    "mismatch_physical": pc.mismatch(pred[k], a, PHYSICAL_TOLERANCES), "mismatch_mock": pc.mismatch(pred[k], a, MOCK_TOLERANCES)}
        steps.append(row)
    first_state = {"step": None, "call": "observe", "actual": rec[0]["state"]}
    pcl = place_clearances([first_state, *steps])
    phys = [s for s in steps if s["call"] in ("pick", "place")]
    summary = {"success": r.success, "termination": r.reason, "physical_actions": len(phys), "min_physical": MIN_PHYSICAL,
               "rejected_physical": [s for s in phys if not s["ok"]], "replanning_triggers": [x for x in follower.log if x["event"] == "unexpected"],
               "follower_stopped": follower.stopped, "goal_check": [{"passed": g["passed"], "unmet": g["unmet"]} for g in ev if g["event"] == "goal_check"],
               "place_clearances": pcl, "min_place_clearance": min(min(p["distance_to_other_cubes"].values()) for p in pcl),
               "worker_clearance": info["place_clearance"], "checker_clearance": clearance,
               "divergence_physical": [s["step"] for s in steps if s.get("mismatch_physical")],
               "divergence_mock": [(s["step"], s["mismatch_mock"]) for s in steps if s.get("mismatch_mock")],
               "initial_state_equals_reset": rec[0]["state"] == s_reset.model_dump(mode="json"),
               "wall_s": round(time.time() - t0, 2), "loop_wall_s": r.wall_time_s}
    summary["preflight_passed"] = (summary["success"] and summary["physical_actions"] == MIN_PHYSICAL and not summary["rejected_physical"]
                                   and not summary["replanning_triggers"] and not summary["divergence_physical"]
                                   and summary["min_place_clearance"] >= info["place_clearance"]
                                   and all(p["landing_error"] <= PLACE_TOL for p in pcl))
    (out / "results.json").write_text(json.dumps({"summary": summary, "steps": steps, "plan_checks": rec, "final_state": final},
                                                 indent=1, default=str))
    for s in steps:
        print(s["step"], s["call"], json.dumps(s["args"]), "ok" if s["ok"] else s["error"], json.dumps(s.get("diffs")),
              "phys:", s.get("mismatch_physical"), json.dumps(s["skill_outcome"] and {k: s["skill_outcome"][k] for k in ("termination", "control_steps")}))
    print(json.dumps(summary, default=str))


def swift(out: Path):
    pre = json.loads((ROOT / "traces" / "f033_swap_preflight_v1" / "results.json").read_text())["summary"]
    assert pre["preflight_passed"], "preflight did not pass"
    import f033_swift as s
    s.TASK = SWAP  # module global read by planning_message / RobosuiteSource / main (this process only)
    f33.MIN_PHYSICAL = MIN_PHYSICAL
    side = out.parent / (out.name + "_wrapper.json")
    side.write_text(json.dumps({"wrapper": "f033_swap.py", "wrapper_sha256": sha(Path(__file__).read_bytes()),
                                "f033_swift_sha256": sha((ROOT / "f033_swift.py").read_bytes()),
                                "substitutions": {"f033_swift.TASK": SWAP.model_dump(mode="json"), "f033_eval.MIN_PHYSICAL": MIN_PHYSICAL},
                                "preflight_results_sha256": sha((ROOT / "traces" / "f033_swap_preflight_v1" / "results.json").read_bytes())},
                               indent=1))
    sys.argv = ["f033_swift.py", "run", str(out)]
    s.main()


if __name__ == "__main__":
    mode, out = sys.argv[1], ROOT / "traces" / Path(sys.argv[2]).name
    assert os.environ.get("ROBOT_AGENT_ROBOSUITE_PYTHON"), "set ROBOT_AGENT_ROBOSUITE_PYTHON"
    {"preflight": preflight, "swift": swift}[mode](out)
