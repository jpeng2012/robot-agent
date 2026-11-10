#!/usr/bin/env python3
"""F033: verified-plan execution of a hand-written CLEAR plan through the real Robosuite backend (no LLM; uncommitted).

  python f033_eval.py contracts               validate the Robosuite action contracts against the code (no simulation)
  python f033_eval.py run traces/f033_v1      exactly one scripted episode (simulation)

Task: F015 CLEAR (tests/test_robosuite_multi.TASK): blue rests in target, red outside; goals red->target,
blue->parking; two_cube scene, seed 0. Plan (hand-written, 4 physical actions): pick blue, place blue in parking, pick
red, place red in target, finish. The plan is checked by plan_check from the actual delivered Robosuite state with
bounds = backend_info["reach"] and clearance = backend_info["place_clearance"] + PLACE_TOL, then executed by the
closed-loop PlanFollower with PHYSICAL_TOLERANCES and max_replans=0: any unexpected failure or state divergence stops
the episode (recorded, no recovery). Unchanged: worker, RobosuiteEnv, AgentLoop, skills, planner, executor.
"""
import json
import os
import re
import sys
import time
from pathlib import Path

import f011c_eval as h
from robot_agent import plan_check as pc
from robot_agent.executor import MOCK_TOLERANCES, PHYSICAL_TOLERANCES
from robot_agent.loop import AgentLoop
from robot_agent.skills import PLACE_TOL
from robot_agent.world import REGION_HALF, WorldState

sys.path.insert(0, str(h.ROOT / "tests"))
from test_robosuite_multi import TASK  # noqa: E402  (committed F015 CLEAR task)

ROOT = h.ROOT
sha = h.sha
WORKER = ROOT / "src" / "robot_agent" / "robosuite_worker.py"
PK = lambda o: {"op": "pick", "object_id": o}  # noqa: E731
PR = lambda o, r: {"op": "place", "object_id": o, "destination": {"region": r}}  # noqa: E731
PLAN = [PK("cube_blue"), PR("cube_blue", "parking"), PK("cube_red"), PR("cube_red", "target"), {"op": "finish"}]
MIN_PHYSICAL = 4
SRC = ["src/robot_agent/plan_check.py", "src/robot_agent/executor.py", "src/robot_agent/robosuite_env.py",
       "src/robot_agent/robosuite_worker.py", "src/robot_agent/loop.py", "src/robot_agent/skills.py",
       "src/robot_agent/world.py", "tests/test_robosuite_multi.py"]


def worker_constants() -> dict:
    """The worker cannot be imported here (robosuite interpreter only); read its module constants from source."""
    src = WORKER.read_text()
    get = lambda name: re.search(rf"^{name} = (.+?)(\s+#.*)?$", src, re.M).group(1)  # noqa: E731
    return {"REACH": tuple(float(v) for v in re.findall(r"-?\d+\.\d+", get("REACH"))),
            "PLACE_CLEARANCE": float(get("PLACE_CLEARANCE")), "PLACE_TOL": float(get("PLACE_TOL")),
            "REGION_HALF": float(get("REGION_HALF")), "REST_Z_TOL": float(get("REST_Z_TOL"))}


def contracts(reach, place_clearance) -> str:
    """Robosuite two_cube action contracts (not used in this episode: no LLM). Numbers come from the backend."""
    x0, x1, y0, y1 = reach
    c = place_clearance + PLACE_TOL
    return f"""\
Action contracts (rules this robot enforces):

pick(object_id):
  requires: the gripper is empty; the object is a cube; the cube's position is within reach
    (x in [{x0}, {x1}], y in [{y0}, {y1}])
  effects: the cube is held (lifted) and the gripper is occupied; the cube no longer occupies its previous
    position or region

place(object_id, destination):
  requires: the cube is the one currently held; the destination is within reach (x in [{x0}, {x1}], y in [{y0}, {y1}]);
    if the destination lies in a target region, no other cube is in that region; the destination is at least {c:.2f} m
    (centre to centre) from every other cube (finger clearance {place_clearance:.2f} m plus {PLACE_TOL:.2f} m landing tolerance)
  effects: the cube rests within {PLACE_TOL:.2f} m of the destination and the gripper is empty; if it rests in a target
    region, it is in that region

Resources:
  - gripper: holds at most one cube
  - target region: contains at most one cube; a cube is in a region when its centre is within {REGION_HALF} m of the
    region centre in both x and y
  - there are no containers"""


def validate_contracts() -> dict:
    """Each clause against the code: worker constants, client validation and the plan checker (no simulation)."""
    w = worker_constants()
    from robot_agent.env import MockTabletopEnv
    t = TASK
    s0 = MockTabletopEnv().reset(t, seed=0)
    kw = {"bounds": w["REACH"], "clearance": w["PLACE_CLEARANCE"] + PLACE_TOL}

    def first(plan):
        r = pc.check_plan(pc.parse_plan(json.dumps({"plan": plan}))[0], t, s0, **kw)
        return r["failure"] and (r["failure"]["failed_step"], r["failure"]["code"])
    PX = lambda o, x, y: {"op": "place", "object_id": o, "destination": {"x": x, "y": y}}  # noqa: E731
    v = {
        "reach equals worker REACH": w["REACH"] == (-0.15, 0.15, -0.12, 0.36),
        "finger clearance equals worker PLACE_CLEARANCE": w["PLACE_CLEARANCE"] == 0.09,
        "landing tolerance equals worker PLACE_TOL and skills.PLACE_TOL": w["PLACE_TOL"] == PLACE_TOL == 0.02,
        "region half-size equals worker and world": w["REGION_HALF"] == REGION_HALF,
        "pick requires empty gripper": first([PK("cube_blue"), PK("cube_red")]) == (1, "ALREADY_HOLDING"),
        "place requires holding": first([PR("cube_blue", "parking")]) == (0, "NOT_HOLDING"),
        "place requires reach": first([PK("cube_blue"), PX("cube_blue", 0.16, 0.0)]) == (1, "OUT_OF_WORKSPACE"),
        "place requires free region": first([PK("cube_red"), PR("cube_red", "target")]) == (1, "DESTINATION_OCCUPIED"),
        "place requires clearance": first([PK("cube_blue"), PX("cube_blue", -0.05, -0.05)]) == (1, "DESTINATION_OCCUPIED"),
        "no containers in the scene": not any(k == "container" for k, _, _ in t.layout.values()),
        "contract numbers rendered from the backend values": "0.11 m" in contracts(w["REACH"], w["PLACE_CLEARANCE"]),
    }
    assert all(v.values()), {k: x for k, x in v.items() if not x}
    return v


def cube_diffs(pred: dict, actual: dict) -> dict:
    out = {}
    for k, o in actual["objects"].items():
        if o["kind"] != "cube":
            continue
        p, a = pred["objects"][k]["pose"], o["pose"]
        out[k] = {"dxy": round(((a["x"] - p["x"]) ** 2 + (a["y"] - p["y"]) ** 2) ** 0.5, 5), "dz": round(a["z"] - p["z"], 5),
                  "held": actual["gripper"]["holding"] == k}
    return out


def run(out: Path):
    from robot_agent.robosuite_env import RobosuiteEnv
    d = out / "episode"
    if (out / "results.json").exists():
        sys.exit("results.json exists (exactly one episode)")
    out.mkdir(parents=True, exist_ok=False)
    cv = validate_contracts()
    hashes = {p: sha((ROOT / p).read_bytes()) for p in SRC}
    rec = {"checks": [], "unexpected": []}
    t0 = time.time()
    with RobosuiteEnv(scene="two_cube") as env:
        s_reset = env.reset(TASK, seed=0)
        info = env.backend_info
        assert tuple(info["reach"]) == worker_constants()["REACH"] and info["place_clearance"] == 0.09
        bounds, clearance = tuple(info["reach"]), info["place_clearance"] + PLACE_TOL
        manifest = {"task": TASK.model_dump(mode="json"), "seed": 0, "plan": PLAN, "min_physical": MIN_PHYSICAL,
                    "bounds": bounds, "clearance": clearance, "tolerances": PHYSICAL_TOLERANCES.__dict__,
                    "max_replans": 0, "contracts": contracts(bounds, info["place_clearance"]), "contract_validation": cv,
                    "backend_info": info, "source_sha256": hashes, "script_sha256": sha(Path(__file__).read_bytes())}
        (out / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str))

        def source(state, reason):
            c = pc.check_plan(pc.parse_plan(json.dumps({"plan": PLAN}))[0], TASK, state, bounds=bounds, clearance=clearance)
            rec["checks"].append({"reason": reason, "state": state.model_dump(mode="json"), "check": c})
            return {"ops": PLAN, "check": c} if c["valid"] else None

        follower = pc.PlanFollower(source=source, max_replans=0, tolerances=PHYSICAL_TOLERANCES)
        loop = AgentLoop(env, follower, trace_dir=d, **h.BUDGETS)
        r = loop.run(TASK, seed=0)
        final = env.observe().model_dump(mode="json")
    wall = time.time() - t0
    ev = loop.tracer.events
    calls = {e["call_id"]: e for e in ev if e["event"] == "tool_call"}
    outcomes = {e["call_id"]: e for e in ev if e["event"] == "env_outcome"}
    verifies = {e["call_id"]: e for e in ev if e["event"] == "verify"}
    pred = rec["checks"][0]["check"]["predicted_states"] if rec["checks"] else []
    steps = []
    for e in ev:
        if e["event"] != "tool_result" or e["call_id"] not in follower.issued:
            continue
        k, c = follower.issued[e["call_id"]], calls[e["call_id"]]
        o = outcomes.get(e["call_id"])
        row = {"step": k, "call": c["name"], "args": c["args"], "ok": e["ok"], "error": e["error"],
               "skill_outcome": o and {"ok": o["outcome"]["ok"], "failure": o["outcome"]["failure"],
                                       **{x: o["outcome"]["info"].get(x) for x in ("termination", "control_steps", "grasped",
                                          "transit_converged", "uninvolved_displacement", "in_region")}},
               "verify_ok": verifies[e["call_id"]]["ok"] if e["call_id"] in verifies else None,
               "actual": e["world_state"]}
        if k < len(pred) and pred[k] is not None:
            a = WorldState.model_validate(e["world_state"])
            row |= {"predicted": pred[k], "diffs": cube_diffs(pred[k], e["world_state"]),
                    "mismatch_physical": pc.mismatch(pred[k], a, PHYSICAL_TOLERANCES),
                    "mismatch_mock": pc.mismatch(pred[k], a, MOCK_TOLERANCES)}
        if c["name"] == "place" and not e["ok"] and e["world_state"]["gripper"]["holding"] is not None:
            row["inconsistent_grasp_state_risk"] = True  # worker clears its grasp context after a place motion
        steps.append(row)
    phys = [s for s in steps if s["call"] in ("pick", "place")]
    summary = {"success": r.success, "termination": r.reason, "physical_actions": len(phys), "min_physical": MIN_PHYSICAL,
               "rejected_physical": [s for s in phys if not s["ok"]], "replanning_triggers": [x for x in follower.log if x["event"] == "unexpected"],
               "follower_stopped": follower.stopped, "goal_check": [e for e in ev if e["event"] == "goal_check"],
               "spurious_divergence_physical": [s["step"] for s in steps if s.get("mismatch_physical")],
               "would_diverge_under_mock_tolerances": [(s["step"], s["mismatch_mock"]) for s in steps if s.get("mismatch_mock")],
               "max_dxy": max((v["dxy"] for s in steps for v in s.get("diffs", {}).values() if not v["held"]), default=None),
               "max_abs_dz_resting": max((abs(v["dz"]) for s in steps for v in s.get("diffs", {}).values() if not v["held"]), default=None),
               "initial_state_equals_reset": rec["checks"][0]["state"] == s_reset.model_dump(mode="json") if rec["checks"] else None,
               "inconsistent_grasp_state": any(s.get("inconsistent_grasp_state_risk") for s in steps),
               "wall_s": round(wall, 2), "loop_wall_s": r.wall_time_s, "trace": str(r.trace_path)}
    (out / "results.json").write_text(json.dumps({"summary": summary, "steps": steps, "plan_checks": rec["checks"],
                                                  "final_state": final}, indent=1, default=str))
    for s in steps:
        print(s["step"], s["call"], json.dumps(s["args"]), "ok" if s["ok"] else s["error"],
              json.dumps(s.get("diffs")), "phys:", s.get("mismatch_physical"), "mock:", s.get("mismatch_mock"),
              json.dumps(s["skill_outcome"] and {k: s["skill_outcome"][k] for k in ("termination", "control_steps", "uninvolved_displacement")}))
    print(json.dumps({k: v for k, v in summary.items() if k not in ("goal_check",)}, default=str))
    print("goal_check:", json.dumps([{k: g[k] for k in ("passed", "unmet")} for g in summary["goal_check"]]))


def main():
    if sys.argv[1] == "contracts":
        print(json.dumps(validate_contracts(), indent=1))
        w = worker_constants()
        print(contracts(w["REACH"], w["PLACE_CLEARANCE"]))
    elif sys.argv[1] == "run":
        assert os.environ.get("ROBOT_AGENT_ROBOSUITE_PYTHON"), "set ROBOT_AGENT_ROBOSUITE_PYTHON"
        run(ROOT / "traces" / Path(sys.argv[2]).name)
    else:
        sys.exit("contracts | run <out>")


if __name__ == "__main__":
    main()
