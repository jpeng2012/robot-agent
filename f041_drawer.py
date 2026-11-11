#!/usr/bin/env python3
"""F041 Phase 1: scripted OpenDrawer skill validation harness (evaluation-only, uncommitted; no model calls).

  uv run python f041_drawer.py selftest                      offline contract checks (no simulator)
  uv run python f041_drawer.py e0 <out> <seed> [<seed> ...]  E0: geometry / configuration / reach / threshold (no motion)
  uv run python f041_drawer.py e1 <out> <seed>               E1: one scripted opening
  uv run python f041_drawer.py e2 <out> <seed> x5            E2: registered seeds, no parameter changes between trials

Needs F038_ROBOCASA_PYTHON (the robocasa conda env python). F041_WORKER=v2 selects f041_drawer_worker_v2.py (Phase 3);
the default is the v1 worker. The skill runs through the production contract: the agent-
visible WorldState from the worker, skills.validate_call("open", ...) (precondition), env.execute, a refreshed observe and
skills.verify (postcondition). Task success is judged separately from privileged simulator state (RoboCasa
_check_success and the worker's final checks), never from controller completion.
"""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from robot_agent.goals import TaskSpec
from robot_agent.robosuite_env import RobosuiteEnv
from robot_agent.skills import OpenArgs, validate_call, verify
from robot_agent.world import Failure, FailureCode, SkillOutcome, WorldState

ROOT = Path(__file__).resolve().parent
WORKER = ROOT / {"v2": "f041_drawer_worker_v2.py", "v3": "f041_drawer_worker_v3.py", "diag": "f041_drawer_diag_worker.py"}.get(os.environ.get("F041_WORKER", ""), "f041_drawer_worker.py")
# v1 default; F041_WORKER=diag (Phase 4) runs the logging-only wrapper around the base chosen by F041_DIAG_BASE=v1|v2
PY_VAR = "F038_ROBOCASA_PYTHON"
SCENE = "f041_open_drawer"
TASK = TaskSpec(name="f041_open_drawer", instruction="Open the drawer.", layout={"drawer": ("container", 0.0, 0.0)},
                goal=[], containers={"drawer": {"open": False, "contents": []}})
PRIVILEGED_TOKENS = ("handle", "joint", "qpos", "fraction", "slide", "bar", "door_state", "stack_")


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


class F041Env(RobosuiteEnv):
    """RobosuiteEnv client launching the F041 drawer worker for one seed (one worker process per seed)."""

    def __init__(self, seed, python=None):
        python = python or os.environ.get(PY_VAR)
        if not python:
            raise RuntimeError(f"set {PY_VAR} to the python of the robocasa conda env")
        self._log = tempfile.NamedTemporaryFile("w+", prefix="f041_worker_", suffix=".log", delete=False)
        self._proc = subprocess.Popen([python, "-I", str(WORKER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._log,
                                      text=True, cwd=WORKER.parent, env={**os.environ, "MUJOCO_GL": "egl"})
        self._rpc("init", scene=SCENE, seed=int(seed))
        self.scene, self.backend_info, self.test_perturb_at, self.test_transit_budget = SCENE, {}, {}, None

    def reset(self, task: TaskSpec, seed: int | None = None) -> WorldState:
        """As RobosuiteEnv.reset minus the target-region half-size check (this scene has no regions)."""
        state = WorldState.model_validate(self._rpc("reset", layout=task.layout, seed=seed))
        self.backend_info = self._rpc("info")
        return state


def leak_scan(state: WorldState, failure: Failure | None = None) -> list[str]:
    """Agent-visible text (world state + failure) must not carry handle / joint / fraction information."""
    text = state.model_dump_json() + (failure.model_dump_json() if failure else "")
    return [t for t in PRIVILEGED_TOKENS if t in text.lower()]


def episode(seed: int, out: Path, label: str) -> dict:
    t0 = time.time()
    env = F041Env(seed)
    try:
        s0 = env.reset(TASK, seed)
        info = env.backend_info
        priv0 = env._rpc("privileged")
        args = validate_call("open", {"container_id": "drawer"}, s0)
        rec = {"label": label, "seed": seed, "worker_sha256": sha(WORKER.read_bytes()), "harness_sha256": sha(Path(__file__).read_bytes()),
               "info": info, "state_before": s0.model_dump(mode="json"), "privileged_before": priv0,
               "precondition": args.model_dump() if isinstance(args, OpenArgs) else args.model_dump(mode="json")}
        if not isinstance(args, OpenArgs):
            rec.update(result="precondition_failed", wall_s=round(time.time() - t0, 1))
            return rec
        t1 = time.time()
        outcome: SkillOutcome = env.execute("open", args)
        latency = round(time.time() - t1, 2)
        after = env.observe()
        failure = verify("open", args, s0, outcome, after)
        priv1 = env._rpc("privileged")
        final = outcome.info.get("final", {})
        success = bool(outcome.ok and failure is None and priv1["robocasa_check_success"] and after.objects["drawer"].open)
        rec.update(outcome={"ok": outcome.ok, "failure": outcome.failure and outcome.failure.model_dump(mode="json")},
                   verify_failure=failure and failure.model_dump(mode="json"), state_after=after.model_dump(mode="json"),
                   privileged_after=priv1, final_checks=final, phases=outcome.info.get("phases"), events=outcome.info.get("events"),
                   reach_check=outcome.info.get("reach_check"), control_steps=outcome.info.get("control_steps"),
                   trace=outcome.info.get("trace"), skill_latency_s=latency, success=success,
                   official=outcome.info.get("official"), track_stats=outcome.info.get("track_stats"),
                   leaks=leak_scan(s0) + leak_scan(after, failure), wall_s=round(time.time() - t0, 1))
        return rec
    finally:
        env.close()


def summary_row(r: dict) -> dict:
    pa, pb = r.get("privileged_after") or {}, r.get("privileged_before") or {}
    return {"seed": r["seed"], "drawer": r["info"]["drawer"]["fixture"], "side": r["info"]["init"]["drawer_side"],
            "success": r.get("success"), "failure": (r.get("outcome") or {}).get("failure") or r.get("verify_failure"),
            "fraction_before": pb.get("opening_fraction"), "fraction_after": pa.get("opening_fraction"),
            "joint_travel_m": (pb.get("joint_qpos", 0) - pa.get("joint_qpos", 0)) if pa else None,
            "control_steps": r.get("control_steps"), "skill_latency_s": r.get("skill_latency_s"), "wall_s": r.get("wall_s"),
            "official": r.get("official"),
            "leaks": r.get("leaks")}


def write(out: Path, name: str, obj) -> str:
    out.mkdir(parents=True, exist_ok=True)
    b = json.dumps(obj, indent=1, default=str).encode()
    (out / name).write_bytes(b)
    return sha(b)


def e0(out: Path, seeds):
    rows = {}
    for s in seeds:
        env = F041Env(s)
        try:
            s0 = env.reset(TASK, s)
            r = env._rpc("e0")
            r["agent_state"] = s0.model_dump(mode="json")
            r["agent_state_leaks"] = leak_scan(s0)
            r["validate_call"] = str(validate_call("open", {"container_id": "drawer"}, s0))
        finally:
            env.close()
        h = write(out / "e0", f"seed_{s}.json", r)
        dr = r["info"]["drawer"]
        rows[s] = {"drawer": dr["fixture"], "side": r["info"]["init"]["drawer_side"], "lang": r["info"]["init"]["lang"],
                   "base_world": r["info"]["init"]["base_world"], "bar_world": dr["bar_world"], "opening_direction": dr["opening_direction_world"],
                   "required_travel_m": dr["required_travel_m"], "reach_ok": r["reach_ok"], "grasp_roll": r["grasp_roll"],
                   "per_roll": {k: {"ok": v["ok"], "min_joint_margin": min(sg["min_joint_limit_margin_rad"] for sg in v["segments"].values()),
                                    "first_failing_segment": next(({"segment": n, **{kk: sg[kk] for kk in ("max_pos_err_m", "max_rot_err_rad",
                                                                   "min_joint_limit_margin_rad", "contacts_disallowed")}}
                                                                   for n, sg in v["segments"].items() if not sg["ok"]), None)}
                                for k, v in r["reach"].items()},
                   "threshold_ok": r["threshold_ok"], "agent_state_leaks": r["agent_state_leaks"],
                   "rest_robot_base_contacts": r["info"]["init"]["rest_robot_base_contacts"], "sha256": h}
        print("E0", s, json.dumps(rows[s], default=str), flush=True)
    write(out, f"e0_summary_{'_'.join(map(str, seeds))}.json", rows)


def e1(out: Path, seed: int, label="e1"):
    r = episode(seed, out, label)
    h = write(out / label, f"seed_{seed}.json", r)
    row = summary_row(r)
    print(label.upper(), json.dumps({**row, "sha256": h}, default=str), flush=True)
    return row


def selftest():
    ok = True

    def chk(name, cond):
        nonlocal ok
        ok &= bool(cond)
        print(("PASS " if cond else "FAIL ") + name)
    st = lambda open_, holding=None: WorldState.model_validate(
        {"t": 0.0, "step": 0, "objects": {"drawer": {"id": "drawer", "kind": "container", "pose": {"x": 0.1, "y": 0.4, "z": 0.8},
                                                      "open": open_}},
         "gripper": {"pose": {"x": 0.0, "y": 0.3, "z": 1.2}, "holding": holding}})
    closed, opened = st(False), st(True)
    chk("worker observe shape validates as WorldState with kind container", closed.objects["drawer"].kind == "container")
    chk("validate_call open on closed drawer -> OpenArgs", isinstance(validate_call("open", {"container_id": "drawer"}, closed), OpenArgs))
    chk("validate_call open on open drawer -> ALREADY_OPEN", getattr(validate_call("open", {"container_id": "drawer"}, opened), "code", None) == FailureCode.ALREADY_OPEN)
    chk("validate_call unknown container -> UNKNOWN_OBJECT", getattr(validate_call("open", {"container_id": "cab"}, closed), "code", None) == FailureCode.UNKNOWN_OBJECT)
    a = OpenArgs(container_id="drawer")
    chk("verify ok outcome + open after -> None", verify("open", a, closed, SkillOutcome(ok=True), opened) is None)
    chk("verify ok outcome but still closed -> POSTCONDITION_FAILED", verify("open", a, closed, SkillOutcome(ok=True), closed).code == FailureCode.POSTCONDITION_FAILED)
    f = Failure(code=FailureCode.GRASP_SLIP, detail="the handle slipped out of the gripper during the pull")
    chk("verify passes env failure through", verify("open", a, closed, SkillOutcome(ok=False, failure=f), closed) == f)
    chk("leak scan clean on agent state", leak_scan(closed) == [])
    chk("leak scan catches a fraction in a failure detail", leak_scan(closed, Failure(code=FailureCode.POSTCONDITION_FAILED, detail="opening fraction 0.6")) == ["fraction"])
    chk("open offered only with a container (tool_schemas unchanged otherwise)",
        "open" not in [t["name"] for t in __import__("robot_agent.skills", fromlist=["tool_schemas"]).tool_schemas(None)])
    src = WORKER.read_text()
    pre_e0, e0_body = src.split("    def e0(self):")
    chk("worker sets the drawer joint (set_door_state / qpos write) only inside e0",
        "set_door_state(" not in pre_e0 and not any(ln.strip().startswith(("self.d.qpos", "self.env.sim.data.qpos", "self.d.qvel"))
                                                    for ln in pre_e0.splitlines())
        and "self.d.qpos[self.jq], self.d.qvel" in e0_body and "set_door_state(" in e0_body)
    detail_lines = [ln for ln in src.splitlines() if "_abort(phases" in ln or "problems.append(" in ln or '"detail":' in ln]
    chk("worker agent-visible failure details carry no joint/fraction/handle values",
        detail_lines and not any(t in ln for ln in detail_lines for t in ("_frac()", "qpos", "_bar_pos()", "fraction")))
    print("selftest", "OK" if ok else "FAILED")
    return ok


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "selftest":
        sys.exit(0 if selftest() else 1)
    out = ROOT / "traces" / Path(sys.argv[2]).name
    if mode == "e0":
        e0(out, [int(s) for s in sys.argv[3:]])
    elif mode == "e1":
        e1(out, int(sys.argv[3]))
    elif mode == "e2":
        seeds = [int(s) for s in sys.argv[3:]]
        assert len(seeds) == 5, "E2 registers exactly five seeds"
        write(out, "e2_registration.json", {"seeds": seeds, "worker_sha256": sha(WORKER.read_bytes()),
                                            "harness_sha256": sha(Path(__file__).read_bytes()), "registered_at": time.strftime("%Y-%m-%d %H:%M:%S")})
        rows = [e1(out, s, "e2") for s in seeds]
        write(out, "e2_summary.json", rows)
    else:
        sys.exit(__doc__)
