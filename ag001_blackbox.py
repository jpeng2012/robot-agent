#!/usr/bin/env python3
"""AG001 host harness for generalized planning programs on the V2 stack (evaluation infrastructure).

Three processes, two boundaries:

  [generated program / coding-agent experiments]  bubblewrap sandbox: no network, no host files, cleared environment
        |  the sandbox's RPC channel (JSON lines); the only door out, and the host can close it
  [this harness]                                   decides what is forwarded, counts and limits it, validates every reply
        |  JSON lines over a pipe
  [ag001_bbsim.py]                                 owns the simulator, B2, the move check and the monitors

  uv run python ag001_blackbox.py split                         traces/ag001/v2/{dev,heldout}.json from ARL000's suite
  uv run python ag001_blackbox.py eval <dev|heldout> <program.py> <out.jsonl> [policy=b2|scripted] [first=0] [n=all]

A program is Python source defining

    class RearrangementApproach:
        def reset(self, task): ...                 # the first observation of the episode
        def act(self, observation, last_result):   # -> {"object": name, "target": "goal" | {"x", "y"[, "yaw"]}}
            ...                                    #    or {"stop": True, "reason": str}

It is called once per decision with the fresh observation and the result of its previous action, so it can react to
refusals, failed skills and changed scenes. When a FROZEN program is scored, no simulator is attached to its sandbox:
it acts only through what `act` returns, and every action is checked and executed by the server."""
import ast
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from robot_agent.code_sandbox import Sandbox, SandboxError, SandboxUnavailable  # noqa: E402,F401
from robot_agent.program_child import ALLOWED_IMPORTS  # noqa: E402

V2 = ROOT / "traces" / "ag001" / "v2"
ROBOCASA_PY = "/home/user/miniconda3/envs/robocasa/bin/python"
CHILD = ROOT / "src" / "robot_agent" / "program_child.py"
LIMITS = {"address_space": 1 << 30, "cpu_s": 600, "cell_timeout_s": 20.0, "max_rpcs": 100000, "max_cells": 100000}
MAX_SOURCE_CHARS, MAX_DECISIONS_FACTOR = 40000, 3


def split():
    tasks = json.loads((ROOT / "traces/agent_rl/arl000/tasks.json").read_text())
    V2.mkdir(parents=True, exist_ok=True)
    for name, keep in (("dev", lambda t: t["seed"] % 4 < 2), ("heldout", lambda t: t["seed"] % 4 >= 2)):
        f = V2 / f"{name}.json"
        if not f.exists():
            f.write_text(json.dumps([t for t in tasks if keep(t)], indent=1) + "\n")
        print(name, len(json.loads(f.read_text())))


class SimServer:
    """The black-box simulator process. `call` is the whole interface."""

    def __init__(self, scenarios, log, policy="b2"):
        import os
        env = {**{k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC_")}, "MUJOCO_GL": "egl", "OMP_NUM_THREADS": "2", "HF_HUB_OFFLINE": "1"}   # the simulator never needs the API key
        Path(log).parent.mkdir(parents=True, exist_ok=True)
        self.err = open(str(log) + ".stderr", "a")
        self.proc = subprocess.Popen([ROBOCASA_PY, str(ROOT / "ag001_bbsim.py"), str(scenarios), str(log), f"policy={policy}"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err, text=True, env=env, cwd=str(ROOT))
        self.calls, self.skill_executions = 0, 0
        self.ready = json.loads(self.proc.stdout.readline())

    def call(self, cmd, **kw):
        self.calls += 1
        self.proc.stdin.write(json.dumps({"cmd": cmd, **kw}) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("the simulator server exited")
        r = json.loads(line)
        if cmd == "execute_skill" and r.get("status") in ("completed", "failed", "stopped"):
            self.skill_executions += 1
        return r

    def close(self):
        try:
            self.proc.stdin.write(json.dumps({"cmd": "close"}) + "\n")
            self.proc.stdin.flush()
            self.proc.wait(timeout=30)
        except Exception:
            self.proc.kill()
        self.err.close()


def static_check(code: str) -> list[str]:
    """Reasons a source is not an acceptable frozen program (defence in depth and clear feedback; the sandbox is the boundary)."""
    if not isinstance(code, str) or not code.strip():
        return ["empty source"]
    if len(code) > MAX_SOURCE_CHARS:
        return [f"source longer than {MAX_SOURCE_CHARS} characters"]
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return [f"SyntaxError: {e.msg} (line {e.lineno})"]
    bad = []
    for n in ast.walk(tree):
        mods = [a.name for a in n.names] if isinstance(n, ast.Import) else [n.module or ""] if isinstance(n, ast.ImportFrom) else []
        bad += [f"line {n.lineno}: import {m} (allowed: {', '.join(ALLOWED_IMPORTS)})" for m in mods if m.split(".")[0] not in ALLOWED_IMPORTS]
        if isinstance(n, ast.Name) and n.id == "sim":
            bad.append(f"line {n.lineno}: a frozen program has no simulator; it acts only through what act() returns")
    cls = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "RearrangementApproach"]
    if len(cls) != 1 or not {"reset", "act"} <= {f.name for f in cls[0].body if isinstance(f, ast.FunctionDef)}:
        bad.append("the source must define one class RearrangementApproach with methods reset(self, task) and act(self, observation, last_result)")
    return bad


class ProgramSession:
    """A program (or a development session) in its own sandbox. `sim`: a SimServer to attach, or None (frozen scoring)."""

    def __init__(self, sim: SimServer | None = None, max_sim_calls: int | None = None, limits: dict | None = None):
        self.sim, self.max_sim_calls, self.sim_calls = sim, max_sim_calls, 0
        self.sb = Sandbox(self._handle, {**LIMITS, **(limits or {})}, child=CHILD)

    def _handle(self, op, args):
        if op != "sim" or not isinstance(args, dict) or not isinstance(args.get("cmd"), str):
            raise ValueError("unknown request")
        if self.sim is None:
            raise ValueError("no simulator is attached to this sandbox")
        if args["cmd"] not in ("scenarios", "reset", "observe", "check_skill", "execute_skill", "feedback"):
            raise ValueError(f"unknown simulator command {args['cmd']!r}")
        if self.max_sim_calls is not None and self.sim_calls >= self.max_sim_calls:
            raise ValueError("simulator interaction budget exhausted")
        self.sim_calls += 1
        return self.sim.call(args["cmd"], **{k: v for k, v in args.items() if k != "cmd"})

    def run(self, code: str) -> dict:
        return self.sb.run_cell(code)

    def load(self, code: str) -> str | None:
        r = self.run(code + "\n_approach = RearrangementApproach()\n")
        return r["error"]

    def reset(self, task: dict) -> str | None:
        return self.run(f"_approach.reset({task!r})")["error"]

    def act(self, observation: dict, last: dict | None):
        """(action dict, None) or (None, error text). The returned value is read as data only."""
        r = self.run(f"print(repr(_approach.act({observation!r}, {last!r})))")
        if r["error"]:
            return None, r["error"][-800:]
        try:
            a = ast.literal_eval((r["stdout"].strip().splitlines() or [""])[-1])
        except (ValueError, SyntaxError, MemoryError, RecursionError) as e:
            return None, f"act() returned something unreadable: {type(e).__name__}"
        return (a, None) if isinstance(a, dict) else (None, "act() must return a dict")

    def close(self):
        self.sb.close()


def run_episode(server: SimServer, code: str, scenario: str) -> dict:
    """One scored episode of a FROZEN program: its sandbox has no simulator. Returns the record of the episode."""
    t0 = time.time()
    rec = {"scenario": scenario, "decisions": [], "success": False, "end": None, "program_error": None}
    obs = server.call("reset", scenario=scenario)
    if "error" in obs:
        return {**rec, "end": "reset failed", "valid": False, "error": obs["error"]}
    rec["valid"], rec["objects"] = True, len(obs["objects"])
    sess = ProgramSession(sim=None)
    try:
        err = sess.load(code) or sess.reset(obs)
        last, limit = None, MAX_DECISIONS_FACTOR * (obs["moves_left"] + 2)
        while err is None and not obs["done"] and len(rec["decisions"]) < limit:
            ta = time.time()
            action, err = sess.act(obs, last)
            if err is not None:
                break
            dt = time.time() - ta
            if action.get("stop"):
                rec["end"] = "program stopped: " + str(action.get("reason"))[:120]
                break
            r = server.call("execute_skill", object=action.get("object"), target=action.get("target"))
            if "error" in r:
                err = "server: " + r["error"]
                break
            obs, last = r["observation"], {k: r[k] for k in ("status", "reason", "steps")} | {"action": action}
            rec["decisions"].append({"action": action, "status": r["status"], "reason": r["reason"], "steps": r["steps"], "act_s": round(dt, 4)})
            if r["status"] in ("stopped", "episode_over"):
                break
        rec["program_error"] = err
    except SandboxError as e:
        rec["program_error"] = f"sandbox: {e}"
    finally:
        sess.close()
    final = server.call("observe")
    d = rec["decisions"]
    rec.update({"success": bool(final["success"]), "end": rec["end"] or ("success" if final["success"] else rec["program_error"] and "program error" or (d[-1]["reason"] if d and d[-1]["status"] in ("stopped", "episode_over") else "decision limit")),
                "moves": sum(x["status"] in ("completed", "failed", "stopped") for x in d), "refusals": sum(x["status"] == "refused" for x in d), "failed_skills": sum(x["status"] == "failed" for x in d),
                "monitor_stops": sum(x["status"] == "stopped" for x in d), "invalid_actions": sum(x["status"] == "invalid" for x in d), "steps": sum(x["steps"] for x in d),
                "act_s_total": round(sum(x["act_s"] for x in d), 3), "wall_s": round(time.time() - t0, 1), "satisfied": final["satisfied"]})
    return rec


def evaluate(split_name, program, out, policy="b2", first=0, n=None):
    code = Path(program).read_text()
    bad = static_check(code)
    if bad:
        sys.exit("static check: " + "; ".join(bad))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(x)["scenario"] for x in out.read_text().splitlines()} if out.exists() else set()
    server = SimServer(V2 / f"{split_name}.json", str(out) + ".server.jsonl", policy)
    try:
        ids = server.call("scenarios")["scenarios"][int(first):None if n is None else int(first) + int(n)]
        with open(out, "a") as f:
            for s in ids:
                if s in done:
                    continue
                r = run_episode(server, code, s)
                f.write(json.dumps(r, default=float) + "\n")
                f.flush()
                print(s, r["success"], r["end"], "moves", r.get("moves"), "refusals", r.get("refusals"), f"{r.get('wall_s')}s", flush=True)
    finally:
        server.close()


if __name__ == "__main__":
    cmd, a = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    kw = dict(x.split("=", 1) for x in a if "=" in x)
    a = [x for x in a if "=" not in x]
    if cmd == "split":
        split()
    elif cmd == "eval":
        evaluate(a[0], a[1], a[2], **kw)
    else:
        sys.exit(__doc__)
