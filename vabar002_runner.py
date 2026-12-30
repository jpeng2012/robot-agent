#!/usr/bin/env python3
"""VABAR-002: client of vabar002_server.py and episode runner with deadlines (ag012_runtime.run_episode).

  uv run python vabar002_runner.py witness <out.jsonl> <lo> <hi> [episode_s=180] [op_timeout_s=60]     the source-informed witness, in process"""
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import ag012_runtime as RT  # noqa: E402
from robot_agent.deadlines import Deadline, suite_cost  # noqa: E402

VABAR, UV = ROOT.parent / "external/vabar_study/VABAR", "/home/user/miniconda3/bin/uv"
OP_TIMEOUT_S = 60.0          # frozen (docs/vabar_002/protocol.json): the same for the witness, development, selection and reserve


class Server:
    def __init__(self, log, ranges, op_timeout_s=OP_TIMEOUT_S):
        import os
        env = {k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC_") and k != "VIRTUAL_ENV"}
        Path(log).parent.mkdir(parents=True, exist_ok=True)
        self.err = open(str(log) + ".stderr", "a")
        self.proc = subprocess.Popen([UV, "run", "python", str(ROOT / "vabar002_server.py"), "serve", str(Path(log).resolve()), ranges, f"op_timeout_s={op_timeout_s}"], cwd=str(VABAR), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err, text=True, env=env)
        self.ready, self.calls, self.skill_executions = json.loads(self.proc.stdout.readline()), 0, 0

    def call(self, cmd, **kw):
        self.calls += 1
        kw.pop("time_left_s", None)                          # this server bounds every operation itself (bus timeout)
        self.proc.stdin.write(json.dumps({"cmd": cmd, **kw}) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        r = json.loads(line) if line.strip() else {"error": "RuntimeError: the server ended"}
        self.skill_executions += cmd == "execute_action" and "error" not in r
        return r

    def close(self):
        try:
            self.proc.stdin.write(json.dumps({"cmd": "close"}) + "\n")
            self.proc.stdin.flush()
            self.proc.wait(timeout=60)
        except Exception:  # noqa: BLE001
            self.proc.kill()


class InProcess:
    """A harness-side program run without a sandbox (the witness only; generated programs run in the sandbox)."""

    def __init__(self, path):
        ns = {}
        exec(compile(Path(path).read_text(), str(path), "exec"), ns)
        self.p = ns["SkillApproach"]()

    def reset(self, obs):
        self.p.reset(obs)
        return None

    def act(self, obs, last):
        try:
            return self.p.act(obs, last), None
        except Exception as e:  # noqa: BLE001
            return None, f"{type(e).__name__}: {e}"


def check(action, obs, actions):
    sig = next((a for a in actions if a["skill"] == action.get("skill")), None)
    if sig is None:
        return "unknown skill"
    objs, ps = action.get("objects"), action.get("params")
    if not isinstance(objs, list) or len(objs) != len(sig["object_types"]) or not all(isinstance(o, str) and o in obs["objects"] and obs["objects"][o]["type"] == t for o, t in zip(objs, sig["object_types"])):
        return "objects do not match the skill's signature"
    lo, hi = sig["params"]["low"], sig["params"]["high"]
    if not isinstance(ps, list) or len(ps) != len(lo) or not all(isinstance(p, (int, float)) and not isinstance(p, bool) and a - 1e-9 <= p <= b + 1e-9 for p, a, b in zip(ps, lo, hi)):
        return "params are out of range"
    return None


def witness(out, lo, hi, episode_s=180.0, op_timeout_s=OP_TIMEOUT_S):
    RT.MAX_DECISIONS_FACTOR = 30                                   # a hang is a few dozen calls: 30 x (1 + 2) = 90 decisions
    srv, rows = Server(str(out) + ".server.jsonl", f"{lo}-{hi}", float(op_timeout_s)), []
    try:
        for s in range(int(lo), int(hi) + 1):
            r = RT.run_episode(srv, InProcess(ROOT / "vabar002_witness_program.py"), check, "wrench", 1, s, Deadline(3600), float(episode_s))
            rows.append(r)
            print(s, r["success"], r["end"], "decisions", r["decisions"], "skills", r["skills"], "timeouts", r["operation_timeouts"], f"{r['wall_s']}s", r.get("program_error"), flush=True)
    finally:
        srv.close()
    Path(out).write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(json.dumps(suite_cost(rows)))


if __name__ == "__main__":
    a = [x for x in sys.argv[2:] if "=" not in x]
    kw = dict(x.split("=", 1) for x in sys.argv[2:] if "=" in x)
    if len(sys.argv) > 1 and sys.argv[1] == "witness" and len(a) == 3:
        witness(a[0], a[1], a[2], **kw)
    else:
        sys.exit(__doc__)
