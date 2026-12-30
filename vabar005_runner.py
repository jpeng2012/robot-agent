#!/usr/bin/env python3
"""VABAR-005: client of vabar005_server.py (fourteen tools, goal contract) and the reference readiness check (zero API).

  uv run python vabar005_runner.py compat <A|B> [first=9000] [n=6]      a frozen VABAR-002 program on the original wrench
  uv run python vabar005_runner.py reference <name> size=<1|2> layout=<official|jitter> first=<i> n=<k> [slow=0.5] [set_down=1]

The reference program (vabar005_reference.py) is harness-side and privileged; it runs in process, never in front of a
synthesis agent. Episodes go through the same deadline-aware runner and action check as generated programs."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import ag012_runtime as RT  # noqa: E402
import vabar002_runner as VR  # noqa: E402
from robot_agent.deadlines import Deadline  # noqa: E402

LIMITS = {"op_timeout_s": 60.0, "episode_s": 300.0, "max_decisions": 150}          # VABAR-002's; the step budget is the server's (task's own)


class Server(VR.Server):
    """One task size, one layout source and one index range per process; nothing else can be passed to the server."""

    def __init__(self, log, ranges, size, layout="official"):
        import os
        env = {k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC_") and k != "VIRTUAL_ENV"}
        Path(log).parent.mkdir(parents=True, exist_ok=True)
        self.err = open(str(log) + ".stderr", "a")
        self.proc = subprocess.Popen([VR.UV, "run", "python", str(ROOT / "vabar005_server.py"), "serve", str(Path(log).resolve()), ranges, f"size={int(size)}", f"layout={layout}", f"op_timeout_s={LIMITS['op_timeout_s']}"],
                                     cwd=str(VR.VABAR), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err, text=True, env=env)
        self.ready, self.calls, self.skill_executions = json.loads(self.proc.stdout.readline()), 0, 0
        if self.ready.get("suite_tools") is not False or self.ready.get("skills") != 14 or self.ready.get("max_steps") != {1: 6000, 2: 2400}[int(size)]:
            self.close()
            raise RuntimeError("the skill server is not the fourteen-tool server with the stated budget")


def check(action, obs, actions):
    """VABAR-002's action check, extended for a skill's optional parameters (P3: the speed of move_arm_until_stall)."""
    sig = next((a for a in actions if a["skill"] == action.get("skill")), None)
    opt = (sig or {}).get("optional_params")
    ps = action.get("params")
    if not opt or not isinstance(ps, list) or len(ps) <= len(sig["params"]["low"]):
        return VR.check(action, obs, actions)
    n = len(sig["params"]["low"])
    extra = ps[n:]
    if len(extra) > len(opt["low"]) or not all(isinstance(p, (int, float)) and not isinstance(p, bool) and lo - 1e-9 <= p <= hi + 1e-9 for p, lo, hi in zip(extra, opt["low"], opt["high"])):
        return "optional params are out of range"
    return VR.check({**action, "params": ps[:n]}, obs, actions)


class InProcess:
    def __init__(self, program):
        self.p = program

    def reset(self, obs):
        self.p.reset(obs)
        return None

    def act(self, obs, last):
        try:
            return self.p.act(obs, last), None
        except Exception as e:  # noqa: BLE001
            import traceback
            return None, traceback.format_exc()[-400:] + f"{type(e).__name__}: {e}"


def clauses(obs):
    """Per object of the contract: which of its requirements hold in the evaluator's own measurements now."""
    fb, out = obs.get("goal_feedback") or {}, {}
    for item in obs.get("goal") or []:
        row = {}
        for r in item["requirements"]:
            v = fb.get(r["feedback"][0])
            row[r["relation"]] = (v is True) if "op" not in r else (v is not None and {">=": v >= r["value"], "<=": v <= r["value"], ">": v > r["value"]}[r["op"]])
        out[item["object"]] = {**row, "all": all(row.values())}
    return out


def reference(name, size=2, layout="official", first=0, n=1, slow=0.5, set_down=1):
    import vabar005_reference as REF
    size, first, n = int(size), int(first), int(n)
    out = ROOT / "traces/vabar005/reference"
    out.mkdir(parents=True, exist_ok=True)
    RT.MAX_DECISIONS_FACTOR = LIMITS["max_decisions"] // (size + 2) + 1
    srv = Server(out / f"{name}_server.jsonl", f"{first}-{first + n - 1}", size, layout)
    try:
        with open(out / f"{name}.jsonl", "a") as f:
            for seed in range(first, first + n):
                prog = REF.SkillApproach(slow=slow, set_down=set_down)
                r = RT.run_episode(srv, InProcess(prog), check, "wrench", size, seed, Deadline(LIMITS["episode_s"] + 60), LIMITS["episode_s"])
                last = srv.call("observe")
                r.update(layout=layout, steps_used=last.get("steps_used"), objects=clauses(last), program_log=prog.log, slow=float(slow), set_down=int(set_down))
                f.write(json.dumps(r) + "\n")
                f.flush()
                print(seed, "goal", r["success"], r["end"], "steps", r["steps_used"], "skills", r["skills"], {k: v["all"] for k, v in r["objects"].items()},
                      "max in-hand mm", {o[-2:]: max([e["in_hand_mm"] for e in prog.log if e["object"] == o and e["event"].startswith("hold")], default=None) for o in r["objects"]}, r.get("program_error") or "", flush=True)
    finally:
        srv.close()


FROZEN = {"A": "traces/vabar002/acq_a/programs/v1.py", "B": "traces/vabar002/acq_b/programs/v2.py"}


def compat(policy, first=9000, n=6):
    """Backward compatibility: a FROZEN VABAR-002 program, unchanged and sandboxed, on the original wrench through the
    expanded server (fourteen tools, goal contract), under VABAR-002's limits. The program uses its thirteen skills."""
    import vabar002_coder as VC
    first, n = int(first), int(n)
    out = ROOT / "traces/vabar005/reference"
    code = (ROOT / FROZEN[policy]).read_text()
    RT.MAX_DECISIONS_FACTOR = VC.LIMITS["max_decisions"] // 3
    srv = Server(out / f"compat_{policy}_server.jsonl", f"{first}-{first + n - 1}", 1)
    try:
        with open(out / f"compat_{policy}.jsonl", "a") as f:
            for seed in range(first, first + n):
                sess = VC.Loaded(code)
                try:
                    r = RT.run_episode(srv, sess, check, "wrench", 1, seed, Deadline(VC.LIMITS["episode_s"] + 60), VC.LIMITS["episode_s"])
                finally:
                    sess.close()
                r.update(policy=policy, steps_used=srv.call("observe").get("steps_used"))
                f.write(json.dumps(r) + "\n")
                f.flush()
                print(policy, seed, r["success"], r["end"], "skills", r["skills"], "steps", r["steps_used"], "invalid", r["invalid_actions"], r.get("program_error") or "", flush=True)
    finally:
        srv.close()


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if "=" not in x]
    kw = dict(x.split("=", 1) for x in sys.argv[1:] if "=" in x)
    if len(a) == 2 and a[0] == "reference":
        reference(a[1], **kw)
    elif len(a) == 2 and a[0] == "compat" and a[1] in FROZEN:
        compat(a[1], **kw)
    else:
        sys.exit(__doc__)
