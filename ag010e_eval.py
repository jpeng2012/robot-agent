#!/usr/bin/env python3
"""AG010-E: evaluation-only follow-up of AG010 (zero API). The FROZEN candidates of the AG010 runs are scored again on
AG010's own private selection and reserve instances with the deadline-aware runtime (ag012_runtime.py), under one set of
limits for P0 and P1. Nothing is synthesized, no candidate is changed, and nothing is returned to a synthesis agent.
Results go to traces/ag010e/ and never into traces/ag010/. It measures the quality of the programs the original
procedures produced; it does not repair the original acquisitions or their resource-efficiency results.

  uv run python ag010e_eval.py timing <run>          development-only timing of a run's candidates (provisional caps)
  uv run python ag010e_eval.py limits                derive docs/agent_ag010e/limits.json from the timing records
  uv run python ag010e_eval.py evaluate <run>        private selection of every version, then reserve of the selected one
  <run> is e.g. retrieval_p0_a; evaluate refuses to start without limits.json"""
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import ag004_agent as G4  # noqa: E402
import ag006_agent as G6  # noqa: E402
import ag006_coder as C6  # noqa: E402
import ag010_coder as C10  # noqa: E402
import ag012_runtime as RT  # noqa: E402
import vabar002_coder as VC  # noqa: E402  (only its sandboxed program session, Loaded)
from robot_agent.deadlines import Deadline  # noqa: E402

SRC, OUT, LIMITS_FILE = ROOT / "traces/ag010", ROOT / "traces/ag010e", ROOT / "docs/agent_ag010e/limits.json"
RUNS = [f"{f}_{p}_{r}" for f in ("retrieval", "dynobstruction") for p in ("p0", "p1") for r in ("a", "b")]
PROVISIONAL = {"op_timeout_s": 60.0, "episode_s": 300.0}          # timing measurement only
TIMING_SEEDS = 3                                                   # first development seeds, per selection size
FLOORS = {"op_timeout_s": 20.0, "episode_s": 120.0}                # the runtime's defaults


class Server(G6.Server):
    """Client of the deadline-aware server: one role's seed ranges per process, operations interrupted at the limit."""

    def __init__(self, log, ranges, op_timeout_s):
        import os
        env = {k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC_")}
        Path(log).parent.mkdir(parents=True, exist_ok=True)
        self.err = open(str(log) + ".stderr", "a")
        self.proc = subprocess.Popen([G4.KINDER_PY, str(ROOT / "ag012_runtime.py"), "serve", str(log), ranges, f"op_timeout_s={op_timeout_s}"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err, text=True, env=env, cwd=str(ROOT))
        self.ready, self.calls, self.skill_executions = json.loads(self.proc.stdout.readline()), 0, 0


def candidates(run):
    """The frozen versions of an AG010 run, verified against the hashes recorded when they were frozen."""
    d = SRC / run / "programs"
    frozen = json.loads((d / "frozen.json").read_text()) if (d / "frozen.json").exists() else {}
    frozen = frozen.get("candidates", {})
    out = {}
    for name, sha in sorted(frozen.items(), key=lambda kv: int(kv[0][1:-3])):
        code = (d / name).read_text()
        if hashlib.sha256(code.encode()).hexdigest() != sha:
            sys.exit(f"{run}/{name} does not match its frozen hash")
        out[int(name[1:-3])] = code
    return out


def suite(server, family, code, cases, lim):
    rows = RT.run_suite(server, lambda: VC.Loaded(code), G6.check_skill_action, family, cases, Deadline(lim["episode_s"] * len(cases) + 60), lim["episode_s"] * len(cases), lim["episode_s"])
    return [{"skills": 0, "invalid_actions": 0, "program_error": None, "decisions": 0, **r} for r in rows]


def derive(rows_by_family):
    """Limits from development timing: twice the slowest operation and twice the longest episode among episodes that
    REACHED THE GOAL, rounded up (5 s, 30 s), not below the runtime's defaults. Per family; the same for P0 and P1."""
    out = {}
    for fam, rows in rows_by_family.items():
        good = [r for r in rows if r["success"]]
        op = max([x for r in good for x in r.get("operation_s", [])], default=0.0)
        ep = max([r["wall_s"] for r in good], default=0.0)
        out[fam] = {"op_timeout_s": max(FLOORS["op_timeout_s"], 5.0 * math.ceil(2 * op / 5.0)), "episode_s": max(FLOORS["episode_s"], 30.0 * math.ceil(2 * ep / 30.0)),
                    "measured": {"goal_episodes": len(good), "episodes": len(rows), "slowest_goal_operation_s": op, "longest_goal_episode_s": ep,
                                 "ended_at_provisional_cap": sum(r["end"] == "wall-clock timeout" for r in rows), "operation_timeouts": sum(r.get("operation_timeouts", 0) for r in rows)}}
    return out


def timing(run):
    family, vs = run.split("_")[0], candidates(run)
    pr, _, _ = C10.configure(family)
    cases = [(n, s) for n in pr["selection_sizes"] for s in C10.PLAN.seeds("development")[:TIMING_SEEDS]]
    d = OUT / "timing" / run
    d.mkdir(parents=True, exist_ok=True)
    srv = Server(d / "server.jsonl", C10.PLAN.development, PROVISIONAL["op_timeout_s"])
    try:
        for v, code in vs.items():
            (d / f"v{v}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in suite(srv, family, code, cases, PROVISIONAL)))
    finally:
        srv.close()
    print(json.dumps({"run": run, "versions": sorted(vs), "cases": len(cases)}))


def limits():
    rows = {}
    for run in RUNS:
        for f in sorted((OUT / "timing" / run).glob("v*.jsonl")):
            rows.setdefault(run.split("_")[0], []).extend(json.loads(x) for x in f.read_text().splitlines())
    lim = {"rule": derive.__doc__, "provisional_caps_of_the_measurement": PROVISIONAL, "development_cases": f"first {TIMING_SEEDS} development seeds per selection size, every frozen version", "limits": derive(rows),
           "unchanged_from_ag010": {"decision_limit": f"{RT.MAX_DECISIONS_FACTOR} x (size + 2)", "step_budget": RT.MAX_EPISODE_STEPS}, "suite_s": "episodes x episode_s: the suite limit never ends a suite before its episodes' own limits"}
    LIMITS_FILE.parent.mkdir(parents=True, exist_ok=True)
    LIMITS_FILE.write_text(json.dumps(lim, indent=1) + "\n")
    print(json.dumps(lim["limits"], indent=1))


def evaluate(run):
    if not LIMITS_FILE.exists():
        sys.exit("no frozen limits: run the development timing and 'limits' first")
    family, vs, d = run.split("_")[0], candidates(run), OUT / run
    lim = json.loads(LIMITS_FILE.read_text())["limits"][family]
    if d.exists():
        sys.exit(f"{d} exists: an evaluation is not repeated")
    d.mkdir(parents=True)
    _, sel, res = C10.configure(family)
    out = {"run": run, "family": family, "procedure": run.split("_")[1].upper(), "limits": lim, "candidates": {f"v{v}": hashlib.sha256(c.encode()).hexdigest() for v, c in vs.items()}}
    if not vs:
        out.update(registrable=False, note="failed acquisition: no program was saved; reserve completion 0", selection=None, reserve=None)
    else:
        scored, srv = {}, Server(d / "selection_server.jsonl", C10.PLAN.selection, lim["op_timeout_s"])
        try:
            for v, code in vs.items():
                scored[v] = suite(srv, family, code, sel, lim)
                (d / f"selection_v{v}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in scored[v]))
        finally:
            srv.close()
        out["selection"] = C6.select(scored)
        srv = Server(d / "reserve_server.jsonl", C10.PLAN.reserve, lim["op_timeout_s"])
        try:
            rows = suite(srv, family, vs[out["selection"]["selected"]], res, lim)
        finally:
            srv.close()
        (d / "reserve.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        ends = {}
        for r in rows:
            k = r["end"].split(":")[0]
            ends[k] = ends.get(k, 0) + 1
        out.update(registrable=True, reserve={str(n): {"success": sum(r["success"] for r in rows if r["size"] == n), "of": sum(r["size"] == n for r in rows)} for n in sorted({r["size"] for r in rows})},
                   reserve_ends=ends, reserve_operation_timeouts=sum(r.get("operation_timeouts", 0) for r in rows))
    (d / "evaluation.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out.get(k) for k in ("run", "registrable", "reserve", "reserve_ends")}, indent=1))


if __name__ == "__main__":
    cmd, a = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    if cmd in ("timing", "evaluate") and len(a) == 1 and a[0] in RUNS:
        {"timing": timing, "evaluate": evaluate}[cmd](a[0])
    elif cmd == "limits" and not a:
        limits()
    else:
        sys.exit(__doc__)
