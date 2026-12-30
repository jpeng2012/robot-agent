#!/usr/bin/env python3
"""VABAR-004: geometric transfer feasibility of the frozen wrench-hanging programs (zero API, evaluation only).

The selected programs of the two VABAR-002 acquisitions (A, B) and the source-informed witness (W) are run UNCHANGED on
the benchmark's two-model wrench task (tool_hanging/wrenches: a 150 mm and a 200 mm wrench, one hook each, a fixed
scene). The skill server is vabar002_server.py itself with another task name; skills, limits and sandbox are VABAR-002's.

  cd ../external/vabar_study/VABAR && uv run python <this file> serve <log.jsonl> <lo-hi>     the server (VABAR's interpreter)
  uv run python vabar004_eval.py smoke <policy>     one aliased episode, to check the harness (works before the freeze)
  uv run python vabar004_eval.py run <policy>       the frozen cells; refuses unless docs/vabar_004/protocol.json is frozen
  uv run python vabar004_eval.py report             docs/vabar_004/results.json from the recorded episodes

Two tiers, neither of which changes a program:
  native    the task as it is. The programs were written against the names `wrench_1` and `wrench_hook_1`.
  aliased   the harness presents ONE wrench and its hook under those names (and, in half the cells, the two arms under
            each other's names), hides the other wrench, and maps the program's actions back. Everything else the
            program sees is the true state. One wrench cannot meet the task's goal (both must hang), so the outcome of an
            aliased episode is that wrench's own clause group, read from the evaluator's measurements (HUNG below)."""
import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TASK, PROTOCOL, OUT = "tool_hanging/wrenches", ROOT / "docs/vabar_004/protocol.json", ROOT / "traces/vabar004"
POLICIES = {"A": "traces/vabar002/acq_a/programs/v1.py", "B": "traces/vabar002/acq_b/programs/v2.py", "W": "vabar002_witness_program.py"}
# The task document's own pairing and thresholds (tasks/tool_hanging/wrenches.task): clause group, hook, hands-clear radius.
WRENCHES = {"ring_spanner_19": {"model": "wrench_adjustable_150", "group": 0, "hook": "wrench_hook_2", "clear_m": 0.14},
            "ring_spanner_17": {"model": "wrench_adjustable_200", "group": 1, "hook": "wrench_hook_1", "clear_m": 0.17}}
FORCE_N, SPEED = 0.2, 0.05
REPEATS = (0, 1, 2)                       # episode indices: the scene is the same for every index, so these are repeated trials
NOMINAL_SKILLS = {"A": 14, "B": 9, "W": 24}   # each program's skill count in its unperturbed level-1 episodes (VABAR-002 reserve; B's modal count)
LIFT_M, CLOSE_W, OPEN_W, FAR_M, TASK_BUDGET = 0.05, 0.01, 0.05, 0.02, 2400


def cells():
    return [("native", None, False)] + [("aliased", w, swap) for w in WRENCHES for swap in (False, True)]


class Server:
    """Client of the VABAR-002 skill server started on the two-model task."""

    def __init__(self, log, ranges):
        import os
        env = {k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC_") and k != "VIRTUAL_ENV"}
        Path(log).parent.mkdir(parents=True, exist_ok=True)
        self.err = open(str(log) + ".stderr", "a")
        self.proc = subprocess.Popen(["/home/user/miniconda3/bin/uv", "run", "python", str(ROOT / "vabar004_eval.py"), "serve", str(Path(log).resolve()), ranges],
                                     cwd=str(ROOT.parent / "external/vabar_study/VABAR"), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err, text=True, env=env)
        self.ready, self.calls = json.loads(self.proc.stdout.readline()), 0
        if self.ready.get("task") != TASK or self.ready.get("suite_tools") is not False:
            self.close()
            raise RuntimeError("the skill server is not on the two-model task")

    def call(self, cmd, **kw):
        self.calls += 1
        kw.pop("time_left_s", None)
        self.proc.stdin.write(json.dumps({"cmd": cmd, **kw}) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        return json.loads(line) if line.strip() else {"error": "RuntimeError: the server ended"}

    def close(self):
        try:
            self.proc.stdin.write(json.dumps({"cmd": "close"}) + "\n")
            self.proc.stdin.flush()
            self.proc.wait(timeout=60)
        except Exception:  # noqa: BLE001
            self.proc.kill()


def alias_obs(obs, wrench, swap):
    """One wrench and its hook under the level-1 names; the other wrench and hook are not shown."""
    w, objs, feats = WRENCHES[wrench], obs.get("objects") or {}, obs.get("features") or {}
    arms = {"arm0": "arm1", "arm1": "arm0"} if swap else {"arm0": "arm0", "arm1": "arm1"}
    o = dict(obs)
    o["objects"] = {**{shown: objs[true] for shown, true in arms.items() if true in objs}, **({"wrench_1": objs[wrench]} if wrench in objs else {})}
    o["features"] = {new: feats[old] for new, old in (("wrench_1.ring", f"{wrench}.ring"), ("wrench_hook_1.shank", f"{w['hook']}.shank")) if old in feats}
    g, fb = f"goal.0.{w['group']}.", {}
    for k, v in (obs.get("goal_feedback") or {}).items():
        if k.startswith(g):
            fb["goal.0." + k[len(g):]] = v
            if k.split(".")[-1] in ("encloses", "offset", "clearance"):
                fb[k.split(".")[-1]] = v                                    # the level-1 feedback also carried these three without a prefix
        elif k in ("held_s", "hold_progress"):
            fb[k] = v
    o["goal_feedback"] = fb
    return o


def unalias_action(action, wrench, swap):
    names = {"wrench_1": wrench, **({"arm0": "arm1", "arm1": "arm0"} if swap else {})}
    return {**action, "objects": [names.get(x, x) for x in action.get("objects") or []]}


class View:
    """The server as one episode's program sees it, with the true observation, action and result in the harness trace."""

    def __init__(self, server, trace):
        self.s, self.trace, self.wrench, self.swap, self.tag = server, trace, None, False, {}

    @property
    def calls(self):
        return self.s.calls

    def call(self, cmd, **kw):
        sent = dict(kw)
        if cmd == "execute_action" and self.wrench:
            sent["action"] = unalias_action(kw["action"], self.wrench, self.swap)
        r = self.s.call(cmd, **sent)
        if "error" in r:
            return r
        obs = r if cmd in ("reset", "observe") else r.get("observation")
        if isinstance(obs, dict) and "objects" in obs:
            rec = {**self.tag, "seed": kw.get("seed"), "cmd": cmd, "action": sent.get("action"), "status": r.get("status"), "reason": r.get("reason"), "steps": r.get("steps"), "wall_s": r.get("wall_s"), "result": r.get("result"),
                   "true": {x: obs.get(x) for x in ("objects", "features", "goal_feedback", "goal_met", "steps_used", "stale")}}
            if cmd == "reset":                                              # harness-side, no simulator step: the true boxes of both wrenches
                rec["obb"] = {w: (self.s.call("execute_action", action={"skill": "query_obb", "objects": [w], "params": []}).get("result") or {}).get("obb") for w in WRENCHES}
            self.trace.write(json.dumps(rec) + "\n")
            self.trace.flush()
            if self.wrench:
                seen = alias_obs(obs, self.wrench, self.swap)
                r = seen if cmd in ("reset", "observe") else {**r, "observation": seen}
        return r


def frozen_protocol():
    import hashlib
    if not PROTOCOL.exists():
        sys.exit("no protocol: docs/vabar_004/protocol.json")
    p = json.loads(PROTOCOL.read_text())
    if p.get("status") != "frozen":
        sys.exit("the protocol is not frozen")
    bad = [f for f, h in p["files_sha256"].items() if hashlib.sha256((ROOT / f).read_bytes()).hexdigest() != h]
    if bad:
        sys.exit(f"changed since the freeze: {bad}")
    return p


def run(policy, smoke=False):
    sys.path.insert(0, str(ROOT / "src"))
    import ag012_runtime as RT
    import vabar002_coder as VC
    import vabar002_runner as VR
    from robot_agent.deadlines import Deadline
    if not smoke:
        frozen_protocol()
    lim = VC.LIMITS
    RT.MAX_DECISIONS_FACTOR = lim["max_decisions"] // 3
    code = (ROOT / POLICIES[policy]).read_text()
    plan = [(("aliased", "ring_spanner_17", False), 0)] if smoke else [(c, i) for c in cells() for i in (REPEATS if c[0] == "aliased" else REPEATS[:1])]
    d = OUT / ("smoke" if smoke else "") / policy
    d.mkdir(parents=True, exist_ok=True)
    rows_f = d / "rows.jsonl"
    done = {(tuple(r["cell"]), r["seed"]) for r in map(json.loads, rows_f.read_text().splitlines())} if rows_f.exists() else set()
    srv = Server(str(d / "server.jsonl"), f"{REPEATS[0]}-{REPEATS[-1]}")
    try:
        with open(d / "steps.jsonl", "a") as trace, open(rows_f, "a") as rows:
            view = View(srv, trace)
            for cell, seed in plan:
                if (cell, seed) in done:                                    # only after an interrupted run
                    continue
                view.wrench, view.swap, view.tag = cell[1], cell[2], {"cell": list(cell)}
                sess = VC.Loaded(code)
                try:
                    r = RT.run_episode(view, sess, VR.check, "wrench", 1, seed, Deadline(lim["episode_s"] + 60), lim["episode_s"])
                finally:
                    sess.close()
                rows.write(json.dumps({"policy": policy, "cell": list(cell), **r}) + "\n")
                rows.flush()
                print(policy, cell, seed, r["success"], r["end"], "skills", r["skills"], f"{r['wall_s']}s", r.get("program_error"), file=sys.stderr, flush=True)
    finally:
        srv.close()


def hung(true, wrench):
    """The wrench's own clause group, from the evaluator's measurements and the task document's thresholds."""
    w, g = WRENCHES[wrench], true.get("goal_feedback") or {}
    v = {k.split(".")[-1]: x for k, x in g.items() if k.startswith(f"goal.0.{w['group']}.")}
    if not v:
        return None
    return bool(v.get("encloses") is True and (v.get("force") or 0) >= FORCE_N and (v.get("speed") if v.get("speed") is not None else 9) <= SPEED and (v.get("distance") or 0) > w["clear_m"])


def measures(policy, row, steps):
    """One aliased episode, from the true state. `steps` are its trace records in order."""
    wrench, swap = row["cell"][1], row["cell"][2]
    w = WRENCHES[wrench]
    ring = lambda s: ((s["true"].get("features") or {}).get(f"{wrench}.ring") or {}).get("center")  # noqa: E731
    live = [s for s in steps if ring(s)]
    ring0, axis, box = ring(live[0]), live[0]["true"]["features"][f"{w['hook']}.shank"]["axis"], steps[0]["obb"][wrench]
    tip, base = sorted(axis, key=lambda p: math.dist(p, ring0))
    n = math.dist(tip, base)
    u = [(b - t) / n for t, b in zip(tip, base)]

    def coords(c):
        dd = [a - t for a, t in zip(c, tip)]
        s = sum(a * b for a, b in zip(dd, u))
        return round(1000 * s, 1), round(1000 * math.sqrt(max(0.0, sum(a * a for a in dd) - s * s)), 1)
    moves = [s for s in steps if (s.get("action") or {}).get("skill") in ("move_arm", "move_arm_linear")]
    close = next((i for i, s in enumerate(steps) if (s.get("action") or {}).get("skill") == "set_gripper" and s["action"]["params"][0] <= CLOSE_W), None)
    left = lambda s: (s["result"].get("remaining_distance") or 0.0) if isinstance(s.get("result"), dict) and s["result"].get("reached") is False else None  # noqa: E731
    refused = [s for s in moves if s["status"] != "completed"]                                   # the skill could not be carried out (inverse kinematics, planner)
    far = [s for s in moves if s["status"] == "completed" and (left(s) or 0.0) > FAR_M]          # ran, ended far from its target
    short = [s for s in moves if s["status"] == "completed" and left(s) is not None and left(s) <= FAR_M]   # ended within 2 cm: stopped by contact or the controller's step cap
    before = lambda ss: sum(1 for s in ss if close is None or steps.index(s) < close)  # noqa: E731
    lifted = max(ring(s)[2] for s in live) - ring0[2] >= LIFT_M
    out = {"skills": row["skills"], "end": row["end"].split(":")[0], "program_error": row.get("program_error"), "sim_steps": live[-1]["true"].get("steps_used"), "wall_s": row["wall_s"], "operation_timeouts": row["operation_timeouts"],
           "arm_used": sorted({s["action"]["objects"][0] for s in moves}), "moves": len(moves), "moves_refused": len(refused), "moves_ended_far": len(far), "moves_stopped_short": len(short), "moves_refused_or_far_before_closing": before(refused) + before(far),
           "descent_stopped_short_mm": [round(1000 * left(s), 1) for s in short if close is None or steps.index(s) < close], "refusals": sorted({str(s.get("reason"))[:80] for s in refused}),
           "closed": close is not None, "lifted": lifted, "more_skills_than_nominal": row["skills"] > NOMINAL_SKILLS[policy], "ring_inner_r_mm": round(1000 * live[0]["true"]["features"][f"{wrench}.ring"]["inner_r"], 1)}
    if close is not None:                                                    # where the hand closed, relative to the wrench: along the handle from the ring centre
        arm = steps[close - 1]["true"]["objects"][steps[close]["action"]["objects"][0]]
        c = box["center"]
        h = [c["x"] - ring0[0], c["y"] - ring0[1]]
        hn = math.hypot(*h)
        along = ((arm["x"] - ring0[0]) * h[0] + (arm["y"] - ring0[1]) * h[1]) / hn
        out.update(grasp_along_handle_mm=round(1000 * along, 1), handle_end_mm=round(1000 * (hn + box["extent"]["x"]), 1), hand_height_above_ring_mm=round(1000 * (arm["z"] - ring0[2]), 1),
                   grasp_beyond_the_wrench=along > hn + box["extent"]["x"])
    rel = None
    for i, s in enumerate(steps):
        a = s.get("action") or {}
        if close is not None and i > close and a.get("skill") == "set_gripper" and a["params"][0] >= OPEN_W and ring(steps[i - 1]) and ring(steps[i - 1])[2] - ring0[2] >= LIFT_M:
            rel = i
    if rel is not None:
        out["release_along_mm"], out["release_radial_mm"] = coords(ring(steps[rel - 1]))
    out["final_along_mm"], out["final_radial_mm"] = coords(ring(live[-1]))
    out["final_encloses"] = next((v for k, v in (live[-1]["true"].get("goal_feedback") or {}).items() if k == f"goal.0.{w['group']}.0.encloses"), None)
    out["hung"] = bool(len(live) >= 2 and hung(live[-1]["true"], wrench) and hung(live[-2]["true"], wrench))          # the clause group true at the last two observations
    out["hung_from_step"] = next((s["true"].get("steps_used") for i, s in enumerate(live) if all(hung(x["true"], wrench) for x in live[i:])), None) if out["hung"] else None
    out["within_the_task_budget_of_2400_steps"] = bool(out["hung"] and out["hung_from_step"] <= TASK_BUDGET)
    if out["hung"]:
        cat = "hung"
    elif row.get("program_error") or row.get("invalid_actions"):
        cat = "task incompatibility"
    elif not lifted and out["moves_refused_or_far_before_closing"]:
        cat = "motion-planning failure before the grasp"
    elif not lifted:
        cat = "grasp failure: hardcoded grasp geometry" if out.get("grasp_beyond_the_wrench") else "grasp failure"
    elif out["final_encloses"] is not True:
        cat = "threading failure"
    else:
        cat = "threaded, not hung"
    out["category"] = cat
    out["inadequate_recovery"] = bool(out["more_skills_than_nominal"] and not out["hung"])
    return out


def report():
    res = {}
    for p in POLICIES:
        d = OUT / p
        if not (d / "rows.jsonl").exists():
            continue
        rows, by = [json.loads(x) for x in (d / "rows.jsonl").read_text().splitlines()], {}
        for x in (d / "steps.jsonl").read_text().splitlines():
            s = json.loads(x)
            k = (tuple(s["cell"]), s["seed"]) if s["cmd"] == "reset" else k
            by[k] = [s] if s["cmd"] == "reset" else by[k] + [s]
        res[p] = []
        for r in rows:
            key = (tuple(r["cell"]), r["seed"])
            if r["cell"][0] == "native":
                res[p].append({"cell": r["cell"], "index": r["seed"], "category": "task incompatibility" if r.get("program_error") or not r["success"] else "goal", "end": r["end"], "program_error": r.get("program_error"), "skills": r["skills"], "goal_met": r["success"]})
            else:
                res[p].append({"cell": r["cell"], "index": r["seed"], **measures(p, r, by[key])})
    (ROOT / "docs/vabar_004/results.json").write_text(json.dumps(res, indent=1) + "\n")
    for p, rs in res.items():
        for r in rs:
            print(p, r["cell"], r["index"], r["category"], {k: r.get(k) for k in ("skills", "arm_used", "moves_refused", "moves_ended_far", "descent_stopped_short_mm", "lifted", "hung_from_step", "grasp_along_handle_mm", "handle_end_mm", "release_radial_mm", "ring_inner_r_mm", "final_encloses", "inadequate_recovery")})


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) == 3 and a[0] == "serve":
        import vabar
        vabar.install()
        import robosimstudio_bench.envs.env as EV
        import vabar002_server as S
        S.TASK, make = TASK, EV.make_env                                    # the same server, another task document
        # The task document budgets 2400 steps for both wrenches by the shipped routine; a level-1 program needs about
        # that many for one. The benchmark's own override gives the episode the step budget the programs were acquired
        # under (VABAR-002: 6000). Physics and evaluator are untouched; the step at which a wrench hangs is recorded.
        EV.make_env = lambda task, **kw: make(task, **{"max_steps": S.MAX_STEPS, **kw})
        S.serve(a[1], a[2])
    elif len(a) == 2 and a[0] in ("smoke", "run") and a[1] in POLICIES:
        run(a[1], smoke=a[0] == "smoke")
    elif a == ["report"]:
        report()
    else:
        sys.exit(__doc__)
