#!/usr/bin/env python3
"""PER004-D: functional-reference sensitivity and repeatability of program A. Privileged only; a DIAGNOSTIC, not an
evaluation and not a search for a deployable offset. Zero API. No perception, no rendering.

  uv run python per004d_run.py declare                     writes docs/per004d/declaration.json (configurations, order, rules); no simulation
  uv run python per004d_run.py run <first> <last>          runs the declared order positions first..last (inclusive); refuses without a declaration

Program A (frozen bytes) is run unchanged on development layouts 5000-5003 through the frozen server in mode `off`
(per004_server.py: no cameras, no renderer). What it is shown is PER004's restricted privileged observation
(per004_adapter.view, condition G0: evaluator geometry withheld, wrench pose retained) with ONE change: both end
points of the shank axis are translated by (X_M, Y_M, dz), where dz is the declared vertical offset.

  X_M, Y_M  the small horizontal components of PER004's visible-reference vector (+0.008 mm, -0.003 mm) are applied
            at EVERY offset, the 0 mm one included, so that only the vertical component varies between conditions.
            Consequences: dz = -1.721 mm reproduces PER004's G0v exactly; dz = 0 differs from PER004's G0 by 8.5
            micrometres horizontally, below the 10 micrometre resolution of the server's observations.

Each (layout, offset) is repeated REPS times. The order of the 100 episodes is one seeded shuffle, recorded in the
declaration before anything runs. An episode is run at most once: a position with a row is skipped, and a position
found started without a row is recorded as an infrastructure fault and not repeated. Limits, sandbox, skills and
evaluator are VABAR-002's. Truth goes to the harness-side trace only."""
import hashlib
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import per004_adapter as AD  # noqa: E402
import per004_run as RN  # noqa: E402

LAYOUTS, OFFSETS_MM, REPS, ORDER_SEED = (5000, 5001, 5002, 5003), (0.0, -0.4, -0.8, -1.2, -1.721), 5, 20261130
X_M, Y_M = AD.VISIBLE_MINUS_DECLARED_M[0], AD.VISIBLE_MINUS_DECLARED_M[1]
DECL, OUT = ROOT / "docs/per004d/declaration.json", ROOT / "traces/per004d"
HASHED = ("per004d_run.py", "per004d_score.py", "per004_adapter.py", "per004_run.py", "per004_server.py", "vabar002_server.py", "vabar002_runner.py", "vabar002_coder.py", "ag012_runtime.py")
SHANK = "wrench_hook_1.shank"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def order():
    cells = [(layout, mm, rep) for layout in LAYOUTS for mm in OFFSETS_MM for rep in range(REPS)]
    random.Random(ORDER_SEED).shuffle(cells)
    return cells


def shown(obs, dz_mm):
    """The observation program A is shown: PER004's G0 view with the shank axis translated by (X_M, Y_M, dz)."""
    o, _, _ = AD.view(obs, "G0")
    f = o["features"][SHANK]
    d = (X_M, Y_M, dz_mm / 1000.0)
    f["axis"] = [[round(c + e, 6) for c, e in zip(p, d)] for p in f["axis"]]
    f["basis"] = f"privileged, shank axis translated by ({X_M * 1e3:+.3f}, {Y_M * 1e3:+.3f}, {dz_mm:+.3f}) mm"
    return o


class View:
    def __init__(self, server, trace):
        self.s, self.trace, self.tag, self.dz, self.k = server, trace, {}, 0.0, 0

    @property
    def calls(self):
        return self.s.calls

    def call(self, cmd, **kw):
        r = self.s.call(cmd, **kw)
        if "error" in r:
            return r
        if cmd == "reset":
            self.k = 0
        obs = r if cmd in ("reset", "observe") else r.get("observation")
        if not (isinstance(obs, dict) and "objects" in obs):
            return r
        seen = shown(obs, self.dz)
        self.trace.write(json.dumps({**self.tag, "k": self.k, "cmd": cmd, "action": kw.get("action"), "status": r.get("status"), "steps": r.get("steps"), "wall_s": r.get("wall_s"), "shown_axis": seen["features"][SHANK]["axis"],
                                     "true": {x: obs.get(x) for x in ("objects", "features", "goal_feedback", "goal_met", "steps_used", "stale")}}) + "\n")
        self.trace.flush()
        self.k += 1
        return seen if cmd in ("reset", "observe") else {**r, "observation": seen}


def declare():
    if DECL.exists():
        sys.exit("already declared: the declaration is not rewritten")
    DECL.parent.mkdir(parents=True, exist_ok=True)
    rec = {"experiment": "PER004-D", "status": "DECLARED before execution", "declared_on": "2026-11-30", "kind": "privileged-only diagnostic; not an evaluation; no offset is selected for deployment",
           "program": "A", "program_sha256": RN.POLICY_SHA256["A"], "layouts": list(LAYOUTS), "vertical_offsets_mm": list(OFFSETS_MM), "repetitions": REPS, "episodes": len(order()),
           "horizontal_components_mm": {"x": X_M * 1e3, "y": Y_M * 1e3, "rule": "applied at every offset including 0, so only the vertical component varies; -1.721 mm reproduces PER004 G0v; 0 mm differs from PER004 G0 by 8.5 micrometres"},
           "observation_contract": "per004_adapter.view condition G0 (encloses, offset, clearance, distance withheld; wrench pose, goal_met, done retained), shank axis translated; server mode off: no cameras, no renderer, no perception",
           "limits": "VABAR-002's, unchanged: operation 60 s, episode 300 s, 150 decisions, 6000 steps", "order_seed": ORDER_SEED, "order": [list(c) for c in order()],
           "run_rule": "each order position at most once; no repetition of a failed or faulted episode; nothing tuned between batches",
           "scoring": "per004d_score.py, from the harness-side trace only",
           "objectives": {"O1": "success by layout and offset, counts with Wilson intervals; no pass mark",
                          "O2": "repeat-run variation: how many of the 20 (layout, offset) cells have mixed outcomes over five repetitions, and the spread of ring position at release within a cell",
                          "O3": "geometry: commanded and achieved hand position, ring position at release, threading depth, vertical tracking error under load, by offset",
                          "O4": "reading rule for the reference-bias mechanism, fixed now: SUPPORTED IN DIRECTION if successes at -0.8 mm exceed successes at -1.721 mm by at least 4 of 20 AND median threading depth at -0.8 mm exceeds that at -1.721 mm; NOT SUPPORTED if successes at -0.8 mm are at most successes at -1.721 mm plus 1; otherwise INCONCLUSIVE. Whatever the outcome, this does not conclusively explain the protected A/G2 result: the sensor arm also differs from G0v in ring error, per-observation noise and the cached shank's other components"},
           "files_sha256": {f: sha(ROOT / f) for f in HASHED}}
    DECL.write_text(json.dumps(rec, indent=1) + "\n")
    print("declared", rec["episodes"], "episodes; first five:", rec["order"][:5])


def run(first, last):
    import ag012_runtime as RT
    import vabar002_coder as VC
    import vabar002_runner as VR
    from robot_agent.deadlines import Deadline
    if not DECL.exists():
        sys.exit("no declaration: run `declare` first")
    d = json.loads(DECL.read_text())
    bad = [f for f, h in d["files_sha256"].items() if sha(ROOT / f) != h]
    if bad or d["order"] != [list(c) for c in order()]:
        sys.exit(f"changed since the declaration: {bad or 'order'}")
    code = (ROOT / RN.POLICIES["A"]).read_text()
    if hashlib.sha256(code.encode()).hexdigest() != d["program_sha256"]:
        sys.exit("the program is not the frozen file")
    first, last = int(first), int(last)
    OUT.mkdir(parents=True, exist_ok=True)
    rows_f, started_f = OUT / "rows.jsonl", OUT / "started.jsonl"
    done = {r["position"] for r in map(json.loads, rows_f.read_text().splitlines())} if rows_f.exists() else set()
    begun = {r["position"] for r in map(json.loads, started_f.read_text().splitlines())} if started_f.exists() else set()
    lim = VC.LIMITS
    RT.MAX_DECISIONS_FACTOR = lim["max_decisions"] // 3
    with open(rows_f, "a") as rows:
        for p in sorted(begun - done):
            layout, mm, rep = d["order"][p]
            rows.write(json.dumps({"position": p, "layout": layout, "offset_mm": mm, "rep": rep, "success": False, "end": "infrastructure error: interrupted inside this episode; not repeated", "fault": True}) + "\n")
            done.add(p)
    todo = [p for p in range(first, last + 1) if p not in done]
    if not todo:
        return
    srv = RN.make_server(VR, str(OUT / "server.jsonl"), f"{LAYOUTS[0]}-{LAYOUTS[-1]}", lim["op_timeout_s"], "off", False)
    try:
        with open(OUT / "steps.jsonl", "a") as trace, open(rows_f, "a") as rows, open(started_f, "a") as started:
            view = View(srv, trace)
            for p in todo:
                layout, mm, rep = d["order"][p]
                started.write(json.dumps({"position": p, "t": round(time.time(), 1)}) + "\n")
                started.flush()
                view.tag, view.dz = {"position": p, "layout": layout, "offset_mm": mm, "rep": rep}, mm
                sess = VC.Loaded(code)
                try:
                    r = RT.run_episode(view, sess, VR.check, "wrench", 1, layout, Deadline(lim["episode_s"] + 60), lim["episode_s"])
                finally:
                    sess.close()
                r.update(position=p, layout=layout, offset_mm=mm, rep=rep, observations=view.k, fault=r["end"].startswith("infrastructure"))
                rows.write(json.dumps(r) + "\n")
                rows.flush()
                print(p, layout, mm, rep, r["success"], r["end"], "skills", r["skills"], f"{r['wall_s']}s", file=sys.stderr, flush=True)
    finally:
        srv.close()


if __name__ == "__main__":
    a = sys.argv[1:]
    if a == ["declare"]:
        declare()
    elif len(a) == 3 and a[0] == "run":
        run(a[1], a[2])
    else:
        sys.exit(__doc__)
