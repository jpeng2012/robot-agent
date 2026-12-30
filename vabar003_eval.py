#!/usr/bin/env python3
"""VABAR-003: observation sensitivity of the frozen wrench-hanging programs (zero API, evaluation only).

The selected programs of the two VABAR-002 acquisitions (A, B) and the source-informed witness (W) are run UNCHANGED
on the same configurations while the positions of the functional features they are shown are perturbed. Only what a
program is shown changes: the skill server (vabar002_server.py), the physics, the benchmark's evaluator, the limits and
the sandbox are VABAR-002's, and the true state of every step is kept in a harness-side trace the program never sees.

  uv run python vabar003_eval.py smoke <policy>      development indices only, not a result (works before the freeze)
  uv run python vabar003_eval.py run <policy>        the frozen grid on the sensitivity pool; refuses unless frozen
  <policy> is A, B or W

What is perturbed (docs/vabar_003/protocol.json):
  ring   every position derived from the wrench is translated by one vector: the ring centre, the wrench's body frame,
         and the positions in the answers of query_obb and query_grasp_candidates. The body frame is rigidly attached
         to the ring, so leaving it true would give the ring centre back.
  hook   both end points of the hook's shank are translated by one vector (the hook is shown nowhere else).
  both   ring and hook by the SAME vector (a common calibration offset).
  bias   one vector per episode;  noise  a new vector for every observation.
Never perturbed: the arms' own poses, orientations, radii, and the evaluator's physical-effect flags (encloses, force,
speed, hold timers). The evaluator's metric measurements (offset, clearance, distance) are true relative geometry of the
same features and are WITHHELD in every condition, the unperturbed one included."""
import copy
import hashlib
import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROTOCOL, OUT = ROOT / "docs/vabar_003/protocol.json", ROOT / "traces/vabar003"
POLICIES = {"A": "traces/vabar002/acq_a/programs/v1.py", "B": "traces/vabar002/acq_b/programs/v2.py", "W": "vabar002_witness_program.py"}
POOL, SMOKE_POOL = "4000-4011", "1000-1001"                    # new indices, never simulated before; development indices
LEVELS_MM = (1, 2, 4, 8, 16)
CONDITIONS = (("ring", "bias"), ("hook", "bias"), ("both", "bias"), ("ring", "noise"), ("hook", "noise"))
WITHHELD = ("offset", "clearance", "distance")
SHIFTED_RESULT_KEYS = ("center", "position", "grasp_position")  # {x, y, z} positions in the answers of the object queries
ZERO = (0.0, 0.0, 0.0)


def cells():
    """The grid: the unperturbed cell first, then every condition at every level."""
    return [("none", "none", 0)] + [(t, k, mm) for t, k in CONDITIONS for mm in LEVELS_MM]


def unit(seed, target, kind, k):
    """The unit draw of a realization. It depends on the configuration, the condition and (noise only) the index of
    the observation in the episode; NOT on the policy and NOT on the level, so policies and levels are matched.
    bias: a direction uniform on the sphere (length 1). noise: a Gaussian vector with unit RMS length."""
    rng = random.Random(f"vabar003|{int(seed)}|{target}|{kind}|{int(k) if kind == 'noise' else 0}")
    g = [rng.gauss(0.0, 1.0) for _ in range(3)]
    n = math.sqrt(sum(c * c for c in g)) if kind == "bias" else math.sqrt(3.0)
    return [c / n for c in g]


def offsets(cell, seed, k):
    """The translations (metres) of the wrench-derived and of the hook-derived positions for observation k."""
    target, kind, mm = cell
    if not mm:
        return {"ring": ZERO, "hook": ZERO}
    e = tuple(mm / 1000.0 * c for c in unit(seed, target, kind, k))
    return {"ring": e if target in ("ring", "both") else ZERO, "hook": e if target in ("hook", "both") else ZERO}


def _add(p, e):
    return [round(float(a) + b, 5) for a, b in zip(p, e)]


def perturb_obs(obs, off):
    """The observation a program is shown. The input is not changed."""
    o = copy.deepcopy(obs)
    for v in (o.get("objects") or {}).values():
        if v.get("type") == "tool":
            v["x"], v["y"], v["z"] = _add((v["x"], v["y"], v["z"]), off["ring"])
    for f in (o.get("features") or {}).values():
        if "center" in f:
            f["center"] = _add(f["center"], off["ring"])
        if "axis" in f:
            f["axis"] = [_add(p, off["hook"]) for p in f["axis"]]
    if "goal_feedback" in o:
        o["goal_feedback"] = {k: v for k, v in o["goal_feedback"].items() if k.split(".")[-1] not in WITHHELD}
    return o


def perturb_result(res, e):
    """The answer of a query about the wrench, with every world position in it translated like the wrench itself."""
    if isinstance(res, list):
        return [perturb_result(x, e) for x in res]
    if not isinstance(res, dict):
        return res
    out = {}
    for k, v in res.items():
        if k in SHIFTED_RESULT_KEYS and isinstance(v, dict) and set(v) == {"x", "y", "z"}:
            out[k] = dict(zip("xyz", _add((v["x"], v["y"], v["z"]), e)))
        elif k in ("top_z", "bottom_z") and isinstance(v, (int, float)):
            out[k] = round(v + e[2], 5)
        else:
            out[k] = perturb_result(v, e)
    return out


class Perturbed:
    """A skill server as one episode's program sees it. Every reply that carries an observation gets the realization of
    its index; the true observation, the translation applied and the action go to the harness-side trace."""

    def __init__(self, server, trace):
        self.s, self.trace, self.cell, self.seed, self.k, self.off, self.tag = server, trace, ("none", "none", 0), None, 0, {"ring": ZERO, "hook": ZERO}, {}

    @property
    def calls(self):
        return self.s.calls

    def call(self, cmd, **kw):
        r = self.s.call(cmd, **kw)
        if "error" in r:
            return r
        if cmd == "reset":
            self.seed, self.k = kw["seed"], 0
        obs = r if cmd in ("reset", "observe") else r.get("observation")
        if isinstance(obs, dict) and "objects" in obs:
            self.off = offsets(self.cell, self.seed, self.k)
            self.trace.write(json.dumps({**self.tag, "seed": self.seed, "k": self.k, "cmd": cmd, "action": kw.get("action"), "status": r.get("status"), "steps": r.get("steps"), "wall_s": r.get("wall_s"), "offset": self.off,
                                         "true": {x: obs.get(x) for x in ("objects", "features", "goal_feedback", "goal_met", "steps_used", "stale")}}) + "\n")
            self.trace.flush()
            self.k += 1
            seen = perturb_obs(obs, self.off)
            r = seen if cmd in ("reset", "observe") else {**r, "observation": seen}
        if "result" in r:
            r = {**r, "result": perturb_result(r["result"], self.off["ring"])}
        return r


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def frozen_protocol():
    """The frozen protocol, after checking that every file it names still has the hash recorded at the freeze."""
    if not PROTOCOL.exists():
        sys.exit("no protocol: docs/vabar_003/protocol.json")
    p = json.loads(PROTOCOL.read_text())
    if p.get("status") != "frozen":
        sys.exit("the protocol is not frozen")
    bad = [f for f, h in p["files_sha256"].items() if sha(ROOT / f) != h]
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
    RT.MAX_DECISIONS_FACTOR = lim["max_decisions"] // 3                    # as in VABAR-002: 150 decisions
    code, pool = (ROOT / POLICIES[policy]).read_text(), SMOKE_POOL if smoke else POOL
    grid = [("none", "none", 0), ("both", "bias", 0), ("ring", "bias", 4), ("hook", "noise", 4)] if smoke else cells()
    d = OUT / ("smoke" if smoke else "") / policy
    d.mkdir(parents=True, exist_ok=True)
    rows_f = d / "rows.jsonl"
    done = {(tuple(r["cell"]), r["seed"]) for r in map(json.loads, rows_f.read_text().splitlines())} if rows_f.exists() else set()
    lo, hi = (int(x) for x in pool.split("-"))
    srv = VC.Server(str(d / "server.jsonl"), pool)
    try:
        with open(d / "steps.jsonl", "a") as trace, open(rows_f, "a") as rows:
            view = Perturbed(srv, trace)
            for cell in grid:
                for seed in range(lo, hi + 1):
                    if (cell, seed) in done:                               # only after an interrupted run: an episode is never run twice
                        continue
                    view.cell, view.tag = cell, {"cell": list(cell)}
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


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) == 2 and a[0] in ("smoke", "run") and a[1] in POLICIES:
        run(a[1], smoke=a[0] == "smoke")
    else:
        sys.exit(__doc__)
