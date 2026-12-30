"""ATT3-P1b-D09: single-case capture diagnostic (P1B_D09_DIAGNOSTIC.md). One development case (D09), ten independent
fresh-process captures of its refusal; no agent, no artifact, no intervention, no paid call. Needs GO_p1b_d09.json.

Why: Q0 attempts 2 and 3 stopped on D09 (P1B_Q0_ATT3_STOP_REPORT.md). Five records show three values of object 1's yaw
estimate. This diagnostic measures the distribution, and separates physical yaw variation from perception-induced
variation with simulator truth read offline.

Reuse. The capture is `p1b_pilot.worker` in export mode, unchanged (the P1a episode, the deferred phase, the capture
at S, the decision view, the snapshot and the library decisions recomputed at S), run through `p1b_pilot.launch_round`
(the P1a launcher: GPU checks, cap, RUN.json, stop rules). The truth instrumentation is `p1b_rep.instrumented`,
unchanged (initial scene, every deployed step's action and physics digest, truth and per-part digests at S).

Differences from the production export, in the diagnostic's own processes only:
  1. Ten rounds of one job (d09_00 .. d09_09), each a fresh worker process on the same case, each with its own
     directory, so no row, snapshot or sidecar is overwritten and no capture is a "duplicate".
  2. Every capture is collected whatever its archive-equivalence class: the launcher's `capture_stop` is disabled.
     The class is computed offline (p1b_d09_analysis). Every other stop rule (safety stop, incident, infrastructure,
     unsafe run, the GPU cap) is the launcher's, unchanged, and ends the diagnostic.
  3. The launcher's start reserve is RESERVE_S here (180 s, four times a D09 capture) instead of 900 s, which was
     sized for a 15-minute panel episode and equals this diagnostic's whole cap. The hard cap and the worker deadline
     (cap end minus the P1a end margin) are unchanged.
  4. Read-only recording of the policy channel (`policy_tap`): for every request to the policy server, hashes of the
     serialized request, of each camera image, of the state, goal and seed, and of the returned action chunk, with
     the deployed step count. Written to the same designer-only sidecar. No request or reply is altered.

Not readable by any session (p1b_session.READABLE): designer-only."""
import contextlib
import hashlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE.parent / "p1a", HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import p1b_pilot as PI  # noqa: E402
import p1b_rep as R  # noqa: E402  (the completed diagnostic driver, imported unchanged for its instrumentation)

ROOT = PI.ROOT
EXPERIMENT = "ATT3-P1B-D09"
GO = HERE / "GO_p1b_d09.json"
DESIGN = HERE / "P1B_D09_DIAGNOSTIC.md"
OUT = ROOT / "out/att3p1b_d09"                                          # separate from Q0's, REP's and the core's directories
CONSUMED = OUT / "GO_CONSUMED.jsonl"
CAP_H_MAX = 0.25                                                        # the user's hard cap (expected about 0.13 h)
WORKERS = 1
CASE = "D09"
N_CAPTURES = 10
STEP = "capture"
ROUNDS = tuple(f"d09_{k:02d}" for k in range(N_CAPTURES))
RESERVE_S = 180                                                         # see the module docstring, difference 3
D09_CODE = ["docs/scale001/m10/ddce/att3/p1b/p1b_d09.py", "docs/scale001/m10/ddce/att3/p1b/p1b_rep.py"]
D09_TESTS = "tests/test_m10_att3_p1b_d09.py"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def impl_hashes():
    return {**PI.impl_hashes(), **{c: sha(ROOT / c) for c in D09_CODE}}


def case_entry():
    (e,) = [e for e in PI.panels()["panels"]["development"] if e["case"] == CASE]
    return e


# ------------------------------------------------------------------ authorization
def consumption(path=None):
    path = Path(path or CONSUMED)
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def lifecycle(go_sha, scope, rows, starting):
    """Why the single step may not start (`starting`) or is not running under the GO `go_sha`. Pure; tested."""
    if not isinstance(scope, (list, tuple)) or list(scope) != ["d09"]:
        return [f"the GO's scope must be exactly ['d09'], not {scope!r}"]
    why = []
    if any(r.get("event") == "end" for r in rows):
        why.append("the diagnostic has ended: it never runs twice")
    if starting:
        if rows:
            why.append("the diagnostic was already started: consumed")
    elif not any(r.get("event") == "start" and r.get("go_sha256") == go_sha for r in rows):
        why.append("the diagnostic is not running under this GO")
    return why


def go_check(running=False, starting=False):
    """Why the diagnostic may not run. It is not a Q0, REP or core GO (each checks its own experiment)."""
    if not GO.exists():
        return {"ok": False, "why": [f"no {GO.name}: the diagnostic is not authorized"]}
    g, why = json.loads(GO.read_text()), []
    if g.get("experiment") != EXPERIMENT:
        why.append(f"{GO.name} is not an {EXPERIMENT} record")
    if not DESIGN.exists() or g.get("design_sha256") != sha(DESIGN):
        why.append("the diagnostic design differs from the authorized one")
    if any((g.get("sha256") or {}).get(f) != h for f, h in impl_hashes().items()) or set(g.get("sha256") or {}) != set(impl_hashes()):
        why.append("code differs from the authorized hashes")
    cap = g.get("hard_cap_gpu_worker_hours")
    if not isinstance(cap, (int, float)) or isinstance(cap, bool) or not 0 < cap <= CAP_H_MAX:
        why.append(f"no valid GPU cap (0 < cap <= {CAP_H_MAX})")
    if g.get("workers") != WORKERS:
        why.append(f"the diagnostic runs exactly {WORKERS} worker")
    if g.get("api_usd") != 0 or g.get("paid_authorization"):
        why.append("the diagnostic makes no paid call: api_usd must be 0 and no paid authorization may be named")
    if g.get("cases") != [case_entry()["key"]] or g.get("captures") != N_CAPTURES:
        why.append(f"the diagnostic is exactly {N_CAPTURES} captures of {CASE}")
    if running or starting:
        why += lifecycle(sha(GO), g.get("scope"), consumption(), starting)
    return {"ok": not why, "why": why, "cap_h": cap, "go_sha256": sha(GO)}


def go_template():
    return {"experiment": EXPERIMENT, "scope": ["d09"], "hard_cap_gpu_worker_hours": CAP_H_MAX, "workers": WORKERS, "api_usd": 0,
            "cases": [case_entry()["key"]], "captures": N_CAPTURES, "design_sha256": sha(DESIGN), "sha256": impl_hashes(),
            "note": "one development case; ten fresh-process captures; no agent, artifact or paid call; separate from the Q0 and core caps"}


def _consume(event, go_sha, **kw):
    CONSUMED.parent.mkdir(parents=True, exist_ok=True)
    with open(CONSUMED, "a") as f:
        f.write(json.dumps({"event": event, "step": STEP, "go_sha256": go_sha, "t": time.strftime("%Y-%m-%d %H:%M:%S"), **kw}, default=str) + "\n")


# ------------------------------------------------------------------ the production export, pointed at the diagnostic
def phase_of(rnd):
    if str(rnd) not in ROUNDS:
        raise ValueError(f"not a D09 diagnostic round: {rnd!r}")
    return "export"


def plan_jobs(rnd, stage=None):
    phase_of(rnd)
    return [("export", case_entry()["list_index"], 0)]


def artifacts_of(rnd):
    return []


def worker_gate(rnd):
    if str(rnd) not in ROUNDS:
        sys.exit(f"not authorized: {rnd!r} is not a D09 diagnostic round")
    g = go_check(running=True)
    if not g["ok"]:
        sys.exit(f"not authorized: {g['why']}")
    run_f = OUT / f"round{rnd}" / "RUN.json"
    if not run_f.exists():
        sys.exit("not authorized: no diagnostic round in progress (workers are started by the launcher)")
    if json.loads(run_f.read_text()).get("finished"):
        sys.exit(f"diagnostic round {rnd} has finished: no worker starts after its end")
    return []


def _no_capture_stop(rows, archive=None):
    """Every capture is collected whatever its class (the class is the measured quantity; computed offline)."""
    return None


@contextlib.contextmanager
def as_d09():
    """p1b_pilot's worker and launcher pointed at this directory, jobs and gate; `capture_stop` disabled; the P1a
    launcher's start reserve set to RESERVE_S. Everything is restored."""
    import p1a_pilot as PP
    new = {"OUT": OUT, "worker_gate": worker_gate, "plan_jobs": plan_jobs, "artifacts_of": artifacts_of, "phase_of": phase_of,
           "capture_stop": _no_capture_stop}
    held, held_reserve = {k: getattr(PI, k) for k in new}, PP.RESERVE_S
    for k, v in new.items():
        setattr(PI, k, v)
    PP.RESERVE_S = RESERVE_S
    try:
        yield
    finally:
        for k, v in held.items():
            setattr(PI, k, v)
        PP.RESERVE_S = held_reserve


def _h(x):
    return hashlib.sha256(x if isinstance(x, bytes) else json.dumps(x, sort_keys=True).encode()).hexdigest()[:16]


class _In:
    """The policy server's stdin with every request line hashed (the line itself is written unchanged)."""

    def __init__(self, f, diag):
        self._f, self._diag = f, diag

    def write(self, line):
        with R._safe(self._diag, "policy request"):
            rec, q = self._diag.get("_rec"), json.loads(line)
            self._diag.setdefault("policy", []).append({
                "i": len(self._diag.get("policy", [])), "deployed_step": rec.counts["deployed"] if rec is not None else None,
                "op": q.get("op"), "seed": q.get("seed"), "request": _h(line.encode()),
                "images": {c: _h(v.encode()) for c, v in sorted((q.get("images") or {}).items())},
                "state": _h(q["state"]) if "state" in q else None, "goal": _h(q["goal"]) if "goal" in q else None,
                "other": _h({k: v for k, v in q.items() if k not in ("images", "state", "goal", "seed")})})
        return self._f.write(line)

    def __getattr__(self, name):
        return getattr(self._f, name)


class _Out:
    """The policy server's stdout with every reply hashed (timing fields left out; the line is returned unchanged)."""

    def __init__(self, f, diag):
        self._f, self._diag = f, diag

    def readline(self, *a):
        line = self._f.readline(*a)
        with R._safe(self._diag, "policy reply"):
            p = self._diag.get("policy") or []
            if p and "reply" not in p[-1]:
                rep = json.loads(line)
                p[-1]["reply"] = _h({k: v for k, v in rep.items() if k != "inference_s"})
                p[-1]["chunk"] = _h(rep["chunk"]) if "chunk" in rep else None
        return line

    def __getattr__(self, name):
        return getattr(self._f, name)


@contextlib.contextmanager
def policy_tap(diag):
    """Read-only hashes of the policy channel. Inside `p1b_rep.instrumented`: the backend factory it installed is
    wrapped once more, so that the controllers' policy client (`B.H._controllers`) gets tapped pipes."""
    import p1a_pilot as PP
    A = PP.A
    mk0, held = A.make_backend, []

    def make_backend():
        B = mk0()
        c0 = B.H._controllers
        held.append((B.H, c0))

        def controllers(*a, **kw):
            out = c0(*a, **kw)
            pol = out[3]
            with R._safe(diag, "policy tap"):
                if pol is not None and getattr(pol, "proc", None) is not None:
                    pol.proc.stdin, pol.proc.stdout = _In(pol.proc.stdin, diag), _Out(pol.proc.stdout, diag)
                    diag["policy_tap"] = "installed"
            return out
        B.H._controllers = controllers
        return B
    A.make_backend = make_backend
    try:
        yield
    finally:
        A.make_backend = mk0
        for H, c0 in held:
            H._controllers = c0


def worker(rnd, li, job):
    diag = {"experiment": EXPERIMENT, "round": rnd, "list_index": li, "job": job, "pid": os.getpid(), "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    try:
        with as_d09(), R.instrumented(diag), policy_tap(diag):
            PI.worker(rnd, li, job)
    finally:
        diag["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        R._write_sidecar(diag, OUT / f"round{rnd}", job)


def spawn_for(rnd):
    def spawn(cmd, log):
        import subprocess
        import p1a_pilot as PP
        env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")}   # workers call no model
        env.update({**PP.RUN.DEFS["resources"]["env"], "PYTHONPATH": str(ROOT)})
        if "left_s" in PP.SPAWN_ENV:
            env["P1A_DEADLINE_EPOCH"] = str(time.time() + PP.SPAWN_ENV["left_s"] - PP.END_MARGIN_S)
        return subprocess.Popen([cmd[0], str(HERE / "p1b_d09.py"), "worker", str(rnd), str(cmd[4]), str(PI.CURRENT["job"])],
                                stdout=log, stderr=subprocess.STDOUT, cwd=ROOT, env=env)
    return spawn


def launch(rnd, cap_h):
    with as_d09():
        return PI.launch_round(rnd, cap_h, spawn=spawn_for(rnd), stage=OUT)


def preflight():
    """P1a's preflight (GPU idle, power, checkpoint, simulator dependencies, its tests), the P1b tests and this
    diagnostic's tests."""
    import subprocess
    import p1a_pilot as PP
    pf = {"p1a": PP.preflight(), "p1b_tests": PI.p1b_tests()}
    env = {k: v for k, v in os.environ.items() if k not in ("CLAUDE_CODE_MESSAGING_TOKEN", "ANTHROPIC_API_KEY")}
    r = subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q", "-rs", D09_TESTS], cwd=ROOT,
                       capture_output=True, text=True, timeout=1800, env={**env, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": "."})
    tail = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""
    pf["d09_tests"] = {"rc": r.returncode, "summary": tail, "ok": r.returncode == 0 and "passed" in tail and "failed" not in tail and "skipped" not in tail}
    pf["ok"] = bool(pf["p1a"]["ok"] and pf["p1b_tests"]["ok"] and pf["d09_tests"]["ok"])
    return pf


def stops(rows):
    """A genuine stop in a capture's rows (safety, incident, infrastructure, integrity): the production rule."""
    return PI.stop_rules(rows, None, None, 0)["stop"]


def capture():
    """The ten captures, in order. A capture whose refusal is not reproduced is recorded and the diagnostic goes on;
    a genuine stop (safety, infrastructure, the cap reserve) ends it."""
    import p1a_pilot as PP
    g = go_check(starting=True)
    if not g["ok"]:
        sys.exit(f"not authorized: {g['why']}")
    OUT.mkdir(parents=True, exist_ok=True)
    pf = preflight()
    (OUT / "preflight.json").write_text(json.dumps(pf, indent=1, default=str) + "\n")
    if not pf["ok"]:
        sys.exit(f"preflight failed: see {OUT / 'preflight.json'}")
    _consume("start", g["go_sha256"], code_sha256=impl_hashes())
    ends, outcome = {}, "complete"
    for rnd in ROUNDS:
        PI.CURRENT.clear()
        end = ends[rnd] = launch(rnd, g["cap_h"])
        rows = PP.rows(OUT / f"round{rnd}")
        print("D09", rnd, end, flush=True)
        if stops(rows) or not rows or not (end == "complete" or end.startswith("incomplete")):
            outcome = f"stopped at {rnd}: {stops(rows) or end}"
            break
    _consume("end", g["go_sha256"], outcome=outcome, launcher_ends=ends, gpu_worker_hours=PI.gpu_used_h(OUT))
    print("D09 END", outcome, flush=True)


def main(argv):
    cmd = argv[1] if len(argv) > 1 else "status"
    if cmd == "worker":
        worker(argv[2], int(argv[3]), int(argv[4]))
    elif cmd == "status":
        print(json.dumps({"go": go_check(), "consumed": consumption()}, indent=1, default=str))
    elif cmd == "go-template":
        print(json.dumps(go_template(), indent=1))
    elif cmd == STEP:
        capture()
    else:
        sys.exit(f"unknown command {cmd!r}: status | go-template | capture")


if __name__ == "__main__":
    main(sys.argv)
