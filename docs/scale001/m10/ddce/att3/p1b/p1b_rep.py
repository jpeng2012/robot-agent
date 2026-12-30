"""ATT3-P1b-REP: cross-process repeatability diagnostic of the export capture (P1B_REP_DIAGNOSTIC.md). Development
cases only; no agent, no artifact, no intervention, no paid call. Needs the user's GO_p1b_rep.json.

Why: Q0 attempt 1 stopped because the re-captured decision estimate of D01 differed from P1a's archive by 7.3 mrad
(P1B_Q0_STOP_REPORT.md). This diagnostic measures how far two independent fresh-process captures of each development
refusal differ from the archive and from each other, so that an archive-equivalence criterion can be set from
measurements.

Steps, in order, each at most once under one GO (its own consumption log, its own output directory):
  capture_a  round repa: the 15 development cases, one fresh worker process per case
  capture_b  round repb: the same 15 cases again, fresh processes

Each worker runs `p1b_pilot.worker` in export mode unchanged (the P1a episode, the deferred phase, the capture at S,
the decision view and the snapshot), pointed at this directory by module globals in its own process (`as_rep`, the
technique of p1b_q0.as_q0). Two differences from the production export, both in the diagnostic process only:
  1. EXPORT_TOL is set to infinity, so the archive mismatch, which is the measured quantity here, neither stops the
     round nor withholds the snapshot. The row's `archive_match` is therefore NOT the production criterion; the
     archive comparison is offline (p1b_rep_analysis). Every other stop rule (safety stop, incident, infrastructure,
     unsafe run, GPU reserve) is the launcher's, unchanged.
  2. Read-only simulator-truth instrumentation, written to a separate sidecar w<job>_DIAG.json.gz that no view, agent
     or scoring code reads: the post-reset state hash and true poses (initial scene), every deployed step's action and
     physics digest (StepRecorder's own records), and at S the true poses, contacts, the snapshot's per-part digests
     and the truth-based goals. The truth readers are the ones the probe already calls at S (array reads only).
Simulator truth is used only offline, to tell perception variation at an equal physical state from trajectory
divergence before the refusal.

Not readable by any session (p1b_session.READABLE): designer-only."""
import contextlib
import gzip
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

ROOT = PI.ROOT
EXPERIMENT = "ATT3-P1B-REP"
GO = HERE / "GO_p1b_rep.json"                                           # the user's authorization record
DESIGN = HERE / "P1B_REP_DIAGNOSTIC.md"
OUT = ROOT / "out/att3p1b_rep"                                          # separate from Q0's and the core's directories
CONSUMED = OUT / "GO_CONSUMED.jsonl"
CAP_H_MAX = 1.0                                                         # the user's hard cap (expected 0.5 h), apart from Q0 and core
WORKERS = 1
STEPS = ("capture_a", "capture_b")
PREVIOUS = {"capture_b": "capture_a"}
ROUNDS = {"repa": "capture_a", "repb": "capture_b"}
REP_CODE = ["docs/scale001/m10/ddce/att3/p1b/p1b_rep.py"]
REP_TESTS = "tests/test_m10_att3_p1b_rep.py"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def impl_hashes():
    """The core's pinned files (the export path the diagnostic runs) and this driver."""
    return {**PI.impl_hashes(), **{c: sha(ROOT / c) for c in REP_CODE}}


def dev_panel():
    return PI.panels()["panels"]["development"]


# ------------------------------------------------------------------ authorization
def consumption(path=None):
    path = Path(path or CONSUMED)
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def lifecycle(step, go_sha, scope, rows, starting):
    """Why `step` may not start (`starting`) or may not be running under the GO `go_sha`. Pure; tested."""
    if step not in STEPS:
        return [f"unknown diagnostic step {step!r}"]
    if not isinstance(scope, (list, tuple)) or list(scope) != ["rep"]:
        return [f"the GO's scope must be exactly ['rep'], not {scope!r}"]
    mine = [r for r in rows if r.get("step") == step]
    why = []
    if any(r.get("event") == "end" for r in mine):
        why.append(f"diagnostic step {step!r} has ended: a step never runs twice")
    if starting:
        if mine:
            why.append(f"diagnostic step {step!r} was already started: consumed")
        prev = PREVIOUS.get(step)
        if prev and not any(r.get("step") == prev and r.get("event") == "end" and r.get("outcome") == "complete" for r in rows):
            why.append(f"diagnostic step {prev!r} has not ended complete")
    elif not any(r.get("event") == "start" and r.get("go_sha256") == go_sha for r in mine):
        why.append(f"diagnostic step {step!r} is not running under this GO")
    return why


def go_check(step=None, starting=False):
    """Why the diagnostic may not run. It is neither a Q0 GO nor a core GO (each checks its own experiment)."""
    if not GO.exists():
        return {"ok": False, "why": ["no GO_p1b_rep.json: the diagnostic is not authorized"]}
    g, why = json.loads(GO.read_text()), []
    if g.get("experiment") != EXPERIMENT:
        why.append(f"GO_p1b_rep.json is not an {EXPERIMENT} record")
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
    if sorted(g.get("cases") or []) != sorted(e["key"] for e in dev_panel()):
        why.append("the cases must be exactly the 15 development cases")
    if step is not None:
        why += lifecycle(step, sha(GO), g.get("scope"), consumption(), starting)
    return {"ok": not why, "why": why, "cap_h": cap, "go_sha256": sha(GO)}


def go_template():
    return {"experiment": EXPERIMENT, "scope": ["rep"], "hard_cap_gpu_worker_hours": CAP_H_MAX, "workers": WORKERS, "api_usd": 0,
            "cases": sorted(e["key"] for e in dev_panel()), "design_sha256": sha(DESIGN), "sha256": impl_hashes(),
            "note": "development cases only; two fresh-process captures per case; no agent, artifact or paid call; separate from Q0 and core caps"}


def _consume(event, step, go_sha, **kw):
    CONSUMED.parent.mkdir(parents=True, exist_ok=True)
    with open(CONSUMED, "a") as f:
        f.write(json.dumps({"event": event, "step": step, "go_sha256": go_sha, "t": time.strftime("%Y-%m-%d %H:%M:%S"), **kw}, default=str) + "\n")


# ------------------------------------------------------------------ the production export, pointed at the diagnostic
def phase_of(rnd):
    if str(rnd) not in ROUNDS:
        raise ValueError(f"not a diagnostic round: {rnd!r}")
    return "export"


def plan_jobs(rnd, stage=None):
    phase_of(rnd)
    return [("export", e["list_index"], k) for k, e in enumerate(dev_panel())]


def artifacts_of(rnd):
    return []


def worker_gate(rnd):
    """A diagnostic worker's authorization before it reads a case: a diagnostic round, the GO verifies and the step
    runs under it, the round is in progress."""
    if str(rnd) not in ROUNDS:
        sys.exit(f"not authorized: {rnd!r} is not a diagnostic round")
    g = go_check(step=ROUNDS[str(rnd)])
    if not g["ok"]:
        sys.exit(f"not authorized: {g['why']}")
    run_f = OUT / f"round{rnd}" / "RUN.json"
    if not run_f.exists():
        sys.exit("not authorized: no diagnostic round in progress (workers are started by the launcher)")
    if json.loads(run_f.read_text()).get("finished"):
        sys.exit(f"diagnostic round {rnd} has finished: no worker starts after its end")
    return []


@contextlib.contextmanager
def as_rep(worker=False):
    """p1b_pilot's worker and launcher pointed at this directory, jobs and gate; in a worker also EXPORT_TOL = inf."""
    new = {"OUT": OUT, "worker_gate": worker_gate, "plan_jobs": plan_jobs, "artifacts_of": artifacts_of, "phase_of": phase_of}
    if worker:
        new["EXPORT_TOL"] = float("inf")
    held = {k: getattr(PI, k) for k in new}
    for k, v in new.items():
        setattr(PI, k, v)
    try:
        yield
    finally:
        for k, v in held.items():
            setattr(PI, k, v)


def _truth(B, sim, t):
    return {o: [float(v) for v in p] for o, p in B.truth(sim, t).items()}


@contextlib.contextmanager
def _safe(diag, what):
    """Instrumentation never changes the run: a recording error is recorded, never raised into the production path."""
    try:
        yield
    except Exception as e:  # noqa: BLE001
        diag.setdefault("instrumentation_errors", []).append(f"{what}: {type(e).__name__}: {e}"[:300])


@contextlib.contextmanager
def instrumented(diag):
    """Read-only truth recording in this process (restored after). Hooks: the backend factory (to know B), the reset
    (post-reset state hash and true poses), the StepRecorder (its own per-step actions and physics digests) and the
    capture environment (truth, contacts, per-part digests and truth goals at S)."""
    import p1a_pilot as PP
    A, BR = PP.A, PP.BR
    mk0, rec0, env0 = A.make_backend, A.StepRecorder, BR.Env
    held_reset = []

    def make_backend():
        B = mk0()
        F52 = B.W59.F52
        reset0 = F52.reset
        held_reset.append((F52, reset0))

        def reset(sim, t, *a, **kw):
            r0 = reset0(sim, t, *a, **kw)
            diag["n_resets"] = diag.get("n_resets", 0) + 1
            if "reset" not in diag:                                     # the episode's reset (any later one is only counted)
                with _safe(diag, "reset"):
                    diag["reset"] = {"valid": bool(r0.get("valid")), "state_hash": r0.get("state_hash"), "truth": _truth(B, sim, t),
                                     "physics_digest": B.physics_digest(sim)}
            return r0
        F52.reset = reset
        diag["_B"] = B
        return B

    class Rec(rec0):
        def __init__(self, sim, digest):
            super().__init__(sim, digest)
            diag["_rec"] = self

    class Env(env0):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            rec = diag.get("_rec")
            with _safe(diag, "at_S"):
                diag["at_S"] = {"capture_index": self.k, "truth": {o: [float(v) for v in p] for o, p in self.at.items()},
                                "contacts": [list(c) for c in (self.S.contacts or [])], "hash": self.S.hash,
                                "parts": {k: v for k, v in self.S.parts.items() if not k.startswith("root:")},
                                "goals_S": self.goals_S, "deployed_steps_at_S": len(rec.digests) if rec is not None else None}

    A.make_backend, A.StepRecorder, BR.Env = make_backend, Rec, Env
    try:
        yield
    finally:
        A.make_backend, A.StepRecorder, BR.Env = mk0, rec0, env0
        for F52, reset0 in held_reset:
            F52.reset = reset0


def sidecar(stage, job):
    return Path(stage) / f"w{job:02d}_DIAG.json.gz"


def _write_sidecar(diag, stage, job):
    """Into an existing round directory only (a worker refused before any round exists writes nothing)."""
    if not Path(stage).is_dir():
        return
    rec = diag.pop("_rec", None)
    diag.pop("_B", None)
    if rec is not None:
        diag["steps"] = {"actions": rec.actions, "digests": rec.digests, "counts": dict(rec.counts)}
    with gzip.open(sidecar(stage, job), "wt") as f:
        json.dump(diag, f, default=str)


def worker(rnd, li, job):
    diag = {"experiment": EXPERIMENT, "round": rnd, "list_index": li, "job": job, "export_tol": "inf (diagnostic: archive comparison offline)",
            "pid": os.getpid(), "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    try:
        with as_rep(worker=True), instrumented(diag):
            PI.worker(rnd, li, job)
    finally:
        diag["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        _write_sidecar(diag, OUT / f"round{rnd}", job)


def spawn_for(rnd):
    """p1b_pilot.spawn_for with this file as the worker entry point (workers call no model)."""
    def spawn(cmd, log):
        import subprocess
        import p1a_pilot as PP
        env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")}
        env.update({**PP.RUN.DEFS["resources"]["env"], "PYTHONPATH": str(ROOT)})
        if "left_s" in PP.SPAWN_ENV:
            env["P1A_DEADLINE_EPOCH"] = str(time.time() + PP.SPAWN_ENV["left_s"] - PP.END_MARGIN_S)
        return subprocess.Popen([cmd[0], str(HERE / "p1b_rep.py"), "worker", str(rnd), str(cmd[4]), str(PI.CURRENT["job"])],
                                stdout=log, stderr=subprocess.STDOUT, cwd=ROOT, env=env)
    return spawn


def launch(rnd, cap_h):
    with as_rep():
        return PI.launch_round(rnd, cap_h, spawn=spawn_for(rnd), stage=OUT)


def preflight():
    """P1a's preflight (GPU idle, power, checkpoint, simulator dependencies, its tests), the P1b tests and this
    diagnostic's tests."""
    import subprocess
    import p1a_pilot as PP
    pf = {"p1a": PP.preflight(), "p1b_tests": PI.p1b_tests()}
    env = {k: v for k, v in os.environ.items() if k not in ("CLAUDE_CODE_MESSAGING_TOKEN", "ANTHROPIC_API_KEY")}
    r = subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q", "-rs", REP_TESTS], cwd=ROOT,
                       capture_output=True, text=True, timeout=1800, env={**env, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": "."})
    tail = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""
    pf["rep_tests"] = {"rc": r.returncode, "summary": tail, "ok": r.returncode == 0 and "passed" in tail and "failed" not in tail and "skipped" not in tail}
    pf["ok"] = bool(pf["p1a"]["ok"] and pf["p1b_tests"]["ok"] and pf["rep_tests"]["ok"])
    return pf


def check_capture(rows, end, stage):
    """A capture step is complete when the launcher ended complete and every development case has exactly one row
    with an export and a sidecar with the truth at S. Mismatches against the archive are measurements, not failures."""
    keys = [e["key"] for e in dev_panel()]
    got = [r.get("key") for r in rows]
    no_export = sorted(r.get("key") for r in rows if not (r.get("branches") or {}).get("export"))
    by_job = {r.get("job"): r.get("key") for r in rows}
    no_truth = []
    for j, k in sorted(by_job.items(), key=lambda x: str(x)):
        f = sidecar(stage, j)
        if not f.exists() or "at_S" not in json.loads(gzip.open(f, "rt").read()):
            no_truth.append(k)
    ok = end == "complete" and sorted(got) == sorted(keys) and not no_export and not no_truth
    return {"pass": ok, "launcher_end": end, "rows": len(rows), "missing": sorted(set(keys) - set(got)),
            "foreign_rows": sorted(set(got) - set(keys)), "no_export": no_export, "no_truth_at_S": no_truth}


def capture(step):
    import p1a_pilot as PP
    g = go_check(step=step, starting=True)
    if not g["ok"]:
        sys.exit(f"not authorized: {g['why']}")
    OUT.mkdir(parents=True, exist_ok=True)
    pf = preflight()
    (OUT / f"preflight_{step}.json").write_text(json.dumps(pf, indent=1, default=str) + "\n")
    if not pf["ok"]:
        sys.exit(f"preflight failed: see {OUT / f'preflight_{step}.json'}")
    _consume("start", step, g["go_sha256"], code_sha256=impl_hashes())
    rnd = {v: k for k, v in ROUNDS.items()}[step]
    PI.CURRENT.clear()
    end = launch(rnd, g["cap_h"])
    rows = PP.rows(OUT / f"round{rnd}")
    chk = check_capture(rows, end, OUT / f"round{rnd}")
    _consume("end", step, g["go_sha256"], outcome="complete" if chk["pass"] else "stopped", launcher_end=end, check=chk)
    print("REP", step.upper(), end, chk, flush=True)


def main(argv):
    cmd = argv[1] if len(argv) > 1 else "status"
    if cmd == "worker":
        worker(argv[2], int(argv[3]), int(argv[4]))
    elif cmd == "status":
        print(json.dumps({"go": go_check(), "consumed": consumption()}, indent=1, default=str))
    elif cmd == "go-template":
        print(json.dumps(go_template(), indent=1))
    elif cmd in STEPS:
        capture(cmd)
    else:
        sys.exit(f"unknown command {cmd!r}: status | go-template | capture_a | capture_b")


if __name__ == "__main__":
    main(sys.argv)
