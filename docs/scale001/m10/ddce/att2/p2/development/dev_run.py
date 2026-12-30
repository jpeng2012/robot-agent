#!/usr/bin/env python3
"""ATT2-P2 development qualification under Amendment 1 (correction 1), on the qualified attempt-4 code path (turn 161).

  python3 dev_run.py preflight            the attempt-4 preflight plus this runner's CPU tests (no simulator)
  python3 dev_run.py launch               the 87 frozen F060 pairs, T only, one process per episode (needs GO_development.json)
  python3 dev_run.py worker LIST_INDEX JOB   one episode (robocasa interpreter; started by `launch` only)
  python3 dev_run.py gates                integrity gates over the development rows (CPU)
  python3 dev_run.py score                the frozen scorer over the development rows only (CPU)

Nothing here re-implements the experiment. The worker is `a4_run.worker` unchanged (deferred diagnosis, TT-P replays,
fidelity, references), with its authorization check and output directory redirected to this stage; the launcher is
`a4_run.Launcher` (one worker at a time, cap, GPU-memory stop, accounting), subclassed only to wait, unbilled, while
another workload holds the GPU; the gates are `a4_run.gates` (frozen NI/PS/DI/LG via `att2p2_run.stage0_gates`, G0-TT')
and the score is `att2p2_score.score` with the passed attempt-4 Stage 0 gates as Q0. Stage 0 and D0 rows are never read."""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent
P2 = HERE.parent
sys.path.insert(0, str(P2 / "attempt4"))
import a4_run as A  # noqa: E402  (qualified attempt-4 code, imported unchanged)

RUN = A.RUN
ROOT, ATT2 = A.ROOT, A.ATT2
GO = HERE / "GO_development.json"
OUT = ROOT / "out/att2p2_dev"
STAGE = OUT / "development"
STAGE0_GATES = P2 / "stage0_attempt4/a4_gates.json"                  # Q0: the passed attempt-4 gates (archived, pinned by the GO)
CAP_H_MAX = 5.5
GPU_WAIT_S = 60                                                         # between checks while another workload holds the GPU
GPU_CLEAR_CHECKS = 2                                                    # consecutive clear checks before an episode starts
DEV_TESTS = ("tests/test_m10_att2_p2_dev.py",)
DEV_CODE = ("docs/scale001/m10/ddce/att2/p2/development/dev_run.py",) + DEV_TESTS


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def keys():
    return RUN.DEFS["episodes"]["keys"]


def plan_jobs():
    return [("T", i, 1) for i in range(len(keys()))]                    # every pair once, in list order, one process each


def impl_hashes():
    return {**A.impl_hashes(), **{c: sha(ROOT / c) for c in DEV_CODE}}


# ------------------------------------------------------------------ authorization (never written here)
def go_check(worker=False):
    if not GO.exists():
        return {"ok": False, "why": ["no GO_development.json: development qualification is not authorized"]}
    g, why = json.loads(GO.read_text()), []
    if g.get("experiment") != "ATT2-P2-DEV":
        why.append("GO_development.json is not an ATT2-P2-DEV record")
    if g.get("frozen_sha256_file_sha256") != sha(ATT2 / "p2_frozen.sha256"):
        why.append("p2_frozen.sha256 differs")
    a = A.amendment_check()
    if not a["ok"]:
        why.append(a["why"])
    elif g.get("amendment_frozen_sha256") != a["sha256"]:
        why.append("the frozen Amendment 1 list differs from the authorized one")
    if not STAGE0_GATES.exists() or json.loads(STAGE0_GATES.read_text()).get("passed") is not True:
        why.append("the attempt-4 Stage 0 gates have not passed")
    elif g.get("stage0_gates_sha256") != sha(STAGE0_GATES):
        why.append("the Stage 0 gate file differs from the authorized one")
    if any((g.get("sha256") or {}).get(f) != h for f, h in impl_hashes().items()):
        why.append("code differs from the authorized hashes")
    run = STAGE / "RUN.json"
    if worker:
        if not run.exists() or "finished" in json.loads(run.read_text()):
            why.append("no development run in progress (workers are started by launch)")
    elif run.exists():
        why.append("development already ran (RUN.json exists): the GO is consumed")
    cap = g.get("hard_cap_gpu_worker_hours")
    if not isinstance(cap, (int, float)) or isinstance(cap, bool) or not 0 < cap <= CAP_H_MAX:
        why.append(f"no valid hard cap (0 < cap <= {CAP_H_MAX})")
    return {"ok": not why, "why": why, "cap_h": cap}


@contextmanager
def as_development():
    """Point the qualified attempt-4 code at this stage: authorization, output directory and job plan."""
    held = (A.go_check, A.STAGE, A.plan_jobs)
    A.go_check, A.STAGE, A.plan_jobs = go_check, STAGE, plan_jobs
    try:
        yield
    finally:
        A.go_check, A.STAGE, A.plan_jobs = held


def dev_tests():
    env = {k: v for k, v in os.environ.items() if k not in ("CLAUDE_CODE_MESSAGING_TOKEN", "ANTHROPIC_API_KEY")}
    r = subprocess.run([RUN.DEFS["resources"]["interpreter"], "-m", "pytest", "-p", "no:cacheprovider", "-q", "-rs", *DEV_TESTS],
                       cwd=ROOT, capture_output=True, text=True, timeout=1800, env={**env, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": "."})
    tail = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""
    return {"rc": r.returncode, "summary": tail, "ok": r.returncode == 0 and "passed" in tail and "failed" not in tail and "skipped" not in tail}


def preflight():
    pf = A.preflight()                                                  # frozen checks and host tests, a4 tests, GPU idle, no other simulator
    pf["dev_tests"] = dev_tests()
    pf["dev"] = {"stage0_gates_passed": STAGE0_GATES.exists() and json.loads(STAGE0_GATES.read_text()).get("passed") is True,
                 "pairs": len(keys()), "sha256": impl_hashes()}
    pf["ok"] = bool(pf["ok"] and pf["dev_tests"]["ok"] and pf["dev"]["stage0_gates_passed"] and pf["dev"]["pairs"] == 87)
    return pf


# ------------------------------------------------------------------ worker: the qualified attempt-4 worker, unchanged
def relabel(out, job):
    """The reused worker writes stage "stage0" into its rows; development rows are relabelled in place."""
    p = out / f"w{job:02d}_T.jsonl"
    if p.exists():
        rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
        for r in rows:
            r["stage"], r["worker"] = "development", "a4_run.worker (qualified in attempt 4, unchanged)"
        p.write_text("".join(json.dumps(r) + "\n" for r in rows))


def worker(li, job):
    with as_development():
        try:
            A.worker("T", li, 1, job)
        finally:                                                         # also on a safety stop (SystemExit 3) or infrastructure exit (4)
            relabel(STAGE, job)


# ------------------------------------------------------------------ launcher: attempt-4 accounting, yielding the GPU to other work
def foreign_compute_apps():
    r = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"], capture_output=True, text=True, timeout=30)
    return [x.strip() for x in r.stdout.splitlines() if x.strip()]     # called only between episodes: none of them is ours


class DevLauncher(A.Launcher):
    def __init__(self, cap_h, apps=foreign_compute_apps, **kw):
        super().__init__(cap_h, **kw)
        self.apps = apps
        self.run["gpu_waits"] = []

    def proc(self, mode, first, n):
        clear, t0, seen = 0, self.now(), None
        while clear < GPU_CLEAR_CHECKS:
            a = self.apps()
            clear = clear + 1 if not a else 0
            if a:
                seen = a
                print(f"waiting for the GPU before list index {first}: {a}", flush=True)
            if clear < GPU_CLEAR_CHECKS:
                self.sleep(GPU_WAIT_S if a else 5)
        if seen:
            self.run["gpu_waits"].append({"before": first, "seconds": self.now() - t0, "apps": seen})
        return super().proc(mode, first, n)


def spawn(cmd, log):
    """`a4_run.Launcher` builds an a4_run worker command; run this runner's worker for the same list index instead."""
    _, _, _, mode, first, n, job = cmd[:7]
    assert mode == "T" and n == "1", cmd
    return subprocess.Popen([cmd[0], str(HERE / "dev_run.py"), "worker", first, job], stdout=log, stderr=subprocess.STDOUT, cwd=ROOT,
                            env={**os.environ, **RUN.DEFS["resources"]["env"], "PYTHONPATH": str(ROOT)})


def launch():
    g = go_check()
    if not g["ok"]:
        sys.exit(f"not authorized: {g['why']}")
    pf = preflight()
    STAGE.mkdir(parents=True, exist_ok=True)
    (STAGE / "preflight.json").write_text(json.dumps(pf, indent=1, default=str) + "\n")
    if not pf["ok"]:
        sys.exit(f"preflight failed: see {STAGE / 'preflight.json'}")
    with as_development():
        L = DevLauncher(g["cap_h"], stage=STAGE, spawn=spawn, budget_before_h=g["cap_h"])
        L.run.update({"head": RUN.head(), "started": time.strftime("%Y-%m-%d %H:%M:%S"), "stage": "development"})
        L.save()
        end = L.execute(lambda: {"no exercise condition in development": True})
    print("END:", end, flush=True)


# ------------------------------------------------------------------ gates and score (CPU)
def gates():
    """`a4_run.gates` over the development rows: its frozen part reads <OUT>/stage0, so a temporary link named stage0
    points at this stage. TT-N has no U1 here and is empty by design."""
    with tempfile.TemporaryDirectory() as tmp, as_development():
        link = Path(tmp) / "stage0"
        link.symlink_to(STAGE, target_is_directory=True)
        g = A.gates(link)
    out = STAGE / "dev_gates.json"
    (STAGE / "a4_gates.json").rename(out)
    return json.loads(out.read_text())


def rows():
    return [json.loads(x) for f in sorted(STAGE.glob("w*_T.jsonl")) for x in f.read_text().splitlines() if x.strip()]


def score():
    import att2p2_score as S
    rs = rows()
    assert rs and all(r.get("stage") == "development" for r in rs), "scoring reads development rows only"
    res = S.score([tr for r in rs for tr in r.get("traces", [])], json.loads(STAGE0_GATES.read_text()))
    (STAGE / "score.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    return res


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["preflight"]:
        print(json.dumps(preflight(), indent=1, default=str))
    elif a[:1] == ["launch"]:
        launch()
    elif a[:1] == ["worker"] and len(a) == 3:
        worker(int(a[1]), int(a[2]))
    elif a[:1] == ["gates"]:
        print(json.dumps({k: v for k, v in gates().items() if k != "fidelity"}, indent=1, default=str))
    elif a[:1] == ["score"]:
        print(json.dumps(score()["qualification"], indent=1))
    else:
        sys.exit(__doc__)
