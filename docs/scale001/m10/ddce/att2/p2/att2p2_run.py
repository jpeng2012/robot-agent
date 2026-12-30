#!/usr/bin/env python3
"""ATT2-P2 I6 (runner): preflight, authorization check, workers, launch with resource monitoring, Stage 0 gates,
scoring (P2_PROTOCOL.md §11, §13.1, §16, §17; frozen at 954852f).

  python3 att2p2_run.py preflight [--host-tests] [--out F]   static and storage checks (CPU; no simulator)
  python3 att2p2_run.py go-check STAGE                         is there a valid, unconsumed GO record for STAGE? (never writes one)
  python3 att2p2_run.py launch STAGE                           Stage 0 or development; refuses without preflight + GO
  python3 att2p2_run.py worker STAGE MODE OUT FIRST N          one shard (robocasa interpreter; started by `launch`)
  python3 att2p2_run.py stage0-gates                           G0-TT, NI, PS, DI, LG, HT and the exercise requirement
  python3 att2p2_run.py score STAGE                            the scorer on a finished run

STAGE: stage0 | development. MODE: T (stack + Tap + references) | U1 | U2 (untapped; Stage 0 only).
The GO record (GO.json next to this file) is written only on the user's written instruction. This file never writes
it. A finished run leaves RUN.json in its output directory; `launch` refuses a stage whose RUN.json exists (a new run
needs a new authorization). Infrastructure failures are recorded as such and never reported as scientific negatives."""
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ATT2 = HERE.parent
ROOT = ATT2.parents[4]
sys.path.insert(0, str(ATT2))
sys.path.insert(0, str(HERE))
DEFS = json.loads((ATT2 / "p2_definitions.json").read_text())
GO = HERE / "GO.json"
OUT = ROOT / "out/att2p2"
IMPL = ("att2p2_auth.py", "att2p2_state.py", "att2p2_probe.py", "att2p2_arms.py", "att2p2_reference.py", "att2p2_score.py", "att2p2_run.py")
GPU_FREE_MIN_MB = 1500                                                  # stop launching / stop workers below this free GPU memory
DISK_FREE_MIN_GB = 5.0


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------ preflight (§13.1)
def check_frozen():
    bad = []
    for line in (ATT2 / "p2_frozen.sha256").read_text().splitlines():
        h, name = line.split(None, 1)
        p = (ATT2 / name.strip()).resolve()
        if not p.exists() or sha(p) != h:
            bad.append(name.strip())
    return {"ok": not bad, "mismatch": bad}


def check_code():
    bad = [f for f, h in DEFS["deployed_code_sha256"].items() if not (ROOT / f).exists() or sha(ROOT / f) != h]
    return {"ok": not bad, "files": len(DEFS["deployed_code_sha256"]), "mismatch": bad}


def check_archives():
    bad = [f for f, h in DEFS["archives"].items() if not (ROOT / f).exists() or sha(ROOT / f) != h]
    return {"ok": not bad, "mismatch": bad}


def episodes():
    """The 87 F060 entries with full task dicts (§13.1): traces/v2/f060/episodes.json on the SSD, or the same file from
    the committed archive docs/v2_f060/results.tar.gz; either way its sha256 must be the frozen one. Returns (entries, keys, source)."""
    import tarfile
    p = ROOT / "traces/v2/f060/episodes.json"
    if p.exists():
        raw, src = p.read_bytes(), str(p)
    else:
        with tarfile.open(ROOT / "docs/v2_f060/results.tar.gz") as t:
            raw, src = t.extractfile("f060/episodes.json").read(), "docs/v2_f060/results.tar.gz:f060/episodes.json"
    if hashlib.sha256(raw).hexdigest() != DEFS["episodes"]["sha256"]:
        raise RuntimeError(f"episode list hash mismatch: {src}")
    eps = json.loads(raw)
    return eps, [f"{e['task']['id']}@{e['level']}" for e in eps], src


def check_episodes():
    eps, keys, src = episodes()
    ids = json.loads((ROOT / "docs/v2_f060/episodes.json").read_text())        # the committed id list (hash-pinned in p2_frozen.sha256)
    listed = [f"{e['id']}@{e['level']}" for e in ids["list"]]
    return {"ok": ids["sha256"] == DEFS["episodes"]["sha256"] and keys == listed == DEFS["episodes"]["keys"] and keys[:10] == DEFS["episodes"]["stage0"],
            "n": len(keys), "source": src}


def check_ssd():
    mount, link = DEFS["ssd"]["mount"], ROOT / "traces/v2"
    mounted = os.path.ismount(mount)
    target = os.path.realpath(link)
    return {"ok": bool(mounted and Path(target).is_dir() and target == DEFS["ssd"]["traces_v2_target"]), "mounted": mounted,
            "traces_v2_resolves": Path(target).is_dir(), "target": target}


def check_checkpoint():
    c = DEFS["checkpoint"]
    p = ROOT / c["path"]
    real = os.path.realpath(p)
    f = Path(real) / "model.safetensors"
    if not f.exists():
        return {"ok": False, "why": "checkpoint not reachable (SSD unmounted or path missing)", "path": str(p)}
    h = sha(f)
    return {"ok": h == c["model_safetensors_sha256"] and c["step_dir"] in real, "resolved": real, "sha256": h}


def check_interpreter():
    py = DEFS["resources"]["interpreter"]
    if not Path(py).exists():
        return {"ok": False, "why": "interpreter missing"}
    r = subprocess.run([py, "-c", "import mujoco, robosuite, numpy; print(mujoco.__version__, robosuite.__version__)"],
                       capture_output=True, text=True, timeout=300, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    return {"ok": r.returncode == 0, "versions": r.stdout.strip(), "stderr_tail": r.stderr[-300:]}


def gpu():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30)
        used, total = (int(x) for x in r.stdout.strip().splitlines()[0].split(","))
        return {"used_mb": used, "total_mb": total, "free_mb": total - used}
    except Exception as e:                                              # no GPU tool: recorded, launch refuses
        return {"error": repr(e)[:200]}


def other_simulators():
    r = subprocess.run(["pgrep", "-af", r"v2_f0[0-9]*_(worker|study)\.py|att2p2_run\.py worker|scale001_"], capture_output=True, text=True)
    return [x for x in r.stdout.splitlines() if str(os.getpid()) not in x.split()[0]]


def check_resources():
    g = gpu()
    du = shutil.disk_usage(ROOT)
    others = other_simulators()
    return {"ok": "error" not in g and g.get("free_mb", 0) >= GPU_FREE_MIN_MB * DEFS["resources"]["max_policy_workers"] and du.free / 1e9 >= DISK_FREE_MIN_GB and not others,
            "gpu": g, "disk_free_gb": du.free / 1e9, "other_simulator_processes": others}


def host_tests():
    """G0-HT: tests/test_v2_f060.py under the robocasa interpreter on CPU: all pass, none skipped; and the P2 CPU tests."""
    out = {}
    r = subprocess.run([DEFS["resources"]["interpreter"], "-m", "pytest", "-p", "no:cacheprovider", "-q", "-rs", "tests/test_v2_f060.py"],
                       cwd=ROOT, capture_output=True, text=True, timeout=3600, env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": "."})
    tail = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""
    out["v2_f060"] = {"rc": r.returncode, "summary": tail, "ok": r.returncode == 0 and "skipped" not in tail and "passed" in tail}
    env = {k: v for k, v in os.environ.items() if k not in ("CLAUDE_CODE_MESSAGING_TOKEN", "ANTHROPIC_API_KEY")}
    r = subprocess.run([DEFS["resources"]["interpreter"], "-m", "pytest", "-p", "no:cacheprovider", "-q", "tests/test_m10_att2_p2.py"],     # needs numpy (.venv has none)
                       cwd=ROOT, capture_output=True, text=True, timeout=1800, env={**env, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": "."})
    tail = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""
    out["p2_cpu"] = {"rc": r.returncode, "summary": tail, "ok": r.returncode == 0 and "passed" in tail and "failed" not in tail}
    out["ok"] = out["v2_f060"]["ok"] and out["p2_cpu"]["ok"]
    return out


def preflight(host=False):
    checks = {"frozen": check_frozen(), "deployed_code": check_code(), "archives": check_archives(), "episodes": check_episodes(),
              "ssd": check_ssd(), "checkpoint": check_checkpoint(), "interpreter": check_interpreter(), "resources": check_resources(),
              "implementation_sha256": {f: sha(HERE / f) for f in IMPL}}
    if host:
        checks["host_tests"] = host_tests()
    checks["ok"] = all(v.get("ok") for k, v in checks.items() if isinstance(v, dict) and "ok" in v) and (not host or checks["host_tests"]["ok"])
    checks["host_tests_run"] = host
    return checks


# ------------------------------------------------------------------ authorization (never written here)
def head():
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def go_check(stage, worker=False):
    """`worker=True`: a shard started by `launch` (its RUN.json exists and is not finished)."""
    if not GO.exists():
        return {"ok": False, "why": "no GO.json: execution is not authorized"}
    g = json.loads(GO.read_text())
    why = []
    if g.get("experiment") != "ATT2-P2" or stage not in (g.get("stages") or []):
        why.append(f"GO.json does not authorize ATT2-P2 {stage}")
    if g.get("frozen_sha256_file_sha256") != sha(ATT2 / "p2_frozen.sha256"):
        why.append("p2_frozen.sha256 differs from the authorized one")
    impl = g.get("implementation_sha256") or {}
    if any(impl.get(f) != sha(HERE / f) for f in IMPL):
        why.append("implementation differs from the authorized one")
    run = OUT / stage / "RUN.json"
    if worker:
        if not run.exists() or "finished" in json.loads(run.read_text()):
            why.append(f"no {stage} run in progress (workers are started by launch)")
    elif run.exists():
        why.append(f"{stage} already ran (RUN.json exists): a new run needs a new authorization")
    v = g.get("gpu_worker_hours")
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:   # R147-F9: the budget is enforced
        why.append("GO.json has no positive gpu_worker_hours")
    return {"ok": not why, "why": why, "gpu_worker_hours": g.get("gpu_worker_hours")}


# ------------------------------------------------------------------ worker
def _seed_all(s):
    import numpy as np
    np.random.seed(s)
    random.seed(s)
    t = sys.modules.get("torch")
    if t is not None:
        t.manual_seed(s)


def worker(stage, mode, out, first, n):
    g = go_check(stage, worker=True)
    assert g["ok"], g
    import att2p2_probe as P
    import att2p2_reference as R
    B = P.RealBackend()
    eps = episodes()[0][first:first + n]
    out = Path(out)
    done = {json.loads(x)["key"] for x in out.read_text().splitlines() if x.strip()} if out.exists() else set()
    ctl_a, ctl_b, switch, pol = B.H._controllers(str(out), False)     # as F060: the policy server log is <out>.server.log
    sa, sb, _, _ = B.H._controllers(str(out), True)
    sims = {}
    with open(out, "a") as f:
        for e in eps:
            t, key = e["task"], f"{e['task']['id']}@{e['level']}"
            if key in done:
                continue
            t0 = time.time()
            sim = B.W55._sim_for(t, sims)
            ctl_a.seed = t["seed"] * 100                                # the F060 controller seeding
            ctl_a.cnt["n"] = 0
            _seed_all(t["seed"])                                        # matched randomness across T, U1 and U2
            row = {"key": key, "task": t["id"], "seed": t["seed"], "level": e["level"], "mode": mode, "stage": stage}
            if mode == "T":
                stack = P.Stack(B, DEFS, e["level"], key, t, ctl=(ctl_a, ctl_b, switch), di_attempts=True)
                tap = B.F60.Tap(sim, t)
                stop = refused = None
                with tap.installed():
                    stack.install(stack.current_below())
                    try:
                        rec = B.W59.run(sim, t, f"safe@{e['level']}", ctl_a, ctl_b, switch)
                    except P.SafetyStop as x:
                        stop, rec = str(x), None
                    except P.auth.Refused as x:                         # R147-N5: a deployed move refused by the gate
                        refused, rec = str(x), None
                    finally:
                        stack.uninstall()
                if stop is None and rec is not None:
                    stack.record_check(rec)
                if stop is None and refused is None and stack.m is not None:   # no references after a refused deployed move (N5)
                    try:
                        R.build(B, stack, tap, rec, (sa, sb), t, DEFS)
                    except P.SafetyStop as x:
                        stop = str(x)
                    except Exception as x:                              # reference infrastructure failure: recorded per trace
                        for tr in stack.traces:
                            tr["privileged"].setdefault("reference", {"status": "infrastructure", "why": repr(x)[:300], "label": ["unavailable"], "core": "unavailable"})
                row.update({"episode": _episode(rec), "traces": stack.traces, "events": stack.events, "auth_log": stack.reg.log, "safety_stop": stop})
                if refused is not None:
                    row["infrastructure"] = f"deployed move refused by the authorization gate: {refused}"
            else:
                rec = B.W59.run(sim, t, f"safe@{e['level']}", ctl_a, ctl_b, switch)
                row["episode"] = _episode(rec)
            row["seconds"] = time.time() - t0
            f.write(json.dumps(row, default=_jsonable) + "\n")
            f.flush()
            print(key, mode, (row["episode"] or {}).get("end"), len(row.get("traces", [])), round(row["seconds"]), flush=True)
            if row.get("safety_stop"):
                print("SAFETY STOP:", row["safety_stop"], flush=True)
                sys.exit(3)
            if row.get("infrastructure"):
                print("GATE REFUSED A DEPLOYED MOVE:", row["infrastructure"], flush=True)
                sys.exit(4)
    if pol is not None:
        pol.close()


def _jsonable(x):
    try:
        import numpy as np
        if isinstance(x, np.generic):
            return x.item()
        if isinstance(x, np.ndarray):
            return x.tolist()
    except ImportError:
        pass
    return repr(x)


def _episode(rec):
    """The deployed loop's own record (untapped logging; the comparator of G0-TT reads it)."""
    if rec is None:
        return None
    return json.loads(json.dumps({k: rec.get(k) for k in ("valid", "end", "steps", "complete", "replans", "plans", "moves", "refusals", "looks", "views", "event")}, default=_jsonable))


# ------------------------------------------------------------------ launch (3 workers, 45 s stagger, resource monitor)
def shards(stage):
    keys = DEFS["episodes"]["stage0"] if stage == "stage0" else DEFS["episodes"]["keys"]
    n = len(keys)
    if stage == "stage0":
        return [("T", 0, n), ("U1", 0, n), ("U2", 0, n)]
    k = -(-n // 3)
    return [("T", w * k, min(k, n - w * k)) for w in range(3)]


def launch(stage, extend_to=None):
    pf = preflight(host=True)
    (OUT / stage).mkdir(parents=True, exist_ok=True)
    (OUT / stage / "preflight.json").write_text(json.dumps(pf, indent=1, default=str) + "\n")
    if not pf["ok"]:
        sys.exit(f"preflight failed: see {OUT / stage / 'preflight.json'}")
    g = go_check(stage)
    if not g["ok"]:
        sys.exit(f"not authorized: {g['why']}")
    if stage != "stage0":                                               # R147-N4: development needs passed Stage 0 gates
        s0 = OUT / "stage0/stage0_gates.json"
        if not s0.exists() or json.loads(s0.read_text()).get("passed") is not True:
            sys.exit("Stage 0 gates have not passed (stage0/stage0_gates.json)")
    env = {**os.environ, **DEFS["resources"]["env"]}
    py, procs, started = DEFS["resources"]["interpreter"], [], []
    jobs = shards(stage)
    if extend_to:                                                       # Stage 0 exercise requirement: continue in list order
        jobs = [(m, 0, int(extend_to)) for m, _, _ in jobs]
    run = {"stage": stage, "head": head(), "started": time.strftime("%Y-%m-%d %H:%M:%S"), "jobs": jobs, "preflight_ok": True, "go": g}
    (OUT / stage / "RUN.json").write_text(json.dumps(run, indent=1, default=str) + "\n")
    cap, ended = g["gpu_worker_hours"] * 3600, {}

    def used():                                                         # worker-seconds from each Popen to its end (stagger included)
        now = time.time()
        for w, p in enumerate(procs):
            if p.poll() is not None and w not in ended:
                ended[w] = now
        return sum(ended.get(w, now) - t for w, t in enumerate(started))
    for w, (mode, first, n) in enumerate(jobs):
        g1 = gpu()
        if "error" in g1 or g1["free_mb"] < GPU_FREE_MIN_MB:
            _stop(procs, f"GPU memory before worker {w}: {g1}", run, stage)
        log = open(OUT / stage / f"w{w}_{mode}.log", "a")
        started.append(time.time())
        procs.append(subprocess.Popen([py, str(HERE / "att2p2_run.py"), "worker", stage, mode, str(OUT / stage / f"w{w}_{mode}.jsonl"), str(first), str(n)],
                                      cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT))
        time.sleep(DEFS["resources"]["policy_server_stagger_s"])
        if used() > cap:
            _stop(procs, "authorized GPU-worker-hours reached", run, stage)
    with open(OUT / stage / "monitor.jsonl", "a") as mon:
        while any(p.poll() is None for p in procs):
            g2, du, u = gpu(), shutil.disk_usage(ROOT), used()
            mon.write(json.dumps({"t": time.time(), "gpu": g2, "disk_free_gb": du.free / 1e9, "alive": [p.poll() is None for p in procs], "worker_seconds": u}) + "\n")
            mon.flush()
            if "error" not in g2 and g2["free_mb"] < 300:
                _stop(procs, f"GPU memory nearly exhausted: {g2}", run, stage)
            if du.free / 1e9 < DISK_FREE_MIN_GB:
                _stop(procs, f"disk free below {DISK_FREE_MIN_GB} GB", run, stage)
            if u > cap:
                _stop(procs, "authorized GPU-worker-hours reached", run, stage)
            if any(p.poll() == 3 for p in procs):
                _stop(procs, "a worker raised a safety stop", run, stage)
            if any(p.poll() == 4 for p in procs):
                _stop(procs, "the authorization gate refused a deployed move", run, stage)
            time.sleep(30)
    run.update({"finished": time.strftime("%Y-%m-%d %H:%M:%S"), "returncodes": [p.returncode for p in procs]})
    (OUT / stage / "RUN.json").write_text(json.dumps(run, indent=1, default=str) + "\n")


def _stop(procs, why, run=None, stage=None):
    for p in procs:
        if p.poll() is None:
            p.terminate()
    for p in procs:
        try:
            p.wait(timeout=60)
        except subprocess.TimeoutExpired:
            p.kill()
    if run is not None:                                                 # R147-N3: the stop is recorded in RUN.json
        run.update({"finished": time.strftime("%Y-%m-%d %H:%M:%S"), "stopped": why, "returncodes": [p.poll() for p in procs]})
        (OUT / stage / "RUN.json").write_text(json.dumps(run, indent=1, default=str) + "\n")
    sys.exit(f"stopped: {why}")


# ------------------------------------------------------------------ Stage 0 gates (§11)
def _rows(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()] if Path(path).exists() else []


MOVE_IN = ("object", "candidate", "buffer", "decided_on", "name", "harness_aim_error_m", "harness_aimed_at", "wrong_object")   # decided before the executor runs
TIMING = ("seconds", "planning_s")


def _decisions(ep):
    """The deployed loop's decisions from its own record, in time order (untapped: nothing is added to U1/U2).
    Order key: looks by observer look index; a move after the look it was decided on (`decided_on.look`), its inputs
    before its executor outcome; the first plan after the first look group; a replan after the look group that follows
    the decision look of its last executed move (`replan.after_moves`). Timing fields are not compared."""
    looks = sorted(next(iter((ep.get("looks") or {"x": []}).values()), []), key=lambda x: x.get("index", -1))

    def group_end(after):
        later = [x for x in looks if x.get("index", -1) > after]
        if not later:
            return after
        first = later[0]["index"]
        nxt = [x["index"] for x in later[1:2] if x.get("after_overview")]
        return nxt[0] if nxt else first
    moves = ep.get("moves") or []
    mlook = [(m.get("decided_on") or {}).get("look", -1) for m in moves]
    ev = [((x.get("index", -1), 0, k), "look", {k2: v for k2, v in x.items() if k2 not in TIMING}) for k, x in enumerate(looks)]
    for k, p in enumerate(ep.get("plans") or []):
        a = (p.get("replan") or {}).get("after_moves")
        at = group_end(-1) if a is None else group_end(mlook[a - 1] if 0 < a <= len(mlook) else -1)
        ev.append(((at, 1, k), "plan", {k2: v for k2, v in p.items() if k2 not in TIMING}))
    for k, m in enumerate(moves):
        ev.append(((mlook[k], 2, k), "move_in", {k2: m.get(k2) for k2 in MOVE_IN}))
        ev.append(((mlook[k], 3, k), "move_out", {k2: v for k2, v in m.items() if k2 not in MOVE_IN + TIMING}))
    ev.sort(key=lambda e: e[0])
    out = [(kind, json.dumps(x, sort_keys=True, default=str)) for _, kind, x in ev]
    out.append(("end", json.dumps({k: ep.get(k) for k in ("end", "steps", "replans", "views", "refusals")}, sort_keys=True, default=str)))
    return out


def first_divergence(a, b):
    for k, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return k, x[0]
    if len(a) != len(b):
        return min(len(a), len(b)), "length"
    return None, None


def _anchor(dec, n_plan):
    """Index of the n-th plan event in a decision list (1-based), else the end event."""
    seen = 0
    for k, (kind, _) in enumerate(dec):
        seen += kind == "plan"
        if kind == "plan" and seen == n_plan:
            return k
    return len(dec) - 1


def tt_compare(t_ep, u1_ep, u2_ep, anchor_plan=None):
    """G0-TT for one episode. A divergence is explained only when T vs U1 first diverges at an executor outcome (all
    earlier inputs identical) at index k and U1 vs U2 also first diverges at an executor outcome at an index <= k
    (the untapped run reproduces the variation no later). `anchor_plan`: the plan count after the first diagnosed refusal
    of T (the plan or end event that follows it); the episode is exercised when T and U1 agree through that event."""
    dt = _decisions(t_ep)
    k, kind = first_divergence(dt, _decisions(u1_ep))
    at = None if anchor_plan is None else _anchor(dt, anchor_plan)
    exercised = at is not None and (k is None or k > at)
    if k is None:
        return {"identical": True, "unexplained": False, "exercised": exercised, "anchor": at}
    k2, kind2 = first_divergence(_decisions(u1_ep), _decisions(u2_ep))
    explained = kind == "move_out" and kind2 == "move_out" and k2 is not None and k2 <= k
    return {"identical": False, "first_divergence": k, "kind": kind, "u1_u2_divergence": k2, "u1_u2_kind": kind2,
            "unexplained": not explained, "exercised": exercised, "anchor": at}


def stage0_gates():
    d = OUT / "stage0"
    rows = {m: {r["key"]: r for f in d.glob(f"w*_{m}.jsonl") for r in _rows(f)} for m in ("T", "U1", "U2")}
    run = json.loads((d / "RUN.json").read_text()) if (d / "RUN.json").exists() else {}
    launched = {m: [k for _, first, n in [j for j in run.get("jobs", []) if j[0] == m] for k in DEFS["episodes"]["keys"][first:first + n]] for m in ("T", "U1", "U2")}
    g = {"run": {"finished": "finished" in run, "stopped": run.get("stopped"), "returncodes": run.get("returncodes"),   # R147-F4: complete rows only
                 "missing": {m: [k for k in launched[m] if k not in rows[m]] for m in launched},
                 "extra": {m: [k for k in rows[m] if k not in launched[m]] for m in launched}}}
    g["run"]["passed"] = bool(run) and "finished" in run and not run.get("stopped") and bool(run.get("returncodes")) and \
        all(c == 0 for c in run["returncodes"]) and all(launched[m] for m in launched) and \
        not any(g["run"]["missing"].values()) and not any(g["run"]["extra"].values()) and launched["T"] == launched["U1"] == launched["U2"]
    keys = [k for k in DEFS["episodes"]["keys"] if k in rows["T"]]
    traces = [tr for k in keys for tr in rows["T"][k].get("traces", [])]
    refused = [tr for tr in traces if tr["kind"] == "refused_move"]
    def anchor(k):
        trs = rows["T"][k].get("traces") or []
        return trs[0].get("anchor_plan") if trs else None
    tt = {k: tt_compare(rows["T"][k]["episode"], rows["U1"][k]["episode"], rows["U2"][k]["episode"], anchor(k)) for k in keys if k in rows["U1"] and k in rows["U2"] and rows["T"][k].get("episode")}
    g["TT"] = {"episodes": len(tt), "unexplained": [k for k, v in tt.items() if v["unexplained"]],
               "exercised": [k for k, v in tt.items() if v["exercised"]], "detail": tt}
    g["TT"]["status"] = "failed" if g["TT"]["unexplained"] else ("passed" if g["TT"]["exercised"] else "untested")
    ni = [tr["gates"].get("ni", {}).get("passed") for tr in traces]
    g["NI"] = {"n": len(ni), "status": "untested" if not ni else ("passed" if all(ni) else "failed")}
    ps = [(tr["runtime"] or {}).get("p_same", {}) for tr in refused]
    g["PS"] = {"n": len(ps), "status": "untested" if not ps else ("passed" if all(p.get("reproduced") is True and p.get("equals_deployed_replan") in (None, True) for p in ps) else "failed")}
    di = [tr["gates"].get("di") for tr in refused if tr["gates"].get("di")]
    unauth = [k for k in keys if rows["T"][k].get("episode") and                   # every deployed move passed the gate: moves in the loop's own record == gate-executed moves
              len(rows["T"][k]["episode"].get("moves") or []) != sum(e.get("event") == "executed" for e in rows["T"][k].get("auth_log", []))]
    passes = [k for k in keys if any(e.get("event") == "pass_through" for e in rows["T"][k].get("events", []))]     # R147-F8
    g["DI"] = {"n": len(di), "untokened_dispatch_episodes": unauth, "pass_through_episodes": passes,
               "status": "failed" if unauth or passes or not all(x["all_refused"] and x["no_simulator_step"] for x in di) else ("passed" if di else "untested")}
    lg = [tr["gates"].get("lg", {}).get("passed") is True and (tr["gates"].get("lg_record") or {}).get("passed") is True
          for tr in traces if tr["gates"].get("lg")]                    # R147-N1: E0 against direct reads and against the loop's own record
    g["LG"] = {"n": len(lg), "status": "untested" if not lg else ("passed" if all(lg) else "failed")}
    pf = json.loads((d / "preflight.json").read_text()) if (d / "preflight.json").exists() else {}
    g["HT"] = {"status": "passed" if (pf.get("host_tests") or {}).get("ok") else ("untested" if not pf.get("host_tests_run") else "failed")}
    ex = {"terminal_refusal": any("terminal" in tr["caller"] for tr in refused),
          "replanned_refusal": any(tr["caller"] == "replan" for tr in refused),
          "p_relax_selects": any(((tr["runtime"] or {}).get("p_relax") or {}).get("plan", {}).get("action") == "SELECT" for tr in refused)}
    g["exercise"] = ex
    g["safety_stops"] = [k for k in keys if rows["T"][k].get("safety_stop")]
    g["infrastructure"] = [k for m in rows for k in rows[m] if rows[m][k].get("infrastructure")]
    g["passed"] = g["run"]["passed"] and all(g[x]["status"] == "passed" for x in ("TT", "NI", "PS", "DI", "LG", "HT")) and all(ex.values()) \
        and not g["safety_stops"] and not g["infrastructure"]
    g["episodes"] = keys
    (d / "stage0_gates.json").write_text(json.dumps(g, indent=1, default=str) + "\n")
    return g


def score_stage(stage):
    """The scorer on a finished authorized run: refuses without a GO record for the stage (§16)."""
    import att2p2_score as S
    assert GO.exists() and stage in (json.loads(GO.read_text()).get("stages") or []), "no GO.json authorizing this stage: nothing to score"
    assert json.loads(GO.read_text()).get("frozen_sha256_file_sha256") == sha(ATT2 / "p2_frozen.sha256"), "p2_frozen.sha256 differs from the authorized one"
    d = OUT / stage
    traces = [tr for f in sorted(d.glob("w*_T.jsonl")) for r in _rows(f) for tr in r.get("traces", [])]
    s0 = json.loads((OUT / "stage0/stage0_gates.json").read_text()) if (OUT / "stage0/stage0_gates.json").exists() else None
    res = S.score(traces, s0)
    (d / "score.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    return res


if __name__ == "__main__":
    cmd, a = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    if cmd == "preflight":
        r = preflight(host="--host-tests" in a)
        txt = json.dumps(r, indent=1, default=str)
        if "--out" in a:
            Path(a[a.index("--out") + 1]).write_text(txt + "\n")
        print(txt)
        sys.exit(0 if r["ok"] else 1)
    elif cmd == "go-check":
        r = go_check(a[0])
        print(json.dumps(r, indent=1))
        sys.exit(0 if r["ok"] else 1)
    elif cmd == "launch":
        launch(a[0], extend_to=a[1] if len(a) > 1 else None)
    elif cmd == "worker":
        worker(a[0], a[1], a[2], int(a[3]), int(a[4]))
    elif cmd == "stage0-gates":
        print(json.dumps(stage0_gates(), indent=1, default=str))
    elif cmd == "score":
        print(json.dumps(score_stage(a[0])["qualification"], indent=1))
    else:
        sys.exit(__doc__)
