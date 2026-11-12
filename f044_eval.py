#!/usr/bin/env python3
"""F044 paired frozen evaluation on the reserved scenes (evaluation-only, uncommitted; scratch only, no registered episode).

  uv run python f044_eval.py verify                 check the freeze (hashes, simulator revisions); runs nothing
  uv run python f044_eval.py run                    BOTH algorithms on every registered scene, one attempt each:
                                                      F043 frozen: grasp screen -> auto   (traces/f044_eval_v1/f043/)
                                                      F044 frozen: grasps -> auto44        (traces/f044/eval_v1_grasps, traces/f044/eval_v1_auto)
  uv run python f044_eval.py summary                paired funnel, 750-step and 1,050-step outcomes -> traces/f044_eval_v1/summary.json

`run` refuses unless traces/f044_eval_v1/registration.json matches the current files AND carries "approved": true
(set only after explicit user approval), and refuses to overwrite any existing result (one attempt per scene per algorithm).

Invoked by itself with --f043-worker (robocasa Python) it is the F043 wrapper: the UNCHANGED frozen Phase 1 screen and
f043_auto_worker.py with default settings; the only difference from f043_gen_worker.py is the folder of the grasp records.
"""
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "traces" / os.environ.get("F044_EVAL_DIR", "f044_eval_v1")      # the env overrides exist only for the dry run on a development scene
TAG = os.environ.get("F044_EVAL_TAG", "eval_v1")
P1DIR = f"traces/{OUT.name}/f043/phase1"
PY = os.environ.get("F038_ROBOCASA_PYTHON", "/home/jonathan/miniconda3/envs/robocasa/bin/python")
PAR = int(os.environ.get("F044_PAR", "10"))
F044_CFG = {"grasp_tag": f"{TAG}_grasps"}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def f043_worker():
    proto = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    g = None
    for line in sys.stdin:
        req = json.loads(line)
        try:
            res = None
            if req["op"] == "init":
                if req["mode"] == "screen":
                    W = _load("f043_p1_worker")
                    g = W.Screen(req["seed"], W.P1["group"])
                else:
                    W = _load("f043_auto_worker")
                    W.P4W.P4["phase1_dir"] = P1DIR
                    g = W.Auto(req["seed"], "measuring_cup")
            elif req["op"] == "screen":
                res = g.screen()
            elif req["op"] == "auto":
                res, tr = g.auto({})
                if tr is not None and req.get("trace_path"):
                    Path(req["trace_path"]).write_text(json.dumps(tr, default=float))
            elif req["op"] == "close":
                proto.write(json.dumps({"ok": True, "result": None}) + "\n")
                break
            proto.write(json.dumps({"ok": True, "result": res}, default=float) + "\n")
        except Exception:
            proto.write(json.dumps({"ok": False, "error": traceback.format_exc()}) + "\n")


def f043_one(mode, s):
    d = OUT / "f043"
    dst = (d / "phase1" / f"seed_{s}.json") if mode == "screen" else (d / f"seed_{s}.json")
    with open(d / f"worker_{mode}_{s}.log", "w") as log:
        p = subprocess.Popen([PY, "-I", str(Path(__file__).resolve()), "--f043-worker"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, cwd=ROOT, env={**os.environ, "MUJOCO_GL": "egl"})
        r = None
        for op in ({"op": "init", "seed": s, "mode": mode}, {"op": mode, "trace_path": str(d / f"trace_{s}.json")}, {"op": "close"}):
            try:
                p.stdin.write(json.dumps(op) + "\n")
                p.stdin.flush()
                line = p.stdout.readline()
            except Exception:
                line = ""
            x = json.loads(line) if line else {"ok": False, "error": "worker exited"}
            if not x["ok"]:
                r = {"seed": s, "error": x["error"][-3000:], "outcome": "error", "failed_op": op["op"]}
                break
            if op["op"] == mode:
                r = x["result"]
        try:
            p.stdin.close()
            p.wait(timeout=60)
        except Exception:
            p.kill()
    dst.write_text(json.dumps(r, indent=1, default=str))
    return s, mode, r.get("outcome") or ("error" if "error" in r else "screened")


def verify(reg):
    bad = [p for p, h in reg["source_sha256"].items() if sha(ROOT / p) != h]
    sims = {k: subprocess.run(["git", "-C", v["path"], "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() == v["head"] for k, v in reg["simulator_sources"].items()}
    return {"mismatched": bad, "simulator_sources_match": sims, "ok": not bad and all(sims.values())}


def steps(r):
    return (((r.get("trial") or {}).get("dynamic")) or {}).get("steps")


def summary(reg):
    rows, tot = {}, {}
    for s in reg["scenes"]:
        a, b = OUT / "f043" / f"seed_{s}.json", ROOT / "traces" / "f044" / f"{TAG}_auto" / f"seed_{s}.json"
        p1, gr = OUT / "f043" / "phase1" / f"seed_{s}.json", ROOT / "traces" / "f044" / f"{TAG}_grasps" / f"seed_{s}.json"
        if not (a.exists() and b.exists() and p1.exists() and gr.exists()):
            rows[s] = "missing"
            continue
        ra, rb, rp, rg = (json.loads(x.read_text()) for x in (a, b, p1, gr))
        da = ((ra.get("trial") or {}).get("dynamic")) or {}
        f043 = {"accessible": bool(rp["A"]["L1"] or rp["B"]["L1"]), "grasp": bool(rp["A"]["L3"]), "extraction_plan": ra.get("chosen") is not None, "dynamic_grasp": bool(da.get("grasp_established")),
                "dynamic_extraction": ra.get("outcome") == "dynamic_extraction_complete", "steps": steps(ra), "outcome": ra.get("outcome")}
        f044 = {**rb.get("stages", {}), "steps": steps(rb), "outcome": rb.get("outcome"), "n_grasps": rg.get("funnel", {}).get("retention_plausible", 0)}
        for name, x in (("f043", f043), ("f044", f044)):
            x["complete_1050"] = bool(x["dynamic_extraction"])
            x["complete_750"] = bool(x["dynamic_extraction"] and x["steps"] is not None and x["steps"] <= 750)
            t = tot.setdefault(name, {})
            for k, v in x.items():
                if isinstance(v, bool):
                    t[k] = t.get(k, 0) + int(v)
        rows[s] = {"f043": f043, "f044": f044}
    return {"scenes": len(reg["scenes"]), "totals": tot, "rows": rows}


if __name__ == "__main__":
    if sys.argv[1] == "--f043-worker":
        f043_worker()
        sys.exit(0)
    mode = sys.argv[1]
    assert mode in ("verify", "run", "summary")
    reg = json.loads((OUT / "registration.json").read_text())
    v = verify(reg)
    print("F044-EVAL verify", json.dumps(v), flush=True)
    if mode == "verify":
        sys.exit(0 if v["ok"] else 1)
    if mode == "summary":
        out = summary(reg)
        (OUT / "summary.json").write_text(json.dumps(out, indent=1))
        print(json.dumps(out["totals"], indent=1))
        sys.exit(0)
    if not v["ok"]:
        sys.exit("frozen sources or simulator revisions differ from the registration: nothing run")
    if reg.get("approved") is not True:
        sys.exit("registration is not approved: the reserved evaluation needs explicit user approval; nothing run")
    if reg.get("out_dir") != OUT.name or reg.get("tag") != TAG:
        sys.exit("output folder or tag differs from the registration: nothing run")
    seeds = reg["scenes"]
    existing = [str(p) for p in [OUT / "f043" / f"seed_{s}.json" for s in seeds] + [OUT / "f043" / "phase1" / f"seed_{s}.json" for s in seeds]
                + [ROOT / "traces" / "f044" / t / f"seed_{s}.json" for t in (f"{TAG}_grasps", f"{TAG}_auto") for s in seeds] if p.exists()]
    if existing:
        sys.exit(f"results already exist (one attempt per scene per algorithm): {existing[:4]} ...")
    (OUT / "f043" / "phase1").mkdir(parents=True, exist_ok=True)
    F = _load("f044")
    for t in (f"{TAG}_grasps", f"{TAG}_auto"):
        (F.OUT / t).mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(PAR) as ex:
        for fn in (lambda s: f043_one("screen", s), lambda s: f043_one("auto", s), lambda s: F.one("grasps", f"{TAG}_grasps", s, {}), lambda s: F.one("auto44", f"{TAG}_auto", s, F044_CFG)):
            for row in ex.map(fn, seeds):
                print("F044-EVAL", row, flush=True)
    out = summary(reg)
    (OUT / "summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["totals"], indent=1))
