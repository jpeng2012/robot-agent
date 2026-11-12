#!/usr/bin/env python3
"""F046 paired frozen evaluation on the reserved scenes (evaluation-only, uncommitted; scratch only, no registered episode).

  uv run python f046_eval.py verify      check the freeze (hashes, simulator revisions); runs nothing
  uv run python f046_eval.py run         BOTH algorithms on every registered scene, one attempt each, from the SAME grasp files:
                                           frozen F045: grasps -> auto45   (traces/f045/<tag>_f046_grasps, <tag>_f046_base)
                                           frozen F046: auto46              (traces/f046/<tag>_auto)
  uv run python f046_eval.py summary     paired funnel, 750- and 1,050-step outcomes, stops, retention, prediction error -> traces/<out>/summary.json

`run` refuses unless traces/<out>/registration.json matches the current files AND carries "approved": true (set only after
explicit user approval), and refuses to overwrite any existing result (one attempt per scene per algorithm).
The env overrides F046_EVAL_DIR / F046_EVAL_TAG exist only for the dry run on a development scene.
"""
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "traces" / os.environ.get("F046_EVAL_DIR", "f046_eval_v1")
TAG = os.environ.get("F046_EVAL_TAG", "eval_v1")
PAR = int(os.environ.get("F046_PAR", "10"))
DIRS = {"grasps": ROOT / "traces" / "f045" / f"{TAG}_f046_grasps", "f045_auto": ROOT / "traces" / "f045" / f"{TAG}_f046_base", "f046_auto": ROOT / "traces" / "f046" / f"{TAG}_auto"}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def verify(reg):
    bad = [p for p, h in reg["source_sha256"].items() if sha(ROOT / p) != h]
    sims = {k: subprocess.run(["git", "-C", v["path"], "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() == v["head"] for k, v in reg["simulator_sources"].items()}
    return {"mismatched": bad, "simulator_sources_match": sims, "ok": not bad and all(sims.values())}


def row(r):
    d = ((r.get("trial") or {}).get("dynamic")) or {}
    ok = r.get("outcome") == "dynamic_extraction_complete"
    stop = d.get("stop") or {}
    return {**{k: bool(v) for k, v in r.get("stages", {}).items()}, "outcome": r.get("outcome"), "steps": d.get("steps"), "complete_1050": ok, "complete_750": bool(ok and d.get("steps") is not None and d["steps"] <= 750),
            "monitor_stop": stop.get("reason"), "stop_phase": stop.get("phase"), "min_arm_clear_m": d.get("min_arm_clear_m"), "min_carried_cup_clear_m": d.get("min_carried_cup_clear_m"),
            "min_joint_margin_rad": d.get("min_joint_margin_rad"), "max_te_mm": d.get("max_te_mm"), "max_grasp_drift_rad": d.get("max_grasp_drift_rad"), "robot_fixture_contact_steps": d.get("robot_fixture_contact_steps"),
            "planning_s": r.get("planning_s"), "wall_s": r.get("wall_s")}


def summary(reg):
    rows, tot = {}, {"f045": {}, "f046": {}}
    for s in reg["scenes"]:
        f = {k: v / f"seed_{s}.json" for k, v in DIRS.items()}
        if not all(p.exists() for p in f.values()):
            rows[s] = "missing"
            continue
        r5, r6 = json.loads(f["f045_auto"].read_text()), json.loads(f["f046_auto"].read_text())
        rows[s] = {"f045": row(r5), "f046": row(r6)}
        rows[s]["f046"].update({"declined_predicted_unstable": r6.get("outcome") == "predicted_unstable_not_attempted", "rollouts": len(r6.get("rollouts") or []), "predicted": r6.get("predicted"), "prediction_error": r6.get("prediction_error")})
        gs = json.loads(f["grasps"].read_text()).get("wall_s", {}).get("total")
        for a in ("f045", "f046"):
            rows[s][a]["grasp_generation_s"] = gs
            for k, v in rows[s][a].items():
                if isinstance(v, bool):
                    tot[a][k] = tot[a].get(k, 0) + int(v)
            tot[a]["monitor_stops"] = tot[a].get("monitor_stops", 0) + int(rows[s][a]["monitor_stop"] is not None)
    return {"scenes": len(reg["scenes"]), "totals": tot, "rows": rows}


if __name__ == "__main__":
    mode = sys.argv[1]
    assert mode in ("verify", "run", "summary")
    reg = json.loads((OUT / "registration.json").read_text())
    v = verify(reg)
    print("F046-EVAL verify", json.dumps(v), flush=True)
    if mode == "verify":
        sys.exit(0 if v["ok"] else 1)
    if mode == "run":
        if not v["ok"]:
            sys.exit("frozen sources or simulator revisions differ from the registration: nothing run")
        if reg.get("approved") is not True:
            sys.exit("registration is not approved: the reserved evaluation needs explicit user approval; nothing run")
        if reg.get("out_dir") != OUT.name or reg.get("tag") != TAG:
            sys.exit("output folder or tag differs from the registration: nothing run")
        seeds = reg["scenes"]
        existing = [str(d / f"seed_{s}.json") for d in DIRS.values() for s in seeds if (d / f"seed_{s}.json").exists()]
        if existing:
            sys.exit(f"results already exist (one attempt per scene per algorithm): {existing[:4]} ...")
        for d in DIRS.values():
            d.mkdir(parents=True, exist_ok=True)
        if os.environ.get("F046_WORKER") or os.environ.get("F046_CFG") or os.environ.get("F045_CFG"):
            sys.exit("worker or config override set in the environment: nothing run")
        F5, F6 = _load("f045"), _load("f046")
        gd = f"traces/f045/{DIRS['grasps'].name}"
        jobs = (lambda s: F5.one("grasps", DIRS["grasps"].name, s, {}), lambda s: F5.one("auto45", DIRS["f045_auto"].name, s, {"grasp_dir": gd}), lambda s: F6.one("auto46", DIRS["f046_auto"].name, s, {"grasp_dir": gd}))
        with ThreadPoolExecutor(PAR) as ex:
            for fn in jobs:
                for r in ex.map(fn, seeds):
                    print("F046-EVAL", r, flush=True)
    out = summary(reg)
    (OUT / "summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["totals"], indent=1))
