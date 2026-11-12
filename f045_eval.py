#!/usr/bin/env python3
"""F045 paired frozen evaluation on the reserved scenes (evaluation-only, uncommitted; scratch only, no registered episode).

  uv run python f045_eval.py verify      check the freeze (hashes, simulator revisions); runs nothing
  uv run python f045_eval.py run         BOTH algorithms on every registered scene, one attempt each:
                                           frozen F044: grasps -> auto44   (traces/f044/<tag>_f044_grasps, <tag>_f044_auto)
                                           frozen F045: grasps -> auto45   (traces/f045/<tag>_f045_grasps, <tag>_f045_auto)
  uv run python f045_eval.py summary     paired funnel, 750- and 1,050-step outcomes, stops, clearances -> traces/<out>/summary.json

`run` refuses unless traces/<out>/registration.json matches the current files AND carries "approved": true (set only after
explicit user approval), and refuses to overwrite any existing result (one attempt per scene per algorithm).
The env overrides F045_EVAL_DIR / F045_EVAL_TAG exist only for the dry run on a development scene.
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
OUT = ROOT / "traces" / os.environ.get("F045_EVAL_DIR", "f045_eval_v1")
TAG = os.environ.get("F045_EVAL_TAG", "eval_v1")
PAR = int(os.environ.get("F045_PAR", "10"))
DIRS = {"f044_grasps": ROOT / "traces" / "f044" / f"{TAG}_f044_grasps", "f044_auto": ROOT / "traces" / "f044" / f"{TAG}_f044_auto",
        "f045_grasps": ROOT / "traces" / "f045" / f"{TAG}_f045_grasps", "f045_auto": ROOT / "traces" / "f045" / f"{TAG}_f045_auto"}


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
    rows, tot = {}, {"f044": {}, "f045": {}}
    for s in reg["scenes"]:
        f = {k: v / f"seed_{s}.json" for k, v in DIRS.items()}
        if not all(p.exists() for p in f.values()):
            rows[s] = "missing"
            continue
        rows[s] = {"f044": row(json.loads(f["f044_auto"].read_text())), "f045": row(json.loads(f["f045_auto"].read_text()))}
        for a in ("f044", "f045"):
            rows[s][a]["grasp_generation_s"] = json.loads(f[f"{a}_grasps"].read_text()).get("wall_s", {}).get("total")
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
    print("F045-EVAL verify", json.dumps(v), flush=True)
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
        F4, F5 = _load("f044"), _load("f045")
        jobs = (lambda s: F4.one("grasps", DIRS["f044_grasps"].name, s, {}), lambda s: F4.one("auto44", DIRS["f044_auto"].name, s, {"grasp_tag": DIRS["f044_grasps"].name}),
                lambda s: F5.one("grasps", DIRS["f045_grasps"].name, s, {}), lambda s: F5.one("auto45", DIRS["f045_auto"].name, s, {"grasp_dir": f"traces/f045/{DIRS['f045_grasps'].name}"}))
        with ThreadPoolExecutor(PAR) as ex:
            for fn in jobs:
                for r in ex.map(fn, seeds):
                    print("F045-EVAL", r, flush=True)
    out = summary(reg)
    (OUT / "summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["totals"], indent=1))
