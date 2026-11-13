#!/usr/bin/env python3
"""F049 paired frozen evaluation on reserved scenes (evaluation-only, uncommitted; scratch only, no registered episode).

  uv run python f049_eval.py register    write traces/<out>/registration.json with "approved": false; refuses to overwrite
  uv run python f049_eval.py verify      check the freeze (hashes, simulator revisions); runs nothing
  uv run python f049_eval.py run         every registered scene once (f049_worker.py downstream49, fresh grasp generation)
  uv run python f049_eval.py summary     paired metrics -> traces/<out>/summary.json

Pairing is by construction: F049's primary pass IS frozen F047 (retreat if needed, F045 grasp generation, F046 with its
defaults), so the F047 result of a scene is the primary pass of the same run - same process, state and grasp file. F049 differs
only where the primary pass ended before motion and the fallback executed a searched plan.

`run` refuses unless the registration matches the current files AND carries "approved": true (set only after explicit user
approval), and refuses to overwrite any existing result. F049_EVAL_DIR / F049_EVAL_SCENES exist only for a dry run on
development scenes (the registration then lists those scenes and says so).
"""
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NAME = os.environ.get("F049_EVAL_DIR", "f049_eval_v1")
OUT = ROOT / "traces" / NAME
PAR = int(os.environ.get("F049_PAR", "20"))
WORKER = ROOT / "f049_worker.py"
PY = "/home/jonathan/miniconda3/envs/robocasa/bin/python"
SCENES = [int(x) for x in os.environ["F049_EVAL_SCENES"].split(",")] if os.environ.get("F049_EVAL_SCENES") else list(range(180, 260))
SOURCES = ["f049_worker.py", "f049_eval.py", "f049.py"]
FROZEN_47_48 = ["f047_worker.py", "f047.py", "f047_reg_worker.py", "f047_bringup.py", "f047_eval_worker.py", "f047_eval.py", "f048_worker.py", "f048.py"]
SIMS = {"robocasa": "/home/jonathan/workspace/robot_policy/robocasa_src/robocasa", "robosuite": "/home/jonathan/workspace/robot_policy/robocasa_src/robosuite"}
PROTOCOL = [
    "Scenes: native PickPlaceDrawerToCounter, layout 1 / style 1, PandaOmron, native base placement, measuring_cup; the listed seeds, never used before this registration.",
    "One worker process per scene; one execution attempt at most per scene; no retry; no parameter may change after registration.",
    "Per scene: frozen F047 retreat if the scene is blocked at reset (zero-step no-op with unchanged state otherwise), F045 grasp generation with its default configuration from the resulting state, then F049.",
    "F047 arm = the primary pass of F049: frozen F046 with its defaults. Its outcome is recorded before anything else happens.",
    "F049 arm = the primary result, unless the primary pass ended before motion with no extraction plan or with every candidate declined as predicted unstable, the state is unchanged, and rollouts remain in the single budget of 8: then the frozen lattice search is enabled for one fallback planning pass, only searched plans are candidates, the frozen rollout filter decides, and an accepted plan is executed once.",
    "Metrics per arm: admission, grasp and approach, extraction plan, completed scratch extraction, extraction monitor stops, planning declines, no plan; for F049 also fallback invoked / plan found / accepted / executed / completed, rollouts per pass, fallback planning time.",
    "Horizons: completed within 750 and within 1,050 control steps, counting retreat steps (including the 20-step settle) plus extraction steps.",
    "Evidence kind: scratch dynamic simulation only. Planning rollouts and execution share one simulator; no registered episode, no placement, no native task success, no physical validation.",
]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def git_head(path):
    return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def verify(reg):
    bad = [p for p, h in {**reg["source_sha256"], **reg["frozen_sha256"]}.items() if sha(ROOT / p) != h]
    sims = {k: git_head(v["path"]) == v["head"] for k, v in reg["simulator_sources"].items()}
    dev = json.loads((ROOT / "traces" / "f049" / "registration.json").read_text())["worker_sha256"] == reg["source_sha256"]["f049_worker.py"]
    return {"mismatched": bad, "simulator_sources_match": sims, "candidate_is_development_registered_worker": dev, "ok": not bad and all(sims.values()) and dev}


def one(s):
    with open(OUT / f"worker_{s}.log", "w") as log:
        p = subprocess.Popen([PY, "-I", str(WORKER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, cwd=ROOT, env={**os.environ, "MUJOCO_GL": "egl"})
        r = None
        for req in ({"op": "init", "seed": s}, {"op": "downstream49", "config": {"grasp_dir": f"traces/{NAME}/grasps"}, "trace_path": str(OUT / f"trace_{s}.json")}, {"op": "close"}):
            try:
                p.stdin.write(json.dumps(req) + "\n")
                p.stdin.flush()
                line = p.stdout.readline()
            except Exception:
                line = ""
            x = json.loads(line) if line else {"ok": False, "error": "worker exited"}
            if not x["ok"]:
                r = {"seed": s, "error": x["error"][-3000:], "failed_op": req["op"]}
                break
            if req["op"] == "downstream49":
                r = x["result"]
        try:
            p.stdin.close()
            p.wait(timeout=60)
        except Exception:
            p.kill()
    (OUT / f"seed_{s}.json").write_text(json.dumps(r, indent=1, default=str))
    a = r.get("auto49") or {}
    return s, "ERROR" if "error" in r else (r["retreat"]["outcome"], (a.get("primary") or {}).get("outcome"), a.get("path"), a.get("outcome"))


def brief(a):
    """The fields of a raw auto46 result that row() needs (same meaning as f049_worker.brief)."""
    d = ((a.get("trial") or {}).get("dynamic")) or {}
    return {"outcome": a.get("outcome"), "stages": a.get("stages"), "extraction_steps": d.get("steps"), "stop": d.get("stop")}


def row(b, retreat_steps, admitted):
    b = b or {}
    st, ok = b.get("stages") or {}, b.get("outcome") == "dynamic_extraction_complete"
    total = None if b.get("extraction_steps") is None else b["extraction_steps"] + retreat_steps
    return {"admitted": bool(admitted), "grasp_and_approach": bool(st.get("approach")), "extraction_plan": bool(st.get("extraction_plan")), "outcome": b.get("outcome"),
            "extraction_steps": b.get("extraction_steps"), "retreat_steps": retreat_steps, "total_steps": total,
            "complete_1050": bool(ok and total is not None and total <= 1050), "complete_750": bool(ok and total is not None and total <= 750), "complete_any_horizon": bool(ok),
            "extraction_monitor_stop": (b.get("stop") or {}).get("reason"), "declined_predicted_unstable": b.get("outcome") == "predicted_unstable_not_attempted",
            "no_extraction_plan": b.get("outcome") == "no_extraction_plan", "no_grasp_or_approach": b.get("outcome") == "no_grasp_or_approach"}


def summary(reg):
    rows, tot = {}, {"f047": {}, "f049": {}}
    for s in reg["scenes"]:
        f = OUT / f"seed_{s}.json"
        if not f.exists():
            rows[s] = "missing"
            continue
        r = json.loads(f.read_text())
        if "error" in r:
            rows[s] = "error"
            continue
        rt, a = r["retreat"], r.get("auto49")
        blocked = rt["outcome"] != "not_needed"
        steps = int(rt.get("steps") or 0)
        adm = a is not None
        rows[s] = {"blocked_at_reset": blocked, "retreat_outcome": rt["outcome"], "retreat_contacts": r.get("retreat_contacts"),
                   "noop_state_unchanged": None if blocked else rt.get("state_sha_before") == rt.get("state_sha_after"),
                   "f047": row(None if a is None else a["primary"], steps, adm), "f049": row(None if a is None else brief(a["final"]), steps, adm)}
        if a is not None:
            fb = a.get("fallback") or {}
            rows[s]["f049"].update({"path": a["path"], "fallback_invoked": a["fallback_invoked"], "fallback_reason_not_invoked": a["fallback_reason_not_invoked"],
                                    "fallback_searched_plans": sum(k == "search" for k in fb.get("plan_kinds", [])) if fb else 0, "fallback_plan_accepted": bool(fb.get("chosen")),
                                    "fallback_executed": bool(fb.get("executed")), "fallback_completed": fb.get("outcome") == "dynamic_extraction_complete" and a["path"] == "fallback",
                                    "rollouts_primary": a["rollout_budget"]["primary"], "rollouts_fallback": a["rollout_budget"]["fallback"], "fallback_planning_s": fb.get("planning_s"),
                                    "state_between_passes_unchanged": a["state_between_passes"]["unchanged"], "executions": a["executions"]})
        for arm in ("f047", "f049"):
            for k, v in rows[s][arm].items():
                if isinstance(v, bool):
                    tot[arm][k] = tot[arm].get(k, 0) + int(v)
            tot[arm]["extraction_monitor_stops"] = tot[arm].get("extraction_monitor_stops", 0) + int(rows[s][arm]["extraction_monitor_stop"] is not None)
    done = [v for v in rows.values() if isinstance(v, dict)]
    return {"scenes": len(reg["scenes"]), "evaluated": len(done), "reset_blocked": sum(v["blocked_at_reset"] for v in done), "totals": tot, "rows": rows}


if __name__ == "__main__":
    mode = sys.argv[1]
    assert mode in ("register", "verify", "run", "summary")
    if mode == "register":
        if (OUT / "registration.json").exists():
            sys.exit("registration exists: not overwritten")
        OUT.mkdir(parents=True, exist_ok=True)
        dev = json.loads((ROOT / "traces" / "f049" / "registration.json").read_text())
        (OUT / "registration.json").write_text(json.dumps({
            "experiment": "F049 paired frozen evaluation on reserved scenes: frozen F047 vs F049 (F047 + conditional lattice-search fallback), scratch dynamic simulation",
            "registered_at": subprocess.run(["date", "-Is"], capture_output=True, text=True).stdout.strip(), "approved": False,
            "approval_note": "set to true only after explicit user approval; f049_eval.py run refuses otherwise",
            "scenes": SCENES, "dry_run_on_development_scenes": bool(os.environ.get("F049_EVAL_SCENES")), "out_dir": NAME, "protocol": PROTOCOL,
            "source_sha256": {p: sha(ROOT / p) for p in SOURCES}, "frozen_sha256": dev["frozen_sha256"], "F49_source": dev["F49_source"],
            "simulator_sources": {k: {"path": p, "head": git_head(p)} for k, p in SIMS.items()}, "git_head": git_head(ROOT), "python": "3.11 conda env robocasa"}, indent=1))
        print("registered", OUT / "registration.json")
        sys.exit()
    reg = json.loads((OUT / "registration.json").read_text())
    v = verify(reg)
    print("F049-EVAL verify", json.dumps(v), flush=True)
    if mode == "verify":
        sys.exit(0 if v["ok"] else 1)
    if mode == "run":
        if not v["ok"]:
            sys.exit("frozen sources or simulator revisions differ from the registration: nothing run")
        if reg.get("approved") is not True and not reg.get("dry_run_on_development_scenes"):
            sys.exit("registration is not approved: the reserved evaluation needs explicit user approval; nothing run")
        if reg.get("dry_run_on_development_scenes") and any(s > 79 for s in reg["scenes"]):
            sys.exit("dry run lists a non-development scene: nothing run")
        if reg.get("out_dir") != NAME or reg["scenes"] != SCENES:
            sys.exit("output folder or scene list differs from the registration: nothing run")
        existing = [s for s in reg["scenes"] if (OUT / f"seed_{s}.json").exists()]
        if existing:
            sys.exit(f"results already exist (one attempt per scene): {existing[:6]} ...")
        with ThreadPoolExecutor(PAR) as ex:
            for r in ex.map(one, reg["scenes"]):
                print("F049-EVAL", r, flush=True)
    out = summary(reg)
    (OUT / "summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))
