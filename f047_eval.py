#!/usr/bin/env python3
"""F047 paired frozen evaluation on reserved scenes (evaluation-only, uncommitted; scratch only, no registered episode).

  uv run python f047_eval.py register    write traces/<out>/registration.json with "approved": false; refuses to overwrite
  uv run python f047_eval.py verify      check the freeze (hashes, simulator revisions); runs nothing
  uv run python f047_eval.py run         BOTH algorithms on every registered scene, one attempt each (f047_eval_worker.py pair)
  uv run python f047_eval.py summary     paired metrics -> traces/<out>/summary.json

`run` refuses unless the registration matches the current files AND carries "approved": true (set only after explicit user
approval), and refuses to overwrite any existing result. F047_EVAL_DIR / F047_EVAL_SCENES exist only for the dry run on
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
NAME = os.environ.get("F047_EVAL_DIR", "f047_eval_v1")
OUT = ROOT / "traces" / NAME
PAR = int(os.environ.get("F047_PAR", "20"))
WORKER = ROOT / "f047_eval_worker.py"
PY = "/home/jonathan/miniconda3/envs/robocasa/bin/python"
SCENES = [int(x) for x in os.environ["F047_EVAL_SCENES"].split(",")] if os.environ.get("F047_EVAL_SCENES") else list(range(100, 180))
SOURCES = ["f047_worker.py", "f047_eval_worker.py", "f047_eval.py", "f046_worker.py", "f046.py", "f046_eval.py"]
SIMS = {"robocasa": "/home/jonathan/workspace/robot_policy/robocasa_src/robocasa", "robosuite": "/home/jonathan/workspace/robot_policy/robocasa_src/robosuite"}
PROTOCOL = [
    "Scenes: native PickPlaceDrawerToCounter, layout 1 / style 1, PandaOmron, native base placement, measuring_cup; the listed seeds, never used before this registration.",
    "One worker process per scene; one attempt per scene per algorithm; no retry; no parameter may change after registration.",
    "F046 arm: F045 grasp generation (default grasp configuration) on the reset state, then auto46 with its defaults.",
    "F047 arm, reset-accessible scene: retreat preflight must return not_needed with zero steps and an unchanged state; the F046 result is the F047 result (identical code, state and grasp file).",
    "F047 arm, reset-blocked scene: retreat (frozen parameters), then the same grasp generation and auto46 from the observed settled state. Extraction references (base-drift reference, held joints) are taken from that settled state.",
    "Metrics, reported separately per algorithm: admission (reset-accessible, or retreat recovered), grasp, extraction plan, completed scratch extraction, extraction monitor stops, retreat declines / stops, planning declines (predicted unstable).",
    "Horizons: completed within 750 and within 1,050 control steps, counting retreat steps (including the 20-step settle) plus extraction steps.",
    "Evidence kind: scratch dynamic simulation. Retreat, planning rollouts and execution share one simulator; agreement is simulator consistency, not independent physical validation. No claim about a physical base.",
]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def git_head(path):
    return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def verify(reg):
    bad = [p for p, h in {**reg["source_sha256"], **reg["frozen_sha256"]}.items() if sha(ROOT / p) != h]
    sims = {k: git_head(v["path"]) == v["head"] for k, v in reg["simulator_sources"].items()}
    cand = json.loads((ROOT / "traces" / "f047" / "registration.json").read_text())["worker_sha256"] == reg["source_sha256"]["f047_worker.py"]
    return {"mismatched": bad, "simulator_sources_match": sims, "candidate_is_registered_revision_2": cand, "ok": not bad and all(sims.values()) and cand}


def one(s, reg):
    with open(OUT / f"worker_{s}.log", "w") as log:
        p = subprocess.Popen([PY, "-I", str(WORKER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, cwd=ROOT, env={**os.environ, "MUJOCO_GL": "egl"})
        r = None
        cfg = {"grasp_dir_f046": f"traces/{NAME}/grasps_f046", "grasp_dir_f047": f"traces/{NAME}/grasps_f047"}
        for req in ({"op": "init", "seed": s}, {"op": "pair", "config": cfg, "trace_path": str(OUT / f"trace_{s}.json")}, {"op": "close"}):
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
            if req["op"] == "pair":
                r = x["result"]
        try:
            p.stdin.close()
            p.wait(timeout=60)
        except Exception:
            p.kill()
    (OUT / f"seed_{s}.json").write_text(json.dumps(r, indent=1, default=str))
    return s, "ERROR" if "error" in r else (r["blocked_at_reset"], r["f046"].get("outcome"), (r["f047"].get("retreat") or {}).get("outcome"), (r["f047"].get("auto46") or {}).get("outcome"))


def row(a, retreat_steps, admitted):
    a = a or {}
    d = ((a.get("trial") or {}).get("dynamic")) or {}
    ok = a.get("outcome") == "dynamic_extraction_complete"
    total = None if d.get("steps") is None else d["steps"] + retreat_steps
    st = a.get("stages", {})
    return {"admitted": bool(admitted), "grasp": bool(st.get("grasp")), "extraction_plan": bool(st.get("extraction_plan")), "outcome": a.get("outcome"),
            "extraction_steps": d.get("steps"), "retreat_steps": retreat_steps, "total_steps": total,
            "complete_1050": bool(ok and total is not None and total <= 1050), "complete_750": bool(ok and total is not None and total <= 750), "complete_any_horizon": bool(ok),
            "extraction_monitor_stop": (d.get("stop") or {}).get("reason"), "declined_predicted_unstable": a.get("outcome") == "predicted_unstable_not_attempted",
            "no_extraction_plan": a.get("outcome") == "no_extraction_plan", "no_grasp_or_approach": a.get("outcome") == "no_grasp_or_approach",
            "robot_fixture_contact_steps": d.get("robot_fixture_contact_steps"), "wall_s": a.get("wall_s")}


def summary(reg):
    rows, tot = {}, {"f046": {}, "f047": {}}
    for s in reg["scenes"]:
        f = OUT / f"seed_{s}.json"
        if not f.exists():
            rows[s] = "missing"
            continue
        r = json.loads(f.read_text())
        if "error" in r:
            rows[s] = "error"
            continue
        b, f7 = r["blocked_at_reset"], r["f047"]
        rt = f7.get("retreat") or {}
        rows[s] = {"blocked_at_reset": b, "f046": row(r["f046"], 0, not b), "f047": row(f7.get("auto46"), int(rt.get("steps") or 0), (not b) or rt.get("outcome") == "recovered")}
        rows[s]["f047"].update({"retreat_outcome": rt.get("outcome"), "retreat_stop_reason": rt.get("stop_reason"), "retreat_contacts": len(rt.get("contacts") or []),
                                "retreat_recovered": rt.get("outcome") == "recovered", "retreat_declined": str(rt.get("outcome", "")).startswith("declined"),
                                "retreat_stopped": rt.get("outcome") == "stopped", "noop_state_unchanged": None if b else rt.get("state_sha_before") == rt.get("state_sha_after")})
        for a in ("f046", "f047"):
            for k, v in rows[s][a].items():
                if isinstance(v, bool):
                    tot[a][k] = tot[a].get(k, 0) + int(v)
            tot[a]["extraction_monitor_stops"] = tot[a].get("extraction_monitor_stops", 0) + int(rows[s][a]["extraction_monitor_stop"] is not None)
    done = [v for v in rows.values() if isinstance(v, dict)]
    return {"scenes": len(reg["scenes"]), "evaluated": len(done), "reset_blocked": sum(v["blocked_at_reset"] for v in done), "totals": tot, "rows": rows}


if __name__ == "__main__":
    mode = sys.argv[1]
    assert mode in ("register", "verify", "run", "summary")
    if mode == "register":
        if (OUT / "registration.json").exists():
            sys.exit("registration exists: not overwritten")
        OUT.mkdir(parents=True, exist_ok=True)
        v2 = json.loads((ROOT / "traces" / "f047" / "registration.json").read_text())
        (OUT / "registration.json").write_text(json.dumps({
            "experiment": "F047 paired frozen evaluation on reserved scenes: frozen F046 vs frozen F047 (base retreat + F046), scratch dynamic simulation",
            "registered_at": subprocess.run(["date", "-Is"], capture_output=True, text=True).stdout.strip(), "approved": False,
            "approval_note": "set to true only after explicit user approval; f047_eval.py run refuses otherwise",
            "scenes": SCENES, "dry_run_on_development_scenes": bool(os.environ.get("F047_EVAL_SCENES")), "out_dir": NAME, "protocol": PROTOCOL,
            "source_sha256": {p: sha(ROOT / p) for p in SOURCES}, "frozen_sha256": v2["frozen_sha256"], "R47_source": v2["R47_source"],
            "simulator_sources": {k: {"path": p, "head": git_head(p)} for k, p in SIMS.items()}, "git_head": git_head(ROOT), "python": "3.11 conda env robocasa"}, indent=1))
        print("registered", OUT / "registration.json")
        sys.exit()
    reg = json.loads((OUT / "registration.json").read_text())
    v = verify(reg)
    print("F047-EVAL verify", json.dumps(v), flush=True)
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
            for r in ex.map(lambda s: one(s, reg), reg["scenes"]):
                print("F047-EVAL", r, flush=True)
    out = summary(reg)
    (OUT / "summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))
