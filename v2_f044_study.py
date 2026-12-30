#!/usr/bin/env python3
"""V2-F044: RoboCasa expert feasibility and controller experiment (scripted pipeline only; no VLA training).
(V1 has unrelated files named f044*; this milestone is v2_f044_*.)

  uv run python v2_f044_study.py attempt <split> <condition> <seed>   ONE attempt, real physics, with a wall-clock budget
  uv run python v2_f044_study.py freeze                               docs/v2_f044/protocol.json (refuses to overwrite)
  uv run python v2_f044_study.py summary                              docs/v2_f044/summary.json

Conditions: baseline (F043, unchanged), placement, controller, combined (see v2_f044_worker.py). A base-pose condition
is not implemented: see the protocol."""
import hashlib
import json
import os
import select
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DOCS, TRACES = ROOT / "docs" / "v2_f044", ROOT / "traces" / "v2" / "f044"
PY = "/home/user/miniconda3/envs/robocasa/bin/python"
CONDITIONS = {"baseline": {"placement": False, "near_cap": False}, "placement": {"placement": True, "near_cap": False}, "controller": {"placement": False, "near_cap": True}, "combined": {"placement": True, "near_cap": True}}
SPLITS = {"dev": (2100, 2199), "heldout": (2200, 2299)}                  # dev: F043's block (results known); heldout: the untouched second half of V2's test split
TIMEOUT_S = 1500                                                         # wall-clock budget of one attempt (F043: median 280 s, largest returned 1,260 s; four ran past 9.7 h)
OFFICIAL, EXTENDED = 750, 1050


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def attempt(split, cond, seed):
    import v1_task
    assert SPLITS[split][0] <= seed <= SPLITS[split][1] and cond in CONDITIONS
    rel = f"traces/v2/f044/{split}/{cond}/seed_{seed}"
    out = ROOT / rel
    reg = json.loads((ROOT / "docs/v1_task/registrations/reg_registration.json").read_text())
    pinned = {**v1_task.frozen(), "v1_task_worker.py": reg["sha256"]["v1_task_worker.py"]}
    bad = [p for p, h in pinned.items() if sha(ROOT / p) != h]
    if bad or (out / "result.json").exists():
        sys.exit(f"refused: frozen mismatch {bad}, attempt exists {(out / 'result.json').exists()}")
    out.mkdir(parents=True, exist_ok=True)
    cfg = {**reg["config_common"], "out_dir": rel, "grasp_dir": f"{rel}/grasps", "episode_id": f"f044_{cond}_seed{seed}", "width": 128, "height": 128, "f044": CONDITIONS[cond]}
    t0, r = time.time(), None
    with open(out / "worker.log", "w") as log:
        p = subprocess.Popen([PY, "-I", str(ROOT / "v2_f044_worker.py")], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, cwd=ROOT, env={**os.environ, "MUJOCO_GL": "egl"})
        for req in ({"op": "init", "seed": seed}, {"op": "collect", "config": cfg, "trace_path": str(out / "v1_trace.json")}, {"op": "close"}):
            p.stdin.write(json.dumps(req) + "\n")
            p.stdin.flush()
            left = TIMEOUT_S - (time.time() - t0)
            ready = select.select([p.stdout], [], [], max(left, 0.0))[0] if left > 0 else []
            if not ready:                                               # explicit outcome; the partial worker log and grasp files stay on disk
                p.kill()
                r = {"seed": seed, "n_steps": None, "outcome": {"label": "planner_timeout", "success": False, "failure_stage": "planning"}, "timeout": {"budget_s": TIMEOUT_S, "during_op": req["op"]}}
                break
            line = p.stdout.readline()
            x = json.loads(line) if line else {"ok": False, "error": "worker exited"}
            if not x["ok"]:
                r = {"seed": seed, "error": x["error"][-3000:], "failed_op": req["op"], "outcome": {"label": "worker_error", "success": False}}
                break
            if req["op"] == "collect":
                r = x["result"]
        try:
            p.wait(timeout=30)
        except Exception:
            p.kill()
    r.update({"wall_s": round(time.time() - t0, 1), "condition": cond, "split": split, "frozen_v1_verified": True})
    (out / "result.json").write_text(json.dumps(r, indent=1, default=str))
    print("F044", split, cond, seed, r.get("n_steps"), json.dumps((r.get("outcome") or {}).get("label")), r["wall_s"], str(r.get("error", ""))[-400:])

GATES = {
    "A": f"planning termination: every held-out attempt ends within the {TIMEOUT_S}-second wall-clock budget (plus 60 s for shutdown) with a recorded, explicit outcome; attempts stopped by the budget are labelled planner_timeout and counted "
         "separately from declines and failures. The timeout rate is reported",
    "B": "accessibility: no base-pose change is evaluated in this milestone (see base_pose). The gate is recorded as not demonstrated; the decline anatomy is reported instead",
    "C_min_discordant": 3,
    "C": "placement: on held-out scenes where both the baseline and the placement condition complete the extraction, the placement handover is accepted in more scenes under the placement condition, with at least 3 scenes changing "
         "from declined to accepted and none the other way, and native success (1,050 steps) is not lower than the baseline's",
    "D_min_step_reduction": 0.15, "D_max_extra_stops": 1, "D_max_extraction_loss": 2,
    "D": "controller: on held-out scenes extracted under both the baseline and the controller condition, the median number of extraction steps falls by at least 15%; monitor stops do not rise by more than 1 scene and "
         "completed extractions do not fall by more than 2 scenes over the block; every monitor and threshold is unchanged",
    "E_min_success_scenes": 20, "E_min_success_of_extracted": 0.60,
    "E": f"practical feasibility, combined condition, official horizon: native task success within {OFFICIAL} steps in at least 20 of the 100 assigned held-out scenes and in at least 60% of the scenes whose extraction completes. "
         f"Success within {EXTENDED} steps is reported as a diagnostic and does not satisfy this gate",
    "stop_go": "go (collect demonstrations, train skills in F045) only if E passes. Otherwise the limiting subsystem is named and either one narrowly scoped fix or a different practical task is recommended"}


def protocol():
    f43 = json.loads((ROOT / "docs/v2_f043/summary.json").read_text())["expert"]
    return {
        "feature": "V2-F044", "naming": "V1 has unrelated files f044*; this milestone is v2_f044_* and docs/v2_f044",
        "objective": "a sufficiently reliable scripted drawer-to-counter expert within the official 750-step horizon, or the smallest remaining blocker and a stop/go recommendation. No VLA training",
        "baseline": {"commit": "4df54d8 (V2-F043)", "pipeline": "frozen V1 planner through v2_collect_worker.Collect, unchanged; pinned hashes verified per attempt", "f043_held_out_block": {k: f43[k] for k in ("assigned", "attempted", "extraction_complete", "native_success", "outcomes")}},
        "changes": {"placement": "see v2_f044_worker.py: lateral offsets to +-0.20 m and three depths, each through the frozen placement rule and the frozen prediction with the frozen requirements; smallest lateral offset first, so every target the frozen rule accepts is still chosen",
                    "controller": "near / carried command cap 0.008 m per step (frozen 0.004) through the frozen pipeline's own carried_cap_m knob; planner speed model updated to 2.1 mm per step. No monitor, tolerance or budget is changed. "
                                  "The fast-phase cap, the placement caps and every fixed hold are unchanged",
                    "controller_judgment": "achieved near-phase speed rises from about 1.05 to about 2.1 mm per step. The frozen pipeline already carries the cup at about 3.8 mm per step in its fast phases, so this stays inside speeds it has executed, "
                                           "but it is faster than the near phases were validated at. It is evaluated as an experiment, with unchanged monitors as the safety evidence, and is not adopted by default",
                    "timeout": f"client-side wall-clock budget of {TIMEOUT_S} s per attempt; the worker is killed and the attempt recorded as planner_timeout with its log kept"},
        "base_pose": {"status": "not implemented", "why": "the base moves at about 0.3 mm per step under the frozen retreat limits (93 steps for 28 mm), so any base-pose candidate more than a few centimetres away costs hundreds of steps of a 750-step horizon; "
                                                           "placing the base elsewhere at reset would change the task's reset distribution. Neither was done",
                      "decline_anatomy_f043": {"no_extraction_plan (grasps found, no extraction plan)": 34, "predicted_unstable (grasp rollouts)": 13, "no_grasp_or_approach: fails at the pre-grasp pose": 10, "no_grasp_or_approach: fails on the route": 6,
                                               "no_grasp_or_approach: other": 4, "base retreat declined": 3},
                      "reading": "16-20 declines are arm-reach failures that depend on the base pose; 13 are grasp-stability predictions that do not; the 34 without an extraction plan depend on posture and clearance and were not split further"},
        "controller_characterization_f043": {"achieved_per_commanded_step_by_phase": "0.23-0.27 in every motion phase, at commanded steps of 4 mm and of 12-22 mm alike",
                                             "mechanism": "operational-space controller in delta mode: the goal is re-anchored to the current pose every 20 Hz step (kp 150, critically damped); the hand covers about 27% of the commanded step before the goal moves",
                                             "consequence": "motion time is set by the command caps, not by convergence: about 1.05 mm per step near fixtures and 3.8 mm per step in free phases", "median_steps_of_a_success": 946,
                                             "fixed_holds_per_episode": 124},
        "splits": {"dev": list(SPLITS["dev"]), "heldout": list(SPLITS["heldout"]), "note": "dev = F043's block (outcomes known; used to check the two changes on its extracted scenes); heldout = the untouched second half of V2's test split, one controlled evaluation"},
        "conditions": {k: v for k, v in CONDITIONS.items()}, "heldout_runs": "each condition on all 100 held-out scenes, one attempt per scene and condition, real physics, frozen configuration (1,050-step horizon, 260 reserved for placement)",
        "horizons": {"official": OFFICIAL, "diagnostic": EXTENDED}, "metrics": ["full-task completion per assigned scene (750 and 1,050 steps)", "extraction completion", "placement given extraction", "pre-motion rejections", "planner timeouts", "monitor stops",
                                                                                 "steps by stage", "tracking error", "wall time"],
        "gates": GATES, "analysis": "counts with Wilson 95% intervals; paired comparisons on identical scenes; the planner has a wall-clock budget of its own (600 s), so repeated attempts of one scene can differ; each condition is one attempt"}


def freeze():
    DOCS.mkdir(parents=True, exist_ok=True)
    p = DOCS / "protocol.json"
    if p.exists():
        sys.exit(f"{p} exists: the protocol is frozen")
    p.write_text(json.dumps(protocol(), indent=1) + "\n")
    print("frozen", sha(p))


def _wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def _rate(k, n):
    return {"k": int(k), "n": int(n), "rate": (k / n if n else None), "ci95": _wilson(k, n)}


def row(split, cond, seed):
    f = TRACES / split / cond / f"seed_{seed}" / "result.json"
    if not f.exists():
        return None
    r = json.loads(f.read_text())
    v, oc = r.get("v1_result") or {}, r.get("outcome") or {}
    ho, st = v.get("handover") or {}, v.get("steps") or {}
    ex_steps = (st.get("retreat_and_settle") or 0) + (st.get("extraction") or 0)
    tr_stop = oc.get("stop")
    return {"seed": seed, "label": oc.get("label"), "timeout": oc.get("label") == "planner_timeout", "error": oc.get("label") == "worker_error", "n_steps": r.get("n_steps") or 0, "moved": bool(r.get("n_steps")),
            "extracted": bool(oc.get("extraction_complete")), "placement_started": bool(ho.get("placement_started")), "native": bool(oc.get("success")), "total_steps": st.get("total"), "extraction_steps": ex_steps if oc.get("extraction_complete") else None,
            "placement_steps": st.get("placement"), "within_750": bool(oc.get("success") and st.get("within_official_750")), "stop": tr_stop, "wall_s": r.get("wall_s"), "by_phase": st.get("by_phase"),
            "chosen": {k: ((ho.get("clearance_plan") or {}).get("chosen") or {}).get(k) for k in ("dx_m", "dy_m", "extra_depth_m")} if ho.get("placement_started") else None}


def block(split, cond):
    lo, hi = SPLITS[split]
    rows = [row(split, cond, s) for s in range(lo, hi + 1)]
    have = [r for r in rows if r]
    ext, nat = [r for r in have if r["extracted"]], [r for r in have if r["native"]]
    med = lambda v: (sorted(v)[len(v) // 2] if v else None)             # noqa: E731
    return {"assigned": hi - lo + 1, "returned": len(have), "timeouts": int(sum(r["timeout"] for r in have)), "worker_errors": int(sum(r["error"] for r in have)), "declined_before_moving": int(sum(not r["moved"] and not r["timeout"] and not r["error"] for r in have)),
            "extraction": _rate(len(ext), len(have)), "placement_started_of_extracted": _rate(sum(r["placement_started"] for r in ext), len(ext)), "native_1050": _rate(len(nat), len(have)), "native_750": _rate(sum(r["within_750"] for r in have), len(have)),
            "native_of_extracted": _rate(len(nat), len(ext)), "monitor_stops": int(sum(bool(r["stop"]) for r in have)), "stops": dict(Counter(f"{(r['stop'] or {}).get('phase')}: {str((r['stop'] or {}).get('reason'))[:45]}" for r in have if r["stop"])),
            "outcomes": dict(Counter(r["label"] for r in have)), "extraction_steps_median": med([r["extraction_steps"] for r in ext]), "total_steps_of_successes": sorted(r["total_steps"] for r in nat),
            "wall_s_max": max([r["wall_s"] or 0 for r in have] or [0]), "wall_s_median": med([r["wall_s"] or 0 for r in have])}, {r["seed"]: r for r in have}


def summary():
    out = {"feature": "V2-F044", "gates": GATES, "dev": {}, "heldout": {}}
    rows = {}
    for split in SPLITS:
        for cond in CONDITIONS:
            if (TRACES / split / cond).exists():
                out[split][cond], rows[(split, cond)] = block(split, cond)
    f43 = {r["seed"]: r for r in json.loads((ROOT / "docs/v2_f043/summary.json").read_text())["rows"] if not r.get("missing")}
    dev = {}
    if ("dev", "placement") in rows:
        pr = rows[("dev", "placement")]
        dev["placement_on_f043_extracted_not_placed"] = {"scenes": len(pr), "extracted_again": int(sum(r["extracted"] for r in pr.values())), "placement_started": int(sum(r["placement_started"] for r in pr.values())), "native_1050": int(sum(r["native"] for r in pr.values())),
                                                         "f043_placement_started": int(sum(bool(f43[s]["placement_started"]) for s in pr)), "f043_native": int(sum(f43[s]["native_success"] for s in pr)), "labels": dict(Counter(r["label"] for r in pr.values())),
                                                         "chosen": [r["chosen"] for r in pr.values() if r["chosen"]]}
    if ("dev", "controller") in rows:
        cr = rows[("dev", "controller")]
        both = [s for s, r in cr.items() if r["extracted"] and f43[s]["extraction_complete"]]
        b = sorted((f43[s]["steps"]["retreat_and_settle"] or 0) + (f43[s]["steps"]["extraction"] or 0) for s in both)
        c = sorted(cr[s]["extraction_steps"] for s in both)
        dev["controller_on_f043_extracted"] = {"scenes": len(cr), "extracted": int(sum(r["extracted"] for r in cr.values())), "f043_extracted": int(sum(f43[s]["extraction_complete"] for s in cr)), "native_1050": int(sum(r["native"] for r in cr.values())),
                                               "f043_native": int(sum(f43[s]["native_success"] for s in cr)), "native_750": int(sum(r["within_750"] for r in cr.values())), "labels": dict(Counter(r["label"] for r in cr.values())),
                                               "stops": dict(Counter(str((r["stop"] or {}).get("reason"))[:60] for r in cr.values() if r["stop"])), "extraction_steps_median": {"f043": b[len(b) // 2] if b else None, "controller": c[len(c) // 2] if c else None, "scenes": len(both)},
                                               "total_steps_of_successes": sorted(r["total_steps"] for r in cr.values() if r["native"])}
    out["dev_checks"] = dev
    g = {}
    if all(("heldout", c) in rows for c in CONDITIONS):
        H = {c: rows[("heldout", c)] for c in CONDITIONS}
        B = out["heldout"]
        g["A"] = {"returned": {c: B[c]["returned"] for c in CONDITIONS}, "timeouts": {c: B[c]["timeouts"] for c in CONDITIONS}, "wall_s_max": {c: B[c]["wall_s_max"] for c in CONDITIONS},
                  "pass": bool(all(B[c]["returned"] == B[c]["assigned"] and B[c]["worker_errors"] == 0 and B[c]["wall_s_max"] <= TIMEOUT_S + 60 for c in CONDITIONS))}
        g["B"] = {"pass": False, "note": "no base-pose change evaluated"}
        both = [s for s in H["baseline"] if s in H["placement"] and H["baseline"][s]["extracted"] and H["placement"][s]["extracted"]]
        up = sum(H["placement"][s]["placement_started"] and not H["baseline"][s]["placement_started"] for s in both)
        down = sum(H["baseline"][s]["placement_started"] and not H["placement"][s]["placement_started"] for s in both)
        g["C"] = {"scenes_extracted_in_both": len(both), "declined_to_accepted": int(up), "accepted_to_declined": int(down), "baseline_started": int(sum(H["baseline"][s]["placement_started"] for s in both)),
                  "placement_started": int(sum(H["placement"][s]["placement_started"] for s in both)), "native_1050": {"baseline": B["baseline"]["native_1050"]["k"], "placement": B["placement"]["native_1050"]["k"]},
                  "pass": bool(up >= GATES["C_min_discordant"] and down == 0 and B["placement"]["native_1050"]["k"] >= B["baseline"]["native_1050"]["k"])}
        both = [s for s in H["baseline"] if s in H["controller"] and H["baseline"][s]["extracted"] and H["controller"][s]["extracted"]]
        mb, mc = sorted(H["baseline"][s]["extraction_steps"] for s in both), sorted(H["controller"][s]["extraction_steps"] for s in both)
        red = (1 - mc[len(mc) // 2] / mb[len(mb) // 2]) if both else None
        g["D"] = {"scenes_extracted_in_both": len(both), "extraction_steps_median": {"baseline": mb[len(mb) // 2] if both else None, "controller": mc[len(mc) // 2] if both else None}, "reduction": red,
                  "monitor_stops": {"baseline": B["baseline"]["monitor_stops"], "controller": B["controller"]["monitor_stops"]}, "extractions": {"baseline": B["baseline"]["extraction"]["k"], "controller": B["controller"]["extraction"]["k"]},
                  "pass": bool(red is not None and red >= GATES["D_min_step_reduction"] and B["controller"]["monitor_stops"] <= B["baseline"]["monitor_stops"] + GATES["D_max_extra_stops"]
                               and B["controller"]["extraction"]["k"] >= B["baseline"]["extraction"]["k"] - GATES["D_max_extraction_loss"])}
        cb = B["combined"]
        g["E"] = {"native_750": cb["native_750"], "native_1050": cb["native_1050"], "extracted": cb["extraction"]["k"], "native_750_of_extracted": (cb["native_750"]["k"] / cb["extraction"]["k"] if cb["extraction"]["k"] else None),
                  "pass": bool(cb["native_750"]["k"] >= GATES["E_min_success_scenes"] and cb["extraction"]["k"] and cb["native_750"]["k"] / cb["extraction"]["k"] >= GATES["E_min_success_of_extracted"])}
        pair = {}
        for c in ("placement", "controller", "combined"):
            ss = [s for s in H["baseline"] if s in H[c]]
            pair[c] = {k: {"gained": int(sum(H[c][s][k] and not H["baseline"][s][k] for s in ss)), "lost": int(sum(H["baseline"][s][k] and not H[c][s][k] for s in ss))} for k in ("extracted", "native", "within_750")}
        out["paired_vs_baseline"] = pair
    out["gate_results"] = g
    out["rows"] = {f"{k[0]}/{k[1]}": v for k, v in rows.items()}
    DOCS.mkdir(parents=True, exist_ok=True)
    (DOCS / "summary.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps({k: out[k] for k in ("dev", "heldout", "dev_checks", "gate_results") if k in out}, indent=1, default=float))
    if "paired_vs_baseline" in out:
        print(json.dumps(out["paired_vs_baseline"]))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "attempt":
        attempt(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    elif cmd == "freeze":
        freeze()
    elif cmd == "summary":
        summary()
    else:
        sys.exit(__doc__)
