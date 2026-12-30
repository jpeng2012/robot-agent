#!/usr/bin/env python3
"""SCALE001-M10 end-to-end stacking experiment, Stage 4: 40 new scenes x 3 arms, full episodes. TRUSTED SIDE. $0, no model call.

  .venv/bin/python m10_e2e_stage4.py check | manifest | run | status

Reused: scale001_m4rc_v1_driver (instructions, one guarded process, recorder, ownership rule, limits). Added: scene and arm plan,
the launcher with the current GPU libraries, a launch count, and a stop AT the GPU cap. Runs once; after an interruption `run`
goes on with the processes not yet started, and no label is ever used twice.
Plan: docs/scale001/m10/e2e/STAGE4_PLAN.md."""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import scale001_m4rc_v1_driver as V

DRV, R = V.DRV, Path(V.R)
DOCS = R / "docs/scale001/m10/e2e"
AUTH, WORK = DOCS / "m10e2e_stage4_authorization.json", R.parent / "external/scale001/out/m10e2e/stage4"
STATE, INSTR = WORK / "state.json", DOCS / "stage4/instructions.json"
COMPOSED, COMPOSED_SHA = R.parent / "external/scale001/out/m10e2e/stage3/program/v4.py", "44e3c1fc98bbb30602f69082ef37cee8eff359621d1a61bd81e28f2ea40725fc"
V4 = DOCS / "stage2/selected/restore_block_stack_v4_e57ddcb1838c.py"
PROGRAMS = {"cap_1efe54cf8c5d": "1efe54cf8c5d28b4256fc6f75da614c1917a33fd6dca5f555316695e1ba4d214"}
EXPERIMENT, SCENES, PER_PROC = "m10_e2e", list(range(10860, 10900)), 8
CAPS = {"launches": 9, "gpu_h": 5.5, "episodes": 120, "api_usd": 0, "model_requests": 0, "training": False, "downloads": 0}
ARMS = ("pi05", "stored", "v4")

V.LEDGER = DRV.LEDGER = str(WORK / "gpu_ledger.jsonl")
V.CAP_S = DRV.CAP_S = CAPS["gpu_h"] * 3600
V.INSTR, V.LAUNCHER = str(INSTR), str(DOCS / "run_stage4.sh")
_old, _new = f"{DRV.S}/nvlibs:/nvlibs:ro", f"{DRV.S}/nvlibs-595.112.07:/nvlibs:ro"
DRV.GPU_DOCKER[DRV.GPU_DOCKER.index(_old)] = _new


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def arm(plan):
    return "pi05" if plan["arm"] == "A" else {V.V3: "stored", str(COMPOSED): "v4"}[plan["capability"]]


def plan_for(scenes):
    rec = {"arm": "F", "ownership": "continuation", "derive_if_no_trigger": True, "policy_seed": 0}
    return [p for s in scenes for p in ({"env_seed": s, "policy_seed": 0, "rollout": 1, "arm": "A"}, {"env_seed": s, "rollout": 2, "capability": V.V3, **rec},
                                        {"env_seed": s, "rollout": 3, "capability": str(COMPOSED), **rec})]


def manifest():
    mods = ["m10_e2e_stage4.py", "docs/scale001/m10/e2e/run_stage4.sh", "scale001_m4rc_v1_driver.py", "scale001_m4r1_driver.py", "scale001_m4_simguard.py", "scale001_eval_recorder_m4rc_e2e.py", "scale001_eval_recorder_m4rc.py",
            "scale001_eval_recorder_m4.py", "scale001_m4rc_provenance.py", "scale001_m3_runtime.py", "scale001_m3_cap_child.py", "scale001_m3_kin.py", "scale001_serve_m3.py", "scale001_m3_sidecar.py",
            "scale001_priv_recorder_b2b.py", "scale001_m1b_instructions.py", "src/robot_agent/code_sandbox.py", "m7_library_execution.py"]
    return {"stage": "e2e_stage4", "caps": CAPS, "scenes": [SCENES[0], SCENES[-1]], "per_process": PER_PROC, "arms": list(ARMS), "recorder_cfg": DRV.CFG,
            "modules_sha256": {m: sha(R / m) for m in mods}, "stored_sha256": sha(V.V3), "v4_sha256": sha(V4), "composed_sha256": sha(COMPOSED), "stored_programs": PROGRAMS,
            "policy": {"checkpoint": f"{DRV.S}/checkpoints/pi05_robotwin_m0a2", "files": sorted([p.name, p.stat().st_size, *([sha(p)] if p.suffix == ".json" else [])] for p in Path(f"{DRV.S}/checkpoints/pi05_robotwin_m0a2").iterdir())},
            "protocol_sha256": {p: sha(DOCS / p) for p in ("EVALUATION.md", "STAGE4_PLAN.md")}}


def refusal():
    import m7_library_execution as LX
    a = json.loads(AUTH.read_text()) if AUTH.exists() else {}
    if a.get("authorized") is not True or "user" not in str(a.get("authorized_by", "")):
        return "no Stage 4 authorization from the user"
    if a.get("manifest") != json.loads(json.dumps(manifest())):
        return "the authorization is for different files or limits"
    return LX.grant_refusal(a.get("library_execution"), EXPERIMENT) or check()


def check():
    """Everything the authorization cannot vouch for. None when clear."""
    if sha(COMPOSED) != COMPOSED_SHA or sha(V.V3) != PROGRAMS["cap_1efe54cf8c5d"]:
        return "a program is not the frozen one"
    fr = json.loads(Path(V.FREEZE).read_text())
    if bad := [k for k, p in fr["paths"].items() if sha(p if p.startswith("/") else R / p) != fr["sha256"][k]]:
        return f"files of the 2026-12-05 evaluation changed: {bad}"
    return V.SG.busy() or V._disk_refusal()


def state():
    return json.loads(STATE.read_text()) if STATE.exists() else {"launches": [], "processes": {}}


def save(st):
    STATE.write_text(json.dumps(st, indent=1) + "\n")


def start(st, label, bound):
    """Count a launch before it starts; stop if a limit could be passed."""
    why = refusal()
    if why is None and len(st["launches"]) >= CAPS["launches"]:
        why = "launch limit"
    if why is None and DRV.gpu_used_s() + bound > V.CAP_S:
        why = f"GPU limit: {DRV.gpu_used_s():.0f} s used, {bound:.0f} s needed"
    if why:
        sys.exit(f"STOP before {label}: {why}")
    st["launches"].append(label)
    save(st)


def complete(label, scenes):
    ok = {}
    for s in scenes:
        got = {arm(e["plan"]): e["closed_by"] for e in DRV._episodes(label) if e["plan"]["env_seed"] == s}
        ok[str(s)] = got.get("pi05") in ("terminated", "truncated") and all(got.get(a) in ("terminated", "truncated", "derived_from_A") for a in ARMS[1:])
    return ok


def process(st, label, scenes, bound):
    start(st, label, bound)
    print("start", label, scenes[0], "-", scenes[-1], "| GPU h", round(DRV.gpu_used_s() / 3600, 3), "| footprint", round(DRV.footprint_gb(), 2), flush=True)
    st["processes"][label] = {"scenes": scenes, "wall_s": None}
    save(st)
    wall, rc, cl = V.run_process(label, plan_for(scenes), min(V.CLIENT_TIMEOUT_S + 900, V.CAP_S - DRV.gpu_used_s()), "e2e_stage4")
    st["processes"][label].update(wall_s=wall, exit=rc, cleanup=cl, complete=complete(label, scenes), instructions_sha256=sha(INSTR))
    save(st)
    print(label, "wall", wall, "exit", rc, "complete", sum(st["processes"][label]["complete"].values()), "/", len(scenes), flush=True)


def run():
    WORK.mkdir(parents=True, exist_ok=True)
    st = state()
    if st.get("done"):
        sys.exit("Stage 4 runs once")
    if not INSTR.exists():
        start(st, "instructions", 1500)
        d, wall = V._generate(SCENES, "e2e_s4")
        pair = lambda s: d["pairs"].get(f"{V.TASK}|{s}", {})  # noqa: E731
        st["no_instruction"] = [s for s in SCENES if pair(s).get("instruction") is None]
        d["scenes_used_in_order"] = [s for s in SCENES if s not in st["no_instruction"]]
        INSTR.parent.mkdir(exist_ok=True)
        INSTR.write_text(json.dumps(d, indent=1) + "\n")
        save(st)
        print("instructions", wall, "s; none for", st["no_instruction"], flush=True)
    use = json.loads(INSTR.read_text())["scenes_used_in_order"]
    for k in range(0, len(use), PER_PROC):
        label, walls = f"e2e_s4_p{k // PER_PROC}", [p["wall_s"] for p in st["processes"].values() if p["wall_s"]]
        if label not in st["processes"]:
            process(st, label, use[k:k + PER_PROC], max(walls) if walls else V.CLIENT_TIMEOUT_S + 900)
    for label, p in st["processes"].items():                            # interrupted before its result was written
        p.setdefault("complete", complete(label, p["scenes"]))
    missing = sorted({int(s) for p in st["processes"].values() for s, ok in p["complete"].items() if not ok})
    for k in range(0, len(missing), PER_PROC):                          # infrastructure only, once; an outcome is never rerun
        label = f"e2e_s4_rerun{k // PER_PROC}"
        if label not in st["processes"]:
            sc = missing[k:k + PER_PROC]
            process(st, label, sc, len(sc) * 3 * V.EP_WORST_S + V.START_S)
    st["done"] = time.strftime("%F %T")
    save(st)
    print("DONE", json.dumps({"launches": len(st["launches"]), "gpu_h": round(DRV.gpu_used_s() / 3600, 3)}), flush=True)


if __name__ == "__main__":
    f = {"check": check, "manifest": manifest, "run": run, "status": lambda: {"gpu_h": round(DRV.gpu_used_s() / 3600, 3), **state()}}.get((sys.argv[1:] or [""])[0])
    out = f() if f else __doc__
    print(json.dumps(out, indent=1) if f and f is not run else out if not f else "")
