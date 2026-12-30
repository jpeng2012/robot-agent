#!/usr/bin/env python3
"""F017: post-grasp SmolVLA skill evaluation from the expert's grasp checkpoint (simulator environment's Python).

  python v2_f017_postgrasp.py scenes                      predefine the scene set (docs/v2_f017/scenes.json); refuses to change it
  python v2_f017_postgrasp.py run <planner|verify|policy> <seed>  one continuation -> traces/v2/f017/<mode>/seed_<seed>/; no retry, no overwrite
  python v2_f017_postgrasp.py summary                     docs/v2_f017/summary.json from the recorded continuations

Scene rule: validation seeds 2000-2049 whose frozen-planner episode (traces/v2/f004_val_planner) reaches the planner's
lift_off phase, i.e. the planner closed the gripper and passed its own grasp verification. Checkpoint: the first
lift_off step. See v2_f017_worker.py for the restoration and the two continuations."""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import v1_task  # noqa: E402
import v2_collect  # noqa: E402
import v2_dataset as DS  # noqa: E402

VAL_DIR = ROOT / "traces/v2/f004_val_planner"
OUT = ROOT / "traces/v2/f017"
DOCS = ROOT / "docs/v2_f017"
SCENES = DOCS / "scenes.json"
CKPT = ROOT / "traces/v2/train/f016_fp32/checkpoints/020000/pretrained_model"
CKPT_SHA = "b9d6eae0ff658469b292906dec60f1d81929424869b518ebcde43df354c47f36"   # docs/v2_f016/training.json
SERVER_PYTHON = "/home/user/miniconda3/envs/smolvla/bin/python"
MAX_STEPS, EXECUTE = 750, 10                                            # the F004 rollout settings


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def select_scenes():
    rows = []
    for s in range(2000, 2050):
        ep = VAL_DIR / f"seed_{s}"
        if not (ep / "episode.json").exists():
            continue
        meta, S = DS.load_episode(ep)
        if "lift_off" not in meta["phases"]:
            continue
        tg = int(np.argmax(S["label.phase"] == meta["phases"].index("lift_off")))
        rows.append({"seed": s, "checkpoint_step": tg, "planner_outcome": meta["outcome"]["label"], "planner_extraction_complete": bool(meta["outcome"].get("extraction_complete")),
                     "episode_sha256": sha(ep / "steps.npz")})
    return rows


def scenes():
    rows = select_scenes()
    if SCENES.exists():
        old = json.loads(SCENES.read_text())
        assert old["scenes"] == rows, "scene set differs from the predefined one"
        print("scene set unchanged:", [r["seed"] for r in rows])
        return
    DOCS.mkdir(parents=True, exist_ok=True)
    SCENES.write_text(json.dumps({"feature": "V2-F017", "rule": __doc__.split("Scene rule: ")[1].split(" See ")[0].replace("\n", " "), "defined_before_any_continuation": True,
                                  "scenes": rows}, indent=1))
    print([r["seed"] for r in rows])


def run(mode, seed):
    assert mode in ("planner", "verify", "policy")
    sc = {r["seed"]: r for r in json.loads(SCENES.read_text())["scenes"]}
    if seed not in sc:
        sys.exit(f"refused: seed {seed} is not in the predefined scene set")
    pdir = OUT / "planner" / f"seed_{seed}"
    if mode != "planner" and not (pdir / "planner_continuation.npz").exists():
        sys.exit("refused: no planner continuation for this scene")
    if mode == "policy":
        vs = OUT / "verify" / f"seed_{seed}" / "summary.json"
        if not vs.exists() or not json.loads(vs.read_text())["verification"]["bit_identical"]:
            sys.exit("refused: the restoration has not been verified for this scene")
        if sha(CKPT / "model.safetensors") != CKPT_SHA:
            sys.exit("refused: F016 checkpoint differs from the recorded hash")
    reg = json.loads((ROOT / "docs/v1_task/registrations/reg_registration.json").read_text())
    pinned = {**v1_task.frozen(), "v1_task_worker.py": reg["sha256"]["v1_task_worker.py"]}
    bad = [p for p, h in pinned.items() if v2_collect.sha(ROOT / p) != h]
    rel = f"traces/v2/f017/{mode}/seed_{seed}"
    out = ROOT / rel
    if bad or out.exists():
        sys.exit(f"refused: frozen mismatch {bad}, continuation exists {out.exists()}")
    out.mkdir(parents=True)
    v1_task.WORKER = ROOT / "v2_f017_worker.py"
    cfg = {"mode": mode, "expert_dir": str((VAL_DIR / f"seed_{seed}").relative_to(ROOT)), "planner_dir": str(pdir.relative_to(ROOT)), "out_dir": rel, "max_steps": MAX_STEPS, "execute_steps": EXECUTE,
           "image_size": 512, "checkpoint": str(CKPT), "server_python": SERVER_PYTHON, "server_script": "v2_f017_server.py"}
    t0 = time.time()
    r = v1_task.call(seed, "continuation", cfg, out / "monitor_trace.json", out / "worker.log")
    if r is None or "error" in r:
        (out / "error.json").write_text(json.dumps(r, indent=1, default=str))
        sys.exit(f"continuation failed: {(r or {}).get('error', '')[-1500:]}")
    s = json.loads((out / "summary.json").read_text())
    s["wall_s"] = round(time.time() - t0, 1)
    s["provenance"] = {"config": cfg, "frozen_v1_verified": True, "checkpoint_sha256": CKPT_SHA if mode == "policy" else None,
                       "sha256": {p: sha(ROOT / p) for p in ("v2_f017_postgrasp.py", "v2_f017_worker.py", "v2_f017_server.py", "v2_rollout_worker.py", "v2_policy_server.py", "v2_smolvla_eval.py", "v2_f016_fp32.py", "v2_dataset.py", "v2_collect_worker.py")}}
    if mode == "planner":
        s["reproduces_recorded_planner_run"] = reproduces(s, sc[seed])
    (out / "summary.json").write_text(json.dumps(s, indent=1, default=float))
    print(json.dumps({k: s.get(k) for k in ("seed", "mode", "extraction_success", "ended_by", "stop", "steps_from_checkpoint", "reproduces_recorded_planner_run", "verification")}, default=str))


TOL = 1e-5      # recorded observations and actions are float32


def reproduces(s, scene):
    """The re-executed frozen planner is the recorded one: actions and observations agree with the recording to storage
    precision up to the end of the continuation, with the recorded extraction outcome."""
    dv = s["max_abs_deviation_from_recording"]
    worst = max(list(dv["prefix"].values()) + list(dv["continuation"].values()) + [dv["prefix_action"], dv["continuation_action"]])
    return bool(worst <= TOL and s["extraction_success"] == scene["planner_extraction_complete"])


def summary():
    sc = json.loads(SCENES.read_text())["scenes"]
    res = {"feature": "V2-F017", "scenes": [r["seed"] for r in sc], "per_scene": {}, "note": "extraction_success is the skill outcome from the checkpoint; it is not RoboCasa native task success"}
    for r in sc:
        row = {"planner_recorded_extraction_complete": r["planner_extraction_complete"], "checkpoint_step": r["checkpoint_step"]}
        for mode in ("planner", "verify", "policy"):
            p = OUT / mode / f"seed_{r['seed']}" / "summary.json"
            if p.exists():
                s = json.loads(p.read_text())
                row[mode] = {k: s.get(k) for k in ("extraction_success", "ended_by", "stop", "steps_from_checkpoint", "min_arm_clear_m", "min_cup_clear_m_while_carried", "min_cup_clear_m_after_lift", "grasp",
                                                     "cup_rise_max_m", "cup_rise_final_m", "eef_deviation_from_expert", "diagnostics", "final_criteria", "robot_fixture_contact_steps", "gripper_open_commands_after_checkpoint",
                                                     "base_mode_steps_after_checkpoint", "adapter", "reproduces_recorded_planner_run", "verification", "max_abs_deviation_from_recording")}
                row[mode]["fingerprint"] = s["checkpoint"]["fingerprint_sha256"]
            elif (OUT / mode / f"seed_{r['seed']}" / "error.json").exists():
                row[mode] = {"error": json.loads((OUT / mode / f"seed_{r['seed']}" / "error.json").read_text())}
        if "planner" in row and "policy" in row and "fingerprint" in row["policy"]:
            row["same_checkpoint_state_for_planner_and_policy"] = row["planner"]["fingerprint"] == row["policy"]["fingerprint"]
        res["per_scene"][str(r["seed"])] = row
    for mode in ("planner", "policy"):
        rs = [v[mode] for v in res["per_scene"].values() if mode in v and "error" not in v[mode]]
        if rs:
            res[mode] = {"continuations": len(rs), "extraction_success": sum(x["extraction_success"] for x in rs), "ended_by": {e: sum(x["ended_by"] == e for x in rs) for e in sorted({x["ended_by"] for x in rs})},
                         "stop_reasons": [x["stop"]["reason"] for x in rs if x["stop"]], "lifted": sum(x["diagnostics"]["lift_step"] is not None for x in rs), "carried": sum(x["diagnostics"]["carried_step"] is not None for x in rs),
                         "both_pads_at_end": sum(x["grasp"]["both_pads_at_end"] for x in rs), "cup_dropped": sum(x["grasp"]["cup_dropped"] for x in rs)}
    res["same_checkpoint_state"] = [k for k, v in res["per_scene"].items() if v.get("same_checkpoint_state_for_planner_and_policy")]
    (DOCS / "summary.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({m: res.get(m) for m in ("planner", "policy")}, indent=1))


if __name__ == "__main__":
    a = sys.argv
    if len(a) > 1 and a[1] == "scenes":
        scenes()
    elif len(a) > 3 and a[1] == "run":
        run(a[2], int(a[3]))
    elif len(a) > 1 and a[1] == "summary":
        summary()
    else:
        sys.exit(__doc__)
