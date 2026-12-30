#!/usr/bin/env python3
"""Closed-loop policy rollout client (standard library only).

  uv run python v2_rollout.py <seed> <name> <checkpoint/pretrained_model> [max_steps=750] [execute_steps=10] [image_size=512] [state_frame=base]

ONE rollout of a learned policy on that seed in the registered environment -> traces/v2/rollouts/<name>/seed_<seed>/.
Refuses if a frozen V1 file differs from its pinned hash, if the seed is not a training, validation or V1 development seed, or if
the rollout exists. No retry. Simulation only; see the monitor description in v2_rollout_worker.py."""
import json
import sys
import time
from pathlib import Path

import v1_task
import v2_collect

ROOT = Path(__file__).resolve().parent
SERVER_PYTHON = __import__("os").environ.get("V2_POLICY_PYTHON", "/home/user/miniconda3/envs/smolvla/bin/python")

if __name__ == "__main__":
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    seed, name, ckpt = int(sys.argv[1]), sys.argv[2], str(Path(sys.argv[3]).resolve())
    rel = f"traces/v2/rollouts/{name}/seed_{seed}"
    out = ROOT / rel
    reg = json.loads((ROOT / "docs/v1_task/registrations/reg_registration.json").read_text())
    pinned = {**v1_task.frozen(), "v1_task_worker.py": reg["sha256"]["v1_task_worker.py"]}
    bad = [p for p, h in pinned.items() if v2_collect.sha(ROOT / p) != h]
    split = next((k for k, (a, b) in v2_collect.SPLITS.items() if a <= seed <= b), None)
    if bad or split not in ("train", "val", "v1_development") or out.exists():
        sys.exit(f"refused: frozen mismatch {bad}, split {split}, rollout exists {out.exists()}")
    out.mkdir(parents=True)
    v1_task.WORKER = ROOT / "v2_rollout_worker.py"
    cfg = {"checkpoint": ckpt, "server_python": SERVER_PYTHON, "out_dir": rel, "episode_id": f"{name}_seed{seed}", "max_steps": int(sys.argv[4]) if len(sys.argv) > 4 else 750, "execute_steps": int(sys.argv[5]) if len(sys.argv) > 5 else 10,
           "image_size": int(sys.argv[6]) if len(sys.argv) > 6 else 512, "state_frame": sys.argv[7] if len(sys.argv) > 7 else "base"}
    t0 = time.time()
    r = v1_task.call(seed, "rollout", cfg, out / "monitor_trace.json", out / "worker.log")
    r["wall_s"] = round(time.time() - t0, 1)
    r["rollout"] = {"config": cfg, "split": split, "frozen_v1_verified": True, "sha256": {p: v2_collect.sha(ROOT / p) for p in ("v2_rollout.py", "v2_rollout_worker.py", "v2_policy_server.py", "v2_smolvla_eval.py", "v2_dataset.py", "v2_collect_worker.py")}}
    (out / "rollout.json").write_text(json.dumps(r, indent=1, default=str))
    print("V2 rollout", seed, split, json.dumps({k: r.get(k) for k in ("steps", "ended_by", "extraction_success", "grasp_success", "stop", "cup_rise_max_m", "min_arm_clear_m")}), r.get("error", "")[-1500:])
