#!/usr/bin/env python3
"""V2 demonstration collection client (standard library only).

  uv run python v2_collect.py episode <seed> [<dataset_dir>] [<image_size>]
      ONE registered attempt of the frozen V1 pipeline on that seed, recorded as traces/v2/<dataset_dir>/seed_<seed>/
      (default: pilot) with the three policy cameras at image_size x image_size (default 512)

Refuses if a frozen V1 file differs from its pinned hash, if the seed is in the historical held-out blocks (80-259), in the test
split or in no split, or if the episode exists. One attempt per seed, no retry; failures and monitor stops are recorded as such."""
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import v1_task

ROOT = Path(__file__).resolve().parent
WORKER = ROOT / "v2_collect_worker.py"
SPLITS = {"v1_development": (0, 79), "train": (1000, 1999), "val": (2000, 2099), "test": (2100, 2299)}      # as v2_dataset.SPLITS, without the reserved block


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] != "episode":
        sys.exit(__doc__)
    seed, name = int(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else "pilot"
    rel = f"traces/v2/{name}/seed_{seed}"
    out = ROOT / rel
    reg = json.loads((ROOT / "docs/v1_task/registrations/reg_registration.json").read_text())
    pinned = {**v1_task.frozen(), "v1_task_worker.py": reg["sha256"]["v1_task_worker.py"]}
    bad = [p for p, h in pinned.items() if sha(ROOT / p) != h]
    split = next((k for k, (a, b) in SPLITS.items() if a <= seed <= b), None)
    if split == "test":                                                # the test split is not opened by this client
        split = None
    if bad or split is None or (out / "episode.json").exists():
        sys.exit(f"refused: frozen mismatch {bad}, split {split}, episode exists {(out / 'episode.json').exists()}")
    out.mkdir(parents=True, exist_ok=True)
    v1_task.WORKER = WORKER                                            # same worker protocol and launcher as the V1 client
    size = int(sys.argv[4]) if len(sys.argv) > 4 else 512
    cfg = {**reg["config_common"], "out_dir": rel, "grasp_dir": f"{rel}/grasps", "episode_id": f"{name}_seed{seed}", "width": size, "height": size}
    t0 = time.time()
    r = v1_task.call(seed, "collect", cfg, out / "v1_trace.json", out / "worker.log")
    r["wall_s"] = round(time.time() - t0, 1)
    r["collection"] = {"git_head": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip(), "frozen_v1_verified": True,
                       "sha256": {p: sha(ROOT / p) for p in ("v2_collect.py", "v2_collect_worker.py", "v2_dataset.py")}}
    (out / "collection.json").write_text(json.dumps(r, indent=1, default=str))
    print("V2 collect", seed, split, r.get("episode"), r.get("n_steps"), json.dumps(r.get("outcome")), r.get("error", "")[-1500:])
