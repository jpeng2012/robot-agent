#!/usr/bin/env python3
"""V2-F067 training side (training environment's Python): F066's training procedure, unchanged, with another seed
and another output directory. Data, starting checkpoint, optimizer, schedule and steps are F066's.

  python v2_f067_train.py train <B2|B3|C2|C3>      one run (v2_f066_train.train with the run's seed)
  python v2_f067_train.py offline                  open-loop action error of every new checkpoint (F066's function and segments)
  python v2_f067_train.py report                   docs/v2_f067/training.json"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import v2_f066_study as S  # noqa: E402
import v2_f066_train as T66  # noqa: E402
import v2_f067_study as S67  # noqa: E402


def train(run):
    assert run in S67.NEW
    arm, seed = run[0], S67.SEEDS[int(run[1:])]
    S.RUN = {arm: S67.RUN[run]}                                         # this process only: F066's function reads the output directory and the seed here
    S.TRAINING = {**S.TRAINING, "seed": seed}
    T66.train(arm)


def offline():
    S.TRACES = S67.TRACES                                               # outputs under traces/v2/f067/offline; the development segments stay F066's (T66.DEV)
    T66.offline([[f"{run}_{step:06d}", f"{S67.RUN[run]}/checkpoints/{step:06d}/pretrained_model"] for run in S67.NEW for step in S.CHECKPOINTS])


def report():
    """F066's report for the new runs, then the seed of each run and the restarts recorded by the run script."""
    S.TRACES, S.DOCS, S.RUN = S67.TRACES, S67.DOCS, {r: S67.RUN[r] for r in S67.NEW}
    T66.report()
    f = S67.DOCS / "training.json"
    d = json.loads(f.read_text())
    restarts = json.loads((S67.TRACES / "restarts.json").read_text()) if (S67.TRACES / "restarts.json").exists() else {}
    out = {"feature": "V2-F067", "training": {k: v for k, v in d["training"].items() if k != "seed"}, "training_seeds": S67.SEEDS, "merge": d["merge"], "runs": {}}
    for run, v in d["arms"].items():
        init = json.loads((ROOT / S67.RUN[run] / "f066_init.json").read_text())
        out["runs"][run] = {**v, "seed": init["training"]["seed"], "restarts": restarts.get(run, 0)}
    f66 = json.loads((ROOT / "docs" / "v2_f066" / "training.json").read_text())
    out["seed_1_reference"] = {f"{a}1": {k: f66["arms"][a][k] for k in ("run", "steps_per_s", "gradient_norm_max", "loss_logged_every_100_steps", "offline")} for a in "BC"}
    out["frozen_baseline_offline"] = f66.get("frozen_baseline_offline")
    f.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({r: {"seed": v["seed"], "steps_per_s": v["steps_per_s"], "gradient_norm_max": v["gradient_norm_max"], "last_losses": v["loss_logged_every_100_steps"][-5:], "restarts": v["restarts"]} for r, v in out["runs"].items()}, indent=1))


if __name__ == "__main__":
    cmd, a = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    if cmd == "train":
        train(a[0])
    elif cmd == "offline":
        offline()
    elif cmd == "report":
        report()
    else:
        sys.exit(__doc__)
