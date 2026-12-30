#!/usr/bin/env python3
"""F033 simulator side (simulator environment's Python). No new harness: the frozen F028, F029, F031 and F032 rollout
code runs unchanged, with one of two inference modes for the policy server.

  legacy      F028's server (v2_f028_goal.py serve), untouched: the preprocessing every checkpoint was trained with
  corrected   v2_f033_norm.py serve: same checkpoint, state normalized with the corrected contract (a counterfactual
              evaluation of a checkpoint trained with the legacy contract)

  python v2_f033_worker.py e1 <mode> <s1000|s2000> <first> <n>          drawer: F032's E3 scenes, start / control / treatment checkpoint
  python v2_f033_worker.py f028 <mode> <checkpoint name> <set>          one of the five F028 sets
  python v2_f033_worker.py stack <mode> <e1|e2> <s1000|s2000> <first> <n>   F030 scenes (e1) or F031's unseen-distractor scenes (e2)
  python v2_f033_worker.py hist <mode> <scene id>                        F029's drawer scene with the frozen F028 checkpoints (historical check)

Scenes, entry states, goals, action-sampling seeds, budgets, predicates, controller and monitor are those of the frozen
harnesses; the only difference between the modes is the server command."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import v2_f028_worker as W  # noqa: E402
import v2_f033_validate as V  # noqa: E402


class CorrectedClient(W.PolicyClient):
    """F028's PolicyClient with the corrected-contract server; the request protocol is unchanged."""

    def __init__(self, ckpt, log):
        self.proc = subprocess.Popen([W.TRAIN_PY, str(ROOT / "v2_f033_norm.py"), "serve", str(ckpt)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(log, "w"), text=True, cwd=ROOT,
                                     env={**os.environ, "HF_HUB_OFFLINE": "1", "F033_NORM_STATS": str(log) + ".norm.json"})
        ready = json.loads(self.proc.stdout.readline())
        assert ready.get("ready"), ready
        self.image_mode, self.swap, self.goal_override = "normal", None, None
        self.begin(0)


def use(mode):
    assert mode in V.MODES, mode
    if mode == "corrected":
        W.PolicyClient = CorrectedClient


def e1(mode, start, first, n):
    import v2_f032_worker as X32
    use(mode)
    X32.e3_runs(start, first, n, V.TRACES / "e1" / mode / f"runs_{start}_{first}.jsonl")


def f028(mode, model, st):
    use(mode)
    out = V.TRACES / "f028" / mode / model / f"{st}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    W.rollout(ROOT / V.CKPT[model], ROOT / "traces/v2/f028/eval" / f"{st}.json", out)


def stack(mode, which, start, first, n):
    import v2_f031_worker as X31
    use(mode)
    X31.P.MODELS = dict(V.CKPT)
    d = V.TRACES / "stack" / mode / which
    d.mkdir(parents=True, exist_ok=True)
    if which == "e2" and not (d / "eligibility_0.jsonl").exists():
        shutil.copy(ROOT / "traces/v2/f031/e2/eligibility_0.jsonl", d / "eligibility_0.jsonl")          # F031's recorded eligibility pass, not re-run
    {"e1": X31.e1, "e2": X31.e2_runs}[which](first, n, d / f"{which}_{start}_{first}.jsonl", ",".join(V.TRIOS[start]))


def hist(mode, scene_id):
    """F029's drawer evaluation, unchanged, for the frozen F028 checkpoints; F033's trace directory."""
    import v2_f029_transfer as T
    import v2_f029_worker as W9
    use(mode)
    T.CHECKPOINTS = dict(V.HIST)
    T.TRACES = V.TRACES / "hist" / mode
    T.TRACES.mkdir(parents=True, exist_ok=True)
    scenes = json.loads((ROOT / "docs/v2_f029/scenes.json").read_text())
    scenes["diagnostic_subset"]["C_drawer"] = []                        # no image-zeroing runs
    f = T.TRACES / "scenes.json"
    f.write_text(json.dumps(scenes))
    W9.drawer(f, scene_id, str((T.TRACES / "runs").relative_to(ROOT)))


if __name__ == "__main__":
    cmd, a = sys.argv[1], sys.argv[2:]
    if cmd == "e1":
        e1(a[0], a[1], int(a[2]), int(a[3]))
    elif cmd == "f028":
        f028(a[0], a[1], a[2])
    elif cmd == "stack":
        stack(a[0], a[1], a[2], int(a[3]), int(a[4]))
    elif cmd == "hist":
        hist(a[0], a[1])
    else:
        sys.exit(__doc__)
