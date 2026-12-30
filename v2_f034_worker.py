#!/usr/bin/env python3
"""F034 simulator side (simulator environment's Python). The frozen F028, F031 and F032 rollout code runs unchanged;
every policy server is the corrected-contract server with the compatibility check (v2_f034_train.py serve).

  python v2_f034_worker.py prepare <first> <n>               E2 scenes: the frozen planner from reset to its verified grasp (no policy)
  python v2_f034_worker.py e2_expert <first> <n>             F028's scripted expert from the E2 entry states (reference, no policy)
  python v2_f034_worker.py e1 <s1000|s2000> <first> <n>      F032's 49 frozen drawer scenes, the F034 treatment
  python v2_f034_worker.py e2 <s1000|s2000> <first> <n>      E2 eligible scenes: start, control, F034 treatment
  python v2_f034_worker.py f028 <model> <set>                one of the five F028 sets
  python v2_f034_worker.py stack <e1|e2> <s1000|s2000>       F030 condition B scenes (e1) or F031's unseen-distractor scenes (e2), the F034 treatment

Scenes, entry states, goals, action-sampling seeds, budgets, predicates, controller and monitor are those of the frozen
harnesses. E2 scene records and snapshots are written under traces/v2/f034/scenes."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import v2_f028_worker as W  # noqa: E402
import v2_f029_transfer as T  # noqa: E402
import v2_f032_worker as X32  # noqa: E402
import v2_f034_retrain as P  # noqa: E402


class Client(W.PolicyClient):
    """F028's PolicyClient with F034's server; the request protocol is unchanged."""

    def __init__(self, ckpt, log):
        self.proc = subprocess.Popen([W.TRAIN_PY, str(ROOT / "v2_f034_train.py"), "serve", str(ckpt)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(log, "w"), text=True, cwd=ROOT,
                                     env={**os.environ, "HF_HUB_OFFLINE": "1", "F033_NORM_STATS": str(log) + ".norm.json"})
        ready = json.loads(self.proc.stdout.readline())
        assert ready.get("ready"), ready
        self.image_mode, self.swap, self.goal_override = "normal", None, None
        self.begin(0)


W.PolicyClient = Client


class Scene(X32.Scene):
    """F032's drawer scene with its record and snapshot under a given directory."""

    def __init__(self, seed, root, render=True, tag="w"):
        super().__init__(seed, render=render, tag=tag)
        self.dir = Path(root) / "scenes" / f"seed_{seed}"


def prepare(first, n):
    for seed in P.E2_ATTEMPT_SEEDS[first:first + n]:
        d = P.TRACES / "scenes" / f"seed_{seed}"
        if (d / "scene.json").exists():
            continue
        d.mkdir(parents=True, exist_ok=True)
        for attempt in (1, 2):                                          # F032's rule: an error is re-run once; a second error is recorded as an exclusion
            try:
                sc = Scene(seed, P.TRACES, render=False)
                rec = sc.prepare(None)
                sc.close()
                break
            except Exception as e:
                rec = {"seed": int(seed), "eligible": False, "exclusion": f"0 scene preparation raised an error twice: {type(e).__name__}: {str(e)[:200]}", "t_entry": None, "t_close": None, "t_verified": None, "wall_s": 0}
                if attempt == 2:
                    (d / "scene.json").write_text(json.dumps(rec, indent=1))
        print(seed, "eligible" if rec["eligible"] else rec["exclusion"], rec["t_entry"], rec["t_close"], rec["t_verified"], round(rec["wall_s"]), "s", flush=True)


def _eligible():
    return json.loads((P.DOCS / "manifests.json").read_text())["E2"]["eligible"]


def e2_expert(first, n):
    out = P.TRACES / "e2" / f"expert_{first}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["seed"] for l in out.read_text().splitlines()} if out.exists() else set()
    with open(out, "a") as f:
        emit = X32._emitter(f)
        for s in _eligible()[first:first + n]:
            if s in done:
                continue
            sc = Scene(s, P.TRACES, render=False)
            sc.load()
            ok = sc.enter()
            ent = sc.entry_state()
            o, _ = sc.run(W.expert(sc.sim))
            emit(seed=s, restore_identical=ok, entry=ent, expert=o)
            print(s, T.outcomes(o), flush=True)
            sc.close()


def _runs(seeds, models, root, out, tag):
    """v2_f032_worker.e3_runs' loop for a given scene directory and model list."""
    out.parent.mkdir(parents=True, exist_ok=True)
    done = X32._done(out)
    pols = {m: Client(ROOT / P.CKPT[m], str(out.parent / f"server_{m}_{out.stem}.log")) for m in models}
    with open(out, "a") as f:
        emit = X32._emitter(f)
        for s in seeds:
            if s in done:
                continue
            sc, line = Scene(s, root, tag=tag), {}
            sc.load()
            for m, p in pols.items():
                ok = sc.enter()
                o, _ = sc.run(p, p)
                emit(kind="run", seed=s, model=m, restore_identical=ok, **o)
                line[m] = (T.outcomes(o)["reach"], T.outcomes(o)["stable_grasp"])
            emit(kind="done", seed=s)
            print(s, line, flush=True)
            sc.close()
    for p in pols.values():
        p.close()


def e1(start, first, n):
    seeds = json.loads((X32.P.DOCS / "manifests.json").read_text())["E3"]["eligible"][first:first + n]
    _runs(seeds, [f"f034_{start}"], X32.P.TRACES, P.TRACES / "e1" / f"runs_{start}_{first}.jsonl", f"f034e1_{start}")


def e2(start, first, n):
    _runs(_eligible()[first:first + n], list(P.E2_TRIO[start]), P.TRACES, P.TRACES / "e2" / f"runs_{start}_{first}.jsonl", f"f034e2_{start}")


def f028(model, st):
    out = P.TRACES / "f028" / model / f"{st}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    W.rollout(ROOT / P.CKPT[model], ROOT / "traces/v2/f028/eval" / f"{st}.json", out)


def stack(which, start):
    import v2_f031_worker as X31
    X31.P.MODELS = dict(P.CKPT)
    d = P.TRACES / "stack" / which
    d.mkdir(parents=True, exist_ok=True)
    if which == "e2" and not (d / "eligibility_0.jsonl").exists():
        shutil.copy(ROOT / "traces/v2/f031/e2/eligibility_0.jsonl", d / "eligibility_0.jsonl")          # F031's recorded eligibility pass, not re-run
    {"e1": X31.e1, "e2": X31.e2_runs}[which](0, 100, d / f"{which}_{start}_0.jsonl", f"f034_{start}")


if __name__ == "__main__":
    cmd, a = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    if cmd == "prepare":
        prepare(int(a[0]), int(a[1]))
    elif cmd == "e2_expert":
        e2_expert(int(a[0]), int(a[1]))
    elif cmd == "e1":
        e1(a[0], int(a[1]), int(a[2]))
    elif cmd == "e2":
        e2(a[0], int(a[1]), int(a[2]))
    elif cmd == "f028":
        f028(a[0], a[1])
    elif cmd == "stack":
        stack(a[0], a[1])
    elif cmd == "prepare_done":
        print(sum((P.TRACES / "scenes" / f"seed_{s}" / "scene.json").exists() for s in P.E2_ATTEMPT_SEEDS), "of", len(P.E2_ATTEMPT_SEEDS))
    else:
        sys.exit(__doc__)
