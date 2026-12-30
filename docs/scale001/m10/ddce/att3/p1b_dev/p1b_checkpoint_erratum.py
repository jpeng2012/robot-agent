"""P1b erratum: which learned-skill checkpoint did each worker really serve? CPU; reads evidence, changes none.
Three sources: the path each worker's policy server wrote into its own statistics file, the launch checks' hash of the weights,
and the hash of the same file today. Writes p1b_checkpoint_erratum.json."""
import collections
import glob
import gzip
import hashlib
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]


def named(x):
    if isinstance(x, dict):
        if "model_sha256" in x and "name" in x:
            return x
        for v in x.values():
            r = named(v)
            if r:
                return r
    return None


def checks(x):
    if isinstance(x, dict):
        for k, v in x.items():
            if k == "checkpoint" and isinstance(v, dict) and "sha256" in v:
                yield v
            else:
                yield from checks(v)


def main():
    os.chdir(ROOT)
    served, stages = collections.Counter(), collections.defaultdict(collections.Counter)
    arms = collections.Counter()
    for f in sorted(glob.glob("out/att3p1b*/**/*.server.log.norm.json", recursive=True)):
        p = os.path.relpath(json.loads(Path(f).read_text())["checkpoint"], ROOT)
        served[p] += 1
        stages[f.split("/")[1]][p] += 1
        rows = Path(f[:-len(".server.log.norm.json")])
        if rows.exists():
            for x in rows.read_text().splitlines():
                b = ((json.loads(x).get("branches") or {}).get("refusal") or {}).get("runs") or {}
                arms.update({a: sum(bool(r.get("executed")) for r in v.values()) for a, v in b.items()})
    pre = collections.Counter()
    for f in sorted(glob.glob("out/att3p1b*/preflight*.json")):
        pre.update((c["sha256"], os.path.basename(os.path.dirname(c["resolved"]))) for c in checks(json.loads(Path(f).read_text())))
    wrong = collections.Counter()
    for f in sorted(glob.glob("out/att3p1b*/round0/*.reference.json.gz")):
        n = named(json.loads(gzip.open(f).read()))
        wrong[(n["name"], n["run"], n["model_sha256"])] += 1
    now = {}
    for p in served:
        h = hashlib.sha256()
        with open(ROOT / p / "model.safetensors", "rb") as g:
            for b in iter(lambda: g.read(1 << 22), b""):
                h.update(b)
        now[p] = h.hexdigest()
    out = {"served_by_worker_logs": dict(served), "served_per_stage": {k: dict(v) for k, v in stages.items()}, "sha256_today": now,
           "launch_check_hashes": [{"sha256": a, "step": b, "n": n} for (a, b), n in pre.items()], "named_in_sealed_references": [{"name": a, "run": b, "sha256": c, "n": n} for (a, b, c), n in wrong.items()],
           "executed_runs_per_arm_in_workers_checked": dict(sorted(arms.items()))}
    (HERE / "p1b_checkpoint_erratum.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
