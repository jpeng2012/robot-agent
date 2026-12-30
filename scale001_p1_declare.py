#!/usr/bin/env python3
"""SCALE001-M3-P1: declare the scene partitions (before any P1 rollout of these scenes, before any candidate exists).

  python3 scale001_p1_declare.py

acquisition (agent-visible):  the 5 frozen M3 acquisition scenes (12 replayed failure cases) + one absent-object scene
                              per mug-free task
dev_validation / internal_confirmation: new diagnostic hanging_mug seeds that received an instruction (9300-9319 pool,
                              generation stopped after 13), ranked by sha256('scale001-p1|scene|hanging_mug|<seed>'):
                              ranks 1-6 -> dev_validation, 7-12 -> internal_confirmation, the rest unused; absent-object
                              scenes per task ranked the same way: 1 -> acquisition, 2 -> dev_validation, 3 -> confirmation.
Never used: the M3 confirmation pool (3118 3106 3117 3110 3111 3100 3115 3101), held-out 8000-8029, the M3-evaluated
validation scenes (3116 3112 3104 3113 3103), the unused M3 validation scenes 3102 3105, and every earlier seed."""
import hashlib
import json
from pathlib import Path

R = Path(__file__).resolve().parent
EXCLUDED = [3118, 3106, 3117, 3110, 3111, 3100, 3115, 3101, 3116, 3112, 3104, 3113, 3103, 3102, 3105] + list(range(8000, 8030))


def rank(task, seeds):
    return sorted(seeds, key=lambda s: hashlib.sha256(f"scale001-p1|scene|{task}|{s}".encode()).hexdigest())


def main():
    acq = sorted({c["env_seed"] for c in json.load(open(R / "docs/scale001/m3/acq_cases.json"))["cases"]})
    diag = sorted(int(k.split("|")[1]) for k in json.load(open(R / "docs/scale001/p1/instructions_diag.json"))["pairs"])
    absent = json.load(open(R / "docs/scale001/p1/instructions_absent.json"))["pairs"]
    hm = rank("hanging_mug", diag)
    parts = {"acquisition": [f"hanging_mug|{s}" for s in acq], "dev_validation": [f"hanging_mug|{s}" for s in hm[:6]], "internal_confirmation": [f"hanging_mug|{s}" for s in hm[6:12]]}
    for task in sorted({k.split("|")[0] for k in absent}):
        r = rank(task, [int(k.split("|")[1]) for k in absent if k.startswith(task + "|")])
        for p, s in zip(("acquisition", "dev_validation", "internal_confirmation"), r):
            parts[p].append(f"{task}|{s}")
    every = [int(sc.split("|")[1]) for v in parts.values() for sc in v]
    assert not set(every) & set(EXCLUDED) and len(every) == len(set(map(tuple, (sc.split("|") for v in parts.values() for sc in v))))
    out = {"declared": "2026-12-03, before any P1 rollout of the new scenes and before any candidate exists", "rule": __doc__.split("\n\n", 1)[1],
           "partitions": parts, "unused_with_instruction": [f"hanging_mug|{s}" for s in hm[12:]], "excluded_never_used": EXCLUDED,
           "grouping": "by scene (task|seed): all keyframes of a scene belong to one partition"}
    (R / "docs/scale001/p1/diagnostic_scenes.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(parts, indent=1))


if __name__ == "__main__":
    main()
