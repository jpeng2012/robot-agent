#!/usr/bin/env python3
"""SCALE001-M10 C1 m10c1_comp1 datasets (user turn 33). Trusted side, policy interpreter, CPU:
  <policy python> -B m10_comp_data.py    -> external/scale001/out/m10c1_comp/{dev,withheld}/*.npz and the two manifests
Frames: the at-rest, pre-contact keyframes of the 20 baseline records (a, b: the first two observations, same pose; c: the
keyframe before the descent). Development = the 14 records the approved export inventory lets an agent see; withheld = the 6
it already withheld (c1_export_revalidation, turn 18/20: a text coincidence rule, nothing to do with this experiment).
Files hold images, eef_pose and elapsed_s only: no seed, outcome, truth or record id."""
import hashlib
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
EXT = ROOT.parent / "external/scale001/out"
OUT = EXT / "m10c1_comp"
DOCS = ROOT / "docs/scale001/m10/c1/comp1"
COLLECTIONS = ("m10c1_collect12", "m10c1_collect8")


def build():
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    man = {"dev": [], "withheld": []}
    for c in COLLECTIONS:
        for e in json.loads((EXT / "m10c1" / c / "collection_report.json").read_text())["experiences"]:
            part = "dev" if e["exportable"] else "withheld"
            rec_f = EXT / "m10c1" / c / "experience" / e["id"] / "record.json"
            rec, F = json.loads(rec_f.read_text()), np.load(rec_f.with_name("frames.npz"))
            steps, dec = {s["observation"]: s for s in rec["steps"]}, {d["observation"]: d["evidence"] for d in rec["decisions"]}
            obs = [o for o in sorted({int(k[1:4]) for k in F.files}) if re.search(r" ph=P[01] | ph=P2 descend", dec[o])]
            assert len(obs) == 3 and obs[:2] == [0, 1], (c, e["id"], obs)
            r = ("r" if part == "dev" else "h") + f"{1 + len(man[part]) // 3:02d}"
            (OUT / part).mkdir(parents=True, exist_ok=True)
            for o, tag in zip(obs, "abc"):
                f = OUT / part / f"{r}_{tag}.npz"
                np.savez_compressed(f, **{f"images/{cam}": F[f"o{o:03d}_{cam}"] for cam in ("head", "right_wrist", "left_wrist")},
                                    eef_pose=np.array(steps[o]["eef_pose"]), elapsed_s=np.array(steps[o]["elapsed_s"]))
                man[part].append({"id": f"{r}/{tag}", "file": f.name, "sha256": sha(f), "elapsed_s": round(steps[o]["elapsed_s"], 2), "eef_pose": [round(v, 4) for v in steps[o]["eef_pose"]],
                                  "source": {"collection": c, "experience": e["id"], "observation": o, "record_sha256": sha(rec_f)}})
    import cv2
    F = np.load(OUT / "dev/r01_a.npz")                                     # the two example images of the first message
    for cam in ("head", "right_wrist"):
        (OUT / "examples").mkdir(exist_ok=True)
        cv2.imwrite(str(OUT / f"examples/r01_a_{cam}.png"), F[f"images/{cam}"][..., ::-1])
    DOCS.mkdir(parents=True, exist_ok=True)
    for part, rows in man.items():
        (DOCS / f"{part}_manifest.json").write_text(json.dumps({"partition": part, "records": len(rows) // 3, "frames": len(rows), "agent_visible": part == "dev",
                                                               "note": "source fields are trusted-side only" if part == "dev" else "trusted side only: never mounted, listed or named in a session", "items": rows}, indent=1) + "\n")
    return {p: (len(v) // 3, len(v)) for p, v in man.items()}


if __name__ == "__main__":
    print(build())
