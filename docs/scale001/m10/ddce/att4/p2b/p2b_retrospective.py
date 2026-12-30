"""Do the defects Codex found in ATT4-P2B's bench and verifier also touch archived results? (CPU; reads out/, changes nothing there; writes p2b_retrospective.json)"""
import collections
import gzip
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "p2"), str(HERE.parent / "p1"), str(HERE.parent / "hand_model")]
import numpy as np  # noqa: E402
import p1_record as RC  # noqa: E402
import p2b_verify as V  # noqa: E402

ROOT = HERE.parents[5]
RUNS = {"ATT3-P1b core": "out/att3p1b_att2", "ATT4-P1": "out/att4_p1", "ATT4-P2A": "out/att4_p2a"}


def rows(folder):
    for f in sorted(Path(folder).rglob("w*_P1A.jsonl")):
        for line in f.read_text().splitlines():
            yield f, json.loads(line)


def moves(x):
    """Every executed move anywhere in a row: dictionaries with `complete` and `grasped`."""
    if isinstance(x, dict):
        if "grasped" in x and "complete" in x and "candidate" in x and x.get("steps"):
            yield x
        else:
            for v in x.values():
                yield from moves(v)
    elif isinstance(x, list):
        for v in x:
            yield from moves(v)


def stages(folder):
    """The new judge's stages for every recorded pick-and-place of the matched arms and the single-object benches."""
    n, bad = collections.Counter(), []
    idx = sorted((folder / "paths").glob("*_index.jsonl"))
    for f in idx:
        got, problems = V.paths(folder, int(f.name[1:3]))
        bad += problems
        for label, (z, st) in got.items():
            if label.endswith("episode"):
                continue
            keep = z["phase"] != "reset"
            names, W, t = st["objects"], np.array(st["world_to_skill"]["R"]), np.array(st["world_to_skill"]["t"])
            P = z["object_pos"] @ W.T + t
            owner = {g["id"]: g["owner"] for g in st["geoms"] if g["owner"] != "hand"}
            robot = {i for i, x in enumerate(st["geom_names"]) if x.startswith(("robot0", "gripper0", "mobilebase0"))}
            both, any_ = np.zeros((len(names), len(keep), 2), bool), np.zeros((len(names), len(keep)), bool)
            for q, (a, b) in zip(np.asarray(z["c_row"]).astype(int), z["c_geom"]) if len(z["c_row"]) else ():
                for g, o in ((int(a), owner.get(int(b))), (int(b), owner.get(int(a)))):
                    if g in robot and o:
                        any_[names.index(o), q] = True
                        for k, tag in enumerate(("finger1", "finger2")):
                            both[names.index(o), q, k] |= tag in st["geom_names"][g]
            task = np.nonzero(keep)[0]
            for seg in V.segments({k: z[k][task] for k in ("active", "skill")}) if len(task) else []:
                seg = task[seg]
                if not (z["skill"][seg] == "place").any() or not (z["skill"][seg] == "reach_to_grasp").any():
                    continue
                lim = z["w_limit_m"][seg]
                w = float(np.nanmin(lim)) if np.isfinite(lim).any() else None
                m = V._move(z, P, both, any_, seg, names, None)
                n["moves"] += 1
                seen = m["grasp_frames"] >= V.HELD_FRAMES and m["lifted_mm"] >= 10 and m["released"]
                n["grasp, lift and release all seen"] += seen
                n["held opening"] += w is not None
    return dict(n), bad


def main():
    out = {}
    for name, folder in RUNS.items():
        d = ROOT / folder
        x = out[name] = {}
        if (d / "RUN.json").exists():
            r = json.loads((d / "RUN.json").read_text())
            x["run"] = {"end": r["end"], "workers": len(r["processes"]), "all_ended_well": all(p["rc"] == 0 for p in r["processes"])}
        c, ends, over, dup = collections.Counter(), [], [], 0
        for f, row in rows(d):
            for m in moves(row):
                c["moves"] += 1
                c["grasped, but not scored complete, and no stop"] += bool(m["grasped"] and not m["complete"] and not m.get("stop"))
                c["contract stops"] += str(m.get("stop") or "").startswith("contract")
                c["any stop"] += bool(m.get("stop"))
            runs = ((row.get("branches") or {}).get("refusal") or {}).get("runs") or {}
            for arm, reps in runs.items():
                dup += sorted(reps) != ["1", "2", "3"]
                over += [(arm, v["steps"]) for v in reps.values() if isinstance(v, dict) and (v.get("steps") or 0) > 750]
        for f in sorted(d.glob("w*_a?.jsonl")):
            for line in f.read_text().splitlines():
                m = json.loads(line).get("move") or {}
                c["single-object moves"] += bool(m)
                c["single-object contract stops"] += str((m or {}).get("stop") or "").startswith("contract")
                c["single-object stops of any kind"] += bool((m or {}).get("stop"))
        x["moves"], x["arms_without_exactly_three_repeats"], x["runs_over_750_steps"] = dict(c), dup, over
        if (d / "paths").exists():
            k = RC.completeness(d / "paths")
            x["recorder"] = {"workers": len(k), "complete": sum(v["complete"] for v in k.values()), "steps": sum(v["steps"] or 0 for v in k.values())}
            x["stages"], x["path_problems"] = stages(d)
    (HERE / "p2b_retrospective.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
