"""ATT4-P2A: how far does the learned skill's real path differ from the path contract H checks? (CPU, recorded ATT4-P1 paths)

The answer fixes contract H's required clearance BEFORE any new run; it is never read at run time.
For each recorded pick-and-place a neighbour is placed offline beside it. Per phase group:
    shortfall = clearance the check predicts (boxes, requested path, estimated own pose) - clearance the real hulls had on the recorded path
A positive shortfall is room the check promised and the motion did not keep.
The check sees everything with an error, uniform: neighbour position within 5 mm (the 95th percentile of the estimate's error), its yaw and the object's
own within 0.10 rad, and every half width and half height, the object's own too, within 2 mm. (The object's own position error is the trial's.)

RULE for contract H's required clearance, fixed before reading the table below: the smallest whole millimetre at which no accepted move
of the learned skill (full opening, or partial shown "open") overlapped a neighbour in truth, plus 1 mm. Writes p2_calibration.json."""
import collections
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "p1"), str(HERE.parent / "hand_model")]
import numpy as np  # noqa: E402
import p1_handpaths as HP  # noqa: E402
import p2_model as M  # noqa: E402

hm, ST = HP.hm, HP.ST
USED = ("learned/full", "learned/open partial")
GROUP = {"entry": "open", "approach": "open", "descent": "open", "closure": "open", "lift": "carry", "transport": "carry", "placement": "carry", "lower": "carry", "release": "leave", "retreat": "leave"}
N_NB, SEED, NEAR_M, POS_ERR_M, YAW_ERR, SIZE_ERR_M = 100, 20261223, 0.030, 0.005, 0.10, 0.002


def requests():
    """{(worker tag, label): (object, estimated source, target, candidate)} of the single-object trials."""
    import v2_f046_worker as W46
    out = {}
    for f in sorted((HP.PATHS.parent).glob("w*_a?.jsonl")):
        for r in map(json.loads, f.read_text().splitlines()):
            if r.get("valid") and r["move"].get("grasped"):
                out[(f.name[:3], "|".join(str(r[k]) for k in ("step", "object", "seed", "scene", "opening", "view")))] = (r, W46.scene_for(r["seed"], r["object"]))
    return out


def main():
    real, box, rng = HP.Paths(), M.Boxes(), np.random.default_rng(SEED)
    req, D = requests(), HP.deployed_steps()
    short, whole, live = collections.defaultdict(list), collections.defaultdict(list), collections.defaultdict(list)
    for (tag, label), z, st in HP.runs():
        if (tag, label) not in req:
            continue
        r, scene = req[(tag, label)]
        z = HP.task_only(z, tag, label, D)
        kind = f"{'scripted' if r['step'] == 'a1' else 'learned'}/{'full' if r['w_m'] is None else r['view'] + ' partial'}"
        W, t = HP.frame(st)
        for idx in HP.moves(z):
            ph = HP.phases(z, idx)
            if not {"closure", "release", "transport"} <= set(ph):
                continue
            i = int(z["active"][idx[0]])
            name, half = st["objects"][i], st["half_size_m"][st["objects"][i]]
            p0, R0 = W @ z["object_pos"][idx[0], i] + t, W @ z["object_mat"][idx[0], i].reshape(3, 3)
            e = r["move"]["pre_grasp_error"]
            src = (p0[0] + e[0], p0[1] + e[1], math.atan2(R0[1, 0], R0[0, 0]) + e[2])
            d, cand = z["destination"][idx[-1]], hm.Q.cand_from_id(r["move"]["candidate"])
            start = (W @ z["grip_pos"][idx[0]] + t, W @ z["grip_mat"][idx[0]].reshape(3, 3))
            w = r["w_m"] or hm.FULL
            grip = [(W @ z["grip_pos"][k] + t, W @ z["grip_mat"][k].reshape(3, 3), np.abs(z["qpos_finger"][k]), p in HP.CARRY) for k, p in zip(idx, ph)]
            for _ in range(N_NB):
                n, h, p, R = HP.virtual(rng, z, idx, ph, st)
                ps, Rs = W @ p + t, W @ R
                er, ea = POS_ERR_M * math.sqrt(rng.uniform()), rng.uniform(-math.pi, math.pi)
                off = lambda: rng.uniform(-SIZE_ERR_M, SIZE_ERR_M)                                                # noqa: E731
                own = (ST.kind(name), float(max(half[:2])) + off(), ST.HALF_H[name] + off())
                seen = (*src[:2], src[2] + rng.uniform(-YAW_ERR, YAW_ERR))
                solid = (n, ST.kind(n), h[0] + off(), h[2] + off(), ps[0] + er * math.cos(ea), ps[1] + er * math.sin(ea), math.atan2(Rs[1, 0], Rs[0, 0]) + rng.uniform(-YAW_ERR, YAW_ERR))
                c = M.clearance(box, own, seen, tuple(d), cand, [solid], w=w, start=start)                        # the run-time call
                x = HP.measure(real, z, idx, ph, st, [(n, h, p, R)])
                whole[kind].append((1000 * min(v[0] for v in c.values()), min([v for v in x["real"].values()] + [v for v in x["object"].values()])))
                if kind in USED and whole[kind][-1][0] >= 10:            # the live guard's own function at the recorded hand poses
                    nb, held = box.neighbours([solid]), M.held_pose(own, seen, cand)
                    live[kind].append((1000 * min(M.live_clearance(box, nb, own, held, *g)[0] for g in grip), whole[kind][-1][1]))
                for g in ("open", "carry", "leave"):
                    a = min((v[0] * 1000, v[2]) for q, v in c.items() if ("leave" if q == "retreat" else GROUP[q]) == g)
                    b = min([v for q, v in {**x["real"]}.items() if GROUP.get(q) == g] + [v for q, v in x["object"].items() if GROUP.get(q) == g])
                    if a[0] < 1000 * NEAR_M:                             # only neighbours near enough to matter
                        short[(kind, g)].append((a[0] - b, a[0], b))
    q = lambda v, f: round(float(np.quantile([a for a, *_ in v], f)), 1)                                      # noqa: E731
    out = {"schema": "att4.p2.calibration.v1", "neighbours_per_move": N_NB, "only_predicted_below_mm": 1000 * NEAR_M,
           "shortfall_mm": {f"{k}/{g}": {"n": len(v), "median": q(v, .5), "q95": q(v, .95), "q99": q(v, .99), "max": q(v, 1.0)} for (k, g), v in sorted(short.items())}}
    out["whole_move"] = {f"{m} mm": {k: {"accepted": len(a := [b for p, b in v if p >= m]), "overlap": sum(b < 0 for b in a), "below_2mm": sum(b < 2 for b in a), "worst_mm": round(min(a), 1)} for k, v in sorted(whole.items())} for m in range(0, 17)}
    out["live_guard_on_moves_accepted_at_10_mm"] = {k: {"moves": len(v), "recorded_trials": 24 * (1 if k.endswith("full") else 2), **{f"stopped_below_{g}_mm": sum(a < g for a, _ in v) for g in (0, 2, 4, 6, 8)}, "lowest_seen_mm": round(min(a for a, _ in v), 1), "lowest_real_mm": round(min(b for _, b in v), 1)} for k, v in live.items()}
    used = [x for k in USED for x in whole[k]]
    m = next(m for m in range(0, 60) if not any(b < 0 for p, b in used if p >= m))
    out["rule"] = {"smallest_mm_without_overlap": m, "required_clearance_mm": m + 1, "moves": len(used)}
    (HERE / "p2_calibration.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
