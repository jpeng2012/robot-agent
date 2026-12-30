"""ATT4-P2B design: where does a fully open hand really not fit, while a narrower one does? (CPU geometry only; nothing is stepped)

Real hand hulls (hm.Hand) against candidate scenes, over a grasp search far wider than the deployed one: every closing direction the object
allows, tilts, heights, and the hand shifted off the object's centre in both directions (an off-centre grasp is an existing action too).

  cup    one object in a round container that cannot be moved: inner radius r, wall 40 mm high and 4 mm thick
  ring   the same object between four loose cubes, one per side, at face distance d: each can be picked up and moved away
  D14    P1b's case, on its estimated scene

Writes p2b_geometry.json."""
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / d) for d in ("p2", "p1", "hand_model")]
import numpy as np  # noqa: E402
import p2_model as M  # noqa: E402
import hm_study as ST  # noqa: E402

hm = M.hm
WALL_H, WALL_T, N_WALL = 0.040, 0.004, 10
SIDE_MIN_M = 0.007                                                      # least room per side between finger and object (contract A)
HEIGHTS, TILTS = (0.0, 0.006, 0.012), (-10, 0, 10)
SHIFTS = np.arange(-0.030, 0.0301, 0.005)


class Hand(hm.Hand):
    def __init__(self):
        hm.NMAX = 24
        super().__init__()


def cup(H, r):
    """The wall as N_WALL * 2 boxes around the object at the origin."""
    n, out = 2 * N_WALL, []
    for k in range(n):
        a = 2 * math.pi * k / n
        i = H.box[k + 1]
        half = np.array([WALL_T / 2, r * math.tan(math.pi / n) + WALL_T / 2, WALL_H / 2])
        H.m.geom_size[i], H.m.geom_rbound[i] = half, float(np.linalg.norm(half))
        H._put(i, np.array([(r + WALL_T / 2) * math.cos(a), (r + WALL_T / 2) * math.sin(a), hm.TABLE_Z + WALL_H / 2]), hm.K.rz(a))
        out.append(("wall", i))
    return out


def ring(H, d, n="ice_cube_m"):
    c = d + ST.HALF[n]
    return H.neighbours([(f"{n}{k}", ST.kind(n), ST.HALF[n], ST.HALF_H[n], c * math.cos(k * math.pi / 2), c * math.sin(k * math.pi / 2), 0.0) for k in range(4)])


def best(H, nb, obj, w, lifts=(0.0, 0.03, 0.07)):
    """Largest smallest-clearance over every grasp of `obj` at the origin with opening w: at the grasp and straight above it on the way in.
    An off-centre shift along the closing axis must still leave SIDE_MIN_M on both sides of the object."""
    half, h, round_ = ST.HALF[obj], ST.HALF_H[obj], obj in ST.ROUND
    axes = np.radians(np.arange(0, 180, 5)) if round_ else np.radians([0, 90, 180, 270])
    top = (-1.0, None)
    for ax in axes:
        for tilt in TILTS:
            for dz in HEIGHTS:
                c = {"axis": float(ax), "flip": 0, "offset_m": 0.0, "height_m": dz, "tilt_rad": math.radians(tilt)}
                p, R = hm.Q.hand_pose((0.0, 0.0), 0.0, h, c)
                u = ST.close_dir(R)
                v = np.array([-u[1], u[0]])
                for along in SHIFTS:
                    if w - half - abs(along) < SIDE_MIN_M - 1e-9:
                        continue
                    for across in SHIFTS:
                        if abs(across) > half + 0.003:                  # the pads must still meet the object
                            continue
                        q = p + np.array([*(along * u + across * v), 0.0])
                        x = min(H.hand_clear(q - z * R[:, 2], R, w, nb)[0] for z in lifts)
                        if x > top[0]:
                            top = (x, {"axis_deg": round(math.degrees(ax)), "tilt_deg": tilt, "height_m": dz, "along_mm": round(1000 * along), "across_mm": round(1000 * across)})
    return round(1000 * top[0], 1), top[1]


def d14(H):
    import p2_cases as C
    import p2_bench as B2
    s, m, G, st = C.load("D14", B2.panel()["D14"]["key"])
    HA = B2.HeightAware(m)
    ref = s["view"]["refused"]
    i, tgt, out = ref["object"], tuple(ref["target"]), {}
    own, sol = HA.own(i), HA.solids(i, st)
    for w in (hm.FULL, own[1] + 0.010, own[1] + 0.007):
        rows = []
        for c in m.cands[i]:
            try:
                x = M.clearance(HA.hand, own, st[i], tgt, c, sol, w=w)
            except ValueError:
                continue
            rows.append((min(v[0] for v in x.values()), c["id"], {k: [round(1000 * v[0], 1), v[1], v[2]] for k, v in x.items()}))
        b = max(rows, key=lambda v: v[0])
        out[f"{1000 * w:.1f} mm"] = {"best_whole_path_mm": round(1000 * b[0], 1), "candidate": b[1], "phases": b[2]}
    return {"object": m.objs[i], "half_width_estimate_mm": round(1000 * own[1], 1), "half_width_true_mm": round(1000 * ST.HALF[m.objs[i]], 1), "by_opening": out}


def main():
    H, out = Hand(), {"schema": "att4.p2b.geometry.v1", "cup": {}, "ring": {}}
    for obj in ("ice_cube_s", "cookie_dough"):
        narrow = ST.HALF[obj] + 0.007
        for r in (0.050, 0.052, 0.054, 0.056, 0.058, 0.060, 0.062, 0.066):
            nb = cup(H, r)
            out["cup"][f"{obj}, r {1000 * r:.0f} mm"] = {"fully_open": best(H, nb, obj, hm.FULL), f"narrow_{1000 * narrow:.0f}mm": best(H, nb, obj, narrow)}
        if obj == "ice_cube_s":
            for d in (0.048, 0.050, 0.052, 0.054, 0.056, 0.058, 0.060, 0.064):
                nb = ring(H, d)
                out["ring"][f"{obj}, faces at {1000 * d:.0f} mm"] = {"fully_open": best(H, nb, obj, hm.FULL), f"narrow_{1000 * narrow:.0f}mm": best(H, nb, obj, narrow)}
    out["D14"] = d14(M.Boxes())
    (HERE / "p2b_geometry.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps(out, indent=0, default=float))


if __name__ == "__main__":
    main()
