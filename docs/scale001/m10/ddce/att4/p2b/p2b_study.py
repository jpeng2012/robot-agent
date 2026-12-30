"""ATT4-P2B: two calculations on development seeds (CPU, nothing is stepped). Writes p2b_study.json.

  widths   for which cube widths is a narrow grasp in a holder both necessary (the search of p2b_exclude finds no open hand of the declared family, by the registered
           2 mm; without the slow proof) and allowed by contract N? A choice of geometry for an existence test, not a frequency.
  stress   the very request contract N admits (estimated position, direction, sizes and height; absolute destination) against the TRUE holder and cube, on the
           simulator's own hand shapes: every checked pose, both finger sweeps, the way up; and the room the fingers really have beside the cube before they close.
           The errors are SYNTHETIC COMBINATIONS: position with direction from one recorded look, sizes from another, a random bearing, and a large cube's size
           error standing in for the holder's radius. They are not 6,000 looks that the real system made. An ideal arm is assumed: tracking comes on top."""
import collections
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
WIDTHS_MM, N_WIDTH, N_STRESS, LOOKS = (30.2, 24, 20, 16), 400, 240, 25
_w = {}


def _kit(width=None):
    import p2b_scenes as P
    if _w.get("width", 0) != width:
        if width:
            P.ST.HALF[P.TARGET] = width / 2000
        _w.update({"width": width, "sim": P._Sim(), "hand": P.Boxes(), "real": P.Real()})
        P._p.update({k: _w[k] for k in ("sim", "hand", "real")})
    return P


def width(a):
    import p2b_exclude as X
    w, seed = a
    P = _kit(w)
    s = P.draw("holder", seed)
    what = X.excluded(_w["real"], s, proof=False)[0].split(":")[0]
    return what, sum(P.look(s, k, P.Narrow)[0] is not None for k in P.REPEATS) if what == "obstructed" else None


def real_mm(P, s, X, est, tgt, c):
    """(least real clearance, least real room beside the cube before closing), mm, for the request `est`, `tgt`, `c` exactly as contract N checked it."""
    H, own, w, start, true = _w["real"].hand, X.own(0), X.opening(0), P.start_pose(s), s["pose"][P.TARGET]
    nb = H.neighbours(P.walls(s["pocket_m"], P.HOLDER_H / 2, s["pose"][P.HOLDER]))
    path, _ = P.M.path(own, est, tgt, c, start)
    g = P.hm.Q.hand_pose(est[:2], est[2], own[2], c)
    loaded = ("lift", "transport", "lower")
    low = [H.hand_clear(p, R, P.ST.HALF[P.TARGET] if k in loaded else w, nb)[0] for k, v in path.items() for p, R in v]
    low += [v[0] for v in X.sweeps(own, est, tgt, c, w, nb, start).values()]
    # the true cube as it stands when the fingers close, and centred between them: whichever comes nearer
    at, box = np.array([true[0], true[1], P.hm.TABLE_Z + P.ST.HALF_H[P.TARGET]]), ("box", P.ST.HALF[P.TARGET], P.ST.HALF_H[P.TARGET])
    u, r, hR = g[1] @ _w["sim"].close_hand, g[1].T @ (at - g[0]), g[1].T @ P.K.rz(true[2])
    for hp in (r, r - g[1].T @ u * float((at - g[0]) @ u)):
        low += [H._dist(H._solid(0, box, p + R @ hp, R @ hR), j) for k in loaded for p, R in path.get(k, ()) for _, j in nb]
    cube = H.neighbours([(P.TARGET, *box, *true)])
    room = min(H.hand_clear(p, R, w, cube)[0] for p, R in [*path["approach"], g])
    return 1000 * min(low), 1000 * room


def stress(seed):
    P = _kit()
    s, out = P.draw("holder", seed), []
    for k in range(LOOKS):
        for rows in ("rows", "all_rows"):
            m = P.model(_w["sim"], s, P.Told(s, 100 + k, lambda: s["pose"], rows=rows))
            st = m.observe()
            with P.Narrow(m, _w["real"].hand) as R, P.Narrow(m, _w["hand"]) as X, X.from_here(P.start_pose(s)):
                cid, tgt = m.option(0, st, m.goal[0]), m.goal[0]
                if cid is None:
                    out.append((rows, None))
                    continue
                c = X.ok[X.key(0, st[0], tgt, cid)][0]
                R.hand = _w["real"].hand
                out.append((rows, *real_mm(P, s, R, st[0], tgt, c), 1000 * X.opening(0), 1000 * (P.ST.HALF[P.TARGET] - X.own(0)[1])))
    return out


def main():
    first, out = 685000, {"schema": "att4.p2b.study.v2", "widths": [], "stress": {}}
    for w in WIDTHS_MM:
        with Pool(20) as p:
            R = p.map(width, [(w, first + k) for k in range(N_WIDTH)], chunksize=2)
        out["widths"].append({"cube_width_mm": w, "holders_drawn": N_WIDTH, **collections.Counter(a for a, _ in R), "narrow_allowed_in_looks": dict(sorted(collections.Counter(b for _, b in R if b is not None).items()))})
        print(json.dumps(out["widths"][-1]), flush=True)
    with Pool(20) as p:
        R = [x for v in p.map(stress, range(first + 1000, first + 1000 + N_STRESS), chunksize=2) for x in v]
    spread = lambda a: {"least": round(a[0], 2), "p1": round(a[len(a) // 100], 2), "p5": round(a[len(a) // 20], 2), "median": round(a[len(a) // 2], 2)}      # noqa: E731
    for rows, name in (("rows", "errors inside the calibration (used in the bench)"), ("all_rows", "all recorded errors")):
        ok = [x for x in R if x[0] == rows and x[1] is not None]
        a, b = sorted(x[1] for x in ok), sorted(x[2] for x in ok)
        out["stress"][name] = {"synthetic_looks": sum(x[0] == rows for x in R), "allowed": len(ok), "real_clearance_mm": spread(a), "real_overlap": sum(v < 0 for v in a), "below_4_mm": sum(v < 4 for v in a),
                              "real_room_beside_the_cube_mm": spread(b), "room_below_4_mm": sum(v < 4 for v in b), "room_below_0_mm": sum(v < 0 for v in b),
                              "openings_mm": dict(sorted(collections.Counter(round(x[3]) for x in ok).items())), "cube_half_width_seen_too_small_by_at_most_mm": round(max(x[4] for x in ok), 2)}
        print(name, json.dumps(out["stress"][name]), flush=True)
    (HERE / "p2b_study.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
