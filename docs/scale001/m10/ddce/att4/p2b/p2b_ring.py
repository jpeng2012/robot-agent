"""ATT4-P2B design: a tight space made of blocks the simulator already has (CPU geometry only; nothing is stepped).

A 30 mm cube between four different blocks, one per side, at the same face distance. The scene is used twice: with blocks far too heavy to lift (F1:
only a narrower hand can take the cube) and with ordinary ones (F2: an existing move clears the way first). So the two differ in one physical
property and in nothing the hand's geometry can see.

  1. best grasp of the cube, fully open and narrow, over the wide grasp search of p2b_geometry.best (real hulls)
  2. best grasp of each block with the fully open hand while the others stand (is "move a block first" really possible?)
  3. the cube after one block is gone

Writes p2b_ring.json."""
import json
import math
from pathlib import Path

import p2b_geometry as G
from p2b_geometry import ST, Hand, best, hm

HERE = Path(__file__).resolve().parent
TARGET, BLOCKS = "ice_cube_s", ("ice_cube_m", "cookie_dough", "ice_cube_m_b", "ice_cube_l")


def place(d, skip=None):
    """[(name, x, y)] of the blocks, faces at distance d from the centre."""
    return [(n, (d + ST.HALF[n]) * round(math.cos(k * math.pi / 2)), (d + ST.HALF[n]) * round(math.sin(k * math.pi / 2))) for k, n in enumerate(BLOCKS) if n != skip]


def solids(items, origin=(0.0, 0.0)):
    return [(n, ST.kind(n), ST.HALF[n], ST.HALF_H[n], x - origin[0], y - origin[1], 0.0) for n, x, y in items]


def main():
    H, out = Hand(), {"schema": "att4.p2b.ring.v1", "target": TARGET, "blocks": BLOCKS, "by_face_distance": {}}
    narrow = ST.HALF[TARGET] + G.SIDE_MIN_M
    for d in (0.052, 0.054, 0.055, 0.056, 0.058):
        B, row = place(d), {}
        row["cube_fully_open_mm"] = best(H, H.neighbours(solids(B)), TARGET, hm.FULL)[0]
        row["cube_narrow_mm"] = best(H, H.neighbours(solids(B)), TARGET, narrow)[0]
        row["block_first_mm"] = {}
        for n, x, y in B:
            rest = [b for b in B if b[0] != n] + [(TARGET, 0.0, 0.0)]
            row["block_first_mm"][n] = best(H, H.neighbours(solids(rest, (x, y))), n, hm.FULL)[0]
        row["cube_fully_open_after_mm"] = {n: best(H, H.neighbours(solids(place(d, skip=n))), TARGET, hm.FULL)[0] for n in BLOCKS}
        out["by_face_distance"][f"{1000 * d:.0f} mm"] = row
        print(d, json.dumps(row))
    (HERE / "p2b_ring.json").write_text(json.dumps(out, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main()
