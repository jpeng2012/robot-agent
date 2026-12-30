#!/usr/bin/env python3
"""PER003-R (ring-estimate validity): declared development observation sets, rendered with per003_render.render
(unchanged; the sets are added at run time, the frozen file is not edited). New poses and new declared cameras: none
of PER002's or PER003's development or protected configurations is reused.

  cd ../external/vabar_study/VABAR && uv run python <this file> <set> <out_dir>      set: RA1 RB1 (threshold selection), RA2 RB2 (held-back development check)

  RA*  tool_hanging/wrenches_level1: the 260 mm wrench
  RB*  tool_hanging/wrenches: the 150 mm and 200 mm wrenches (other mesh and other scale), two hooks
The protected sets RE1 and RE2 are declared for a later freeze and refused here until docs/per003r/evaluation_protocol.json is FROZEN."""
import json
import sys
from pathlib import Path

import per003_render as P
from per002_eval_render import approach, eye, lifted, on_hook, on_table

ROOT = Path(__file__).resolve().parent
PROTOCOL = ROOT / "docs/per003r/evaluation_protocol.json"
TABLE, HOOK = (0.72, 0.0, 0.74), (0.84, 0.0, 1.12)
RES = {"r1280": (1280, 720), "r640": (640, 360), "r320": (320, 180)}


def cams(table_views, hook_views):
    out = {}
    for tag, L, views in (("tab", TABLE, table_views), ("hk", HOOK, hook_views)):
        for d, el, az in views:
            for r, (w, h) in RES.items():
                up = (-1.0, 0.0, 0.0) if el >= 85 else (0.0, 0.0, 1.0)
                out[f"{tag}_d{int(d * 100):03d}_el{el:02d}_az{az}_{r}"] = {"eye": eye(L, d, el, az), "look_at": L, "up": up, "fov_y": 50.0, "width": w, "height": h}
    return out


W, S19, S17 = "wrench_1", "ring_spanner_19", "ring_spanner_17"
ZA, Z19, Z17 = 0.7371, 0.734, 0.735
A = {"task": "tool_hanging/wrenches_level1", "episode": 0, "wrenches": (W,), "hooks": ("wrench_hook_1",), "pair": {W: "wrench_hook_1"}}
B = {"task": "tool_hanging/wrenches", "episode": 0, "wrenches": (S19, S17), "hooks": ("wrench_hook_1", "wrench_hook_2"), "pair": {S17: "wrench_hook_1", S19: "wrench_hook_2"}}
SETS = {
    "RA1": {**A, "cameras": cams(((0.40, 90, 180), (0.55, 78, 200), (0.50, 60, 160), (0.80, 45, 190), (0.95, 88, 180), (0.65, 30, 215)), ((0.35, 5, 178), (0.45, 25, 150), (0.60, 50, 195), (0.90, 15, 170))),
            "scenes": [("t1", {W: on_table(0.70, 0.04, ZA, 30)}), ("t2", {W: on_table(0.76, -0.07, ZA, 160)}), ("t3", {W: on_table(0.66, 0.09, ZA, 265)}),
                       ("l1", {W: lifted(0.71, 0.03, 0.87, "x", 10, 45)}), ("l2", {W: lifted(0.74, -0.04, 0.91, "y", 35, 200)}),
                       ("p1", {W: approach(0.0, 0.028, 0.006, -0.004, 8, -6)}), ("p2", {W: approach(0.0, 0.075, -0.012, 0.007, -16, 12)}), ("h1", {W: on_hook(0.0, 0.846, 0.014144, -6, 9)})]},
    "RA2": {**A, "cameras": cams(((0.45, 90, 180), (0.60, 72, 170), (0.55, 55, 205), (0.85, 40, 165), (1.00, 86, 180), (0.70, 28, 140)), ((0.40, 2, 183), (0.50, 30, 205), (0.65, 45, 160), (0.95, 12, 190))),
            "scenes": [("t1", {W: on_table(0.68, -0.05, ZA, 75)}), ("t2", {W: on_table(0.78, 0.06, ZA, 210)}), ("t3", {W: on_table(0.73, 0.11, ZA, 300)}),
                       ("l1", {W: lifted(0.69, -0.02, 0.89, "y", 12, 120)}), ("l2", {W: lifted(0.75, 0.05, 0.93, "x", -30, 20)}),
                       ("p1", {W: approach(0.0, 0.036, -0.008, 0.005, -10, 8)}), ("p2", {W: approach(0.0, 0.090, 0.014, -0.006, 18, -14)}), ("h1", {W: on_hook(0.0, 0.857, 0.014144, 10, -15)})]},
    "RB1": {**B, "cameras": cams(((0.38, 90, 180), (0.52, 80, 190), (0.48, 62, 150), (0.78, 48, 200), (0.90, 87, 180), (0.62, 32, 220)), ((0.36, 6, 176), (0.46, 22, 148), (0.58, 52, 198), (0.88, 14, 172))),
            "scenes": [("t1", {S19: on_table(0.69, 0.08, Z19, 50), S17: on_table(0.75, -0.09, Z17, 185)}), ("t2", {S19: on_table(0.77, 0.03, Z19, 145), S17: on_table(0.66, -0.04, Z17, 280)}),
                       ("t3", {S19: on_table(0.71, -0.10, Z19, 320), S17: on_table(0.73, 0.10, Z17, 15)}),
                       ("l1", {S19: lifted(0.70, 0.06, 0.86, "x", 12, 60), S17: lifted(0.74, -0.06, 0.90, "y", 30, 150)}), ("l2", {S19: lifted(0.73, 0.02, 0.92, "y", -25, 240), S17: lifted(0.68, -0.05, 0.88, "x", -40, 330)}),
                       ("p1", {S19: approach(0.06, 0.030, 0.005, 0.003, 6, 4), S17: approach(-0.06, 0.080, -0.010, -0.005, -14, -8)}),
                       ("p2", {S19: approach(0.06, 0.070, -0.012, -0.006, -18, 10), S17: approach(-0.06, 0.035, 0.008, 0.004, 12, -6)}),
                       ("h1", {S19: on_hook(0.06, 0.848, 0.00816, 5, -8), S17: on_hook(-0.06, 0.842, 0.01088, -8, 12)})]},
    "RB2": {**B, "cameras": cams(((0.42, 90, 180), (0.58, 74, 165), (0.53, 58, 210), (0.83, 42, 170), (1.05, 85, 180), (0.68, 26, 145)), ((0.38, 3, 185), (0.52, 28, 208), (0.66, 46, 158), (0.98, 10, 192))),
            "scenes": [("t1", {S19: on_table(0.67, -0.07, Z19, 100), S17: on_table(0.76, 0.08, Z17, 235)}), ("t2", {S19: on_table(0.78, -0.02, Z19, 5), S17: on_table(0.68, 0.05, Z17, 130)}),
                       ("t3", {S19: on_table(0.72, 0.12, Z19, 215), S17: on_table(0.70, -0.11, Z17, 340)}),
                       ("l1", {S19: lifted(0.72, -0.05, 0.88, "y", 14, 300), S17: lifted(0.69, 0.07, 0.91, "x", 28, 70)}), ("l2", {S19: lifted(0.75, 0.03, 0.94, "x", -32, 190), S17: lifted(0.71, -0.02, 0.87, "y", -18, 250)}),
                       ("p1", {S19: approach(0.06, 0.040, -0.006, -0.004, -8, -5), S17: approach(-0.06, 0.065, 0.012, 0.006, 16, 9)}),
                       ("p2", {S19: approach(0.06, 0.085, 0.010, 0.005, 14, -12), S17: approach(-0.06, 0.026, -0.005, -0.003, -6, 7)}),
                       ("h1", {S19: on_hook(0.06, 0.856, 0.00816, -9, 14), S17: on_hook(-0.06, 0.852, 0.01088, 7, -10)})]},
}
DEVELOPMENT, PROTECTED = ("RA1", "RB1", "RA2", "RB2"), ("RE1", "RE2")
# ---- protected sets for the ring evaluation (declared for a later freeze; not rendered now)
W2 = "wrench_2"
SETS["RE1"] = {"task": "tool_hanging/wrenches_level2", "episode": 0, "wrenches": (W, W2), "hooks": ("wrench_hook_1", "wrench_hook_2"), "pair": {W: "wrench_hook_1", W2: "wrench_hook_2"},
               "cameras": cams(((0.44, 90, 180), (0.57, 76, 195), (0.51, 64, 155), (0.82, 44, 185), (0.98, 89, 180), (0.66, 34, 210)), ((0.37, 4, 181), (0.48, 26, 152), (0.62, 48, 202), (0.92, 16, 168))),
               "scenes": [("t1", {W: on_table(0.67, 0.11, ZA, 85), W2: on_table(0.76, -0.12, ZA, 250)}), ("t2", {W: on_table(0.79, 0.04, ZA, 195), W2: on_table(0.65, -0.03, ZA, 40)}),
                          ("t3", {W: on_table(0.71, -0.09, ZA, 310), W2: on_table(0.73, 0.13, ZA, 125)}), ("t4", {W: on_table(0.63, 0.06, ZA, 0), W2: on_table(0.80, -0.06, ZA, 170)}),
                          ("l1", {W: lifted(0.70, 0.08, 0.87, "x", 8, 30), W2: lifted(0.74, -0.08, 0.90, "y", 22, 140)}), ("l2", {W: lifted(0.73, 0.05, 0.93, "y", -38, 260), W2: lifted(0.68, -0.05, 0.88, "x", 45, 320)}),
                          ("l3", {W: lifted(0.76, 0.10, 0.95, "x", -20, 100), W2: lifted(0.66, -0.10, 0.92, "y", 16, 215)}),
                          ("p1", {W: approach(0.10, 0.032, 0.006, -0.003, 9, 5), W2: approach(-0.10, 0.078, -0.011, 0.006, -13, -9)}), ("p2", {W: approach(0.10, 0.068, -0.013, 0.005, -17, -11), W2: approach(-0.10, 0.041, 0.007, -0.005, 11, 6)}),
                          ("p3", {W: approach(0.10, 0.095, 0.004, 0.009, 4, 15), W2: approach(-0.10, 0.055, -0.003, -0.008, -5, -18)}),
                          ("h1", {W: on_hook(0.10, 0.849, 0.014144, 7, -10), W2: on_hook(-0.10, 0.861, 0.014144, -11, 13)}), ("h2", {W: on_hook(0.10, 0.866, 0.014144, -4, 19), W2: on_hook(-0.10, 0.838, 0.014144, 13, -6)})]}
SETS["RE2"] = {**B, "cameras": cams(((0.41, 90, 180), (0.54, 82, 185), (0.49, 66, 145), (0.79, 50, 205), (0.92, 84, 180), (0.64, 36, 225)), ((0.39, 7, 174), (0.47, 20, 146), (0.59, 54, 196), (0.89, 18, 174))),
               "scenes": [("t1", {S19: on_table(0.68, 0.10, Z19, 65), S17: on_table(0.77, -0.08, Z17, 205)}), ("t2", {S19: on_table(0.79, 0.01, Z19, 170), S17: on_table(0.67, -0.06, Z17, 295)}),
                          ("t3", {S19: on_table(0.70, -0.12, Z19, 345), S17: on_table(0.74, 0.12, Z17, 35)}), ("t4", {S19: on_table(0.64, 0.04, Z19, 240), S17: on_table(0.79, 0.07, Z17, 110)}),
                          ("l1", {S19: lifted(0.71, 0.07, 0.87, "y", 9, 80), S17: lifted(0.75, -0.07, 0.91, "x", 26, 165)}), ("l2", {S19: lifted(0.74, 0.01, 0.93, "x", -36, 225), S17: lifted(0.67, -0.04, 0.89, "y", -42, 310)}),
                          ("l3", {S19: lifted(0.77, 0.09, 0.90, "y", 20, 350), S17: lifted(0.69, 0.02, 0.95, "x", 15, 130)}),
                          ("p1", {S19: approach(0.06, 0.034, 0.004, 0.004, 7, -7), S17: approach(-0.06, 0.072, -0.009, -0.004, -12, 9)}), ("p2", {S19: approach(0.06, 0.062, -0.011, -0.007, -19, 13), S17: approach(-0.06, 0.038, 0.009, 0.005, 14, -5)}),
                          ("p3", {S19: approach(0.06, 0.098, 0.013, 0.008, 5, -16), S17: approach(-0.06, 0.052, -0.002, 0.009, -3, 17)}),
                          ("h1", {S19: on_hook(0.06, 0.845, 0.00816, 8, 11), S17: on_hook(-0.06, 0.859, 0.01088, -10, -13)}), ("h2", {S19: on_hook(0.06, 0.863, 0.00816, -5, -17), S17: on_hook(-0.06, 0.836, 0.01088, 12, 6)})]}


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in SETS:
        sys.exit(__doc__)
    if sys.argv[1] in PROTECTED and not (PROTOCOL.exists() and json.loads(PROTOCOL.read_text()).get("status") == "FROZEN"):
        sys.exit(f"{sys.argv[1]} is a protected set: not rendered before docs/per003r/evaluation_protocol.json is FROZEN")
    P.SETS[sys.argv[1]] = SETS[sys.argv[1]]                                # added for this process only; per003_render.py is not edited
    P.render(sys.argv[1], sys.argv[2])
