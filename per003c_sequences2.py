#!/usr/bin/env python3
"""PER003-C: sequences declared after the first set, kept in their own file so that per003c_render.py stays exactly as
it was when other protocols hashed its neighbours. Rendered with per003c_render.render (unchanged); the sequences are
added to its table at run time only.

  cd ../external/vabar_study/VABAR && uv run python <this file> <sequence> <out_dir>      sequence: Q3, Q4, Q5 (development)

Q3, Q4, Q5: development sequences for the T3 variant (new cameras and poses). Hidden displacement: Q3 sideways (off the
cached line), Q4 5 mm along the axis into the board, Q5 5 mm along the axis outwards.
QE3: a protected sequence declared for a later freeze (hidden displacement along the axis, outwards); refused, like QE1
and QE2, until docs/per003c/evaluation_protocol.json is FROZEN."""
import json
import sys

import per003c_render as Q
from per003c_render import H1, H2, S17, S19, Z17, cams, sequence

BASE = {"task": "tool_hanging/wrenches", "episode": 0, "wrenches": (S19, S17), "hooks": (H1, H2), "pair": {S17: H1, S19: H2}}
SEQUENCES = {
    "Q3": {**BASE, "cameras": cams(((0.35, 14, 186), (0.45, 34, 160), (0.57, 60, 188), (0.71, 16, 200), (0.87, 36, 148), (0.49, 5, 174)), ((0.45, 34, 160), (0.71, 16, 200))),
           "steps": sequence((0.69, -0.09, Z17, 250), (0.088, 0.058, 0.038, 0.019, 0.007), (0.825, 0.837, 0.849), (0.048, 0.021, 0.0065), (0.831, 0.842, 0.850), (0.0, 0.007, -0.005), (0.0, 0.006, 0.004))},
    "Q4": {**BASE, "cameras": cams(((0.32, 9, 168), (0.43, 29, 192), (0.55, 57, 172), (0.69, 21, 154), (0.85, 41, 198), (0.53, 7, 190)), ((0.43, 29, 192), (0.69, 21, 154))),
           "steps": sequence((0.73, -0.13, Z17, 100), (0.092, 0.062, 0.041, 0.021, 0.0085), (0.826, 0.840, 0.852), (0.052, 0.023, 0.0075), (0.832, 0.839, 0.847), (0.0, -0.008, 0.004), (0.005, 0.0, 0.0))},
    "Q5": {**BASE, "cameras": cams(((0.37, 11, 180), (0.48, 31, 204), (0.59, 59, 166), (0.73, 19, 162), (0.89, 39, 190), (0.47, 1, 186)), ((0.48, 31, 204), (0.73, 19, 162))),
           "steps": sequence((0.68, -0.12, Z17, 20), (0.097, 0.067, 0.044, 0.023, 0.0095), (0.827, 0.841, 0.853), (0.057, 0.026, 0.0085), (0.833, 0.842, 0.851), (0.0, 0.009, 0.003), (-0.005, 0.0, 0.0))},
    "QE3": {**BASE, "cameras": cams(((0.38, 13, 170), (0.41, 33, 198), (0.61, 61, 184), (0.75, 17, 146), (0.83, 37, 208), (0.54, 8, 178)), ((0.41, 33, 198), (0.75, 17, 146))),
            "steps": sequence((0.71, -0.14, Z17, 330), (0.093, 0.063, 0.043, 0.0215, 0.0092), (0.8255, 0.8385, 0.8505), (0.053, 0.0235, 0.0078), (0.8315, 0.8405, 0.8495), (0.0, -0.006, -0.005), (-0.005, 0.0, 0.0))},
}
DEVELOPMENT, PROTECTED = ("Q3", "Q4", "Q5"), ("QE3",)


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in SEQUENCES:
        sys.exit(__doc__)
    name = sys.argv[1]
    if name in PROTECTED and not (Q.PROTOCOL.exists() and json.loads(Q.PROTOCOL.read_text()).get("status") == "FROZEN"):
        sys.exit(f"{name} is a protected sequence: not rendered before docs/per003c/evaluation_protocol.json is FROZEN")
    Q.SEQUENCES[name] = SEQUENCES[name]                                    # for this process only; per003c_render.py is not edited
    Q.render(name, sys.argv[2])
