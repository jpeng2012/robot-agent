#!/usr/bin/env python3
"""PER003-C: matched STATIONARY / DISPLACED sequence pairs for the observability diagnostic. Rendered with
per003c_render.render (unchanged); sequences are added to its table at run time only. Staging is run-time only: wrench
poses, a run-time shape transform of the hook, and the choice of which cameras deliver a frame.

  cd ../external/vabar_study/VABAR && uv run python <this file> <sequence> <out_dir>

  U  the hook is in NO delivered frame for six steps (only cameras that look elsewhere deliver). In the displaced
     variant the hook is moved during that interval. If the delivered frames of the two variants are identical there,
     the displacement is fundamentally unobservable: no perception system could tell the variants apart.
  P  the ring sits over the hook's tip for six steps, so the endpoint is hidden while the shaft stays in view. In the
     displaced variant the hook slides 4 mm along its axis inside the ring. Partially observable geometry.
  Each exists as <name>s (stationary) and <name>d (displaced); the two differ in the displacement and in nothing else.

Development: Us, Ud, Ps, Pd.  Protected (declared for a freeze, refused before it): QEUs, QEUd."""
import json
import sys

import per003c_render as Q
from per002_eval_render import TIP_X, on_hook, on_table
from per003c_render import H1, H2, R17, S17, S19, Y1, Z17, Z19, cams

BLIND = {"blind_0": {"eye": (0.45, 0.00, 1.20), "look_at": (0.55, 0.00, 0.74), "up": (0.0, 0.0, 1.0), "fov_y": 50.0, "width": 1280, "height": 720},
         "blind_1": {"eye": (0.40, 0.25, 1.10), "look_at": (0.60, -0.05, 0.74), "up": (0.0, 0.0, 1.0), "fov_y": 50.0, "width": 1280, "height": 720}}
HIDDEN, MOVE_AT, STEPS = range(3, 9), 5, 14


def pair(kind, table, shift, views, low):
    """(stationary, displaced): 3 ordinary steps, 6 hidden steps, 5 steps after visibility has returned."""
    out = []
    for moved in (False, True):
        steps = []
        for i in range(STEPS):
            d = shift if (moved and i >= MOVE_AT) else (0.0, 0.0, 0.0)
            hidden = i in HIDDEN
            if kind == "U":
                phase, pose, deliver = ("the hook is in no delivered frame" if hidden else "ordinary" if i < 3 else "visibility returned"), on_table(*table), ("task" if hidden else "all")
            else:
                phase, pose, deliver = ("the ring covers the endpoint" if hidden else "ordinary" if i < 3 else "visibility returned"), (on_hook(Y1, TIP_X, R17, 0, 0) if hidden else on_table(*table)), "all"
            steps.append({"phase": phase, "poses": {S17: pose, S19: on_table(0.66, 0.12, Z19, 70)}, "hook_shift": {H1: d, H2: (0.0, 0.0, 0.0)}, "cameras": deliver, "labels": {H1: H1, H2: H2}})
        out.append({"task": "tool_hanging/wrenches", "episode": 0, "wrenches": (S19, S17), "hooks": (H1, H2), "pair": {S17: H1, S19: H2}, "cameras": {**cams(views, low), **BLIND}, "steps": steps, "kind": kind, "displaced": moved})
    return out


V1 = (((0.34, 12, 176), (0.46, 32, 202), (0.58, 58, 178), (0.72, 18, 158), (0.88, 38, 194), (0.52, 6, 184)), ((0.46, 32, 202), (0.72, 18, 158)))
V2 = (((0.36, 15, 182), (0.44, 35, 164), (0.56, 62, 186), (0.74, 14, 204), (0.84, 42, 152), (0.50, 3, 172)), ((0.44, 35, 164), (0.74, 14, 204)))
V3 = (((0.33, 10, 174), (0.47, 30, 196), (0.60, 56, 168), (0.70, 22, 148), (0.86, 36, 206), (0.54, 9, 188)), ((0.47, 30, 196), (0.70, 22, 148)))
SEQUENCES = {}
SEQUENCES["Us"], SEQUENCES["Ud"] = pair("U", (0.70, -0.11, Z17, 190), (-0.005, 0.004, 0.0), *V1)
SEQUENCES["Ps"], SEQUENCES["Pd"] = pair("P", (0.71, -0.10, Z17, 280), (-0.004, 0.0, 0.0), *V2)
SEQUENCES["QEUs"], SEQUENCES["QEUd"] = pair("U", (0.68, -0.13, Z17, 45), (0.004, -0.005, 0.003), *V3)
DEVELOPMENT, PROTECTED = ("Us", "Ud", "Ps", "Pd"), ("QEUs", "QEUd")


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in SEQUENCES:
        sys.exit(__doc__)
    name = sys.argv[1]
    if name in PROTECTED and not (Q.PROTOCOL.exists() and json.loads(Q.PROTOCOL.read_text()).get("status") == "FROZEN"):
        sys.exit(f"{name} is a protected sequence: not rendered before docs/per003c/evaluation_protocol.json is FROZEN")
    Q.SEQUENCES[name] = {k: v for k, v in SEQUENCES[name].items() if k not in ("kind", "displaced")}
    Q.TASK_CAMS = tuple(BLIND)                                              # for this process: a step marked "task" delivers only the cameras that look elsewhere
    Q.render(name, sys.argv[2])
