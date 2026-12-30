#!/usr/bin/env python3
"""F023 drawer geometry from the registered scene at reset (simulator environment's Python). PRIVILEGED: read from the
simulator model for an oracle experiment; never from expert motion.

The drawer is the slide joint on the ancestor chain of the body the cup rests on at reset. Its outward unit vector is
the direction in which the drawer opens: the joint opens toward the end of its range away from the closed position
(the range end nearest 0), so outward = sign(qpos - closed) * axis. As a check, the vector is compared with the
horizontal direction from the cup to the robot base.

Ops: init {seed}; drawer {}; close."""
import importlib.util
import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


C = _load("v2_collect_worker")


class Scene(C.Collect):
    def drawer_geometry(self):
        m, d = self.m, self.d
        b = self.obj_bid["obj"]
        root = m.body_rootid[b]
        sup = set()
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            for x, y in ((b1, b2), (b2, b1)):
                if m.body_rootid[x] == root and m.body_rootid[y] != root:
                    sup.add(int(y))
        joints = []
        for s in sup:
            body = s
            while body > 0:
                for j in range(m.body_jntadr[body], m.body_jntadr[body] + m.body_jntnum[body]):
                    if m.jnt_type[j] == 2:                                   # slide
                        joints.append((j, s))
                body = m.body_parentid[body]
        if len(joints) != 1:
            return {"seed": self.seed, "error": f"expected one drawer slide joint, found {[m.joint(j).name for j, _ in joints]}", "support_bodies": [m.body(x).name for x in sup]}
        j, s = joints[0]
        lo, hi = m.jnt_range[j]
        closed = lo if abs(lo) < abs(hi) else hi
        q = float(d.qpos[m.jnt_qposadr[j]])
        axis = d.xaxis[j].copy()
        out = np.sign(q - closed) * axis
        base, cup = d.xpos[self.base_bid].copy(), d.xpos[b].copy()
        to_robot = (base - cup)[:2]
        to_robot = to_robot / np.linalg.norm(to_robot)
        Rb = d.xmat[self.base_bid].reshape(3, 3)
        return {"seed": self.seed, "joint": m.joint(j).name, "support_body": m.body(s).name, "axis_world": axis.tolist(), "qpos": q, "closed_qpos": float(closed), "range": [float(lo), float(hi)],
                "outward_world": out.tolist(), "cos_outward_vs_cup_to_robot": float(out[:2] @ to_robot / max(np.linalg.norm(out[:2]), 1e-9)), "drawer_body_pos_world": d.xpos[s].tolist(),
                "base_pos_world": base.tolist(), "base_yaw": float(np.arctan2(Rb[1, 0], Rb[0, 0])), "cup_pos_world": cup.tolist()}


def main():
    proto = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    g = None
    for line in sys.stdin:
        req = json.loads(line)
        try:
            res = None
            if req["op"] == "init":
                g = Scene(req["seed"], "measuring_cup")
            elif req["op"] == "close":
                proto.write(json.dumps({"ok": True, "result": None}) + "\n")
                break
            elif req["op"] == "drawer":
                res = g.drawer_geometry()
            else:
                raise ValueError(req["op"])
            proto.write(json.dumps({"ok": True, "result": res}, default=float) + "\n")
        except Exception:
            proto.write(json.dumps({"ok": False, "error": traceback.format_exc()}) + "\n")
    if g is not None:
        g.env.close()


if __name__ == "__main__":
    main()
