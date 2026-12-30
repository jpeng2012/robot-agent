#!/usr/bin/env python3
"""SCALE001-M6-R2: how the frozen kinematics file is derived from the simulator's model dump (CPU only, no simulator).

  .venv/bin/python m6_r2_derive.py kinematics <kin dump .json> <privileged .npz>     write docs/scale001/m6r2/piper_kinematics.json
  .venv/bin/python m6_r2_derive.py verify <privileged .npz>                          forward kinematics against the simulator's samples

The dump is the `kin` operation of scale001_eval_recorder_m6r2.py: the model's joint tree, collision shapes and limits.
A collision box is the axis-aligned box of a collision shape in the shape's own frame (the vertex box of its mesh);
a covering sphere set covers each box with spheres along its longest axis. Both are conservative for the collision
shapes and say nothing about the visual meshes."""
import json
import math
import sys
from pathlib import Path

import numpy as np

import m6_cloth_safety as S

COLLIDE_SHAPES = 2
PLATE_TOP_ABOVE_TABLE_M = 0.02        # a fixed shape whose top is lower than this above the table is the mounting plate: covered by the floor rule, not by the stand rule


def _corners(centre, half):
    c, h = np.asarray(centre, dtype=np.float64), np.asarray(half, dtype=np.float64)
    return np.asarray([c + h * np.array([sx, sy, sz]) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])


def _cover(centre, half):
    """Spheres covering a box: k equal segments along its longest axis, each inside one sphere."""
    c, h = np.asarray(centre, dtype=np.float64), np.asarray(half, dtype=np.float64)
    ax = int(h.argmax())
    rest = np.delete(h, ax)
    k = max(1, math.ceil(h[ax] / max(rest.max(), 1e-4)))
    seg = h[ax] / k
    r = float(np.sqrt(seg ** 2 + (rest ** 2).sum()))
    out = []
    for i in range(k):
        p = c.copy()
        p[ax] += -h[ax] + seg * (2 * i + 1)
        out.append((p, r))
    return out


def arm_boxes(dump):
    """(shape index, body, corners in the body frame) of every collision shape of a moving arm link, in model order."""
    T = lambda t, pts: np.asarray(pts) @ S._quat_R(t[3:]).T + np.asarray(t[:3])      # noqa: E731
    out = []
    for s in dump["shapes"]:
        c = dump["body_class"][s["body"]] if s["body"] >= 0 else None
        if s["flags"] & COLLIDE_SHAPES and c is not None and not c.endswith("base"):
            out.append((s, T(s["transform"], _corners(s["centre"], s["half"]))))
    return out


def build(dump, table_top):
    d = dump
    T = lambda t, pts: np.asarray(pts) @ S._quat_R(t[3:]).T + np.asarray(t[:3])      # noqa: E731
    joints = [{"name": d["joints"][i], "parent": d["joint_parent"][i], "child": d["joint_child"][i], "type": d["joint_type"][i], "q": d["joint_q_start"][i],
               "axis": d["joint_axis"][d["joint_qd_start"][i]] if d["joint_type"][i] in (S.REVOLUTE, S.PRISMATIC) else [0.0, 0.0, 0.0], "X_p": d["joint_X_p"][i], "X_c": d["joint_X_c"][i]} for i in range(len(d["joints"]))]
    assert all(j["type"] in (S.REVOLUTE, S.PRISMATIC, S.FIXED) for j in joints) and d["joint_coord_count"] == 16 == d["joint_dof_count"]
    boxes, cls, spheres, stand = [], [], [], []
    for s in d["shapes"]:
        if not s["flags"] & COLLIDE_SHAPES:
            continue
        c = d["body_class"][s["body"]] if s["body"] >= 0 else None
        if c is not None and not c.endswith("base"):                 # a moving link of an arm
            boxes.append({"body": s["body"], "shape": s["i"], "corners": T(s["transform"], _corners(s["centre"], s["half"])).round(6).tolist()})
            cls.append("finger" if c.endswith("finger") else "arm")
            for p, r in _cover(s["centre"], s["half"]):
                spheres.append({"side": c.split("_")[0], "body": s["body"], "centre": T(s["transform"], p[None])[0].round(6).tolist(), "radius": round(r, 6)})
        elif s["body"] == 0:                                         # the fixed stand between the arms (body 0 does not move)
            w = T(s["transform"], _corners(s["centre"], s["half"]))
            if w[:, 2].max() >= table_top + PLATE_TOP_ABOVE_TABLE_M:
                stand.append({"shape": s["i"], "lo": w.min(0).round(6).tolist(), "hi": w.max(0).round(6).tolist()})
    lo, hi = np.asarray(d["joint_limit_lower"]), np.asarray(d["joint_limit_upper"])
    arm_q = [0, 1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 13]
    p = d["profile"]
    assert p["gripper_closed_positions"] == [0.0, 0.0] and len(p["attach_frames"]) == 2
    return {"schema": "m6-piper-kinematics/1", "source": "the `kin` dump of the ClothDojo model (Newton), garment-independent part", "bodies": d["bodies"], "body_class": d["body_class"], "joints": joints,
            "limit_lower": lo.tolist(), "limit_upper": hi.tolist(), "arm_lower_rad": lo[arm_q].tolist(), "arm_upper_rad": hi[arm_q].tolist(),
            "velocity_limit_rad_s": [d["joint_velocity_limit"][i] for i in arm_q], "effort_limit": [d["joint_effort_limit"][i] for i in arm_q],
            "target_ke": [d["joint_target_ke"][i] for i in arm_q], "target_kd": [d["joint_target_kd"][i] for i in arm_q],
            "gripper_closed": p["gripper_closed_positions"], "gripper_open": p["gripper_open_positions"],
            "attach": [{"body": d["bodies"].index(a["parent_body"]), "position": a["position"]} for a in p["attach_frames"]],
            "table_top_z": table_top, "table_position": d["spec"]["table_position"], "table_half_extents": d["spec"]["table_half_extents"],
            "boxes": boxes, "box_class": cls, "spheres": spheres, "stand_boxes": stand}


def verify(K, npz):
    """Largest position and rotation difference between this file's forward kinematics and the simulator's own."""
    z = np.load(npz)
    dp = dr = 0.0
    for q, bq in zip(z["fk_q"], z["fk_body_q"]):
        R, p = K.fk(q)
        dp = max(dp, float(np.abs(p - bq[:, :3]).max()))
        dr = max(dr, float(max(np.abs(R[i] - S._quat_R(bq[i, 3:])).max() for i in range(len(bq)))))
    return {"samples": int(len(z["fk_q"])), "max_position_difference_m": dp, "max_rotation_matrix_difference": dr}


if __name__ == "__main__":
    if sys.argv[1:2] == ["kinematics"] and len(sys.argv) == 4:
        dump = json.loads(Path(sys.argv[2]).read_text())
        k = build(dump, dump["spec"]["table_position"][2] + dump["spec"]["table_half_extents"][2])
        S.KINEMATICS.write_text(json.dumps(k, indent=None, separators=(",", ":")) + "\n")
        v = verify(S.kinematics(), sys.argv[3])
        print(json.dumps({"boxes": len(k["boxes"]), "spheres": len(k["spheres"]), "stand_boxes": len(k["stand_boxes"]), **v}))
        assert v["max_position_difference_m"] < 1e-5 and v["max_rotation_matrix_difference"] < 1e-5, "forward kinematics does not reproduce the simulator's"
    elif sys.argv[1:2] == ["verify"] and len(sys.argv) == 3:
        print(json.dumps(verify(S.kinematics(), sys.argv[2])))
    else:
        sys.exit(__doc__)
