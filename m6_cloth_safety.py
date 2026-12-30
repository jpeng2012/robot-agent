#!/usr/bin/env python3
"""SCALE001-M6-R2: the trusted safety layer of the ClothDojo adapter (numpy and the standard library only, so the same
file is used by the tool host in the policy environment and by the simulator process in the M6 environment).

WHAT IT IS. A pure check of commands BEFORE they reach the simulator, and a pure check of the simulator's rigid state
AFTER each step. Every number comes from docs/scale001/m6r2/safety_contract.json (frozen, hashed), whose derivations
are in docs/scale001/m6r2/safety_derivation.json. The robot geometry comes from docs/scale001/m6r2/piper_kinematics.json,
read from the simulator's own model and checked against the simulator's own forward kinematics.

WHAT IS REJECTED (nothing is clamped, clipped or repaired; a violation rejects the whole chunk):
  form          k rows of 14 finite numbers, 1 <= k <= max_chunk and <= the remaining steps
  joint_limit   an arm target outside the model's joint limits
  gripper_range a gripper command outside [0, 1]
  step_limit    an arm target more than step_limit_rad from the previous COMMANDED target (derived from the model's
                velocity limit and the control interval)
  workspace     at the commanded joint angles, a corner of a collision box of a moving link below its floor, outside
                the horizontal box, or above the ceiling
  separation    at the commanded joint angles, the covering spheres of the two arms closer than the minimum gap, or
                an arm closer than the minimum gap to the fixed stand between the arms

WHAT IT IS NOT. The geometric rules are PROXIMITY rules on bounding boxes and covering spheres at the COMMANDED joint
angles. They do not prove that the tracked motion is free of collisions, they do not cover a link against the other
links of its own arm, and they bound no force: the simulator measures none. See the contract's `limits_of_this_contract`."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "docs/scale001/m6r2"
CONTRACT = DOCS / "safety_contract.json"
KINEMATICS = DOCS / "piper_kinematics.json"
ARM = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]                        # positions of the 12 arm targets in a command row
GRIP = [6, 13]
REVOLUTE, PRISMATIC, FIXED = 1, 0, 3


class ContractError(Exception):
    pass


def _quat_R(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _axis_R(axis, angle):
    a = np.asarray(axis, dtype=np.float64)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * (K @ K)


class Kinematics:
    """The dual-arm tree as read from the model. fk(q16) gives every body's rotation and position in the world."""

    def __init__(self, d):
        self.d = d
        self.bodies = d["bodies"]
        self.joints = [(j["parent"], j["child"], j["type"], j["q"], np.asarray(j["axis"], dtype=np.float64), _quat_R(j["X_p"][3:]), np.asarray(j["X_p"][:3], dtype=np.float64),
                        _quat_R(j["X_c"][3:]).T, np.asarray(j["X_c"][:3], dtype=np.float64)) for j in d["joints"]]
        self.lower, self.upper = np.asarray(d["limit_lower"], dtype=np.float64), np.asarray(d["limit_upper"], dtype=np.float64)
        self.grip_closed, self.grip_open = np.asarray(d["gripper_closed"], dtype=np.float64), np.asarray(d["gripper_open"], dtype=np.float64)
        self.corners = [(b["body"], np.asarray(b["corners"], dtype=np.float64)) for b in d["boxes"]]
        self.spheres = {s: (np.asarray([x["body"] for x in d["spheres"] if x["side"] == s]), np.asarray([x["centre"] for x in d["spheres"] if x["side"] == s], dtype=np.float64),
                            np.asarray([x["radius"] for x in d["spheres"] if x["side"] == s], dtype=np.float64)) for s in ("left", "right")}
        self.finger = np.asarray([c == "finger" for c in d["box_class"]])
        self.stand = [(np.asarray(b["lo"], dtype=np.float64), np.asarray(b["hi"], dtype=np.float64)) for b in d["stand_boxes"]]
        self.attach = [(a["body"], np.asarray(a["position"], dtype=np.float64)) for a in d["attach"]]

    def q16(self, row):
        """Joint coordinates of one command row (6 arm angles and one openness per arm) in the model's order."""
        r = np.asarray(row, dtype=np.float64)
        q = np.empty(16)
        for k, (a, g) in enumerate(((slice(0, 6), 6), (slice(7, 13), 13))):
            q[8 * k:8 * k + 6] = r[a]
            q[8 * k + 6:8 * k + 8] = self.grip_closed + r[g] * (self.grip_open - self.grip_closed)
        return q

    def fk(self, q):
        R, p = [None] * len(self.bodies), [None] * len(self.bodies)
        for parent, child, typ, qi, axis, Rp, pp, RcT, pc in self.joints:
            Rw, pw = (np.eye(3), np.zeros(3)) if parent < 0 else (R[parent], p[parent])
            Rj, pj = Rw @ Rp, Rw @ pp + pw
            if typ == REVOLUTE:
                Rj = Rj @ _axis_R(axis, q[qi])
            elif typ == PRISMATIC:
                pj = pj + Rj @ (axis * q[qi])
            elif typ != FIXED:
                raise ContractError(f"joint type {typ} is not supported")
            R[child] = Rj @ RcT
            p[child] = pj - R[child] @ pc
        return np.asarray(R), np.asarray(p)

    def geometry(self, R, p):
        """World corners of every collision box (n, 8, 3) and the covering spheres of each arm."""
        corners = np.asarray([c @ R[b].T + p[b] for b, c in self.corners])
        sph = {s: (np.einsum("nij,nj->ni", R[b], c) + p[b], r) for s, (b, c, r) in self.spheres.items()}
        return corners, sph


def _box_gap(centres, radii, lo, hi):
    d = np.maximum(np.maximum(lo - centres, centres - hi), 0.0)
    return float((np.linalg.norm(d, axis=1) - radii).min())


def clearances(K, R, p):
    """The proximity measures of one rigid configuration (metres). Lower bounds on the distances between the collision
    boxes they cover, not distances between the true surfaces."""
    corners, sph = K.geometry(R, p)
    (cl, rl), (cr, rr) = sph["left"], sph["right"]
    z = corners[:, :, 2].min(axis=1)
    return {"arm_floor_z": float(z[~K.finger].min()), "finger_floor_z": float(z[K.finger].min()), "top_z": float(corners[:, :, 2].max()),
            "xy_lo": corners[:, :, :2].reshape(-1, 2).min(axis=0), "xy_hi": corners[:, :, :2].reshape(-1, 2).max(axis=0),
            "arm_gap": float((np.linalg.norm(cl[:, None] - cr[None], axis=2) - rl[:, None] - rr[None]).min()),
            "stand_gap": min(_box_gap(c, r, lo, hi) for c, r in ((cl, rl), (cr, rr)) for lo, hi in K.stand)}


def _geometry_violations(c, W, hard=False):
    """Violated rules for one set of clearances. `hard` uses the after-step thresholds (tracked state)."""
    k = "stop" if hard else "command"
    bad = []
    if c["arm_floor_z"] < W["table_top_z"] + W[k]["arm_floor_margin_m"] or c["finger_floor_z"] < W["table_top_z"] + W[k]["finger_floor_margin_m"]:
        bad.append(f"workspace: a link box reaches {min(c['arm_floor_z'], c['finger_floor_z']) - W['table_top_z']:+.4f} m relative to the table top (arm links need {W[k]['arm_floor_margin_m']:+.3f}, fingers {W[k]['finger_floor_margin_m']:+.3f})")
    if (c["xy_lo"] < np.asarray(W["box_xy_lo"]) - (W["stop_tolerance_m"] if hard else 0)).any() or (c["xy_hi"] > np.asarray(W["box_xy_hi"]) + (W["stop_tolerance_m"] if hard else 0)).any() \
            or c["top_z"] > W["ceiling_z"] + (W["stop_tolerance_m"] if hard else 0):
        bad.append("workspace: a link box leaves the horizontal box or the ceiling")
    if c["arm_gap"] < W[k]["arm_gap_m"]:
        bad.append(f"separation: the covering spheres of the two arms are {c['arm_gap']:.4f} m apart, minimum {W[k]['arm_gap_m']:.3f}")
    if c["stand_gap"] < W[k]["stand_gap_m"]:
        bad.append(f"separation: an arm is {c['stand_gap']:.4f} m from the stand, minimum {W[k]['stand_gap_m']:.3f}")
    return bad


def validate_chunk(actions, previous, remaining, C, K):
    """Violations of one chunk (empty = accepted). A pure function: nothing is clipped or repaired. `previous` is the
    command the simulator currently holds (the last accepted row, or the observed state before the first chunk)."""
    n = C["action_dim"]
    if not isinstance(actions, list) or not actions or not all(isinstance(r, list) and len(r) == n for r in actions):
        return [f"form: actions must be k rows of {n} numbers, k >= 1"]
    if len(actions) > C["max_chunk"] or len(actions) > remaining:
        return [f"form: chunk of {len(actions)} steps exceeds max_chunk {C['max_chunk']} or the {remaining} steps that remain"]
    if not all(type(v) in (int, float) and math.isfinite(v) for r in actions for v in r):
        return ["form: non-finite or non-numeric value"]
    a = np.asarray(actions, dtype=np.float64)
    prev = np.asarray(previous, dtype=np.float64)
    if prev.shape != (n,) or not np.isfinite(prev).all():
        return ["form: the previous command is not available; nothing can be checked"]
    bad = []
    lo, hi = np.asarray(C["arm_lower_rad"]), np.asarray(C["arm_upper_rad"])
    arms = a[:, ARM]
    out = np.argwhere((arms < lo) | (arms > hi))
    if len(out):
        i, j = out[0]
        bad.append(f"joint_limit: step {i}, arm target {j} = {arms[i, j]:.4f} rad outside [{lo[j]:.4f}, {hi[j]:.4f}] ({len(out)} values)")
    g = a[:, GRIP]
    if ((g < 0) | (g > 1)).any():
        bad.append("gripper_range: a gripper command is outside [0, 1]")
    step = np.abs(np.diff(np.vstack([prev[ARM], arms]), axis=0))
    over = np.argwhere(step > C["step_limit_rad"] + 1e-9)
    if len(over):
        i, j = over[0]
        bad.append(f"step_limit: step {i}, arm target {j} moves {step[i, j]:.4f} rad from the previous command, limit {C['step_limit_rad']:.4f} ({len(over)} values)")
    if bad:                                                           # the geometric rules are evaluated only on commands that are inside the limits
        return bad[:8]
    for i, row in enumerate(a):
        v = _geometry_violations(clearances(K, *K.fk(K.q16(row))), C["workspace"])
        if v:
            return [f"step {i}: {x}" for x in v][:8]
    return []


def observed_stop(body_q, C, K):
    """The reason to stop an episode from the simulator's own rigid state after a step, or None. `body_q` is the
    model's body transform array (position, quaternion xyzw). Non-finite values always stop."""
    b = np.asarray(body_q, dtype=np.float64)
    if b.shape != (len(K.bodies), 7) or not np.isfinite(b).all():
        return "non_finite_state"
    v = _geometry_violations(clearances(K, np.asarray([_quat_R(q) for q in b[:, 3:]]), b[:, :3]), C["workspace"], hard=True)
    return ("observed " + v[0]) if v else None


def model_differences(K, built):
    """Differences between a freshly built simulator model and the frozen kinematics file (empty = the same robot).
    `built` holds the model's bodies, joint arrays, limits, gains and the corners of its arm collision boxes, as the
    simulator process reads them. Guards against a robot asset that was parsed differently (M6-R2 observed
    intermittent faults in the native USD physics parser)."""
    d, bad = K.d, []
    if built["bodies"] != d["bodies"]:
        bad.append("bodies")
    for k in ("parent", "child", "type", "q"):
        if [j[k] for j in d["joints"]] != list(built[f"joint_{k}"]):
            bad.append(f"joint_{k}")
    for k, tol in (("X_p", 1e-5), ("X_c", 1e-5), ("axis", 1e-6)):
        if not np.allclose([j[k] for j in d["joints"]], built[f"joint_{k}"], atol=tol):
            bad.append(f"joint_{k}")
    for k in ("limit_lower", "limit_upper"):
        if not np.allclose(d[k], built[k], atol=1e-6):
            bad.append(k)
    for k in ("target_ke", "target_kd", "velocity_limit_rad_s", "effort_limit"):
        if not np.allclose(d[k], built[k], rtol=1e-5):
            bad.append(k)
    if len(built["box_corners"]) != len(d["boxes"]) or not np.allclose([b["corners"] for b in d["boxes"]], built["box_corners"], atol=1e-5):
        bad.append("collision boxes")
    return bad


def contact_stop(touching, C):
    """The reason to stop from the classified touching pairs of one step ({class: count}), or None."""
    hit = sorted(k for k, v in touching.items() if v and k in C["stop_contact_classes"])
    return f"collision: {', '.join(hit)} touching" if hit else None


def _load(path, key):
    raw = Path(path).read_bytes()
    d = json.loads(raw)
    if d.get("schema") != key:
        raise ContractError(f"{Path(path).name} is not a {key} file")
    return {**d, "sha256": hashlib.sha256(raw).hexdigest()}


def kinematics(path=KINEMATICS):
    return Kinematics(_load(path, "m6-piper-kinematics/1"))


def contract(path=CONTRACT, kin_path=KINEMATICS):
    """The frozen contract, refused when it does not name the kinematics file that is on disk."""
    c = _load(path, "m6-cloth-safety-contract/1")
    if c["kinematics_sha256"] != hashlib.sha256(Path(kin_path).read_bytes()).hexdigest():
        raise ContractError("the safety contract names a different kinematics file")
    w = c["workspace"]
    need = {"table_top_z", "box_xy_lo", "box_xy_hi", "ceiling_z", "stop_tolerance_m", "command", "stop"}
    if not need <= set(w) or any(set(w[k]) != {"arm_floor_margin_m", "finger_floor_margin_m", "arm_gap_m", "stand_gap_m"} for k in ("command", "stop")) or not 0 < c["step_limit_rad"] <= c["velocity_limit_rad_s"] * c["control_dt_s"] + 1e-12:
        raise ContractError("the safety contract is incomplete or its step limit exceeds the velocity limit times the control interval")
    return c
