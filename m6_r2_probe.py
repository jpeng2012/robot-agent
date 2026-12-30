#!/usr/bin/env python3
"""SCALE001-M6-R2: design of the ONE fixed reach-and-close probe (trusted, CPU only, policy environment).

The probe is a diagnostic of the action interface, not a manipulation capability: it is computed once, here, from the
diagnostic garment's PRIVILEGED initial cloth state (never available to a capability), written to a fixed command
table with its hash, validated row by row against the frozen safety contract, and replayed by the simulator process
without reading any observation. It folds nothing.

  phases (left arm; the right arm holds its initial angles and stays open)
    reach      joint-space ramp from the initial angles to 8 cm above one cloth point, gripper pointing down
    settle     hold
    descend    straight down to the capture height (attach point 4 mm above the cloth point)
    settle     hold
    close      gripper command 0 (capture is decided by the simulator's own rule)
    lift       straight up 5 cm with the gripper closed: the small permitted movement for the persistence check
    hold       hold
    open       gripper command 1 (release)
    retreat    straight up 5 cm more, then a joint-space ramp back to the initial angles, then hold to step 2000

  .venv/bin/python is not enough (numpy): ../external/scale001/policy-venv/bin/python m6_r2_probe.py <garment> <state_index> <particles .npy|.npz> <out stem>"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

import m6_cloth_safety as S

RATE = 0.015                     # rad per step on every joint in the probe: half of the contract's step limit
TARGET_XY = (0.43, 0.19)         # the cloth point nearest to this, inside the left arm's downward reach (chosen before any contact run)
APPROACH_M, CAPTURE_ABOVE_M, LIFT_M = 0.08, 0.004, 0.05
SETTLE, CLOSE_HOLD, LIFT_HOLD, OPEN_HOLD = 60, 60, 100, 60
STEPS = 2000
MAX_REPETITIONS = 3              # in all of M6-R2: two on diagnostic garment 1 state 0, one on diagnostic garment 2 state 1
HOME = np.array([0.0] * 6 + [1.0] + [0.0] * 6 + [1.0])


def _ik(K, target, x0):
    lb, la = K.attach[0]
    lo, hi = np.asarray(K.d["arm_lower_rad"][:6]), np.asarray(K.d["arm_upper_rad"][:6])

    def f(q6):
        row = HOME.copy()
        row[:6] = q6
        R, p = K.fk(K.q16(row))
        return np.concatenate([R[lb] @ la + p[lb] - target, R[lb][:, 2] - np.array([0.0, 0.0, -1.0])])
    r = least_squares(f, x0, bounds=(lo, hi), xtol=1e-12, ftol=1e-12)
    if np.abs(r.fun).max() > 2e-4:
        raise SystemExit(f"no downward pose reaches {target.round(4).tolist()} (residual {np.abs(r.fun).max():.2e})")
    return r.x


def _ramp(a, b):
    n = max(1, int(np.ceil(np.abs(b - a).max() / RATE)))
    return [a + (b - a) * k / n for k in range(1, n + 1)]


def _cartesian(K, q, z0, z1, xy, grip):
    """Straight vertical line of the attach point, IK at every 2 mm, joint ramps between."""
    rows, n = [], max(1, int(np.ceil(abs(z1 - z0) / 0.002)))
    for k in range(1, n + 1):
        qn = _ik(K, np.array([xy[0], xy[1], z0 + (z1 - z0) * k / n]), q)
        for r in _ramp(q, qn):
            rows.append(r)
        q = qn
    return [_row(r, grip) for r in rows], q


def _row(q6, grip):
    r = HOME.copy()
    r[:6], r[6] = q6, grip
    return r


def design(garment, index, particles):
    K, C = S.kinematics(), S.contract()
    P = np.asarray(particles, dtype=np.float64)
    i = int(np.linalg.norm(P[:, :2] - np.asarray(TARGET_XY), axis=1).argmin())
    pt = P[i]
    top = K.d["table_top_z"]
    q_home = np.zeros(6)
    q_pre = _ik(K, pt + [0, 0, APPROACH_M], np.array([-0.5, 1.4, -0.7, 0.0, 0.7, 0.0]))
    rows, ph = [], []

    def add(name, rs):
        ph.append({"phase": name, "start": len(rows), "end": len(rows) + len(rs)})
        rows.extend(rs)
    add("reach", [_row(r, 1.0) for r in _ramp(q_home, q_pre)])
    add("settle_above", [_row(q_pre, 1.0)] * SETTLE)
    d, q_cap = _cartesian(K, q_pre, pt[2] + APPROACH_M, pt[2] + CAPTURE_ABOVE_M, pt[:2], 1.0)
    add("descend", d)
    add("settle_at_capture_height", [_row(q_cap, 1.0)] * SETTLE)
    add("close", [_row(q_cap, 0.0)] * CLOSE_HOLD)
    lf, q_up = _cartesian(K, q_cap, pt[2] + CAPTURE_ABOVE_M, pt[2] + CAPTURE_ABOVE_M + LIFT_M, pt[:2], 0.0)
    add("lift", lf)
    add("hold_lifted", [_row(q_up, 0.0)] * LIFT_HOLD)
    add("open", [_row(q_up, 1.0)] * OPEN_HOLD)
    rt, q_hi = _cartesian(K, q_up, pt[2] + CAPTURE_ABOVE_M + LIFT_M, pt[2] + CAPTURE_ABOVE_M + 2 * LIFT_M, pt[:2], 1.0)
    add("retreat_up", rt)
    add("return", [_row(r, 1.0) for r in _ramp(q_hi, q_home)])
    add("hold_home", [HOME.copy()] * (STEPS - len(rows)))
    T = np.asarray(rows)
    assert T.shape == (STEPS, 14) and np.isfinite(T).all()
    # the frozen validator, exactly as the host applies it: chunks of max_chunk rows, each against the previous command
    prev, bad = HOME.tolist(), []
    for a in range(0, STEPS, C["max_chunk"]):
        chunk = [[float(v) for v in r] for r in T[a:a + C["max_chunk"]]]
        bad += [f"rows {a}..: {x}" for x in S.validate_chunk(chunk, prev, STEPS - a, C, K)]
        prev = chunk[-1]
    clear = [S.clearances(K, *K.fk(K.q16(r))) for r in T]
    close_start = next(p["start"] for p in ph if p["phase"] == "close")
    open_start = next(p["start"] for p in ph if p["phase"] == "open")
    spec = {"what": "SCALE001-M6-R2 reach-and-close probe: one fixed command table, no observation used", "garment": garment, "state_index": index, "rows": STEPS, "phases": ph,
            "target_particle": {"index": i, "position_m": pt.round(5).tolist(), "height_above_table_m": round(float(pt[2] - top), 5), "note": "privileged; trusted design record only"},
            "capture_attach_point_m": (pt + [0, 0, CAPTURE_ABOVE_M]).round(5).tolist(), "lift_m": LIFT_M, "rate_rad_per_step": RATE,
            "attach_window": [0, close_start + 1, open_start + 40], "expected": {"left_attaches_after_close": True, "attached_through_lift_and_hold": True, "released_after_open": True, "right_never_attaches": True},
            "bounds": {"contract_validation_violations": bad, "min_arm_floor_above_table_m": round(min(c["arm_floor_z"] for c in clear) - top, 4), "min_finger_floor_above_table_m": round(min(c["finger_floor_z"] for c in clear) - top, 4),
                       "min_arm_gap_m": round(min(c["arm_gap"] for c in clear), 4), "min_stand_gap_m": round(min(c["stand_gap"] for c in clear), 4), "max_step_rad": round(float(np.abs(np.diff(np.vstack([HOME, T]), axis=0)[:, S.ARM]).max()), 5)},
            "stop_on": ["any contract rejection (the run uses contract: true)", "any after-step stop of the contract", "an attachment outside the window, or of the right gripper", "a non-finite state"],
            "max_repetitions": MAX_REPETITIONS}
    return T, spec


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    g, idx, src, stem = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
    z = np.load(src)
    P = z["initial_particle_q"] if src.suffix == ".npz" and "initial_particle_q" in z.files else z["particle_q"][idx] if src.suffix == ".npz" else z
    T, spec = design(g, idx, P)
    np.save(f"{stem}.npy", T)
    spec["table_sha256"] = hashlib.sha256(Path(f"{stem}.npy").read_bytes()).hexdigest()
    spec["particles_source_sha256"] = hashlib.sha256(src.read_bytes()).hexdigest()
    Path(f"{stem}.json").write_text(json.dumps(spec, indent=1) + "\n")
    print(json.dumps({k: spec[k] for k in ("target_particle", "attach_window", "bounds", "table_sha256")}, indent=1))
