#!/usr/bin/env python3
"""SCALE001-M10 block handover: the frozen reconstruction-fidelity rule (TRUSTED SIDE; pure Python, no simulator).
Written 2026-12-11 (turn 61) for Stage 1R, before any prefix rebuild has run. Imported by the scene tool inside the
simulator image (mounted at /m4) and by the trusted runner on the host.

A rebuilt situation is compared with the privileged record of the recorded episode at the trigger step T:
  block      centre within BLOCK_M of the recorded centre, and the same tilt class (lying = over LYING_DEG from vertical);
  contact    the same set of grippers touching the block (the recorder's finger links);
  fingers    every measured finger joint within FINGER_M of its recorded value.
After the rebuild, the next recorded actions (at most 100) are replayed; the rebuild FOLLOWS the recording if the block is
then within FOLLOW_M of the recorded centre at the same step, with the same tilt class (the Stage 1 rule, unchanged).
Faithful = both. Thresholds are fixed here and never tuned on Stage 1R results."""
import math

BLOCK_M, FINGER_M, FOLLOW_M, LYING_DEG, MIN_FOLLOW = 0.01, 0.002, 0.03, 60.0, 10
HELD_Z_M = 0.875           # "mid-handover": a gripper touches the block and its centre is above this height. A 20 cm block
                           # standing on the pad or the table has its centre at about 0.846 m; held blocks in the recordings are
                           # at 0.90-0.93 m; the threshold is halfway


def tilt(q):
    w, x, y, z = q
    return math.degrees(math.acos(max(-1.0, min(1.0, abs(1 - 2 * (x * x + y * y))))))


def lying(pose7):
    return tilt(pose7[3:7]) > LYING_DEG


def expect(rec, header):
    """What the rebuild must show at T, from one privileged record row (and the record's header)."""
    fl = header["finger_links"]
    box = rec["objects"]["box"]
    touching = sorted(side for side in ("left", "right") if any("box" in c[:2] and set(c[:2]) & set(fl[side]) for c in rec["contacts"]))
    fingers = {f["joint"]: f["qpos"] for side in ("left", "right") for f in rec["gripper_fingers_measured"][side]}
    return {"box": box, "touching": touching, "fingers": fingers}


def at_trigger(measured, want):
    """measured: {"box": pose7, "touching": [...], "fingers": {joint: qpos}} from the rebuilt scene. Returns (ok, detail)."""
    d = math.dist(measured["box"][:3], want["box"][:3])
    miss = sorted(set(want["fingers"]) - set(measured["fingers"]))
    fe = max((abs(measured["fingers"][j] - q) for j, q in want["fingers"].items() if j in measured["fingers"]), default=0.0)
    det = {"block_m": round(d, 5), "tilt_class_same": lying(measured["box"]) == lying(want["box"]), "touching": sorted(measured["touching"]),
           "touching_recorded": want["touching"], "finger_err_m": round(fe, 6), "fingers_missing": miss}
    ok = d <= BLOCK_M and det["tilt_class_same"] and det["touching"] == want["touching"] and fe <= FINGER_M and not miss
    return ok, det


def follows(box_now, box_recorded, steps):
    """After `steps` replayed recorded actions. Fewer than MIN_FOLLOW steps (the episode ended): judged on the trigger alone."""
    if steps < MIN_FOLLOW or box_recorded is None:
        return True, f"{steps} replayed steps: judged at the trigger alone"
    d = math.dist(box_now[:3], box_recorded[:3])
    same = lying(box_now) == lying(box_recorded)
    return d <= FOLLOW_M and same, f"after {steps} replayed steps the block is {d * 100:.1f} cm from the recording; tilt class {'same' if same else 'differs'}"


def mid_handover(want):
    return bool(want["touching"]) and want["box"][2] > HELD_Z_M
