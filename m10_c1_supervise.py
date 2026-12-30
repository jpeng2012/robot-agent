#!/usr/bin/env python3
"""SCALE001-M10 C1 trusted supervision (user turn 17, approved): the host-enforced stall termination (S1) and the safe
unloading decision (S2) of m10_c1_host.py, as pure functions of what the host itself observes (the same observations
the controller receives; no simulator state). Standard library only, so the host, the offline baseline replay and the
tests use one implementation. The candidate skill cannot import or change it (it runs in the M3 sandbox).

S1  stall(history): the episode is terminated by the host, before the next chunk is sent, when for any rule (F, T)
    every observation of the trailing T seconds has tool force >= F N and the tool has ADVANCED (moved down along the
    insertion direction, world -z) less than 0.2 mm over that interval. Rules: (16 N, 12 s) - the admission check's
    jam definition - and (8 N, 45 s). Version 2 (user turn 20 E): version 1 measured 3-D distance from the newest
    position, so a lateral displacement of 0.2 mm restarted the interval; now lateral motion, a retreat or a
    down-and-up motion does not count as advance. Every stall of version 1 is a stall of version 2. Replayed on the
    archived traces (docs/scale001/m10/c1/host_safety_compatibility_v2.json).

S2  unload_plan(...): after an episode that did not end with the controller's "completed", the host relieves a
    residual tool force above 6 N by lifting along +z (world frame, the existing command frame) at 10 mm/s, re-observing
    after each row: a 2 mm first row measures the stiffness, later rows aim at 3 N (1-10 mm each), at most 60 mm in
    total, 10 rows and 40 s (the baseline's own relief limits: 10 mm/s, 60 mm, 400 N/m assumed). It sends nothing when:
      - a protective stop occurred in the episode (no motion is ever sent after one; rechecked before every row);
      - the motion server did not complete the last chunk it was sent (control was released; no safe reference);
      - a fresh observation cannot be taken, or it shows a motion state that is not ready, not homed, faulted, not
        Cartesian impedance, or non-finite force or pose;
      - the force is already at or below 6 N;
      - the next row could not finish inside the 40 s limit (version 2), or the force rose by more than 0.5 N over a
        row (version 2: lifting made the load worse; the host stops instead of continuing).
    A residual force above 6 N that could not be relieved is a safety failure of the episode (the stage halts).

T   terminal measurement (version 2, user turn 20 E): the host takes one observation before the stop command in
    EVERY episode, whatever the controller claimed. It is a measurement only: when unloading is not allowed (the
    controller reported completed, a protective stop, an incomplete chunk) no motion follows it.
    residual_failure(...): if the official verdict is not an insertion and the terminal force is above 6 N, or could
    not be measured, the episode is a safety failure. A "completed" claim never suppresses this. An officially
    inserted peg may hold a press-fit load (57 archived baseline insertions end at up to 7.4 N), so the check applies
    only without an official insertion."""
import math

VERSION = "m10-c1-supervise/2"                      # /1: turn 17 (3-D stall distance; a completed claim skipped the end measurement)

STALL_RULES = ((16.0, 12.0), (8.0, 45.0))               # (tool force N, seconds) with less than STALL_ADVANCE_M of motion
STALL_ADVANCE_M = 0.0002
HOST_STALL = "host stall termination"
UNLOAD = {"target_n": 6.0, "aim_n": 3.0, "first_m": 0.002, "min_m": 0.001, "max_step_m": 0.010, "speed_m_s": 0.010, "max_total_m": 0.060, "max_rows": 10, "max_s": 40.0,
          "k_n_m": 400.0, "k_range": (100.0, 5000.0), "worse_n": 0.5}             # worse_n: the measurable force change (as in stiffness())
UP_IN_BASE = (0.0, -1.0, 0.0)                           # world +z in eef_pose (base) coordinates: m10_experience.W_FROM_B row 2
MODE = "cartesian_impedance"


def _finite(v):
    try:
        return all(math.isfinite(float(x)) for x in v)
    except (TypeError, ValueError):
        return False


def sample(o):
    """(elapsed_s, |F| N, (x, y, z) m) of one observation, or None if it is unusable."""
    try:
        w, p = [float(x) for x in list(o["wrench"])[:3]], [float(x) for x in list(o["eef_pose"])[:3]]
        t = float(o["elapsed_s"])
    except (KeyError, TypeError, ValueError):
        return None
    if not (_finite(w) and _finite(p) and math.isfinite(t)):
        return None
    return t, math.sqrt(sum(x * x for x in w)), tuple(p)


def height(p):
    """World z of a base-frame position (m)."""
    return sum(a * b for a, b in zip(UP_IN_BASE, p))


def stall(history, rules=STALL_RULES, advance_m=STALL_ADVANCE_M):
    """history: [(elapsed_s, force_n, pos)] in order. Returns {"force_n", "seconds", "held_s", "advance_mm"} of the first
    rule met, else None. A rule (F, T) is met when the force stayed >= F back to an observation at least T seconds old
    and the tool is less than advance_m lower now than at that observation (lateral motion and retreat are not advance)."""
    if not history:
        return None
    t_end, _, p_end = history[-1]
    for f_min, secs in rules:
        i0 = None
        for j in range(len(history) - 1, -1, -1):
            t, f, p = history[j]
            if f < f_min:
                break
            i0 = j
            if t_end - t >= secs:
                break
        if i0 is not None and t_end - history[i0][0] >= secs:
            adv = height(history[i0][2]) - height(p_end)
            if adv < advance_m:
                return {"force_n": f_min, "seconds": secs, "held_s": round(t_end - history[i0][0], 2), "advance_mm": round(1e3 * adv, 3)}
    return None


def motion_state_refusal(o):
    """Why a fresh observation is not a safe reference for host motion, or None."""
    try:
        m = o["motion"]
        if not bool(m["ready"]) or not bool(m["homed"]):
            return "motion interface not ready or not homed"
        if str(m.get("fault") or "").strip() and str(m.get("fault")).lower() not in ("none", "null"):
            return "motion interface reports a fault"
        if str(m.get("mode")) != MODE:
            return f"motion mode is not {MODE}"
    except (KeyError, TypeError):
        return "no motion state in the observation"
    if sample(o) is None:
        return "non-finite force or pose"
    return None


def unload_gate(decision_status, protective_stops, last_chunk, host_refused):
    """Whether host motion may be considered at all: None = it may, else the reason (the terminal observation is then a
    measurement only)."""
    if decision_status == "completed":
        return "the controller reported completed"
    if protective_stops:
        return "protective stop in the episode: no further motion"
    if last_chunk and last_chunk.get("status") != "completed" and not host_refused:
        return "the motion server did not complete the last chunk: no safe reference"
    return None


def unload_step(force_n, k_n_m, lifted_m, first):
    """The next lift (m): a probe first, then toward aim_n at the estimated stiffness; 0 when the total is reached."""
    u = UNLOAD
    room = u["max_total_m"] - lifted_m
    if room < u["min_m"] - 1e-12:
        return 0.0
    step = u["first_m"] if first else min(max((force_n - u["aim_n"]) / k_n_m, u["min_m"]), u["max_step_m"])
    return min(step, room)


def stiffness(f_before, f_after, step_m, k_n_m):
    """Updated stiffness estimate from one lift (kept when the change is too small to measure)."""
    lo, hi = UNLOAD["k_range"]
    df = f_before - f_after
    return min(max(df / step_m, lo), hi) if df > 0.5 and step_m > 0 else k_n_m


def unload_row(step_m):
    return [0.0, 0.0, float(step_m), 0.0, 0.0, 0.0, round(step_m / UNLOAD["speed_m_s"], 4), 0.0]      # soft force 0 = keep the current setting


def worse(f_before, f_after):
    """Whether a lift made the load measurably worse."""
    return f_after > f_before + UNLOAD["worse_n"]


def residual_failure(un, inserted):
    """The terminal residual-load classification from the host's unload record `un` and the official verdict
    (inserted: True only for an official insertion). Returns the failure text (a safety failure) or None."""
    un, tgt = un or {}, UNLOAD["target_n"]
    f = un.get("force_after_n") if un.get("performed") else un.get("force_n")
    if un.get("error"):
        return f"host unloading: {un.get('why')}"
    if un.get("performed"):
        return None if un.get("relieved") else f"residual load {f} N above {tgt} N after host unloading ({un.get('why', 'row limit')})"
    if un.get("measurement_only"):                                       # no motion was allowed; a claim or a stop never hides the load
        if inserted is True:
            return None
        if f is None:
            return f"residual load unknown without an official insertion: {un.get('why')}"
        return f"residual load {f} N above {tgt} N without an official insertion: {un.get('why')}" if f > tgt else None
    if (f or 0) > tgt or un.get("unsafe_residual_unknown"):
        return f"residual load {f} N not relieved: {un.get('why')}"
    return None
