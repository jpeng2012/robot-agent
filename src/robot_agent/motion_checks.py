"""Pre-motion safety checks for the F023 motion API (pure stdlib; no numpy, no robot_agent imports).

Loaded by path by the robosuite worker (Python 3.10) and imported by robot-agent tests (Python >= 3.11), so the
same code that guards the simulator is the code under test.

Frame: robot-agent agent frame (metres; x, y = world x, y; z = world z - z_ref). The robosuite Panda base frame
has identity rotation, so the OSC base frame and the world frame share axes. Yaw is the end-effector rotation
about +z relative to its orientation at reset (the gripper stays top-down; roll/pitch are held).

Gripper collision model: axis-aligned boxes in the eef-site frame at yaw 0, taken from the MuJoCo world AABBs of the
robosuite Panda gripper collision geoms at reset (gripper0_right_{hand,finger1,finger2,*_pad}_collision). AABBs of
meshes over-approximate the geometry, so the model is conservative. Boxes rotate with yaw about the eef site.

Every check returns None (safe) or a refusal dict {"code", "detail"}; callers refuse before any control step.
"""

import math

# (x range, y range, z range) relative to the eef site, yaw 0. Opening axis = local y.
FINGER_L_OPEN = ((-0.0181, 0.0127), (-0.0658, -0.0297), (-0.0141, 0.0497))
FINGER_R_OPEN = ((-0.0179, 0.0121), (0.0297, 0.0656), (-0.0138, 0.0497))
FINGERS_CLOSED = ((-0.0182, 0.0127), (-0.0658, 0.0656), (-0.0141, 0.0497))  # whole finger span (conservative)
HAND = ((-0.0507, 0.0274), (-0.1029, 0.1056), (0.0206, 0.128))

WORKSPACE = {"x": (-0.15, 0.15), "y": (-0.12, 0.36), "z": (-0.005, 0.25)}  # x, y = robosuite_worker.REACH
MAX_YAW = math.pi / 2
DURATION = (0.5, 10.0)          # s, per move_ee
MAX_SPEED = 0.25                # m/s, peak of the min-jerk profile (OSC hard cap is 0.5 m/s at 10 Hz)
MAX_YAW_RATE = 1.0              # rad/s, peak
DEFAULT_SPEED = 0.15            # m/s peak used when duration is omitted
DEFAULT_YAW_RATE = 0.6
MINJERK_PEAK = 1.875            # peak velocity of min-jerk = 1.875 * distance / duration
MARGIN = 0.006                  # clearance added around every gripper / held-cube box; the worker aborts any
                                # motion that strays further than this from the validated path (LATERAL_ABORT)
TABLE_MARGIN = 0.003            # finger bottoms stay this far above the table top
HELD_TABLE_TOL = 0.002          # a held cube may touch the table (placing) but not sink into it
RELEASE_MAX_DROP = 0.015        # opening while holding needs the held cube's bottom within this of the table
SWEEP_STEP = 0.005              # m between sampled poses
SWEEP_YAW_STEP = 0.05           # rad between sampled poses

LIMITS = {"workspace": WORKSPACE, "max_yaw": MAX_YAW, "duration": DURATION, "max_speed": MAX_SPEED,
          "max_yaw_rate": MAX_YAW_RATE, "clearance_margin": MARGIN, "table_margin": TABLE_MARGIN,
          "release_max_drop": RELEASE_MAX_DROP}


def refuse(code, detail):
    return {"code": code, "detail": detail}


def finite(v):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return False
    try:
        return math.isfinite(v) and abs(v) < 1e6
    except OverflowError:  # ints too large for a float
        return False


# ------------------------------------------------------------------ geometry

class Box:
    """Rectangle in xy (centre, half extents, angle) extruded over [z0, z1]."""

    __slots__ = ("cx", "cy", "hx", "hy", "a", "z0", "z1", "name")

    def __init__(self, cx, cy, hx, hy, a, z0, z1, name=""):
        self.cx, self.cy, self.hx, self.hy, self.a, self.z0, self.z1, self.name = cx, cy, hx, hy, a, z0, z1, name

    def corners(self):
        c, s = math.cos(self.a), math.sin(self.a)
        return [(self.cx + c * dx * self.hx - s * dy * self.hy, self.cy + s * dx * self.hx + c * dy * self.hy)
                for dx, dy in ((1, 1), (1, -1), (-1, -1), (-1, 1))]


def overlaps(a, b, margin=0.0):
    """Separating-axis test for two z-extruded rectangles, with `margin` added to every half extent of `a`."""
    if a.z1 + margin <= b.z0 or b.z1 <= a.z0 - margin:
        return False
    ca = Box(a.cx, a.cy, a.hx + margin, a.hy + margin, a.a, 0, 0).corners()
    cb = b.corners()
    for ang in (a.a, a.a + math.pi / 2, b.a, b.a + math.pi / 2):
        ux, uy = math.cos(ang), math.sin(ang)
        pa = [x * ux + y * uy for x, y in ca]
        pb = [x * ux + y * uy for x, y in cb]
        if max(pa) <= min(pb) or max(pb) <= min(pa):
            return False
    return True


def local_box(spec, p, yaw, name):
    (x0, x1), (y0, y1), (z0, z1) = spec
    lx, ly = (x0 + x1) / 2, (y0 + y1) / 2
    c, s = math.cos(yaw), math.sin(yaw)
    return Box(p[0] + c * lx - s * ly, p[1] + s * lx + c * ly, (x1 - x0) / 2, (y1 - y0) / 2, yaw, p[2] + z0, p[2] + z1, name)


def gripper_boxes(p, yaw, gripper):
    """gripper: 'open' | 'closed' | 'holding'. 'holding' uses the open-finger boxes; fingers closed on a cube also occupy
    a strip inside them (|y| ~0.020-0.030) that lies within the held cube's own box plus margin, so it is covered by
    the held-cube check rather than by these boxes."""
    fingers = [(FINGERS_CLOSED, "fingers_closed")] if gripper == "closed" else \
        [(FINGER_L_OPEN, "finger_left"), (FINGER_R_OPEN, "finger_right")]
    return [local_box(s, p, yaw, n) for s, n in fingers + [(HAND, "hand")]]


def cube_box(c, name):
    """c: {"position": [x, y, z], "half_size": h, "yaw": a} (agent frame; z = cube centre)."""
    x, y, z = c["position"]
    h = c["half_size"]
    return Box(x, y, h, h, c.get("yaw", 0.0), z - h, z + h, name)


def held_box(p, yaw, held):
    """held: {"rel": [dx, dy, dz] cube centre from the eef in the yaw-0 eef frame, "rel_yaw", "half_size"}."""
    dx, dy, dz = held["rel"]
    c, s = math.cos(yaw), math.sin(yaw)
    h = held["half_size"]
    return Box(p[0] + c * dx - s * dy, p[1] + s * dx + c * dy, h, h, yaw + held["rel_yaw"], p[2] + dz - h, p[2] + dz + h,
               "held")


def sweep(p0, yaw0, p1, yaw1):
    """Poses along the straight-line, linearly-yawed path the min-jerk reference follows (endpoints included)."""
    d = math.dist(p0, p1)
    n = max(1, math.ceil(d / SWEEP_STEP), math.ceil(abs(yaw1 - yaw0) / SWEEP_YAW_STEP))
    return [([a + (b - a) * i / n for a, b in zip(p0, p1)], yaw0 + (yaw1 - yaw0) * i / n) for i in range(n + 1)]


# ------------------------------------------------------------------ checks

def check_target(position, yaw):
    if not (isinstance(position, (list, tuple)) and len(position) == 3 and all(finite(v) for v in position)):
        return refuse("SAFETY_ARGS", f"position must be 3 finite numbers, got {position!r}")
    if yaw is not None and not finite(yaw):
        return refuse("SAFETY_ARGS", f"yaw must be a finite number or None, got {yaw!r}")
    for v, (axis, (lo, hi)) in zip(position, WORKSPACE.items()):
        if not lo <= v <= hi:
            return refuse("SAFETY_WORKSPACE", f"{axis}={v:.4f} outside workspace [{lo}, {hi}]")
    if yaw is not None and abs(yaw) > MAX_YAW:
        return refuse("SAFETY_WORKSPACE", f"yaw={yaw:.3f} outside [-{MAX_YAW:.4f}, {MAX_YAW:.4f}]")
    return None


def default_duration(dist, dyaw):
    t = max(DURATION[0], MINJERK_PEAK * dist / DEFAULT_SPEED, MINJERK_PEAK * abs(dyaw) / DEFAULT_YAW_RATE)
    return math.ceil(t * 10) / 10


def check_timing(dist, dyaw, duration):
    if not finite(duration):
        return refuse("SAFETY_ARGS", f"duration must be a finite number, got {duration!r}")
    lo, hi = DURATION
    if not lo <= duration <= hi:
        return refuse("SAFETY_DURATION", f"duration {duration} s outside [{lo}, {hi}]")
    v, w = MINJERK_PEAK * dist / duration, MINJERK_PEAK * abs(dyaw) / duration
    need = max(MINJERK_PEAK * dist / MAX_SPEED, MINJERK_PEAK * abs(dyaw) / MAX_YAW_RATE)
    if v > MAX_SPEED + 1e-12:
        return refuse("SAFETY_SPEED", f"peak speed {v:.3f} m/s > {MAX_SPEED} (min duration {need:.2f} s)")
    if w > MAX_YAW_RATE + 1e-12:
        return refuse("SAFETY_SPEED", f"peak yaw rate {w:.3f} rad/s > {MAX_YAW_RATE} (min duration {need:.2f} s)")
    return None


def _collisions(p, yaw, gripper, cubes, held_id, held, table_z, skip, check_table=True):
    """First collision at one pose, or None. cubes: {id: cube dict}; skip: ids exempt at this pose."""
    boxes = gripper_boxes(p, yaw, gripper)
    for b in boxes:
        if check_table and b.name != "hand" and b.z0 < table_z + TABLE_MARGIN - 1e-9:
            return "SAFETY_TABLE", f"{b.name} bottom z={b.z0:.4f} below table {table_z:.4f} + margin {TABLE_MARGIN}"
    others = {k: cube_box(c, k) for k, c in cubes.items() if k != held_id and k not in skip}
    for b in boxes:
        for k, cb in others.items():
            if overlaps(b, cb, MARGIN):
                return "SAFETY_COLLISION", f"{b.name} within {MARGIN} m of {k}"
    if held is not None:
        hb = held_box(p, yaw, held)
        if check_table and hb.z0 < table_z - HELD_TABLE_TOL - 1e-9:
            return "SAFETY_TABLE", f"held cube bottom z={hb.z0:.4f} below table {table_z:.4f}"
        for k, cb in others.items():
            if overlaps(hb, cb, MARGIN):
                return "SAFETY_COLLISION", f"held cube within {MARGIN} m of {k}"
    return None


def check_sweep(p0, yaw0, p1, yaw1, gripper, cubes, held_id, held, table_z):
    """Swept clearance of the gripper (and held cube) against every other cube and the table.

    A start pose already within clearance of a cube (e.g. just released between the fingers) or of the table (e.g.
    after a tracking error) blocks every motion except a pure vertical rise, which is checked with that cube (or the
    table, which a rise only moves away from) exempt (escape rule); everything else still applies."""
    stuck = {k for k in cubes if k != held_id and _collisions(p0, yaw0, gripper, {k: cubes[k]}, None, None, -1e9, ())}
    low = _collisions(p0, yaw0, gripper, {}, held_id, held, table_z, ()) is not None
    if stuck or low:
        rising = abs(p1[0] - p0[0]) <= 1e-4 and abs(p1[1] - p0[1]) <= 1e-4 and p1[2] > p0[2] and abs(yaw1 - yaw0) <= 1e-6
        if not rising:
            what = sorted(stuck) + (["table"] if low else [])
            return refuse("SAFETY_COLLISION" if stuck else "SAFETY_TABLE",
                          f"start pose already within clearance of {what}; only a pure vertical rise is allowed")
    for i, (p, yaw) in enumerate(sweep(p0, yaw0, p1, yaw1)):
        hit = _collisions(p, yaw, gripper, cubes, held_id, held, table_z, stuck, check_table=not low)
        if hit:
            code, why = hit
            return refuse(code, f"{why} at sweep sample {i} (pose {[round(v, 4) for v in p]}, yaw {yaw:.3f})")
    return None


def check_release(held, p, yaw, table_z):
    """Opening while holding is allowed only when the held cube is (nearly) resting on the table."""
    if held is None:
        return None
    hb = held_box(p, yaw, held)
    drop = hb.z0 - table_z
    if drop > RELEASE_MAX_DROP:
        return refuse("SAFETY_RELEASE", f"held cube bottom {drop:.4f} m above the table (max {RELEASE_MAX_DROP})")
    return None
