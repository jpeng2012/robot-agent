"""SCALE001-M10 foundational peg-insertion controller (F2): the DEPLOYABLE capability. Written by hand from established
methods; no coding agent was used. One file, the capability protocol of the frozen insertion host:
RecoveryCapability.reset(instruction, history) / step(observation, remaining_budget) -> {"actions", "status", "evidence"}.

INPUTS this file uses: the capability observation only (the three 320x240 RGB images, eef_pose, wrench, elapsed_s) and
disclosed constants: the fixed-camera calibration (user decision A7), nominal peg and hole dimensions (task text: peg
about 8 mm x 50 mm, hole depth 25 mm; the peg's 0.5 mm end chamfer from the part model), the published motion limits
and the arm's nominal Cartesian stiffness (400 N/m, used only to size force relief). It has no other source of
geometry and no code path that reads anything else.

GEOMETRY PROVIDER. make_geometry() returns the object that answers "where is the peg end relative to the hole top, and
along which axes": estimate(obs, tcp, R_tcp, measure) -> {"valid", "r", "hole_axis", "peg_axis", "sigma", "src", ...},
r = peg end centre - hole top centre, world axes, metres. This file defines exactly one provider, VisionGeometry. The
trusted D0 diagnostic (m10_d0.py) builds a SEPARATE program by appending an oracle provider to an unchanged copy of
this file; this file never contains, imports or activates it.

FRAMES (insert_f2/3). Every geometry quantity, with its frame:
  W   agent world: origin at the robot base (robot0_link0), simulator world axes (z up). tcp = TCP (robosuite
      gripper0_grip_site) position in W and R_tcp = TCP orientation (columns = TCP axes in W), both from eef_pose
      (exact kinematics, base frame B rotated to W by W_FROM_B).
  Hf  hole frame: origin at the hole top centre, axes = W axes. Valid because the bore is vertical and axisymmetric
      (its random yaw does not matter) and both fixed cameras are placed at world-axis offsets from the fixture (benchmark
      source peg_tasks.py:283-287), so the camera model is a function of hole-relative world-axis coordinates only.
      The fixture is stationary. h = hole top in W (about 0.6 m from the base, height random) is never observed.
  r   = p_peg_Hf = peg end - hole top, in Hf: what measure_peg_end returns (X) and what every control phase uses.
  b   = q_body = R_tcp^T (p_peg_W - tcp): the physical TCP-to-peg-end lever arm in the TCP body frame (about 42 mm
      along +z_tcp, i.e. below the grip site). Constant for a rigid grasp.
A measurement i is X_i = tcp_i + R_tcp,i b - h (+ noise). Between two poses, with h cancelled:
  r(t) = r(t0) + [tcp(t) - tcp(t0)] + [R_tcp(t) - R_tcp(t0)] b.
insert_f2/1 used b ~ 0 in effect (q = X - tcp, a world-axis mixture of b and -h, rigidly translated): its error under a
wrist rotation after the measurement is (R(t) - R_0) b (about 0.7 mm per degree for |b| ~ 42 mm). insert_f2/2 stored
q = R_0^T (X_0 - tcp_0) = b - R_0^T h and rotated it with the wrist: with one exact rigid-grasp anchor the lever term
cancels and its error is -(R(t) - R_0) R_0^T h, dominated by |h| ~ 0.6 m (about 10 mm per degree; observed in VD0
m10d0_vd0). insert_f2/3 and later estimate b and h jointly (corrected 2026-12-08 after the Codex R17 review: the /2
formula previously printed here kept a lever term that cancels).

VISION (VisionGeometry). The camera model gives the peg end directly in Hf coordinates. The peg end is found by
model-based silhouette registration (analysis by synthesis): a coverage map of the orange peg (linear in pixel coverage:
R - B chroma) is compared, inside a window covering the lowest 15 mm of the peg, with the rendered silhouette of an
8 mm cylinder with a chamfered end; the 3-D end position is fitted jointly in both views by Gauss-Newton, coarse to fine.
Measurements are taken only at rest and while the end is clear of the rim (P0, P1). insert_f2/3: the measurements of the
current grasp segment are fused by linear least squares in (b, h): X_i - tcp_i = R_tcp,i b - h, with a Gaussian prior on
b from the benchmark's grasp geometry (VisionGeometry.B_NOMINAL; derivation in the class). Translation alone does not
observe b (it cancels); only orientation differences between measurements do, and only the components of b
perpendicular to the rotation axes, with standard deviation about sigma_X / angle (0.2 mm / 3 deg ~ 4 mm). Small
rotations therefore leave b at its prior. Once the end is hidden the estimate is propagated by kinematics:
r_hat(t) = tcp(t) + R_tcp(t) b_hat - h_hat, which equals the mean over the segment's measurements i of
X_i + [tcp(t) - tcp_i] + [R_tcp(t) - R_tcp,i] b_hat (h_hat is the anchor mean for the fitted b_hat). Its error is
  r_hat(t) - r(t) = mean_i (R(t) - R_i)(b_hat - b) + mean_i eps_i + (change of b since the anchors),
so for a rigid grasp |r_hat - r| <= max_i |R(t) - R_i| |b_hat - b| + |mean_i eps_i| (about 0.035 mm per degree of
rotation away from the anchors for a 2 mm error in b). The bound runs over ALL anchors of the segment: at the last
anchor's orientation the error is not zero when earlier anchors had other orientations (corrected 2026-12-08 after the
Codex R17 review; the bound printed here before used only the last anchor). An UNKNOWN physical change of b (the peg
moving in the hand while it is hidden) is not observable at all. A new measurement further than SLIP_M from its
prediction is reported as a suspected grasp change and starts a new segment (from the second measurement on).
insert_f2/4-N (2026-12-08): measurements are accepted only AT REST, judged from deployable signals only: the TCP pose of
this observation equals the previous observation's within REST_M / REST_DEG, and at least REST_MIN_S passed between
them (longer than the 0.5 s age limit the observation server enforces on camera frames), so the images were taken
after the arm had stopped. When a measurement is wanted and the arm is not verified at rest, the estimate says so
(rest_pending) and P0/P1 send a pure hold and observe again. Each accepted measurement is corrected by
VISION_OFFSET_M, a constant DEVELOPMENT-CALIBRATED offset (disclosed: oracle-calibrated on the development seeds,
docs/scale001/m10/f2/vision_bias_dev.json). Measured on those frames: the silhouette is about 1.1-1.3 px narrower
than the model and its end edge about 0.8 px retracted in the side view, side edges within 0.1 px; a +-0.5 px
principal-point shift cannot remove the y and z bias together, and the oracle peg axis does not remove it. INFERRED,
not verified: the chroma coverage map under-counts the darker cylinder limbs and end chamfer.
The peg axis is still taken as the grasp axis (-z of the TCP); it is not estimated from the images.

PHASES (plan §12.3; the benchmark's expert insertion procedure with the release step replaced by a held push):
  P0 rest observation, wrench baseline, first geometry estimate
  P1 align: optional axis alignment; lift clear if low; move the peg end to STANDOFF above the hole top; closed-loop
     corrections until |lateral| <= tol
  P2 descend along the hole axis to 5 mm below the rim at 5 N soft limit; entered if the end is >= 1.5 mm below the rim
  P3 peck search: lift 1 mm, move to the next point of a sunflower spiral, descend again
  P4 insert (insert_f2/1, bounded push): one short push row per observation. The motion server moves the reference by
     exactly the commanded delta (20 Hz steps) and discards a step's increment on an axis whose measured force
     exceeds the soft limit; nothing ends a row early. So the push is bounded by construction: a fast preload row that
     never takes the reference deeper than the slow zone, then 2 mm rows at 2 mm/s, then 1 mm rows at 1 mm/s from
     10 mm above the floor, so no 2 mm/s row runs in the final 8 mm (commanded wall-time speeds; a slow arrival is
     what limits the bottoming impact). The soft limit (18 N; through insert_f2/4-N 22 N after a blocked press) bounds the reference lead to
     about soft/k. Seated (bottomed) when the depth estimate reaches bottom_m, or seated_m while blocked at the soft
     limit: forward motion ends there. Blocked rows (no advance at the soft limit) escalated once, then failed (insert_f2/5-N: fail at once).
     insert_f2/4-N pre-press guard (minimal nominal safety, 2026-12-08, after VD0 acq02): while the estimated depth is
     below guard_depth_m (the press fit engages 3 mm inside the rim), the soft limit is guard_soft_n (8 N; historical
     T1 pre-press force <= 5.4 N), which also bounds the reference lead to about (8 + 2) N / k; guard_rows consecutive
     rows without advance at that limit end the push as prepress_jam. No retry, no search, no re-estimate: the
     controller only stops safely.
     insert_f2/5-N depth-independent jam termination (2026-12-08, user turn 14): beyond the guard depth the soft limit
     no longer escalates from 18 N to 22 N. blocked_rows (3) consecutive rows without advance (< 0.2 mm) at the limit
     (axial force >= 16 N) end the push (insertion_stall, or incomplete_seating in the last 10 mm). This caps the
     reference lead at about (18 + 2) N / k = 50 mm (was 60 mm), in practice about 44 mm at the third blocked row. The
     escalation was never used in 35 T1 episodes (dev_v1, test_t1, repeat_t1; largest axial force on a row without
     advance 15.9 N), and VD0 acq02 jammed with 5 such rows at >= 16 N. Normal press-fit insertion is stick-slip (the
     force ramps to 14-16 N with ~0.03 mm per row, then breaks away), so lack of advance alone is not a jam signal.
     insert_f2/5-N unexplained unload: if the axial force falls by unload_drop_n (10 N) or more between two push rows
     (after the first), the push ends as unexpected_unload. A motion-server idle-guard stop (VD0 acq02) discards the
     reference lead without telling the host; the only deployable sign is this drop (35 T1 episodes: largest drop
     between push rows 7.8 N; acq02 at its reset 12.0 N). The controller does not rebuild the lost lead; it stops.
  P6 (insert_f2/4-N) safe stop after any P4 failure: the reference is withdrawn by the MEASURED axial force / k (the
     stored lead that is really there; after a motion-server reference reset the controller's own commanded lead is
     wrong, the measured force is not) and held, then the failure is reported. Nothing else is attempted.
  P5 relief to the minimum hold: the reference is withdrawn by (measured axial force - hold_n)/k with the nominal
     k = 400 N/m (the arm's Cartesian stiffness; dev record: 19.7 N at a 47-49 mm commanded-minus-realized lead), so
     about hold_n is left and the move stays a push for any k below 400 * F / (F - hold_n) (about 550 N/m at 18 N);
     then hold and report completed. The simulator's latched verdict decides success, not this report.
Every step's evidence string records the phase, transitions and their reasons, the estimate and the force."""
import json
import math

import cv2
import numpy as np

VERSION = "insert_f2/5-N"
HOLE_DEPTH = 0.025
PEG_R, PEG_CHAMFER = 0.004, 0.0005
W_FROM_B = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])     # eef_pose base vector -> world (task text)
CAMERAS = {"right_wrist": ((0.0, -0.25, 0.03), 40.0), "head": ((0.35, 0.22, 0.28), 45.0)}  # offset from the hole bottom (m), fovy (deg)
SLIP_M = 0.001
PARAMS = {
    "standoff_m": 0.006, "free_speed_m_s": 0.02, "min_move_s": 0.6, "settle_s": 0.4, "free_soft_n": 10.0,
    "align_tol_m": 0.0003, "align_tol_vision_m": 0.0005, "align_max_corrections": 4,
    "axis_tol_deg": 0.2, "axis_max_deg": 6.0, "axis_max_rotations": 2,
    "descend_to_m": -0.005, "descend_speed_m_s": 0.005, "descend_soft_n": 5.0, "entered_m": 0.0015,
    "search_probes": 16, "search_radius_m": 0.003, "probe_lift_m": 0.001,
    "insert_soft_n": [18.0, 18.0],                                 # insert_f2/5-N: no escalation (was 22 N)
    "push": {"preload_n": 10.0, "preload_speed_m_s": 0.01, "step_m": 0.002, "speed_m_s": 0.002, "final_zone_m": 0.010, "final_step_m": 0.001,
             "final_speed_m_s": 0.001, "min_step_m": 0.0005, "lead_margin_n": 2.0, "blocked_advance_m": 0.0002, "blocked_margin_n": 2.0,
             "blocked_rows": 3, "max_rows": 60, "guard_depth_m": 0.0025, "guard_soft_n": 8.0, "guard_rows": 2,
             "unload_drop_n": 10.0},
    "rest_hold_s": 0.6, "rest_waits_max": 3,
    "hold_n": 5.0, "relief_speed_m_s": 0.01, "relief_max_m": 0.06,
    "lateral_relief_n": 1.0, "lateral_relief_max_m": 0.002, "lateral_relief_max": 7, "stiffness_n_m": 400.0,
    "seated_m": 0.024, "bottom_m": 0.0247, "final_hold_s": 1.0,
    "time_budget_s": 270.0, "p0_retries": 3,
    "vision": {"min_px": 12, "window_m": 0.015, "render_len_m": 0.04, "blur_levels_px": [2.0, 0.7, 0.0], "gn_iters": 6,
               "max_rms": 0.22, "prior_sigma_m": 0.004, "jump_m": 0.015},
}


def _ck(s):
    return "%06x" % (sum((i % 251 + 1) * b for i, b in enumerate(s.encode())) % 16777213)


PCK = _ck(json.dumps(PARAMS, sort_keys=True))


def unit(v):
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def euler_xyz(a, b, c):
    """Extrinsic xyz Euler angles (as eef_pose reports them) -> rotation matrix R = Rz(c) Ry(b) Rx(a)."""
    ca, sa, cb, sb, cc, sc = math.cos(a), math.sin(a), math.cos(b), math.sin(b), math.cos(c), math.sin(c)
    rx = np.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]])
    ry = np.array([[cb, 0, sb], [0, 1, 0], [-sb, 0, cb]])
    rz = np.array([[cc, -sc, 0], [sc, cc, 0], [0, 0, 1]])
    return rz @ ry @ rx


def tcp_pose(obs):
    """TCP position and orientation in world axes (origin at the robot base) from eef_pose (native base frame)."""
    e = np.asarray(obs["eef_pose"], dtype=np.float64).reshape(6)
    return W_FROM_B @ e[:3], W_FROM_B @ euler_xyz(*e[3:])


# ------------------------------------------------------------------ fixed-camera model (disclosed calibration)
def camera(name, hw):
    off, fovy = CAMERAS[name]
    c = np.asarray(off, dtype=np.float64) - np.array([0.0, 0.0, HOLE_DEPTH])     # camera centre relative to the hole top
    f = unit(-c)                                                                   # looks at the hole top, world up = +z
    x = unit(np.cross(f, [0.0, 0.0, 1.0]))
    y = np.cross(x, f)
    return {"c": c, "R": np.c_[x, y, -f], "F": (hw[0] / 2.0) / math.tan(math.radians(fovy) / 2.0), "hw": hw}


def project(P, cam):
    """Points relative to the hole top (n, 3) -> pixel coordinates (n, 2), pixel-corner convention (pixel j spans [j, j+1))."""
    pc = (np.atleast_2d(P) - cam["c"]) @ cam["R"]
    z = -pc[:, 2]
    h, w = cam["hw"]
    return np.c_[w / 2.0 + cam["F"] * pc[:, 0] / z, h / 2.0 - cam["F"] * pc[:, 1] / z]


def ray(uv, cam):
    h, w = cam["hw"]
    return cam["c"], unit(cam["R"] @ np.array([(uv[0] - w / 2.0) / cam["F"], -(uv[1] - h / 2.0) / cam["F"], -1.0]))


def _peg_points(X, axis, length):
    e1 = unit(np.cross(axis, [1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.cross(axis, [0.0, 1.0, 0.0]))
    e2 = np.cross(axis, e1)
    a = np.linspace(0.0, 2 * math.pi, 40, endpoint=False)
    ring = np.cos(a)[:, None] * e1 + np.sin(a)[:, None] * e2
    return np.vstack([X + (PEG_R - PEG_CHAMFER) * ring, X + PEG_CHAMFER * axis + PEG_R * ring, X + length * axis + PEG_R * ring])


def render(X, axis, cam, roi, length):
    """Anti-aliased coverage (0..1) of the peg silhouette inside roi = (x0, y0, w, h)."""
    ss, sh = 4, 4
    x0, y0, w, h = roi
    uv = project(_peg_points(X, axis, length), cam)
    pts = np.round(((uv - [x0, y0]) * ss - 0.5) * (1 << sh)).astype(np.int32)
    hull = cv2.convexHull(pts.reshape(-1, 1, 2))
    can = np.zeros((h * ss, w * ss), np.uint8)
    cv2.fillConvexPoly(can, hull, 255, cv2.LINE_AA, sh)
    return cv2.resize(can, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0


def coverage(img):
    """Measured peg coverage: R - B chroma normalized between the background ring and the peg interior, gated to the
    neighbourhood of orange pixels. Linear in the covered fraction of a pixel for an orange/grey mixture."""
    img = np.asarray(img, dtype=np.uint8)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    hard = cv2.inRange(hsv, (5, 120, 60), (25, 255, 255))
    if int(np.count_nonzero(hard)) < PARAMS["vision"]["min_px"]:
        return None, 0
    k = np.ones((3, 3), np.uint8)
    c = img[..., 0].astype(np.float32) - img[..., 2].astype(np.float32)
    inner = cv2.erode(hard, k) > 0
    c_peg = float(np.median(c[inner])) if inner.sum() >= 6 else float(np.median(c[hard > 0]))
    gate = cv2.dilate(hard, k, iterations=2) > 0
    ring = (cv2.dilate(hard, k, iterations=4) > 0) & ~gate
    c_bg = float(np.median(c[ring])) if ring.any() else 0.0
    if c_peg - c_bg < 20:
        return None, int(np.count_nonzero(hard))
    return np.clip((c - c_bg) / (c_peg - c_bg), 0.0, 1.0) * gate, int(np.count_nonzero(hard))


def _end_pixel(hard_cov, cam, axis):
    """Initial guess: mean of the orange pixels farthest along the projected peg direction (towards its end)."""
    ys, xs = np.nonzero(hard_cov > 0.5)
    if xs.size < 4:
        return None
    d = unit(project(np.zeros(3), cam)[0] - project(0.015 * axis, cam)[0])
    p = np.c_[xs + 0.5, ys + 0.5]
    s = p @ d
    return p[s >= np.percentile(s, 97)].mean(axis=0)


def triangulate(rays):
    """Least-squares point closest to all rays (origin, unit direction)."""
    A, b = np.zeros((3, 3)), np.zeros(3)
    for o, d in rays:
        M = np.eye(3) - np.outer(d, d)
        A += M
        b += M @ o
    return np.linalg.lstsq(A, b, rcond=None)[0]


def measure_peg_end(images, axis, prior=None):
    """Peg end relative to the hole top (m) from both fixed views, or None. Returns (X, sigma_m, info)."""
    V = PARAMS["vision"]
    views = {}
    for name in CAMERAS:
        img = images[name]
        cov, n = coverage(img)
        if cov is not None:
            views[name] = (cov, camera(name, img.shape[:2]), n)
    if not views:
        return None, None, {"views": 0}
    if prior is None:
        rs = []
        for cov, cam, _ in views.values():
            px = _end_pixel(cov, cam, axis)
            if px is not None:
                rs.append(ray(px, cam))
        if not rs:
            return None, None, {"views": len(views)}
        X = triangulate(rs) if len(rs) > 1 else rs[0][0] + rs[0][1] * float(np.linalg.norm(rs[0][0]))
        prior_s = 0.02
    else:
        X, prior_s = np.asarray(prior, dtype=np.float64), V["prior_sigma_m"]
    X0 = X.copy()

    def setup(X, blur):
        out = []
        for cov, cam, _ in views.values():
            h, w = cam["hw"]
            uv = project(_peg_points(X, axis, V["window_m"] + 0.003), cam)
            pad = 4 + int(math.ceil(2 * blur))
            x0, y0 = max(0, int(uv[:, 0].min()) - pad), max(0, int(uv[:, 1].min()) - pad)
            x1, y1 = min(w, int(uv[:, 0].max()) + pad + 1), min(h, int(uv[:, 1].max()) + pad + 1)
            if x1 - x0 < 3 or y1 - y0 < 3:
                continue
            e, t = project(X, cam)[0], project(X + V["window_m"] * axis, cam)[0]
            d = unit(e - t)
            gy, gx = np.mgrid[y0:y1, x0:x1]
            s = (np.c_[gx.ravel() + 0.5, gy.ravel() + 0.5] - e) @ d
            win = (s >= -float(np.linalg.norm(e - t))).reshape(y1 - y0, x1 - x0)
            meas = cov[y0:y1, x0:x1].astype(np.float32)
            if blur > 0:
                meas = cv2.GaussianBlur(meas, (0, 0), blur)
            out.append((cam, (x0, y0, x1 - x0, y1 - y0), win, meas))
        return out

    def resid(X, views_s, blur):
        r = []
        for cam, roi, win, meas in views_s:
            m = render(X, axis, cam, roi, V["render_len_m"])
            if blur > 0:
                m = cv2.GaussianBlur(m, (0, 0), blur)
            r.append((m - meas)[win])
        return np.concatenate(r) if r else np.zeros(0)

    sig_pix, rms, n_px, J, r0 = 0.1, None, 0, None, None
    for blur in V["blur_levels_px"]:
        for _ in range(V["gn_iters"]):
            vs = setup(X, blur)
            if not vs:
                return None, None, {"views": len(views), "why": "outside image"}
            r0 = resid(X, vs, blur)
            J = np.stack([(resid(X + 1e-4 * np.eye(3)[i], vs, blur) - r0) / 1e-4 for i in range(3)], axis=1)
            Jp, rp = np.eye(3) * sig_pix / prior_s, sig_pix * (X - X0) / prior_s
            A = J.T @ J + Jp.T @ Jp
            g = J.T @ r0 + Jp.T @ rp
            dx = -np.linalg.solve(A + 1e-9 * np.trace(A) * np.eye(3), g)
            X = X + np.clip(dx, -0.003, 0.003)
            if float(np.linalg.norm(dx)) < 1e-5:
                break
    n_px = int(r0.size)
    rms = float(np.sqrt(np.mean(resid(X, setup(X, 0.0), 0.0) ** 2))) if n_px else None
    info = {"views": len(views), "px": n_px, "rms": None if rms is None else round(rms, 3), "pegpx": [v[2] for v in views.values()]}
    if rms is None or rms > V["max_rms"] or float(np.linalg.norm(X - X0)) > V["jump_m"] or n_px < 20:
        return None, None, {**info, "why": "fit rejected"}
    try:
        cov_x = (np.sum(r0 ** 2) / max(1, n_px - 3)) * np.linalg.inv(J.T @ J)
        sigma = float(math.sqrt(max(0.0, float(np.linalg.eigvalsh(cov_x).max()))))
    except np.linalg.LinAlgError:
        sigma = 0.01
    return X, sigma, info


class VisionGeometry:
    """Sensor-derived geometry: deployable. Hole axis: vertical (the block stands on the table; task text). Peg axis:
    the grasp axis from eef_pose (rigid grasp assumed). Frames: module docstring, FRAMES.

    Lever-arm prior (insert_f2/3), from the benchmark's documented grasp, not from any episode: the peg base (= the peg
    end that enters the hole) is placed (50 - 17.608) mm beyond the finger ends along the grasp axis, plus U(+-3 mm)
    across the jaw and along the axis (peg_tasks.py:47,66-77,309-316; simulator_capabilities.md); the finger ends lie
    9.249 mm beyond the grip site (robosuite panda_gripper.xml: finger body z 52.4 mm, finger mesh top 53.849 mm, grip
    site 97 mm). So b = (0, 0, 41.641 mm) in the TCP frame; sigma 2 mm per axis (the +-3 mm uniform bound, widened for
    the settling and tilt of the grasp when the fingers close, which the source does not bound)."""
    src = "V"
    B_NOMINAL = np.array([0.0, 0.0, 0.009249 + 0.050 - 0.017608])
    B_SIGMA_M = 0.002
    X_SIGMA_M = 0.0002                                                 # nominal vision measurement noise (weights only)
    WINDOW = 8                                                         # measurements kept per grasp segment
    # insert_f2/4-N. Rest gate (deployable signals only: eef_pose and elapsed_s of consecutive observations).
    REST_M, REST_DEG, REST_MIN_S = 0.00005, 0.05, 0.6
    # Development-calibrated measurement offset (ORACLE-CALIBRATED on the development seeds 60000-60009, observation 0 of
    # m10d0_dev_v0 / m10d0_dev_v1, 11 frames; mean of measure_peg_end - r_true, docs/scale001/m10/f2/vision_bias_dev.json
    # T0_baseline). Valid near the hole at the P0/P1 standoffs where it was measured; never fitted on test or VD0 frames.
    VISION_OFFSET_M = np.array([0.000093, 0.000485, 0.000705])

    def __init__(self):
        self.meas, self.b_hat, self.h_hat, self.cov, self.slips, self.n_meas, self.prev = [], None, None, None, 0, 0, None

    def _at_rest(self, tcp, R_tcp, elapsed):
        """The arm did not move between the previous observation and this one, and enough time passed for every camera
        frame of this observation to postdate the previous one. Updates the remembered pose."""
        p, self.prev = self.prev, (np.array(tcp, dtype=np.float64), np.array(R_tcp, dtype=np.float64), float(elapsed))
        if p is None:
            return False
        ang = math.degrees(math.acos(max(-1.0, min(1.0, (float(np.trace(p[1].T @ R_tcp)) - 1.0) / 2.0))))
        return float(np.linalg.norm(tcp - p[0])) <= self.REST_M and ang <= self.REST_DEG and elapsed - p[2] >= self.REST_MIN_S

    def _fit(self):
        """Least squares in (b, h) over the segment: X_i - tcp_i = R_i b - h, prior b ~ N(B_NOMINAL, B_SIGMA_M^2 I)."""
        w = (self.X_SIGMA_M / self.B_SIGMA_M) ** 2
        A, y = np.zeros((6, 6)), np.zeros(6)
        A[:3, :3] += w * np.eye(3)
        y[:3] += w * self.B_NOMINAL
        for X, t, R in self.meas:
            M = np.c_[R, -np.eye(3)]
            A += M.T @ M
            y += M.T @ (X - t)
        Ai = np.linalg.inv(A)
        s = Ai @ y
        self.b_hat, self.h_hat, self.cov = s[:3], s[3:], self.X_SIGMA_M ** 2 * Ai

    def predict(self, tcp, R_tcp):
        """r_hat = tcp + R b_hat - h_hat (Hf), and its standard deviation from the fit (largest axis)."""
        M = np.c_[R_tcp, -np.eye(3)]
        return tcp + R_tcp @ self.b_hat - self.h_hat, math.sqrt(max(0.0, float(np.linalg.eigvalsh(M @ self.cov @ M.T).max())))

    def estimate(self, obs, tcp, R_tcp, measure):
        peg_axis = unit(-R_tcp[:, 2])
        base = {"hole_axis": np.array([0.0, 0.0, 1.0]), "peg_axis": peg_axis}
        pred = None if self.b_hat is None else self.predict(tcp, R_tcp)[0]
        info = {}
        rest = self._at_rest(tcp, R_tcp, float(obs.get("elapsed_s", 0.0)))
        pending = bool(measure and not rest)                           # a measurement is wanted but the arm is not verified at rest
        if measure and rest:
            X, _, info = measure_peg_end(obs["images"], peg_axis, prior=None if pred is None else pred + self.VISION_OFFSET_M)
            if X is not None:
                X = X - self.VISION_OFFSET_M
                if pred is not None and float(np.linalg.norm(X - pred)) > SLIP_M:
                    self.slips += 1                                    # the peg end is not where the grasp predicts: grasp change suspected
                    self.meas = []
                self.meas = (self.meas + [(np.asarray(X, dtype=np.float64), tcp, R_tcp)])[-self.WINDOW:]
                self._fit()
                self.n_meas += 1
                r, s = self.predict(tcp, R_tcp)
                return {**base, "valid": True, "r": r, "sigma": s, "src": "vis", "n": len(self.meas), "slips": self.slips, "info": info}
        if pred is None:
            return {**base, "valid": False, "src": "vis", "note": "not_at_rest" if pending else "peg_not_seen", "rest_pending": pending, "info": info}
        return {**base, "valid": True, "r": pred, "sigma": None, "src": "dr", "n": len(self.meas), "slips": self.slips, "rest_pending": pending, "info": info}


def make_geometry():
    return VisionGeometry()


# ------------------------------------------------------------------ controller
def _row(d=(0.0, 0.0, 0.0), dur=0.5, soft=0.0, rot=(0.0, 0.0, 0.0)):
    return [float(d[0]), float(d[1]), float(d[2]), float(rot[0]), float(rot[1]), float(rot[2]), float(round(dur, 3)), float(soft)]


def _move(d, speed, soft):
    n = float(np.linalg.norm(d))
    return _row(d, max(PARAMS["min_move_s"], n / speed), soft)


def _hold(s=None):
    return _row(dur=PARAMS["settle_s"] if s is None else s)


def _mm(v):
    return ",".join("%.2f" % (1e3 * x) for x in v)


class RecoveryCapability:
    def reset(self, instruction, history):
        self.geo = make_geometry()
        self.ph, self.k, self.F0 = "P0", 0, None
        self.n = {"p0": 0, "corr": 0, "rot": 0, "probe": 0, "push": 0, "relief": 0, "stall": 0, "rest": 0, "guard": 0}
        self.sent, self.d_prev, self.F_prev, self.soft, self.cap_sent, self.trans, self.fail_why = None, None, None, PARAMS["insert_soft_n"][0], None, [], None

    def _rest_wait(self):
        """insert_f2/4-N: a measurement is wanted but the arm is not verified at rest: a pure hold, then observe again."""
        self.n["rest"] += 1
        if self.n["rest"] > PARAMS["rest_waits_max"]:
            return "failed", None, "not_at_rest"
        return "continue", [_hold(PARAMS["rest_hold_s"])], "rest_wait"

    # each phase handler returns ("go", next_phase, reason) or (status, actions, reason)
    def _p0(self, g, c):
        if g.get("rest_pending") and not g["valid"]:
            return self._rest_wait()
        if not g["valid"]:
            self.n["p0"] += 1
            if self.n["p0"] <= PARAMS["p0_retries"]:
                return "continue", [_hold(0.3)], "geometry_wait"
            return "failed", None, "geometry_unavailable"
        return "go", "P1", "geometry_ok"

    def _p1(self, g, c):
        if g.get("rest_pending"):
            return self._rest_wait()
        ang = math.degrees(math.acos(max(-1.0, min(1.0, float(g["peg_axis"] @ g["hole_axis"])))))
        if ang > PARAMS["axis_max_deg"]:
            return "failed", None, "axis_implausible"
        if ang > PARAMS["axis_tol_deg"] and self.n["rot"] < PARAMS["axis_max_rotations"]:
            self.n["rot"] += 1
            w = unit(np.cross(g["peg_axis"], g["hole_axis"])) * math.radians(ang)
            return "continue", [_row(dur=max(1.0, math.radians(ang) / 0.05), soft=PARAMS["free_soft_n"], rot=w), _hold()], "axis_align"
        tol = PARAMS["align_tol_m"] if g["src"] == "or" else PARAMS["align_tol_vision_m"]
        h, e = c["h"], c["e"]
        so = PARAMS["standoff_m"]
        if h < so - 0.001 and np.linalg.norm(e) > 0.001:                 # below the standoff with a lateral move to make: lift straight up first
            return "continue", [_move((so - h) * c["a"], PARAMS["free_speed_m_s"], PARAMS["free_soft_n"]), _hold()], "lift_clear"
        if np.linalg.norm(e) <= tol and abs(h - so) <= 0.001:
            return "go", "P2", "aligned"
        if self.n["corr"] >= PARAMS["align_max_corrections"]:
            return "go", "P2", "align_limit"
        self.n["corr"] += 1
        return "continue", [_move(-e + (so - h) * c["a"], PARAMS["free_speed_m_s"], PARAMS["free_soft_n"]), _hold()], "align"

    def _entered(self, c):
        return -c["h"] >= PARAMS["entered_m"]

    def _p2(self, g, c):
        if self.sent == "descend":
            self.sent = None
            return ("go", "P4", "entered") if self._entered(c) else ("go", "P3", "surface_contact")
        self.sent = "descend"
        d = (PARAMS["descend_to_m"] - c["h"]) * c["a"] - c["e"]
        return "continue", [_move(d, PARAMS["descend_speed_m_s"], PARAMS["descend_soft_n"]), _hold()], "descend"

    def _p3(self, g, c):
        if self.sent == "probe":
            self.sent = None
            if self._entered(c):
                return "go", "P4", "entered"
        if self.n["probe"] >= PARAMS["search_probes"]:
            return "failed", None, "search_exhausted"
        self.n["probe"] += 1
        k, N = self.n["probe"], PARAMS["search_probes"]
        R = PARAMS["search_radius_m"]
        a = c["a"]
        u = unit(np.cross(a, [0.0, 1.0, 0.0]) if abs(a[1]) < 0.9 else np.cross(a, [1.0, 0.0, 0.0]))
        v = np.cross(a, u)
        rho, phi = R * math.sqrt(k / N), k * 2.399963
        p = rho * (math.cos(phi) * u + math.sin(phi) * v)
        lift = PARAMS["probe_lift_m"]
        self.sent = "probe"
        return "continue", [_move((lift - c["h"]) * a, PARAMS["descend_speed_m_s"], PARAMS["descend_soft_n"]),
                            _move(p - c["e"], PARAMS["descend_speed_m_s"], PARAMS["descend_soft_n"]),
                            _move((PARAMS["descend_to_m"] - lift) * a, PARAMS["descend_speed_m_s"], PARAMS["descend_soft_n"]), _hold()], "probe%d" % k

    def _p4(self, g, c):
        P, K = PARAMS["push"], PARAMS["stiffness_n_m"]
        depth, Fa = -c["h"], float(c["dF"] @ c["a"])                  # Fa > 0: the environment pushes the tool back out of the hole
        if self.sent == "push":
            self.sent = None
            if self.n["push"] >= 2 and self.F_prev - Fa >= P["unload_drop_n"]:   # insert_f2/5-N: stored lead lost (reference reset?)
                return self._abort("unexpected_unload")
            if self.d_prev < P["guard_depth_m"]:                       # insert_f2/4-N: the last row ran under the pre-press guard
                jam = depth - self.d_prev < P["blocked_advance_m"] and Fa >= P["guard_soft_n"] - P["blocked_margin_n"]
                self.n["guard"] = self.n["guard"] + 1 if jam else 0
                if self.n["guard"] >= P["guard_rows"]:
                    return self._abort("prepress_jam")
            else:
                blocked = depth - self.d_prev < P["blocked_advance_m"] and Fa >= self.soft - P["blocked_margin_n"]     # held at the soft limit, not advancing
                if depth >= PARAMS["bottom_m"] or (depth >= PARAMS["seated_m"] and blocked):
                    return "go", "P5", "seated_estimate"              # bottomed: forward motion ends, no further push row
                if blocked:
                    self.n["stall"] += 1
                    if self.n["stall"] >= P["blocked_rows"]:
                        if self.soft >= PARAMS["insert_soft_n"][1]:
                            return self._abort("incomplete_seating" if depth >= HOLE_DEPTH - P["final_zone_m"] else "insertion_stall")
                        self.soft, self.n["stall"] = PARAMS["insert_soft_n"][1], 0
                else:
                    self.n["stall"] = 0
        if self.n["push"] >= P["max_rows"]:
            return self._abort("insertion_stall")
        cap = P["guard_soft_n"] if depth < P["guard_depth_m"] else self.soft     # insert_f2/4-N: pre-press force cap
        rows = []
        Fl = c["dF"] - Fa * c["a"]
        if np.linalg.norm(Fl) > PARAMS["lateral_relief_n"] and self.n["relief"] < PARAMS["lateral_relief_max"]:
            self.n["relief"] += 1                                     # move the reference towards the side the environment pushes the tool
            rows.append(_move(unit(Fl) * min(float(np.linalg.norm(Fl)) / PARAMS["stiffness_n_m"], PARAMS["lateral_relief_max_m"]), PARAMS["descend_speed_m_s"], 0.0))
        slow_from, lead = HOLE_DEPTH - P["final_zone_m"], max(0.0, Fa) / K
        # fast preload only where even a peg that followed the reference freely could not pass the start of the slow zone
        pre = slow_from - P["step_m"] - depth - lead
        if Fa < P["preload_n"] - 1.0 and pre >= P["min_step_m"] and self.n["push"] == 0:
            step, speed, kind = min((P["preload_n"] - Fa) / K, pre), P["preload_speed_m_s"], "pre"
        elif depth < slow_from:
            step, speed, kind = P["step_m"], P["speed_m_s"], "mid"
        else:
            step, speed, kind = P["final_step_m"], P["final_speed_m_s"], "fin"
        step = max(P["min_step_m"], min(step, (cap + P["lead_margin_n"]) / K - lead))     # bounded reference lead
        soft = 0.0 if self.cap_sent == cap else cap                   # 0 = keep the server's threshold (no extra request)
        self.cap_sent = cap
        self.n["push"] += 1
        self.d_prev, self.F_prev, self.sent = depth, Fa, "push"
        rows.append(_row(-step * c["a"], step / speed, soft))
        return "continue", rows, "push%d:%s%.1fmm@%.0fN,F=%.1f" % (self.n["push"], kind, 1e3 * step, cap, Fa)

    def _abort(self, why):
        """insert_f2/4-N: every P4 failure goes through P6 (stored lead withdrawn, then the failure is reported)."""
        self.fail_why, self.sent = why, None
        return "go", "P6", why

    def _p6(self, g, c):
        if self.sent == "abort":
            return "failed", None, self.fail_why
        self.sent = "abort"
        back = min(max(0.0, float(c["dF"] @ c["a"])) / PARAMS["stiffness_n_m"], PARAMS["relief_max_m"])
        rows = [_move(back * c["a"], PARAMS["relief_speed_m_s"], 0.0)] if back >= PARAMS["push"]["min_step_m"] else []
        return "continue", rows + [_hold()], "abort_relief%.1fmm:%s" % (1e3 * back, self.fail_why)

    def _p5(self, g, c):
        Fa = float(c["dF"] @ c["a"])
        if self.sent == "hold":
            return "completed", None, "seated_estimate:depth=%.1fmm,F=%.1fN" % (-1e3 * c["h"], Fa)
        self.sent = "hold"
        # relief sized from the MEASURED axial force with the nominal k: about hold_n is left, still a push unless the
        # true stiffness exceeds 400 * Fa / (Fa - hold_n)
        back = min((Fa - PARAMS["hold_n"]) / PARAMS["stiffness_n_m"], PARAMS["relief_max_m"])
        rows = [_move(back * c["a"], PARAMS["relief_speed_m_s"], 0.0)] if back >= PARAMS["push"]["min_step_m"] else []
        return "continue", rows + [_hold(PARAMS["final_hold_s"])], ("relief%.1fmm" % (1e3 * back)) if rows else "final_hold"

    def step(self, observation, remaining_budget):
        k = self.k
        self.k += 1
        tcp, Rt = tcp_pose(observation)
        F = np.asarray(observation["wrench"], dtype=np.float64).reshape(6)[:3]
        if self.F0 is None:
            self.F0 = F.copy()
        g = self.geo.estimate(observation, tcp, Rt, self.ph in ("P0", "P1"))
        if g.get("valid") and g.get("src") == "vis":
            self.n["rest"] = 0                                         # rest waits are counted per wanted measurement
        c = {"dF": F - self.F0}
        if g.get("valid"):
            a = unit(g["hole_axis"])
            h = float(g["r"] @ a)
            c.update(a=a, h=h, e=g["r"] - h * a)
        trans, status, acts, why = [], None, None, ""
        if float(observation.get("elapsed_s", 0.0)) > PARAMS["time_budget_s"]:
            status, why = "failed", "time_budget"
        elif not g.get("valid") and self.ph != "P0":
            status, why = "failed", "geometry_lost"
        while status is None:
            out = getattr(self, "_" + self.ph.lower())(g, c)
            if out[0] == "go":
                trans.append("%s>%s:%s" % (self.ph, out[1], out[2]))
                self.ph = out[1]
                if len(trans) > 4:
                    status, why = "failed", "phase_loop"
                continue
            status, acts, why = out
        if status == "continue" and acts is not None and len(acts) > remaining_budget:
            status, acts, why = "failed", None, "command_budget"
        self.trans += trans
        ev = "f2 %s %s k%d ph=%s %s%s src=%s" % (VERSION, PCK, k, self.ph, why, (" tr=" + ";".join(trans)) if trans else "", g.get("src"))
        if g.get("valid"):
            ev += " r=%s s=%s" % (_mm(g["r"]), "-" if g.get("sigma") is None else "%.2f" % (1e3 * g["sigma"]))
        else:
            ev += " note=%s" % g.get("note")
        ev += " dF=%.1f,%.1f,%.1f n=%d,%d,%d,%d" % (c["dF"][0], c["dF"][1], c["dF"][2], self.n["corr"], self.n["probe"], self.n["push"], getattr(self.geo, "slips", 0))
        if g.get("info", {}).get("rms") is not None:
            ev += " fit=%s/%d" % (g["info"]["rms"], g["info"].get("px", 0))
        return {"actions": acts if status == "continue" else None, "status": status, "evidence": ev[:300]}
