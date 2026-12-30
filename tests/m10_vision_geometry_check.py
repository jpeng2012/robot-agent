"""CPU check of the VisionGeometry propagation in realistic frames (run with the policy interpreter by
tests/test_scale001_m10_d0.py; prints JSON). Engineering check only: the camera measurement is replaced by a stand-in
that returns the true hole-relative peg end (optionally with Gaussian noise), so only the estimator's frame bookkeeping
is tested. Every scenario runs insert_f2/1 (cf28745, qualified under oracle feedback), insert_f2/2 (0a20443, ran in VD0
m10d0_vd0), insert_f2/3 (d730609), insert_f2/4-N (0f27330) and the current file (insert_f2/5-N) on identical inputs. From /4-N the stand-in returns
the true end plus the class's development-calibrated VISION_OFFSET_M (the bias it removes), and every measuring step is
preceded by a non-measuring observation at the same pose 1 s earlier (the P0/P1 rest hold), so its rest gate is met;
"rest_gate" checks the gate itself (moving, too-quick, rotated, at rest, peg not seen) and the controller's bounded waits.

Frames as in the benchmark (insert_f2.py FRAMES): the estimator receives the TCP in the ROBOT frame W, tcp_W = tcp_Hf + h,
where h = hole top in W (0.3-1.0 m from the base, several directions and heights), and the measurement X = peg end -
hole top (hole-relative, world axes). The peg end is tcp + R b with b the physical lever arm in the TCP frame (realistic:
the range seen in 36 historical oracle episodes, x/y -2.7..2.9 mm, z 38.8..45.4 mm). Hand facing down with a yaw.
A wrist rotation is a rotation of R about the TCP.

History: until 2026-12-08 (VD0) this check placed the robot base at the hole (h = 0), which hid the insert_f2/2 defect."""
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
COMMITS = {"v1": "cf28745", "v2": "0a20443", "v3": "d730609", "v4": "0f27330"}


def load(source, name):
    g = {"__name__": name}
    exec(compile(source, name + ".py", "exec"), g)
    return g


def versions():
    out = {k: load(subprocess.run(["git", "show", f"{c}:insert_f2.py"], capture_output=True, text=True, check=True, cwd=str(ROOT)).stdout, k)
           for k, c in COMMITS.items()}
    out["v5"] = load((ROOT / "insert_f2.py").read_text(), "v5")
    return out


def rot(axis, deg):
    k = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    a = math.radians(deg)
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


R_DOWN = np.diag([1.0, -1.0, -1.0])                                       # tool z = world -z
B_REAL = {"nominal": (0.0, 0.0, 0.041641), "low_left": (-0.0027, 0.0026, 0.0388), "high_right": (0.0029, -0.0026, 0.0454), "tilted_acq01": (-0.00227, 0.00027, 0.04544)}
H_SET = {"h0p30": (0.30, 0.0, 0.02), "h0p62_vd0": (0.6044, -0.0484, 0.0503), "h0p60_side": (0.45, 0.40, 0.0), "h0p65_high": (0.62, 0.01, 0.17),
         "h1p00": (0.95, -0.25, 0.15), "h1p00_left": (0.30, 0.94, 0.12)}


def run(g, steps, h, noise=0.0, seed=0):
    """steps: (tcp_Hf, R, b, measure). Returns the estimate error (mm, norm) after every step, the sources, the slip count,
    the estimates in Hf (for invariance) and, for insert_f2/3, the lever-arm error and the bound at the last step:
    r_hat - r = mean_i (R(t) - R_i)(b_hat - b) over the segment's measurements i, so |error| <= max_i |R(t) - R_i| |b_hat - b|."""
    rng = np.random.default_rng(seed)
    truth = {}

    off = np.asarray(getattr(g["VisionGeometry"], "VISION_OFFSET_M", np.zeros(3)), float)
    rest = hasattr(g["VisionGeometry"], "REST_M")                       # insert_f2/4-N

    def fake_measure(images, axis, prior=None):
        return truth["X"] + off + (rng.normal(0.0, noise, 3) if noise else 0.0), 0.0002, {"views": 2}
    g["measure_peg_end"] = fake_measure
    geo = g["VisionGeometry"]()
    errs, srcs, est, seg = [], [], [], []
    t = 0.0
    for tcp, R, b, measure in steps:
        tcp, R, b = np.asarray(tcp, float), np.asarray(R, float), np.asarray(b, float)
        truth["X"] = tcp + R @ b
        if rest and measure:                                            # the rest hold before a measurement
            t += 1.0
            geo.estimate({"images": {}, "elapsed_s": t}, tcp + np.asarray(h, float), R, False)
        t += 1.0
        e = geo.estimate({"images": {}, "elapsed_s": t}, tcp + np.asarray(h, float), R, measure)
        errs.append(round(1e3 * float(np.linalg.norm(e["r"] - truth["X"])), 5) if e.get("valid") else None)
        srcs.append(e.get("src"))
        est.append(e["r"].tolist() if e.get("valid") else None)
        if e.get("src") == "vis":
            seg = (seg if len(seg) and geo.slips == seg[-1][1] else []) + [(R, geo.slips)]
            seg = seg[-8:]
    out = {"err_mm": errs, "src": srcs, "slips": geo.slips, "r": est}
    if getattr(geo, "b_hat", None) is not None:                         # insert_f2/3 and later
        out["b_err_mm"] = round(1e3 * float(np.linalg.norm(geo.b_hat - b)), 4)
        out["bound_mm"] = round(1e3 * max(float(np.linalg.norm(R - Ri, 2)) for Ri, _ in seg) * float(np.linalg.norm(geo.b_hat - b)), 5)
    return out


def start(b, yaw=20.0):
    """Initial pose: peg end 6, -4, 12 mm from the hole top (Hf), hand down with a yaw."""
    R0 = rot([0, 0, 1], yaw) @ R_DOWN
    return R0, np.array([0.006, -0.004, 0.012]) - R0 @ np.asarray(b, float)


def scenarios():
    """Named deterministic scenarios (noise-free)."""
    out = {}
    ax_h, ax_m = [1.0, 0.3, 0.0], [0.4, 1.0, 0.25]                       # horizontal (P1 axis alignment) and mixed (contact) rotation axes
    for bn, b in B_REAL.items():
        R0, t0 = start(b)
        over = t0 + np.array([-0.006, 0.004, -0.006])                      # aligned over the hole at the standoff
        down = over + np.array([0.0, 0.0, -0.030])                         # descended: the end is hidden, dead reckoning
        out[f"{bn}/translation_only"] = [(t0, R0, b, True)] * 2 + [(over, R0, b, True)] + [(over, R0, b, False), (down, R0, b, False)]
        out[f"{bn}/transition_continuity"] = [(t0, R0, b, True), (over, R0, b, True), (over, R0, b, False)]          # vision -> dead reckoning at the same pose
        for deg in (0.1, 0.5, 1.0, 3.0, 6.0):
            Rc = rot(ax_m, deg) @ R0
            out[f"{bn}/rotation_after_last_measurement_{deg}deg"] = [(t0, R0, b, True), (over, R0, b, True), (over, Rc, b, False)]
            Rp = rot(ax_h, deg) @ R0
            out[f"{bn}/rotation_between_measurements_{deg}deg"] = [(t0, R0, b, True)] * 2 + [(t0, Rp, b, True)] + [(over, Rp, b, True), (down, Rp, b, False)]
            out[f"{bn}/translation_and_rotation_{deg}deg"] = [(t0, R0, b, True), (over, R0, b, True), (down + [0.001, -0.0005, 0.0], Rc, b, False)]
        Rp = rot(ax_h, 4.0) @ R0
        out[f"{bn}/p1_rotation_4deg_then_contact_0p8deg"] = [(t0, R0, b, True), (t0, Rp, b, True), (over, Rp, b, True), (down, rot(ax_m, 0.8) @ Rp, b, False)]
    b = np.array(B_REAL["nominal"])
    R0, t0 = start(b)
    over = t0 + np.array([-0.006, 0.004, -0.006])
    slip = b + np.array([0.0, 0.0, -0.0015])                               # the peg pushed 1.5 mm up into the hand
    out["peg_moves_in_hand/slip_1p5mm_between_measurements"] = [(t0, R0, b, True)] * 2 + [(over, R0, slip, True)] * 2 + [(over + [0, 0, -0.03], R0, slip, False)]
    out["peg_moves_in_hand/slip_0p5mm_below_gate"] = [(t0, R0, b, True)] * 2 + [(over, R0, b + [0.0005, 0.0, 0.0], True)] * 2 + [(over + [0, 0, -0.03], R0, b + [0.0005, 0, 0], False)]
    out["peg_moves_in_hand/slip_1p5mm_while_hidden"] = [(t0, R0, b, True)] * 2 + [(over, R0, b, True), (over + [0, 0, -0.03], R0, slip, False)]
    tilt = rot([1.0, 0.0, 0.0], 3.0) @ b                                   # the peg pivots 3 deg in the jaw while hidden (b changes by ~2.2 mm)
    out["peg_moves_in_hand/pivot_3deg_while_hidden"] = [(t0, R0, b, True)] * 2 + [(over, R0, b, True), (over + [0, 0, -0.03], R0, tilt, False)]
    return out


def sweep(gs, n=200, seed=7):
    """Random cases: |h| 0.3-1.0 m in any horizontal direction, height -0.05..0.3 m; lever arm in the realistic range;
    yaw +-45 deg; 1-3 measurements, a P1-style rotation 0-6 deg about a horizontal axis, 1-2 measurements, one over the
    hole, a descent and a contact rotation 0.1-1 deg (random axis) with a small move while hidden; 0.1 mm measurement
    noise. Error at the end (mm)."""
    rng = np.random.default_rng(seed)
    errs = {k: [] for k in gs}
    for i in range(n):
        az, mag = rng.uniform(0, 2 * math.pi), rng.uniform(0.3, 1.0)
        h = np.array([mag * math.cos(az), mag * math.sin(az), rng.uniform(-0.05, 0.3)])
        b = np.array([rng.uniform(-0.003, 0.003), rng.uniform(-0.003, 0.003), rng.uniform(0.0385, 0.0455)])
        R0 = rot([0, 0, 1], rng.uniform(-45, 45)) @ R_DOWN
        t0 = np.r_[rng.uniform(-0.015, 0.015, 2), rng.uniform(0.004, 0.02)] - R0 @ b
        R1 = rot(np.r_[rng.normal(size=2), 0.0], rng.uniform(0.0, 6.0)) @ R0
        over = t0 + np.r_[rng.uniform(-0.015, 0.015, 2), -0.004]
        Rc = rot(rng.normal(size=3), rng.uniform(0.1, 1.0)) @ R1
        steps = [(t0, R0, b, True)] * int(rng.integers(1, 4)) + [(t0, R1, b, True)] * int(rng.integers(1, 3)) + [(over, R1, b, True)] + \
                [(over + [0, 0, -0.03], R1, b, False), (over + [0.0005, -0.0003, -0.032], Rc, b, False)]
        for k, g in gs.items():
            errs[k].append(run(g, steps, h, noise=0.0001, seed=i)["err_mm"][-1])
    return {k: {"n": n, "median_mm": round(float(np.median(a)), 3), "p90_mm": round(float(np.percentile(a, 90)), 3), "max_mm": round(float(np.max(a)), 3)}
            for k, a in ((k, np.array(v)) for k, v in errs.items())}


def rest_gate(g):
    """insert_f2/4-N only: the estimator measures only when the pose is unchanged (0.05 mm, 0.05 deg) between consecutive
    observations at least 0.6 s apart; the offset is removed; the controller waits (pure holds) at most rest_waits_max
    times, then fails not_at_rest."""
    seen = {"X": None, "prior": []}

    def fake_measure(images, axis, prior=None):
        seen["prior"].append(None if prior is None else np.asarray(prior, float).tolist())
        return (None, None, {"views": 0}) if seen["X"] is None else (seen["X"] + g["VisionGeometry"].VISION_OFFSET_M, 0.0002, {"views": 2})
    g["measure_peg_end"] = fake_measure
    R0 = rot([0, 0, 1], 20.0) @ R_DOWN
    b = np.array(B_REAL["low_left"])
    t0 = np.array([0.3, 0.1, 0.2])
    X = lambda tcp, R: tcp + R @ b                                       # noqa: E731

    def pair(dt, dx=(0.0, 0.0, 0.0), deg=0.0, visible=True):
        geo = g["VisionGeometry"]()
        geo.estimate({"images": {}, "elapsed_s": 10.0}, t0, R0, False)
        t1, R1 = t0 + np.asarray(dx, float), rot([1.0, 0.3, 0.0], deg) @ R0
        seen["X"] = X(t1, R1) if visible else None
        e = geo.estimate({"images": {}, "elapsed_s": 10.0 + dt}, t1, R1, True)
        return {"valid": bool(e.get("valid")), "src": e.get("src"), "note": e.get("note"), "rest_pending": e.get("rest_pending"),
                "err_mm": None if not e.get("valid") else round(1e3 * float(np.linalg.norm(e["r"] - X(t1, R1))), 6)}
    out = {"at_rest": pair(1.0), "moved_0p1mm": pair(1.0, dx=(0.0001, 0.0, 0.0)), "moved_0p04mm": pair(1.0, dx=(0.00004, 0.0, 0.0)),
           "too_quick_0p3s": pair(0.3), "rotated_0p1deg": pair(1.0, deg=0.1), "at_rest_peg_not_seen": pair(1.0, visible=False),
           "first_observation": None}
    geo = g["VisionGeometry"]()
    e = geo.estimate({"images": {}, "elapsed_s": 10.0}, t0, R0, True)
    out["first_observation"] = {"valid": bool(e.get("valid")), "note": e.get("note"), "rest_pending": e.get("rest_pending")}
    # the prior passed to the measurement is the prediction plus the offset (the measurement's own frame)
    seen["prior"] = []
    geo = g["VisionGeometry"]()
    seen["X"] = X(t0, R0)
    for k in range(3):
        geo.estimate({"images": {}, "elapsed_s": 10.0 + k}, t0, R0, k > 0)
    pred = geo.predict(t0, R0)[0]
    out["prior_is_prediction_plus_offset"] = bool(seen["prior"][0] is None and np.allclose(seen["prior"][1], pred + g["VisionGeometry"].VISION_OFFSET_M, atol=1e-12))
    # controller: an arm that never comes to rest (elapsed never advances) -> rest waits, then not_at_rest
    cap = g["RecoveryCapability"]()
    cap.reset("insert", {})
    seq = []
    for k in range(6):
        o = cap.step({"eef_pose": np.r_[0.3, -0.2, 0.1, math.pi, 0.0, 0.0], "wrench": np.zeros(6), "elapsed_s": 5.0, "images": {}}, 120)
        seq.append((o["status"], o["evidence"].split(" ")[5],                # the reason field of the evidence string
                    [list(map(float, a)) for a in (o.get("actions") or [])]))
        if o["status"] != "continue":
            break
    out["controller_never_at_rest"] = {"statuses": [x[0] for x in seq], "why": [x[1] for x in seq],
                                       "waits_are_pure_holds": all(all(v == 0.0 for v in a[:6]) and a[7] == 0.0 for x in seq[:-1] for a in x[2]),
                                       "hold_s": sorted({a[6] for x in seq[:-1] for a in x[2]})}
    return out


def slip_window(g):
    """Codex R17 (nonblocking): the slip gate and the measurement window around it, current file. A rejected measurement
    (the fitter returns nothing) leaves the window unchanged and dead-reckons; a measurement more than SLIP_M from the
    prediction restarts the segment (one slip); the window keeps the last WINDOW measurements."""
    seen = {"X": None}
    g["measure_peg_end"] = lambda images, axis, prior=None: (None, None, {"why": "fit rejected"}) if seen["X"] is None else \
        (seen["X"] + getattr(g["VisionGeometry"], "VISION_OFFSET_M", np.zeros(3)), 0.0002, {"views": 2})
    geo, t = g["VisionGeometry"](), [0.0]
    b = np.array(B_REAL["tilted_acq01"])
    t0 = np.array([0.4, -0.1, 0.15])

    def look(R, b_now, visible=True, tcp=t0):
        seen["X"] = (tcp + R @ b_now) if visible else None
        for measure in (False, True):                                    # the rest hold, then the measurement
            t[0] += 1.0
            e = geo.estimate({"images": {}, "elapsed_s": t[0]}, tcp, R, measure)
        return e, round(1e3 * float(np.linalg.norm(e["r"] - (tcp + R @ b_now))), 6) if e.get("valid") else None
    R = [rot([1.0, 0.2, 0.0], 0.5 * k) @ rot([0, 0, 1], 15.0) @ R_DOWN for k in range(12)]
    errs = [look(Ri, b)[1] for Ri in R]
    out = {"window_rollover": {"measurements": 12, "kept": len(geo.meas), "window": geo.WINDOW, "err_mm_max": max(errs), "slips": geo.slips}}
    n0 = len(geo.meas)
    e, err = look(R[-1], b, visible=False)
    out["rejected_measurement"] = {"src": e.get("src"), "kept": len(geo.meas), "kept_before": n0, "err_mm": err, "slips": geo.slips}
    e, err = look(R[-1], b + np.array([0.0, 0.0, -0.0015]))
    out["slip_1p5mm"] = {"src": e.get("src"), "kept": len(geo.meas), "slips": geo.slips, "err_mm": err}
    e, err = look(R[-1], b + np.array([0.0, 0.0, -0.0015 - 0.0006]))
    out["below_gate_0p6mm"] = {"kept": len(geo.meas), "slips": geo.slips}
    return out


def main():
    gs = versions()
    res = {"versions": {k: g["VERSION"] for k, g in gs.items()}, "h_set_m": H_SET, "b_set_m": B_REAL, "scenarios": {}, "invariance_mm": {}}
    for name, steps in scenarios().items():
        per = {k: {hn: run(g, steps, h) for hn, h in H_SET.items()} for k, g in gs.items()}
        res["scenarios"][name] = {k: {"err_mm_max": max(max(x for x in r["err_mm"] if x is not None) for r in per[k].values()),
                                      "err_mm_last": max(r["err_mm"][-1] for r in per[k].values()),
                                      "slips": sorted({r["slips"] for r in per[k].values()}), "src": per[k]["h0p30"]["src"],
                                      **({"b_err_mm": per[k]["h0p30"]["b_err_mm"], "bound_mm": max(r["bound_mm"] for r in per[k].values())} if "b_err_mm" in per[k]["h0p30"] else {})}
                                  for k in gs}                             # maxima over every robot-to-hole offset in H_SET
        res["invariance_mm"][name] = {k: round(1e3 * max(float(np.max(np.abs(np.array(r["r"], float) - np.array(per[k]["h0p30"]["r"], float)))) for r in per[k].values()), 9)
                                      for k in gs}                         # largest change of any estimate when only the robot-to-hole offset changes
    res["sweep"] = sweep(gs)
    res["rest_gate"] = rest_gate(gs["v5"])
    res["slip_window"] = slip_window(gs["v5"])
    print(json.dumps(res))


if __name__ == "__main__":
    sys.exit(main())
