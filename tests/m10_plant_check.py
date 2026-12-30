"""CPU plant for the M10 controller tests (run with the policy interpreter by tests/test_scale001_m10_d0.py; prints JSON).

NOT PHYSICS and never evidence about insertion: an invented point-peg plant with the qualitative features the controller
must handle - tracking lag of the impedance arm in free space (a fixed realized fraction per command), a chamfer
capture radius, fixed-camera images rendered by dense surface-point splatting (independent of the controller's own
polygon renderer), and, once the peg is captured by the bore, a 1-D axial model of the push (insert_f2/1 checks):
compliant target tracking (m a = k (ref - x) - c v + F_env, the benchmark's impedance form with an effective k), the
motion server's 20 Hz reference steps that discard an increment while |F| exceeds the soft limit against the motion,
press-fit friction from 3 mm with a static level and a (possibly lower) sliding level (sudden breakaway), a damped
stiff hard stop (the hole floor, or an obstruction), a grasp that slips above slip_n, a simulator slower than wall
time (rtf), command and observation overheads, and observations delayed by obs_delay_s. Engineering checks only."""
import json
import math
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import insert_f2 as F  # noqa: E402
import m10_oracle as O  # noqa: E402

B_FROM_W = np.array(O.W_FROM_B).T


def synth_images(X, hw=(240, 320), seed=0, ss=6):
    rng = np.random.default_rng(seed)
    axis = np.array([0.0, 0.0, 1.0])
    e1, e2 = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
    a = np.linspace(0, 2 * np.pi, 480, endpoint=False)
    pts, shade = [], []
    for z in np.arange(0, 0.032, 0.0001):
        r = F.PEG_R - max(0.0, F.PEG_CHAMFER - z)
        pts.append(X + z * axis + r * (np.cos(a)[:, None] * e1 + np.sin(a)[:, None] * e2))
        shade.append(0.8 + 0.2 * np.cos(a))
    for rr in np.arange(0, F.PEG_R - F.PEG_CHAMFER, 0.00015):
        pts.append(X + rr * (np.cos(a)[:, None] * e1 + np.sin(a)[:, None] * e2))
        shade.append(np.full(a.size, 0.7))
    P, S = np.vstack(pts), np.concatenate(shade)
    vis = P[:, 2] >= 0.0                                               # the part below the rim is hidden by the block
    out = {"left_wrist": np.full((hw[0], hw[1], 3), 90, np.uint8)}
    for name in F.CAMERAS:
        cam = F.camera(name, hw)
        img = np.zeros((hw[0] * ss, hw[1] * ss, 3), np.float32)
        img[:] = (118, 120, 124)
        uv = F.project(P[vis], cam) * ss
        j, i = uv[:, 0].astype(int), uv[:, 1].astype(int)
        ok = (j >= 0) & (j < hw[1] * ss) & (i >= 0) & (i < hw[0] * ss)
        img[i[ok], j[ok]] = S[vis][ok, None] * np.array([0.85, 0.55, 0.2]) * 255
        im = cv2.resize(img, (hw[1], hw[0]), interpolation=cv2.INTER_AREA) + rng.normal(0, 2.0, (hw[0], hw[1], 3))
        out[name] = np.clip(im, 0, 255).astype(np.uint8)
    return out


DT = 0.0005                     # s of simulated time per integration step
HZ = 20.0                       # motion server reference steps per wall second
ENGAGE, SEATED = 0.003, 0.024   # press fit engages 3 mm inside the rim; the success test needs < 1 mm above the 25 mm floor
OVERHEAD = {"soft_s": 0.4, "row_s": 0.15, "obs_s": 0.25}   # wall time between rows / per soft-force request / per observation (dev trace + motion log)


class Plant:
    """World frame, metres. tcp = actual TCP; peg end = tcp + o. Hole top at `hole`, axis +z. Kinematic in free space;
    once captured by the bore, z follows the axial dynamic model (lateral is guided by the bore)."""

    def __init__(self, hole, o, tcp0, lag=0.85, capture=0.001, press_n=15.0, images=False, kinetic_n=None, k=400.0, mass=4.0, damping=72.0,
                 rtf=0.48, obs_delay_s=0.0, slip_n=40.0, stop_k=4e4, stop_c=800.0, stop_m=0.025, pose_jitter_m=0.0, reset_at_n=None):
        self.hole, self.o, self.tcp, self.lag, self.cap, self.images = np.array(hole, float), np.array(o, float), np.array(tcp0, float), lag, capture, images
        self.fs, self.fk = press_n, press_n if kinetic_n is None else kinetic_n
        self.k, self.m, self.c, self.rtf, self.delay, self.slip_n, self.sk, self.sc, self.stop = k, mass, damping, rtf, obs_delay_s, slip_n, stop_k, stop_c, stop_m
        self.soft, self.F, self.depth_max, self.t, self.inbore = 10.0, np.zeros(3), 0.0, 0.0, False
        self.ts, self.v, self.ref, self.stuck, self.latched = 0.0, 0.0, None, False, False
        self.m_ = {"peak_n": 0.0, "above_15_s": 0.0, "above_30_s": 0.0, "contact_speed_mm_s": None, "final8_speed_max_mm_s": 0.0, "ref_beyond_stop_max_mm": 0.0,
                   "lead_max_mm": 0.0, "slip_mm": 0.0, "steps_clipped": 0}
        self.hist, self.series, self._rec = [(0.0, self.tcp.copy(), np.zeros(3), self.o.copy())], [], 0.0
        # fault injections (2026-12-08, insert_f2/5-N engineering checks; both off by default):
        # pose_jitter_m: the reported eef_pose moves by this much between observations (an arm that never comes to rest);
        # reset_at_n: the motion server's idle guard (VD0 acq02): after a row, if the axial force is at least this, the
        # impedance reference is re-anchored to the measured pose (the stored lead is discarded; the host is not told).
        self.jitter, self.reset_at_n, self.resets, self._n_obs = pose_jitter_m, reset_at_n, [], 0

    def peg(self):
        return self.tcp + self.o

    def depth(self):
        return -float(self.peg()[2] - self.hole[2])

    def execute(self, rows):
        for r in rows:
            if r[7]:
                self.soft = r[7]
                self.idle(OVERHEAD["soft_s"])
            d = np.array(r[:3], float)
            if not self.inbore:
                p = self.peg() + d * self.lag
                rel = p - self.hole
                if rel[2] < 0 and math.hypot(rel[0], rel[1]) <= self.cap and self.peg()[2] - self.hole[2] >= -1e-9:
                    self.inbore = True                                    # captured by the chamfer: the bore guides it from here on
                    self.tcp[:2] = self.hole[:2] - self.o[:2]
                    self.ref, self.v, self.stuck = float(self.tcp[2]), 0.0, False
                else:
                    self.F = np.zeros(3)
                    if rel[2] < 0:                                        # on the block surface
                        p[2], self.F[2] = self.hole[2], min(self.soft, 400 * 0.005)
                    self.tcp = p - self.o
                    self.idle(r[6])
            if self.inbore:
                n = max(1, math.ceil(r[6] * HZ - 1e-9))
                for _ in range(n):                                        # the motion server's step: increment discarded while |F| > soft against it
                    inc = d[2] / n
                    if abs(self.F[2]) > self.soft and self.F[2] * inc < 0:
                        self.m_["steps_clipped"] += 1
                    else:
                        self.ref += inc
                    self.idle(1.0 / HZ)
                if self.depth() < -0.002:                                 # clear above the rim again
                    self.inbore, self.ref, self.v = False, None, 0.0
                elif self.reset_at_n is not None and abs(self.F[2]) >= self.reset_at_n and not self.resets:
                    self.resets.append({"t": round(self.t, 2), "F_n": round(float(self.F[2]), 2), "lead_lost_mm": round(1e3 * (self.tcp[2] - self.ref), 2)})
                    self.ref, self.v = float(self.tcp[2]), 0.0
            self.idle(OVERHEAD["row_s"])
        return {"status": "completed", "reason": ""}

    def idle(self, wall_s):
        if self.inbore:
            for _ in range(max(1, int(round(wall_s * self.rtf / DT)))):
                self._tick()
        self.t += wall_s
        self.hist.append((self.t, self.tcp.copy(), self.F.copy(), self.o.copy()))

    def _tick(self):
        depth, v = self.depth(), self.v
        f_imp = self.k * (self.ref - self.tcp[2]) - self.c * v                # on the arm, +z up
        pen = depth - self.stop
        f_stop = max(0.0, self.sk * pen - self.sc * v) if pen > 0 else 0.0     # on the peg, +z up
        f_fr = 0.0
        if depth >= ENGAGE:
            drive = f_imp + f_stop
            if self.stuck or abs(v) < 1e-6:
                if abs(drive) <= self.fs:
                    self.stuck, f_fr = True, -drive
                else:
                    self.stuck, f_fr = False, -math.copysign(self.fk, drive)   # breakaway: the sliding level takes over at once
            else:
                f_fr = -math.copysign(self.fk, v)
        else:
            self.stuck = False
        f_env = f_fr + f_stop
        f_tool = max(-self.slip_n, min(self.slip_n, f_env))                   # the grasp transmits at most slip_n
        if self.stuck and abs(f_env) <= self.slip_n:
            v_new = 0.0
        else:
            v_new = v + (f_imp + f_tool) / self.m * DT
            if depth >= ENGAGE and not self.stuck and v != 0 and v_new * v < 0:
                v_new, self.stuck = 0.0, True
        dz = v_new * DT
        self.tcp[2] += dz
        if abs(f_env) > self.slip_n:                                          # the peg stays, the hand slides along it
            self.o[2] -= dz
            self.m_["slip_mm"] += 1e3 * abs(dz)
        self.v, self.F = v_new, np.array([0.0, 0.0, f_tool])
        self.ts += DT
        d, M = self.depth(), self.m_
        if abs(f_tool) > M["peak_n"]:
            M["peak_n"], M["peak_at"] = abs(f_tool), {"sim_s": round(self.ts, 3), "depth_mm": round(1e3 * d, 2), "speed_mm_s": round(-1e3 * v, 2), "soft_n": self.soft}
        M["above_15_s"] += DT * (abs(f_tool) > 15)
        M["above_30_s"] += DT * (abs(f_tool) > 30)
        ref_depth = -(self.ref + self.o[2] - self.hole[2])
        M["lead_max_mm"] = max(M["lead_max_mm"], 1e3 * (ref_depth - d))
        M["ref_beyond_stop_max_mm"] = max(M["ref_beyond_stop_max_mm"], 1e3 * (ref_depth - self.stop))
        if pen <= 0 and d > self.stop - 0.008:
            M["final8_speed_max_mm_s"] = max(M["final8_speed_max_mm_s"], -1e3 * v_new)
        if pen <= 0 < d - self.stop and M["contact_speed_mm_s"] is None:
            M["contact_speed_mm_s"] = round(-1e3 * v, 2)
        self.depth_max = max(self.depth_max, d)
        if d >= SEATED and not self.latched:
            self.latched, self._ref_at_latch = True, ref_depth
        if self.latched:                                                      # reference still driven forward after seating
            M["ref_after_seat_mm"] = max(M.get("ref_after_seat_mm", 0.0), 1e3 * (ref_depth - self._ref_at_latch))
        if self.ts - self._rec >= 0.034:
            self._rec = self.ts
            self.series.append([round(self.ts, 3), round(1e3 * d, 2), round(1e3 * ref_depth, 2), round(f_tool, 2), round(-1e3 * v_new, 2)])

    def delayed(self):
        """(tcp, F, o) as an observation taken obs_delay_s ago reports them."""
        for t, tcp, F, o in reversed(self.hist):
            if t <= self.t - self.delay + 1e-9:
                return tcp, F, o
        return self.hist[0][1:]

    def observe(self, delivered=None):
        tcp, F, o_ = self.delayed()
        self._n_obs += 1
        if self.jitter:
            tcp = tcp + np.array([self.jitter * (self._n_obs % 2), 0.0, 0.0])
        b = B_FROM_W @ tcp
        o = {"eef_pose": np.r_[b, -math.pi / 2, 0.0, 0.0], "wrench": np.r_[F, 0, 0, 0], "elapsed_s": np.float64(self.t)}
        # eef angles: extrinsic xyz (-pi/2, 0, 0) in the native base (world = Rx(-90) base) -> TCP z axis pointing down in the world
        o["images"] = synth_images(tcp + o_ - self.hole, seed=int(self.t * 10)) if self.images else {k: np.full((240, 320, 3), 90, np.uint8) for k in ("head", "left_wrist", "right_wrist")}
        if delivered is not None:
            o["oracle"] = delivered
        return o


def episode(cap, plant, oracle=None, max_steps=80):
    """oracle: None (nothing delivered) or a dict of offsets {'e_m': [dx, dy]} applied to the delivered hole top."""
    cap.reset("insert", {})
    chunks, decisions = [], []
    for _ in range(max_steps):
        d = None
        if oracle is not None:
            tcp, _, o_ = plant.delayed()
            t = {"peg_end": tcp + o_, "peg_axis": np.array([0, 0, 1.0]), "hole_top": plant.hole, "hole_axis": np.array([0, 0, 1.0])}
            d = O.deliver(t, oracle or None)
        out = cap.step(plant.observe(d), 120 - sum(len(c) for c in chunks))
        decisions.append(out["evidence"])
        plant.idle(OVERHEAD["obs_s"])
        if out["status"] != "continue":
            break
        chunks.append(out["actions"])
        plant.execute(out["actions"])
    return {"status": out["status"], "evidence": decisions, "chunks": chunks, "depth_mm": round(1e3 * plant.depth_max, 2), "success": plant.latched,
            "final_depth_mm": round(1e3 * plant.depth(), 2), "final_force_n": round(float(plant.F[2]), 2), "commands": sum(len(c) for c in chunks), "wall_s": round(plant.t, 1),
            "metrics": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in plant.m_.items()}}


def load_diagnostic(source=None):
    g = {"__name__": "diag"}
    exec(compile((source + O.ORACLE_APPENDIX) if source else O.diagnostic_program(), "diag.py", "exec"), g)
    return g["RecoveryCapability"]


def v0_source():
    """insert_f2/0 as it ran in m10d0_dev_v0 (sha256 b6b95b89...), from the repository history."""
    return subprocess.run(["git", "show", "f9a69f0:insert_f2.py"], capture_output=True, text=True, check=True, cwd=str(ROOT)).stdout


PUSH_START = (np.zeros(3), np.array([0.001, 0.0, -0.035]), np.array([0.003, 0.003, 0.045]))     # hole, in-hand offset, tcp0
PUSH_VARIANTS = {                                                    # name: plant overrides (press friction static/kinetic, stiffness, rtf, delay, grasp)
    "nominal": {}, "static_gt_kinetic": {"press_n": 17.0, "kinetic_n": 12.0}, "static_19_kinetic_12": {"press_n": 19.0, "kinetic_n": 12.0},
    "rtf_0.37": {"rtf": 0.37}, "realtime": {"rtf": 1.0},
    "obs_delay_0.3s": {"obs_delay_s": 0.3}, "compliant_k345": {"k": 345.0}, "weak_grasp_25n": {"slip_n": 25.0}, "no_press_fit": {"press_n": 0.0}}
PUSH_FAILURES = {"stall_30n": {"press_n": 30.0}, "needs_escalation_20n": {"press_n": 20.0}, "obstruction_21mm": {"stop_m": 0.021}}


def push_run(src, **kw):
    hole, o, tcp0 = PUSH_START
    p = Plant(hole, o.copy(), tcp0.copy(), **kw)
    r = episode(load_diagnostic(src)(), p, oracle={})
    return {**{k: r[k] for k in ("status", "success", "depth_mm", "final_depth_mm", "final_force_n", "commands", "wall_s", "metrics", "chunks")},
            "final": r["evidence"][-1][:160], "series_tail": p.series[-40:]}


def main(case):
    rng = np.random.default_rng(7)
    res = []
    if case == "t1":                                                      # oracle, various offsets; D1-style injected hole errors
        for inj in (None, {"e_m": [0.0015, -0.001]}, {"e_m": [0.006, 0.0]}):
            for s in range(3):
                hole = np.r_[rng.uniform(-0.03, 0.03, 2), 0.0]
                o = np.array([rng.uniform(-0.003, 0.003), rng.uniform(-0.003, 0.003), -0.035])
                tcp0 = hole - o + np.r_[rng.uniform(-0.02, 0.02, 2), rng.uniform(0.002, 0.025)]
                r = episode(load_diagnostic()(), Plant(hole, o, tcp0), oracle=inj or {})
                res.append({"inject": inj, **r})
    elif case == "stall":
        hole, o = np.zeros(3), np.array([0.001, 0.0, -0.035])
        res.append(episode(load_diagnostic()(), Plant(hole, o, hole - o + [0.004, 0.003, 0.01], press_n=30.0), oracle={}))
    elif case == "vision":
        for s in range(3):
            hole = np.zeros(3)
            o = np.array([rng.uniform(-0.003, 0.003), rng.uniform(-0.003, 0.003), -0.035])
            tcp0 = hole - o + np.r_[rng.uniform(-0.015, 0.015, 2), rng.uniform(0.004, 0.02)]
            res.append(episode(F.RecoveryCapability(), Plant(hole, o, tcp0, images=True)))
    elif case == "ignore_oracle":                                         # the deployable controller with a WRONG oracle present behaves exactly as without it
        hole, o = np.zeros(3), np.array([0.002, -0.001, -0.035])
        a = episode(F.RecoveryCapability(), Plant(hole, o, hole - o + [0.006, -0.004, 0.012], images=True))
        b = episode(F.RecoveryCapability(), Plant(hole, o, hole - o + [0.006, -0.004, 0.012], images=True), oracle={"e_m": [0.01, 0.01]})
        res.append({"same_decisions": a["evidence"] == b["evidence"], "same_chunks": a["chunks"] == b["chunks"], "status": a["status"]})
    elif case == "push_compare":                                         # insert_f2/0 (as run) vs the current controller, same plants
        v0 = v0_source()
        for name, kw in PUSH_VARIANTS.items():
            for ver, src in (("v0", v0), ("v1", None)):
                res.append({"variant": name, "version": ver, **push_run(src, **kw)})
    elif case == "push_failures":
        for name, kw in PUSH_FAILURES.items():
            res.append({"variant": name, "version": "v1", **push_run(None, **kw)})
    elif case == "t1_equivalence":                                        # insert_f2/1 (qualified, cf28745) vs the current file: the T1 program's behaviour
        v1 = subprocess.run(["git", "show", "cf28745:insert_f2.py"], capture_output=True, text=True, check=True, cwd=str(ROOT)).stdout
        norm = lambda ev: [e.replace(F.VERSION, "VER").replace("insert_f2/1", "VER").replace(" %s " % F.PCK, " PCK ").replace(" a92180 ", " PCK ") for e in ev]  # noqa: E731  (version and PARAMS checksum tokens)
        runs = []
        for s in range(6):                                                # oracle path, varied geometry, with and without a D1-style offset
            hole = np.r_[rng.uniform(-0.03, 0.03, 2), 0.0]
            o = np.array([rng.uniform(-0.003, 0.003), rng.uniform(-0.003, 0.003), -0.035])
            tcp0 = hole - o + np.r_[rng.uniform(-0.02, 0.02, 2), rng.uniform(0.002, 0.025)]
            runs.append((f"t1_{s}", lambda h=hole, o_=o, t=tcp0: Plant(h, o_.copy(), t.copy()), {} if s % 2 == 0 else {"e_m": [0.0015, -0.001]}))
        for name, kw in {**PUSH_VARIANTS, **PUSH_FAILURES}.items():
            runs.append((f"push_{name}", lambda kw=kw: Plant(*[x.copy() for x in PUSH_START], **kw), {}))
        for name, mk, inj in runs:
            a, b = episode(load_diagnostic(v1)(), mk(), oracle=inj), episode(load_diagnostic()(), mk(), oracle=inj)
            res.append({"case": name, "same_chunks": a["chunks"] == b["chunks"], "same_decisions": norm(a["evidence"]) == norm(b["evidence"]),
                        "same_outcome": (a["status"], a["success"], a["depth_mm"]) == (b["status"], b["success"], b["depth_mm"]), "status": b["status"], "commands": b["commands"]})
    elif case == "vision_equivalence_no_rotation":                       # the deployable path on the plant (no wrist rotation in the plant): old vs new estimator
        v1 = subprocess.run(["git", "show", "cf28745:insert_f2.py"], capture_output=True, text=True, check=True, cwd=str(ROOT)).stdout
        g1 = {"__name__": "f2v1"}
        exec(compile(v1, "f2v1.py", "exec"), g1)
        for s in range(3):
            hole = np.zeros(3)
            o = np.array([rng.uniform(-0.003, 0.003), rng.uniform(-0.003, 0.003), -0.035])
            tcp0 = hole - o + np.r_[rng.uniform(-0.015, 0.015, 2), rng.uniform(0.004, 0.02)]
            a = episode(g1["RecoveryCapability"](), Plant(hole, o.copy(), tcp0.copy(), images=True))
            b = episode(F.RecoveryCapability(), Plant(hole, o.copy(), tcp0.copy(), images=True))
            res.append({"case": f"vision_{s}", "same_chunks": a["chunks"] == b["chunks"], "status": [a["status"], b["status"]], "success": [a["success"], b["success"]],
                        "depth_mm": [a["depth_mm"], b["depth_mm"]]})
    elif case == "prepress_jam":                                          # VD0 acq02 in caricature: a rigid wedge 1.2 mm inside the rim and a depth estimate
        v1 = subprocess.run(["git", "show", "cf28745:insert_f2.py"], capture_output=True, text=True, check=True, cwd=str(ROOT)).stdout     # 0.5 mm too deep
        deliver = O.deliver

        def too_deep(t, inject=None):
            d = deliver(t, inject)
            return {**d, "hole_top": d["hole_top"] + np.array([0.0, 0.0, 0.0005])}
        O.deliver = too_deep
        try:
            for ver, src in (("v1", v1), ("current", None)):
                hole, o, tcp0 = PUSH_START
                p = Plant(hole, o.copy(), tcp0.copy(), stop_m=0.0012)
                r = episode(load_diagnostic(src)(), p, oracle={})
                res.append({"version": ver, **{k: r[k] for k in ("status", "success", "depth_mm", "final_force_n", "commands")}, "final": r["evidence"][-1][:160],
                            "lead_max_mm": round(p.m_["lead_max_mm"], 2), "peak_n": round(p.m_["peak_n"], 2), "p4_rows": sum(1 for e in r["evidence"] if "ph=P4" in e)})
        finally:
            O.deliver = deliver
    elif case == "engineering_checks":                                  # insert_f2/5-N (user turn 14 C): engineering tests, not physical validation
        v4 = subprocess.run(["git", "show", "0f27330:insert_f2.py"], capture_output=True, text=True, check=True, cwd=str(ROOT)).stdout     # insert_f2/4-N
        relief = lambda ev: [float(e.split("abort_relief")[1].split("mm")[0]) for e in ev if "abort_relief" in e]   # noqa: E731

        def summ(name, ver, r, p):
            ev = r["evidence"]
            return {"case": name, "version": ver, "status": r["status"], "success": r["success"], "final": ev[-1].split(" ")[5] if ev else None,
                    "depth_mm": r["depth_mm"], "final_force_n": r["final_force_n"], "peak_n": round(p.m_["peak_n"], 2), "lead_max_mm": round(p.m_["lead_max_mm"], 2),
                    "above_30_s": round(p.m_["above_30_s"], 3), "commands": r["commands"], "relief_mm": relief(ev), "resets": p.resets,
                    "rest_waits": sum(1 for e in ev if " rest_wait " in e), "vision_rows": sum(1 for e in ev if "src=vis" in e and " r=" in e),
                    "rows_after_reset": None if not p.resets else sum(1 for e in ev if "ph=P4 push" in e) }
        for s_ in range(3):                                               # nominal, deployable path (vision, no oracle), clocked plant
            hole = np.zeros(3)
            o = np.array([rng.uniform(-0.003, 0.003), rng.uniform(-0.003, 0.003), -0.035])
            tcp0 = hole - o + np.r_[rng.uniform(-0.015, 0.015, 2), rng.uniform(0.004, 0.02)]
            p = Plant(hole, o.copy(), tcp0.copy(), images=True)
            res.append(summ(f"vision_nominal_{s_}", "current", episode(F.RecoveryCapability(), p), p))
        hole, o = np.zeros(3), np.array([0.001, -0.001, -0.035])
        p = Plant(hole, o.copy(), hole - o + [0.004, -0.003, 0.012], images=True, pose_jitter_m=0.0001)
        res.append(summ("vision_moving_arm", "current", episode(F.RecoveryCapability(), p), p))
        for name, kw in {"deeper_jam_10mm": {"stop_m": 0.010}, "press_stall_30n": {"press_n": 30.0},
                         "reset_in_deeper_jam": {"stop_m": 0.010, "reset_at_n": 12.0}, "reset_while_pressing": {"reset_at_n": 14.0}}.items():
            for ver, mk in (("v4", load_diagnostic(v4)), ("current", load_diagnostic())):         # oracle path (T1 program): controlled geometry
                p = Plant(*[x.copy() for x in PUSH_START], **kw)
                res.append(summ(name, ver, episode(mk(), p, oracle={}), p))
        deliver = O.deliver                                               # pre-press jam (acq02 caricature), as in the prepress_jam case
        O.deliver = lambda t, inject=None: {**deliver(t, inject), "hole_top": deliver(t, inject)["hole_top"] + np.array([0.0, 0.0, 0.0005])}
        try:
            p = Plant(*[x.copy() for x in PUSH_START], stop_m=0.0012)
            res.append(summ("prepress_jam", "current", episode(load_diagnostic()(), p, oracle={}), p))
        finally:
            O.deliver = deliver
        for name, kw in PUSH_VARIANTS.items():                           # nominal oracle-path variants still insert
            p = Plant(*[x.copy() for x in PUSH_START], **kw)
            res.append(summ("push_" + name, "current", episode(load_diagnostic()(), p, oracle={}), p))
    elif case == "diag_without_oracle":
        hole, o = np.zeros(3), np.array([0.0, 0.0, -0.035])
        res.append(episode(load_diagnostic()(), Plant(hole, o, hole - o + [0.0, 0.0, 0.01], images=True), oracle=None))
    print(json.dumps(res, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)))


if __name__ == "__main__":
    main(sys.argv[1])
