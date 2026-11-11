#!/usr/bin/env python3
"""F041 Phase 5 offline checks for the v3 joint-limit monitor (evaluation-only, uncommitted; no simulator, no motion).

  python f041_v3_offline.py <out.json>      (robocasa env python, -I)
"""
import ast
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("v3", ROOT / "f041_drawer_worker_v3.py")
V3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(V3)
REGISTERED = {"WARN_MARGIN": 0.05, "AT_LIMIT": 0.005, "TE_ABORT": {"free": 0.030, "near": 0.010, "hold": 0.010}, "SUSTAIN": 10}


def run(seq):
    """seq: list of (margins[7], te, phase). Returns (monitor, first abort step or None)."""
    m = V3.JointLimitMonitor(V3.W.ARM_JOINTS)
    for k, (mg, te, ph) in enumerate(seq):
        if m.update(mg, te, ph) is not None:
            return m, k
    return m, None


def margins(j2=0.6, others=0.6):
    a = np.full(7, others)
    a[1] = j2
    return a


def main(out):
    checks, detail = {}, {}
    # registered thresholds
    checks["thresholds_equal_registration"] = all(getattr(V3, k) == v for k, v in REGISTERED.items())
    # negative control 1: normal margins, nominal TE -> no warning, no abort
    m, ab = run([(margins(), 0.002, "pull")] * 300)
    checks["normal_margins_no_warning_no_abort"] = (ab is None and not m.summary()["warning"])
    # negative control 2: nominal F041 pattern (joint 2 at -0.0005 rad for 69 steps, TE <= 3.9 mm) -> warning only
    seq = [(margins(), 0.002, "descend")] * 50 + [(margins(-0.0005), 0.0035, "approach")] * 16 + \
          [(margins(-0.0005), 0.0017, "close")] * 20 + [(margins(-0.0005), 0.0039, "pull")] * 33 + [(margins(0.3), 0.002, "pull")] * 250
    m, ab = run(seq)
    s = m.summary()
    detail["nominal_pattern"] = s
    checks["nominal_limit_engagement_is_warning_only"] = (ab is None and s["warning"] and s["min_joint"] == "robot0_joint2"
                                                        and s["steps_at_limit"].get("robot0_joint2") == 69 and s["aborted"] is None)
    checks["warning_records_joint_phase_duration"] = (s["steps_below_warn"]["robot0_joint2"] == {"approach": 16, "close": 20, "pull": 33}
                                                     and s["engagements"][0]["steps"] == 69 and s["engagements"][0]["phases"] == ["approach", "close", "pull"])
    # positive control 1: at limit + sustained TE over the near threshold -> abort exactly at the SUSTAIN-th step
    seq = [(margins(-0.0005), 0.002, "pull")] * 5 + [(margins(-0.0005), 0.02, "pull")] * 30
    m, ab = run(seq)
    checks["sustained_tracking_failure_at_limit_aborts"] = (ab == 5 + V3.SUSTAIN - 1 and m.aborted["joint"] == "robot0_joint2")
    # negative control 3: transient TE spikes shorter than SUSTAIN (repeated) -> no abort
    seq = ([(margins(-0.0005), 0.02, "pull")] * (V3.SUSTAIN - 1) + [(margins(-0.0005), 0.002, "pull")]) * 10
    m, ab = run(seq)
    checks["transient_spikes_do_not_abort"] = (ab is None and m.max_run == V3.SUSTAIN - 1)
    # negative control 4: large TE without any joint at its limit -> no abort (other checks own that case)
    m, ab = run([(margins(0.3), 0.05, "pull")] * 100)
    checks["tracking_error_without_limit_does_not_abort"] = ab is None
    # negative control 5: near (warning band) but not at limit + large TE -> no abort
    m, ab = run([(margins(0.02), 0.05, "pull")] * 100)
    checks["warning_band_without_limit_does_not_abort"] = (ab is None and m.summary()["warning"])
    # group thresholds: free-space TE 0.02 at limit does not abort (free threshold 0.03), 0.035 does
    m1, ab1 = run([(margins(-0.0005), 0.02, "transit")] * 40)
    m2, ab2 = run([(margins(-0.0005), 0.035, "transit")] * 40)
    checks["free_space_threshold_applied"] = (ab1 is None and ab2 == V3.SUSTAIN - 1)
    # other joints: upper-limit side and a different joint are detected
    a = np.full(7, 0.6); a[5] = 0.001
    m, ab = run([(a, 0.02, "approach")] * 20)
    checks["other_joint_detected"] = (ab == V3.SUSTAIN - 1 and m.aborted["joint"] == "robot0_joint6")
    # te_line geometry
    checks["te_line_geometry"] = (abs(V3.te_line([0, 1, 0], [0, 0, 0], [1, 0, 0]) - 1.0) < 1e-12 and
                                  abs(V3.te_line([2, 0, 0], [0, 0, 0], [1, 0, 0]) - 1.0) < 1e-12 and
                                  abs(V3.te_line([0, 0, 0.3], [0, 0, 0], None) - 0.3) < 1e-12)
    # static: v3 overrides only bookkeeping / reporting methods; no motion code
    tree = ast.parse((ROOT / "f041_drawer_worker_v3.py").read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Backend")
    overridden = sorted(f.name for f in cls.body if isinstance(f, ast.FunctionDef))
    detail["overridden"] = overridden
    checks["only_bookkeeping_methods_overridden"] = set(overridden) == {"info", "_track", "_hold", "_log", "open_drawer"}
    src = (ROOT / "f041_drawer_worker_v3.py").read_text()
    checks["overrides_delegate_to_v2"] = all(f"super().{n}(" in src for n in ("_track", "_hold", "_log", "open_drawer", "info"))
    checks["v3_does_not_call_act_or_step"] = ("_act(" not in src.split("class Backend")[1] and "env.step" not in src)
    checks["agent_visible_abort_detail_has_no_values"] = "the arm reached a joint limit and could not follow the planned motion" in src
    # worker-level abort path (stubbed simulator; v2 motion/_log/_abort replaced only inside this test)
    W = V3.W
    BASE = V3.Backend.__mro__[1]  # v2's Backend (the v3 module rebinds W.Backend to the v3 subclass)
    assert BASE.__module__ == W.__name__ and BASE is not V3.Backend
    saved = {k: BASE.__dict__[k] for k in ("_log", "_open_drawer", "_abort")}

    class Obj:
        pass

    def make(drift):
        b = V3.Backend.__new__(V3.Backend)
        b.env = Obj(); b.env.timestep = 0
        b.m = Obj(); names = list(W.ARM_JOINTS)
        b.m.joint = lambda n: type("J", (), {"id": names.index(n)})
        b.m.jnt_qposadr = np.arange(7); b.m.jnt_range = np.array([[-2.9, 2.9], [-1.7628, 1.7628]] + [[-2.9, 2.9]] * 5)
        b.d = Obj(); b.d.qpos = np.zeros(7)
        b.p, b.open_dir, b.jmax = np.zeros(3), np.array([0.0, -1.0, 0.0]), 0.33
        b._eef = lambda: b.p.copy(); b._eef_R = lambda: np.eye(3)
        b.drift = drift
        return b

    def fake_open(self, cid):
        self._phases = []
        for k in range(60):
            self.d.qpos[1] = -1.7633            # joint 2 just inside its lower limit
            self.p = self.p + np.array([0.0, -0.004, 0.0]) + (np.array([0.0, 0.0, 0.003]) if (self.drift and k > 5) else 0.0)
            self._log("pull")
        return {"ok": True, "info": {"events": self.events}}

    BASE._log = lambda self, phase: self.trace.append({"phase": phase})
    BASE._open_drawer = fake_open
    BASE._abort = lambda self, phases, why, Rt, code="POSTCONDITION_FAILED", prefix="safety_abort: ": \
        {"ok": False, "failure": {"code": code, "detail": prefix + why}, "info": {"events": self.events}}
    try:
        bad = make(True).open_drawer("drawer")
        good = make(False).open_drawer("drawer")
    finally:
        for k, v in saved.items():
            setattr(BASE, k, v)
    detail["worker_abort"] = {"bad": {k: bad[k] for k in ("ok", "failure")} | {"joint_limit": bad["info"]["joint_limit"]["aborted"]},
                              "good": {"ok": good["ok"], "warning": good["info"]["joint_limit"]["warning"]}}
    ev_bad = [e["event"] for e in bad["info"]["events"]]
    checks["worker_positive_control_aborts_with_recovery"] = (bad["ok"] is False and bad["failure"]["code"] == "POSTCONDITION_FAILED"
                                                             and "joint limit" in bad["failure"]["detail"] and "joint_limit_tracking_abort" in ev_bad
                                                             and not any(c.isdigit() for c in bad["failure"]["detail"]))
    checks["worker_negative_control_warning_only"] = (good["ok"] is True and good["info"]["joint_limit"]["warning"] is True
                                                     and good["info"]["joint_limit"]["aborted"] is None
                                                     and "joint_limit_warning" in [e["event"] for e in good["info"]["events"]])
    res = {"checks": checks, "all_ok": all(checks.values()), "detail": detail, "registered": REGISTERED}
    Path(out).write_text(json.dumps(res, indent=1, default=str))
    for k, v in checks.items():
        print(("PASS " if v else "FAIL ") + k)
    print("offline", "OK" if res["all_ok"] else "FAILED")


if __name__ == "__main__":
    main(sys.argv[1])
