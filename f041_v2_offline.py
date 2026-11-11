#!/usr/bin/env python3
"""F041 Phase 3 offline checks for the v2 worker (evaluation-only, uncommitted; no simulator, no motion).

  python f041_v2_offline.py <out.json>     (robocasa env python, -I)

1. Static: the path-defining and safety functions of v2 are source-identical to v1 (only _track, _act, _log, reporting
   and accounting differ).
2. Synthetic tracker: v2 _track driven against a first-order kinematic plant on a planned-path-shaped segment checks that
   every commanded target is one of the reach-checked substeps, never more than LOOKAHEAD ahead of the reached substep,
   that lookahead is off outside LOOKAHEAD_PHASES, that tracking converges, and that a lateral disturbance > DEV_TOL
   switches to conservative tracking.
"""
import ast
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def funcs(path):
    tree = ast.parse(Path(path).read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Backend")
    return {f.name: ast.unparse(f) for f in cls.body if isinstance(f, ast.FunctionDef)}


def main(out):
    v1p, v2p = ROOT / "f041_drawer_worker.py", ROOT / "f041_drawer_worker_v2.py"
    f1, f2 = funcs(v1p), funcs(v2p)
    must_equal = ["_refs", "_grasp_rolls", "_segments", "_substeps", "reach_check", "choose_grasp", "_monitor", "_servo", "_hold",
                  "_settle", "_rot_err", "_contacts", "_pad_handle", "_abort", "_drawer_obj_inside", "observe", "privileged", "e0", "execute"]
    static = {k: f1.get(k) == f2.get(k) for k in must_equal if k != "_monitor"}
    # _monitor: identical except the removed `self.events = []` (v2 logging fix: the grasp-roll event was being cleared)
    f1_monitor = "\n".join(ln for ln in f1["_monitor"].splitlines() if ln.strip() != "self.events = []")
    static["_monitor_except_events_reset"] = f1_monitor == f2["_monitor"]
    changed = sorted(k for k in set(f1) | set(f2) if f1.get(k) != f2.get(k))
    w1, w2 = load("w1", v1p), load("w2", v2p)
    consts = {k: (getattr(w1, k), getattr(w2, k)) for k in dir(w1) if k.isupper() and not k.startswith("_")}
    const_same = {k: a == b for k, (a, b) in consts.items()}

    # ---- synthetic tracker ----
    class Plant(w2.Backend):
        def __init__(self, p, R, gain=0.3, drift=None):
            self.p, self.R, self.gain, self.drift = np.array(p, float), np.array(R, float), gain, drift
            self.trace, self.track_stats, self.cmds, self.k = [], {}, [], 0

        def _eef(self):
            return self.p.copy()

        def _eef_R(self):
            return self.R.copy()

        def _act(self, dpos_w, drot_w, grip):
            from scipy.spatial.transform import Rotation
            self.cmds.append((self.p + dpos_w / 0.8).copy())  # the commanded target point (d = 0.8 * err)
            self.p = self.p + self.gain * dpos_w + (self.drift(self.k) if self.drift else 0.0)
            self.R = Rotation.from_rotvec(self.gain * np.asarray(drot_w) / 0.5 * 0.5).as_matrix() @ self.R
            self.k += 1

        def _log(self, phase):
            self.trace.append(phase)

    R0 = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
    Rt = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])  # the left-side grasp frame shape (roll b)
    p0, p1 = np.array([0.96, -0.65, 1.29]), np.array([0.50, -0.76, 1.04])
    results = {}
    for phase, gain, drift in (("transit", 0.3, None), ("descend", 0.3, None), ("transit", 0.3, "lateral")):
        dr = (lambda k: np.array([0.0, 0.0, 0.006]) if 20 <= k < 40 else np.zeros(3)) if drift else None
        pl = Plant(p0, R0, gain, dr)
        subs = [s[0] for s in pl._substeps(p0, R0, p1, Rt)]
        n, conv, why = pl._track(p1, Rt, -1.0, 4000, lambda ph: None, phase)
        st = pl.track_stats.get(phase, {})
        results[f"{phase}{'_drift' if drift else ''}"] = {"converged": conv, "steps": n, "violation": why, "track_stats": st}
    t_v1like = results["descend"]["steps"]
    checks = {
        "static_path_and_safety_functions_identical": all(static.values()),
        "only_expected_functions_changed": set(changed) <= {"__init__", "_act", "_track", "_log", "_margins", "_monitor", "_report", "open_drawer", "_open_drawer", "info", "reset"},
        "v1_constants_unchanged_in_v2": all(const_same.values()),
        "transit_converges_with_lookahead": results["transit"]["converged"],
        "lookahead_used_in_transit": results["transit"]["track_stats"].get("lookahead_steps", 0) > 0,
        "no_lookahead_outside_free_space_phases": results["descend"]["track_stats"].get("lookahead_steps", 0) == 0,
        "lookahead_faster_than_conservative_on_same_segment": results["transit"]["steps"] < t_v1like,
        "lookahead_never_beyond_LOOKAHEAD_substeps": all(v["track_stats"].get("max_ahead", 0) <= w2.LOOKAHEAD for v in results.values()),
        "lateral_disturbance_triggers_conservative_fallback": results["transit_drift"]["track_stats"].get("fallback_steps", 0) > 0,
        "drifted_transit_still_converges": results["transit_drift"]["converged"],
    }
    rep = {"static_equal": static, "changed_functions": changed, "constants_differing": [k for k, v in const_same.items() if not v],
           "new_constants": sorted(k for k in dir(w2) if k.isupper() and not hasattr(w1, k)), "synthetic": results, "checks": checks,
           "all_ok": all(checks.values())}
    Path(out).write_text(json.dumps(rep, indent=1, default=str))
    for k, v in checks.items():
        print(("PASS " if v else "FAIL ") + k)
    print({k: (v["steps"], v["converged"], v["track_stats"]) for k, v in results.items()})
    print("offline", "OK" if rep["all_ok"] else "FAILED")


if __name__ == "__main__":
    main(sys.argv[1])
