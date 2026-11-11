#!/usr/bin/env python3
"""F041 v3 (Phase 5): F041 v2 plus a joint-limit monitor (evaluation-only, uncommitted).

  python f041_drawer_worker_v3.py        same JSON-lines protocol as the v1/v2 workers (robocasa env)

Loads the UNCHANGED v2 worker (f041_drawer_worker_v2.py) by path and subclasses its Backend. Nothing in the OSC
controller, trajectories, lookahead, posture, grasp, pull, contact permissions, reach check, horizon accounting or skill
contract is overridden; the subclass only (a) records a reference line for each motion segment, (b) runs the joint-limit
monitor after every monitored policy action (inside _log, which v2 already calls after every monitored action), and
(c) reports the monitor summary.

Joint-limit monitor (thresholds registered before testing; derived in traces/f041_drawer_v2/nominal_tracking.json):
  margin_j = min(q_j - lower_j, upper_j - q_j) for the seven Panda arm joints (configured MuJoCo ranges).
  warning   any margin < WARN_MARGIN (0.05 rad): recorded (joint id, phase, duration, minimum), never a failure by itself.
  at limit  any margin < AT_LIMIT (0.005 rad).
  tracking  TE = distance of the grip site from the active segment's reference line (from the hand position at the
            segment start to the commanded segment target; holds: distance from the hold start position; pull: the v2
            pull line g0 -> g0 + opening direction x pull travel).
  abort     at limit AND TE > TE_ABORT[group] for SUSTAIN consecutive monitored steps -> stop motion, v2's recovery
            (open, back off, rise; unmonitored), POSTCONDITION_FAILED "safety_abort: ..." (no joint values in the
            agent-visible detail). Groups: free (lateral, transit) 0.030 m; near-handle and hold phases 0.010 m.
Recovery phases (v2 names prefixed "abort_") are not monitored, as in v1/v2.
"""
import importlib.util
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "f041_drawer_worker_v2.py"
_spec = importlib.util.spec_from_file_location("f041_worker_v2_base", BASE)
W = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(W)

WARN_MARGIN = 0.05
AT_LIMIT = 0.005
TE_ABORT = {"free": 0.030, "near": 0.010, "hold": 0.010}
SUSTAIN = 10
FREE_PHASES = ("lateral", "transit")
HOLD_PHASES = ("close", "open", "settle")


def phase_group(phase):
    return "free" if phase in FREE_PHASES else "hold" if phase in HOLD_PHASES else "near"


class JointLimitTrackingAbort(Exception):
    """Sustained task-space tracking failure while an arm joint is at its limit."""


class JointLimitMonitor:
    """Pure per-step monitor (no simulator access): update(margins[7], te, phase) -> abort reason or None."""

    def __init__(self, joint_names):
        self.names = list(joint_names)
        self.steps = 0
        self.min_margin, self.min_joint, self.min_phase = np.inf, None, None
        self.below_warn = {}          # joint -> phase -> steps below WARN_MARGIN
        self.at_limit_steps = {}      # joint -> steps below AT_LIMIT
        self.max_te_at_limit = 0.0
        self.run, self.max_run = 0, 0  # consecutive at-limit steps with TE over threshold
        self.engagements = []          # contiguous warning intervals: joint, phase(s), start step, length, min margin
        self._open = {}
        self.aborted = None

    def update(self, margins, te, phase):
        k = self.steps
        self.steps += 1
        margins = np.asarray(margins, float)
        j = int(np.argmin(margins))
        if margins[j] < self.min_margin:
            self.min_margin, self.min_joint, self.min_phase = float(margins[j]), self.names[j], phase
        for ji, mg in enumerate(margins):
            n = self.names[ji]
            if mg < WARN_MARGIN:
                self.below_warn.setdefault(n, {}).setdefault(phase, 0)
                self.below_warn[n][phase] += 1
                e = self._open.get(n)
                if e is None:
                    e = self._open[n] = {"joint": n, "start_step": k, "steps": 0, "phases": [], "min_margin": float(mg)}
                    self.engagements.append(e)
                e["steps"] += 1
                e["min_margin"] = min(e["min_margin"], float(mg))
                if phase not in e["phases"]:
                    e["phases"].append(phase)
            else:
                self._open.pop(n, None)
            if mg < AT_LIMIT:
                self.at_limit_steps[n] = self.at_limit_steps.get(n, 0) + 1
        at_limit = bool(margins[j] < AT_LIMIT)
        if at_limit:
            self.max_te_at_limit = max(self.max_te_at_limit, float(te))
        if at_limit and te > TE_ABORT[phase_group(phase)]:
            self.run += 1
        else:
            self.run = 0
        self.max_run = max(self.max_run, self.run)
        if self.run >= SUSTAIN and self.aborted is None:
            self.aborted = {"step": k, "joint": self.names[j], "phase": phase, "te_m": float(te), "margin": float(margins[j])}
            return f"tracking error above {TE_ABORT[phase_group(phase)]} m for {SUSTAIN} steps with {self.names[j]} at its limit ({phase})"
        return None

    def summary(self):
        return {"thresholds": {"warn_margin_rad": WARN_MARGIN, "at_limit_rad": AT_LIMIT, "te_abort_m": TE_ABORT, "sustain_steps": SUSTAIN},
                "monitored_steps": self.steps, "min_margin_rad": None if self.min_joint is None else self.min_margin,
                "min_joint": self.min_joint, "min_phase": self.min_phase, "warning": bool(self.below_warn),
                "steps_below_warn": self.below_warn, "steps_at_limit": self.at_limit_steps, "engagements": self.engagements,
                "max_te_at_limit_m": self.max_te_at_limit, "max_consecutive_over_threshold": self.max_run, "aborted": self.aborted}


def te_line(p, p0, p1):
    """Distance of p from segment p0->p1 (p1 None or degenerate: distance from p0)."""
    p, p0 = np.asarray(p, float), np.asarray(p0, float)
    if p1 is None or np.linalg.norm(np.asarray(p1) - p0) < 1e-9:
        return float(np.linalg.norm(p - p0))
    d = np.asarray(p1, float) - p0
    u = float(np.clip((p - p0) @ d / (d @ d), 0.0, 1.0))
    return float(np.linalg.norm(p - p0 - u * d))


class Backend(W.Backend):
    def info(self):
        out = super().info()
        out["worker_version"] = "v3"
        out["v3"] = {"base_worker": BASE.name, "base_worker_sha256": W._sha256(str(BASE)), "worker_sha256": W._sha256(os.path.abspath(__file__)),
                     "joint_limit_monitor": JointLimitMonitor(W.ARM_JOINTS).summary()["thresholds"]}
        return out

    # reference lines (bookkeeping only; the motion is v2's)
    def _track(self, target, Rt, grip, budget, check, phase, max_step=W.MAX_STEP):
        self._ref = (phase, self._eef(), np.array(target, float))
        return super()._track(target, Rt, grip, budget, check, phase, max_step)

    def _hold(self, n, Rt, grip, check, phase):
        self._ref = (phase, self._eef(), None)
        return super()._hold(n, Rt, grip, check, phase)

    def _log(self, phase):
        super()._log(phase)
        if phase.startswith("abort_") or not getattr(self, "_jl_active", False):
            self._last_eef = self._eef()
            return
        ref = getattr(self, "_ref", None)
        if phase == "pull" and (ref is None or ref[0] != "pull"):
            g0 = self._last_eef  # hand position before the first pull action (= v2's g0)
            self._ref = ref = ("pull", g0, g0 + self.open_dir * self.jmax * W.PULL_FRACTION)
        m = self.m
        if not hasattr(self, "_jl_q"):
            self._jl_q = [int(m.jnt_qposadr[m.joint(j).id]) for j in W.ARM_JOINTS]
            self._jl_rng = np.array([m.jnt_range[m.joint(j).id] for j in W.ARM_JOINTS])
        q = self.d.qpos[self._jl_q]
        margins = np.minimum(q - self._jl_rng[:, 0], self._jl_rng[:, 1] - q)
        te = te_line(self._eef(), ref[1], ref[2]) if ref is not None else 0.0
        self.trace[-1].update({"jl_min_joint": W.ARM_JOINTS[int(np.argmin(margins))], "jl_te": round(te, 5)})
        self._last_eef = self._eef()
        why = self._jl.update(margins, te, phase)
        if why is not None:
            raise JointLimitTrackingAbort(why)

    def open_drawer(self, cid):
        self._jl, self._jl_active, self._ref = JointLimitMonitor(W.ARM_JOINTS), True, None
        self._last_eef = self._eef()
        try:
            out = super().open_drawer(cid)
        except JointLimitTrackingAbort as a:
            self._jl_active = False
            self.events.append({"event": "joint_limit_tracking_abort", **(self._jl.aborted or {}), "reason": str(a)})
            out = self._abort(getattr(self, "_phases", []), "the arm reached a joint limit and could not follow the planned motion",
                              self._eef_R())
        self._jl_active = False
        s = self._jl.summary()
        out.setdefault("info", {})["joint_limit"] = s
        if s["warning"]:
            self.events.append({"event": "joint_limit_warning", "min_joint": s["min_joint"], "min_margin_rad": s["min_margin_rad"],
                                "min_phase": s["min_phase"], "steps_below_warn": s["steps_below_warn"]})
            out["info"]["events"] = self.events
        return out


W.Backend = Backend

if __name__ == "__main__":
    W.main()
