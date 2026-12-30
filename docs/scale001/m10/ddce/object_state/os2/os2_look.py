"""OS2 release-and-observe adapter (prepared 2026-12-15, turn 131; CPU-checked only, never run in a simulator).

Human-provided orchestration engineering, not an acquired capability. It adds no motion code of its own:
  release   the gripper ramp and hold of the stored microwave program cap_743f6c494ab4 (10 steps to open, 8 steps held),
            applied to whichever gripper is commanded closed, arms held where they are. That program's 5 cm lift is not
            used: the stored look below already lifts.
  withdraw  view_moves of the stored stacking program cap_90284a70d9c9, called unchanged: only an arm whose gripper is
            open and that is away from the episode's first commanded pose moves, straight up to 0.95 m, then to that
            pose; its own height check (0.80 m) keeps an arm in place when it fails; then its 6 held steps.
  budget    the stored rule: the motion plus 20 steps must fit the call's remaining steps, otherwise nothing is started.
It acts once per episode, at the first call at or after step 600 (the sixth and last call the frozen rule m10ts/1 allows),
and declines every earlier call, so pi0.5 runs unchanged until then. Every chunk goes through the runtime's action checks."""
import numpy as np
from scale001_m3_kin import Kinematics

_S = library("cap_90284a70d9c9")
TRIGGER_STEP = 600
RAMP, HOLD, SETTLE, MARGIN = 10, 8, 6, 20


class RecoveryCapability(_S.RecoveryCapability):
    def reset(self, instruction, history):
        rb = history["robot"]
        self.kin = Kinematics(rb["urdf"], rb["base_pose"])
        self.lo = np.asarray(rb["bounds_lo"], float); self.hi = np.asarray(rb["bounds_hi"], float)
        self.home = np.asarray(history["trace"]["joint_cmd"][0], float)
        self.phase, self.cur, self.ev = "start", [], ""

    def step(self, observation, remaining_budget):
        try:
            return self.look(observation, int(remaining_budget))
        except Exception as e:
            return {"actions": None, "status": "abstain" if self.phase == "start" else "failed", "evidence": "os2 error %s" % str(e)[:80]}

    def look(self, obs, budget):
        jc = np.asarray(obs["joint_cmd"], float)
        if self.phase == "start":
            if int(np.asarray(obs["step"])) < TRIGGER_STEP:
                return {"actions": None, "status": "abstain", "evidence": "os2 not the verification point"}
            closed = [s for s, i in (("left", 6), ("right", 13)) if jc[i] < 0.5]
            self.ev = "os2 look release=%s" % ("+".join(closed) or "none")
            self.phase = "released"
            if closed:
                if RAMP + HOLD + MARGIN > budget:
                    return {"actions": None, "status": "abstain", "evidence": self.ev + " refused: no budget"}
                A = []
                for k in range(1, RAMP + 1):
                    a = jc.copy()
                    for i in (6, 13):
                        if jc[i] < 0.5:
                            a[i] = jc[i] + (1.0 - jc[i]) * k / RAMP
                    A.append(a)
                self.cur = A + [A[-1]] * HOLD
                self.phase = "releasing"
                return self.emit(budget)
        if self.phase == "releasing":
            if self.cur:
                return self.emit(budget)
            self.phase = "released"
        if self.phase == "released":
            moved = "release=none" not in self.ev
            A = self.view_moves(obs)
            if A is None or len(A) + MARGIN > budget:
                self.phase = "done"
                why = " refused: nothing to move" if A is None else " refused: no budget"
                return {"actions": None, "status": "handoff" if moved else "abstain", "evidence": self.ev + why}
            stay = [s for s, sl in (("left", slice(0, 6)), ("right", slice(7, 13))) if np.max(np.abs(A[-1][sl] - self.home[sl])) >= 0.05]
            self.ev += " move=%d stay=%s" % (len(A), "+".join(stay) or "none")
            self.cur = A + [A[-1]] * SETTLE
            self.phase = "moving"
            return self.emit(budget)
        if self.phase == "moving" and self.cur:
            return self.emit(budget)
        self.phase = "done"
        return {"actions": None, "status": "handoff", "evidence": self.ev + " at view pose"}
