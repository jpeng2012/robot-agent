#!/usr/bin/env python3
"""AG001 black-box simulator server over the V2 execution stack (runs under the robocasa Python, on the host side of the
boundary). JSON lines on stdin / stdout; one request, one reply. The other side never imports this file or anything
it imports: it sees only the replies.

  python ag001_bbsim.py <scenarios.json> <log.jsonl> [policy=b2|scripted]

Everything that decides or executes is V2's, unchanged: F047's move check (the planner's own feasibility test), F046's
pick-and-place with the adopted B2 policy (or the scripted experts) under the monitors, evaluator v2-sym. Phase A:
object states are the exact poses F047 plans on (fully observed); nothing about identity or occlusion is modelled.

Requests ({"cmd": ...}) and what they return:
  scenarios                       -> {"scenarios": [opaque ids], "skills": [...], "limits": {...}}
  reset        {scenario}         -> observation
  observe                         -> observation
  check_skill  {object, target}   -> {"feasible": bool, "reason": str | None}        the harness's own check, CURRENT state only
  execute_skill {object, target}  -> {"status": completed | failed | refused | stopped | invalid | episode_over, "reason", "steps", "observation"}
  feedback                        -> the last execute_skill result
`target` is "goal" or {"x", "y"[, "yaw"]}. An observation holds: objects {name: x, y, yaw, radius, quarter_turn_symmetric},
goals {name: x, y, yaw, xy_tolerance, yaw_tolerance}, satisfied {name: bool}, workspace, moves_left, steps_left, done,
success. Not exposed: task kinds and seeds, grasp candidates, the planner, simulator state, anything of another
scenario list. Errors are {"error": "<type>: <message>"} without a traceback."""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import arl000_worker as A  # noqa: E402

F, M, K35 = A.F, A.M, A.K35


class Server:
    def __init__(self, scenarios, log, policy):
        self.tasks = json.loads(Path(scenarios).read_text())
        self.prefix = Path(scenarios).stem
        self.ids = {f"{self.prefix}_{k:02d}": t for k, t in enumerate(self.tasks)}
        self.log = open(log, "a")
        self.ctl_a, self.ctl_b, self.switch, self.pol = A._controllers(log, policy == "scripted")
        self.sims, self.ep, self.policy = {}, None, policy

    # ---- episode state
    def reset(self, scenario):
        import v2_f065_evaluator as EV
        t = self.ids[scenario]
        sim = A._sim_for(t, self.sims)
        if self.pol is not None:
            self.ctl_a.cnt.update({"n": 0, "seed": t["seed"] * 100})
        r0, goals = A.reset_n(sim, t)
        if not r0["valid"]:
            raise RuntimeError("the scenario did not reset to a valid scene")
        self.ep = {"id": scenario, "t": t, "sim": sim, "m": F.Model(sim, t, goals), "moves": 0, "steps": 0, "over": None, "last": None, "refusals": 0, "ev": EV}
        return self.observe()

    def _need(self):
        if self.ep is None:
            raise RuntimeError("no episode: call reset first")
        return self.ep

    def observe(self):
        e = self._need()
        m, t, EV = e["m"], e["t"], e["ev"]
        st = m.observe()
        sat = A.satisfied_sym(m, t["objects"], st)
        return {"scenario": e["id"],
                "objects": {o: {"x": st[i][0], "y": st[i][1], "yaw": st[i][2], "radius": float(m.rad[i]), "quarter_turn_symmetric": EV.order(o) == 4} for i, o in enumerate(t["objects"])},
                "goals": {o: {"x": m.goal[i][0], "y": m.goal[i][1], "yaw": m.goal[i][2], "xy_tolerance": float(F.SATISFIED_M), "yaw_tolerance": float(F.SATISFIED_YAW)} for i, o in enumerate(t["objects"])},
                "satisfied": {o: bool(sat[i]) for i, o in enumerate(t["objects"])},
                "workspace": {"x": [float(v) for v in F.BOX[0]], "y": [float(v) for v in F.BOX[1]], "min_carry_distance": float(K35.MIN_TRANSPORT_M)},
                "moves_left": int(t["move_budget"] - e["moves"]), "steps_left": int(t["step_budget"] - e["steps"]),
                "done": bool(e["over"] is not None or all(sat)), "success": bool(all(sat) and e["over"] in (None, "success") and e["steps"] <= t["step_budget"])}

    def _target(self, e, obj, target):
        t, m = e["t"], e["m"]
        if obj not in t["objects"]:
            raise ValueError(f"unknown object {obj!r}")
        i = t["objects"].index(obj)
        st = m.observe()
        if target == "goal":
            return i, st, tuple(m.goal[i])
        if not isinstance(target, dict) or not all(isinstance(target.get(k), (int, float)) and not isinstance(target.get(k), bool) for k in ("x", "y")):
            raise ValueError('target must be "goal" or {"x": number, "y": number[, "yaw": number]}')
        x, y, yaw = float(target["x"]), float(target["y"]), float(target.get("yaw", st[i][2]))
        if not (F.BOX[0][0] <= x <= F.BOX[0][1] and F.BOX[1][0] <= y <= F.BOX[1][1]) or not np.isfinite([x, y, yaw]).all():
            raise ValueError("target outside the workspace")
        return i, st, (x, y, yaw)

    def _why(self, m, i, st, tgt):
        """The first failing check of the harness's move test, in words (no planner internals)."""
        s = A._slack(m, i, st, tgt)
        if s.get("carry_m", 0) < 0:
            return "the carry is shorter than the minimum carry distance"
        c = max(s.get("candidates") or [{}], key=lambda x: min(x.get("grasp_m", -1), x.get("place_m", -1), 0 if x.get("joint_rad", -1) >= 0 else -1))
        if c.get("grasp_m", 0) < 0:
            return f"no clear grasp where the object stands (too close to {c['grasp_by'][0]})"
        if c.get("place_m", 0) < 0:
            return f"no clear placement at the target (too close to {c['place_by'][0]})"
        return "no grasp keeps the arm within its joint margin for this move"

    def check_skill(self, obj, target):
        e = self._need()
        i, st, tgt = self._target(e, obj, target)
        ok = e["m"].option(i, st, tgt) is not None
        return {"feasible": bool(ok), "reason": None if ok else self._why(e["m"], i, st, tgt)}

    def execute_skill(self, obj, target):
        e = self._need()
        t, m, sim = e["t"], e["m"], e["sim"]
        if e["over"] is not None or all(A.satisfied_sym(m, t["objects"], m.observe())):
            return self._done(e, {"status": "episode_over", "reason": e["over"] or "success", "steps": 0})
        if e["moves"] >= t["move_budget"] or e["steps"] >= t["step_budget"]:
            e["over"] = "budget exhausted"
            return self._done(e, {"status": "episode_over", "reason": e["over"], "steps": 0})
        try:
            i, st, tgt = self._target(e, obj, target)
        except ValueError as x:
            return self._done(e, {"status": "invalid", "reason": str(x), "steps": 0})
        cid = m.option(i, st, tgt)
        if cid is None:
            e["refusals"] += 1
            return self._done(e, {"status": "refused", "reason": self._why(m, i, st, tgt), "steps": 0})
        with e["ev"].installed(sim):
            mv = M.move(sim, t, {i: {"dest": {"xy": list(tgt[:2]), "yaw": float(tgt[2] - st[i][2]), "radius_m": K35.REGION_RADIUS_M}, "yaw_goal": tgt[2]}}, i, cid, self.ctl_a, self.ctl_b, self.switch)
        e["moves"] += 1
        e["steps"] += int(mv["steps"])
        if mv["stop"]:
            e["over"] = "monitor stop"
            return self._done(e, {"status": "stopped", "reason": "safety monitor: " + str(mv["stop"]).split(" (")[0], "steps": int(mv["steps"])})
        if not mv["complete"]:
            why = "no stable grasp" if not mv["skill_a"]["stable_grasp"] else str((mv.get("skill_b") or {}).get("reason") or "placement not verified")
            return self._done(e, {"status": "failed", "reason": why, "steps": int(mv["steps"])})
        return self._done(e, {"status": "completed", "reason": None, "steps": int(mv["steps"])})

    def _done(self, e, r):
        r["observation"] = self.observe()
        if r["observation"]["success"]:
            e["over"] = "success"
        e["last"] = r
        return r

    def handle(self, req):
        cmd = req.get("cmd")
        if cmd == "scenarios":
            return {"scenarios": list(self.ids), "skills": ["pick_place(object, target)"], "limits": {"note": "each scenario has its own moves_left and steps_left in its observation"}}
        if cmd == "reset":
            return self.reset(req["scenario"])
        if cmd == "observe":
            return self.observe()
        if cmd == "check_skill":
            return self.check_skill(req["object"], req["target"])
        if cmd == "execute_skill":
            return self.execute_skill(req["object"], req["target"])
        if cmd == "feedback":
            return self._need()["last"] or {"status": None}
        raise ValueError(f"unknown command {cmd!r}")


def main():
    kw = dict(x.split("=", 1) for x in sys.argv[3:] if "=" in x)
    out = sys.stdout
    sys.stdout = sys.stderr                                               # nothing but replies on the protocol channel
    srv = Server(sys.argv[1], sys.argv[2], kw.get("policy", "b2"))
    out.write(json.dumps({"ready": True, "policy": srv.policy, "scenarios": len(srv.ids)}) + "\n")
    out.flush()
    for line in sys.stdin:
        t0, req = time.time(), None
        try:
            req = json.loads(line)
            if req.get("cmd") == "close":
                break
            rep = srv.handle(req)
        except Exception as e:  # the reply carries the type and message only: a traceback would show source lines
            rep = {"error": f"{type(e).__name__}: {e}"[:300]}
        srv.log.write(json.dumps({"t": round(time.time(), 3), "req": req if isinstance(req, dict) else None, "status": rep.get("status"), "error": rep.get("error"),
                                  "scenario": (srv.ep or {}).get("id"), "wall_s": round(time.time() - t0, 3), "steps": rep.get("steps")}, default=float) + "\n")
        srv.log.flush()
        out.write(json.dumps(rep, default=float) + "\n")
        out.flush()
    if srv.pol is not None:
        srv.pol.close()


if __name__ == "__main__":
    main()
