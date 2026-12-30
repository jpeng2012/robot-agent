# VABAR-002 witness: a source-informed hang of a wrench through the adapter's exposed skills and observation only
# (written by the assistant after comparing with the shipped routine; NOT a baseline, NOT generated). Its purpose is to
# show that the interface is sufficient and that the adapter's success check agrees with the benchmark's evaluator.
# Strategy taken from the routine: steer the RING, measured live in the hand, not the hand; pass the ring over the hook
# tip at the tip's height, lower it, release, retreat.
# THIS FILE MUST NOT BE SHOWN TO A CODING AGENT.
import math

ARM, TOOL = "arm0", "wrench_1"
HANG_Q = [0.7071, 0.0, 0.7071, 0.0]          # hand pointing along world +x, the tool hanging below it
GRASP_ALONG, OPEN_W = 0.092, 0.09
PRE, PAST, LOWER, TOL = 0.045, 0.008, 0.010, 0.003


class SkillApproach:
    def reset(self, task):
        self.i, self.tries, self.q, self.g, self.z0, self.rep, self.k, self.via = 0, 0, None, None, task["objects"][TOOL]["z"], 0, 0, False

    def _move(self, x, y, z, q):
        return {"skill": "move_arm", "objects": [ARM], "params": [x, y, z] + list(q)}

    def _near(self, obs, x, y, z, tol=0.02):
        e = obs["objects"][ARM]
        return math.dist((e["x"], e["y"], e["z"]), (x, y, z)) <= tol

    def _ring_targets(self, obs):
        f = obs["features"]
        ring = next(v for k, v in f.items() if "center" in v)["center"]
        a, b = next(v for k, v in f.items() if "axis" in v)["axis"]
        tip, far = (a, b) if math.dist(a, ring) <= math.dist(b, ring) else (b, a)          # the free end is the one the tool comes from
        n = math.dist(tip, far)
        d = [(t - o) / n for t, o in zip(tip, far)]                                          # from the wall towards the free end
        at = lambda s, dz=0.0: [tip[0] + s * d[0], tip[1] + s * d[1], tip[2] + s * d[2] + dz]  # noqa: E731
        return ring, d, {9: at(PRE), 10: at(-PAST), 11: at(-PAST, -LOWER)}

    def act(self, obs, last):
        o, res = obs["objects"], (last or {}).get("result") or {}
        if obs.get("goal_met"):
            return {"stop": True, "reason": "hung"}
        w = o[TOOL]
        if self.i == 0:
            self.i = 1
            return {"skill": "query_obb", "objects": [TOOL], "params": []}
        if self.i == 1:
            c = res["obb"]["center"]
            d = (c["x"] - w["x"], c["y"] - w["y"])
            n = math.hypot(*d) or 1.0
            self.g = (w["x"] + GRASP_ALONG * d[0] / n, w["y"] + GRASP_ALONG * d[1] / n, w["z"] + 0.008)
            self.heading = float(res.get("grasp_heading_deg", 90.0))
            self.i = 2
            return {"skill": "query_grasp_frame", "objects": [ARM], "params": [self.heading]}
        if self.i == 2:
            r = res["rotation"]
            self.q = [r["w"], r["x"], r["y"], r["z"]]
            self.i = 3
            return {"skill": "set_gripper", "objects": [ARM], "params": [OPEN_W]}
        gx, gy, gz = self.g
        plan = {3: ("move", (gx, gy, gz + 0.12), self.q), 4: ("move", (gx, gy, gz), self.q), 5: ("grip", 0.0), 6: ("wait", 25), 7: ("move", (gx, gy, gz + 0.12), self.q), 8: ("move", (gx, gy, 0.92), HANG_Q),
                12: ("grip", OPEN_W), 13: ("wait", 40), 15: ("home",), 16: ("wait", 120), 17: ("wait", 120)}
        if self.i == 3 and not self.via:                                    # from the home pose the servo stalls on a far target although it is reachable: go by a nearer waypoint
            self.via = True
            return self._move(gx - 0.10, gy, gz + 0.12, self.q)
        if self.i == 8 and w["z"] < self.z0 + 0.05 and self.tries < 2:      # the lift did not take the tool: grasp again
            self.tries, self.i = self.tries + 1, 3
            return {"skill": "set_gripper", "objects": [ARM], "params": [OPEN_W]}
        e = o[ARM]
        if self.i in (9, 10, 11):                                           # bring the ring, as measured now, to the phase's target
            ring, d, targets = self._ring_targets(obs)
            err = [t - r for t, r in zip(targets[self.i], ring)]
            limit = {9: 5, 10: 4, 11: 1}[self.i]
            if (self.k > 0 and math.sqrt(sum(x * x for x in err)) <= TOL) or self.k >= limit:
                self.i, self.k = self.i + 1, 0
                return self.act(obs, last)
            self.k += 1
            return self._move(e["x"] + err[0], e["y"] + err[1], e["z"] + err[2], HANG_Q)
        if self.i == 14:                                                    # away from the wall and up
            _, d, _ = self._ring_targets(obs)
            self.i = 15
            return self._move(e["x"] + 0.10 * d[0], e["y"] + 0.10 * d[1], e["z"] + 0.10 * d[2] + 0.05, HANG_Q)
        step = plan.get(self.i)
        if step is None:
            return {"stop": True, "reason": "sequence finished without the goal"}
        if step[0] == "move":
            x, y, z = step[1]
            if last and last.get("action", {}).get("skill") == "move_arm" and last["action"]["params"][:3] == [x, y, z] and (self._near(obs, x, y, z) or self.rep >= 3):
                self.i += 1
                return self.act(obs, None)
            self.rep = (self.rep + 1) if last and last.get("action", {}).get("params", [None])[:3] == [x, y, z] else 0
            return self._move(x, y, z, step[2])
        self.i += 1
        if step[0] == "grip":
            return {"skill": "set_gripper", "objects": [ARM], "params": [step[1]]}
        if step[0] == "wait":
            return {"skill": "wait", "objects": [], "params": [step[1]]}
        return {"skill": "go_home", "objects": [ARM], "params": []}
