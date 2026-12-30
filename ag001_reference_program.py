# AG001: a HAND-WRITTEN generalized rearrangement program (not generated), in the interface a synthesized program must
# have. It sees only observations and the results of its own actions. Each decision: move an object to its goal when the
# goal looks free; otherwise move an object that stands on someone else's goal to a free spot; remember what the
# harness refused in the current scene and try something else. It reacts to refusals and failed skills by deciding
# again from the new observation; it never assumes an earlier action worked.
import math


class RearrangementApproach:
    GAP = 0.012          # extra space kept between object bodies when judging a spot free
    GOAL_KEEP = 0.07     # a temporary spot stays this far from goals that still have to be filled

    def reset(self, task):
        self.refused = {}                    # scene signature -> set of (object, target key) the harness refused there
        self.tries = 0

    def _sig(self, obs):
        return tuple(sorted((n, round(o["x"], 3), round(o["y"], 3)) for n, o in obs["objects"].items()))

    def _free(self, obs, name, x, y, margin):
        me = obs["objects"][name]
        for n, o in obs["objects"].items():
            if n != name and math.hypot(o["x"] - x, o["y"] - y) < me["radius"] + o["radius"] + margin:
                return False
        return True

    def _spots(self, obs, name, pending):
        ws, me = obs["workspace"], obs["objects"][name]
        xs = [ws["x"][0] + (ws["x"][1] - ws["x"][0]) * i / 3 for i in range(4)]
        ys = [ws["y"][0] + (ws["y"][1] - ws["y"][0]) * j / 8 for j in range(9)]
        out = []
        for x in xs:
            for y in ys:
                if math.hypot(x - me["x"], y - me["y"]) < ws["min_carry_distance"] + 0.005 or not self._free(obs, name, x, y, self.GAP + 0.01):
                    continue
                if any(math.hypot(obs["goals"][g]["x"] - x, obs["goals"][g]["y"] - y) < self.GOAL_KEEP for g in pending if g != name):
                    continue
                clear = min([math.hypot(o["x"] - x, o["y"] - y) for n, o in obs["objects"].items() if n != name] or [1.0])
                out.append((-clear, math.hypot(x - me["x"], y - me["y"]), x, y))
        return [(x, y) for _, _, x, y in sorted(out)]

    def act(self, observation, last_result):
        obs = observation
        sig = self._sig(obs)
        bad = self.refused.setdefault(sig, set())
        if last_result and last_result["status"] in ("refused", "invalid"):
            a = last_result["action"]
            t = a["target"]
            bad.add((a["object"], "goal" if t == "goal" else (round(t["x"], 3), round(t["y"], 3))))
        pending = sorted(n for n, ok in obs["satisfied"].items() if not ok)
        if not pending:
            return {"stop": True, "reason": "all goals met"}
        if obs["moves_left"] <= 0:
            return {"stop": True, "reason": "no moves left"}
        # 1. a goal that is free now
        for n in pending:
            g = obs["goals"][n]
            if (n, "goal") not in bad and self._free(obs, n, g["x"], g["y"], self.GAP):
                return {"object": n, "target": "goal"}
        # 2. clear a goal: objects standing on a pending goal first, then any pending object
        blockers = []
        for n in pending:
            g = obs["goals"][n]
            for m, o in obs["objects"].items():
                if m != n and math.hypot(o["x"] - g["x"], o["y"] - g["y"]) < obs["objects"][n]["radius"] + o["radius"] + self.GAP and m not in blockers:
                    blockers.append(m)
        for n in blockers + [p for p in pending if p not in blockers]:
            for x, y in self._spots(obs, n, pending):
                if (n, (round(x, 3), round(y, 3))) not in bad:
                    return {"object": n, "target": {"x": x, "y": y}}
        return {"stop": True, "reason": "nothing left to try in this scene"}
