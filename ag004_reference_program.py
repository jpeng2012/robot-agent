# AG004: a HAND-WRITTEN reference capability for StickButton2D at skill level (not generated). Standard library only.
# It proposes the next parameterized skill from the observation and the result of the previous one. The method is plain
# geometry: the base cannot enter the table; a pick fixes the vector from the base to the stick's far end; a skill is a
# straight move that stops where the base would leave its region. From these it predicts what each press would touch,
# takes the grasp that covers the most unpressed buttons, presses those, puts the stick down and chooses again. When the
# predictions are exhausted it tries everything once more (a straight press is sometimes stopped by the stick itself).
# The constants were measured on development seeds (docs/agent_ag004/calibration.json).
# THIS FILE MUST NOT BE SHOWN TO A CODING AGENT in an experiment that measures independent discovery.
import math

REGION = {"x": [0.1002, 3.4], "y": [0.1, 1.15]}
GRASPS = {"left10": {"params": [0.03, 0.1], "off": [0.16, 1.1917]}, "left20": {"params": [0.03, 0.2], "off": [0.26, 1.1892]}, "bottom10": {"params": [0.5, 0.1], "off": [0.025, 1.36]}, "bottom20": {"params": [0.5, 0.2], "off": [0.025, 1.46]}, "right10": {"params": [0.97, 0.1], "off": [-0.11, 1.1908]}, "right20": {"params": [0.97, 0.2], "off": [-0.21, 1.1908]}}
BUTTON_R, BASE_R, MAX_DECISIONS = 0.05, 0.1, 80


def stop_point(start, target):
    (x0, y0), (x1, y1) = start, target
    f = 1.0
    for a0, a1, (lo, hi) in ((x0, x1, REGION["x"]), (y0, y1, REGION["y"])):
        if a1 > hi and a1 > a0:
            f = min(f, max(0.0, (hi - a0) / (a1 - a0)))
        if a1 < lo and a1 < a0:
            f = min(f, max(0.0, (lo - a0) / (a1 - a0)))
    return x0 + f * (x1 - x0), y0 + f * (y1 - y0)


def stick_press_touches(base, off, stick, b):
    end = stop_point(base, (b["x"] - off[0], b["y"] - off[1]))
    fx, fy = end[0] + off[0], end[1] + off[1]
    dx = max((fx - stick["width"]) - b["x"], 0.0, b["x"] - fx)
    dy = max((fy - stick["height"]) - b["y"], 0.0, b["y"] - fy)
    return math.hypot(dx, dy) <= BUTTON_R


def direct_press_touches(base, b):
    end = stop_point(base, (b["x"], b["y"]))
    return math.hypot(end[0] - b["x"], end[1] - b["y"]) <= BASE_R + BUTTON_R - 0.005


def held(o):
    r, s = o["robot"], o["stick"]
    if r["vacuum"] < 0.5:
        return False
    reach = r["arm_joint"] + r["gripper_width"]
    tx, ty = r["x"] + math.cos(r["theta"]) * reach, r["y"] + math.sin(r["theta"]) * reach
    dx = max(s["x"] - tx, 0.0, tx - (s["x"] + s["width"]))
    dy = max(s["y"] - ty, 0.0, ty - (s["y"] + s["height"]))
    return math.hypot(dx, dy) <= r["gripper_width"] + 0.012


class SkillApproach:
    def reset(self, task):
        self.grasps_tried, self.direct_tried, self.hold_tried = set(), set(), set()
        self.left, self.everything, self.decisions = None, False, 0

    def _scene(self, o):
        return (round(o["robot"]["x"], 2), round(o["robot"]["y"], 2), round(o["stick"]["x"], 2), round(o["stick"]["y"], 2))

    def act(self, observation, last_result):
        o = observation["objects"]
        left = sorted(n for n, x in o.items() if n.startswith("button") and not x["pressed"])
        if not left:
            return {"stop": True, "reason": "all buttons are pressed"}
        self.decisions += 1
        if self.decisions > MAX_DECISIONS:
            return {"stop": True, "reason": "decision limit of the program"}
        if self.left is not None and len(left) < self.left:      # progress: old conclusions no longer hold
            self.grasps_tried.clear()
            self.direct_tried.clear()
        self.left = len(left)
        base, stick = (o["robot"]["x"], o["robot"]["y"]), o["stick"]
        near = lambda n: math.hypot(o[n]["x"] - base[0], o[n]["y"] - base[1])  # noqa: E731
        if held(o):
            off = (stick["x"] + stick["width"] - base[0], stick["y"] + stick["height"] - base[1])
            c = [n for n in left if n not in self.hold_tried and (self.everything or stick_press_touches(base, off, stick, o[n]))]
            if c:
                n = min(c, key=near)
                self.hold_tried.add(n)
                return {"skill": "stick_press_button", "objects": ["robot", "stick", n], "params": [0.0]}
            self.hold_tried.clear()
            return {"skill": "place_stick", "objects": ["robot", "stick"], "params": [0.0]}
        sig = self._scene(o)
        c = [n for n in left if (n, sig) not in self.direct_tried and (self.everything or direct_press_touches(base, o[n]))]
        if c:
            n = min(c, key=near)
            self.direct_tried.add((n, sig))
            return {"skill": "robot_press_button", "objects": ["robot", n], "params": [0.0]}
        best, cover = None, 0
        for g in sorted(GRASPS):
            if g in self.grasps_tried:
                continue
            off = GRASPS[g]["off"]
            stand = (stick["x"] + stick["width"] - off[0], stick["y"] + stick["height"] - off[1])
            if not (REGION["x"][0] - 0.03 <= stand[0] <= REGION["x"][1] + 0.03):
                continue                                      # the base cannot stand there: the pick would not hold
            k = len(left) if self.everything else sum(stick_press_touches(stand, off, stick, o[n]) for n in left)
            if k > cover:
                best, cover = g, k
        if best is not None:
            self.grasps_tried.add(best)
            self.hold_tried.clear()
            return {"skill": "pick_stick", "objects": ["robot", "stick"], "params": list(GRASPS[best]["params"])}
        if not self.everything:                               # predictions exhausted: one pass that tries everything
            self.everything = True
            self.grasps_tried.clear()
            self.direct_tried.clear()
            return self.act(observation, last_result)
        return {"stop": True, "reason": "nothing left to try"}
