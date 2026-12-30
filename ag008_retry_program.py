# AG008: the simplest deployable conventional policy for DynPushPullHook2D at skill level, written by the assistant
# (source-informed; NOT a human-engineering baseline, NOT generated). Standard library only.
# It repeats the baseline's own sequence with varied parameters: take hold of the hook if it is not held, bring the hook
# to the block, pull down; look at the scene; try again with the next parameter setting. No model of contact.
# THIS FILE MUST NOT BE SHOWN TO A CODING AGENT in an experiment that measures independent discovery.
import math

ARMS = [0.1, 0.3, 0.5, 0.2, 0.7, 0.4]
THETAS = [math.pi / 2, 1.05, 2.09, 1.3, 1.8]  # 1.05 and 2.09: just inside the declared range (pi/3 .. 2pi/3 as rounded by the adapter)


class SkillApproach:
    def reset(self, task):
        self.k, self.phase, self.grasp_tries = 0, "grasp", 0

    def act(self, observation, last_result):
        o = observation["objects"]
        if o["target_block"].get("on_goal"):
            return {"stop": True, "reason": "the block is on the goal"}
        held = o["hook"]["held"] > 0.5
        if not held:
            self.grasp_tries += 1
            self.phase = "prehook"
            return {"skill": "grasp_hook", "objects": ["robot", "hook"], "params": [ARMS[self.grasp_tries % len(ARMS)]]}
        if self.phase != "pull":
            self.phase = "pull"
            self.k += 1
            return {"skill": "prehook", "objects": ["robot", "hook", "target_block"], "params": [THETAS[self.k % len(THETAS)], -0.05 if self.k % 2 else 0.0, -0.05 if (self.k // 2) % 2 else 0.0]}
        self.phase = "prehook"
        return {"skill": "hookdown", "objects": ["robot"], "params": [0.0]}
