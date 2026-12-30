"""VABAR-005 reference program for the fourteen-tool server. HARNESS-SIDE AND PRIVILEGED.

MUST NOT BE SHOWN TO A CODING AGENT. It was written with knowledge of the diagnostics in docs/vabar_005_preparation.md
(how the hand's floor, the loaded settling and the hold behave). Its only use is the readiness check: whether the
exposed tools give enough authority to hang every wrench of a task, named only through the observation's goal contract.

What it does per object of the contract (the strategies below are WITHHELD reference knowledge):
  grasp     a point on the handle near the ring side of the box centre, reachable by the arm on the object's side; the
            hand comes down from above onto a height just over its floor (a measured constant above the table)
  evidence  after the lift, the turn and every loaded move the object's pose in the hand frame is recorded, from the
            observation alone. Only an object that is clearly lost (left behind, or far from where it was held) sends
            the program back to the grasp: a fixed small slip limit proved task-specific (it failed on the original wrench)
  carry     turned where it was lifted and carried at HALF speed (the optional speed of move_arm_until_stall);
            corrections are added to the last command, so the hand's constant loaded offset is absorbed; the observed
            ring centre is steered onto the hook's axis
  hang      push along the hook at FULL speed, set the ring down until the evaluator's force reading meets the task's
            threshold, let go, retreat, go home; at the end wait for the evaluator"""
import math

LOST_M, TRIES, FLOOR_ABOVE_TABLE, SLOW = 0.03, 2, 0.0185, 0.5   # "lost" is gross: 3 cm in the hand. Slip values are recorded as evidence, not thresholded
SIDE = [0.70711, 0.0, 0.70711, 0.0]                           # approach along +x


def qmul(a, b):
    return [a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3], a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
            a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1], a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]]


def pose(o, name):
    v = o["objects"][name]
    return [v[k] for k in ("x", "y", "z", "qw", "qx", "qy", "qz")]


def in_hand(hand, obj):
    qi = [hand[3], -hand[4], -hand[5], -hand[6]]
    return qmul(qmul(qi, [0.0] + [a - b for a, b in zip(obj[:3], hand[:3])]), hand[3:7])[1:], qmul(qi, obj[3:7])


def hold_change(hand0, obj0, hand1, obj1):
    """How far the object moved in the hand between two observations (metres, degrees)."""
    (p0, q0), (p1, q1) = in_hand(hand0, obj0), in_hand(hand1, obj1)
    n = math.sqrt(sum(a * a for a in q0)) * math.sqrt(sum(a * a for a in q1))
    return math.dist(p0, p1), math.degrees(2.0 * math.acos(min(1.0, abs(sum(a * b for a, b in zip(q0, q1))) / n)))


class SkillApproach:
    def __init__(self, slow=SLOW, set_down=1):
        self.slow, self.set_down = float(slow), int(set_down)

    def reset(self, task):
        self.gen, self.log, self.o = self.plan(task), [], task
        self.next = next(self.gen)

    def act(self, observation, last_result):
        if last_result is not None:
            self.o = observation
            try:
                self.next = self.gen.send(last_result)
            except StopIteration:
                self.next = {"stop": True, "reason": "sequence finished"}
        return self.next

    # ---- the sequence, written as a generator: `r = yield action`
    def do(self, skill, objs, ps):
        r = yield {"skill": skill, "objects": list(objs), "params": [float(p) for p in ps]}
        return r

    def note(self, obj, event, **kw):
        self.log.append({"object": obj, "event": event, "steps_used": self.o.get("steps_used"), **kw})

    def plan(self, o):
        for item in o["goal"]:
            done = False
            for attempt in range(TRIES):
                done = yield from self.hang(item, attempt)
                if done or self.o.get("done"):
                    break
            self.note(item["object"], "object finished", hung_by_the_program_s_reading=done)
            if self.o.get("done"):
                return
        for _ in range(60):
            if self.o.get("done"):
                return
            yield from self.do("wait", [], [10])

    def hang(self, item, attempt):
        w, o = item["object"], self.o
        ring, axis = o["features"][item["feature"]]["center"], o["features"][item["fixture_feature"]]["axis"]
        inner = o["features"][item["feature"]]["inner_r"]
        tip, base = sorted(axis, key=lambda p: p[0])
        arm = "arm0" if ring[1] >= 0 else "arm1"
        box = (yield from self.do("query_obb", [w], []))["result"]
        c = box["obb"]["center"]
        hx, hy = c["x"] - ring[0], c["y"] - ring[1]
        hn = math.hypot(hx, hy)
        if abs(ring[2] - box["bottom_z"]) > 0.03 or hn < 0.02:                                    # not lying on the table: this program cannot recover it
            self.note(w, "not on the table", ring=ring)
            return False
        heading = (math.degrees(math.atan2(hy, hx)) + 90.0 + 180.0) % 360.0 - 180.0
        q = (yield from self.do("query_grasp_frame", [arm], [heading]))["result"]["rotation"]
        down = [q["w"], q["x"], q["y"], q["z"]]
        first, d = (0.05 if 0.8 * hn < 0.07 else 0.8 * hn), None                                  # 5 cm from the ring on the short wrenches, 0.8 of the way to the box centre on a long one
        for k in range(8):                                                                        # nearest reachable point from there outwards
            cand = first + 0.015 * k
            if cand > hn + box["obb"]["extent"]["x"] - 0.03:
                break
            g = [ring[0] + cand * hx / hn, ring[1] + cand * hy / hn]
            ik = (yield from self.do("query_ik", [arm], g + [box["bottom_z"] + 0.03] + down)).get("result") or {}
            if ik.get("success") and ik.get("within_servo_tolerance", True):
                d = cand
                break
        if d is None:
            self.note(w, "no reachable grasp point")
            return False
        z_grasp, z_lift = box["bottom_z"] + FLOOR_ABOVE_TABLE, box["bottom_z"] + 0.172
        yield from self.do("set_gripper", [arm], [0.08])
        yield from self.do("move_arm", [arm], g + [box["bottom_z"] + 0.072] + down)
        yield from self.do("move_arm", [arm], g + [z_grasp] + down)                                 # from above: lands within about a millimetre of the height
        z_close = self.o["objects"][arm]["z"]
        yield from self.do("set_gripper", [arm], [0.0])
        h0, b0, z0 = pose(self.o, arm), pose(self.o, w), self.o["objects"][w]["z"]
        self.note(w, "grasp", attempt=attempt, arm=arm, d=round(d, 4), hand_above_table_mm=round(1000 * (z_close - box["bottom_z"]), 1), jaw=self.o["objects"][arm]["gripper_position"])

        def held(tag):
            mm, deg = hold_change(h0, b0, pose(self.o, arm), pose(self.o, w))
            up = self.o["objects"][w]["z"] - z0
            ok = mm <= LOST_M and up > 0.05
            self.note(w, "hold " + tag, in_hand_mm=round(1000 * mm, 1), in_hand_deg=round(deg, 1), raised_m=round(up, 3), jaw=self.o["objects"][arm]["gripper_position"], ok=ok)
            return ok

        def stall(tag, ps, speed=None):
            r = yield from self.do("move_arm_until_stall", [arm], list(ps) + ([speed] if speed else []))
            res = r.get("result") or {}
            self.note(w, "move " + tag, status=r.get("status"), outcome=res.get("outcome"), error_mm=round(1000 * res["position_error_m"], 1) if "position_error_m" in res else None, steps=r.get("steps"), speed=speed)
            return r

        def give_up():
            yield from self.do("set_gripper", [arm], [0.08])
            yield from self.do("go_home", [arm], [])
            return False
        yield from self.do("move_arm", [arm], g + [z_lift] + down)
        if not held("after lift"):
            return (yield from give_up())
        yield from stall("turn", g + [z_lift + 0.05] + SIDE, self.slow)                              # turned where it was lifted
        if not held("after turn"):
            return (yield from give_up())
        pre = [tip[0] - 0.03, tip[1], tip[2] + 0.002]
        cmd = [pre[0] - 0.017, pre[1], pre[2] - d]
        yield from stall("carry", cmd + SIDE, self.slow)
        for i in range(3):
            if not held(f"after carry {i}"):
                return (yield from give_up())
            e = [a - b for a, b in zip(pre, self.o["features"][item["feature"]]["center"])]
            if i == 2 or max(abs(e[1]), abs(e[2])) <= 0.003:
                break
            cmd = [a + b for a, b in zip(cmd, e)]                                                  # relative to the last command: absorbs the loaded offset
            yield from stall(f"correct {i + 1}", cmd + SIDE, self.slow)
        e = [a - b for a, b in zip(pre, self.o["features"][item["feature"]]["center"])]
        cmd = [cmd[0] + 0.055, cmd[1] + e[1], cmd[2] + e[2]]
        yield from stall("push", cmd + SIDE)                                                        # full speed: past the tip before the loaded hand dips
        rp = self.o["features"][item["feature"]]["center"]
        on = tip[0] < rp[0] < base[0] and math.hypot(rp[1] - tip[1], rp[2] - tip[2]) < inner
        held("after push")
        self.note(w, "push", ring=[round(v, 4) for v in rp], on_shank=on)
        if not on:
            yield from stall("back off", [cmd[0] - 0.10, cmd[1], cmd[2]] + SIDE)
            return (yield from give_up())
        force = next((r for r in item["requirements"] if r["relation"] == "contact-force"), None)
        for i in range(4 if (self.set_down and force) else 0):                                      # set the ring down by the evaluator's own force reading
            if (self.o.get("goal_feedback") or {}).get(force["feedback"][0], 0.0) >= force["value"]:
                break
            cmd = [cmd[0], cmd[1], cmd[2] - 0.003]
            yield from stall(f"set down {i + 1}", cmd + SIDE)
        yield from self.do("set_gripper", [arm], [0.08])
        hand = pose(self.o, arm)
        yield from self.do("move_arm", [arm], [hand[0] - 0.06, hand[1], hand[2]] + SIDE)
        yield from self.do("go_home", [arm], [])
        return True
