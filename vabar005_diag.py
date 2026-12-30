#!/usr/bin/env python3
"""VABAR-005 preparation: targeted diagnostics of wrench hanging through the thirteen exposed tools (zero API).

HARNESS-SIDE AND PRIVILEGED. This file holds measured solution parameters (grasp heights, grasp points, carry poses).
It is never shown to a synthesis agent, like the witness of VABAR-002.

  uv run python vabar005_diag.py floor                      how low the hand goes: commanded against achieved pose
  uv run python vabar005_diag.py grasp <task>               grasp height x grasp point: jaws, lift, reorientation
  uv run python vabar005_diag.py loaded                     loaded motion and in-hand object pose through reorientation
  uv run python vabar005_diag.py hang <task> <budget> <n> [layout=official] [whatif_stall_steps=N] [only=<wrench>]
                                                            the reference sequence, n episodes, at a stated step budget
  <task> is wrenches (150 mm and 200 mm) or wrenches_level1 (the original 260 mm wrench)
Records go to traces/vabar005/diag/<name>.jsonl; every server is started by vabar005_diag_server.py, which states the task,
the step budget (official or diagnostic) and the layout source in its ready line."""
import json
import math
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "traces/vabar005/diag"
DOWN, SIDE = [0.0, 0.0, 1.0, 0.0], [0.70711, 0.0, 0.70711, 0.0]        # top-down with the jaws closing along y; approach along +x
DIAG_STEPS = 20000                                                    # diagnostic budget: single phases are studied, not the task


class Server:
    def __init__(self, name, task, max_steps, layout="official", ranges="0-99", **extra):
        env = {k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC_") and k != "VIRTUAL_ENV"}
        OUT.mkdir(parents=True, exist_ok=True)
        log = OUT / f"{name}_server.jsonl"
        self.p = subprocess.Popen(["/home/user/miniconda3/bin/uv", "run", "python", str(ROOT / "vabar005_diag_server.py"), "serve", str(log), ranges, f"task={task}", f"max_steps={max_steps}", f"layout={layout}"] + [f"{k}={v}" for k, v in extra.items()],
                                  cwd=str(ROOT.parent / "external/vabar_study/VABAR"), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(str(log) + ".stderr", "a"), text=True, env=env)
        self.ready = json.loads(self.p.stdout.readline())

    def call(self, cmd, **kw):
        self.p.stdin.write(json.dumps({"cmd": cmd, **kw}) + "\n")
        self.p.stdin.flush()
        return json.loads(self.p.stdout.readline())

    def reset(self, seed=0):
        return self.call("reset", family="wrench", size=1, seed=seed)

    def do(self, skill, objs=(), params=()):
        return self.call("execute_action", action={"skill": skill, "objects": list(objs), "params": [float(p) for p in params]})

    def close(self):
        try:
            self.call("close")
            self.p.wait(timeout=60)
        except Exception:  # noqa: BLE001
            self.p.kill()


def snap(o, arm, w):
    v, t = o["objects"][arm], o["objects"][w]
    return {"arm": [round(v[k], 4) for k in ("x", "y", "z")], "jaw": v["gripper_position"], "ring": o["features"][w + ".ring"]["center"], "body": [t[k] for k in ("x", "y", "z", "qw", "qx", "qy", "qz")], "steps_used": o["steps_used"]}


def tools_of(o):
    return [k for k, v in o["objects"].items() if v["type"] == "tool"]


def floor():
    """Commanded against achieved hand height over bare table and over a handle, jaws open and closed, both motion skills."""
    s, out = Server("floor", "wrenches", DIAG_STEPS), open(OUT / "floor.jsonl", "a")
    try:
        s.reset(0)
        for x, y, width, skill in ((0.55, 0.05, 0.08, "move_arm"), (0.55, 0.05, 0.0, "move_arm"), (0.45, 0.05, 0.08, "move_arm"), (0.55, 0.14, 0.08, "move_arm"), (0.55, 0.05, 0.08, "move_arm_linear")):
            s.do("set_gripper", ["arm0"], [width])
            s.do("move_arm", ["arm0"], [x, y, 0.86] + DOWN)
            for z in (0.78, 0.76, 0.75, 0.745, 0.74, 0.735, 0.73):
                r = s.do(skill, ["arm0"], [x, y, z] + DOWN)
                rec = {"x": x, "y": y, "jaw_width": width, "skill": skill, "z_cmd": z, "z": r["observation"]["objects"]["arm0"]["z"], "steps": r["steps"], "result": r.get("result")}
                out.write(json.dumps(rec) + "\n")
                print(rec, flush=True)
    finally:
        s.close()


def grasp(task):
    """Close at three commanded heights and several points along the handle, lift, turn to the threading orientation."""
    s, out = Server(f"grasp_{task}", task, DIAG_STEPS), open(OUT / f"grasp_{task}.jsonl", "a")
    try:
        o = s.reset(0)
        for w in tools_of(o):
            ring, body = o["features"][w + ".ring"]["center"], o["objects"][w]
            box = s.do("query_obb", [w])["result"]["obb"]
            end = math.hypot(box["center"]["x"] - ring[0], box["center"]["y"] - ring[1]) + box["extent"]["x"]       # ring centre to the handle's end
            arm = "arm0" if ring[1] >= 0 else "arm1"
            for d in sorted({0.03, 0.06, 0.09, round(0.5 * end, 3), round(0.8 * end, 3)}):
                for z in (0.750, 0.7465, 0.742):
                    o = s.reset(0)
                    x, y, rec = ring[0] - d, ring[1], {"task": task, "wrench": w, "category": body.get("category"), "arm": arm, "d": d, "handle_end": round(end, 4), "z_cmd": z, "log": []}

                    def do(name, skill, objs, ps):
                        r = s.do(skill, objs, ps)
                        q = s.do("query_grasp", [arm, w])
                        rec["log"].append({"name": name, "status": r["status"], "reason": r.get("reason"), "steps": r["steps"], "result": r.get("result") if skill.startswith("move") else None, "held": (q.get("result") or {}).get("held"), **snap(r["observation"], arm, w)})
                    do("open", "set_gripper", [arm], [0.08])
                    do("above", "move_arm", [arm], [x, y, 0.86] + DOWN)
                    do("descend", "move_arm", [arm], [x, y, z] + DOWN)
                    do("close", "set_gripper", [arm], [0.0])
                    do("wait", "wait", [], [20])
                    do("lift", "move_arm", [arm], [x, y, 0.90] + DOWN)
                    do("wait2", "wait", [], [20])
                    do("turn", "move_arm", [arm], [x, y, 0.95] + SIDE)
                    do("wait3", "wait", [], [20])
                    out.write(json.dumps(rec) + "\n")
                    out.flush()
                    L = {e["name"]: e for e in rec["log"]}
                    print(w, "d", d, "z", z, "| descend", L["descend"]["arm"][2], L["descend"]["steps"], "| jaw", round(L["wait"]["jaw"], 3), "| lifted", L["wait2"]["ring"][2] - ring[2] > 0.05,
                          "| turn", L["turn"]["steps"], (L["turn"]["result"] or {}).get("remaining_distance"), "ring", [round(v, 3) for v in L["wait3"]["ring"]], flush=True)
    finally:
        s.close()


def qmul(a, b):                                  # quaternions as (w, x, y, z)
    return [a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3], a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
            a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1], a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]]


def in_hand(hand, obj):
    """An object's pose in the hand's frame, from two world poses (x, y, z, qw, qx, qy, qz): position and quaternion."""
    qi = [hand[3], -hand[4], -hand[5], -hand[6]]
    v = [0.0] + [o - h for o, h in zip(obj[:3], hand[:3])]
    return qmul(qmul(qi, v), hand[3:7])[1:], qmul(qi, obj[3:7])


def hold_change(hand0, obj0, hand1, obj1):
    """How far the object moved IN THE HAND between two observations: (metres, degrees). A rigidly held object gives
    (0, 0) whatever the hand did in between; no simulator grasp query is involved."""
    (p0, q0), (p1, q1) = in_hand(hand0, obj0), in_hand(hand1, obj1)
    dot = min(1.0, abs(sum(a * b for a, b in zip(q0, q1))))
    return math.dist(p0, p1), math.degrees(2.0 * math.acos(dot))


def loaded(task="wrenches"):
    """Loaded motion and hold: grasp at several points, lift, turn to the threading orientation, hold for 300 steps,
    then small commanded moves. Per-step hand readings of every move go to the moves file; the object's pose in the
    hand, the jaw reading and the simulator's grasp query are recorded after every operation. d = None is the same
    sequence with an empty closed hand (the unloaded baseline)."""
    name = f"loaded_{task}"
    s, out = Server(name, task, DIAG_STEPS, trace_moves=OUT / f"{name}_moves.jsonl"), open(OUT / f"{name}.jsonl", "a")
    try:
        o = s.reset(0)
        for w in tools_of(o):
            ring = o["features"][w + ".ring"]["center"]
            arm = "arm0" if ring[1] >= 0 else "arm1"
            for d in (None, 0.03, 0.05, 0.07, 0.09):
                s.reset(0)
                x, y = (ring[0] - d, ring[1]) if d else (ring[0] - 0.05, ring[1] * 0.4)       # the empty hand closes over bare table
                rec = {"task": task, "wrench": w, "arm": arm, "d": d, "log": []}

                def do(name, skill, objs, ps):
                    r = s.do(skill, objs, ps)
                    ob, q = r["observation"], s.do("query_grasp", [arm, w])
                    rec["log"].append({"name": name, "skill": skill, "params": [round(float(p), 4) for p in ps], "status": r["status"], "steps": r["steps"], "result": r.get("result") if skill.startswith("move") else None,
                                       "query_grasp_held": (q.get("result") or {}).get("held"), "hand": [ob["objects"][arm][k] for k in ("x", "y", "z", "qw", "qx", "qy", "qz")], "jaw": ob["objects"][arm]["gripper_position"],
                                       "body": [ob["objects"][w][k] for k in ("x", "y", "z", "qw", "qx", "qy", "qz")], "ring": ob["features"][w + ".ring"]["center"]})
                do("open", "set_gripper", [arm], [0.08])
                do("above", "move_arm", [arm], [x, y, 0.80] + DOWN)
                do("descend", "move_arm", [arm], [x, y, 0.7465] + DOWN)
                do("close", "set_gripper", [arm], [0.0])
                do("lift", "move_arm", [arm], [x, y, 0.90] + DOWN)
                c = [0.72, 0.4 * ring[1], 1.05]
                do("turn", "move_arm", [arm], c + SIDE)
                for i in range(5):
                    do(f"hold{i + 1}", "wait", [], [60])
                do("up", "move_arm", [arm], [c[0], c[1], c[2] + 0.02] + SIDE)
                do("forward", "move_arm", [arm], [c[0] + 0.05, c[1], c[2] + 0.02] + SIDE)
                do("hold6", "wait", [], [60])
                out.write(json.dumps(rec) + "\n")
                out.flush()
                L = {e["name"]: e for e in rec["log"]}
                ch = {k: [round(1000 * hold_change(L["lift"]["hand"], L["lift"]["body"], L[k]["hand"], L[k]["body"])[0], 1), round(hold_change(L["lift"]["hand"], L["lift"]["body"], L[k]["hand"], L[k]["body"])[1], 1)] for k in ("turn", "hold5", "up", "hold6")}
                print(w, "d", d, "lifted", L["lift"]["ring"][2] - ring[2] > 0.05, "| in-hand change since lift (mm, deg)", ch, "| turn", L["turn"]["steps"], L["turn"]["result"], "| query_grasp", [L[k]["query_grasp_held"] for k in ("lift", "turn", "hold6")], flush=True)
    finally:
        s.close()


def sub(a, b):
    return [x - y for x, y in zip(a, b)]


def hang(task, budget, n, layout="official", whatif_stall_steps=0, only=None, d=0.05, name=None, turn_first=0, whatif_speed_scale=0, first=0, pre_dz=0.002, slow_carry=0, lower=0):
    """The reference sequence for every wrench of the task in turn: grasp between the ring and the centre of mass just
    above the hand's floor, lift, carry in the threading orientation steering the observed ring centre onto the hook's
    axis, push on, let go, retreat, go home; then wait for the evaluator. Phase-by-phase steps and true state are kept."""
    budget, n, whatif, d, turn_first = int(budget), int(n), int(whatif_stall_steps), float(d), int(turn_first)
    name = name or f"hang_{task}_{budget}_{layout}" + (f"_whatif{whatif}" if whatif else "") + (f"_{only}" if only else "") + (f"_d{d:g}" if d != 0.05 else "") + ("_turnfirst" if turn_first else "") + (f"_speed{whatif_speed_scale}" if float(whatif_speed_scale) else "")
    s, out = Server(name, task, budget, layout, "0-99999", trace_moves=OUT / f"{name}_moves.jsonl", **({"whatif_stall_steps": whatif} if whatif else {}), **({"whatif_speed_scale": whatif_speed_scale} if float(whatif_speed_scale) else {}), **({"whatif_speed_file": OUT / f"{name}_speed.txt"} if float(slow_carry) else {})), open(OUT / f"{name}.jsonl", "a")
    print(s.ready, flush=True)
    speed_file = OUT / f"{name}_speed.txt"

    def speed(v):                                             # what-if: the scale of the moves that follow (1 = the interface's own speed)
        if float(slow_carry):
            speed_file.write_text(str(v))
    speed(1.0)
    try:
        for seed in range(int(first), int(first) + n):
            o = s.reset(seed)
            rec = {"task": task, "seed": seed, "ready": s.ready, "phases": [], "wrenches": {}}
            hooks = {k: v["axis"] for k, v in o["features"].items() if "axis" in v}

            def do(w, phase, skill, objs, ps):
                r = s.do(skill, objs, ps)
                ob = r["observation"]
                rec["phases"].append({"wrench": w, "phase": phase, "skill": skill, "params": [round(float(p), 4) for p in ps], "status": r["status"], "reason": r.get("reason"), "steps": r["steps"], "remaining": (r.get("result") or {}).get("remaining_distance") if skill.startswith("move") else None,
                                      "steps_used": ob.get("steps_used"), "ring": (ob.get("features") or {}).get(f"{w}.ring", {}).get("center") if w else None, "body": [ob["objects"][w][k] for k in ("x", "y", "z", "qw", "qx", "qy", "qz")] if w and ob.get("objects") else None, "arm": {a: [round(ob["objects"][a][k], 4) for k in ("x", "y", "z", "gripper_position", "qw", "qx", "qy", "qz")] for a in ("arm0", "arm1")} if ob.get("objects") else None,
                                      "feedback": ob.get("goal_feedback"), "goal_met": ob.get("goal_met"), "done": ob.get("done")})
                return ob
            for w in [x for x in tools_of(o) if only in (None, x)]:
                ring = o["features"][w + ".ring"]["center"]
                box = s.do("query_obb", [w])["result"]
                c = box["obb"]["center"]
                hx, hy = c["x"] - ring[0], c["y"] - ring[1]
                hn = math.hypot(hx, hy)
                g = [ring[0] + d * hx / hn, ring[1] + d * hy / hn]                                      # on the handle, d from the ring centre
                heading = math.degrees(math.atan2(hy, hx)) + 90.0                                       # jaws close across the handle
                q = s.do("query_grasp_frame", ["arm0"], [(heading + 180.0) % 360.0 - 180.0])["result"]["rotation"]
                down = [q["w"], q["x"], q["y"], q["z"]]
                arm = "arm0" if ring[1] >= 0 else "arm1"
                axis = min(hooks.values(), key=lambda ax: abs(0.5 * (ax[0][1] + ax[1][1]) - ring[1]))   # the hook on this wrench's side
                tip, base = sorted(axis, key=lambda p: p[0])
                z_grasp = box["bottom_z"] + 0.0185                                                      # 2 mm above the hand's floor (floor = table + 16.6 mm, measured)
                do(w, "open", "set_gripper", [arm], [0.08])
                do(w, "above", "move_arm", [arm], g + [0.80] + down)
                do(w, "descend", "move_arm", [arm], g + [z_grasp] + down)
                do(w, "close", "set_gripper", [arm], [0.0])
                ob = do(w, "lift", "move_arm", [arm], g + [0.90] + down)
                lifted = ob["features"][w + ".ring"]["center"][2] - ring[2] > 0.05
                pre = [tip[0] - 0.03, tip[1], tip[2] + float(pre_dz)]                                           # where the ring centre should be before the push
                speed(float(slow_carry) or 1.0)                                                      # the turn, the carry and the corrections
                if turn_first:                                                                          # reorient where the wrench was lifted, before any transport
                    do(w, "turn", "move_arm", [arm], g + [0.95] + SIDE)
                cmd = sub(pre, [0.017, 0.0, d])                                                         # predicted ring offset in the turned hand
                ob = do(w, "carry", "move_arm", [arm], cmd + SIDE)
                for i in range(2):                                                                      # steer the observed ring centre. The correction is added to the
                    e = sub(pre, ob["features"][w + ".ring"]["center"])                                 # last COMMAND, not to the achieved pose: a loaded hand settles below
                    if max(abs(e[1]), abs(e[2])) <= 0.003:                                              # its command by a constant amount, which this absorbs
                        break
                    cmd = [cmd[0] + e[0], cmd[1] + e[1], cmd[2] + e[2]]
                    ob = do(w, f"correct{i + 1}", "move_arm", [arm], cmd + SIDE)
                e = sub(pre, ob["features"][w + ".ring"]["center"])
                cmd = [cmd[0] + 0.055, cmd[1] + e[1], cmd[2] + e[2]]
                speed(1.0)                                                                              # the push and everything after it at the interface's own speed
                ob = do(w, "push", "move_arm", [arm], cmd + SIDE)
                ringp = ob["features"][w + ".ring"]["center"]
                threaded = tip[0] < ringp[0] < base[0] and math.hypot(ringp[1] - tip[1], ringp[2] - tip[2]) < o["features"][w + ".ring"]["inner_r"]   # the shank (along x here) passes inside the ring
                if int(lower) and threaded:                                                             # set the ring down on the shank before letting go, by the evaluator's force reading
                    fkey = next((k for k, v in ob["goal_feedback"].items() if k.endswith(".force") and ob["goal_feedback"].get(k.rsplit(".", 2)[0] + ".0.encloses") is True and v < 0.2), None)
                    for _ in range(4):
                        if fkey is None or ob["goal_feedback"].get(fkey, 0.0) >= 0.2:
                            break
                        cmd = [cmd[0], cmd[1], cmd[2] - 0.003]
                        ob = do(w, "lower", "move_arm", [arm], cmd + SIDE)
                do(w, "release", "set_gripper", [arm], [0.08])
                hand = [ob["objects"][arm][k] for k in ("x", "y", "z")]
                do(w, "retreat", "move_arm", [arm], [hand[0] - 0.06, hand[1], hand[2]] + SIDE)
                ob = do(w, "home", "go_home", [arm], [])
                rec["wrenches"][w] = {"arm": arm, "d": d, "z_grasp": round(z_grasp, 4), "lifted": lifted, "ring_on_shank_after_push": threaded, "steps_used_after": ob.get("steps_used")}
                if ob.get("done"):
                    break
            settle = []
            while not ob.get("done") and len(settle) < 60:                                              # watch the evaluator in 10-step waits
                ob = do(None, "settle", "wait", [], [10])
                settle.append({"steps_used": ob["steps_used"], **{k: v for k, v in ob["goal_feedback"].items() if k.split(".")[-1] in ("speed", "encloses", "force", "distance") or k.startswith("held") or k.startswith("hold")}})
            rec.update(goal_met=bool(ob.get("goal_met")), steps_used=ob.get("steps_used"), settle=settle)
            out.write(json.dumps(rec) + "\n")
            out.flush()
            per = {}
            for p in rec["phases"]:
                if p["wrench"]:
                    per.setdefault(p["wrench"], []).append(f"{p['phase']}:{p['steps']}")
            print(seed, "goal_met", rec["goal_met"], "steps", rec["steps_used"], rec["wrenches"], per, flush=True)
    finally:
        s.close()


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if "=" not in x]
    kw = dict(x.split("=", 1) for x in sys.argv[1:] if "=" in x)
    if a == ["floor"]:
        floor()
    elif len(a) == 2 and a[0] == "grasp":
        grasp(a[1])
    elif a == ["loaded"]:
        loaded()
    elif len(a) == 4 and a[0] == "hang":
        hang(a[1], a[2], a[3], **kw)
    else:
        sys.exit(__doc__)
