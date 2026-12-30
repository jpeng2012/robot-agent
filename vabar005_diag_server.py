#!/usr/bin/env python3
"""VABAR-005 preparation: the VABAR-002 skill server (vabar002_server.py, unchanged) started on a chosen wrench task,
with a stated step budget and, optionally, a generated layout extension. Runs under VABAR's interpreter.

  cd ../external/vabar_study/VABAR && uv run python <this file> serve <log.jsonl> <lo-hi> task=<variant> max_steps=<n> [layout=<name>] [op_timeout_s=60] [whatif_stall_steps=N] [trace_moves=<file>]

  task       wrenches (the official two-model task) | wrenches_level1 (the original 260 mm wrench: retention)
  max_steps  stated on the command line and echoed in the ready line; never changed silently. The official budget of
             `wrenches` is 2400; anything else is a DIAGNOSTIC budget and the ready line says so.
  whatif_stall_steps=N  EXPERIMENT ONLY (what-if for an interface proposal): a move ends when the hand has made no
             progress for N steps, the benchmark's own rule in robot.move_cartesian_until_contact. Arrival tolerances
             are unchanged. The ready line says so; never used for a synthesis agent or a reported task result.
  whatif_speed_scale=S  EXPERIMENT ONLY: every move runs at the servo's own speed limit S in (0, 1].
  trace_moves=<file>    DIAGNOSTIC: the servo's own per-step hand readings of every move are appended to the file.
  layout     official (default): the task document's own episodes. For `wrenches` that is ONE fixed scene for every index.
             jitter: OUR generated extension (vabar005_layouts.py), not a benchmark instance."""
import dataclasses
import json
import sys
from pathlib import Path

OFFICIAL_STEPS = {"wrenches": 2400, "wrenches_level1": 6200}

if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if "=" not in x]
    kw = dict(x.split("=", 1) for x in sys.argv[1:] if "=" in x)
    if len(a) != 3 or a[0] != "serve" or kw.get("task") not in OFFICIAL_STEPS or "max_steps" not in kw:
        sys.exit(__doc__)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import vabar002_server as S
    task, steps, layout = kw["task"], int(kw["max_steps"]), kw.get("layout", "official")
    S.TASK, S.MAX_STEPS = f"tool_hanging/{task}", steps
    import vabar
    vabar.install()
    import robosimstudio_bench.envs.env as E
    from robosimstudio_bench import get_task
    make, made = E.make_env, {}

    def make_env(name, **k):
        spec = get_task(name)
        if layout != "official":
            import vabar005_layouts as L
            spec = dataclasses.replace(spec, episodes=dataclasses.replace(spec.episodes, sampler=L.SAMPLERS[layout]))
        env = make(spec, max_steps=steps, **k)
        made["env"] = env
        return env
    E.make_env = make_env
    real_dumps = json.dumps
    whatif, trace, slow = int(kw.get("whatif_stall_steps", 0)), kw.get("trace_moves"), float(kw.get("whatif_speed_scale", 0))
    speed_file = kw.get("whatif_speed_file")
    if whatif or trace or slow or speed_file:                                      # DIAGNOSTIC ONLY, never the agents' toolset
        from robosimstudio_policy_agent.servo import CartesianServo
        move, measure, cur = CartesianServo.move, CartesianServo._measure, {"s": None}

        def traced_measure(self, arm_name):                  # the servo's own per-step reading of the hand: step, position, quaternion (x, y, z, w)
            pos, quat = measure(self, arm_name)
            if cur["s"] is not None:
                step = getattr(getattr(getattr(getattr(self, "facade", None), "bus", None), "snapshot", None), "step", None)
                cur["s"].append([step] + [round(float(v), 5) for v in pos] + [round(float(v), 5) for v in quat])
            return pos, quat

        def traced_move(self, pose, **k):
            if whatif and not k.get("stop_on_stall"):        # WHAT-IF: the benchmark's own stall ending (as in robot.move_cartesian_until_contact)
                k.update(stop_on_stall=True, stall_steps=whatif)
            if slow:                                         # WHAT-IF: the servo's own Cartesian speed limit (its speed_scale), on every move
                k["speed_scale"] = slow
            if speed_file and Path(speed_file).exists():      # WHAT-IF per move: the client writes the scale for the moves that follow
                v = float(Path(speed_file).read_text() or 1.0)
                if 0.0 < v < 1.0:
                    k["speed_scale"] = v
            cur["s"], res = [], None
            try:
                res = move(self, pose, **k)
                return res
            finally:
                if trace:
                    with open(trace, "a") as fh:
                        fh.write(real_dumps({"pose": pose, "kwargs": {a: b for a, b in k.items() if isinstance(b, (int, float, bool))}, "result": res, "series": cur["s"]}, default=str) + "\n")
                cur["s"] = None
        CartesianServo.move, CartesianServo._measure = traced_move, traced_measure

    def dumps(o, *x, **y):                                   # the ready line also states the budget and the layout source
        if isinstance(o, dict) and o.get("ready") is True:
            o = {**o, "max_steps": steps, "official_max_steps": OFFICIAL_STEPS[task], "budget": "official" if steps == OFFICIAL_STEPS[task] else "diagnostic", "layout": layout, **({"goal_repr": repr(made["env"].doc.goal)[:6000]} if kw.get("dump_goal") else {}), "toolset": "EXPERIMENTAL:" + (f" moves end after {whatif} steps without progress;" if whatif else "") + (f" speed scale {slow}" if slow else "") + (" per-move speed scale from a file" if speed_file else "") if (whatif or slow or speed_file) else "the thirteen tools of VABAR-002, unchanged"}
        return real_dumps(o, *x, **y)
    S.json.dumps = dumps
    S.serve(a[1], a[2], op_timeout_s=float(kw.get("op_timeout_s", 60.0)))
