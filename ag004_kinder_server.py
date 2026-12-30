#!/usr/bin/env python3
"""AG004: StickButton2D at skill level as a black-box server (JSON lines on stdin/stdout; one request, one reply).
Runs under the isolated KinDER interpreter; the agent side never imports KinDER. Same pattern as ag001_bbsim.py.

  <isolated python> ag004_kinder_server.py <first seed> <last seed> <log.jsonl>

Requests: {"cmd": "reset", "buttons": 1|3|5|10, "seed": int} -> observation     only seeds in [first, last] are served
          {"cmd": "observe"} -> observation        {"cmd": "available_actions"} -> [skill signatures]
          {"cmd": "check_action", "action": {...}} -> {"available": false, ...}   the environment has no feasibility check
          {"cmd": "execute_action", "action": {"skill", "objects", "params"}} -> {"status", "steps", "observation"}
          {"cmd": "verify_goal"} -> {"goal_met": bool}
An observation: {"objects": {name: features}, "goal_met", "steps_used", "steps_left", "done"}. Errors: {"error": "<type>: <message>"}."""
import json
import sys
import time
import warnings

warnings.simplefilter("ignore")
import ag003_adapter as A  # noqa: E402

MAX_EPISODE_STEPS = 3000


def main():
    lo, hi, log = int(sys.argv[1]), int(sys.argv[2]), open(sys.argv[3], "a")
    out, sys.stdout = sys.stdout, sys.stderr
    envs, cur = {}, None

    def observe():
        o = cur.observe()
        return {**o, "steps_used": cur.steps, "steps_left": max(0, MAX_EPISODE_STEPS - cur.steps), "done": bool(o["goal_met"] or cur.steps >= MAX_EPISODE_STEPS)}
    out.write(json.dumps({"ready": True, "seeds": [lo, hi]}) + "\n")
    out.flush()
    for line in sys.stdin:
        t0, req = time.time(), None
        try:
            req = json.loads(line)
            cmd = req.get("cmd")
            if cmd == "close":
                break
            if cmd == "reset":
                b, seed = int(req["buttons"]), int(req["seed"])
                if b not in (1, 3, 5, 10) or not lo <= seed <= hi:
                    raise ValueError("unknown task or seed")
                cur = envs.setdefault(b, A.KinderSkillEnv(f"kinder/StickButton2D-b{b}-v0"))
                cur.reset(seed=seed)
                rep = observe()
            elif cur is None:
                raise RuntimeError("no episode: call reset first")
            elif cmd == "observe":
                rep = observe()
            elif cmd == "available_actions":
                rep = {"actions": cur.available_actions()}
            elif cmd == "check_action":
                rep = cur.check_action(req.get("action"))
            elif cmd == "execute_action":
                if cur.verify_goal() or cur.steps >= MAX_EPISODE_STEPS:
                    rep = {"status": "episode_over", "steps": 0, "observation": observe()}
                else:
                    r = cur.execute_action(req.get("action") or {})
                    rep = {**r, "observation": observe()}
            elif cmd == "verify_goal":
                rep = {"goal_met": bool(cur.verify_goal())}
            else:
                raise ValueError(f"unknown command {cmd!r}")
        except Exception as e:  # noqa: BLE001  type and message only: a traceback would show source lines
            rep = {"error": f"{type(e).__name__}: {e}"[:300]}
        log.write(json.dumps({"t": round(time.time(), 3), "req": req if isinstance(req, dict) else None, "status": rep.get("status"), "error": rep.get("error"), "wall_s": round(time.time() - t0, 3), "steps": rep.get("steps")}) + "\n")
        log.flush()
        out.write(json.dumps(rep) + "\n")
        out.flush()


if __name__ == "__main__":
    main()
