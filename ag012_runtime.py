#!/usr/bin/env python3
"""Deadline-aware evaluation runtime (zero API; for experiments after AG010).

  server   <isolated python> ag012_runtime.py serve <log.jsonl> <ranges> [op_timeout_s=20]
           the multi-family skill server with an operation timeout: a skill or planner call that blocks longer is
           interrupted inside the server and answered with status "operation_timeout"
  runner   run_episode / run_suite / staged_suite below: per-episode and per-suite wall-clock deadlines, the same for
           regression, private selection and reserve evaluation; ends are task failure ("decision limit", "step budget",
           "program stopped"), "wall-clock timeout", "infrastructure error" and "program error", kept apart"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from robot_agent.deadlines import Deadline, call_with_timeout  # noqa: E402

OP_TIMEOUT_S, EPISODE_S, MAX_DECISIONS_FACTOR, MAX_EPISODE_STEPS = 20.0, 120.0, 12, 3000


def serve(log_path, ranges, op_timeout_s=OP_TIMEOUT_S, families=None):
    """ag006_server.serve with an operation timeout and latency in every reply. `families` lets a test add a stand-in."""
    if families is None:
        import ag006_server as S
        import ag010_server  # noqa: F401  (registers the newer families on S.FAMILIES)
        families = S.FAMILIES
    spans = [tuple(int(x) for x in r.split("-")) for r in ranges.split(",")]
    log, out = open(log_path, "a"), sys.stdout
    sys.stdout = sys.stderr
    envs, cur, task, op = {}, None, None, float(op_timeout_s)

    def observe():
        o = cur.observe()
        return {**o, "family": task[0], "steps_used": cur.steps, "steps_left": max(0, MAX_EPISODE_STEPS - cur.steps), "done": bool(o["goal_met"] or cur.steps >= MAX_EPISODE_STEPS)}
    out.write(json.dumps({"ready": True, "seeds": spans, "families": {k: list(v["sizes"]) for k, v in families.items()}, "op_timeout_s": op}) + "\n")
    out.flush()
    for line in sys.stdin:
        t0, req = time.time(), None
        try:
            req = json.loads(line)
            cmd = req.get("cmd")
            if cmd == "close":
                break
            if cmd == "reset":
                fam, size, seed = str(req["family"]), int(req["size"]), int(req["seed"])
                if fam not in families or size not in families[fam]["sizes"] or not any(lo <= seed <= hi for lo, hi in spans):
                    raise ValueError("unknown task or seed")
                if (fam, size) not in envs:
                    envs[(fam, size)] = families[fam]["make"](size)
                cur = envs[(fam, size)]
                cur.reset(seed=seed)
                task = (fam, size, seed)
                rep = observe()
            elif cur is None:
                raise RuntimeError("no episode: call reset first")
            elif cmd == "observe":
                rep = observe()
            elif cmd == "available_actions":
                rep = {"actions": cur.available_actions()}
            elif cmd == "execute_action":
                if cur.verify_goal() or cur.steps >= MAX_EPISODE_STEPS:
                    rep = {"status": "episode_over", "steps": 0, "observation": observe()}
                else:
                    r, late = call_with_timeout(lambda: cur.execute_action(req.get("action") or {}), min(op, float(req.get("time_left_s", op))))
                    if not late and str(r.get("reason", "")).startswith("OperationTimeout"):          # the adapters catch broad exceptions around a skill and report "failed"
                        late = "operation timeout"
                    rep = {"status": "operation_timeout", "steps": 0, "observation": observe()} if late else {**{k: v for k, v in r.items() if k != "observation"}, "observation": observe()}
            elif cmd == "verify_goal":
                rep = {"goal_met": bool(cur.verify_goal())}
            else:
                raise ValueError(f"unknown command {cmd!r}")
        except Exception as e:  # noqa: BLE001
            rep = {"error": f"{type(e).__name__}: {e}"[:300]}
        rep["wall_s"] = round(time.time() - t0, 3)
        log.write(json.dumps({"t": round(time.time(), 3), "req": req if isinstance(req, dict) else None, "status": rep.get("status"), "error": rep.get("error"), "wall_s": rep["wall_s"], "steps": rep.get("steps")}) + "\n")
        log.flush()
        out.write(json.dumps(rep) + "\n")
        out.flush()


def run_episode(server, session, check, family, size, seed, deadline, episode_s=EPISODE_S):
    """One scored episode of a loaded program session under a wall-clock deadline. `session` has reset(obs) and
    act(obs, last) -> (action, error); `check(action, obs, actions)` is the shape check. Every operation is told how much
    time is left, so the server never runs a skill past the episode's deadline."""
    dl, t0, n0 = deadline.child(episode_s), time.monotonic(), server.calls
    rec = {"family": family, "size": size, "seed": seed, "success": False, "decisions": 0, "skills": 0, "invalid_actions": 0, "operation_timeouts": 0, "operation_s": [], "program_error": None}

    def done(end):
        rec.update(end=end, wall_s=round(time.monotonic() - t0, 2), simulator_requests=server.calls - n0)
        return rec
    if dl.expired():
        return done("wall-clock timeout")
    obs = server.call("reset", family=family, size=size, seed=seed)
    if "error" in obs:
        return done("infrastructure error: " + str(obs["error"])[:120])
    actions, last = server.call("available_actions")["actions"], None
    err = session.reset(obs)
    while err is None:
        if obs["done"]:
            rec["success"] = bool(obs["goal_met"])
            return done("goal" if obs["goal_met"] else "step budget")
        if rec["decisions"] >= MAX_DECISIONS_FACTOR * (size + 2):
            return done("decision limit")
        if dl.expired():
            return done("wall-clock timeout")
        a, err = session.act(obs, last)
        if err is not None:
            break
        rec["decisions"] += 1
        if a.get("stop"):
            return done("program stopped: " + str(a.get("reason"))[:80])
        bad = check(a, obs, actions)
        if bad:
            rec["invalid_actions"] += 1
            last = {"status": "invalid", "reason": bad, "steps": 0, "action": a}
            continue
        r = server.call("execute_action", action={"skill": a["skill"], "objects": a["objects"], "params": a["params"]}, time_left_s=round(dl.left(), 2))
        if "error" in r:
            return done("infrastructure error: " + str(r["error"])[:120])
        rec["skills"] += 1
        rec["operation_s"].append(r.get("wall_s", 0.0))
        rec["operation_timeouts"] += r["status"] == "operation_timeout"
        obs, last = r["observation"], {"status": r["status"], "steps": r["steps"], "action": a, **({"result": r["result"]} if "result" in r else {})}        # a query skill's answer
    rec["program_error"] = str(err)[-200:]
    return done("program error")


def run_suite(server, make_session, check, family, cases, deadline, suite_s, episode_s=EPISODE_S):
    """Score a program on `cases` within `suite_s`. Episodes that could not start before the suite deadline are listed as
    "not run: suite deadline" and count as not completed; they are never dropped."""
    dl, rows = deadline.child(suite_s), []
    for n, s in cases:
        if dl.expired():
            rows.append({"family": family, "size": n, "seed": s, "success": False, "end": "not run: suite deadline", "wall_s": 0.0, "simulator_requests": 0})
            continue
        sess = make_session()
        try:
            rows.append(run_episode(server, sess, check, family, n, s, dl, episode_s))
        finally:
            if hasattr(sess, "close"):
                sess.close()
    return rows


def staged_suite(server, make_session, check, family, smoke, full, deadline, suite_s, episode_s=EPISODE_S, min_smoke=1):
    """A cheap smoke stage first; the larger stage runs only if the smoke stage completes at least `min_smoke` episodes."""
    dl = deadline.child(suite_s)
    a = run_suite(server, make_session, check, family, smoke, dl, suite_s, episode_s)
    if sum(r["success"] for r in a) < min_smoke:
        return {"stage": "smoke only", "smoke": a, "full": None}
    return {"stage": "smoke and full", "smoke": a, "full": run_suite(server, make_session, check, family, full, dl, suite_s, episode_s)}


if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[4:] if "=" in x)
    if len(sys.argv) > 3 and sys.argv[1] == "serve":
        serve(sys.argv[2], sys.argv[3], **kw)
    else:
        sys.exit(__doc__)
