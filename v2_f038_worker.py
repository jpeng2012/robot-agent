#!/usr/bin/env python3
"""F038 simulator side (simulator environment's Python).

  Part B (grasp-selector data and tests; execution policy = a frozen checkpoint)
  python v2_f038_worker.py survey <out.jsonl> <first_seed> <n> <K>           reset-time measurements and geometric chain checks, both faces x K destinations (no rollout)
  python v2_f038_worker.py survey_tasks <tasks.json> <out.jsonl>             the same for listed tasks (their own destination)
  python v2_f038_worker.py scripted <tasks.json> <out.jsonl> [first n]       scripted Skill A -> scripted Skill B on each face (labels)
  python v2_f038_worker.py policy <model> <tasks.json> <out.jsonl> [first n] [trial=<t>]   learned Skill A -> learned Skill B on each listed face, direct

  Part A (the frozen evaluation harnesses of F035-F037 with another checkpoint; outputs under traces/v2/f038)
  python v2_f038_worker.py f035 <model> rollout <set> | f028 <set> | stack <e1|e2> | drawer <e1|e2> <first> <n>
  python v2_f038_worker.py f036 <model> <first> <n>
  python v2_f038_worker.py f037 <model> <E1|E2> <first> <n>

A task is {"id", "seed", "destination": {"xy", "yaw", "radius_m"}, "faces": [..]}: F028's scene for the seed, the task
goal, and the candidate grasp faces to run. Privileged simulator state is used by the harness only."""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import v2_f028_skill as K  # noqa: E402
import v2_f028_worker as W  # noqa: E402
import v2_f035_skill as K35  # noqa: E402
import v2_f035_worker as X35  # noqa: E402
import v2_f036_worker as X36  # noqa: E402
import v2_f037_worker as X37  # noqa: E402
import v2_f038_study as P  # noqa: E402

_yaw = X35._yaw


def scene_for(seed, dest=None):
    scene = X36._scene(seed)
    if dest is not None:
        scene["destination"] = dest
    return scene


def measure(sim):
    """Reset-time measurements a selector may use: arm joints, hand pose, object pose and each candidate's grasp pose."""
    p, R = sim.eef()
    pc, Rc = sim.cube()
    out = {"q": sim.env.sim.data.qpos[sim.qadr].tolist(), "eef_pos": p.tolist(), "eef_yaw": _yaw(R), "object_pos": pc.tolist(), "object_yaw": _yaw(Rc), "grasp": {}}
    for face in (0, 1):
        gp, gR = sim.grasp_goal(face)
        out["grasp"][str(face)] = {"pos": gp.tolist(), "yaw": _yaw(gR), "approach": gR[:, 2].tolist()}
    return out


def _plans(sim, dest):
    sim.set_destination(dest, sim.yaw0 + dest["yaw"])
    return {str(face): {k: v for k, v in sim.plan_face(face).items() if k != "steps"} for face in (0, 1)}


def _reset(sim, scene):
    r0 = sim.reset_task(scene)
    sim.yaw0 = _yaw(sim.cube()[1])
    return r0


def survey(out, first, n, k_dest):
    sim, done = X37.SimD(), X35._append(out)
    with open(out, "a") as f:
        for seed in range(first, first + n):
            if seed in done:
                continue
            scene = K35.sample_scene(seed, zone=False)
            scene["carry"] = None
            r0 = _reset(sim, scene)
            rec = {"seed": seed, "valid": r0["valid"], "reset_hash": r0["state_hash"], "default_face": scene["grasp"]["face"]}
            if r0["valid"]:
                rec["reset"] = measure(sim)
                rec["destinations"] = []
                for k in range(k_dest):
                    dest = K35.sample_destination(seed * 100 + k, scene["cube_xy"], zone=bool(k % 2))
                    if dest is not None:
                        rec["destinations"].append({"k": k, "destination": dest, "plans": _plans(sim, dest)})
            f.write(json.dumps(rec, default=float) + "\n")
            f.flush()
    print("survey", first, n, flush=True)


def survey_tasks(tasks, out):
    tasks, done = json.loads(Path(tasks).read_text()), X35._append(out, "id")
    sim = X37.SimD()
    with open(out, "a") as f:
        for t in tasks:
            if t["id"] in done:
                continue
            r0 = _reset(sim, scene_for(t["seed"], t["destination"]))
            rec = {"id": t["id"], "seed": t["seed"], "valid": r0["valid"], "reset_hash": r0["state_hash"], "destination": t["destination"]}
            if r0["valid"]:
                rec.update({"reset": measure(sim), "plans": _plans(sim, t["destination"])})
            f.write(json.dumps(rec, default=float) + "\n")
            f.flush()
    print("survey_tasks", len(tasks), flush=True)


def scripted(tasks, out, first=0, n=None):
    """Scripted labels per candidate: stable grasp (immediate), scripted placement (downstream), which joint ran out."""
    tasks, done = json.loads(Path(tasks).read_text())[first:None if n is None else first + n], X35._append(out, "id")
    sim = X37.SimD()
    with open(out, "a") as f:
        for t in tasks:
            if t["id"] in done:
                continue
            scene, rec = scene_for(t["seed"], t["destination"]), {"id": t["id"], "seed": t["seed"], "faces": {}}
            for face in t["faces"]:
                r0 = _reset(sim, scene)
                x = {"valid": r0["valid"], "reset_hash": r0["state_hash"]}
                if r0["valid"]:
                    sim.begin_grasp(face)
                    a, _ = sim.run_grasp(W.expert(sim))
                    x["skill_a"] = a
                    if a["stable_grasp"]:
                        sim.begin_place()
                        o = X36.oracle(sim)
                        lo, hi = np.asarray(o["q_min"]) - sim.jrange[:, 0], sim.jrange[:, 1] - np.asarray(o["q_max"])
                        j = int(np.argmin(np.minimum(lo, hi)))
                        x["skill_b"] = {"success": o["success"], "reason": o["reason"], "steps": o["steps"], "tightest_joint": j + 1, "tightest_limit": "lower" if lo[j] < hi[j] else "upper", "tightest_margin_rad": float(min(lo[j], hi[j]))}
                rec["faces"][str(face)] = x
            f.write(json.dumps(rec, default=float) + "\n")
            f.flush()
    print("scripted", len(tasks), flush=True)


def _direct(sim, pol, scene, seed, face, trial):
    """Learned Skill A on `face`, then learned Skill B directly (F036's handoff), with nothing else in between."""
    r0 = _reset(sim, scene)
    rec = {"reset_hash": r0["state_hash"], "valid": r0["valid"]}
    if not r0["valid"]:
        return rec
    sim.begin_grasp(face)
    pol.start(seed, "reach_to_grasp")
    pol.calls = c0 = P.TRIAL_SEED_STRIDE * trial                        # action-sampling seed = scene seed x 1000 + stride x trial + inference index
    t0 = time.time()
    a, _ = sim.run_grasp(pol)
    a.update({"inferences": pol.calls - c0, "requests_ok": P.requests_ok(pol.sent, "reach_to_grasp")})
    rec["skill_a"] = a
    if a["stable_grasp"]:
        rec["pending_actions_discarded"] = pol.switch("transport_and_place")
        sim.begin_place()
        c1 = pol.calls
        o, _ = sim.run_place(pol)
        rec["b"] = {k: o[k] for k in ("success", "reason", "failure_class", "stop", "steps", "stages", "final_xy_err_m", "final_yaw_err_rad")}
        rec["b"].update({"inferences": pol.calls - c1, "requests_ok": P.requests_ok(pol.sent, "transport_and_place")})
    rec.update({"inference_s": float(np.sum(pol.inference_s)), "wall_s": time.time() - t0})
    return rec


def policy(model, tasks, out, first=0, n=None, trial=0):
    tasks, done = json.loads(Path(tasks).read_text())[first:None if n is None else first + n], X35._append(out, "id")
    sim = X37.SimD()
    pol = X37.Client(ROOT / P.CKPT[model], str(out) + ".server.log")
    with open(out, "a") as f:
        for t in tasks:
            if t["id"] in done:
                continue
            scene = scene_for(t["seed"], t["destination"])
            rec = {"id": t["id"], "seed": t["seed"], "model": model, "trial": trial, "faces": {str(face): _direct(sim, pol, scene, t["seed"], face, trial) for face in t["faces"]}}
            f.write(json.dumps(rec, default=float) + "\n")
            f.flush()
            print(t["id"], {k: v.get("b", {}).get("success") for k, v in rec["faces"].items()}, flush=True)
    pol.close()


# ---------------------------------------------------------------------------------------------------------- Part A
def frozen_eval(kind, model, a):
    """The unchanged evaluation code of F035, F036 or F037 with one more checkpoint name; every output under traces/v2/f038."""
    if kind == "f035":
        X35.P.CKPT.update(P.CKPT)
        X35.P.TRACES = P.TRACES / "f035sets"
        if a[0] == "rollout":
            X35.rollout(model, ROOT / "traces/v2/f035/eval" / f"{a[1]}.json", P.TRACES / "f035sets" / "b" / f"{a[1]}_{model}.jsonl")
        elif a[0] == "f028":
            X35.f028(model, a[1])
        elif a[0] == "stack":
            X35.stack(a[1], model)
        elif a[0] == "drawer":
            X35.drawer(a[1], model, int(a[2]), int(a[3]))
    elif kind == "f036":
        X36.C.CKPT.update(P.CKPT)
        (P.TRACES / "f036main").mkdir(parents=True, exist_ok=True)
        X36.run(model, ROOT / "traces/v2/f036/eval/main.json", P.TRACES / "f036main" / f"main_{model}_{a[0]}.jsonl", int(a[0]), int(a[1]))
    elif kind == "f037":
        X37.S.CKPT.update(P.CKPT)
        (P.TRACES / "f037sets").mkdir(parents=True, exist_ok=True)
        X37.run(model, ROOT / "traces/v2/f037/eval" / f"{a[0]}.json", P.TRACES / "f037sets" / f"{a[0]}_{model}_{a[1]}.jsonl", int(a[1]), int(a[2]))


if __name__ == "__main__":
    cmd, a = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    kw = {k: int(v) for k, v in (x.split("=") for x in a if "=" in x)}
    a = [x for x in a if "=" not in x]
    if cmd == "survey":
        survey(a[0], int(a[1]), int(a[2]), int(a[3]))
    elif cmd == "survey_tasks":
        survey_tasks(a[0], a[1])
    elif cmd == "scripted":
        scripted(a[0], a[1], *map(int, a[2:4]))
    elif cmd == "policy":
        policy(a[0], a[1], a[2], *map(int, a[3:5]), **kw)
    elif cmd in ("f035", "f036", "f037"):
        frozen_eval(cmd, a[0], a[1:])
    else:
        sys.exit(__doc__)
