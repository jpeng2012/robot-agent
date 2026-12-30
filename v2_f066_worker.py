#!/usr/bin/env python3
"""V2-F066 simulator side: single-object grasp-then-place (F046's atomic harness: skills, scripted experts, monitor,
candidate selection and policy server unchanged) with a larger object pool, and the takeover collection.

  python v2_f066_worker.py geometry <out.json> <object> [...]                 size and shape class of pool objects
  python v2_f066_worker.py screen   <out.jsonl> <object> <first> <n>          scripted experts only (no policy)
  python v2_f066_worker.py atomic   <out.jsonl> <object> <first> <n> [model=joint_s1000] [trial=0]
                                                                              learned grasp then learned place, evaluator v2-sym
  python v2_f066_worker.py evalset <out_dir> <development|heldout> <object,object,...> [model=<name or checkpoint>] [trial=0]
  python v2_f066_worker.py retention <name> <checkpoint> <b B1|b B2|f028 A_seen|f028 C_heldout_goal|stack|drawer first n>
  python v2_f066_worker.py e2e <out.jsonl> <checkpoint> <first> <n> [rep=0]    F063's controller, evaluator v2-sym, F064's fresh task list
  python v2_f066_worker.py takeover <out_dir> <object> <first> <n> prefix=<policy|expert> [model=joint_s1000]
                                                                              prefix controller up to a sampled switch step, then the scripted
                                                                              expert; the expert's first SEGMENT steps are recorded with cameras

TAKEOVER. For a scene the switch point (skill, step) is a function of the seed only, so the `policy` and the `expert`
prefix of one scene switch at the same point. Up to the switch the prefix controller acts (the frozen policy, or the
scripted expert); from the switch on the scripted expert acts to the end of the task. The expert is the memoryless
feedback law of F028 / F035 evaluated on the observation of the state actually reached; nothing is copied from another
trajectory. Recorded row t = the observation before the expert's action t, exactly as F035's demonstrations.

Scenes: F035's scene for the seed (v2_f045_worker.scene_for) with the destination zone given explicitly.
Privileged simulator state is used by the harness only (request, monitor, verdict), as in F045 / F046."""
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
import v2_f046_worker as M  # noqa: E402
import v2_f065_evaluator as E  # noqa: E402

Wk, V1C, B = M.Wk, M.V1C, M.B
_CATS = {"paprika": ("paprika", "Paprika", range(1, 13)), "turmeric": ("turmeric", "Turmeric", range(1, 13)), "cinnamon": ("cinnamon", "Cinnamon", range(2, 13)), "mustard": ("mustard", "Mustard", range(2, 13)),
         "shaker": ("salt_and_pepper_shaker", "PepperShaker", range(2, 13)), "salt": ("salt_and_pepper_shaker", "SaltShaker", range(1, 13)), "honey": ("honey_bottle", "HoneyBottle", (1, 2, 3, 7, 8, 9)),
         "cheese": ("cream_cheese_stick", "CreamCheeseStick", range(1, 13)), "mayo": ("mayonnaise", "Mayonnaise", range(1, 13))}
POOL = {f"{k}_{i}": f"{c}/{n}{i:03d}" for k, (c, n, r) in _CATS.items() for i in r}       # candidate lightwheel assets; F046's cinnamon, mustard and shaker are instance 001 of their categories
for _k, _p in POOL.items():                                             # this process only, as F046 registers its objects
    V1C.MODELS["f066_" + _k] = f"lightwheel/{_p}/model.xml"
    Wk.ASSETS[_k] = "f066_" + _k
ROUND_TOL_M, CYL_MAX_M = 0.005, 0.07                                    # pool objects: a cylinder if the footprint sides agree within 5 mm and it fits the hand across; else a box (F046's rule for the mustard bottle)
SEGMENT = K.CHUNK                                                       # recorded expert steps after the switch: one action chunk
SWITCH_A, SWITCH_B = tuple(range(0, 80, K.EXEC_CHUNK)), tuple(range(0, 100, K.EXEC_CHUNK))       # switch steps: observation-refresh steps of the policy
INSTRUCTION = {"reach_to_grasp": K.INSTRUCTION, "place": K35.INSTRUCTION_B}


class Sim66(M.MultiSim):
    def true_pose(self, o):
        """Simulator ground truth, for the evaluator only (v2_f048_worker.EstSim.true_pose)."""
        return M.MultiSim.pose_of(self, o)

    def __init__(self, objects):
        for o in objects:
            M.SHAPE.setdefault(o, "box")                                # provisional for pool objects: the size is known only after the scene is built
        super().__init__(objects)
        for o in objects:
            if o in POOL:
                s = 2 * self.half[o]
                M.SHAPE[o] = "cylinder" if abs(s[0] - s[1]) < ROUND_TOL_M and max(s[0], s[1]) <= CYL_MAX_M else "box"
                B.OBJECTS[self.key(o)] = ({"shape": "cylinder", "radius": float(max(s[0], s[1]) / 2), "half_h": float(s[2] / 2), "split": "f066"} if M.SHAPE[o] == "cylinder"
                                          else {"shape": "box", "half": (s / 2).tolist(), "split": "f066"})


def scene_for(seed, obj, zone):
    scene = K35.sample_scene(seed, zone=bool(zone))
    scene["carry"], scene["object"], scene["reset_seed"] = None, obj, int(seed)
    return scene


SPLITS = {"train": (660000, 664999), "development": (665000, 665999), "heldout": (670000, 679999)}


def split_of(seed):
    return next((k for k, (a, b) in SPLITS.items() if a <= seed <= b), "unassigned")


def zone_of(seed):
    """Destination inside F035's held-out zone (never a training destination of F035): never for a training scene of
    F066, odd seeds otherwise."""
    return bool(seed % 2) and split_of(seed) != "train"


def geometry(out, objs):
    rec = {}
    for o in objs:
        sim = Sim66([o])
        rec[o] = {"asset": V1C.MODELS[Wk.ASSETS[o]], "size_m": (2 * sim.half[o]).round(4).tolist(), "shape": M.SHAPE[o]}
        print(o, rec[o], flush=True)
        del sim
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(rec, indent=1) + "\n")


def _short(b):
    return {k: b[k] for k in ("success", "reason", "failure_class", "stop", "steps", "stages", "final_xy_err_m", "final_yaw_err_rad", "final_height_err_m", "upright", "release_xy_err_m", "release_height_m", "post_release_move_m",
                              "grasp_lost", "released", "lifted", "reached_region_grasped", "timeout", "evaluator", "evaluator_v1") if k in b}


def run_one(sim, scene, c, ctl_a, ctl_b, switch=None):
    """v2_f046_worker.run_one with the full Skill B verdict kept and the evaluator v2-sym installed."""
    r0 = sim.reset_task(scene)
    rec = {"valid": bool(r0["valid"]), "candidate": c["id"], "reset_hash": r0["state_hash"]}
    if not rec["valid"]:
        return rec
    sim.begin_cand(c)
    a, _ = sim.run_grasp(ctl_a(sim))
    rec.update({"skill_a": a, "steps": a["steps"]})
    if a["stable_grasp"]:
        if switch is not None:
            switch()
        sim.begin_place()
        with E.installed(sim):
            b, _ = sim.run_place(ctl_b(sim))
        rec["skill_b"] = _short(b)
        rec["steps"] += b["steps"] + K35.STABLE_HOLD_STEPS
    rec["complete"] = bool(a["stable_grasp"] and rec.get("skill_b", {}).get("success"))
    rec["stop"] = a["stop"] or (rec.get("skill_b") or {}).get("stop")
    return rec


def screen(out, obj, first, n):
    sim, done = Sim66([obj]), X35._append(out)
    with open(out, "a") as f:
        for seed in range(first, first + n):
            if seed in done:
                continue
            scene = scene_for(seed, obj, zone_of(seed))
            rec = {"seed": seed, "object": obj, "zone": zone_of(seed), "valid": False, "size_m": (2 * sim.half[obj]).tolist(), "shape": M.SHAPE[obj]}
            if scene["destination"] is not None:
                c, cov = M.select_candidate(sim, scene)
                rec["coverage"] = {k: v for k, v in cov.items() if k != "margins"}
                if c is None:
                    rec["no_candidate"] = True
                else:
                    rec["expert"] = run_one(sim, scene, c, W.expert, X35.expert_b)
                    rec["valid"] = rec["expert"]["valid"]
            f.write(json.dumps(rec, default=float) + "\n")
            f.flush()
            print(seed, obj, rec["valid"], (rec.get("expert") or {}).get("complete"), (rec.get("expert") or {}).get("stop"), ((rec.get("expert") or {}).get("skill_b") or {}).get("reason"), flush=True)


def _policy(model, out):
    import v2_f038_study as P38
    import v2_f037_worker as X37
    ck = P38.CKPT[model] if model in P38.CKPT else model               # a registered name, or a checkpoint directory
    return X37.Client(ROOT / ck, str(out) + ".server.log")


def atomic(out, obj, first, n, model="joint_s1000", trial=0, pol=None):
    """Learned grasp then learned place on the candidate the geometry selects. The scripted experts are not run here."""
    sim, done = Sim66([obj]), X35._append(out)
    own = pol is None
    pol = _policy(model, out) if own else pol
    with open(out, "a") as f:
        for seed in range(first, first + n):
            if seed in done:
                continue
            scene = scene_for(seed, obj, zone_of(seed))
            rec = {"seed": seed, "object": obj, "zone": zone_of(seed), "split": split_of(seed), "model": model, "trial": trial, "valid": False}
            if scene["destination"] is not None:
                c, _ = M.select_candidate(sim, scene)
                if c is None:
                    rec["no_candidate"] = True
                else:
                    def ctl_a(s):
                        pol.start(seed * 10 + trial, "reach_to_grasp")
                        return pol
                    t0 = time.time()
                    rec["learned"] = run_one(sim, scene, c, ctl_a, lambda s: pol, switch=lambda: pol.switch("transport_and_place"))
                    rec.update({"valid": rec["learned"]["valid"], "wall_s": time.time() - t0, "inference_s_mean": float(np.mean(pol.inference_s)) if pol.inference_s else None})
            f.write(json.dumps(rec, default=float) + "\n")
            f.flush()
            print(seed, obj, rec["valid"], (rec.get("learned") or {}).get("complete"), (rec.get("learned") or {}).get("stop"), ((rec.get("learned") or {}).get("skill_b") or {}).get("reason"), flush=True)
    del sim
    if own:
        pol.close()


def evalset(out_dir, split, objs, model, trial=0):
    """`atomic` on the frozen scene lists of a split (v2_f066_study.seeds) for several objects with one policy server."""
    import v2_f066_study as S
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pol = _policy(model, out / f"t{trial}_{objs[0]}")
    for o in objs:
        sd = S.seeds(split, o)
        assert sd == list(range(sd[0], sd[0] + len(sd)))
        atomic(out / f"{o}_t{trial}.jsonl", o, sd[0], len(sd), model, trial, pol)
    pol.close()


# -------------------------------------------------------------------------------------------------------------- takeover
def switch_point(seed):
    """(skill, step) of the takeover for a scene: a function of the seed only (every object has its own seeds)."""
    r = np.random.default_rng([66, int(seed)])
    skill = "reach_to_grasp" if r.uniform() < 0.5 else "place"
    return skill, int(r.choice(SWITCH_A if skill == "reach_to_grasp" else SWITCH_B))


class Takeover:
    """Controller for one skill execution: `prefix` (the policy client, or None for the scripted expert) acts before
    step `at`; the scripted expert `law` acts from `at` on (never, if `at` is None). The expert's first SEGMENT steps
    are recorded. At the switch the policy's own prediction for that observation is recorded and not executed."""

    def __init__(self, sim, law, prefix, at):
        self.sim, self.law, self.prefix, self.at = sim, law, prefix, at
        self.rows, self.policy_at_switch, self.prefix_expert, self.reached = [], None, [], False

    @property
    def needs_images(self):
        return self.prefix is not None or (self.at is not None and len(self.rows) < SEGMENT)

    def __call__(self, obs, t):
        ea, lab = self.law(obs, t)
        if self.at is None or t < self.at:
            if self.prefix is None:
                return ea, lab
            fresh = not self.prefix.queue
            a, _ = self.prefix(obs, t)
            if fresh:                                                   # a state the policy conditioned on: the expert's single-step answer to it (diagnostic, not a training label)
                self.prefix_expert.append({"t": t, "policy": np.asarray(a, float)[:7].tolist(), "expert": np.asarray(ea, float)[:7].tolist(), "label": lab})
            return a, "policy"
        if t == self.at:
            self.reached = True
            if self.prefix is not None:
                self.prefix.interrupt()
                a0, _ = self.prefix(obs, t)                             # prediction only: the first EXEC_CHUNK actions of the policy's chunk for this observation
                self.policy_at_switch = [np.asarray(x, float).tolist() for x in [a0] + list(self.prefix.queue)]
                self.prefix.interrupt()
        if len(self.rows) < SEGMENT and "images" in obs:
            self.rows.append({"state": obs["state"], "goal": obs["goal"], "action": np.asarray(ea, np.float32), "sim_time": obs["sim_time"], "images": obs["images"], "label": lab, "t": t,
                              "cube_pos": self.sim.cube()[0], "grasping": self.sim.grasping()})
        return ea, lab


def takeover(out_dir, obj, first, n, prefix, model="joint_s1000"):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sim = Sim66([obj])
    pol = _policy(model, out / f"{obj}_{first}") if prefix == "policy" else None
    for seed in range(first, first + n):
        assert prefix in ("policy", "expert") and split_of(seed) in ("train", "development"), "takeover data come from training and development scenes only"
        f = out / f"{obj}_{seed}.json"
        if f.exists():
            continue
        zone = zone_of(seed)
        scene, (skill, at), t0 = scene_for(seed, obj, zone), switch_point(seed), time.time()
        meta = {"seed": seed, "object": obj, "zone": zone, "prefix": prefix, "model": model if pol else None, "switch": {"skill": skill, "step": at}, "valid": False, "stored": False, "size_m": (2 * sim.half[obj]).tolist(), "shape": M.SHAPE[obj]}
        c = M.select_candidate(sim, scene)[0] if scene["destination"] is not None else None
        if c is not None:
            ctl = {}

            def ctl_a(s):
                if pol:
                    pol.start(seed, "reach_to_grasp")
                ctl["a"] = Takeover(s, W.expert(s), pol, at if skill == "reach_to_grasp" else None)
                return ctl["a"]

            def ctl_b(s):
                took = skill == "reach_to_grasp" and ctl["a"].reached   # the expert already took over: it keeps the task
                ctl["b"] = Takeover(s, X35.expert_b(s), None if took else pol, at if skill == "place" else None)
                return ctl["b"]
            rec = run_one(sim, scene, c, ctl_a, ctl_b, switch=(lambda: pol.switch("transport_and_place")) if pol else None)
            tk = ctl.get("a" if skill == "reach_to_grasp" else "b")
            rows = tk.rows if tk else []
            meta.update({"valid": rec["valid"], "outcome": rec, "switch_reached": bool(tk and tk.reached), "n_steps": len(rows),
                         "prefix_expert_pairs": [x for k in ("a", "b") if k in ctl for x in ctl[k].prefix_expert], "policy_at_switch": tk.policy_at_switch if tk else None,
                         "instruction": INSTRUCTION[skill], "skill_onehot": skill, "stored": bool(rows)})
            if rows:
                lab = sorted({r["label"] for r in rows})
                np.savez_compressed(out / f"{obj}_{seed}.npz", state=np.stack([r["state"] for r in rows]), goal=np.stack([r["goal"] for r in rows]), action=np.stack([r["action"] for r in rows]),
                                    sim_time=np.array([r["sim_time"] for r in rows]), t=np.array([r["t"] for r in rows]), label=np.array([lab.index(r["label"]) for r in rows], np.int8),
                                    cube_pos=np.stack([r["cube_pos"] for r in rows]), grasping=np.array([r["grasping"] for r in rows]), **{f"image.{cam}": np.stack([r["images"][cam] for r in rows]) for cam in K.CAMERAS})
                meta["labels"] = lab
        else:
            meta["no_candidate"] = True
        meta["wall_s"] = time.time() - t0
        f.write_text(json.dumps(meta, indent=1, default=float))
        o = meta.get("outcome") or {}
        print(seed, obj, prefix, skill, at, meta["valid"], meta.get("switch_reached"), meta.get("n_steps"), o.get("complete"), o.get("stop"), (o.get("skill_b") or {}).get("reason"), flush=True)
    if pol:
        pol.close()


# ---------------------------------------------------------------------------------------------- retention, end to end
def retention(name, ckpt, kind, *a):
    """The frozen evaluation code of F028 / F035 with one more checkpoint name (v2_f038_worker.frozen_eval's pattern);
    every output under traces/v2/f066/retention."""
    out = ROOT / "traces/v2/f066/retention"
    X35.P.CKPT[name] = ckpt                                             # this process only
    X35.P.TRACES = out
    if kind == "b":
        X35.rollout(name, ROOT / "traces/v2/f035/eval" / f"{a[0]}.json", out / "b" / f"{a[0]}_{name}.jsonl")
    elif kind == "f028":
        X35.f028(name, a[0])
    elif kind == "stack":
        X35.stack("e1", name)
    elif kind == "drawer":
        X35.drawer("e1", name, int(a[0]), int(a[1]))
    else:
        raise SystemExit(kind)


def e2e(out, ckpt, first, n, rep):
    """F063's controller under evaluator v2-sym (v2_f065_evaluator.compose, unchanged) on F064's fresh task list, with
    the given checkpoint served in place of joint_s1000. Nothing else differs between arms. `rep` shifts the policy's
    sampling seed."""
    import v2_f037_worker as X37
    import v2_f038_study as P38
    import v2_f052_study  # noqa: F401  (registers the perturbation settings)
    P38.CKPT["joint_s1000"] = ckpt                                      # this process only: the stack asks for the policy by this name
    start0 = X37.Client.start
    X37.Client.start = lambda self, seed, skill_id: start0(self, seed + int(rep) * 10 ** 9, skill_id)
    E.compose(out, str(ROOT / "traces/v2/f064/tasks/new.json"), first, n, ["contained_sym@clean", "contained_sym@nominal"])


if __name__ == "__main__":
    cmd, a = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    kw = dict(x.split("=", 1) for x in a if "=" in x)
    a = [x for x in a if "=" not in x]
    if cmd == "geometry":
        geometry(a[0], a[1:])
    elif cmd == "screen":
        screen(a[0], a[1], int(a[2]), int(a[3]))
    elif cmd == "atomic":
        atomic(a[0], a[1], int(a[2]), int(a[3]), kw.get("model", "joint_s1000"), int(kw.get("trial", 0)))
    elif cmd == "evalset":
        evalset(a[0], a[1], a[2].split(","), kw.get("model", "joint_s1000"), int(kw.get("trial", 0)))
    elif cmd == "retention":
        retention(*a)
    elif cmd == "e2e":
        e2e(a[0], a[1], int(a[2]), int(a[3]), int(kw.get("rep", 0)))
    elif cmd == "takeover":
        takeover(a[0], a[1], int(a[2]), int(a[3]), kw["prefix"], kw.get("model", "joint_s1000"))
    else:
        sys.exit(__doc__)
