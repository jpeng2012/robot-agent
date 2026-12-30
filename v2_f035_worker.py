#!/usr/bin/env python3
"""F035 simulator side (simulator environment's Python): Skill B (transport-and-place) on F028's tabletop environment,
and the Skill A retention runs of the frozen harnesses with F035's policy server.

  python v2_f035_worker.py expert <out.jsonl> <first_seed> <n> [zone]        scripted Skill B expert from expert grasp states (no rendering)
  python v2_f035_worker.py expert_dest <out.jsonl> <first_seed> <n>          the expert to DEST_CANDIDATES destinations from each grasp state
  python v2_f035_worker.py collect <out_dir> <first_seed> <n>                 Skill B demonstrations with cameras
  python v2_f035_worker.py rollout <model> <episodes.json> <out.jsonl> [wrongskill]   closed-loop Skill B
  python v2_f035_worker.py f028 <model> <set> | stack <e1|e2> <model> | drawer <e1|e2> <model> <first> <n>      Skill A retention

Grasp states are produced by F028's scripted reach-to-grasp expert on F028's scene for the seed and verified with
F028's stable-grasp predicate; half of the scenes then carry the object a short way (tracker, gripper closed) so that
Skill B does not start from one exact hand pose. The simulator is deterministic, so a grasp state is restored by
re-running this construction; its state hash is compared with the manifest's.

Privileged simulator state (object pose) is used by the harness only: to build the request, to check completion and to
score. The policy receives images, the 26-D state, the instruction and the subgoal vector."""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import v2_f028_skill as K  # noqa: E402
import v2_f028_worker as W  # noqa: E402
import v2_f035_multiskill as P  # noqa: E402
import v2_f035_skill as K35  # noqa: E402

DEST_CANDIDATES = 12


def _yaw(R):
    return float(np.arctan2(R[1, 0], R[0, 0]))


class SimB(W.Sim):
    def observe(self, images=False):
        if self.subgoal["skill"] == "place":                            # the referenced object's position is fresh at every observation
            self.subgoal["obj_pos"] = K.to_base(self.cube()[0], np.eye(3), self.base_pose())[0]
        return super().observe(images)

    def _track(self, target, grip, steps):
        for _ in range(steps):
            e, _ = K.to_base(target - self.eef()[0] + np.array([self.base0[0], self.base0[1], 0.0]), np.eye(3), self.base0)
            if np.linalg.norm(e) < 0.004:
                break
            self.step(K.track_action(e, np.zeros(3), grip))

    def reset_b(self, scene):
        """Expert-established grasp state and the Skill B request. Returns the construction record; `valid` requires a
        valid F028 reset, a stable expert grasp, a retained grasp after the optional carry and no monitor reason."""
        if scene["destination"] is None:
            return {"reset": None, "valid": False, "carry": scene["carry"] is not None, "exclusion": "no destination in the zone at least MIN_TRANSPORT_M from the object"}
        r0 = self.reset(scene)
        rec = {"reset": r0, "valid": False, "carry": scene["carry"] is not None}
        if not r0["valid"]:
            return rec
        ctl, grasp_steps = W.expert(self), 0
        for t in range(K.MAX_STEPS):                                    # F028's expert to F028's stable-grasp predicate (no retention lift)
            a, _ = ctl(self.observe(), t)
            self.step(a)
            grasp_steps = grasp_steps + 1 if (a[6] > 0 and self.grasping()) else 0
            if self.monitor(grasp_steps > 0) or grasp_steps >= K.STABLE_GRASP_STEPS:
                break
        pos_err, rot_err = K.goal_errors(self.observe()["goal"])
        rec.update({"grasp_steps": t + 1, "stable_grasp": grasp_steps >= K.STABLE_GRASP_STEPS, "grasp_pos_err_m": pos_err, "grasp_rot_err_rad": rot_err})
        if not rec["stable_grasp"]:
            return rec
        p0, R0 = self.eef()
        rel0 = R0.T @ (self.cube()[0] - p0)
        if scene["carry"]:
            c = scene["carry"]
            self._track(p0 + np.array([c["shift_m"][0], c["shift_m"][1], c["lift_m"]]), 1.0, 80)
        for _ in range(5):
            self.step(K.track_action(np.zeros(3), np.zeros(3), 1.0))
        p, R = self.eef()
        pc, Rc = self.cube()
        stop = self.monitor(True)
        rec.update({"grasp_retained": self.grasping(), "slip_m": float(np.linalg.norm(R.T @ (pc - p) - rel0)), "monitor_at_start": stop})
        dest, bp = scene["destination"], self.base_pose()
        D = K.rz(dest["yaw"])
        self.rest_z, self.dest, self.yaw_goal = float(self.cube0[2]), dest, _yaw(Rc) + dest["yaw"]
        centre = np.array([dest["xy"][0], dest["xy"][1], self.rest_z])
        gp, gR = centre + D @ (p - pc), D @ R                           # the hand pose that puts the object, as held now, at the destination
        gpb, gRb = K.to_base(gp, gR, bp)
        self.subgoal = K.make_subgoal("place", ee_pos=gpb, ee_R=gRb, obj_pos=K.to_base(pc, np.eye(3), bp)[0], region=np.append(K.to_base(centre, np.eye(3), bp)[0], dest["radius_m"]), object_ref="cube")
        self.goal_world_b, self.finger0 = (gp, gR), float(np.abs(self.env.sim.data.qpos[self.fadr]).mean())
        self.request = K35.SkillRequest("transport_and_place", "cube", self.subgoal, {"radius_m": dest["radius_m"], "yaw_tol_rad": K35.PLACE_YAW_TOL_RAD, "max_steps": K35.MAX_STEPS_B})
        rec.update({"valid": bool(rec["grasp_retained"] and stop is None and rec["slip_m"] <= K.SLIP_M), "state_hash": self.state_hash(), "object_clearance_m": float(pc[2] - self.rest_z),
                    "transport_m": float(np.linalg.norm(np.asarray(dest["xy"]) - pc[:2])), "finger0_m": self.finger0})
        return rec

    def world_state(self):
        p, R = self.eef()
        pc, Rc = self.cube()
        return {"eef_pos": p.tolist(), "eef_yaw": _yaw(R), "object_pos": pc.tolist(), "object_yaw": _yaw(Rc), "grasping": self.grasping(), "finger_m": float(np.abs(self.env.sim.data.qpos[self.fadr]).mean())}

    def run_place(self, controller, record=False):
        """One Skill B execution. Ends when the hand is open and clear above the release pose, on a monitor stop, or at
        the step budget; then the harness holds still and measures the object. Returns (result record, recorded rows)."""
        d = {"radius_m": self.dest["radius_m"], "lifted": False, "reached_region_grasped": False, "grasp_lost": False, "released": False, "release_height_m": None, "release_xy_err_m": None, "release_step": None}
        rows, labels, stop, done, lost, min_err = [], [], None, False, 0, np.inf
        dest = np.asarray(self.dest["xy"])
        for t in range(K35.MAX_STEPS_B):
            obs = self.observe(images=record or getattr(controller, "needs_images", False))
            a, lab = controller(obs, t)
            if record:
                rows.append({"state": obs["state"], "goal": obs["goal"], "action": a.astype(np.float32), "sim_time": obs["sim_time"], "images": obs["images"], "label": lab, "cube_pos": self.cube()[0], "grasping": self.grasping()})
            labels.append(lab)
            self.step(a)
            g, pc = self.grasping(), self.cube()[0]
            clear, err = float(pc[2] - self.rest_z), float(np.linalg.norm(pc[:2] - dest))
            min_err = min(min_err, err)
            if not d["released"]:
                d["lifted"] |= bool(g and clear >= K35.LIFT_MIN_M)
                d["reached_region_grasped"] |= bool(g and err <= d["radius_m"])
                lost = lost + 1 if (a[6] > 0 and not g) else 0
                d["grasp_lost"] |= lost >= 3
                if a[6] < 0 and not g:
                    d.update({"released": True, "release_height_m": clear, "release_xy_err_m": err, "release_step": t})
            stop = self.monitor(True)
            if stop:
                break
            if d["released"] and float(np.abs(self.env.sim.data.qpos[self.fadr]).mean()) >= K.FINGER_OPEN_M - K.FINGER_CLOSING_MARGIN_M and self.eef()[0][2] - self.goal_world_b[0][2] >= K35.RETREAT_DONE_M:
                done = True
                break
        p_before = self.cube()[0]
        if d["released"] and not stop:
            for _ in range(K35.STABLE_HOLD_STEPS):
                self.step(K.track_action(np.zeros(3), np.zeros(3), -1.0))
        pc, Rc = self.cube()
        d.update({"stop": stop, "steps": t + 1, "timeout": bool(not done and not stop), "hand_clear": bool(done and not self.env.check_contact(self.robot_geoms, self.env.cube.contact_geoms)),
                  "final_xy_err_m": float(np.linalg.norm(pc[:2] - dest)), "final_yaw_err_rad": float(abs((_yaw(Rc) - self.yaw_goal + np.pi) % (2 * np.pi) - np.pi)), "final_height_err_m": float(abs(pc[2] - self.rest_z)),
                  "upright": bool(Rc[2, 2] >= K35.UPRIGHT_MIN), "post_release_move_m": float(np.linalg.norm(pc - p_before)), "min_xy_err_m": float(min_err), "labels": {l: labels.count(l) for l in dict.fromkeys(labels)}})
        d.update(K35.place_outcome(d))
        res = K35.SkillResult(d["success"], self.world_state(), d["reason"], {k: v for k, v in d.items() if k not in ("success", "reason")})
        return {"success": res.success, "reason": res.failure_reason, "final_state": res.final_state, **res.metrics}, rows


def expert_b(sim):
    def ctl(obs, t):
        return K35.place_action(obs["goal"], sim.subgoal["ee_R"][:, 2], obs["finger_qpos"], obs["state"][7:14], sim.finger0)
    return ctl


class Client(W.PolicyClient):
    """F028's PolicyClient with F035's server (state and goal contracts checked) and a per-skill instruction."""

    def __init__(self, ckpt, log, task=K.INSTRUCTION):
        self.proc = subprocess.Popen([W.TRAIN_PY, str(ROOT / "v2_f035_train.py"), "serve", str(ckpt)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(log, "w"), text=True, cwd=ROOT,
                                     env={**os.environ, "HF_HUB_OFFLINE": "1", "F033_NORM_STATS": str(log) + ".norm.json"})
        ready = json.loads(self.proc.stdout.readline())
        assert ready.get("ready"), ready
        self.image_mode, self.swap, self.goal_override, self.task = "normal", None, None, task
        self.begin(0)

    def __call__(self, obs, t):
        old, K.INSTRUCTION = K.INSTRUCTION, self.task                   # F028's client reads the instruction from the module
        try:
            return super().__call__(obs, t)
        finally:
            K.INSTRUCTION = old


def _append(out, done_key="seed"):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    return {json.loads(l)[done_key] for l in out.read_text().splitlines()} if out.exists() else set()


def run_expert(out, first, n, zone=None):
    sim, done = SimB(), _append(out)
    with open(out, "a") as f:
        for seed in range(first, first + n):
            if seed in done:
                continue
            scene = K35.sample_scene(seed, zone=zone)
            r0 = sim.reset_b(scene)
            rec = {"seed": seed, "scene": scene, "grasp_state": r0, "valid": r0["valid"]}
            if r0["valid"]:
                rec["expert"], _ = sim.run_place(expert_b(sim))
            f.write(json.dumps(rec, default=float) + "\n")
            f.flush()
    print("expert", first, n, flush=True)


def run_expert_dest(out, first, n):
    sim, done = SimB(), _append(out)
    with open(out, "a") as f:
        for seed in range(first, first + n):
            if seed in done:
                continue
            rec = {"seed": seed, "candidates": []}
            for k in range(DEST_CANDIDATES):
                scene = K35.sample_scene(seed, zone=False, dest_seed=seed * 100 + k)
                r0 = sim.reset_b(scene)
                o = sim.run_place(expert_b(sim))[0] if r0["valid"] else None
                rec["candidates"].append({"dest_seed": seed * 100 + k, "destination": scene["destination"], "valid": r0["valid"], "state_hash": r0.get("state_hash"), "expert_success": bool(o and o["success"])})
            f.write(json.dumps(rec, default=float) + "\n")
            f.flush()
    print("expert_dest", first, n, flush=True)


def collect(out_dir, first, n):
    """Skill B expert demonstrations: row t is the observation before action t. Only successful episodes from valid grasp
    states are stored; every attempt is listed. Stage outcomes are kept in the sidecar (never a training input)."""
    sim, out = SimB(), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for seed in range(first, first + n):
        f = out / f"seed_{seed}.json"
        if f.exists():
            continue
        split = K35.split_of(seed)
        assert split in ("train", "offline_heldout"), f"seed {seed}: split {split} is not collected"
        scene, t0 = K35.sample_scene(seed), time.time()
        r0 = sim.reset_b(scene)
        meta = {"seed": seed, "split": split, "skill": "transport_and_place", "skill_onehot": "place", "task": "tabletop_place", "instruction": K35.INSTRUCTION_B, "object": {"family": "cube", "id": "cube", "half_size_m": sim.cube_half.tolist()},
                "scene": scene, "grasp_state": r0, "valid": r0["valid"], "fps": K.FPS, "stored": False}
        if r0["valid"]:
            meta["subgoal_base"] = {"ee_pos": sim.subgoal["ee_pos"].tolist(), "ee_R": sim.subgoal["ee_R"].tolist(), "region": sim.subgoal["region"].tolist()}
            o, rows = sim.run_place(expert_b(sim), record=True)
            meta.update({"outcome": o, "n_steps": len(rows), "stored": bool(o["success"])})
            if o["success"]:
                lab = sorted({r["label"] for r in rows})
                np.savez_compressed(out / f"seed_{seed}.npz", state=np.stack([r["state"] for r in rows]), goal=np.stack([r["goal"] for r in rows]), action=np.stack([r["action"] for r in rows]),
                                    sim_time=np.array([r["sim_time"] for r in rows]), label=np.array([lab.index(r["label"]) for r in rows], np.int8), cube_pos=np.stack([r["cube_pos"] for r in rows]),
                                    grasping=np.array([r["grasping"] for r in rows]), **{f"image.{c}": np.stack([r["images"][c] for r in rows]) for c in K.CAMERAS})
                meta["labels"] = lab
        meta["wall_s"] = time.time() - t0
        f.write_text(json.dumps(meta, indent=1, default=float))
    print("collected", first, n, flush=True)


def rollout(model, episodes, out, wrongskill=False):
    """Closed-loop Skill B. episodes.json: [{"id", "seed", "dest_seed"?, "zone"?, "state_hash"}]. `wrongskill`: the same
    requests with the skill one-hot set to reach_to_grasp (discriminator check); everything else unchanged."""
    eps, done = json.loads(Path(episodes).read_text()), _append(out, "id")
    sim = SimB()
    pol = Client(ROOT / P.CKPT[model], str(out) + ".server.log", task=K35.INSTRUCTION_B)
    if wrongskill:
        def flip(g):
            g = np.array(g, np.float32)
            g[16:] = 0.0
            g[16 + K.SKILLS.index("reach_to_grasp")] = 1.0
            return g
        pol.goal_override = flip
    with open(out, "a") as f:
        for e in eps:
            if e["id"] in done:
                continue
            scene = K35.sample_scene(e["seed"], zone=e.get("zone"), dest_seed=e.get("dest_seed"))
            r0 = sim.reset_b(scene)
            rec = {"id": e["id"], "spec": e, "model": model, "wrongskill": wrongskill, "valid": r0["valid"], "restore_identical": bool(r0.get("state_hash") == e["state_hash"]), "destination": scene["destination"]}
            if r0["valid"] and rec["restore_identical"]:
                pol.begin(e["seed"])
                t0 = time.time()
                o, _ = sim.run_place(pol)
                rec.update(o)
                rec.update({"inferences": pol.calls, "inference_s_mean": float(np.mean(pol.inference_s)), "wall_s": time.time() - t0})
            else:
                rec.update({"success": False, "reason": K35.FAILURES[7], "failure_class": K35.FAILURES[7]})
            f.write(json.dumps(rec, default=float) + "\n")
            f.flush()
            print(e["id"], rec.get("success"), rec.get("reason"), flush=True)
    pol.close()


# ------------------------------------------------------------------------------------------------------- Skill A retention
def _frozen():
    import v2_f034_worker as X34
    X34.P.CKPT.update(P.CKPT)
    X34.Client = W.PolicyClient = Client
    return X34


def f028(model, st):
    _frozen()
    out = P.TRACES / "f028" / model / f"{st}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    W.rollout(ROOT / P.CKPT[model], ROOT / "traces/v2/f028/eval" / f"{st}.json", out)


def stack(which, model):
    _frozen()
    import v2_f031_worker as X31
    X31.P.MODELS = dict(P.CKPT)
    d = P.TRACES / "stack" / which
    d.mkdir(parents=True, exist_ok=True)
    if which == "e2" and not (d / "eligibility_0.jsonl").exists():
        shutil.copy(ROOT / "traces/v2/f031/e2/eligibility_0.jsonl", d / "eligibility_0.jsonl")          # F031's recorded eligibility pass, not re-run
    {"e1": X31.e1, "e2": X31.e2_runs}[which](0, 100, d / f"{which}_{model}_0.jsonl", model)


def drawer(which, model, first, n):
    X34 = _frozen()
    if which == "e1":
        seeds, root = json.loads((X34.X32.P.DOCS / "manifests.json").read_text())["E3"]["eligible"], X34.X32.P.TRACES
    else:
        seeds, root = json.loads((X34.P.DOCS / "manifests.json").read_text())["E2"]["eligible"], X34.P.TRACES
    X34._runs(seeds[first:first + n], [model], root, P.TRACES / f"drawer_{which}" / f"runs_{model}_{first}.jsonl", f"f035{which}_{model}")


if __name__ == "__main__":
    cmd, a = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    if cmd == "expert":
        run_expert(a[0], int(a[1]), int(a[2]), {"zone": True, "nozone": False}.get(a[3]) if len(a) > 3 else None)
    elif cmd == "expert_dest":
        run_expert_dest(a[0], int(a[1]), int(a[2]))
    elif cmd == "collect":
        collect(a[0], int(a[1]), int(a[2]))
    elif cmd == "rollout":
        rollout(a[0], a[1], a[2], "wrongskill" in a[3:])
    elif cmd == "f028":
        f028(a[0], a[1])
    elif cmd == "stack":
        stack(a[0], a[1])
    elif cmd == "drawer":
        drawer(a[0], a[1], int(a[2]), int(a[3]))
    else:
        sys.exit(__doc__)
