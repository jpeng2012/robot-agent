#!/usr/bin/env python3
"""F028 simulator harness for the reach_to_grasp skill (simulator environment's Python).

Environment: robosuite Lift (one cube on a clear table) with the PandaOmron robot and RoboCasa's controller ordering,
so the 12-D action and the 26-D state are those of the earlier V2 work. The harness - not the policy - owns scene
reset, the subgoal, the safety monitor, the completion criteria and the retention test.

  python v2_f028_worker.py expert  <out.json> <first_seed> <n> [servo] [perturb]   scripted controller, no rendering
  python v2_f028_worker.py collect <out_dir> <first_seed> <n>                      expert demonstrations with cameras (training
                                                                                   seeds; held-out seeds only as evaluation recordings)
  python v2_f028_worker.py rollout <checkpoint> <episodes.json> <out.jsonl> [mode] closed-loop learned policy
  python v2_f028_worker.py determinism <out.json> <seed> [<seed> ...]              reset and expert replay, twice

Privileged simulator state (object pose) is used by the harness only: to build the subgoal, to check completion and to
score. The policy receives images, the 26-D state, the instruction and the subgoal vector."""
import base64
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import v2_dataset as DS  # noqa: E402
import v2_f028_skill as K  # noqa: E402

TRAIN_PY = "/home/user/miniconda3/envs/smolvla/bin/python"
PERTURB = {"first_step": (6, 16), "steps": 4, "magnitude": 0.5}        # safe perturbation: 4 steps of a 0.5 arm command in a random horizontal direction


def _quat(R):
    import mujoco
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).reshape(-1))
    return q


class Sim:
    def __init__(self):
        import robosuite as suite
        from robosuite.controllers import load_composite_controller_config
        cfg = load_composite_controller_config(controller=None, robot="PandaOmron")
        cfg.setdefault("composite_controller_specific_configs", {})["body_part_ordering"] = ["right", "right_gripper", "base", "torso"]   # RoboCasa's ordering
        self.env = suite.make("Lift", robots="PandaOmron", controller_configs=cfg, has_renderer=False, has_offscreen_renderer=True, use_camera_obs=False, control_freq=K.FPS,
                              horizon=10 ** 9, ignore_done=True, hard_reset=False, initialization_noise=None, seed=0)
        env = self.env
        env.reset()
        self.robot = env.robots[0]
        r, m = self.robot, env.sim.model
        split = r.composite_controller._action_split_indexes
        assert env.action_dim == 12 and split["right"] == (0, 6) and split["right_gripper"] == (6, 7) and split["base"] == (7, 10) and split["torso"] == (10, 11), dict(split)
        self.site = r.eef_site_id["right"]
        self.base_bid = m.body_name2id(r.robot_model.root_body)
        self.qadr, self.vadr = np.array(r._ref_joint_pos_indexes), np.array(r._ref_joint_vel_indexes)
        self.fadr = np.array(r._ref_gripper_joint_pos_indexes["right"])
        self.jrange = m.jnt_range[np.array(r._ref_joint_indexes)].copy()
        self.cube_bid, self.cube_joint = env.cube_body_id, env.cube.joints[0]
        self.cube_half = np.asarray(env.cube.size, float)
        self.table_z = float(env.table_offset[2])
        grip = r.gripper["right"]
        self.pads = [list(grip.important_geoms["left_fingerpad"]), list(grip.important_geoms["right_fingerpad"])]
        self.robot_geoms = list(r.robot_model.contact_geoms) + list(grip.contact_geoms)
        self.table_geoms = [m.geom_id2name(i) for i in range(m.ngeom) if m.geom_id2name(i) and "table" in m.geom_id2name(i) and m.geom_contype[i]]
        d = env.sim.data
        self.R_down = d.site_xmat[self.site].reshape(3, 3).copy()      # reset orientation: grip site pointing down
        assert self.R_down[2, 2] < -0.95, "the grip-site z axis is expected to point down at reset"
        pl, pr = (np.mean([d.geom_xpos[m.geom_name2id(g)] for g in p], axis=0) for p in self.pads)
        self.closing_angle = float(np.arctan2((pl - pr)[1], (pl - pr)[0]))
        self.info = {"environment": "robosuite Lift", "robot": "PandaOmron", "control_hz": K.FPS, "action_split": {k: list(v) for k, v in split.items()}, "cube_half_size_m": self.cube_half.tolist(),
                     "table_z": self.table_z, "table_geoms": self.table_geoms, "cameras": list(K.CAMERAS)}

    # ------------------------------------------------------------------------------------------------------ observation
    def base_pose(self):
        d = self.env.sim.data
        Rb = d.body_xmat[self.base_bid].reshape(3, 3)
        return np.array([d.body_xpos[self.base_bid][0], d.body_xpos[self.base_bid][1], np.arctan2(Rb[1, 0], Rb[0, 0])])

    def eef(self):
        d = self.env.sim.data
        return d.site_xpos[self.site].copy(), d.site_xmat[self.site].reshape(3, 3).copy()

    def cube(self):
        d = self.env.sim.data
        return d.body_xpos[self.cube_bid].copy(), d.body_xmat[self.cube_bid].reshape(3, 3).copy()

    def observe(self, images=False):
        """The policy observation at the current time: 26-D state, subgoal vector, optionally the camera frames."""
        d = self.env.sim.data
        p, R = self.eef()
        bp = self.base_pose()
        state = DS.base_frame_state(d.qpos[self.qadr], d.qvel[self.vadr], p, _quat(R), d.qpos[self.fadr], bp, self.base0).astype(np.float32)
        pb, Rb = K.to_base(p, R, bp)
        obs = {"state": state, "goal": K.goal_vector(self.subgoal, pb, Rb), "finger_qpos": d.qpos[self.fadr].copy(), "sim_time": float(d.time)}
        if images:
            obs["images"] = {c: np.ascontiguousarray(self.env.sim.render(camera_name=c, width=K.IMAGE_HW[1], height=K.IMAGE_HW[0])[::-1]) for c in K.CAMERAS}
        return obs

    def state_hash(self):
        d = self.env.sim.data
        h = hashlib.sha256()
        for a in (d.qpos, d.qvel, d.ctrl, [d.time]):
            h.update(np.ascontiguousarray(a, np.float64).tobytes())
        return h.hexdigest()[:16]

    # ------------------------------------------------------------------------------------------------------ monitor
    def monitor(self, grasped):
        """Harness safety monitor, evaluated after every step. Returns a reason to stop, or None."""
        d, env = self.env.sim.data, self.env
        q = d.qpos[self.qadr]
        margin = float(np.minimum(q - self.jrange[:, 0], self.jrange[:, 1] - q).min())
        if margin < K.MONITOR["joint_margin_rad"]:
            return f"joint margin (joint {int(np.argmin(np.minimum(q - self.jrange[:, 0], self.jrange[:, 1] - q))) + 1})"
        p, _ = self.eef()
        if abs(p[0]) > K.MONITOR["workspace_xy_m"] or abs(p[1]) > K.MONITOR["workspace_xy_m"] or not (K.MONITOR["workspace_z_m"][0] <= p[2] <= K.MONITOR["workspace_z_m"][1]):
            return "end effector outside the workspace"
        if env.check_contact(self.robot_geoms, self.table_geoms):
            return "robot contact with the table"
        if not grasped and np.linalg.norm(self.cube()[0] - self.cube0) > K.MONITOR["object_disturbed_m"]:
            return "object disturbed before the grasp"
        return None

    def step(self, a):
        assert not DS.action_violations(a), DS.action_violations(a)
        self.env.step(np.asarray(a, float))

    def grasping(self):
        return bool(self.env._check_grasp(gripper=self.robot.gripper["right"], object_geoms=self.env.cube))

    # ------------------------------------------------------------------------------------------------------ reset
    def reset(self, scene):
        """Deterministic scene: environment reset, object pose, subgoal, then the arm's start pose (tracker prelude,
        gripper open; not part of the skill and not recorded)."""
        env = self.env
        env.reset()
        d = env.sim.data
        z = self.table_z + self.cube_half[2]
        cy = scene["cube_yaw"]
        d.set_joint_qpos(self.cube_joint, np.array([scene["cube_xy"][0], scene["cube_xy"][1], z, np.cos(cy / 2), 0, 0, np.sin(cy / 2)]))
        env.sim.forward()
        self.base0 = self.base_pose()
        gp, gR = K.grasp_pose([scene["cube_xy"][0], scene["cube_xy"][1], z], cy, scene["grasp"], self.R_down, self.closing_angle)
        st = scene["start"]
        sR = K.rz(st["yaw"]) @ K.rotvec_to_mat([st["tilt"][0], st["tilt"][1], 0.0]) @ self.R_down
        self.subgoal = K.make_subgoal("reach_to_grasp", object_ref="cube")       # placeholder during the prelude
        ok = False
        for i in range(120):
            p, R = self.eef()
            e_p, e_r = K.to_base(np.asarray(st["pos"]) - p + np.array([self.base0[0], self.base0[1], 0.0]), sR @ R.T, self.base0)
            e_r = K.mat_to_rotvec(e_r)
            if np.linalg.norm(e_p) < 0.004 and np.linalg.norm(e_r) < 0.03 and np.abs(d.qvel[self.vadr]).max() < 0.05:
                ok = True
                break
            self.step(K.track_action(e_p, e_r, -1.0))
        for _ in range(5):                                             # let the arm and the object settle
            self.step(K.track_action(np.zeros(3), np.zeros(3), -1.0))
        self.cube0 = self.cube()[0]
        gp[2] += self.cube0[2] - z                                     # the settled object height
        bp = self.base_pose()
        gpb, gRb = K.to_base(gp, gR, bp)
        self.subgoal = K.make_subgoal("reach_to_grasp", ee_pos=gpb, ee_R=gRb, object_ref="cube")
        self.goal_world = (gp, gR)
        stop = self.monitor(False)
        cube_moved = float(np.linalg.norm(self.cube0[:2] - np.asarray(scene["cube_xy"])))
        return {"start_reached": ok, "prelude_steps": i, "valid": bool(ok and stop is None and cube_moved < 0.002), "monitor_at_start": stop, "state_hash": self.state_hash(),
                "start_goal_distance_m": float(np.linalg.norm(gp - self.eef()[0])), "start_goal_angle_rad": float(np.linalg.norm(K.mat_to_rotvec(gR @ self.eef()[1].T)))}

    # ------------------------------------------------------------------------------------------------------ skill
    def run_skill(self, controller, record=False, perturb=None):
        """One reach_to_grasp execution. controller(obs, t) -> (12-D action, label). Ends at stable closure, a monitor
        stop or the step budget; then the harness runs the retention test. Returns (outcome dict, recorded rows)."""
        rows, stable, stop, labels, grasp_steps, closure = [], False, None, [], 0, None
        rng = np.random.default_rng([30, perturb]) if perturb is not None else None
        if rng is not None:
            t_p, ang = int(rng.integers(*PERTURB["first_step"])), float(rng.uniform(-np.pi, np.pi))
        path, cmd_path, t = 0.0, 0.0, 0
        p_prev = self.eef()[0]
        for t in range(K.MAX_STEPS):
            obs = self.observe(images=record or getattr(controller, "needs_images", False))
            perturbed = rng is not None and t_p <= t < t_p + PERTURB["steps"]
            if perturbed:
                a, lab = np.zeros(12), "perturbation"
                a[0], a[1], a[6], a[11] = PERTURB["magnitude"] * np.cos(ang), PERTURB["magnitude"] * np.sin(ang), -1.0, -1.0
                if hasattr(controller, "interrupt"):
                    controller.interrupt()
            else:
                a, lab = controller(obs, t)
            if record:
                rows.append({"state": obs["state"], "goal": obs["goal"], "action": a.astype(np.float32), "sim_time": obs["sim_time"], "images": obs["images"], "label": lab, "cube_pos": self.cube()[0]})
            labels.append(lab)
            self.step(a)
            p = self.eef()[0]
            path += float(np.linalg.norm(p - p_prev))
            cmd_path += float(np.linalg.norm(a[:3]) * K.ARM_SCALE[0])
            p_prev = p
            grasp_steps = grasp_steps + 1 if (a[6] > 0 and self.grasping()) else 0
            stop = self.monitor(grasp_steps > 0)
            if stop:
                break
            if grasp_steps >= K.STABLE_GRASP_STEPS:
                stable = True
                break
        g = self.observe()["goal"]
        pos_err, rot_err = K.goal_errors(g)
        out = {"steps": t + 1, "stop": stop, "stable_grasp": stable, "pos_err_m": pos_err, "rot_err_rad": rot_err, "path_m": path, "commanded_path_m": cmd_path,
               "cube_shift_before_lift_m": float(np.linalg.norm(self.cube()[0] - self.cube0)), "labels": {l: labels.count(l) for l in dict.fromkeys(labels)},
               "perturbation": None if rng is None else {"first_step": t_p, "direction_rad": ang}, "retained": False, "rise_m": 0.0, "slip_m": 0.0}
        if stable:
            out.update(self.retention_test())
        out.update(K.skill_outcome(out))
        return out, rows

    def retention_test(self):
        """Harness check after the skill: lift RETENTION_LIFT_M with the gripper closed, hold, and measure the object."""
        p0, R0 = self.eef()
        c0 = self.cube()[0]
        rel0 = R0.T @ (c0 - p0)
        target = p0 + np.array([0, 0, K.RETENTION_LIFT_M])
        for _ in range(60):
            p, R = self.eef()
            e, _ = K.to_base(target - p + np.array([self.base0[0], self.base0[1], 0.0]), np.eye(3), self.base0)
            if np.linalg.norm(e) < 0.004:
                break
            self.step(K.track_action(e, np.zeros(3), 1.0))
        for _ in range(K.RETENTION_HOLD_STEPS):
            self.step(K.track_action(np.zeros(3), np.zeros(3), 1.0))
        p, R = self.eef()
        c = self.cube()[0]
        return {"retained": self.grasping(), "rise_m": float(c[2] - c0[2]), "slip_m": float(np.linalg.norm(R.T @ (c - p) - rel0))}

    def approach_axis(self):
        return self.subgoal["ee_R"][:, 2]


# ---------------------------------------------------------------------------------------------------------- controllers
def expert(sim, servo=False):
    def ctl(obs, t):
        jv = obs["state"][7:14]                                        # arm joint velocities, as observed in the 26-D state
        return K.servo_action(obs["goal"], obs["finger_qpos"], jv) if servo else K.expert_action(obs["goal"], sim.approach_axis(), obs["finger_qpos"], jv)
    return ctl


class PolicyClient:
    """Learned policy over a pipe to the training environment (v2_f028_goal.py serve). Sends images, the 26-D state, the
    instruction and the subgoal vector; receives an action chunk; executes EXEC_CHUNK actions per inference."""
    needs_images = True

    def __init__(self, ckpt, log):
        self.proc = subprocess.Popen([TRAIN_PY, str(ROOT / "v2_f028_goal.py"), "serve", str(ckpt)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(log, "w"), text=True, cwd=ROOT,
                                     env={**os.environ, "HF_HUB_OFFLINE": "1"})
        ready = json.loads(self.proc.stdout.readline())
        assert ready.get("ready"), ready
        self.image_mode, self.swap, self.goal_override = "normal", None, None
        self.begin(0)

    def begin(self, seed):
        self.seed, self.queue, self.calls, self.inference_s, self.margin, self.pred_disp = int(seed), [], 0, [], [], []

    def interrupt(self):
        self.queue = []

    def __call__(self, obs, t):
        if not self.queue:
            imgs = obs["images"]
            if self.image_mode == "blank":
                imgs = {c: np.zeros_like(v) for c, v in imgs.items()}
            elif self.image_mode == "swap":
                imgs = {c: self.swap[c][min(t, len(self.swap[c]) - 1)] for c in imgs}
            req = {"op": "act", "state": obs["state"].tolist(), "goal": (obs["goal"] if self.goal_override is None else self.goal_override(obs["goal"])).tolist(), "task": K.INSTRUCTION,
                   "images": {K.CAMERAS[c]: base64.b64encode(v.tobytes()).decode() for c, v in imgs.items()}, "shape": list(K.IMAGE_HW), "seed": self.seed * 1000 + self.calls}
            self.proc.stdin.write(json.dumps(req) + "\n")
            self.proc.stdin.flush()
            rep = json.loads(self.proc.stdout.readline())
            assert rep["ok"], rep.get("error")
            chunk = np.asarray(rep["chunk"], float)
            self.queue = [chunk[i] for i in range(K.EXEC_CHUNK)]
            self.calls += 1
            self.inference_s.append(rep["inference_s"])
            self.pred_disp.append((chunk[:K.EXEC_CHUNK, :3].clip(-1, 1).sum(0) * K.ARM_SCALE[0]).tolist())
        raw = self.queue.pop(0)
        a, info = DS.project_action(raw)
        self.margin.append(info["binary_margin"])
        return a, "policy"

    def close(self):
        try:
            self.proc.stdin.write(json.dumps({"op": "close"}) + "\n")
            self.proc.stdin.flush()
            self.proc.wait(timeout=30)
        except Exception:
            self.proc.kill()


# ---------------------------------------------------------------------------------------------------------- commands
def run_expert(out, first, n, servo=False, perturb=False):
    sim, res = Sim(), []
    for seed in range(first, first + n):
        scene = K.sample_scene(seed)
        r0 = sim.reset(scene)
        if not r0["valid"]:
            res.append({"seed": seed, "valid": False, "reset": r0})
            continue
        o, _ = sim.run_skill(expert(sim, servo), perturb=seed if perturb else None)
        res.append({"seed": seed, "valid": True, "reset": r0, "scene": scene, **o})
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps({"info": sim.info, "controller": "servo" if servo else "expert", "perturb": perturb, "episodes": res}, indent=1))
    v = [r for r in res if r["valid"]]
    print(first, n, "valid", len(v), "success", sum(r["success"] for r in v), flush=True)


def collect(out_dir, first, n):
    """Expert demonstrations: row t is the observation before action t. Only successful, valid episodes are stored as
    demonstrations; every attempt is listed in the index."""
    sim, out = Sim(), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for seed in range(first, first + n):
        f = out / f"seed_{seed}.json"
        if f.exists():
            continue
        split = K.split_of(seed)
        assert split in ("train", "heldout_goal"), f"seed {seed}: split {split} is not collected"       # heldout_goal: evaluation-only recordings
        scene = K.sample_scene(seed)
        t0 = time.time()
        r0 = sim.reset(scene)
        meta = {"seed": seed, "split": split, "skill": "reach_to_grasp", "task": "tabletop_grasp", "instruction": K.INSTRUCTION, "object": {"family": "cube", "id": "cube", "half_size_m": sim.cube_half.tolist()},
                "scene": scene, "reset": r0, "valid": r0["valid"], "subgoal_base": {"ee_pos": sim.subgoal["ee_pos"].tolist(), "ee_R": sim.subgoal["ee_R"].tolist()}, "fps": K.FPS}
        if r0["valid"]:
            o, rows = sim.run_skill(expert(sim), record=True)
            meta.update({"outcome": o, "n_steps": len(rows), "stored": bool(o["success"])})
            if o["success"]:
                lab = sorted({r["label"] for r in rows})
                np.savez_compressed(out / f"seed_{seed}.npz", state=np.stack([r["state"] for r in rows]), goal=np.stack([r["goal"] for r in rows]), action=np.stack([r["action"] for r in rows]),
                                    sim_time=np.array([r["sim_time"] for r in rows]), label=np.array([lab.index(r["label"]) for r in rows], np.int8), cube_pos=np.stack([r["cube_pos"] for r in rows]),
                                    **{f"image.{c}": np.stack([r["images"][c] for r in rows]) for c in K.CAMERAS})
                meta["labels"] = lab
        meta["wall_s"] = time.time() - t0
        f.write_text(json.dumps(meta, indent=1))
    print("collected", first, n, flush=True)


def rollout(ckpt, episodes, out, mode="normal"):
    """Closed-loop policy episodes. episodes.json: [{"id", "seed", "start_seed"?, "grasp"?, "perturb"?}], one line per
    episode in out.jsonl. mode: normal | blank (images zeroed) | swap (images of another scene's demonstration)."""
    eps = json.loads(Path(episodes).read_text())
    done = {json.loads(l)["id"] for l in Path(out).read_text().splitlines()} if Path(out).exists() else set()
    sim = Sim()
    pol = PolicyClient(ckpt, str(out) + ".server.log")
    pol.image_mode = mode
    with open(out, "a") as f:
        for e in eps:
            if e["id"] in done:
                continue
            scene = K.sample_scene(e["seed"], e.get("start_seed"))
            if e.get("grasp"):
                scene["grasp"].update(e["grasp"])
            r0 = sim.reset(scene)
            rec = {"id": e["id"], "spec": e, "mode": mode, "reset": r0, "valid": r0["valid"], "checkpoint": str(ckpt)}
            if r0["valid"]:
                if mode == "swap":
                    z = np.load(ROOT / e["swap_episode"])
                    pol.swap = {c: z[f"image.{c}"] for c in K.CAMERAS}
                pol.begin(e["seed"])
                t0 = time.time()
                o, _ = sim.run_skill(pol, perturb=e.get("perturb"))
                rec.update(o)
                rec.update({"inferences": pol.calls, "inference_s_mean": float(np.mean(pol.inference_s)), "wall_s": time.time() - t0, "min_binary_margin": float(min(pol.margin)),
                            "predicted_chunk_displacement_m": pol.pred_disp})
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(e["id"], rec.get("success"), rec.get("reason"), flush=True)
    pol.close()


def determinism(out, seeds):
    sim, res = Sim(), []
    for rep in range(2):
        for seed in seeds:
            r0 = sim.reset(K.sample_scene(seed))
            o, _ = sim.run_skill(expert(sim))
            res.append({"seed": seed, "repeat": rep, "reset_hash": r0["state_hash"], "end_hash": sim.state_hash(), "steps": o["steps"], "success": o["success"]})
    same = all(a["reset_hash"] == b["reset_hash"] and a["end_hash"] == b["end_hash"] for a, b in zip(res[:len(seeds)], res[len(seeds):]))
    Path(out).write_text(json.dumps({"identical": same, "runs": res}, indent=1))
    print("deterministic:", same)


if __name__ == "__main__":
    a = sys.argv
    if len(a) > 4 and a[1] == "expert":
        run_expert(a[2], int(a[3]), int(a[4]), "servo" in a[5:], "perturb" in a[5:])
    elif len(a) > 4 and a[1] == "collect":
        collect(a[2], int(a[3]), int(a[4]))
    elif len(a) > 4 and a[1] == "rollout":
        rollout(a[2], a[3], a[4], a[5] if len(a) > 5 else "normal")
    elif len(a) > 3 and a[1] == "determinism":
        determinism(a[2], [int(s) for s in a[3:]])
    else:
        sys.exit(__doc__)
