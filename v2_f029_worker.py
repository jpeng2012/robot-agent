#!/usr/bin/env python3
"""F029 simulator harness: the frozen F028 policy and harness code in two multi-stage task contexts (simulator
environment's Python). Evaluation only.

  python v2_f029_worker.py interface <out.json>                    F028 environment vs the Stack and drawer environments
  python v2_f029_worker.py stack <scenes.json> <first> <n> <out.jsonl> [expert_only]
  python v2_f029_worker.py drawer <scenes.json> <scene_id> <out_dir> [expert_only]
  python v2_f029_worker.py stack_hidden <scenes.json> <out.jsonl>   post-hoc visual diagnostic on the Stack diagnostic subset

The skill loop, the observation, the subgoal vector, the retention test and the outcome rule are F028's own code
(v2_f028_worker.Sim.run_skill / observe / retention_test, v2_f028_skill): the classes below only bind them to another
environment. The policy client is F028's PolicyClient, unchanged.

Stack (group B): robosuite Stack on the F028 table arena, same robot, controller configuration and cameras. B1 enters
at the task's reset state; B2 after a scripted pick-and-place of the other cube (F028's scripted expert for the pick,
the harness pose tracker for the transport), entered RETREAT_STEPS after the release with the arm still moving.
Monitor: F028's, unchanged. Eligibility: the scripted prelude succeeded and F028's scripted expert completes the
skill from the same entry state.

Drawer (group C): the registered RoboCasa measuring-cup scene. The frozen V1 planner is re-executed from reset (the
F017 mechanism) with a hook on env.step: at the first `pre_grasp` step a full snapshot is taken (the F018 Snapshot:
MuJoCo integration state, controller internals, monitor state); the planner then continues to its own verified grasp,
which is the reachability check; the pose at which it first commands the gripper closed is the goal. Each policy run
starts from the restored snapshot (fingerprint checked). Monitor: the frozen V1 rollout monitor and thresholds, on
every step of the skill and of the hold test, for the expert's continuation and for the policy alike. Its reference
positions (cup, base) are taken at skill entry; the expert's earlier stages are not judged by it. Cameras: RoboCasa's three policy cameras in F028's three image slots.

Privileged state is used by the harness only (goal, completion, scoring)."""
import fcntl
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import v2_f028_skill as K  # noqa: E402
import v2_f028_worker as W  # noqa: E402
import v2_f029_transfer as T  # noqa: E402

DS = W.DS
GPU_SLOTS = 2                                                           # two policy servers per slot; the renderers of the parallel simulators share the GPU
HOLD_STEPS = 20                                                         # drawer hold test: with the 10 closure steps, more than the frozen 25-step close duration


class Tap:
    """Read-only recorder around a controller: goal error and gripper command at every step."""

    def __init__(self, ctl):
        self.ctl, self.needs_images, self.err, self.grip = ctl, getattr(ctl, "needs_images", False), [], []

    def interrupt(self):
        if hasattr(self.ctl, "interrupt"):
            self.ctl.interrupt()

    def __call__(self, obs, t):
        a, lab = self.ctl(obs, t)
        self.err.append(K.goal_errors(obs["goal"]))
        self.grip.append(float(a[6]))
        return a, lab

    def summary(self):
        e, g = np.array(self.err), np.array(self.grip)
        i = int(np.argmin(e[:, 0]))
        close = np.nonzero(g > 0)[0]
        return {"min_pos_err_m": float(e[i, 0]), "rot_err_at_min_pos_rad": float(e[i, 1]), "step_of_min_pos_err": i, "first_step_within_tolerance": next((int(j) for j in range(len(e)) if e[j, 0] <= K.GOAL_POS_TOL_M and e[j, 1] <= K.GOAL_ROT_TOL_RAD), None),
                "first_close_step": int(close[0]) if len(close) else None, "pos_err_at_first_close_m": float(e[close[0], 0]) if len(close) else None, "rot_err_at_first_close_rad": float(e[close[0], 1]) if len(close) else None,
                "closed_steps": int(len(close)), "gripper_command_changes": int(np.sum(np.diff(np.sign(g)) != 0)), "initial_pos_err_m": float(e[0, 0]), "initial_rot_err_rad": float(e[0, 1])}


def run(sim, ctl, pol=None, seed=0):
    """One skill execution with F028's loop. Returns the F028 outcome plus the step recorder's summary."""
    tap = Tap(ctl)
    if pol is not None:
        pol.begin(seed)
    t0 = time.time()
    o, _ = sim.run_skill(tap)
    o.update(tap.summary())
    o["wall_s"] = time.time() - t0
    if pol is not None:
        o.update({"inferences": pol.calls, "inference_s_mean": float(np.mean(pol.inference_s)), "inference_s_max": float(np.max(pol.inference_s)), "min_binary_margin": float(min(pol.margin))})
    return o


def infer(pol, obs, goal, images, seed):
    """One open-loop inference through F028's policy server (the PolicyClient protocol); nothing is executed."""
    import base64
    req = {"op": "act", "state": obs["state"].tolist(), "goal": np.asarray(goal, np.float32).tolist(), "task": K.INSTRUCTION, "shape": list(K.IMAGE_HW), "seed": int(seed),
           "images": {K.CAMERAS[c]: base64.b64encode(np.ascontiguousarray(v).tobytes()).decode() for c, v in images.items()}}
    pol.proc.stdin.write(json.dumps(req) + "\n")
    pol.proc.stdin.flush()
    rep = json.loads(pol.proc.stdout.readline())
    assert rep["ok"], rep.get("error")
    return np.asarray(rep["chunk"], float)[:K.EXEC_CHUNK, :6].clip(-1, 1).mean(0)


def probe(pol, obs, R_eef_base, seed, swap):
    """Controlled interventions on the entry observation: the goal is translated or yawed, or the images are zeroed or
    replaced, with the state, the instruction and the sampling noise held fixed."""
    g0 = obs["goal"].astype(float)
    base = infer(pol, obs, g0, obs["images"], seed)
    u = g0[1:4] / max(np.linalg.norm(g0[1:4]), 1e-9)
    out = {"goal_distance_m": float(np.linalg.norm(g0[1:4])), "base_command": base.tolist(), "base_cosine_to_goal": float(base[:3] @ u / max(np.linalg.norm(base[:3]), 1e-9)), "translation": [], "rotation": [], "images": {}}
    for d in T.GOAL_SHIFTS_M:
        g = g0.copy()
        g[1:4] += d
        dp = infer(pol, obs, g, obs["images"], seed) - base
        out["translation"].append({"delta": list(d), "change_along": float(dp[:3] @ (np.asarray(d) / 0.05)), "change_norm": float(np.linalg.norm(dp[:3]))})
    R_goal = K.rotvec_to_mat(g0[4:7]) @ R_eef_base
    for th in T.GOAL_YAWS_RAD:
        g = g0.copy()
        g[4:7] = K.mat_to_rotvec(K.rz(th) @ R_goal @ R_eef_base.T)
        dp = infer(pol, obs, g, obs["images"], seed) - base
        out["rotation"].append({"yaw_rad": float(th), "change_about_z": float(dp[5]), "translation_change_norm": float(np.linalg.norm(dp[:3]))})
    for tag, imgs in (("blank", {c: np.zeros_like(v) for c, v in obs["images"].items()}), ("swap", swap)):
        dp = infer(pol, obs, g0, imgs, seed) - base
        out["images"][tag] = {"translation_change_norm": float(np.linalg.norm(dp[:3])), "rotation_change_norm": float(np.linalg.norm(dp[3:6]))}
    out["noise_seed_only_translation_change_norm"] = float(np.linalg.norm(infer(pol, obs, g0, obs["images"], seed + 7919)[:3] - base[:3]))
    return out


def swap_images():
    z = np.load(ROOT / T.SWAP_FRAME)
    return {c: z[f"image.{c}"][0] for c in K.CAMERAS}


def entry_record(sim, obs, path, context):
    np.savez_compressed(ROOT / path, state=obs["state"], goal=obs["goal"], **{f"image.{c}": v for c, v in obs["images"].items()})
    d = sim.env.sim.data
    q = d.qpos[sim.qadr]
    return {"state": obs["state"].tolist(), "goal": obs["goal"].tolist(), "entry_file": str(path), "sim_time": obs["sim_time"],
            "joint_margin_rad": float(np.minimum(q - sim.jrange[:, 0], sim.jrange[:, 1] - q).min()), "context": context}


def policies(names, log_dir, tag=""):
    """F028 policy servers for the checkpoints, started while holding one of GPU_SLOTS file locks."""
    lock = None
    while lock is None:
        for i in range(GPU_SLOTS):
            f = open(T.TRACES / f".gpu_slot_{i}", "w")
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                lock = f
                break
            except OSError:
                f.close()
        if lock is None:
            time.sleep(2)
    return {n: W.PolicyClient(ROOT / T.CHECKPOINTS[n], str(Path(log_dir) / f"server_{n}{tag}.log")) for n in names}, lock


# ---------------------------------------------------------------------------------------------------------- binding
class Bound(W.Sim):
    """F028's harness bound to an existing environment. The attribute definitions repeat W.Sim.__init__ (which is
    tied to robosuite Lift); `interface` checks them against W.Sim on the F028 environment."""

    def bind(self, env, table_geoms):
        self.env = env
        self.robot = env.robots[0]
        r, m = self.robot, env.sim.model
        split = r.composite_controller._action_split_indexes
        assert env.action_dim == 12 and split["right"] == (0, 6) and split["right_gripper"] == (6, 7) and split["base"] == (7, 10) and split["torso"] == (10, 11), dict(split)
        self.site = r.eef_site_id["right"]
        self.base_bid = m.body_name2id(r.robot_model.root_body)
        self.qadr, self.vadr = np.array(r._ref_joint_pos_indexes), np.array(r._ref_joint_vel_indexes)
        self.fadr = np.array(r._ref_gripper_joint_pos_indexes["right"])
        self.jrange = m.jnt_range[np.array(r._ref_joint_indexes)].copy()
        grip = r.gripper["right"]
        self.pads = [list(grip.important_geoms["left_fingerpad"]), list(grip.important_geoms["right_fingerpad"])]
        self.robot_geoms = list(r.robot_model.contact_geoms) + list(grip.contact_geoms)
        self.table_geoms = table_geoms

    def grasping(self):
        return bool(self.env._check_grasp(gripper=self.robot.gripper["right"], object_geoms=self.target))

    def check_base_frame(self):
        """The base frame of the 26-D state must be the frame under the arm mount (as in F028's environment)."""
        d, m = self.env.sim.data, self.env.sim.model
        mount = d.body_xpos[m.body_name2id("robot0_link0")]
        bp = self.base_pose()
        Rm = d.body_xmat[m.body_name2id("robot0_link0")].reshape(3, 3)
        off = float(np.linalg.norm(mount[:2] - bp[:2])), float(abs((np.arctan2(Rm[1, 0], Rm[0, 0]) - bp[2] + np.pi) % (2 * np.pi) - np.pi))
        assert off[0] < 1e-6 and off[1] < 1e-6, f"base frame is not under the arm mount: {off}"
        return off

    def track_to(self, p_world, R_world, grip, tol_m, max_steps, check=None):
        """Harness pose tracker (F028's start-pose prelude law) to a world pose; returns the steps used or None."""
        for i in range(max_steps):
            p, R = self.eef()
            e_p, e_R = K.to_base(np.asarray(p_world) - p + np.array([self.base0[0], self.base0[1], 0.0]), R_world @ R.T, self.base0)
            if np.linalg.norm(e_p) < tol_m:
                return i
            self.step(K.track_action(e_p, K.mat_to_rotvec(e_R), grip))
            if check is not None and check():
                return None
        return None


class StackSim(Bound):
    def __init__(self):
        import robosuite as suite
        from robosuite.controllers import load_composite_controller_config
        cfg = load_composite_controller_config(controller=None, robot="PandaOmron")
        cfg.setdefault("composite_controller_specific_configs", {})["body_part_ordering"] = ["right", "right_gripper", "base", "torso"]
        env = suite.make("Stack", robots="PandaOmron", controller_configs=cfg, has_renderer=False, has_offscreen_renderer=True, use_camera_obs=False, control_freq=K.FPS,
                         horizon=10 ** 9, ignore_done=True, hard_reset=False, initialization_noise=None, seed=0)
        env.reset()
        m, d = env.sim.model, env.sim.data
        self.bind(env, [m.geom_id2name(i) for i in range(m.ngeom) if m.geom_id2name(i) and "table" in m.geom_id2name(i) and m.geom_contype[i]])
        self.A, self.B = env.cubeA, env.cubeB
        self.bid = {"A": env.cubeA_body_id, "B": env.cubeB_body_id}
        self.half = {"A": np.asarray(env.cubeA.size, float), "B": np.asarray(env.cubeB.size, float)}
        self.table_z = float(env.table_offset[2])
        self.R_down = d.site_xmat[self.site].reshape(3, 3).copy()
        assert self.R_down[2, 2] < -0.95
        pl, pr = (np.mean([d.geom_xpos[m.geom_name2id(g)] for g in p], axis=0) for p in self.pads)
        self.closing_angle = float(np.arctan2((pl - pr)[1], (pl - pr)[0]))
        self.select("A")
        self.check_base_frame()

    def select(self, which):
        self.cube_bid, self.target, self.cube_half = self.bid[which], (self.A if which == "A" else self.B), self.half[which]

    def pos(self, which):
        return self.env.sim.data.body_xpos[self.bid[which]].copy()

    def set_goal(self, which, xy, yaw, grasp):
        z = self.table_z + self.half[which][2]
        gp, gR = K.grasp_pose([xy[0], xy[1], z], yaw, grasp, self.R_down, self.closing_angle)
        gp[2] += self.pos(which)[2] - z                                # the settled object height (as F028)
        gpb, gRb = K.to_base(gp, gR, self.base_pose())
        self.subgoal = K.make_subgoal("reach_to_grasp", ee_pos=gpb, ee_R=gRb, object_ref=f"cube{which}")
        self.goal_world = (gp, gR)

    def reset(self, scene, stage):
        """Deterministic scene. stage 'task_start': the task's reset state. 'mid_task': after the scripted
        pick-and-place of the other cube. The prelude is not part of the skill."""
        env = self.env
        env.reset()
        d, o = env.sim.data, scene["other"]
        for cube, which, xy, yaw in ((self.A, "A", scene["cube_xy"], scene["cube_yaw"]), (self.B, "B", o["xy"], o["yaw"])):
            d.set_joint_qpos(cube.joints[0], np.array([xy[0], xy[1], self.table_z + self.half[which][2], np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]))
        env.sim.forward()
        self.base0 = self.base_pose()
        self.select("A")
        self.subgoal = K.make_subgoal("reach_to_grasp", object_ref="cubeA")
        opened = self.open_gripper(5)                                  # the task resets with the fingers half closed: open them (not part of the skill)
        a0 = self.pos("A")
        pre = self.prelude(scene, a0) if stage == "mid_task" else None
        self.select("A")
        self.cube0 = self.cube()[0]
        self.set_goal("A", scene["cube_xy"], scene["cube_yaw"], scene["grasp"])
        stop = self.monitor(False)
        moved = float(np.linalg.norm(self.cube0 - a0))
        ok = stop is None and moved < 0.002 and opened is not None and (pre is None or pre["ok"])
        return {"valid": bool(ok), "stage": stage, "open_steps": opened, "monitor_at_entry": stop, "target_moved_before_entry_m": moved, "prelude": pre, "state_hash": self.state_hash(),
                "start_goal_distance_m": float(np.linalg.norm(self.goal_world[0] - self.eef()[0])), "start_goal_angle_rad": float(np.linalg.norm(K.mat_to_rotvec(self.goal_world[1] @ self.eef()[1].T)))}

    def open_gripper(self, min_steps, max_steps=40):
        """Hold the pose with the gripper commanded open until the fingers are open (the skill's entry condition)."""
        for i in range(max_steps):
            if i >= min_steps and float(np.abs(self.env.sim.data.qpos[self.fadr]).mean()) >= K.FINGER_OPEN_M - K.FINGER_CLOSING_MARGIN_M / 2:
                return i
            self.step(K.track_action(np.zeros(3), np.zeros(3), -1.0))
        return None

    def prelude(self, scene, a0):
        """Scripted pick-and-place of the other cube: F028's scripted expert and retention lift for the pick, then the
        harness tracker: carry at the lifted height, lower, release, retreat. Entry follows immediately."""
        o = scene["other"]
        self.select("B")
        self.cube0 = self.cube()[0]
        self.set_goal("B", o["xy"], o["yaw"], o["grasp"])
        g_z = self.goal_world[0][2]
        pick, _ = self.run_skill(W.expert(self))
        info = {"ok": False, "pick_success": bool(pick["success"]), "pick_reason": pick["reason"]}
        if not pick["success"]:
            return info
        stop = {"why": None}

        def check():
            stop["why"] = stop["why"] or self.monitor(True)
            return stop["why"] is not None
        R_hold = self.eef()[1]
        z_carry = self.eef()[0][2] + (T.PLACE_LIFT_M - K.RETENTION_LIFT_M)
        steps = [self.track_to([self.eef()[0][0], self.eef()[0][1], z_carry], R_hold, 1.0, 0.004, 60, check),
                 self.track_to([o["place_xy"][0], o["place_xy"][1], z_carry], R_hold, 1.0, 0.004, 120, check),
                 self.track_to([o["place_xy"][0], o["place_xy"][1], g_z + 0.002], R_hold, 1.0, 0.003, 120, check)]
        info["transport_steps"] = steps
        if stop["why"] or any(s is None for s in steps):
            info["transport_stop"] = stop["why"] or "transport target not reached"
            return info
        info["release_steps"] = self.open_gripper(T.RELEASE_STEPS)
        p, R = self.eef()
        for _ in range(T.RETREAT_STEPS):                               # no settling: the skill is entered with the arm in motion
            pc, Rc = self.eef()
            e_p, e_R = K.to_base(p + np.array([0, 0, T.RETREAT_M]) - pc + np.array([self.base0[0], self.base0[1], 0.0]), R @ Rc.T, self.base0)
            self.step(K.track_action(e_p, K.mat_to_rotvec(e_R), -1.0))
        b = self.pos("B")
        info.update({"placed_error_m": float(np.linalg.norm(b[:2] - np.asarray(o["place_xy"]))), "other_cube_height_m": float(b[2] - self.table_z), "other_cube_released": not self.grasping(),
                     "target_moved_m": float(np.linalg.norm(self.pos("A") - a0)), "monitor": stop["why"] or self.monitor(True)})    # the moved cube is not "disturbed"
        info["ok"] = bool(info["release_steps"] is not None and info["placed_error_m"] < T.PLACED_TOL_M and info["other_cube_released"] and abs(info["other_cube_height_m"] - self.half["B"][2]) < 0.004 and info["monitor"] is None)
        return info

    def context(self):
        d = self.env.sim.data
        return {"distance_to_other_cube_m": float(np.linalg.norm(self.pos("A") - self.pos("B"))), "eef_height_above_table_m": float(self.eef()[0][2] - self.table_z),
                "eef_to_other_cube_m": float(np.linalg.norm(self.eef()[0] - self.pos("B"))), "joint_speed_max_rad_s": float(np.abs(d.qvel[self.vadr]).max())}


def stack(scenes_file, first, n, out, expert_only=False):
    scenes = json.loads(Path(scenes_file).read_text())
    todo, diag = scenes["B_stack"][first:first + n], set(scenes["diagnostic_subset"]["B_stack"])
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    (T.TRACES / "entries").mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["scene"] + json.loads(l)["group"] for l in out.read_text().splitlines() if json.loads(l)["kind"] == "done"} if out.exists() else set()
    sim = StackSim()
    pols, lock = ({}, None) if expert_only else policies(T.CHECKPOINTS, out.parent, f"_{first}")
    swap = swap_images()
    with open(out, "a") as f:
        def emit(**r):
            f.write(json.dumps(r, default=float) + "\n")
            f.flush()
        for sc in todo:
            for stage, group in (("task_start", "B1_stack_task_start"), ("mid_task", "B2_stack_mid_task")):
                if sc["id"] + group in done:
                    continue
                base = {"scene": sc["id"], "group": group, "seed": sc["seed"]}
                r0 = sim.reset(sc, stage)
                hashes = [r0["state_hash"]]
                if not r0["valid"]:
                    emit(**base, kind="eligibility", eligible=False, exclusion="1 prelude or entry state invalid" if stage == "mid_task" else "1 entry state invalid", reset=r0)
                    emit(**base, kind="done")
                    continue
                obs = sim.observe(images=True)
                ent = entry_record(sim, obs, (T.TRACES / "entries" / f"{group}_{sc['id']}.npz").relative_to(ROOT), sim.context())
                R_eef = K.to_base(*sim.eef(), sim.base_pose())[1]
                probes = {nme: probe(p, obs, R_eef, sc["seed"] * 1000, swap) for nme, p in pols.items()}
                ex = run(sim, W.expert(sim))
                runs = []
                for nme, p in pols.items():
                    for mode in (("normal", "blank") if sc["id"] in diag and stage == "mid_task" else ("normal",)):
                        r1 = sim.reset(sc, stage)
                        hashes.append(r1["state_hash"])
                        p.image_mode = mode
                        runs.append({**base, "kind": "run", "controller": nme, "mode": mode, **run(sim, p, p, sc["seed"])})
                        p.image_mode = "normal"
                emit(**base, kind="eligibility", eligible=bool(ex["success"]), exclusion=None if ex["success"] else f"2 scripted expert failed: {ex['reason']}", reset=r0,
                     restore_checked=len(hashes) - 1, restore_identical=int(sum(h == hashes[0] for h in hashes[1:])))
                emit(**base, kind="entry", **ent)
                emit(**base, kind="run", controller="expert", mode="normal", **ex)
                for nme, pr in probes.items():
                    emit(**base, kind="probe", controller=nme, probe=pr)
                for r in runs:
                    emit(**r)
                emit(**base, kind="done")
                print(sc["id"], group, "expert", ex["success"], {r["controller"] + ":" + r["mode"]: (T.outcomes(r)["reach"], T.outcomes(r)["stable_grasp"]) for r in runs}, flush=True)
    for p in pols.values():
        p.close()


def stack_hidden(scenes_file, out):
    """Post-hoc visual diagnostic (added after the main Stack results, diagnostic subset only): the same closed-loop
    runs with the other cube made invisible to the cameras. Physics, state, goal and sampling seeds are unchanged."""
    scenes = json.loads(Path(scenes_file).read_text())
    diag = set(scenes["diagnostic_subset"]["B_stack"])
    sim = StackSim()
    m = sim.env.sim.model
    gids = [i for i in range(m.ngeom) if m.geom_bodyid[i] == sim.bid["B"]]
    pols, lock = policies(T.CHECKPOINTS, Path(out).parent, "_hidden")
    with open(out, "a") as f:
        for sc in scenes["B_stack"]:
            if sc["id"] not in diag:
                continue
            for stage, group in (("task_start", "B1_stack_task_start"), ("mid_task", "B2_stack_mid_task")):
                for nme, p in pols.items():
                    r0 = sim.reset(sc, stage)
                    if not r0["valid"]:
                        continue
                    keep = m.geom_rgba[gids].copy()
                    m.geom_rgba[gids, 3] = 0.0
                    try:
                        o = run(sim, p, p, sc["seed"])
                    finally:
                        m.geom_rgba[gids] = keep
                    f.write(json.dumps({"scene": sc["id"], "group": group, "seed": sc["seed"], "kind": "run", "controller": nme, "mode": "other_cube_hidden", "state_hash_at_entry": r0["state_hash"], **o}, default=float) + "\n")
                    f.flush()
                    print(sc["id"], group, nme, T.outcomes(o)["reach"], T.outcomes(o)["stable_grasp"], flush=True)
    for p in pols.values():
        p.close()


# ---------------------------------------------------------------------------------------------------------- drawer
class DrawerSim(Bound):
    """F028's harness on the registered drawer scene. `g` is the frozen task object (v2_collect_worker.Collect)."""

    def __init__(self, g, frozen_observe, recorder, set_grasp_reference):
        import mujoco
        m = g.m
        self.g, self.frozen_observe, self.rec, self.set_ref = g, frozen_observe, recorder, set_grasp_reference
        self.bind(g.env, [])
        # Base frame. In F028's environment the robot root body (robot0_base) coincides with the mobile base and sits
        # under the arm mount. In the RoboCasa scene robot0_base is a fixed placeholder away from the robot, and the
        # body under the arm mount is the mobile base (the base body of the earlier V2 work): the same frame.
        self.base_bid = g.base_bid
        self.check_base_frame()
        self.cube_bid = g.obj_bid["obj"]
        self.target = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) for i in range(m.ngeom) if m.body_rootid[m.geom_bodyid[i]] == m.body_rootid[self.cube_bid] and m.geom_contype[i]]
        self.mon, self.stop_reason = None, None

    def begin(self, mon, goal_world):
        """Skill entry on the current (restored) state: the episode's base reference, the subgoal and the monitor."""
        self.mon, self.stop_reason = mon, None
        self.base0 = self.base_pose()
        gpb, gRb = K.to_base(goal_world[0], goal_world[1], self.base0)
        self.subgoal = K.make_subgoal("reach_to_grasp", ee_pos=gpb, ee_R=gRb, object_ref="measuring_cup")
        self.cube0 = self.cube()[0]

    def observe(self, images=False):
        obs = super().observe(images=False)
        if images:
            obs["images"] = dict(zip(T.DRAWER_CAMERAS, (np.ascontiguousarray(f) for f in self.rec.frames())))
        return obs

    def step(self, a):
        super().step(a)
        why, set_ref = self.mon.update(self.frozen_observe(float(a[6])), float(a[6]))
        if set_ref:
            self.set_ref()
        if why and self.stop_reason is None:
            self.stop_reason = why

    def monitor(self, grasped):
        return self.stop_reason

    def retention_test(self):
        """Drawer context: F028's 0.06 m vertical lift is not applicable (on the frozen expert's own verified grasp it
        drives the cup into the cabinet above the drawer; recorded per scene). The harness instead holds the pose with
        the gripper closed until the frozen monitor's own grasp confirmation (its 25-step close duration) and
        measures pad contact and in-hand motion. No lift, no expert motion."""
        p0, R0 = self.eef()
        rel0 = R0.T @ (self.cube()[0] - p0)
        for _ in range(HOLD_STEPS):
            self.step(K.track_action(np.zeros(3), np.zeros(3), 1.0))
        p, R = self.eef()
        return {"retained": bool(self.grasping() and self.mon.grasped), "rise_m": 0.0, "slip_m": float(np.linalg.norm(R.T @ (self.cube()[0] - p) - rel0)), "retention_mode": "hold"}


def drawer(scenes_file, scene_id, out_dir, expert_only=False):
    import importlib.util

    def load(name):
        spec = importlib.util.spec_from_file_location(name, ROOT / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    F18 = load("v2_f018_worker")
    F17, R, C = F18.F17, F18.R, F18.C
    scenes = json.loads(Path(scenes_file).read_text())
    sc = next(s for s in scenes["C_drawer"] if s["id"] == scene_id)
    out = ROOT / out_dir / f"seed_{sc['seed']}"
    if (out / "result.json").exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    (T.TRACES / "entries").mkdir(parents=True, exist_ok=True)
    t_wall = time.time()
    g = C.Collect(sc["seed"], "measuring_cup")
    env, d = g.env, g.d
    assert int(env.timestep) == 0
    meta, S = DS.load_episode(ROOT / sc["expert_dir"])
    assert meta["seed"] == sc["seed"]
    t_entry, t_close, tg = sc["t_entry"], sc["t_close"], sc["t_verified"]
    group = "C_drawer_pre_grasp"
    base = {"scene": sc["id"], "group": group, "seed": sc["seed"]}
    rows, base_reset = [], d.xpos[g.base_bid].copy()

    # ---- monitor context: a private copy of what the frozen, read-only observation code reads (as F017 / F018)
    keep = dict(g.__dict__)
    g.prep()
    b = g.obj_bid["obj"]
    mine = {k: v for k, v in g.__dict__.items() if k not in keep or keep[k] is not v}
    mine.update({"x": d, "dry": False, "t": 0, "trace": [], "rel0": None, "cup0": d.xpos[b].copy(), "cup_low0": float(g.verts(d)[:, 2].min()), "base0": d.xpos[g.base_bid].copy()})
    for k in list(g.__dict__):
        if k not in keep:
            del g.__dict__[k]
        else:
            g.__dict__[k] = keep[k]
    swap_keys = sorted(set(mine) | set(F17.MONITOR_ATTRS))
    MISSING = object()

    def observe(grip):
        saved = {k: g.__dict__.get(k, MISSING) for k in swap_keys}
        g.__dict__.update({k: mine[k] for k in swap_keys if k in mine})
        try:
            mine["t"] = int(env.timestep)
            g.__dict__["t"] = mine["t"]
            r = g.observe("policy", g.eef(d), g.eef_R(d), (g.eef(d), g.eef(d)), g.eef_R(d), np.zeros(3), np.zeros(3), grip)
            mine["trace"].append(r)
            return r
        finally:
            for k, v in saved.items():
                if v is MISSING:
                    g.__dict__.pop(k, None)
                else:
                    g.__dict__[k] = v

    def set_ref():
        Re = g.eef_R(d)
        mine["rel0"] = (Re.T @ (d.xpos[b] - g.eef(d)), Re.T @ d.xmat[b].reshape(3, 3))

    def mstate(mon):
        return {"mon": mon, "rel0": mine["rel0"], "t": mine["t"], "trace": list(mine["trace"])}

    def mload(s):
        mine["rel0"], mine["t"] = s["rel0"], s["t"]
        mine["trace"][:] = s["trace"]
        return s["mon"]

    rec = C.V1W.Recorder(g, out / "render", [{"id": c, "name_in_model": c} for c in T.DRAWER_CAMERAS.values()], K.IMAGE_HW[1], K.IMAGE_HW[0], None)
    sim = DrawerSim(g, observe, rec, set_ref)
    real_step = env.step
    st = {"snap": None, "fp": None, "goal": None, "expert_stop": None, "entry_dev": None, "run": 0, "best": 0, "stable_step": None, "err": [], "mon": None, "entry_violation": None}

    def planner_step(a):
        t = int(env.timestep)
        if t == tg:
            raise F17.AtCheckpoint()
        if t < t_entry:                                                # the expert's earlier stages: not part of the skill, not monitored here
            return real_step(a)
        if t == t_entry:                                               # skill entry, before the first pre_grasp action executes
            mine.update({"cup0": d.xpos[b].copy(), "base0": d.xpos[g.base_bid].copy(), "rel0": None})      # the monitor's references are taken at skill entry
            st["entry_violation"], _ = DS.RolloutMonitor(R.LIMITS).update(observe(-1.0), -1.0)
            mine["trace"].clear()
            st["mon"] = DS.RolloutMonitor(R.LIMITS)
            st["snap"], st["fp"] = F18.Snapshot(g, mstate(st["mon"])), F17.fingerprint(env, d)
            row = {"joint_pos": d.qpos[g.qadr], "eef_pos": g.eef(d), "gripper_qpos": d.qpos[g._finger_q()]}
            st["entry_dev"] = {k: float(np.abs(np.asarray(v, np.float32) - S["obs." + k][t]).max()) for k, v in row.items()}
        if t == t_close:
            st["goal"], st["close_command"] = sim.eef(), float(a[6])
        mon = st["mon"]
        r_ = real_step(a)
        why, set_r = mon.update(observe(float(a[6])), float(a[6]))
        if set_r:
            set_ref()
        if st["goal"] is not None:
            p, Rm = sim.eef()
            st["err"].append((float(np.linalg.norm(st["goal"][0] - p)), float(np.linalg.norm(K.mat_to_rotvec(st["goal"][1] @ Rm.T)))))
            st["run"] = st["run"] + 1 if (a[6] > 0 and sim.grasping()) else 0
            st["best"] = max(st["best"], st["run"])
            if st["run"] >= K.STABLE_GRASP_STEPS and st["stable_step"] is None:
                st["stable_step"] = int(env.timestep)
        if why:
            st["expert_stop"] = {"reason": why, "step": int(env.timestep)}
            raise F17.Finished()
        return r_

    orig_rr = g._retreat_reg

    def retreat_reg(c):
        rt, tr_r = orig_rr(c)
        rt, _ = DS.retreat_passthrough(rt)
        return rt, tr_r
    env.step, g._retreat_reg = planner_step, retreat_reg
    ended = "planner finished before its grasp verification"
    try:
        g.reg_task({**F17.PLANNER_CFG, "grasp_dir": str((out / "planner_grasps").relative_to(ROOT))})
    except F17.AtCheckpoint:
        ended = None
    except F17.Finished:
        ended = "monitor stop in the expert's own execution"
    finally:
        env.__dict__.pop("step", None)
        g.__dict__.pop("_retreat_reg", None)
    mon, start_violation = st["mon"], st["entry_violation"]
    expert = {"ended": ended, "stop": st["expert_stop"], "entry_violation": start_violation, "frozen_monitor_grasped": bool(mon is not None and mon.grasped), "f028_predicate_consecutive_steps": st["best"], "close_command_at_goal_step": st.get("close_command"),
              "entry_max_abs_deviation_from_recording": st["entry_dev"], "steps_entry_to_close": t_close - t_entry, "steps_entry_to_f028_stable_closure": None if st["stable_step"] is None else st["stable_step"] - t_entry,
              "pose_drift_from_goal_while_closing_max_m": max((e[0] for e in st["err"]), default=None), "pose_drift_from_goal_while_closing_max_rad": max((e[1] for e in st["err"]), default=None)}
    reason = None
    if start_violation:
        reason = "2 entry state already violates the frozen monitor"
    elif ended or st["snap"] is None or st["goal"] is None:
        reason = f"2 frozen expert did not reach a verified grasp: {ended}"
    elif not mon.grasped or st["best"] < K.STABLE_GRASP_STEPS:
        reason = "2 frozen expert grasp not confirmed by the monitor or by F028's closure predicate"
    elif max(st["entry_dev"].values()) > 1e-3:
        reason = "1 re-executed entry state differs from the recorded expert state"
    if reason is None:
        # the F028 retention lift on the expert's own grasp: is the retention metric applicable in this context?
        sim.begin(mon, st["goal"])
        ret = W.Sim.retention_test(sim)                                # F028's lift, on the expert's grasp only
        expert["retention_test_on_expert_grasp"] = {**ret, "monitor_stop": sim.stop_reason, "passed": bool(sim.stop_reason is None and ret["retained"] and ret["rise_m"] >= K.RETENTION_MIN_RISE_M and ret["slip_m"] <= K.SLIP_M)}
    restore = {"checked": 0, "identical": 0}

    def enter():
        m_ = mload(st["snap"].restore(g))
        restore["checked"] += 1
        restore["identical"] += int(F17.fingerprint(env, d) == st["fp"])
        sim.begin(m_, st["goal"])

    if reason is None:
        enter()
        obs = sim.observe(images=True)
        r0 = observe(-1.0)
        mine["trace"].pop()
        q = d.qpos[sim.qadr]
        ctx = {"arm_clearance_m": float(r0["arm_clear_m"]), "cup_clearance_m": float(r0["cup_clear_m"]), "joint_speed_max_rad_s": float(np.abs(d.qvel[sim.vadr]).max()), "base_displacement_since_reset_m": float(np.linalg.norm(d.xpos[g.base_bid] - base_reset)),
               "torso_joint": float(d.qpos[env.sim.model.get_joint_qpos_addr("mobilebase0_joint_torso_height")]) if "mobilebase0_joint_torso_height" in env.sim.model.joint_names else None}
        ent = entry_record(sim, obs, (T.TRACES / "entries" / f"{group}_{sc['id']}.npz").relative_to(ROOT), ctx)
        rows.append({**base, "kind": "entry", **ent})
        if not expert_only:
            pols, lock = policies(T.CHECKPOINTS, out)
            swap = swap_images()
            R_eef = K.to_base(*sim.eef(), sim.base_pose())[1]
            for nme, p in pols.items():
                rows.append({**base, "kind": "probe", "controller": nme, "probe": probe(p, obs, R_eef, sc["seed"] * 1000, swap)})
            for nme, p in pols.items():
                for mode in (("normal", "blank") if sc["id"] in scenes["diagnostic_subset"]["C_drawer"] else ("normal",)):
                    enter()
                    p.image_mode = mode
                    o = run(sim, p, p, sc["seed"])
                    p.image_mode = "normal"
                    o["retention_stop"] = sim.stop_reason if not o["stop"] else None
                    o["frozen_monitor"] = dict(sim.mon.diag)
                    rows.append({**base, "kind": "run", "controller": nme, "mode": mode, **o})
                    print(sc["id"], nme, mode, T.outcomes(o), o["stop"], flush=True)
            for p in pols.values():
                p.close()
            lock.close()
    rows.insert(0, {**base, "kind": "eligibility", "eligible": reason is None, "exclusion": reason, "expert": expert, "restore_checked": restore["checked"], "restore_identical": restore["identical"],
                    "steps": {"entry": t_entry, "close": t_close, "verified": tg}})
    rec.close()
    (out / "result.json").write_text(json.dumps({"rows": rows, "wall_s": time.time() - t_wall}, indent=1, default=float))
    print(sc["id"], "eligible" if reason is None else reason, round(time.time() - t_wall), "s", flush=True)
    env.close()


# ---------------------------------------------------------------------------------------------------------- interface
def interface(out):
    """What the policy and the harness depend on, in the F028 environment and in the two contexts."""
    import importlib.util
    import mujoco

    def ctl(env):
        res = {}
        for name, pc in env.robots[0].composite_controller.part_controllers.items():
            res[name] = {"class": type(pc).__name__, **{k: (np.round(np.asarray(v, float), 4).tolist() if isinstance(v, (np.ndarray, list, tuple)) else v) for k, v in vars(pc).items()
                                                        if k in ("kp", "kd", "input_max", "input_min", "output_max", "output_min", "control_dim", "control_freq", "use_ori", "input_type", "input_ref_frame", "impedance_mode", "initial_joint", "interpolator_pos")}}
        return res

    def cams(m, names):
        res = {}
        for c in names:
            i = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, c)
            res[c] = None if i < 0 else {"parent_body": mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.cam_bodyid[i]), "pos": np.round(m.cam_pos[i], 4).tolist(), "quat": np.round(m.cam_quat[i], 4).tolist(), "fovy": float(m.cam_fovy[i])}
        return res

    def desc(s, m, camnames):
        d = s.env.sim.data
        return {"site": mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_SITE, s.site), "base_body": mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, s.base_bid), "qadr": s.qadr.tolist(), "fadr": [int(x) for x in s.fadr], "joint_range": np.round(s.jrange, 4).tolist(),
                "pads": s.pads, "gripper": type(s.robot.gripper["right"]).__name__, "action_dim": int(s.env.action_dim), "control_freq": float(s.env.control_freq), "sim_timestep": float(m.opt.timestep),
                "reset_joint_pos": np.round(d.qpos[s.qadr], 4).tolist(), "reset_base_pose": np.round(s.base_pose(), 4).tolist(), "reset_eef_world": np.round(s.eef()[0], 4).tolist(),
                "torso_joint": float(d.qpos[s.env.sim.model.get_joint_qpos_addr("mobilebase0_joint_torso_height")]), "arm_mount_height_m": float(d.body_xpos[s.env.sim.model.body_name2id("robot0_link0")][2]),
                "base_frame_offset_from_arm_mount_m_rad": list(Bound.check_base_frame(s)), "reset_eef_in_base_frame": np.round(K.to_base(*s.eef(), s.base_pose())[0], 4).tolist(), "controller": ctl(s.env), "cameras": cams(m, camnames), "all_cameras": [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_CAMERA, i) for i in range(m.ncam)]}

    ref = W.Sim()
    a = desc(ref, ref.env.sim.model._model, list(K.CAMERAS))
    a.update({"R_down": np.round(ref.R_down, 5).tolist(), "closing_angle": ref.closing_angle, "table_geoms": ref.table_geoms, "robot_geoms": len(ref.robot_geoms), "table_z": ref.table_z})
    ref.env.close()
    st = StackSim()
    bdesc = desc(st, st.env.sim.model._model, list(K.CAMERAS))
    bdesc.update({"R_down": np.round(st.R_down, 5).tolist(), "closing_angle": st.closing_angle, "table_geoms": st.table_geoms, "robot_geoms": len(st.robot_geoms), "table_z": st.table_z,
                  "cube_half_sizes": {k: v.tolist() for k, v in st.half.items()}})
    st.env.close()
    import robosuite as suite
    from robosuite.controllers import load_composite_controller_config
    cfg = load_composite_controller_config(controller=None, robot="PandaOmron")
    cfg.setdefault("composite_controller_specific_configs", {})["body_part_ordering"] = ["right", "right_gripper", "base", "torso"]
    pp = suite.make("PickPlace", robots="PandaOmron", controller_configs=cfg, has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False, control_freq=K.FPS)
    pp.reset()
    mp = pp.sim.model._model
    pick_place = {"all_cameras": [mujoco.mj_id2name(mp, mujoco.mjtObj.mjOBJ_CAMERA, i) for i in range(mp.ncam)], "cameras": cams(mp, list(K.CAMERAS))}
    pp.close()
    spec = importlib.util.spec_from_file_location("v2_collect_worker", ROOT / "v2_collect_worker.py")
    C = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(C)
    scenes = json.loads((T.DOCS / "scenes.json").read_text())
    g = C.Collect(scenes["C_drawer"][0]["seed"], "measuring_cup")
    dr = DrawerSim(g, None, None, None)
    c = desc(dr, g.m, list(T.DRAWER_CAMERAS.values()))
    c.update({"environment": type(g.env).__name__, "frozen_worker_site_is_the_same": bool(g.site == dr.site), "frozen_worker_base_body": mujoco.mj_id2name(g.m, mujoco.mjtObj.mjOBJ_BODY, g.base_bid),
              "frozen_worker_base_pose": np.round([g.d.xpos[g.base_bid][0], g.d.xpos[g.base_bid][1], np.arctan2(g.d.xmat[g.base_bid][3], g.d.xmat[g.base_bid][0])], 4).tolist(), "robot_root_body": g.env.robots[0].robot_model.root_body,
              "robot_root_body_position": np.round(g.d.xpos[g.env.sim.model.body_name2id(g.env.robots[0].robot_model.root_body)], 4).tolist(), "cup_collision_geoms": len(dr.target),
              "camera_slots": T.DRAWER_CAMERAS})
    g.env.close()
    same = lambda x, y, keys: {k: x[k] == y[k] for k in keys}
    keys = ("site", "base_body", "qadr", "fadr", "joint_range", "pads", "gripper", "action_dim", "control_freq", "sim_timestep")
    cdiff = lambda x, y: {p: {k: [x["controller"][p].get(k), y["controller"][p].get(k)] for k in sorted(set(x["controller"][p]) | set(y["controller"].get(p, {}))) if x["controller"][p].get(k) != y["controller"].get(p, {}).get(k)} for p in x["controller"]}
    res = {"f028_lift": a, "stack": bdesc, "drawer": c, "pick_place_bins": pick_place,
           "stack_vs_f028": {"same": {**same(a, bdesc, keys + ("R_down", "closing_angle", "table_geoms", "robot_geoms", "table_z", "cameras", "reset_joint_pos", "reset_base_pose", "torso_joint"))}, "controller_differences": cdiff(a, bdesc)},
           "drawer_vs_f028": {"same": same(a, c, keys + ("torso_joint", "reset_joint_pos")), "controller_differences": cdiff(a, c), "cameras_f028": a["cameras"], "cameras_drawer": c["cameras"]},
           "pick_place_bins_vs_f028": {"has_all_three_cameras": all(v is not None for v in pick_place["cameras"].values()), "agentview_same_pose": pick_place["cameras"]["agentview"] == a["cameras"]["agentview"]}}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({"stack_same": res["stack_vs_f028"]["same"], "stack_ctl": res["stack_vs_f028"]["controller_differences"], "drawer_same": res["drawer_vs_f028"]["same"], "drawer_ctl": res["drawer_vs_f028"]["controller_differences"],
                      "pick_place": res["pick_place_bins_vs_f028"]}, indent=1))


if __name__ == "__main__":
    a = sys.argv
    if len(a) == 3 and a[1] == "interface":
        interface(a[2])
    elif len(a) >= 6 and a[1] == "stack":
        stack(a[2], int(a[3]), int(a[4]), a[5], "expert_only" in a[6:])
    elif len(a) == 4 and a[1] == "stack_hidden":
        stack_hidden(a[2], a[3])
    elif len(a) >= 5 and a[1] == "drawer":
        drawer(a[2], a[3], a[4], "expert_only" in a[5:])
    else:
        sys.exit(__doc__)
