#!/usr/bin/env python3
"""SCALE001-M10 handover scene tool (runs INSIDE the simulator image; GPU for rendering). TRUSTED HARNESS SIDE ONLY. PREPARED
2026-12-11 (Stage 0); pose rebuild run in Stage 1; prefix mode added in turn 61, not run yet.

  python m10_ho_scenes.py serve <out_dir>          the same JSON-line protocol as scale001_m4r1_scenes.py serve

The stacking scene tool (scale001_m4r1_scenes.py, unchanged, imported) with task handover_block and its two objects: the
block (`box`, 6 x 6 x 20 cm, dynamic) and the pad (`target_box`, static). construct(): reset the scene seed (RoboTwin's own
setup); park the block off the workspace; drive the arms to the item's joint_cmd with BOTH GRIPPERS OPEN (<= 0.1 rad per
step); put the block at its recorded pose with zero velocity (simulator facility, construction only); then close each
gripper to its recorded command over GRIP_STEPS steps (a closing gripper stops on the block, as in the recording); hold for
SETTLE steps. Valid only if the block moved at most VALID_MOVE_M from its recorded pose and the pad is where the recording
had it. After construct() nothing is teleported: physics decides; actions only through env.step.

PREFIX MODE (Stage 1R, turn 61): an item with "prefix" (the recorded actions of steps 1..T) and "expect" (the privileged
record at T) is rebuilt by RE-LIVING the recording instead: reset the scene seed, then send the recorded actions one by one
through the same env.step, nothing placed or set. Valid only under the frozen rule of m10_ho_fidelity (block, gripper
contact, finger joints at T). Only the trusted harness sends construct; a candidate's actions reach the scene only through
"step", after the host's checks, as before.

labels (trusted, never forwarded): the two object poses, the block's two end points (functional points 0 = the end that was
at the bottom at the start, 1 = the other), the pad's points, the task's OWN check_success(), the block's tilt from
vertical, which grippers touch the block, whether the grippers are open, and the measured finger joints."""
import json
import math
import os
import sys

sys.path.insert(0, "/m4")
import scale001_m4r1_scenes as S  # noqa: E402  (installs the OptiX denoiser patch, imports the RoboTwin wrapper and the sidecar)
import m10_ho_fidelity as F  # noqa: E402

np, sapien = S.np, S.sapien
OBJ, PAD = "box", "target_box"
GRIP_STEPS, PAD_TOL_M = 10, 0.001
FINGERS = ("fl_joint7", "fl_joint8", "fr_joint7", "fr_joint8")


def _tilt(q):
    w, x, y, z = q
    return math.degrees(math.acos(max(-1.0, min(1.0, abs(1 - 2 * (x * x + y * y))))))


def _points(actor, ids=(0, 1)):
    return [[float(v) for v in actor.get_functional_point(i, "pose").p] for i in ids]


def _contact(e, side):
    names = {"left": ("fl_link7", "fl_link8"), "right": ("fr_link7", "fr_link8")}[side]
    box = e.box.actor.per_scene_id
    for c in e.scene.get_contacts():                                 # as scale001_priv_recorder_b2b._contacts reads them
        a, b = c.bodies[0].entity, c.bodies[1].entity
        if (a.per_scene_id == box and b.get_name() in names) or (b.per_scene_id == box and a.get_name() in names):
            return True
    return False


def labels(e):
    p = e.box.get_pose()
    return {"objects": {OBJ: S._pose7(p), PAD: S._pose7(e.target_box.get_pose())}, "box_ends": _points(e.box), "pad_points": _points(e.target_box),
            "check_success": bool(e.check_success()), "tilt_deg": round(_tilt(list(p.q)), 2), "touching": [s for s in ("left", "right") if _contact(e, s)],
            "grippers_open": [bool(e.is_left_gripper_open()), bool(e.is_right_gripper_open())], "fingers": _fingers(e)}


def _fingers(e):
    """Measured finger joints by name (fl_joint7/8, fr_joint7/8), as the privileged recorder reads them."""
    out = {}
    for ent in {id(x): x for x in (e.robot.left_entity, e.robot.right_entity)}.values():
        names, q = [j.get_name() for j in ent.get_active_joints()], ent.get_qpos()
        out.update({n: round(float(q[i]), 6) for i, n in enumerate(names) if n in FINGERS})
    return out


class Scene(S.Scene):
    def __init__(self, out):
        self.out = out
        os.makedirs(f"{out}/obs", exist_ok=True)
        self.sc = S.SC.install(S.RT, f"{out}/rt")
        self.w = S.RT.RoboTwinEnv(task_name="handover_block", episode_index=0, n_envs=1, camera_names=list(S.RT.ROBOTWIN_CAMERA_NAMES), episode_length=10 ** 6, action_mode="joint")
        self.k, self.rt, self.hdr = 0, None, None

    def _reset(self, seed):
        self.w.reset(seed=int(seed))
        if self.rt is not None:
            self.rt.close()
        f = sorted((os.path.join(f"{self.out}/rt", x) for x in os.listdir(f"{self.out}/rt")), key=os.path.getmtime)[-1]
        self.rt = open(f)
        self.hdr = json.loads(self.rt.readline())
        return self.w._env

    def construct_prefix(self, item):
        e = self._reset(item["seed"])
        r = e.robot
        lq, rq = r.get_left_arm_real_jointState(), r.get_right_arm_real_jointState()
        self.cmd = np.array(list(lq[:6]) + [1.0] + list(rq[:6]) + [1.0], float)
        obs = None
        for a in item["prefix"]:
            obs = self._step(a)
        L = labels(e)
        ok, det = F.at_trigger({"box": L["objects"][OBJ], "touching": L["touching"], "fingers": L["fingers"]}, item["expect"])
        pad = float(np.linalg.norm(np.asarray(e.target_box.get_pose().p) - np.asarray(item["objects"][PAD][:3])))
        self.k += 1
        return {"ok": True, "header": self.hdr, "rt": self._rt_last(), "state": self.cmd.tolist(), "obs": self._obs(obs, f"c{self.k:04d}"), "settle_moved_m": det["block_m"],
                "pad_offset_m": round(pad, 5), "valid": ok and pad <= PAD_TOL_M, "fidelity": det, "prefix_steps": len(item["prefix"])}

    def construct(self, item):
        if item.get("prefix") is not None:
            return self.construct_prefix(item)
        e = self._reset(item["seed"])
        r = e.robot
        lq, rq = r.get_left_arm_real_jointState(), r.get_right_arm_real_jointState()
        self.cmd = np.array(list(lq[:6]) + [1.0] + list(rq[:6]) + [1.0], float)
        S._set_block(e, OBJ, [1.5, 1.5, 0.05, 1, 0, 0, 0])
        goal = np.asarray(item["joint_cmd"], float)
        opened = goal.copy()
        opened[[6, 13]] = 1.0
        n = max(5, int(math.ceil(np.abs(opened - self.cmd)[[0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]].max() / S.ARM_STEP)))
        start = self.cmd.copy()
        for k in range(n):
            self._step(start + (opened - start) * (k + 1) / n)
        S._set_block(e, OBJ, item["objects"][OBJ])
        for k in range(GRIP_STEPS):
            self._step(opened + (goal - opened) * (k + 1) / GRIP_STEPS)
        obs = None
        for _ in range(S.SETTLE):
            obs = self._step(goal)
        moved = float(np.linalg.norm(np.asarray(e.box.get_pose().p) - np.asarray(item["objects"][OBJ][:3])))
        pad = float(np.linalg.norm(np.asarray(e.target_box.get_pose().p) - np.asarray(item["objects"][PAD][:3])))
        self.k += 1
        return {"ok": True, "header": self.hdr, "rt": self._rt_last(), "state": self.cmd.tolist(), "obs": self._obs(obs, f"c{self.k:04d}"), "settle_moved_m": round(moved, 5),
                "pad_offset_m": round(pad, 5), "valid": moved <= S.VALID_MOVE_M and pad <= PAD_TOL_M}


if __name__ == "__main__":
    if sys.argv[1:2] == ["serve"] and len(sys.argv) == 3:
        S.Scene, S.labels = Scene, labels                             # serve() builds the scene and answers "labels" through these names
        S.serve(sys.argv[2])
    else:
        sys.exit(__doc__)
