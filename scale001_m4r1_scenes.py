#!/usr/bin/env python3
"""SCALE001-M4-R1 SCENE TOOL (runs INSIDE the simulator image; GPU for rendering). TRUSTED HARNESS SIDE ONLY.

  python scale001_m4r1_scenes.py serve <out_dir>                    JSON lines on stdin -> one JSON line per request on
                                                                    stdout: the acquisition-side scorer's simulator
  python scale001_m4r1_scenes.py feasibility <plan.json> <out_dir>  ORACLE-ASSISTED physical-recovery feasibility on
                                                                    constructed items (diagnostic only)

CONSTRUCTED ITEM (docs/scale001/m4r1/acquisition_experience.md): {"id", "seed", "joint_cmd": [14] (the recorded
commanded joint targets at the item's trigger step), "blocks": {"block1"|"block2"|"block3": [x y z qw qx qy qz]}, ...}.
construct(): reset the scene seed (RoboTwin's own setup: same block models, colours, table, cameras); park the three
blocks off the workspace; drive the arms to joint_cmd through the normal joint-action path (<= 0.1 rad per step); put the
blocks at the item's poses with zero velocity (SIMULATOR FACILITY, construction only); hold joint_cmd for SETTLE steps.
The construction is valid only if no block moves more than VALID_MOVE_M while settling (physically consistent state).
After construct() NOTHING is teleported or edited: physics decides; actions only through env.step.

serve ops (stdin JSON line -> stdout JSON line):
  {"op": "construct", "item": {...}}  -> {"ok", "header": sidecar header, "rt": sidecar line, "state": [14], "obs": npz path, "settle_moved_m"}
  {"op": "step", "actions": [[14], ...]} -> {"ok", "rt", "state", "obs", "n"}      (actions are validated by the HOST first)
  {"op": "labels"}                    -> privileged evaluation labels (block poses, b2_on_b1, b3_on_b2): read ONLY by
                                         the trusted scorer, never forwarded to a candidate or to the coding agent
  {"op": "close"}
Observations are written as npz (the three policy cameras, uint8 HxWx3) to <out_dir>/obs/; the sidecar (frozen
scale001_m3_sidecar.py, as installed in the evaluation server) writes the runtime line (calibration, measured joints,
fingers, TCP) of every step, so the host builds the candidate's observation with scale001_m3_runtime.observation_record,
exactly as the evaluation harness does."""
import hashlib
import json
import math
import os
import sys
import time
import traceback

import numpy as np
import sapien
import sapien.render as R

_r = R.set_ray_tracing_denoiser
R.set_ray_tracing_denoiser = sapien.render.set_ray_tracing_denoiser = lambda name: _r("optix")
sys.path.insert(0, "/m4")
from lerobot.sim.integrations import robotwin as RT  # noqa: E402
import scale001_m3_sidecar as SC  # noqa: E402

BLOCKS = ("block1", "block2", "block3")
CAMS = ("head_camera", "left_camera", "right_camera")
SETTLE, VALID_MOVE_M, ARM_STEP = 15, 0.003, 0.1
EPS = np.array([0.025, 0.025, 0.012])


def _pose7(p):
    return [float(x) for x in list(p.p) + list(p.q)]


def _rigid(ent):
    return ent.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)


def _set_block(e, name, pose7):
    a = getattr(e, name).actor
    a.set_pose(sapien.Pose(pose7[:3], pose7[3:]))
    c = _rigid(a)
    if c is not None:
        c.set_linear_velocity([0.0, 0.0, 0.0])
        c.set_angular_velocity([0.0, 0.0, 0.0])


def _find_imgs(obs):
    out = {}

    def walk(o, path):
        if isinstance(o, dict):
            for k, v in o.items():
                walk(v, f"{path}.{k}" if path else str(k))
        else:
            a = np.asarray(o)
            if a.dtype == np.uint8 and a.ndim >= 3:
                for c in CAMS:
                    if path.endswith(c):
                        a = a.reshape(a.shape[-3:]) if a.ndim > 3 else a
                        out[c] = a.transpose(1, 2, 0) if a.shape[0] == 3 else a
    walk(obs, "")
    return out


def labels(e):
    P = {b: np.asarray(getattr(e, b).get_pose().p) for b in BLOCKS}
    on = lambda u, l: bool(np.all(np.abs(P[u] - np.r_[P[l][:2], P[l][2] + 0.05]) < EPS))  # noqa: E731
    return {"blocks": {b: _pose7(getattr(e, b).get_pose()) for b in BLOCKS}, "b2_on_b1": on("block2", "block1"), "b3_on_b2": on("block3", "block2"),
            "grippers_open": [bool(e.is_left_gripper_open()), bool(e.is_right_gripper_open())]}


class Scene:
    def __init__(self, out):
        self.out = out
        os.makedirs(f"{out}/obs", exist_ok=True)
        self.sc = SC.install(RT, f"{out}/rt")
        self.w = RT.RoboTwinEnv(task_name="stack_blocks_three", episode_index=0, n_envs=1, camera_names=list(RT.ROBOTWIN_CAMERA_NAMES), episode_length=10 ** 6, action_mode="joint")
        self.k, self.rt, self.hdr = 0, None, None

    def _rt_last(self):
        line = None
        for ln in self.rt:
            line = ln
        return json.loads(line) if line else None

    def _obs(self, obs, tag):
        imgs = _find_imgs(obs)
        p = f"{self.out}/obs/{tag}.npz"
        np.savez(p, **{c: imgs[c] for c in CAMS})
        return p

    def _step(self, a):
        obs, *_ = self.w.step(np.asarray(a, dtype=np.float32).reshape(14))   # RoboTwinEnv.step takes one 1-D action
        self.cmd = np.asarray(a, dtype=np.float64).reshape(14)
        return obs

    def construct(self, item):
        self.w.reset(seed=int(item["seed"]))
        e = self.w._env
        if self.rt is not None:
            self.rt.close()
        f = sorted((os.path.join(f"{self.out}/rt", x) for x in os.listdir(f"{self.out}/rt")), key=os.path.getmtime)[-1]
        self.rt = open(f)
        self.hdr = json.loads(self.rt.readline())
        r = e.robot
        lq, rq = r.get_left_arm_real_jointState(), r.get_right_arm_real_jointState()
        self.cmd = np.array(list(lq[:6]) + [1.0] + list(rq[:6]) + [1.0], float)
        for i, b in enumerate(BLOCKS):
            _set_block(e, b, [1.5 + 0.2 * i, 1.5, 0.05, 1, 0, 0, 0])
        goal = np.asarray(item["joint_cmd"], float)
        n = max(5, int(math.ceil(np.abs(goal - self.cmd)[[0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]].max() / ARM_STEP)))
        start = self.cmd.copy()
        for k in range(n):
            self._step(start + (goal - start) * (k + 1) / n)
        for b in BLOCKS:
            _set_block(e, b, item["blocks"][b])
        p0 = {b: np.asarray(getattr(e, b).get_pose().p) for b in BLOCKS}
        obs = None
        for _ in range(SETTLE):
            obs = self._step(goal)
        moved = max(float(np.linalg.norm(np.asarray(getattr(e, b).get_pose().p) - p0[b])) for b in BLOCKS)
        self.k += 1
        return {"ok": True, "header": self.hdr, "rt": self._rt_last(), "state": self.cmd.tolist(), "obs": self._obs(obs, f"c{self.k:04d}"), "settle_moved_m": round(moved, 5),
                "valid": moved <= VALID_MOVE_M}

    def step(self, actions):
        obs = None
        for a in actions:
            obs = self._step(a)
        self.k += 1
        return {"ok": True, "rt": self._rt_last(), "state": self.cmd.tolist(), "obs": self._obs(obs, f"s{self.k:04d}"), "n": len(actions)}


def serve(out):
    real = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)                                   # library prints go to stderr; replies only on the original stdout
    sc = Scene(out)
    for line in sys.stdin:
        try:
            req = json.loads(line)
            op = req.get("op")
            if op == "construct":
                rep = sc.construct(req["item"])
            elif op == "step":
                rep = sc.step(req["actions"])
            elif op == "labels":
                rep = {"ok": True, **labels(sc.w._env)}
            elif op == "close":
                real.write(json.dumps({"ok": True}) + "\n")
                break
            else:
                rep = {"ok": False, "error": f"unknown op {op}"}
        except Exception:  # noqa: BLE001
            rep = {"ok": False, "error": traceback.format_exc()[-1500:]}
        real.write(json.dumps(rep) + "\n")


# ------------------------------------------------------------------ oracle-assisted feasibility (diagnostic only)

def feasibility(plan_path, out):
    """For each constructed item and condition: the M4-R0 bounded-IK pick-and-place (scale001_m4r0_scenarios.Trial:
    same validator, same frozen bounds, same kinematics tool) re-places the item's displaced block (top) on its base,
    with ORACLE block poses (privileged) plus the declared injected offset. Not a capability; not deployable."""
    import scale001_m3_kin as K
    import scale001_m4r0_scenarios as S0
    plan = json.load(open(plan_path))
    sc = Scene(out)
    kin = None
    with open(f"{out}/feasibility.jsonl", "a") as f:
        for item in plan["items"]:
            for cond, rel in [(c, r) for c in plan["offsets_mm"] for r in plan["release_mm"]]:
                t0 = time.time()
                rec = {"item": item["id"], "kind": item["kind"], "seed": item["seed"], "offset_mm": cond, "release_mm": rel}
                try:
                    c = sc.construct(item)
                    rec.update(settle_moved_m=c["settle_moved_m"], construct_valid=c["valid"])
                    e = sc.w._env
                    if kin is None:
                        kin = K.Kinematics("/m4/robot.urdf", _pose7(e.robot.left_entity_origion_pose))
                    rec.update(trial(sc, e, kin, plan["bounds"], item, cond, rel, S0))
                except Exception:  # noqa: BLE001
                    rec.update(end="harness error", trace=traceback.format_exc()[-1500:])
                rec["wall_s"] = round(time.time() - t0, 1)
                f.write(json.dumps(rec) + "\n")
                f.flush()
                print(json.dumps({k: rec.get(k) for k in ("item", "offset_mm", "release_mm", "construct_valid", "end", "lifted", "placed", "base_disturbed_m", "wall_s")}), flush=True)


def _offset(item_id, cond, which):
    if cond == 0:
        return np.zeros(2)
    a = int(hashlib.sha256(f"scale001-m4r1|offset|{item_id}|{which}".encode()).hexdigest()[:8], 16) / 2 ** 32 * 2 * math.pi
    return cond / 1000.0 * np.array([math.cos(a), math.sin(a)])


def trial(sc, e, kin, bounds, item, cond, release_mm, S0):
    top, base = item["top"], item["base"]
    bt, bb = _pose7(getattr(e, top).get_pose()), _pose7(getattr(e, base).get_pose())
    others = {b: _pose7(getattr(e, b).get_pose()) for b in BLOCKS if b not in (top, base)}
    side = "left" if bt[0] < 0 else "right"
    if (bb[0] < 0) != (bt[0] < 0):
        side = item.get("arm") or side
    t = S0.Trial(sc.w, kin, bounds, side)
    t.cmd = sc.cmd.copy()                                       # continue from the constructed commanded state
    psi_t = S0._nearest_yaw(S0._yaw(bt[3:]), 0.0)
    psi_b = S0._nearest_yaw(S0._yaw(bb[3:]), psi_t)
    ot, ob = _offset(item["id"], cond, "pick"), _offset(item["id"], cond, "place")
    g = np.r_[np.asarray(bt[:2]) + ot, bt[2]]
    p = np.r_[np.asarray(bb[:2]) + ob, bb[2] + 0.05]
    A, Bo = getattr(e, top), getattr(e, base)
    rec = {"arm": side, "top": top, "base": base, "top_start": bt, "base_start": bb, "pick_offset_m": ot.tolist(), "place_offset_m": ob.tolist()}
    err, acts, _ws = None, [], sc.w.step

    def _logged(a):                                             # commanded actions (scorer positive-control fixture)
        acts.append([round(float(x), 6) for x in np.asarray(a).reshape(-1)[:14]])
        return _ws(a)
    sc.w.step = _logged
    try:
        t.to("open + over top block", g + [0, 0, 0.10], psi_t, grip=1.0)
        t.to("descend", g, psi_t)
        t.hold(25, grip=0.0)
        rec["fingers_after_close"] = t.fingers()
        t.to("lift", g + [0, 0, 0.12], psi_t)
        rec["top_z_after_lift"] = round(float(A.get_pose().p[2]), 4)
        t.to("over base block", p + [0, 0, 0.08], psi_b)
        t.to("descend to stack", p + [0, 0, release_mm / 1000.0], psi_b)
        t.hold(25, grip=1.0)
        t.to("retreat", p + [0, 0, 0.10], psi_b)
        t.hold(40)
    except Exception as ex:  # noqa: BLE001
        err = f"{type(ex).__name__}: {ex}"[:300]
    finally:
        del sc.w.step                                           # restore the bound method
    sc.cmd = t.cmd.copy()
    if cond == 0:
        rec["actions"] = acts
    L = labels(e)
    Bp, Tp = np.asarray(Bo.get_pose().p), np.asarray(A.get_pose().p)
    d = np.abs(Tp - np.r_[Bp[:2], Bp[2] + 0.05])
    rec.update(end=err or "completed", steps=t.steps, segments=t.log, lifted=rec.get("top_z_after_lift", 0) >= bt[2] + 0.03, placed=bool(np.all(d < EPS)),
               placed_residual_m=[round(float(x), 4) for x in d], base_disturbed_m=round(float(np.linalg.norm(Bp[:2] - np.asarray(bb[:2]))), 4),
               others_disturbed_m={b: round(float(np.linalg.norm(np.asarray(L["blocks"][b][:2]) - np.asarray(v[:2]))), 4) for b, v in others.items()},
               b2_on_b1_end=L["b2_on_b1"], b3_on_b2_end=L["b3_on_b2"])
    return rec


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "serve":
        serve(sys.argv[2])
    elif len(sys.argv) == 4 and sys.argv[1] == "feasibility":
        feasibility(sys.argv[2], sys.argv[3])
    else:
        sys.exit(__doc__)
