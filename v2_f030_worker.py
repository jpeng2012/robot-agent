#!/usr/bin/env python3
"""F030 simulator harness (simulator environment's Python). Evaluation only.

  python v2_f030_worker.py eligibility <protocol.json> <first> <n> <out.jsonl>    expert-only: entry construction, invariance checks, feasibility
  python v2_f030_worker.py runs <protocol.json> <first> <n> <out.jsonl>           the four conditions with both frozen checkpoints

Everything that touches the policy is F028's and F029's code, unchanged: F029's StackSim (scene, scripted
pick-and-place prelude, F028 skill loop, monitor, retention lift), F028's PolicyClient and server.

The two manipulations
  settled   after the same deterministic prelude, the velocities of the robot's degrees of freedom (arm, fingers,
            base, torso) are set to 0. Nothing else is touched: joint positions, object states, controller objects and
            the derived kinematics that the observation reads are the ones of the moving entry. The simulator is not
            re-forwarded, because the observation of the moving entry reads kinematics that are one integration
            substep old (as in every F028 frame) and a forward pass would shift the observed pose by that substep.
  hidden    the alpha of the other cube's geoms is set to 0 in the model during the skill (MuJoCo then draws neither
            the cube nor its shadow) and restored afterwards. Rendering only.

Privileged state is used by the harness only (goal, completion, scoring, the image-location diagnostics)."""
import collections
import contextlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import v2_f028_skill as K  # noqa: E402
import v2_f028_worker as W  # noqa: E402
import v2_f029_transfer as T  # noqa: E402
import v2_f029_worker as W9  # noqa: E402
import v2_f030_factorial as F  # noqa: E402

SETTLE_SPEED = 0.04                                                     # rad/s: F028's largest entry joint speed in training
FAR_PX = 8                                                              # "far from the cube": more than this many pixels from its silhouette


class Sim(W9.StackSim):
    def __init__(self):
        super().__init__()
        import mujoco
        self.mj, self.mm, self.dd = mujoco, self.env.sim.model._model, self.env.sim.data._data
        m = self.env.sim.model
        cube = {a + j for c in (self.A, self.B) for a in [int(self.mm.jnt_dofadr[self.mm.joint(c.joints[0]).id])] for j in range(6)}
        self.cube_dofs, self.robot_dofs = np.array(sorted(cube)), np.array([i for i in range(self.mm.nv) if i not in cube])
        self.gids = {w: [i for i in range(m.ngeom) if m.geom_bodyid[i] == self.bid[w]] for w in "AB"}
        self.hist = collections.deque(maxlen=7)

    def step(self, a):
        super().step(a)
        self.hist.append((self.eef()[0], float(np.abs(self.dd.qvel[self.vadr]).max())))

    def enter(self, scene, settled):
        """The mid-task entry state of F029 (deterministic replay), optionally with the robot's velocities zeroed."""
        r = self.reset(scene, "mid_task")
        r["moving_hash"] = r["state_hash"]
        if settled:
            self.dd.qvel[self.robot_dofs] = 0.0
            r["state_hash"] = self.state_hash()
        return r

    @contextlib.contextmanager
    def hidden(self, on):
        m = self.env.sim.model
        keep = m.geom_rgba[self.gids["B"]].copy()
        if on:
            m.geom_rgba[self.gids["B"], 3] = 0.0
        try:
            yield
        finally:
            m.geom_rgba[self.gids["B"]] = keep

    def seg(self, cam):
        return self.env.sim.render(camera_name=cam, width=K.IMAGE_HW[1], height=K.IMAGE_HW[0], segmentation=True)[::-1][..., 1]

    def velocities(self):
        v = np.zeros(6)
        self.mj.mj_objectVelocity(self.mm, self.dd, self.mj.mjtObj.mjOBJ_SITE, self.site, v, 0)
        d = self.dd
        return {"joint_velocity_rad_s": d.qvel[self.vadr].tolist(), "joint_speed_max_rad_s": float(np.abs(d.qvel[self.vadr]).max()), "eef_velocity_m_s": v[3:].tolist(), "eef_speed_m_s": float(np.linalg.norm(v[3:])),
                "eef_angular_speed_rad_s": float(np.linalg.norm(v[:3])), "finger_speed_max_m_s": float(np.abs(d.qvel[np.array(self.robot._ref_gripper_joint_vel_indexes["right"])]).max()),
                "cube_speed_max_m_s": float(max(np.linalg.norm(d.qvel[self.cube_dofs[:3]]), np.linalg.norm(d.qvel[self.cube_dofs[6:9]])))}


def _near(mask, r):
    out = mask.copy()
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            out |= np.roll(np.roll(mask, dy, 0), dx, 1)
    return out


def _centroid(mask):
    ys, xs = np.nonzero(mask)
    return [float(xs.mean()), float(ys.mean())] if len(xs) else None


def render_checks(sim, vis):
    """Visible vs hidden renders of the same simulator state: what changed in the images and where the cubes are."""
    with sim.hidden(True):
        hid = sim.observe(images=True)["images"]
        seg_h = {c: sim.seg(c) for c in K.CAMERAS}
    seg_v = {c: sim.seg(c) for c in K.CAMERAS}
    chk, loc = {}, {}
    for c in K.CAMERAS:
        mB, mA, mAh = np.isin(seg_v[c], sim.gids["B"]), np.isin(seg_v[c], sim.gids["A"]), np.isin(seg_h[c], sim.gids["A"])
        diff = np.abs(vis[c].astype(int) - hid[c].astype(int)).max(-1) > 0
        chk[c] = {"other_px": int(mB.sum()), "other_px_hidden": int(np.isin(seg_h[c], sim.gids["B"]).sum()), "changed_px": int(diff.sum()), "changed_px_far": int((diff & ~_near(mB, FAR_PX)).sum()),
                  "target_px": int(mA.sum()), "target_px_hidden": int(mAh.sum()), "target_px_changed": int((diff & mA & mAh).sum()), "target_occluded_fraction": float(1 - mA.sum() / mAh.sum()) if mAh.sum() else None}
        a, b = _centroid(mAh), _centroid(mB)
        loc[c] = {"target_xy_px": a, "other_xy_px": b, "target_px": int(mAh.sum()), "other_px": int(mB.sum()), "target_other_distance_px": float(np.hypot(a[0] - b[0], a[1] - b[1])) if a and b else None}
    return chk, loc, hid


def run(sim, ctl, pol=None, seed=0):
    """F029's run (F028's skill loop) plus the position error at every executed chunk boundary."""
    tap = W9.Tap(ctl)
    if pol is not None:
        pol.begin(seed)
    o, _ = sim.run_skill(tap)
    o.update(tap.summary())
    o["pos_err_mm_by_chunk"] = [round(1000 * e[0], 2) for e in tap.err[::K.EXEC_CHUNK]]
    o["first_close_minus_first_within_tolerance_steps"] = None if o["first_close_step"] is None or o["first_step_within_tolerance"] is None else o["first_close_step"] - o["first_step_within_tolerance"]
    if pol is not None:
        o.update({"inferences": pol.calls, "inference_s_mean": float(np.mean(pol.inference_s)), "min_binary_margin": float(min(pol.margin))})
    return o


def _emitter(f):
    def emit(**r):
        f.write(json.dumps(r, default=float) + "\n")
        f.flush()
    return emit


def _done(out):
    return {json.loads(l)["scene"] for l in out.read_text().splitlines() if json.loads(l)["kind"] == "done"} if out.exists() else set()


def eligibility(protocol, first, n, out):
    proto, out = json.loads(Path(protocol).read_text()), Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    (F.TRACES / "entries").mkdir(parents=True, exist_ok=True)
    done, sim = _done(out), Sim()
    with open(out, "a") as f:
        emit = _emitter(f)
        for sc in proto["scenes"][first:first + n]:
            if sc["id"] in done:
                continue
            base = {"scene": sc["id"], "seed": sc["seed"]}
            r0 = sim.enter(sc, False)
            if not r0["valid"]:
                emit(**base, kind="eligibility", eligible=False, exclusion="prelude or entry state invalid", reset=r0)
                emit(**base, kind="done")
                continue
            hist = list(sim.hist)
            qpos, sim_hash = sim.dd.qpos.copy(), sim.state_hash()
            obs = sim.observe(images=True)
            g = obs["goal"].astype(float)
            R_goal = K.rotvec_to_mat(g[4:7])
            ctl = sim.robot.part_controllers["right"]
            ent = {**sim.velocities(), **sim.context(), "goal_displacement_m": g[1:4].tolist(), "goal_distance_m": float(np.linalg.norm(g[1:4])), "goal_rotation_deg": float(np.degrees(np.linalg.norm(g[4:7]))),
                   "goal_yaw_deg": float(np.degrees(np.arctan2(R_goal[1, 0], R_goal[0, 0]))), "eef_pos_base_m": obs["state"][14:17].tolist(), "joint_pos_rad": obs["state"][:7].tolist(), "finger_qpos_m": obs["finger_qpos"].tolist(),
                   "eef_travel_last_6_steps_m": float(np.linalg.norm(hist[-1][0] - hist[0][0])), "eef_positions_last_7_steps_m": [h[0].tolist() for h in hist], "joint_speed_max_last_7_steps_rad_s": [h[1] for h in hist],
                   "robot_table_contact": bool(sim.env.check_contact(sim.robot_geoms, sim.table_geoms)), "gripper_cube_contact": bool(sim.env.check_contact(sim.robot_geoms, sim.A) or sim.env.check_contact(sim.robot_geoms, sim.B)),
                   "controller_goal_update_mode": getattr(ctl, "_goal_update_mode", None), "state_hash": sim_hash}
            chk, loc, hid = render_checks(sim, obs["images"])
            with sim.hidden(True):
                oh = sim.observe()
                hidden_same = bool(np.array_equal(oh["state"], obs["state"]) and np.array_equal(oh["goal"], obs["goal"]))
                hidden_hash = sim.state_hash() == sim_hash
            np.savez_compressed(F.TRACES / "entries" / f"{sc['id']}.npz", state=obs["state"], goal=obs["goal"], **{f"image.{c}": v for c, v in obs["images"].items()}, **{f"hidden.{c}": v for c, v in hid.items()})
            ex_m = run(sim, W.expert(sim))
            # the settled entry and what it changes
            r1 = sim.enter(sc, True)
            os_ = sim.observe(images=True)
            inv = {"moving_hash_identical": r1["moving_hash"] == sim_hash, "qpos_identical": bool(np.array_equal(sim.dd.qpos, qpos)), "state_dims_changed": np.nonzero(os_["state"] != obs["state"])[0].tolist(),
                   "goal_identical": bool(np.array_equal(os_["goal"], obs["goal"])), "images_identical": bool(all(np.array_equal(os_["images"][c], obs["images"][c]) for c in K.CAMERAS)),
                   "hidden_state_goal_identical": hidden_same, "hidden_sim_hash_identical": bool(hidden_hash), "render": chk, "settled_hash": r1["state_hash"]}
            ent["settled_joint_speed_max_rad_s"] = float(np.abs(sim.dd.qvel[sim.vadr]).max())
            ex_s = run(sim, W.expert(sim))
            # how the two entries evolve under a zero command (harness measurement, no policy)
            for tag, settled in (("natural_settle", False), ("zeroed_hold", True)):
                sim.enter(sc, settled)
                p0, steps = sim.eef()[0].copy(), None
                for i in range(40):
                    sim.step(K.track_action(np.zeros(3), np.zeros(3), -1.0))
                    if steps is None and np.abs(sim.dd.qvel[sim.vadr]).max() < SETTLE_SPEED:
                        steps = i + 1
                if tag == "natural_settle":
                    ent["natural_settle_steps"], ent["natural_settle_drift_m"] = steps or 41, float(np.linalg.norm(sim.eef()[0] - p0))     # 41: not below SETTLE_SPEED within 40 steps
                else:
                    ent["zeroed_hold_drift_m"] = float(np.linalg.norm(sim.eef()[0] - p0))
            ok_inv = inv["moving_hash_identical"] and inv["qpos_identical"] and set(inv["state_dims_changed"]) <= set(F.SETTLED_STATE_DIMS) and inv["goal_identical"] and inv["hidden_state_goal_identical"] and inv["hidden_sim_hash_identical"]
            excl = None if (ex_m["success"] and ex_s["success"] and ok_inv) else ("entry-state invariance check failed" if not ok_inv else f"scripted expert failed (moving: {ex_m['reason']}; settled: {ex_s['reason']})")
            emit(**base, kind="eligibility", eligible=excl is None, exclusion=excl, reset=r0, entry=ent, image=loc, invariance=inv)
            emit(**base, kind="expert", entry="moving", **ex_m)
            emit(**base, kind="expert", entry="settled", **ex_s)
            emit(**base, kind="done")
            print(sc["id"], "eligible" if excl is None else excl, round(ent["joint_speed_max_rad_s"], 3), inv["state_dims_changed"], flush=True)


def runs(protocol, first, n, out):
    proto, out = json.loads(Path(protocol).read_text()), Path(out)
    el = {r["scene"]: r for f in sorted(out.parent.glob("eligibility_*.jsonl")) for r in map(json.loads, f.read_text().splitlines()) if r["kind"] == "eligibility"}
    assert all(s["id"] in el for s in proto["scenes"]), "the eligibility pass must be complete before any policy run"
    done, sim, diag = _done(out), Sim(), set(proto["diagnostic_subset"])
    pols = {k: W.PolicyClient(ROOT / v, str(out.parent / f"server_{k}_{first}.log")) for k, v in proto["checkpoints"].items()}
    swap = W9.swap_images()
    with open(out, "a") as f:
        emit = _emitter(f)
        for sc in proto["scenes"][first:first + n]:
            e = el[sc["id"]]
            if sc["id"] in done or not e["eligible"]:
                continue
            base, line = {"scene": sc["id"], "seed": sc["seed"]}, {}
            for cond in proto["condition_order"]:
                c = proto["conditions"][cond]
                want = e["invariance"]["settled_hash"] if c["settled"] else e["entry"]["state_hash"]
                for k, p in pols.items():
                    r = sim.enter(sc, c["settled"])
                    with sim.hidden(c["hidden"]):
                        if sc["id"] in diag:
                            obs = sim.observe(images=True)
                            emit(**base, kind="probe", condition=cond, controller=k, probe=W9.probe(p, obs, K.to_base(*sim.eef(), sim.base_pose())[1], sc["seed"] * 1000, swap))
                        o = run(sim, p, p, sc["seed"])
                    emit(**base, kind="run", condition=cond, controller=k, restore_identical=r["state_hash"] == want, **o)
                    line[cond[0] + ":" + k] = (T.outcomes(o)["reach"], T.outcomes(o)["stable_grasp"])
            emit(**base, kind="done")
            print(sc["id"], line, flush=True)
    for p in pols.values():
        p.close()


if __name__ == "__main__":
    cmd, a = sys.argv[1], sys.argv[2:]
    {"eligibility": eligibility, "runs": runs}[cmd](a[0], int(a[1]), int(a[2]), a[3])
