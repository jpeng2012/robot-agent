#!/usr/bin/env python3
"""V2-F064 worker: quarter-turn yaw and placement semantics DIAGNOSIS. Nothing that acts in the official baseline is
changed: the episode is v2_f057_worker.run with the baseline observer v2_f063_observer.Contained (F063), the planner,
feasibility rules, monitors, primitives and the placement evaluator as they are.

Conditions (the observer of the episode; `@clean` or `@nominal`):

  contained      A  the baseline, under read-only telemetry
  oracle_yaw     B  a box's returned yaw is the simulator's; estimated position and size kept
  oracle_xy      C  every object's returned position is the simulator's; estimated yaw and size kept
  oracle_xy_yaw  D  both
  quarter        E  a box's fitted yaw is taken up to a quarter turn and resolved to the branch nearest the reference
                    (the goal yaw at the first look, the previous estimate later): the symmetry-equivalent
                    orientation. No simulator state is used

B, C and D put simulator truth into the returned state. They are diagnostic conditions of this file only and are not
candidates for deployment. E is a diagnostic stand-in for "the other quarter-turn hypothesis"; it is not adopted here.

Telemetry (harness only, written after each decision; never returned to the observer, planner or controller):
  look["f064"]   per task object: the cluster's fitted yaw and half-sizes, the symmetry order the observer derived, the
                 returned estimate, and the true position and rotation matrix
  move["f064"]   the full verdict of Skill B's harness (stages, class, every measured quantity), the yaw goal it was
                 judged against, and the object's true rotation matrix and position before the grasp and after the move

  geometry <out.json>                                          collision and visual geometry of every object
  compose <out.jsonl> <tasks.json> <first> <n> conds=a@l,...   scripted experts (scripted=1) or the learned policy"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2_f055_worker as W55  # noqa: E402
import v2_f057_worker as W57  # noqa: E402
import v2_f063_observer as X63  # noqa: E402

V = X63.V
MODES = {"contained": (False, False, False), "oracle_yaw": (False, True, False), "oracle_xy": (True, False, False), "oracle_xy_yaw": (True, True, False), "quarter": (False, False, True)}
QUARTER = np.pi / 2


def _yaw(R):
    return float(np.arctan2(R[1, 0], R[0, 0]))


class Diagnostic(X63.Contained):
    """F063's observer. `mode` = (oracle position, oracle yaw, quarter-turn fold); all False is the baseline exactly."""
    mode, sim = (False, False, False), None

    def _state(self, i, d):
        (x, y, yaw), h = super()._state(i, d)
        oxy, oyaw, fold = self.mode
        box = self.meta[i][0] != "round"
        if fold and box and self.period is not None and self.period[i] is not None:
            yaw = V.nearest_branch(V.pose(d, self.meta[i][0])[2], self.goal_yaw[i] if self.est[i] is None else self.est[i][2], QUARTER)
        if oxy or (oyaw and box):
            p, R = self.sim.true_pose(self.objs[i])                     # DIAGNOSTIC ONLY: simulator truth
            if oxy:
                x, y = float(p[0]), float(p[1])
            if oyaw and box:
                yaw = _yaw(R)
        return (x, y, float(yaw)), h

    def look(self, need=()):
        r, rec = super().look(need)
        rows = []
        for i, o in enumerate(self.objs):                               # harness: written after the decision
            p, R = self.sim.true_pose(o)
            c = ((rec.get("objects") or [{}] * self.n)[i] or {}).get("cluster")
            rows.append({"object": o, "class": self.meta[i][0], "fit_yaw": None if c is None else c["rect_yaw"], "fit_half": None if c is None else c["rect_half"],
                         "period": None if not self.period else self.period[i], "estimate": None if self.est[i] is None else list(self.est[i]), "goal_yaw": self.goal_yaw[i],
                         "true_xy": [float(p[0]), float(p[1])], "true_R": np.asarray(R).round(6).tolist(), "true_half": np.asarray(self.sim.half[o]).tolist()})
        rec["f064"] = rows
        return r, rec


class Tap:
    """Copies Skill B's full harness verdict and the object's true pose around each move. Read-only."""

    def __init__(self, sim):
        self.sim, self.rows, self.before = sim, [], None

    def installed(self):
        import contextlib
        sim, me, grasp0, place0 = self.sim, self, self.sim.run_grasp, self.sim.run_place

        def run_grasp(ctl, *a, **kw):
            p, R = sim.true_pose(sim.obj)
            me.before = {"object": sim.obj, "true_xy": [float(p[0]), float(p[1])], "true_R": np.asarray(R).round(6).tolist()}
            return grasp0(ctl, *a, **kw)

        def run_place(ctl, *a, **kw):
            b, x = place0(ctl, *a, **kw)
            p, R = sim.true_pose(sim.obj)
            keep = ("success", "reason", "failure_class", "stages", "stop", "steps", "timeout", "lifted", "reached_region_grasped", "grasp_lost", "released", "release_height_m", "release_xy_err_m", "hand_clear",
                    "final_xy_err_m", "final_yaw_err_rad", "final_height_err_m", "upright", "post_release_move_m", "radius_m")
            me.rows.append({"before": me.before, "verdict": {k: b.get(k) for k in keep}, "yaw_goal": float(sim.yaw_goal), "dest_xy": [float(v) for v in np.asarray(sim.dest["xy"] if isinstance(sim.dest, dict) else sim.dest)[:2]],
                            "after": {"true_xyz": [float(v) for v in p], "true_R": np.asarray(R).round(6).tolist(), "rest_z": float(sim.rest_z)}})
            return b, x

        @contextlib.contextmanager
        def cm():
            sim.run_grasp, sim.run_place = run_grasp, run_place
            try:
                yield me
            finally:
                del sim.run_grasp, sim.run_place
        return cm()


def run(sim, t, cond, ctl_a, ctl_b, switch=None):
    """One episode of v2_f057_worker.run with the condition's observer, under the F061 clearance measurement and the tap."""
    import v2_f061_worker as W61
    est, level = cond.split("@")
    make0 = W57.make_observer

    def make(spec, sim_, t_):
        if spec.split("@")[0] != "fixed":
            return make0(spec, sim_, t_)
        vo = Diagnostic(W55.Camera(sim_, spec.split("@")[1], t_["seed"]), t_)
        vo.mode, vo.sim = MODES[est], sim_
        return vo, None
    W57.make_observer = make
    tap = Tap(sim)
    try:
        with W61.Measure(sim, t).installed(), tap.installed():
            rec = W57.run(sim, t, f"fixed@{level}", ctl_a, ctl_b, switch)
    finally:
        W57.make_observer = make0
    rec["condition"] = cond
    for k in ("looks", "frames"):
        rec[k] = {cond: v for v in rec[k].values()}
    placed = [m for m in rec["moves"] if m.get("skill_b")]
    if len(placed) == len(tap.rows):
        for m, x in zip(placed, tap.rows):
            m["f064"] = x
    else:
        rec["f064_tap_mismatch"] = [len(placed), len(tap.rows)]
    return rec


def compose(out, tasks, first, n, conds, scripted=False):
    import v2_f058_worker as W58
    W58.run_any = lambda sim, t, cond, a, b, switch=None: run(sim, t, cond, a, b, switch)     # v2_f058_worker.compose, unchanged: its loop, seeds and row format
    W58.compose(out, tasks, first, n, conds, scripted=scripted)


def geometry(out):
    """Collision and visible geometry of every object of the three task sets, in its body frame: extents, and how far the
    footprint's outline (support function of the vertices, 720 directions) moves under a quarter turn, a half turn and a
    30 degree turn about the body's vertical axis through the footprint centre."""
    import mujoco
    res, sims = {}, {}
    th = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    U = np.stack([np.cos(th), np.sin(th)], 1)
    for s in ("distinct", "similar", "twin"):
        t = json.loads(Path(f"traces/v2/f063/tasks/{s}.json").read_text())[0]
        sim = W55._sim_for(t, sims)
        m, d = sim.env.sim.model._model, sim.env.sim.data._data
        mujoco.mj_forward(m, d)
        for o in W55._everything(sim, t):
            if o in res:
                continue
            bid = sim.bids[o]
            Rb, pb = d.xmat[bid].reshape(3, 3), d.xpos[bid]
            rec = {"model": sim.names[o], "shape_class": W55.M.SHAPE[o], "size_attribute_half_m": np.asarray(sim.half[o]).round(6).tolist(), "geoms": []}
            pts = {"collision": [], "visible": []}
            for g in range(m.ngeom):
                b = m.geom_bodyid[g]
                while b != bid and b != 0:
                    b = m.body_parentid[b]
                if b != bid:
                    continue
                col, typ = bool(m.geom_contype[g] or m.geom_conaffinity[g]), mujoco.mjtGeom(m.geom_type[g]).name
                shown = bool(not col and m.geom_rgba[g][3] > 0)
                if typ == "mjGEOM_MESH":
                    k = m.geom_dataid[g]
                    v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
                elif typ == "mjGEOM_BOX":
                    z = m.geom_size[g]
                    v = np.array([[a, b_, c] for a in (-z[0], z[0]) for b_ in (-z[1], z[1]) for c in (-z[2], z[2])])
                else:
                    v = np.zeros((1, 3))
                vb = (v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g] - pb) @ Rb
                mat = m.geom_matid[g]
                rec["geoms"].append({"type": typ[7:].lower(), "role": "collision" if col else "visible" if shown else "invisible helper", "vertices": int(len(v)), "textured": bool(mat >= 0 and m.mat_texid[mat].max() >= 0),
                                     "extent_body_m": (vb.max(0) - vb.min(0)).round(5).tolist()})
                if col or shown:
                    pts["collision" if col else "visible"].append(vb)
            for k, ps in pts.items():
                P = np.vstack(ps)
                ext, cen = P.max(0) - P.min(0), (P.max(0) + P.min(0)) / 2
                Q = (P - cen)[:, :2]
                r = {"vertices": int(len(P)), "half_xy_m": (ext[:2] / 2).round(5).tolist(), "half_z_m": float(ext[2] / 2), "half_side_difference_m": float(abs(ext[0] - ext[1]) / 2)}
                for name, ang in (("quarter_turn", np.pi / 2), ("half_turn", np.pi), ("turn_30_deg", np.pi / 6)):
                    c, s_ = np.cos(ang), np.sin(ang)
                    Qr = Q @ np.array([[c, -s_], [s_, c]]).T
                    r[f"outline_change_under_{name}_m"] = float(np.abs((Q @ U.T).max(0) - (Qr @ U.T).max(0)).max())
                rec[k] = r
            res[o] = rec
    Path(out).write_text(json.dumps(res, indent=1) + "\n")
    for o, r in res.items():
        print(o, r["model"], r["shape_class"], {k: {a: (round(b, 5) if isinstance(b, float) else b) for a, b in r[k].items()} for k in ("collision", "visible")})


if __name__ == "__main__":
    import v2_f052_study  # noqa: F401  (registers the perturbation settings)
    cmd, a = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    kw = dict(x.split("=", 1) for x in a if "=" in x)
    a = [x for x in a if "=" not in x]
    if cmd == "geometry":
        geometry(a[0])
    elif cmd == "compose":
        compose(a[0], a[1], int(a[2]), int(a[3]), kw["conds"].split(","), scripted=kw.get("scripted") == "1")
    else:
        print(__doc__)
