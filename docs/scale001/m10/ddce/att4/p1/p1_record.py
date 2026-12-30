"""ATT4-P1: passive hand-path recorder and served-checkpoint check (bench workers only; never imported by deployed code).

What it does: after each control step it COPIES numbers the simulator already holds into memory, and writes them to files
of their own between runs. It computes no clearance and no kinematics, draws no random number, and gives nothing back: no
controller, planner, policy or arm reads it (tests check this). It holds simulator truth, so its files are for offline analysis only.

How it attaches: one wrapper on the class method `v2_f028_worker.Sim.step` (the only place a control step is made) and one on
`v2_f045_worker.CounterSim.monitor` (the deployed monitor), for the life of a worker. Nothing is stored on a simulator,
environment or model object, so the matched-state snapshots and their digests cannot see it.

One row per control step (20 Hz). MuJoCo's body and geom poses, contacts and forces belong to the last of the 25 physics
substeps' START, 2 ms before the joint positions of the same row; `qpos` allows an exact recomputation. A contact that begins
and ends between two control steps is not seen, here or by the deployed monitor.

A recorder error never reaches the simulation: it is counted, and reported by `completeness`."""
import hashlib
import json
import time
from pathlib import Path

import numpy as np

FLUSH_STEPS = 400
HAND_GEOMS = ("hand_collision", "finger1_collision", "finger2_collision", "finger1_pad_collision", "finger2_pad_collision")
FIELDS = ("sim_time", "qpos_arm", "qvel_arm", "qpos_finger", "qvel_finger", "action", "gripper_cmd", "w_limit_m", "grip_pos", "grip_mat", "palm_pos", "palm_mat", "finger_pos", "finger_mat",
          "hand_geom_pos", "hand_geom_mat", "object_pos", "object_mat", "object_qpos", "active", "destination", "phase", "skill", "label", "stop", "overhead_s")
CONTACT_FIELDS = ("c_row", "c_geom", "c_dist", "c_pos", "c_normal", "c_force")


class Recorder:
    def __init__(self, out, tag, marks):
        """`marks`: p1_actions.MARKS, the dictionary in which the two actions leave their phase, width and stop (read only)."""
        self.out, self.tag, self.marks = Path(out), tag, marks
        self.source = lambda: ""                                        # the run a step belongs to; set by the bench
        self.rows, self.contacts, self.n, self.files, self.errors, self.error, self.static = [], [], 0, 0, 0, None, None
        self.model = self.ids = None
        self.held, self.busy_s = [], 0.0

    # ------------------------------------------------------------------ attach and detach (class level)
    def install(self, step_cls, monitor_cls):
        rec, step0, mon0 = self, step_cls.step, monitor_cls.monitor

        def step(sim, a):
            out = step0(sim, a)
            rec.after_step(sim, a)
            return out

        def monitor(sim, grasped):
            out = mon0(sim, grasped)
            if out and rec.rows and rec.rows[-1]["sim_time"] == float(sim.env.sim.data.time):    # not a check made before a new run's first step
                rec.rows[-1]["stop"] = str(out)
            return out
        self.held = [(step_cls, "step", step0), (monitor_cls, "monitor", mon0)]
        step_cls.step, monitor_cls.monitor = step, monitor
        self.out.mkdir(parents=True, exist_ok=True)
        return self

    def close(self):
        for c, n, f in self.held:
            setattr(c, n, f)
        self.held = []
        self._safe(self.flush)
        self._safe(self._index, {"end": True, "steps": self.n, "files": self.files, "errors": self.errors, "first_error": self.error, "overhead_s": round(self.busy_s, 3)})

    def _safe(self, f, *a):
        try:
            return f(*a)
        except Exception as x:                                          # recording may fail; the experiment must not notice
            self.errors += 1
            self.error = self.error or f"{type(x).__name__}: {x}"[:300]

    # ------------------------------------------------------------------ one row
    def after_step(self, sim, a):
        t0 = time.perf_counter()
        self.n += 1
        self._contract_stop()
        self._safe(self._row, sim, a, t0)
        self.busy_s += time.perf_counter() - t0

    def _contract_stop(self):
        """A contract stop is decided after the step it belongs to: it is attached to that row before the next one is made."""
        x = self.marks.get("stop")
        if x and self.rows:
            self.rows[-1]["stop"] = self.rows[-1]["stop"] or str(x)
        if x:
            self.marks["stop"] = None

    def _row(self, sim, a, t0):
        label = str(self.source())
        if self.rows and (label != self.rows[-1]["label"] or len(self.rows) >= FLUSH_STEPS):
            self.flush()
        m, d = sim.env.sim.model._model, sim.env.sim.data._data
        if m is not self.model:                                         # the kitchen compiles a new model at every reset
            self.flush()
            self._describe(sim, m)
        g, o = self.ids["hand"], self.ids["objects"]
        dest = getattr(sim, "dest", None) or {}
        drv = sim.env.robots[0].gripper["right"].current_action          # the live robot: `sim.robot` is the one before the last reset
        w = self.marks.get("w")
        row = {"sim_time": float(d.time), "qpos_arm": d.qpos[sim.qadr].copy(), "qvel_arm": d.qvel[sim.vadr].copy(), "qpos_finger": d.qpos[sim.fadr].copy(), "qvel_finger": d.qvel[self.ids["finger_dof"]].copy(),
               "action": np.array(a, float), "gripper_cmd": np.array(drv, float).reshape(-1)[:2] * np.ones(2), "w_limit_m": np.nan if w is None else float(w),
               "grip_pos": d.site_xpos[sim.site].copy(), "grip_mat": d.site_xmat[sim.site].copy(), "palm_pos": d.xpos[self.ids["palm"]].copy(), "palm_mat": d.xmat[self.ids["palm"]].copy(),
               "finger_pos": d.xpos[self.ids["fingers"]].copy(), "finger_mat": d.xmat[self.ids["fingers"]].copy(), "hand_geom_pos": d.geom_xpos[g].copy(), "hand_geom_mat": d.geom_xmat[g].copy(),
               "object_pos": d.xpos[o].copy(), "object_mat": d.xmat[o].copy(), "object_qpos": d.qpos[self.ids["object_qpos"]].copy(),
               "active": self.names.index(sim.obj) if sim.obj in self.names else -1, "destination": np.array([*dest["xy"], getattr(sim, "yaw_goal", np.nan)], float) if dest.get("xy") is not None else np.full(3, np.nan),
               "phase": str(self.marks.get("phase") or ""), "skill": str(getattr(sim, "subgoal", {}).get("skill", "")), "label": label, "stop": "", "overhead_s": 0.0}
        k, watch = len(self.rows), self.ids["watch"]
        hits = [(c, i) for i, c in enumerate(d.contact[:d.ncon]) if watch[c.geom1] or watch[c.geom2]] if d.ncon else []
        new = []
        for c, i in hits:
            f = np.zeros(6)
            self.mj.mj_contactForce(m, d, i, f)                         # reads m and d (const), writes f
            new.append((k, (int(c.geom1), int(c.geom2)), float(c.dist), np.array(c.pos), np.array(c.frame[:3]), f))
        self.rows.append(row)
        self.contacts += new
        row["overhead_s"] = time.perf_counter() - t0

    # ------------------------------------------------------------------ what does not change within a model
    def _describe(self, sim, m):
        import mujoco as mj
        self.mj = mj
        self.names = list(sim.names) if hasattr(sim, "names") else [sim.obj, *sim.others]
        gname = [m.geom(i).name for i in range(m.ngeom)]
        hand = [next(i for i, n in enumerate(gname) if n.endswith(h) and "gripper0" in n) for h in HAND_GEOMS]
        body = lambda i: int(m.geom_bodyid[i])                                                                   # noqa: E731
        obj_geoms = {o: [i for i, n in enumerate(gname) if n in set(sim.ogeoms[o])] for o in self.names}
        jid = {o: mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, sim.joints[o]) for o in self.names}
        watch = np.zeros(m.ngeom, bool)
        watch[hand] = True
        for i, n in enumerate(gname):
            if n.startswith(("robot0", "gripper0", "mobilebase0")):
                watch[i] = True
        for v in obj_geoms.values():
            watch[v] = True
        self.ids = {"hand": np.array(hand), "palm": body(hand[0]), "fingers": np.array([body(hand[1]), body(hand[2])]), "objects": np.array([sim.bids[o] for o in self.names]),
                    "object_qpos": np.array([np.arange(m.jnt_qposadr[jid[o]], m.jnt_qposadr[jid[o]] + 7) for o in self.names]), "watch": watch,
                    "finger_dof": np.array([int(m.jnt_dofadr[j]) for a in sim.fadr for j in range(m.njnt) if m.jnt_qposadr[j] == a])}
        geoms = []
        for owner, ids in [("hand", hand), *obj_geoms.items()]:
            for i in ids:
                g = {"id": i, "name": gname[i], "owner": owner, "type": int(m.geom_type[i]), "size": m.geom_size[i].tolist(), "pos_in_body": m.geom_pos[i].tolist(), "quat_in_body": m.geom_quat[i].tolist(), "collides": bool(m.geom_contype[i] or m.geom_conaffinity[i])}
                if m.geom_type[i] == mj.mjtGeom.mjGEOM_MESH:
                    k = m.geom_dataid[i]
                    g["mesh_vertices"] = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]].round(7).tolist()
                geoms.append(g)
        st = {"objects": self.names, "geoms": geoms, "geom_names": gname, "timestep_s": float(m.opt.timestep), "joint_range": np.asarray(sim.jrange).tolist(), "table_z_skill": float(sim.table_z),
              "world_to_skill": self._frame(sim), "half_size_m": {o: np.asarray(v, float).tolist() for o, v in getattr(sim, "half", {}).items() if o in self.names}}
        s = json.dumps(st, sort_keys=True)
        self.static = hashlib.sha256(s.encode()).hexdigest()[:16]
        f = self.out / f"model_{self.static}.json"
        if not f.exists():
            f.write_text(s + "\n")
        self.model = m

    @staticmethod
    def _frame(sim):
        if not hasattr(sim, "_to_skill"):
            return None
        o = sim._to_skill(np.zeros(3))
        return {"R": np.stack([sim._to_skill(e) - o for e in np.eye(3)], 1).tolist(), "t": o.tolist()}

    # ------------------------------------------------------------------ files
    def flush(self):
        self._contract_stop()
        rows, con = self.rows, self.contacts
        self.rows, self.contacts = [], []
        if not rows:
            return
        cols = {k: np.array([r[k] for r in rows]) for k in FIELDS if k != "label"}
        for k in ("c_row", "c_geom", "c_dist", "c_pos", "c_normal", "c_force"):
            cols[k] = np.array([c[CONTACT_FIELDS.index(k)] for c in con]) if con else np.zeros((0,))
        f = self.out / f"{self.tag}_{self.files:05d}.npz"
        self.files += 1
        np.savez_compressed(f, **cols)
        self._index({"file": f.name, "label": rows[0]["label"], "steps": len(rows), "contacts": len(con), "model": self.static, "t": [rows[0]["sim_time"], rows[-1]["sim_time"]]})

    def _index(self, x):
        with open(self.out / f"{self.tag}_index.jsonl", "a") as g:
            g.write(json.dumps({"tag": self.tag, **x}) + "\n")


def completeness(out):
    """Offline: per worker, control steps made against rows on file, and errors. A worker that was killed has no `end` line."""
    res = {}
    for f in sorted(Path(out).glob("*_index.jsonl")):
        rows = [json.loads(x) for x in f.read_text().splitlines()]
        end = next((r for r in rows if r.get("end")), None)
        got = sum(r["steps"] for r in rows if "file" in r)
        res[f.name[:-len("_index.jsonl")]] = {"rows": got, "steps": end and end["steps"], "errors": end and end["errors"], "first_error": end and end["first_error"], "overhead_s": end and end["overhead_s"],
                                              "complete": bool(end and end["steps"] == got and not end["errors"])}
    return res


def checked_policy(client_cls, expected_sha256, note):
    """Wrap the policy client's constructor: hash the weights file the SERVING process was started with, record it, and refuse a
    different one before any motion. Returns the undo function."""
    init0, own = client_cls.__init__, "__init__" in vars(client_cls)

    def __init__(self, *a, **kw):
        init0(self, *a, **kw)
        f = Path(self.proc.args[-1]).resolve() / "model.safetensors"
        h = hashlib.sha256()
        with open(f, "rb") as g:
            for b in iter(lambda: g.read(1 << 22), b""):
                h.update(b)
        x = {"path": str(f), "sha256": h.hexdigest(), "ok": h.hexdigest() == expected_sha256}
        note(x)
        if not x["ok"]:
            self.close()
            raise SystemExit("the served checkpoint is not the authorized one")
    client_cls.__init__ = __init__

    def undo():
        if own:
            client_cls.__init__ = init0
        else:
            del client_cls.__init__
    return undo
