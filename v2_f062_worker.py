"""V2-F062 diagnostic worker: F057's episode, unchanged, under read-only telemetry.

Nothing here changes what the controller, planner, observer, policy or monitors do. `run` calls v2_f057_worker.run
with the condition `fixed@<level>` (F057, the official baseline) inside taps that only copy:

  every simulator step     qpos, the action applied, the hand position, the finger opening and every object's true
                           position, yaw and uprightness (saved per episode as an .npz next to the rows)
  every policy inference   the step, the request seed, hashes of the state, goal and each image sent, the first action
                           returned and the rest of the chunk (hash; values in the .npz)
  every look               the step, every object's true pose and uprightness, and its visibility from each observer
                           camera by ray casting on the simulator's geometry (`visibility`)
  every move               the step range, every object's true pose before and after, and its speed at the end
  F061's measurements      v2_f061_worker.Measure (true-scene planner check and true clearances), unchanged

The source of every "true" quantity is the MuJoCo state of the episode's own simulator (data.qpos, body poses, geometry),
read after the controller has decided. None of it is returned to the controller.

Commands
  compose <out.jsonl> <tasks.json> <first> <n> conds=fixed@clean,fixed@nominal [scripted=1] [inner=2]
      one row per task and inner repetition; `inner` repeats each task inside the same process (same simulator and
      policy server); separate invocations are separate processes. `scripted=1`: the scripted experts instead of the
      learned policy (a reference, not the evaluated system).
  inference <out.json> <episode.npz> [repeats=5] [det=1]
      the first policy request of a recorded episode sent repeatedly to two policy servers; no simulator. `det=1`
      starts the servers with torch's deterministic algorithms switched on (a check, never used for an episode).
"""
import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import v2_f061_worker as W61  # noqa: E402

W60, G, F52, W55 = W61.W60, W61.G, W61.F52, W61.W55
VISIBLE_GROUPS = (1, 1, 1, 0, 0, 0)                                     # the geom groups mujoco.Renderer draws by default (the observer's cameras)
GRID = 4                                                                # sample points per axis inside each geom's box
MAX_SAMPLES = 240                                                       # per object
ROBOT = ("robot0", "gripper0", "mobilebase0")


def _sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def _root_name(m, b, owners):
    """Whose body is b: an object's name, "robot" or "scene"."""
    while b > 0:
        if b in owners:
            return owners[b]
        if m.body(b).name.startswith(ROBOT):
            return "robot"
        b = int(m.body_parentid[b])
    return "scene"


def visibility(sim, objects, cameras=None):
    """For each object and observer camera: of sample points inside the object, the fraction inside the image and the
    fraction whose line of sight from the camera reaches the object first; otherwise what is in the way.
    Geometry only (mj_ray on the drawn geom groups); no image is rendered and no observer code is called."""
    import mujoco
    m, d = sim.env.sim.model._model, sim.env.sim.data._data
    cameras = cameras or W60.H.CAMERAS
    hh, ww = W60.H.CAMERA_HW
    owners = {int(sim.bids[o]): o for o in objects}
    grp = np.array(VISIBLE_GROUPS, np.uint8)
    gid = np.zeros(1, np.int32)
    out = {}
    for o in objects:
        root = int(sim.bids[o])
        bodies = {b for b in range(m.nbody) if _root_name(m, b, {root: o}) == o}
        pts = []
        for g in range(m.ngeom):
            if int(m.geom_bodyid[g]) in bodies and VISIBLE_GROUPS[int(m.geom_group[g])]:
                c, h, R, p0 = m.geom_aabb[g, :3], m.geom_aabb[g, 3:], d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g]
                pts += [p0 + R @ (c + h * np.array(u)) for u in itertools.product(np.linspace(-0.8, 0.8, GRID), repeat=3)]
        pts = pts[::max(1, len(pts) // MAX_SAMPLES)]
        out[o] = {}
        for cam in cameras:
            cid = m.camera(cam).id
            cp, cR = d.cam_xpos[cid].copy(), d.cam_xmat[cid].reshape(3, 3)
            ty = np.tan(np.radians(m.cam_fovy[cid]) / 2)
            n = {"samples": 0, "in_image": 0, "seen": 0, "seen_in_image": 0, "blocked_by": {}}
            for p in pts:
                v = p - cp
                dist = float(np.linalg.norm(v))
                hit = mujoco.mj_ray(m, d, cp, v / dist, grp, 1, -1, gid)
                if hit < 0 or hit > dist + 1e-6:
                    continue                                            # the sample is outside the object's own shape
                who = _root_name(m, int(m.geom_bodyid[int(gid[0])]), owners)
                q = cR.T @ v
                inside = bool(q[2] < 0 and abs(q[0] / -q[2]) <= ty * ww / hh and abs(q[1] / -q[2]) <= ty)
                n["samples"] += 1
                n["in_image"] += inside
                if who == o:
                    n["seen"] += 1
                    n["seen_in_image"] += inside
                else:
                    n["blocked_by"][who] = n["blocked_by"].get(who, 0) + 1
            out[o][cam] = n
    return out


def _truth(sim, objects):
    out = {}
    for o in objects:
        p, R = sim.true_pose(o)
        out[o] = {"pos": [float(x) for x in p], "yaw": float(np.arctan2(R[1, 0], R[0, 0])), "up_z": float(R[2, 2])}
    return out


def _speed(sim, objects):
    import mujoco
    m, d = sim.env.sim.model._model, sim.env.sim.data._data
    out, v = {}, np.zeros(6)
    for o in objects:
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, int(sim.bids[o]), v, 0)
        out[o] = {"angular_rad_s": float(np.linalg.norm(v[:3])), "linear_m_s": float(np.linalg.norm(v[3:]))}
    return out


class Telemetry:
    """Read-only taps around one episode (see the module text)."""

    def __init__(self, sim, t):
        self.sim, self.t, self.objects = sim, t, W55._everything(sim, t)
        self.n, self.qpos, self.action, self.hand, self.obj, self.finger, self.calls, self.chunks, self.first = 0, [], [], [], [], [], [], [], None

    def installed(self):
        import contextlib

        import v2_f028_worker as W28
        import v2_f057_worker as W57
        me, sim, H = self, self.sim, W60.H

        @contextlib.contextmanager
        def cm():
            with W61.Measure(sim, self.t).installed():
                step0, move0, record0, call0 = sim.step, H.move, W57.W56.record, W28.PolicyClient.__call__

                def step(a):
                    step0(a)
                    me.qpos.append(sim.env.sim.data._data.qpos.copy())
                    me.action.append(np.asarray(a, float).copy())
                    me.hand.append(np.asarray(sim.eef()[0], float).copy())
                    me.obj.append([[*p, float(np.arctan2(R[1, 0], R[0, 0])), float(R[2, 2])] for p, R in (sim.true_pose(o) for o in me.objects)])
                    me.finger.append(float(np.abs(sim.env.sim.data._data.qpos[sim.fadr]).mean()))
                    me.n += 1

                def move(sim_, m, i, est, tgt, cid, *a, **kw):
                    info = {"step_start": me.n, "estimate": [float(x) for x in est], "target": [float(x) for x in tgt], "before": _truth(sim, me.objects)}
                    mv = move0(sim_, m, i, est, tgt, cid, *a, **kw)
                    info.update({"step_end": me.n, "after": _truth(sim, me.objects), "speed_after": _speed(sim, me.objects)})
                    mv["f062"] = info
                    return mv

                def record(sim_, t_, vo, lr):
                    out = record0(sim_, t_, vo, lr)
                    out["f062"] = {"step": me.n, "truth": _truth(sim, me.objects), "visibility": visibility(sim, me.objects)}
                    return out

                def call(self_, obs, t_):
                    fresh = not self_.queue
                    if fresh:
                        c = {"step": me.n, "call": int(self_.calls), "seed": int(self_.seed * 1000 + self_.calls), "skill": getattr(self_, "skill_id", None),
                             "state": _sha(np.asarray(obs["state"])), "goal": _sha(np.asarray(obs["goal"])), "images": {k: _sha(v) for k, v in obs["images"].items()}}
                        if me.first is None:                            # the episode's first request, kept whole (image differences between repetitions; `inference`)
                            me.first = {"state": np.asarray(obs["state"], float).copy(), "goal": np.asarray(obs["goal"], float).copy(), "seed": c["seed"], "task": str(getattr(self_, "task", "")),
                                        "images": {k: np.asarray(v).copy() for k, v in obs["images"].items()}}
                    r = call0(self_, obs, t_)
                    if fresh:
                        rest = np.asarray(self_.queue, float)
                        c.update({"first_action": _sha(np.asarray(r[0], float)), "rest_of_chunk": _sha(rest)})
                        me.calls.append(c)
                        me.chunks.append(np.concatenate([np.asarray(r[0], float).ravel(), rest.ravel()]))
                    return r

                sim.step, H.move, W57.W56.record, W28.PolicyClient.__call__ = step, move, record, call
                try:
                    yield me
                finally:
                    sim.step, H.move, W57.W56.record, W28.PolicyClient.__call__ = step0, move0, record0, call0
        return cm()

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        w = max((len(c) for c in self.chunks), default=0)
        first = {} if self.first is None else {"req_state": self.first["state"], "req_goal": self.first["goal"], "req_seed": np.array(self.first["seed"]), "req_task": np.array(self.first["task"]),
                                               **{f"req_image_{k}": v for k, v in self.first["images"].items()}}
        np.savez_compressed(path, qpos=np.array(self.qpos), action=np.array(self.action), hand=np.array(self.hand), obj=np.array(self.obj), finger=np.array(self.finger),
                            chunks=np.array([np.pad(c, (0, w - len(c))) for c in self.chunks]), call_step=np.array([c["step"] for c in self.calls], int), **first)


def run(sim, t, cond, ctl_a, ctl_b, switch=None, traj=None):
    """One F057 episode (`fixed@<level>`), unchanged, with the telemetry attached to its record."""
    import v2_f057_worker as W57
    assert cond.split("@")[0] == "fixed", cond
    tel = Telemetry(sim, t)
    with tel.installed():
        rec = W57.run(sim, t, cond, ctl_a, ctl_b, switch)
    rec["f062"] = {"steps_recorded": tel.n, "policy_calls": tel.calls, "objects": tel.objects}
    if traj is not None and tel.n:
        tel.save(traj)
    return rec


def _deterministic_server():
    """For `inference det=1` only: the same server script, started with torch's deterministic algorithms switched on.
    Returns a function that undoes the change."""
    import v2_f035_worker as X35
    popen0 = X35.subprocess.Popen
    pre = ("import torch, runpy, sys; torch.use_deterministic_algorithms(True, warn_only=True); torch.backends.cudnn.deterministic = True; "
           "torch.backends.cudnn.benchmark = False; sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')")

    def popen(cmd, *a, **kw):
        kw["env"] = {**kw.get("env", {}), "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
        return popen0([cmd[0], "-c", pre] + list(cmd[1:]), *a, **kw)
    X35.subprocess = type("subprocess", (), {**{k: getattr(X35.subprocess, k) for k in dir(X35.subprocess) if not k.startswith("__")}, "Popen": staticmethod(popen)})
    return lambda: setattr(X35, "subprocess", sys.modules["subprocess"])


def compose(out, tasks, first, n, conds, scripted=False, inner=1):
    """v2_f058_worker.compose's loop, seeds and row format, with `inner` repetitions of each task inside the process."""
    import v2_f058_worker as W58
    tasks, sims = json.loads(Path(tasks).read_text())[first:first + n], {}
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["id"], r["inner"]) for r in map(json.loads, out.read_text().splitlines())} if out.exists() else set()
    ctl_a, ctl_b, switch, pol = W58.H._controllers(out, scripted)
    with open(out, "a") as f:
        for t in tasks:
            for k in range(inner):
                if (t["id"], k) in done:
                    continue
                rec, h0 = {"id": t["id"], "seed": t["seed"], "kind": t["kind"], "set": t.get("set"), "inner": k, "scripted": bool(scripted), "conditions": {}}, None
                for cond in conds:
                    if not scripted:
                        ctl_a.seed = t["seed"] * 100                    # as v2_f058_worker.compose: the official seeds, the same in every repetition
                        ctl_a.cnt["n"] = 0
                    e = run(W55._sim_for(t, sims), t, cond, ctl_a, ctl_b, switch, traj=Path(str(out) + ".traj") / f"{t['id']}__{cond}__{k}.npz")
                    h0 = h0 or e["reset_hash"]
                    e["reset_identical"] = bool(e["reset_hash"] == h0)
                    rec["conditions"][cond] = e
                f.write(json.dumps(rec, default=float) + "\n")
                f.flush()
                print(t["id"], k, {c: (v.get("end"), v.get("steps"), len(v.get("moves", []))) for c, v in rec["conditions"].items()}, flush=True)
    if pol is not None:
        pol.close()


def inference(out, npz, repeats=5, det=False):
    """The same recorded request sent `repeats` times to one policy server, then to a second server process: are the
    replies equal? No simulator and no episode. `det=1`: both servers with deterministic algorithms."""
    import base64

    import v2_f028_skill as K28
    import v2_f039_worker as W39
    z = np.load(npz)
    req = {"op": "act", "state": z["req_state"].tolist(), "goal": z["req_goal"].tolist(), "task": str(z["req_task"]), "seed": int(z["req_seed"]),
           "images": {K28.CAMERAS[k[10:]]: base64.b64encode(z[k].tobytes()).decode() for k in z.files if k.startswith("req_image_")}, "shape": list(K28.IMAGE_HW)}
    res = {"request": str(npz), "det": bool(det), "repeats": repeats, "servers": []}
    for s in range(2):
        undo = _deterministic_server() if det else None
        try:
            pol = W39._client("joint_s1000", f"{out}.{s}")
        finally:
            if undo:
                undo()
        chunks = []
        for _ in range(repeats):
            pol.proc.stdin.write(json.dumps(req) + "\n")
            pol.proc.stdin.flush()
            rep = json.loads(pol.proc.stdout.readline())
            assert rep["ok"], rep.get("error")
            chunks.append(np.asarray(rep["chunk"], float))
        pol.close()
        res["servers"].append({"replies_equal_within_the_server": bool(all(np.array_equal(chunks[0], c) for c in chunks)), "max_abs_difference_within_the_server": float(max(np.abs(chunks[0] - c).max() for c in chunks)),
                               "first_reply": _sha(chunks[0]), "_chunk": chunks[0]})
    a, b = (s.pop("_chunk") for s in res["servers"])
    res["first_replies_equal_between_servers"], res["max_abs_difference_between_servers"] = bool(np.array_equal(a, b)), float(np.abs(a - b).max())
    Path(out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    import v2_f052_study  # noqa: F401  (registers the perturbation settings)
    cmd, a = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    kw = dict(x.split("=", 1) for x in a if "=" in x)
    a = [x for x in a if "=" not in x]
    if cmd == "compose":
        compose(a[0], a[1], int(a[2]), int(a[3]), kw["conds"].split(","), scripted=kw.get("scripted") == "1", inner=int(kw.get("inner", 1)))
    elif cmd == "inference":
        inference(a[0], a[1], repeats=int(kw.get("repeats", 5)), det=kw.get("det") == "1")
    else:
        sys.exit(__doc__)
