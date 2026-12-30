#!/usr/bin/env python3
"""V2-F061 simulator side.

  python v2_f061_worker.py compose <out.jsonl> <tasks.json> <first> <n> conds=fixed@clean,sized@clean,... [scripted=1]

Episodes with the frozen joint_s1000 (or the scripted experts), one per condition on identical resets:
  fixed   F057: v2_f057_worker.run with v2_f057_observer.Corrected (the official baseline), unchanged
  sized   F061: the SAME v2_f057_worker.run with v2_f061_observer.Sized in place of Corrected: the only difference is
          the footprint size the observer hands to the planner (v2_f061_vision.extent). No replan (F059 is not used).
          `sized_off` is `sized` with the correction switched off (the observer returns F051's sizes): the ablation,
          which must reproduce `fixed`.
Every episode of every condition runs under the same read-only measurements (`Measure`), written to each move's record
after the decision and never returned to the controller:
  true_scene      the selected grasp candidate on the true scene (true poses and sizes, the extra object where it is):
                  the planner's clearance and joint margin for it; would the planner accept the move there at all
  estimate        the planner's margins for the selected candidate on the state the move was decided on
  clearance       during the move, per control step, the smallest distance (MuJoCo geometry distance, metres) between
                  (a) the robot and (b) the moved object while it is away from where it stood, and any OTHER object
                  (the other task objects and the extra object). Contact between the hand and the object it moves is
                  the intended grasp and is not measured here.

Phase 1: which part of the estimated geometry makes the planner refuse?

  python v2_f061_worker.py sources <out.jsonl> <f060 rows glob>
  python v2_f061_worker.py looks   <out.pkl> <tasks.json> <first> <n>      phase 2: the first look's point clouds

  python v2_f061_worker.py firstlook <out.jsonl> <looks.pkl> <tasks.json> <first> <n>
                                                                          phase 2: what each size estimate does to
                                                                          the planner at the first look (development)

`looks` runs no episode and no policy: per task and noise level the scene is reset as an episode resets it, the
UNCHANGED F057 observer takes its first look, and for every cluster it described the points the description was
computed from are kept together with the simulator's size and pose of the object (the truth is written to the
record only, after the look; the observer is given nothing).

Offline and paired: every decision the F060 diagnostic episodes recorded (state, obstacles, true poses, the first
look's size estimates) is put again to the UNCHANGED planner test, with one source of the geometry replaced by the
simulator's at a time. Nothing is executed, no policy runs, no episode is run. The simulator is needed only for what
the planner's test itself uses: the grasp candidates of a size and the inverse kinematics of the joint margin.

Sources (bits of a condition): T the moved object's size, O the other task objects' sizes, X the extra object's
footprint (position and radius), P the task objects' poses. A condition is the set of sources taken from the truth.
A decision of a whole sequence (a plan) has no single moved object: there T and O are replaced together (S), and each
single object's size on its own is reported as well.

Self-check: the conditions that F060 also computed (nothing, P, S+X, S+X+P) must give F060's recorded results.
The joint margin of a move depends on the robot's configuration at the decision, which F060 did not store: for single
moves it is taken from F060's record; a replayed SEARCH (plan) computes it from the reset configuration and is exact
only for the initial plan, so a replayed plan is reported only where the four shared conditions reproduce.
Ground truth is used here for diagnosis only; nothing of this file is part of a controller."""
import glob
import itertools
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import v2_f060_worker as W60  # noqa: E402

G, F52, M, W55 = W60.G, W60.F52, W60.M, W60.W55


def estimated_geometry(row):
    """The geometry the episode's observer fixed at its first look, from the look's record: half sizes and resting height."""
    import v2_f051_worker as F51
    looks = next(iter(row["episode"]["looks"].values()))
    first = next(lk for lk in looks if lk.get("first") and lk.get("returned"))
    geo = {}
    for o, ob in zip(row["task"]["objects"], first["objects"]):
        d = ob["cluster"]
        if M.SHAPE[o] == "cylinder":
            r = d["ring_radius"] if d["ring_centre"] is not None else d["circle_radius"]
            h = [r, r, d["height"] / 2]
        else:
            h = [d["rect_half"][0], d["rect_half"][1], d["height"] / 2]
        geo[o] = {"half": [float(x) for x in h], "rest_z": float(F51.TABLE_Z + h[2])}
    return geo


class Models:
    """Planner models of one task for any mix of estimated and true sizes (cached)."""

    def __init__(self, sim, t, est):
        self.sim, self.t, self.est, self.cache = sim, t, est, {}
        sim.set_geometry(None)
        self.true = {o: {"half": [float(x) for x in sim.half[o]], "rest_z": float(sim.true_pose(o)[0][2])} for o in t["objects"]}
        self.goal_yaw = [float(t["yaw"][i] + t["dest"][i]["yaw"]) for i in range(len(t["objects"]))]

    def model(self, true_sizes):
        """`true_sizes`: per object, True for the simulator's size."""
        key = tuple(bool(x) for x in true_sizes)
        if key not in self.cache:
            geo = {o: (self.true if key[j] else self.est)[o] for j, o in enumerate(self.t["objects"])}
            self.sim.set_geometry(geo)
            m = G.UModel(self.sim, self.t, SimpleNamespace(rest_z=[geo[o]["rest_z"] for o in self.t["objects"]], goal_yaw=self.goal_yaw))
            F52._obstacles(m, self.sim, self.t, SimpleNamespace(obstacles=[]))
            self.sim.set_geometry(None)
            self.cache[key] = m
        return self.cache[key]


def _move(m, i, st, tgt, joint):
    """The planner's test of one move as margins. The joint margin of a candidate depends on the robot's configuration
    at the decision, which is not recorded: it is taken from F060's record of the same decision (`joint`: candidate id
    -> margin; it depends only on the moved object's size and the poses, which F060 recorded in all four combinations)."""
    s = W60.move_slack(m, i, st, tgt, joint=False)
    for e in s["candidates"]:
        e["joint_rad"] = joint.get(e["id"])
    known = all(e["joint_rad"] is not None for e in s["candidates"])
    ok = [e for e in s["candidates"] if (e["joint_rad"] or -1) >= 0]
    cid = next((e["id"] for e in ok if min(e["grasp_m"], e["place_m"]) >= 0), None) if s["carry_m"] >= 0 else None     # the planner takes the first passing candidate
    best = None
    if s["carry_m"] >= 0 and s["candidates"]:
        c = max(s["candidates"], key=lambda e: min(e["grasp_m"], e["place_m"], 0 if (e["joint_rad"] or -1) >= 0 else -1))
        w = "grasp" if c["grasp_m"] <= c["place_m"] else "place"
        best = "joint margin" if min(c["grasp_m"], c["place_m"]) >= 0 else [w, *c[w + "_by"]]
    return {"option": cid, "feasible": bool(cid is not None), "joint_known": bool(known), "geometry_m": float(max(min(e["grasp_m"], e["place_m"]) for e in ok)) if ok else None,
            "geometry_any_m": s["geometry_any_m"], "carry_m": s["carry_m"], "blocking": best, "candidates": {e["id"]: [e["grasp_m"], e["place_m"], e["joint_rad"]] for e in s["candidates"]}}


def sources(out, pattern):
    rows = [json.loads(ln) for f in sorted(glob.glob(pattern)) for ln in open(f)]
    eps = {f"{e['task']['id']}@{e['level']}": e["task"] for e in json.loads((ROOT / "traces/v2/f060/episodes.json").read_text())}
    sims = {}
    with open(out, "w") as f:
        for r in rows:
            t = eps[r["key"]]
            r["task"] = t
            if not r["points"]:
                continue
            sim = W55._sim_for(t, sims)
            sim.set_geometry(None)
            F52.reset(sim, t)
            est = estimated_geometry(r)
            ms, n = Models(sim, t, est), len(t["objects"])
            rec = {"key": r["key"], "id": r["id"], "kind": r["kind"], "set": r["set"], "level": r["level"], "objects": t["objects"],
                   "half": {"estimated": [est[o]["half"] for o in t["objects"]], "true": [ms.true[o]["half"] for o in t["objects"]]},
                   "radius": {"estimated": [float(x) for x in ms.model([False] * n).rad], "true": [float(x) for x in ms.model([True] * n).rad]}, "points": []}
            for p in r["points"]:
                st = tuple(tuple(s) for s in p["st"])
                st_t = W60._with_flags(p["truth"], st)
                obst = {"0": [tuple(o) for o in p["obstacles"]], "X": [tuple(p["true_extra"])] if p["true_extra"] else []}
                d = {"index": p["index"], "kind": p["kind"], "terminal": p["terminal"], "obstacles": {"estimated": obst["0"], "true": obst["X"]}, "conditions": {}}
                if p["kind"] == "plan":
                    if p["action"] == "SELECT":
                        continue                                        # a sequence was found: nothing refused here
                    d["max_moves"] = p["max_moves"]
                    sizes = {"": [False] * n, "S": [True] * n, **{f"S{j}": [k == j for k in range(n)] for j in range(n)}}
                    for s, x, pp in itertools.product(sizes, ("", "X"), ("", "P")):
                        m = ms.model(sizes[s])
                        m._f052.obstacles = obst[x or "0"]
                        a = W60._plan(m, st_t if pp else st, p["max_moves"])
                        d["conditions"][s + x + pp or "none"] = {"action": a["action"], "reason": a.get("reason"), "moves": len(a["steps"] or [])}
                    d["f060"] = {"none": p["A"]["action"], "P": p["B1"]["action"], "SX": p["B3"]["action"], "SXP": p["B2"]["action"]}
                else:
                    i, tgt = p["object"], tuple(p["target"])
                    d["object"], d["target"] = i, list(tgt)
                    for tb, ob, x, pp in itertools.product(("", "T"), ("", "O"), ("", "X"), ("", "P")):
                        m = ms.model([bool(tb) if j == i else bool(ob) for j in range(n)])
                        m._f052.obstacles = obst[x or "0"]
                        src = p[{("", ""): "A", ("", "P"): "B1", ("T", ""): "B3", ("T", "P"): "B2"}[(tb, pp)]]
                        d["conditions"][tb + ob + x + pp or "none"] = _move(m, i, st_t if pp else st, tgt, {e["id"]: e["joint_rad"] for e in src["candidates"]})
                    if p["kind"] == "refusal":                          # the replan the controller may make at a refusal, within the moves left
                        d["moves_left"], d["replan"] = p["moves_left"], {}
                        for s, x, pp in itertools.product(("", "S"), ("", "X"), ("", "P")):
                            m = ms.model([bool(s)] * n)
                            m._f052.obstacles = obst[x or "0"]
                            d["replan"][s + x + pp or "none"] = W60._plan(m, st_t if pp else st, p["moves_left"])["action"]
                        d["f060_replan"] = {"none": p["replan"]["A"]["action"], "P": p["replan"]["B1"]["action"], "SX": p["replan"]["B3"]["action"], "SXP": p["replan"]["B2"]["action"]}
                        ref = (p.get("reference") or {}).get("move")
                        if ref:
                            d["reference"] = {x_["candidate"]: {"ok": bool(x_["ok"]), "stop": x_.get("stop")} for x_ in ref["tries"]}
                    else:
                        d["candidate"], d["outcome"] = p["candidate"], p["outcome"]
                    d["f060"] = {"none": [p["A"]["feasible"], p["A"]["geometry_m"]], "P": [p["B1"]["feasible"], p["B1"]["geometry_m"]], "TOX": [p["B3"]["feasible"], p["B3"]["geometry_m"]],
                                 "TOXP": [p["B2"]["feasible"], p["B2"]["geometry_m"]]}
                rec["points"].append(d)
            f.write(json.dumps(rec, default=float) + "\n")
            f.flush()
            print(r["key"], len(rec["points"]), flush=True)


# ------------------------------------------------------------------------------------------- evaluation episodes (F061)
CLEARANCE_MAX_M = 0.05                                                  # distances above this are recorded as this
MOVED_M = 0.002                                                         # the moved object is "away from where it stood" beyond this


class Measure:
    """Read-only harness measurements of an episode (see the module text). Nothing here is returned to the controller."""

    def __init__(self, sim, t):
        self.sim, self.t, self.last, self.acc = sim, t, None, None

    def _ids(self, names):
        m = self.sim.env.sim.model._model
        return [i for i in (m.geom(n).id for n in names) if m.geom_contype[i] or m.geom_conaffinity[i]]

    def _step(self):
        import mujoco
        sim, a = self.sim, self.acc
        m, d = sim.env.sim.model._model, sim.env.sim.data._data
        away = float(np.linalg.norm(sim.true_pose(sim.obj)[0] - a["start"])) > MOVED_M
        for o in sim.others:
            for g2 in a["others"][o]:
                for g1 in a["robot"]:
                    a["robot_m"] = min(a["robot_m"], mujoco.mj_geomDistance(m, d, g1, g2, CLEARANCE_MAX_M, None))
                if away:
                    for g1 in a["object"]:
                        a["object_m"] = min(a["object_m"], mujoco.mj_geomDistance(m, d, g1, g2, CLEARANCE_MAX_M, None))
        a["steps"] += 1

    def installed(self):
        import contextlib
        H = W60.H
        option0, move0, step0, me = G.UModel.option, H.move, self.sim.step, self

        def option(self, i, st, tgt, checked=True):
            r = option0(self, i, st, tgt, checked)
            if not isinstance(self.obs, G.Observer):                    # the episode's model, not the harness's model of the true scene
                me.last = (int(i), tuple(tuple(x) for x in st), tuple(tgt), r, self)
            return r

        def step(a):
            step0(a)
            if me.acc is not None:
                me._step()

        def move(sim, m, i, est, tgt, cid, *a, **kw):
            out = {}
            if me.last is not None and me.last[0] == i and me.last[3] == cid and np.allclose(me.last[2], tgt):
                e = next((c for c in W60.move_slack(m, i, me.last[1], tuple(tgt))["candidates"] if c["id"] == cid), None)
                out["estimate"] = None if e is None else {"clearance_m": float(min(e["grasp_m"], e["place_m"])), "joint_rad": e["joint_rad"]}
            ts = F52._on_truth(sim, self.t, lambda hm: W60.move_slack(hm, i, hm.truth(), tuple(tgt)))
            c = next((c for c in ts["candidates"] if c["id"] == cid), None)
            out["true_scene"] = {"planner_accepts_the_move": bool(ts["feasible"]), "candidate_known": c is not None,
                                 **({} if c is None else {"clearance_m": float(min(c["grasp_m"], c["place_m"])), "joint_rad": c["joint_rad"], "nearest": c["grasp_by"] if c["grasp_m"] <= c["place_m"] else c["place_by"]})}
            o = m.objs[i]
            names = [x for x in list(sim.ogeoms) if x != o]
            me.acc = {"robot": me._ids(sim.all_robot), "object": me._ids(sim.ogeoms[o]), "others": {x: me._ids(sim.ogeoms[x]) for x in names}, "start": np.array(sim.true_pose(o)[0], float),
                      "robot_m": CLEARANCE_MAX_M, "object_m": CLEARANCE_MAX_M, "steps": 0}
            try:
                mv = move0(sim, m, i, est, tgt, cid, *a, **kw)
            finally:
                acc, me.acc = me.acc, None
            out["clearance"] = {"robot_to_other_objects_m": float(acc["robot_m"]), "moved_object_to_other_objects_m": float(acc["object_m"]), "steps_measured": int(acc["steps"])}
            mv["measured"] = out
            return mv

        @contextlib.contextmanager
        def cm():
            G.UModel.option, H.move, self.sim.step = option, move, step
            try:
                yield self
            finally:
                G.UModel.option, H.move = option0, move0
                del self.sim.step                                       # the instance attribute: the class's method is back
        return cm()


def run(sim, t, cond, ctl_a, ctl_b, switch=None, measure=True):
    """One episode. `fixed`: v2_f057_worker.run. `sized` / `sized_off`: the same function with the acting observer
    replaced (make_observer is the one place v2_f057_worker builds it); the record's keys are renamed to the condition."""
    import contextlib

    import v2_f057_worker as W57
    import v2_f061_observer as O61
    est, level = cond.split("@")
    make0 = W57.make_observer

    def make(spec, sim_, t_):
        if spec.split("@")[0] != "fixed" or est == "fixed":
            return make0(spec, sim_, t_)
        vo = (O61.SizedOff if est == "sized_off" else O61.Sized)(W55.Camera(sim_, spec.split("@")[1], t_["seed"]), t_)
        return vo, None
    W57.make_observer = make
    try:
        with (Measure(sim, t).installed() if measure else contextlib.nullcontext()):
            rec = W57.run(sim, t, f"fixed@{level}", ctl_a, ctl_b, switch)
    finally:
        W57.make_observer = make0
    if est != "fixed":
        rec["condition"] = cond
        for k in ("looks", "frames"):
            rec[k] = {cond: v for v in rec[k].values()}
    return rec


def compose(out, tasks, first, n, conds, scripted=False, measure=True):
    import v2_f058_worker as W58
    W58.run_any = lambda sim, t, cond, a, b, switch=None: run(sim, t, cond, a, b, switch, measure=measure)     # v2_f058_worker.compose, unchanged: its loop, seeds and row format
    W58.compose(out, tasks, first, n, conds, scripted=scripted)


def looks(out, tasks, first, n):
    import pickle

    import v2_f057_worker as W57
    import v2_f052_observer as O52
    V = O52.V
    ts, sims, rows = json.loads(Path(tasks).read_text())[first:first + n], {}, []
    describe0, support0, stash = V.describe, V._support, {}
    key = lambda d: (round(d["rect_centre"][0], 9), round(d["rect_centre"][1], 9))     # noqa: E731

    def describe(P, W, table_z):
        d = describe0(P, W, table_z)
        if d is not None:
            stash[key(d)] = {"points": np.array(P, np.float32), "pixel_m": np.array(W, np.float32)}
        return d

    def support(d, C, E, idx, n_views):
        stash[key(d)]["camera"] = np.array(C[idx], np.int8)
        return support0(d, C, E, idx, n_views)
    V.describe, V._support = describe, support
    try:
        for t in ts:
            sim = W55._sim_for(t, sims)
            for level in ("clean", "nominal"):
                W57._restore(sim)
                sim.set_geometry(None)
                sim.refresh_object_input = False
                if not F52.reset(sim, t)["valid"]:
                    continue
                sim.look_id = 0
                vo, _ = W57._observer(f"fixed@{level}", sim, t)
                stash.clear()
                sim.new_look()
                r, lr = vo.look()
                row = {"id": t["id"], "seed": t["seed"], "kind": t.get("kind"), "set": t.get("set"), "level": level, "returned": r is not None, "table_z": float(O52.TABLE_Z), "objects": [], "extra": None}
                if r is not None:
                    used = set()
                    for i, o in enumerate(t["objects"]):
                        d = lr["objects"][i]["cluster"]
                        p, R = sim.true_pose(o)
                        used.add(key(d))
                        row["objects"].append({"name": o, "shape": M.SHAPE[o], "cluster": {k: v for k, v in d.items() if k != "appearance"}, **stash[key(d)], "true_half": [float(x) for x in sim.half[o]],
                                               "true_xy": [float(p[0]), float(p[1])], "true_yaw": float(W60.H._yaw(R)), "estimated_half": [float(x) for x in vo.geometry[o]["half"]]})
                    if t.get("distractor"):
                        o = t["distractor"]["object"]
                        p, R = sim.true_pose(o)
                        rest = [(k, v) for k, v in stash.items() if k not in used and "camera" in v]
                        if rest:
                            k, v = min(rest, key=lambda kv: np.hypot(kv[0][0] - p[0], kv[0][1] - p[1]))
                            if np.hypot(k[0] - p[0], k[1] - p[1]) < 0.03:
                                row["extra"] = {"name": o, "shape": M.SHAPE[o], **v, "true_half": [float(x) for x in sim.half[o]], "true_xy": [float(p[0]), float(p[1])], "true_yaw": float(W60.H._yaw(R)),
                                                "estimated_obstacles": [list(x) for x in vo.obstacles]}
                rows.append(row)
                print(t["id"], level, row["returned"], len(row["objects"]), row["extra"] is not None, flush=True)
    finally:
        V.describe, V._support = describe0, support0
    with open(out, "wb") as f:
        pickle.dump(rows, f)


SIZES = ["union", "registered", "largest_camera", "true"]


def firstlook(out, looks_pkl, tasks, first, n):
    """Development comparison of size estimates at the first look, planner only: the initial plan and each object's
    direct move to its goal under F051's size (union), the two alternatives of v2_f061_vision.extent and the true
    sizes. Positions are the look's own estimates (cluster centres), yaw the true one, in every variant; the extra
    object stands at its estimated centre. Each selected candidate is also measured on the true scene."""
    import pickle

    import v2_f061_vision as X
    V = X.V
    rows = pickle.load(open(looks_pkl, "rb"))[first:first + n]
    ts, sims = {t["id"]: t for t in json.loads(Path(tasks).read_text())}, {}
    with open(out, "w") as f:
        for r in rows:
            if not r["returned"]:
                continue
            t = ts[r["id"]]
            sim = W55._sim_for(t, sims)
            sim.set_geometry(None)
            F52.reset(sim, t)
            nobj, objs = len(t["objects"]), r["objects"]
            true = {o["name"]: {"half": [float(x) for x in sim.half[o["name"]]], "rest_z": float(sim.true_pose(o["name"])[0][2])} for o in objs}
            ext = [None if o["shape"] == "cylinder" else X.extent(o["points"], o["camera"], o["pixel_m"], o["cluster"]["rect_yaw"]) for o in objs]
            st = []
            for o in objs:
                d = o["cluster"]
                c = (d["ring_centre"] if d["ring_centre"] is not None else d["circle_centre"]) if o["shape"] == "cylinder" else d["rect_centre"]
                st.append((float(c[0]), float(c[1]), float(o["true_yaw"]), 0))
            st, st_true = tuple(st), tuple((o["true_xy"][0], o["true_xy"][1], o["true_yaw"], 0) for o in objs)
            ex, obst = r["extra"], {k: [] for k in SIZES}
            if ex is not None:
                d = V.describe(ex["points"].astype(float), ex["pixel_m"].astype(float), r["table_z"])
                e = X.extent(ex["points"], ex["camera"], ex["pixel_m"], d["rect_yaw"])
                for k in SIZES:
                    obst[k] = [(float(d["rect_centre"][0]), float(d["rect_centre"][1]), float(np.hypot(*(ex["true_half"][:2] if k == "true" else e[k]))))]
                true_obst = [(float(ex["true_xy"][0]), float(ex["true_xy"][1]), float(np.hypot(*ex["true_half"][:2])))]
            else:
                true_obst = []
            goal_yaw = [float(t["yaw"][i] + t["dest"][i]["yaw"]) for i in range(nobj)]

            def model(k):
                geo = {o["name"]: (true[o["name"]] if k == "true" else {"half": [*(o["estimated_half"][:2] if e_ is None else e_[k]), o["estimated_half"][2]], "rest_z": float(r["table_z"] + o["estimated_half"][2])})
                       for o, e_ in zip(objs, ext)}
                sim.set_geometry(geo)
                m = G.UModel(sim, t, SimpleNamespace(rest_z=[geo[o["name"]]["rest_z"] for o in objs], goal_yaw=goal_yaw))
                F52._obstacles(m, sim, t, SimpleNamespace(obstacles=obst[k]))
                sim.set_geometry(None)
                return m
            hm = model("true")
            rec = {"id": r["id"], "kind": r["kind"], "set": r["set"], "level": r["level"], "objects": [o["name"] for o in objs], "sizes": {}}
            for k in SIZES:
                m = hm if k == "true" else model(k)
                m._f052.obstacles = obst[k]
                plan = W60._plan(m, st, G.MAX_MOVES)
                d = {"radius": [float(x) for x in m.rad], "obstacle_radius": [o[2] for o in obst[k]], "plan": plan["action"], "reason": plan.get("reason"), "moves": []}
                for i in m.unsat(st):
                    cid = m.option(i, st, m.goal[i])
                    mv = {"object": i, "option": cid}
                    if cid is not None:                                 # the selected candidate on the true scene (true sizes, true poses, the extra object where it is)
                        hm._f052.obstacles = true_obst
                        s = W60.move_slack(hm, i, st_true, hm.goal[i])
                        c = next((e_ for e_ in s["candidates"] if e_["id"] == cid), None)
                        mv["true_scene"] = None if c is None else {"clearance_m": float(min(c["grasp_m"], c["place_m"])), "joint_rad": c["joint_rad"], "carry_m": s["carry_m"]}
                    d["moves"].append(mv)
                rec["sizes"][k] = d
            f.write(json.dumps(rec, default=float) + "\n")
            f.flush()
            print(r["id"], r["level"], {k: rec["sizes"][k]["plan"] for k in SIZES}, flush=True)


if __name__ == "__main__":
    import v2_f052_study  # noqa: F401  (registers the perturbation settings)
    cmd, a = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    kw = dict(x.split("=", 1) for x in a if "=" in x)
    a = [x for x in a if "=" not in x]
    if cmd == "compose":
        compose(a[0], a[1], int(a[2]), int(a[3]), kw["conds"].split(","), scripted=kw.get("scripted") == "1", measure=kw.get("measure", "1") == "1")
    elif cmd == "sources":
        sources(a[0], a[1])
    elif cmd == "firstlook":
        firstlook(a[0], a[1], a[2], int(a[3]), int(a[4]))
    elif cmd == "looks":
        looks(a[0], a[1], int(a[2]), int(a[3]))
    else:
        sys.exit(__doc__)
