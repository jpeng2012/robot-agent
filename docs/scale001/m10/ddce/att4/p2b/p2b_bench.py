"""ATT4-P2B bench: is there a scene in which none of the robot's existing actions can work, and an added one does? (simulation only, hand-written, no agent)

  python p2b_bench.py status | jobs | go-template        CPU only
  python p2b_bench.py launch                              once, one worker; needs GO_att4_p2b.json

Job 0: the 16 mm cube on the bare counter, 8 scenes, six paired conditions each (CELLS). Then one job per scene of p2b_selected.json, every trial from the
scene's own reset, whose state must be the same every time:
  holder   alone, wide x 3, narrow x 3, alone-narrow:learned, narrow:learned x 3
  blocks   alone, wide x 3, clear x 3
  roomy    alone, open x 3, alone:learned, open:learned
Arms: `open` deployed grasps, hand fully open; `wide` the same action with 44 more goals (directions, heights); `clear` things put aside first (the deployed search);
`narrow` contract N; `alone` the same cube, start and destination without its surroundings. Each runs the existing scripted controller, `:learned` the
frozen learned skill. That is used near other objects only if it managed the cube in the matching condition in job 0 (gate.json, judged from the recorded paths)
and alone in that scene.

EVERY motion passes contract H's check (narrow: contract N), also one the deployed check accepts, and runs under the live guard.
Reuse: ATT4-P2's safety watch, set-up without motion, contract H and its guard (p2_safe, p2_bench), ATT4-P1's held opening and recorder (p1_actions, p1_record), F049's executor."""
import contextlib
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "p2")]
import p2_bench as B2  # noqa: E402

BN, PI, ROOT, sha = B2.BN, B2.PI, B2.ROOT, B2.sha
EXPERIMENT = "ATT4-P2B"
GO, PROTOCOL, CONTRACT_N = HERE / "GO_att4_p2b.json", HERE / "ATT4_P2B_PROTOCOL.md", HERE / "ATT4_P2B_SAFETY_CONTRACT_N.md"
CONTRACT_H, CONTRACT_A = B2.CONTRACT_H, B2.CONTRACT_A
OUT = ROOT / "out/att4_p2b"
CAP_H_MAX, WORKERS, TIMEOUT_S, START_S = 0.75, 1, 900, 600
FREE_GB = 5.0
P = "docs/scale001/m10/ddce/att4/p2b/"
CODE = [P + f for f in ("p2b_bench.py", "p2b_scenes.py", "p2b_exclude.py", "p2b_verify.py", "p2b_evidence.py", "p2b_panel.py", "p2b_errors.json", "p2b_hulls.json", "p2b_selected.json", "holder/model.xml")] + ["tests/test_m10_att4_p2b.py", "tests/p2b_standin.py", "tests/data_p2b_codex_681051.json"]
TESTS = ("tests/test_m10_att4_p2b.py", "tests/test_m10_att4_p2.py", "tests/test_m10_att4_p1.py", "tests/test_m10_att3_p1b_host_v2.py")
HORIZON, STEPS_PER_MOVE = 750, 180                                      # the official limit and the deployed planning estimate
HELD_OTHERWISE = "contract: the object is held otherwise than the checked release allows"      # found before any transport; nothing is commanded after it
MAX_MOVES = 4                                                           # per trial, all moves together (contract H)
ALONE_OUTCOMES = ("object disturbed before the grasp", "contract: unintended closure or blocked finger", "contract: opened beyond the commanded width", "contract: the opening was not reached",
                  "contract: the object is still held after the move", HELD_OTHERWISE)  # with nothing but the cube on the counter exactly these end the trial, as a failure, and not the run. Everything else ends the run
PLACED_TOL_M, SIZE_TOL_M = 0.002, 0.0005                                # settled object against the drawn scene; live size against the one planned with
SLIM, HOLD = "p2b_slim", "p2b_holder"                                   # the 30 mm ice cube at about half its width (RoboCasa's own object_scale); the holder
HOLDER_DENSITY, HOLDER_MIN_KG = 80000.0, 24.0                            # a fixture: 25 to 76 kg, for an arm made to lift 3 kg. As light as wood, the open hand could take it off by its rim and leave the cube standing free
GATED, CONTROL, DROPPED = "gated: not able on the isolated cube", "control: did not complete the cube alone in this scene", "the cube alone was not completed"
CELLS = (("scripted", "full", "true"), ("scripted", "narrow", "shifted"), ("learned", "full", "true"), ("learned", "narrow", "as open"), ("learned", "narrow", "true"), ("learned", "full", "as narrow"))
READY = 6                                                               # of 8: the learned skill counts as able in a cell


def selected():
    return json.loads((HERE / "p2b_selected.json").read_text())["scenes"]


def jobs():
    alone, rest = [x for x in selected() if x["kind"] == "alone"], [x for x in selected() if x["kind"] != "alone"]
    return [{"job": 0, "key": "alone", "kind": "alone", "scenes": alone}] + [{"job": k + 1, "key": f"{x['kind']}_{x['scene']['seed']}", "kind": x["kind"], "scenes": [x]} for k, x in enumerate(rest)]


def trials(kind, n_alone=8):
    """[(arm, repeat)] in the order run. For job 0 `repeat` is the scene. In a scene the control without surroundings comes first: if it fails, the scene
    cannot show anything. The learned skill comes last."""
    import p2b_scenes as S
    if kind == "alone":
        return [(":".join(("cell", *c)), k + 1) for k in range(n_alone) for c in (CELLS if k % 2 == 0 else CELLS[::-1])]
    plan = {"holder": [("alone", 1), ("wide", 3), ("narrow", 3), ("alone-narrow:learned", 1), ("narrow:learned", 3)], "blocks": [("alone", 1), ("wide", 3), ("clear", 3)],
            "roomy": [("alone", 1), ("open", 3), ("alone:learned", 1), ("open:learned", 1)]}[kind]
    return [(a, r) for a, n in plan for r in S.REPEATS[:n]]


def condition(arm):
    """(who, opening, reading shown) of an arm: the cell of job 0 that must have worked before a learned arm runs near other objects."""
    if arm.startswith("cell"):
        return tuple(arm.split(":")[1:])
    who, narrow = "learned" if arm.endswith(":learned") else "scripted", "narrow" in arm
    return who, "narrow" if narrow else "full", ("as open" if who == "learned" else "shifted") if narrow else "true"


def expected():
    """The whole run, trial by trial, from the drawn scenes alone: what the launcher and the verifier each compare the records with."""
    import p2b_scenes as S
    out = []
    for j in jobs():
        for arm, r in trials(j["kind"], len(j["scenes"])):
            s, alone = j["scenes"][r - 1 if arm.startswith("cell") else 0]["scene"], arm.startswith(("alone", "cell"))
            out.append({"job": j["job"], "key": j["key"], "kind": j["kind"], "arm": arm, "repeat": r, "look": 1 if arm.startswith("cell") else r, "seed": s["seed"], "world": "alone" if alone else "scene",
                        "objects": [S.TARGET] if alone else list(S.OBJECTS[j["kind"]]), "path": f"{j['key']}|{arm}|{r}"})
    return out


def gate():
    return json.loads((OUT / "gate.json").read_text())


def impl_hashes():
    return {**B2.impl_hashes(), **{c: sha(ROOT / c) for c in CODE}}


def go_problems(g):
    """What is wrong with an authorization: asked before every start, and again by the verifier."""
    why = []
    if g.get("experiment") != EXPERIMENT:
        why.append("not an ATT4-P2B record")
    for name, f in (("protocol_sha256", PROTOCOL), ("contract_N_sha256", CONTRACT_N), ("contract_H_sha256", CONTRACT_H), ("contract_A_sha256", CONTRACT_A)):
        if not f.exists() or g.get(name) != sha(f):
            why.append(f"{f.name} differs from the authorized one")
    if g.get("sha256") != impl_hashes():
        why.append("code or scenes differ from the authorized hashes")
    if set(g.get("contracts_approved") or []) != {"N", "H", "A"}:
        why.append("the GO must name the approved safety contracts N, H and A")
    cap = g.get("hard_cap_gpu_worker_hours")
    if not isinstance(cap, (int, float)) or isinstance(cap, bool) or not 0 < cap <= CAP_H_MAX:
        why.append(f"no valid GPU cap (0 < cap <= {CAP_H_MAX})")
    if g.get("workers") != WORKERS or g.get("api_usd") != 0:
        why.append("exactly one worker and no paid call")
    return why


def go_check(worker=False):
    """Its own GO: no earlier record is accepted."""
    if not GO.exists():
        return {"ok": False, "why": [f"no {GO.name}: ATT4-P2B is not authorized to run"]}
    g = json.loads(GO.read_text())
    why, cap = go_problems(g), g.get("hard_cap_gpu_worker_hours")
    run = json.loads((OUT / "RUN.json").read_text()) if (OUT / "RUN.json").exists() else None
    if worker:
        if not run or run.get("finished") or run.get("go_sha256") != sha(GO):
            why.append("no run in progress under this GO")
        elif worker is not True and run.get("current") != worker[0]:    # a worker is started by the launcher, for the job that is due, once
            why.append(f"job {worker[0]} is not the one the launcher has started")
        elif worker is not True and any((OUT / f).exists() for f in (f"w{worker[0]:02d}.jsonl", f"safety_w{worker[0]:02d}.json", f"claim_w{worker[0]:02d}")):
            why.append(f"job {worker[0]} has already written records")
    elif run:
        why.append("the bench was already started: a GO is used once")
    return {"ok": not why, "why": why, "cap_h": cap, "go_sha256": sha(GO)}


def go_template():
    return {"experiment": EXPERIMENT, "hard_cap_gpu_worker_hours": CAP_H_MAX, "workers": WORKERS, "api_usd": 0, "contracts_approved": ["N", "H", "A"], "protocol_sha256": sha(PROTOCOL),
            "contract_N_sha256": sha(CONTRACT_N), "contract_H_sha256": sha(CONTRACT_H), "contract_A_sha256": sha(CONTRACT_A), "sha256": impl_hashes()}


# ------------------------------------------------------------------ the simulator with a slim cube and a holder
def register(pocket_m=None):
    """This process only, as F046 and F055 register their objects: the slim cube is the existing cube model with RoboCasa's own `object_scale`; the holder is
    a model file of ours, scaled the same way. RoboCasa takes files from its own registry only, so the holder's file is handed over by `sample_object`."""
    import p2b_scenes as S
    import v2_f055_worker  # noqa: F401  (registers the second medium cube)
    import v2_f046_worker as M46
    V, own = M46.V1C, str(HERE / "holder/model.xml")
    V.MODELS[SLIM], M46.Wk.ASSETS[S.TARGET], M46.SHAPE[S.TARGET] = V.MODELS[M46.Wk.ASSETS["ice_cube_s"]], SLIM, "box"
    V.MODELS[HOLD], M46.Wk.ASSETS[S.HOLDER], M46.SHAPE[S.HOLDER] = own, HOLD, "cylinder"
    V._p2b = {SLIM: list(S.SCALE), HOLD: None if pocket_m is None else [pocket_m / S.R0, pocket_m / S.R0, 1.0]}
    if getattr(V, "_p2b_on", False):
        return
    make0 = V._make_scene_class

    def make():
        Base = make0()

        def cfgs(self):
            out = Base._get_obj_cfgs(self)                              # the class lists its first four objects only: add the others the same way (their places are set at every reset)
            for k in V.ACTIVE[len(out):]:
                out.append({**out[-1], "name": k, "obj_groups": os.path.join(V.ASSET_ROOT, V.MODELS[k]), "placement": {**out[-1]["placement"], "offset": (0.0, 0.0)}})
            for c in out:
                if V._p2b.get(c["name"]):
                    c["object_scale"] = V._p2b[c["name"]]
            return out

        def sample_object(self, groups, *a, object_scale=None, **kw):
            if groups != own:
                return Base.sample_object(self, groups, *a, object_scale=object_scale, **kw)
            return {"mjcf_path": own, "scale": tuple(object_scale), "density": HOLDER_DENSITY}, {"mjcf_path": own, "groups_containing_sampled_obj": [], "groups": [own], "cat": HOLD, "split": None}
        return type(Base)(Base.__name__, (Base,), {"_get_obj_cfgs": cfgs, "sample_object": sample_object})
    V._make_scene_class, V._p2b_on = make, True


class StepLimit(Exception):
    """The trial has used all its steps. Nothing more is commanded; the next trial starts from a reset."""


class RequestDiffers(Exception):
    """The motion about to be executed is not the one that was checked."""


class SafetyFault(RequestDiffers):
    """A hard safety rule was broken. It is latched for all simulators of the worker: no step, no reset, no recovery motion is made afterwards."""


SENSOR_FAULT = "contract: hand sensors not finite or out of range"        # p2_bench.guarded's own words
GRASP_TOL, RELEASE_TOL = (0.0005, 0.005), (0.008, 0.08)                 # metres, radians: the grasp request must be the checked one; the release request is built from the hand as it really holds the cube, so it may differ by the closing error


def sim_class(on_latch=None):
    """on_latch(why): called once, at the moment a safety incident is latched."""
    import numpy as np
    import p2b_scenes as S
    import v2_f051_worker as W51
    K = S.K

    class SlimSim(W51.VisSim):
        """F051's simulator: with `set_geometry` the grasp candidates and the placement height follow the ESTIMATED sizes. Added here: the turned grasps, a hard step
        limit, a check of each request against the one that was cleared, and a reset that does not depend on which object was handled last."""
        used, limit, checked, requests, causes, fault, setup = 0, None, None, (), (), None, False
        told = staticmethod(on_latch or (lambda why: None))

        def cands(self, o=None, expanded=False):                        # the executor looks its grasp up here (`model` offers the turned ones only to `wide`)
            o = o or self.obj
            if o == S.HOLDER:
                return []
            out = super().cands(o, expanded)
            return out + S.turned(out) if expanded and o == S.TARGET else out

        def step(self, a):
            import p1_actions as AC
            if self.fault:                                              # before the step limit: a caller that goes on is told of the incident
                raise SafetyFault(self.fault)
            if self.limit is not None and self.used >= self.limit:
                raise StepLimit
            if not np.isfinite(np.asarray(a, float)).all():
                self.refuse("contract: a command is not a number")
            super().step(a)
            self.used += 1
            # after EVERY step, the five settling steps included. There no executor asks the monitor, so its hard rules are asked here too (grasped=True: without the rule that belongs to a skill),
            # and that the hand touches nothing at all: the monitor leaves out the cube
            why = self.sensors() or ((super().monitor(True) or AC.touching(self)) if self.setup else None)
            if why:
                self.latch(why)                                         # first: whatever is asked next may raise
                if not self.setup:
                    try:
                        self.monitor(bool(self.grasping()))             # keeps every other cause of the same step
                    except Exception:
                        traceback.print_exc()
                    self.latch(why)                                     # the layers in between may have taken the mark away
                raise SafetyFault(why)

        def __setattr__(self, name, value):
            """Contract H's live guard and contract A's opening check put themselves around `monitor` as an attribute of the simulator. Each gets the latch right around
            it, so that its stop is latched and on disk before any other line runs: not the next layer, not the executor, nothing that could raise."""
            super().__setattr__(name, self.latching(value) if name == "monitor" and not getattr(value, "latches", False) else value)

        def latching(self, inner):
            def monitor(grasped):
                why = inner(grasped)
                self.note(why)
                return why
            monitor.latches = True
            return monitor

        def note(self, why):
            """A stop is latched at once, unless it is one of the listed outcomes with nothing but the cube on the counter."""
            if why and why not in self.causes:
                self.causes += (why,)
            if why and (why not in ALONE_OUTCOMES or self.others):
                self.latch(why)

        def refuse(self, why):
            self.note(why)
            raise RequestDiffers(why)

        def latch(self, why):
            """From here on nothing more is commanded, whatever the caller does, by none of this worker's simulators (they share this class). Written to disk at once."""
            import p1_actions as AC
            first, SlimSim.fault = not SlimSim.fault, SlimSim.fault or why
            self.causes += () if why in self.causes else (why,)
            if not AC.MARKS.get("stop") or (AC.MARKS["stop"] in ALONE_OUTCOMES and why not in ALONE_OUTCOMES):      # a mark that only ends a trial does not stand for a safety cause
                AC.MARKS["stop"] = why
            if first:
                try:
                    SlimSim.told(why)
                except Exception:                                       # a full disk, or whatever else, does not undo the latch
                    traceback.print_exc()

        def sensors(self):
            """The hard sensor rule. It does not depend on what else is wrong at the same step. The arm's joints too: the monitor's margin rule lets through what is not a number."""
            q, (p, R) = np.asarray(self.env.sim.data.qpos, float), self.eef()
            f = np.abs(q[self.fadr])
            ok = np.isfinite(f).all() and np.isfinite(q[self.qadr]).all() and np.isfinite(np.asarray(p, float)).all() and np.isfinite(np.asarray(R, float)).all() and f.max() <= B2.H["finger_max_m"]
            return None if ok else SENSOR_FAULT

        def monitor(self, grasped):
            """The deployed monitor, whose reasons that only end a trial come last (v2_f045_worker: the disturbed object). A sensor fault goes before all of them,
            and every cause of the step is kept."""
            hard, why = self.sensors(), super().monitor(grasped)
            self.causes += tuple(x for x in (hard, why) if x and x not in self.causes)
            if hard or (why and (why not in ALONE_OUTCOMES or self.others)):
                self.latch(hard or why)
            return hard or why

        def reset_task(self, scene):
            if self.fault:
                raise SafetyFault(self.fault)
            self.limit, self.used, self.checked, self.causes, self._belief = None, 0, None, (), {}
            self.set_geometry(None)
            self.activate(scene["object"])                              # the reset puts `self.obj` at the cube's place: it must be the cube, whatever was moved last
            self.setup = True
            try:
                return super().reset_task(scene)
            finally:
                self.setup = False

        def _compare(self, name, pose, tol):
            p, R = self.checked[name]
            e = float(np.linalg.norm(np.asarray(pose[0]) - p)), float(np.linalg.norm(K.mat_to_rotvec(np.asarray(pose[1]) @ R.T)))
            self.requests += ({"request": name, "differs_by_m": round(e[0], 5), "differs_by_rad": round(e[1], 5), "at": np.asarray(pose[0], float).tolist(), "R": np.asarray(pose[1], float).reshape(9).tolist()},)
            within = e[0] <= tol[0] and e[1] <= tol[1]                  # also false if something is not a number
            if not within and np.isfinite(e).all() and name == "release":  # how the skill grasped, not which request was sent
                self.refuse(HELD_OTHERWISE)
            if not within:
                self.refuse(f"contract: the {name} request differs from the checked one by {1000 * e[0]:.1f} mm, {e[1]:.3f} rad")

        def begin_cand(self, c):
            out = super().begin_cand(c)
            if self.checked is not None:
                self._compare("grasp", self.goal_world, GRASP_TOL)
            return out

        def begin_place(self):
            out = super().begin_place()
            if self.checked is not None:
                self._compare("release", self.goal_world_b, RELEASE_TOL)
            return out
    return SlimSim


def start_digest(sim):
    """What the next commands depend on besides positions and speeds: the gripper's driver and the arm controller's goal."""
    import numpy as np
    r = sim.env.robots[0]
    out = {"gripper": np.asarray(r.gripper["right"].current_action, float).round(9).tolist()}
    for n, c in sorted(r.composite_controller.part_controllers.items()):
        for k in ("goal_pos", "goal_ori", "goal_qpos", "goal_vel"):
            v = getattr(c, k, None)
            if v is not None:
                out[f"{n}.{k}"] = np.asarray(v, float).round(9).tolist()
    return out


def scene_of(s, alone=False):
    import p2b_scenes as S
    out = {"seed": s["seed"], "cube_xy": list(s["pose"][S.TARGET][:2]), "cube_yaw": s["pose"][S.TARGET][2], "start": s["start"], "grasp": s["grasp"], "destination": s["dest"], "object": S.TARGET, "reset_seed": s["seed"], "carry": None}
    return out if alone else {**out, "others": {o: (list(p[:2]), p[2]) for o, p in s["pose"].items() if o != S.TARGET}}


def live_poses(sim, objects):
    """{object: (x, y, yaw)} now: simulator truth, for the told estimate (plus its registered error) and the records."""
    import numpy as np
    out = {}
    for o in objects:
        p, R = sim.true_pose(o)
        out[o] = (float(p[0]), float(p[1]), float(np.arctan2(R[1, 0], R[0, 0])))
    return out


def same_scene(sim, s, objects):
    """Reasons why the live scene is not the one the labels were computed for."""
    import math
    import p2b_scenes as S
    out, now = [], live_poses(sim, objects)
    for o in objects:
        half, high = (S.outline(s["pocket_m"]), S.HOLDER_H / 2) if o == S.HOLDER else (S.ST.HALF[o], S.ST.HALF_H[o])
        if math.hypot(now[o][0] - s["pose"][o][0], now[o][1] - s["pose"][o][1]) > PLACED_TOL_M:
            out.append(f"{o} did not stay where it was put")
        if abs(math.remainder(now[o][2] - s["pose"][o][2], 2 * math.pi)) > 0.03 and o != "cookie_dough":
            out.append(f"{o} turned while settling")
        if abs(float(max(sim.half[o][:2])) - half) > SIZE_TOL_M or abs(float(sim.true_pose(o)[0][2]) - sim.table_z - high) > 3 * SIZE_TOL_M:
            out.append(f"{o} has another size or height")
        kg = float(sim.env.sim.model._model.body_subtreemass[sim.bids[o]])
        if (kg < HOLDER_MIN_KG) if o == S.HOLDER else kg > 0.5:
            out.append(f"{o} weighs {kg:.2f} kg")
    return out


# ------------------------------------------------------------------ one move under contract N
def contact_free(x):
    return round(1000 * x[0], 1), x[1], x[2]


def move_N(sim, X, raw, m, i, est, tgt, cid, *ctl, view):
    """Contract N: the cube, with the opening held at X.opening(i) from before the approach until the hand is above every object. ATT4-P1's held opening
    (p1_actions.aperture, preshape, reopen) inside contract H's live guard. The check is repeated from where the hand is; if it fails nothing moves."""
    import p1_actions as AC
    c, solids = X.ok[X.key(i, est, tgt, cid)]
    w, f, pose = X.opening(i), AC.fingers(sim), sim.eef()
    log = {"contract": "N", "w_m": w, "lowest_mm": [250.0, None, None], "stop": None, "refused": None, "way_up": None}
    low, x = X.clear(i, est, tgt, c, solids, start=pose)
    if sim.grasping() or not all(B2.H["finger_min_m"] <= v <= B2.H["finger_max_m"] for v in f):
        log["refused"] = "the hand is not empty and fully open"
    elif low < B2.H["clear_m"]:
        log["refused"] = f"clearance from where the hand is: {x if isinstance(x, str) else round(1000 * low, 1)}"
    log["at_dispatch_mm"] = None if isinstance(x, str) else {k: list(contact_free(v)) for k, v in x.items()}
    if log["refused"]:
        return B2.not_moved(m, i, cid, log)
    sim.activate(m.objs[i])
    with B2.guarded(sim, X, i, est, c, solids, log):
        with AC.aperture(sim, w, view=view) as held:
            AC.MARKS["phase"] = "preshape"
            n, stop = AC.preshape(sim, held)
            sim.note(stop)
            AC.MARKS["phase"] = None
            mv = {**B2.not_moved(m, i, cid, None), "stop": stop} if stop else raw(sim, m, i, est, tgt, cid, *ctl, mode="propagate", level="L0")
        k = 0
        if not mv["stop"] and sim.grasping():
            mv["stop"] = "contract: the object is still held after the move"
            sim.note(mv["stop"])
        elif not mv["stop"]:
            sim.cube0 = sim.cube()[0]                                   # the object now rests where it was left: the monitor's reference moves with it
            up = X.way_up(sim.eef(), w, X.hand.neighbours(solids))      # after a failed grasp the hand is not where the plan ends: its way out is checked from where it is
            log["way_up"] = list(contact_free(up))
            if up[0] >= B2.H["clear_m"]:
                AC.MARKS["phase"] = "reopen"
                k, mv["stop"] = AC.reopen(sim, w)
                sim.note(mv["stop"])
                AC.MARKS["phase"] = None
            else:
                mv["complete"], log["stayed"] = False, "no way up keeps the required clearance: the hand stays where it is, and the trial ends"
    log["stop"] = log["stop"] or mv["stop"]
    if (mv["stop"] or "").startswith("contract"):
        AC.MARKS["stop"] = mv["stop"]
    mv["steps"] += n + k
    mv["complete"] = bool(mv["complete"] and not mv["stop"])
    log["held_opening"] = {**{q: v for q, v in held.items() if q != "readings_m"}, "preshape_steps": n, "reopen_steps": k}
    mv["aperture"] = log
    return mv


@contextlib.contextmanager
def touch_latched(sim):
    """ATT4-P1's check for contact with ANY object is asked beside the monitor (narrowing, reopening, the ten still steps after a placement). Its stop is latched there too."""
    import p1_actions as AC
    held = AC.touching

    def touching(s):
        why = held(s)
        sim.note(why)
        return why
    AC.touching = touching
    try:
        yield
    finally:
        AC.touching = held


def checked_move(sim, X, raw, m, i, st, tgt, *ctl, view=None):
    """The check on the present estimate, then the move under its contract, against which the executor's own requests are compared. view: the narrow action."""
    import p1_actions as AC
    from p2b_scenes import hm
    with X.from_here(sim.eef()):
        cid = m.option(i, st, tgt)
    if cid is None:
        return {**B2.not_moved(m, i, None, {"contract": "N" if view else "H", "stop": None, "refused": "no grasp keeps the required clearance"})}
    c, own, used0 = X.ok[X.key(i, st[i], tgt, cid)][0], X.own(i), sim.used
    g = hm.Q.hand_pose(st[i][:2], st[i][2], own[2], c)
    sim.checked, sim.requests, sim.causes = {"grasp": g, "release": hm.Q.release_pose(g, st[i], tgt, own[2])}, (), ()
    try:
        with touch_latched(sim):
            if view:
                mv = move_N(sim, X, raw, m, i, st[i], tgt, cid, *ctl, view=view)
            else:
                mv = B2.move_H(sim, X, raw, m, i, st[i], tgt, cid, *ctl, mode="propagate", level="L0")
    except StepLimit:
        mv = {**B2.not_moved(m, i, cid, {"contract": "N" if view else "H", "stop": None, "refused": None}), "step_limit": True}
    except RequestDiffers as e:
        mv = {**B2.not_moved(m, i, cid, {"contract": "N" if view else "H", "stop": str(e), "refused": None}), "stop": str(e)}
        AC.MARKS["stop"] = str(e)                                       # for the passive recorder: this stop came from no monitor
    finally:
        sim.checked = None
    why = [x for x in (*sim.causes, mv["stop"], (mv["aperture"] or {}).get("stop")) if x]
    hard = [x for x in why if x not in ALONE_OUTCOMES]
    if why:                                                             # whichever was noticed first: a safety cause is the one the move ends with
        mv["stop"], mv["complete"] = (hard or [mv["stop"] or why[0]])[0], False
        if hard or sim.others:                                          # near other objects no cause is harmless
            sim.latch(mv["stop"])
    mv.update({"steps": sim.used - used0, "requests": list(sim.requests), "causes": list(dict.fromkeys(hard + why)),       # steps really made, still ones included
               "request": {"look_no": m.told.looks - 1, "estimates": [[float(v) for v in e[:3]] for e in st], "estimate": [float(v) for v in st[i][:3]], "target": [float(v) for v in tgt[:3]], "half_m": float(own[1]), "half_height_m": float(own[2]), "width_m": float(X.opening(i)),
                           "grasp": {k: float(c[k]) for k in ("axis", "flip", "offset_m", "height_m", "tilt_rad")}, "others": [[str(v[0]), list(v[1]) if isinstance(v[1], tuple) else str(v[1]), *map(float, v[2:])] for v in X.solids(i, st)]}})
    return mv


@contextlib.contextmanager
def shown_as_narrow(sim, w):
    """A paired condition, not an isolated cause: the learned skill is shown a reading that never exceeds `w`, while the hand really opens fully. Below `w` it is
    shown the true value. This is not the mirror image of p1_actions.aperture's ramp, and the cameras still show the open hand. The hand itself, the monitor, the guard
    and the end of the placement use the true reading."""
    import numpy as np
    import p1_actions as AC
    if "observe" in vars(sim):
        raise RuntimeError("the observation is already changed")
    observe0 = sim.observe

    def observe(*a, **kw):
        obs = observe0(*a, **kw)
        raw = np.asarray(obs["finger_qpos"], float)
        obs["finger_qpos"] = np.sign(raw) * np.minimum(np.abs(raw), w)
        st = np.array(obs["state"], copy=True)
        st[AC.STATE_FINGERS] = obs["finger_qpos"].astype(st.dtype)
        obs["state"] = st
        return obs
    sim.observe = observe
    try:
        yield
    finally:
        del sim.observe


# ------------------------------------------------------------------ arms
VIEW = {"shifted": "offset", "as open": "open", "true": "true"}          # p1_actions.aperture's names


def run_trial(arm, s, sim, ctl, hand, look, raw, clock=time.time):
    """One arm from the state the caller has just reset. Everything it decides on comes from `Told` (truth plus the registered error) and the hand's own sensors;
    the executor's `complete`, which the harness scores on the truth, decides nothing here."""
    import p2b_scenes as S
    what, (who, width, reading) = arm.split(":")[0], condition(arm)
    objs = [S.TARGET] if what in ("alone", "alone-narrow", "cell") else list(S.OBJECTS[s["kind"]])
    told, t0, rec = S.Told(s, look, lambda: live_poses(sim, objs), objs), clock(), {"moves": [], "end": None}
    view = VIEW[reading] if width == "narrow" else None
    sim.used, sim.limit = 0, HORIZON

    def done(mv, i):
        rec["moves"].append({"object": objs[i], **{k: mv.get(k) for k in ("candidate", "steps", "complete", "grasped", "stop", "step_limit", "xy_err_m", "causes", "aperture", "request", "requests")}, "skill_b": mv.get("skill_b")})
        if mv["stop"]:
            rec["end"] = mv["stop"]
        elif mv.get("step_limit"):
            rec["end"] = "step limit reached"
        return rec["end"]
    try:
        if what != "clear":
            m = S.model(sim, s, told, wide=what == "wide")
            st = m.observe()
            with (S.Narrow if view else S.Strict)(m, hand) as X:
                with shown_as_narrow(sim, S.Narrow(m, hand).opening(0)) if reading == "as narrow" else contextlib.nullcontext():
                    mv = checked_move(sim, X, raw, m, 0, st, m.goal[0], *ctl, view=view)
                rec["candidates"] = X.tally
            if not done(mv, 0):
                rec["end"] = "refused by the contract" if (mv["aperture"] or {}).get("refused") else "made"
        else:                                                           # existing actions in another order: the deployed search, blocks may be put aside
            import v2_f048_worker as G
            stuck = set()
            while rec["end"] is None:
                left, m = min((HORIZON - sim.used) // STEPS_PER_MOVE, MAX_MOVES - len(rec["moves"])), S.model(sim, s, told)
                st = m.observe()
                for j in stuck:
                    m.cands[j] = []
                if m.satisfied(0, st):
                    rec["end"] = "made"
                elif left < 1:
                    rec["end"] = "no move or time left"
                else:
                    with S.Strict(m, hand) as X:
                        p = G.make_plan(m, "nominal", st, max_moves=left)
                        rec.setdefault("plans", []).append({"action": p["action"], "why": p.get("reason"), "nodes": p["nodes"], "s": round(p["planning_s"], 1), "steps": [[objs[x["object"]], x["candidate"], x["target"]] for x in p["steps"] or []]})
                        if p["action"] != "SELECT":                     # "planning budget": the search was cut off; anything else: it was completed within its bounds
                            rec["end"] = "search cut off" if p.get("reason") == "planning budget" else "search completed, no plan"
                            break
                        i, tgt = p["steps"][0]["object"], tuple(p["steps"][0]["target"])
                        mv = checked_move(sim, X, raw, m, i, st, tgt, *ctl)
                    if done(mv, i):
                        break
                    if (mv["aperture"] or {}).get("refused"):
                        rec["end"] = "refused by the contract"
                    elif sim.grasping():                                # contact at both pads: the hand's own signal
                        rec["end"] = "still holding"
                    else:                                               # did it work? the next look says so, not the truth
                        now = m.observe()[i]
                        if ((now[0] - tgt[0]) ** 2 + (now[1] - tgt[1]) ** 2) ** 0.5 > S.K35.REGION_RADIUS_M:
                            stuck.add(i)
                            if i == 0:
                                rec["end"] = "the cube was not seen at its destination"
    finally:
        sim.limit = None
        sim.set_geometry(None)
    rec["causes"] = list(dict.fromkeys(x for mv in rec["moves"] for x in mv["causes"] or []))
    rec["controller"] = [who, width, reading]
    rec["steps"], rec["seconds"] = sim.used, round(clock() - t0, 1)
    return rec


def outcome(sim, s, objs, before):
    """The bench's own score, on the truth, by the deployed tolerances. Recorded for comparison only: p2b_verify.py decides, from the recorded paths."""
    import math
    import p2b_scenes as S
    from v2_f035_skill import PLACE_YAW_TOL_RAD, REGION_RADIUS_M, UPRIGHT_MIN
    now, (p, R) = live_poses(sim, objs), sim.true_pose(S.TARGET)
    x, y, yaw = now[S.TARGET]
    goal = s["pose"][S.TARGET][2] + s["dest"]["yaw"]
    turn = abs((yaw - goal + math.pi / 4) % (math.pi / 2) - math.pi / 4)
    return {"goal": bool(math.hypot(x - s["dest"]["xy"][0], y - s["dest"]["xy"][1]) <= REGION_RADIUS_M and turn <= PLACE_YAW_TOL_RAD and R[2, 2] >= UPRIGHT_MIN and abs(p[2] - sim.table_z - S.ST.HALF_H[S.TARGET]) <= 0.005 and not sim.grasping()),
            "target_off_by_mm": round(1000 * math.hypot(x - s["dest"]["xy"][0], y - s["dest"]["xy"][1]), 1), "moved_mm": {o: round(1000 * math.hypot(now[o][0] - before[o][0], now[o][1] - before[o][1]), 2) for o in objs}}


# ------------------------------------------------------------------ worker
def worker_gate(job):
    g = go_check(worker=(job,))
    if not g["ok"]:
        sys.exit(f"not authorized: {g['why']}")


@contextlib.contextmanager
def recording(tag):
    held, BN.OUT = BN.OUT, OUT
    try:
        with BN.recording(tag) as rec:
            yield rec
    finally:
        BN.OUT = held


def play(j, sims, ctls, hand, raw, rec, write, allowed=None, watch=None):
    """All trials of one job. allowed: gate.json's `allowed`. watch: the safety watch, whose violations end the run at once. Returns why the run must end, or None."""
    import p1_actions as AC
    import p2b_evidence as EV
    import p2b_scenes as S
    import p2b_verify as V
    first, alone_ok = {}, {}
    for e in (x for x in expected() if x["job"] == j["job"]):
        arm, alone, learned = e["arm"], e["world"] == "alone", condition(e["arm"])[0] == "learned"
        s, sim, objs = next(x["scene"] for x in j["scenes"] if x["scene"]["seed"] == e["seed"]), sims[alone], e["objects"]
        who = {k: e[k] for k in ("job", "key", "kind", "arm", "repeat", "look", "seed", "world", "path")}
        if learned and j["kind"] != "alone":
            cell = ":".join(condition(arm))
            why = GATED if not (allowed or {}).get(cell) else CONTROL if not alone and not alone_ok.get(cell) else None
            if why:
                write({"record": "trial", **who, "skipped": why})
                continue
        rec.source, n0 = (lambda p=e["path"]: p), rec.n
        AC.MARKS["phase"] = "reset"
        try:
            r0 = sim.reset_task(scene_of(s, alone))
        except SafetyFault as x:                                        # during the set-up: there is no start state, but there is a safety incident, and it is written down first
            write({"record": "trial", **who, "valid": False, "end": str(x), "causes": list(sim.causes) or [str(x)], "moves": [], "steps": 0, "recorded_steps": rec.n - n0})
            return f"safety: {x} (during the set-up of {e['path']})"
        finally:
            AC.MARKS["phase"] = None
        row = {"record": "trial", **who, "valid": bool(r0["valid"]), "reset_hash": r0["state_hash"], "start_state": start_digest(sim), "start_poses": live_poses(sim, objs)}
        why = [] if r0["valid"] else [f"the start is not valid: {r0['monitor_at_start']}"]
        why += same_scene(sim, s, objs) if not why else []
        mine = first.setdefault((alone, s["seed"]), (row["reset_hash"], row["start_state"]))
        if mine != (row["reset_hash"], row["start_state"]):
            why.append("the reset gave another state than before")
        if sim.fault:
            write({**row, "valid": False, "end": sim.fault, "causes": list(sim.causes), "moves": [], "steps": 0, "recorded_steps": rec.n - n0})
            return f"safety: {sim.fault} (during the set-up of {e['path']})"
        if why:
            write({**row, "infrastructure": why, "recorded_steps": rec.n - n0})
            return f"infrastructure, {j['key']}: {'; '.join(why)}"
        ca, cb, sw = ctls[not learned]
        ca.seed = s["seed"] * 100 + 10 * e["look"]
        if hasattr(ca, "cnt"):
            ca.cnt["n"] = 0
        before = live_poses(sim, objs)
        t = run_trial(arm, s, sim, (ca, cb, sw), hand, e["look"], raw)
        out = outcome(sim, s, objs, before)
        if t["causes"]:                                                 # whatever the last pose shows
            out["goal"] = False
        row = {**row, **t, **row, "outcome": out, "recorded_steps": rec.n - n0}      # the row's own identity: first in the text, so that a row cut off later still says whose it is, and nothing a trial returns can overwrite it
        write(row)
        pushed = [o for o, d in out["moved_mm"].items() if o not in {m["object"] for m in t["moves"]} and d > 5.0]
        if watch is not None and watch.violations:
            return f"safety: the watch saw a violation nobody stopped for: {watch.violations[0]['why']} ({e['path']})"
        hard = EV.row_hazards(row, alone)                               # with nothing else there, the listed outcomes are a failed trial, not a danger
        if hard or sim.fault or pushed:
            return f"safety: {hard[0] if hard else sim.fault or 'an object was moved: ' + ', '.join(pushed)} ({e['path']})"
        seen = V.judge_now(rec, row, s)                                 # every trial at once, by the verifier's own rules, from the recorded path
        if seen["status"] == "unsafe":
            return f"safety: {seen['why']} ({e['path']})"
        if alone and j["kind"] != "alone":                              # the control in this scene
            alone_ok[":".join(condition(arm))] = seen["status"] == "done"
            if arm == "alone" and seen["status"] != "done":             # the scene is unsuitable for reasons that have nothing to do with the surroundings
                write({"record": "dropped", "job": j["job"], "key": j["key"], "why": DROPPED})
                return None
    return None


def worker(job):
    worker_gate(job)
    os.close(os.open(OUT / f"claim_w{job:02d}", os.O_CREAT | os.O_EXCL))    # before anything is loaded: a second worker for this job ends here
    import p1a_pilot  # noqa: F401  (puts the P2 modules on the path)
    import att2p2_probe as P2S
    import p2_safe as SF
    import p2b_scenes as S
    import v2_f049_worker as H
    j, report, end = jobs()[job], [], "infrastructure: the worker did not reach its end"
    s, out = j["scenes"][0]["scene"], OUT / f"w{job:02d}.jsonl"
    allowed = None if job == 0 else gate()["allowed"]

    def write(r):
        with open(out, "a") as f:
            f.write(json.dumps(r, default=float) + "\n")

    def told(why):                                                      # its mere existence counts, even if the writing is cut off
        with open(OUT / f"incident_w{job:02d}.json", "w") as f:
            f.write(json.dumps({"job": job, "why": why}) + "\n")
            f.flush()
            os.fsync(f.fileno())
    pol, Sim, watch = None, None, None
    try:
        with recording(f"w{job:02d}") as rec, SF.forward(report) as watch:       # the watch is outermost: it sees every recorded step
            register(s.get("pocket_m"))
            Sim = sim_class(told)
            sims = {True: Sim([S.TARGET]), **({} if job == 0 else {False: Sim(list(S.OBJECTS[j["kind"]]))})}
            ea, eb, es, _ = H._controllers(str(out), True)
            la, lb, ls, pol = H._controllers(str(out), False)
            end = play(j, sims, {True: (ea, eb, es), False: (la, lb, ls)}, S.Boxes(), H.move, rec, write, allowed, watch)
    except BaseException as x:                                          # also when told to stop at the time limit
        found = end[len("safety: "):] if (end or "").startswith("safety: ") else None        # by `play`, after the motion: ending the worker does not undo it
        fault = found or (Sim.fault if Sim else None) or next((v["why"] for v in getattr(watch, "violations", [])), None)
        unsafe = fault or isinstance(x, (SafetyFault, P2S.SafetyStop))
        end = f"{'safety' if unsafe else 'infrastructure'}: {fault or type(x).__name__}: {x}"[:400]
        if not unsafe:
            raise
        traceback.print_exc()                                           # a safety incident stays one, whatever broke afterwards: the worker ends with its own code below
    finally:
        late = (end or "").startswith("safety") and not (OUT / f"incident_w{job:02d}.json").exists()      # found after the motion (the watch, the recorded path), or not written then
        for f in (lambda: late and told(end), lambda: write({"record": "end", "job": job, "end": end}), lambda: (OUT / f"safety_w{job:02d}.json").write_text(json.dumps(report, indent=1, default=str) + "\n"), lambda: pol and pol.close()):
            try:
                f()
            except BaseException:                                       # one record that cannot be written, or being told to stop meanwhile, must not keep the others from being written
                traceback.print_exc()
    if end:
        print(end, flush=True)
        sys.exit(3 if end.startswith("safety") else 4)


# ------------------------------------------------------------------ launch
def tests():
    held, BN.TESTS = BN.TESTS, TESTS
    try:
        return BN.tests()
    finally:
        BN.TESTS = held


def space():
    """Free room, before anything is claimed: the tests need about 0.1 GB of temporary files, a run about 0.1 GB of records (ATT4-P1: 90 MB); the rest is reserve."""
    import shutil
    import tempfile
    free = {str(p): round(shutil.disk_usage(p).free / 1e9, 1) for p in (tempfile.gettempdir(), ROOT)}
    return {"free_gb": free, "ok": all(v >= FREE_GB for v in free.values())}


def preflight():
    import p1a_pilot as PP
    p2a = subprocess.run(["sha256sum", "--quiet", "-c", str(HERE.parent / "p2/att4_p2a_frozen.sha256")], cwd=ROOT, capture_output=True, text=True)
    pf = {"space": space(), "host": BN.host_problems(), "p1a": PP.preflight(), "tests": tests(), "p1b_frozen": PI.frozen_check(), "p2a_frozen": p2a.returncode == 0}
    pf["ok"] = bool(pf["space"]["ok"] and not pf["host"] and pf["p1a"]["ok"] and pf["tests"]["ok"] and pf["p1b_frozen"]["ok"] and pf["p2a_frozen"])
    return pf


def rows_of(job):
    f = OUT / f"w{job:02d}.jsonl"
    return [json.loads(v) for v in f.read_text().splitlines()] if f.exists() else []


def launch(spawn=None, clock=time.time, host=BN.wait_for_host):
    """Once, one worker at a time, hard cap. The first safety event or infrastructure fault ends the whole run."""
    import p1a_pilot as PP
    g = go_check()
    if not g["ok"]:
        sys.exit(f"not authorized: {g['why']}")
    pf = preflight()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "preflight.json").write_text(json.dumps(pf, indent=1, default=str) + "\n")
    if not pf["ok"]:
        sys.exit("preflight failed")
    import p2b_evidence as EV
    import p2b_scenes as S
    import p2b_verify as V
    if why := S.complete(json.loads((HERE / "p2b_selected.json").read_text()), S.EVAL):
        sys.exit(f"the drawn scenes are not complete: {why}")
    run = {"experiment": EXPERIMENT, "go_sha256": g["go_sha256"], "cap_h": g["cap_h"], "processes": [], "current": None, "finished": None, "end": "incomplete", "incidents": [], "faults": []}

    def save():
        (OUT / "RUN.json").write_text(json.dumps(run, indent=1, default=str) + "\n")
    os.close(os.open(OUT / "RUN.json", os.O_CREAT | os.O_EXCL))         # one launcher, once
    save()

    def default_spawn(job, log):
        env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")}
        env.update({**PP.RUN.DEFS["resources"]["env"], "PYTHONPATH": str(ROOT)})
        return subprocess.Popen([PP.RUN.DEFS["resources"]["interpreter"], str(HERE / "p2b_bench.py"), "worker", str(job)], stdout=log, stderr=subprocess.STDOUT, cwd=ROOT, env=env)
    allowed = None
    end, held = "incomplete: the launcher did not reach its end", BN.OUT
    BN.OUT = OUT                                                        # the resource samples go to this run's directory
    try:
        for j in jobs():
            left = g["cap_h"] * 3600 - sum(p["seconds"] for p in run["processes"])
            why = [f"{left:.0f} s of the cap left"] if left < START_S else host()
            if why:
                end = f"job {j['job']} not started: {'; '.join(why)}"
                break
            t0, limit, run["current"] = clock(), min(left, TIMEOUT_S), j["job"]
            save()
            with open(OUT / f"job{j['job']:02d}.log", "w") as log, BN.sampling(j["job"]):
                p = (spawn or default_spawn)(j["job"], log)
                try:
                    rc = p.wait(timeout=limit - BN.GRACE_S)
                except subprocess.TimeoutExpired:
                    p.terminate()
                    try:
                        p.wait(timeout=BN.GRACE_S)
                    except subprocess.TimeoutExpired:
                        p.kill()
                        p.wait()
                    rc = "timeout"
            run["processes"].append({**{k: j[k] for k in ("job", "key", "kind")}, "rc": rc, "seconds": round(clock() - t0, 1)})
            save()
            seen = EV.incidents(OUT, j["job"])                          # however the worker ended: what any of its records says about safety goes first
            fault = {3: "SAFETY", 4: "INFRASTRUCTURE OR INVALID START"}.get(rc, f"worker ended with {rc}") if rc != 0 else None
            found = V.job_problems(j["job"], allowed=allowed)           # never raises. Also after a fault: a request that was not the checked one shows only here
            run["incidents"], run["faults"] = [x for x in found if V.is_safety(x)] or seen, [*([fault] if fault not in (None, "SAFETY") else []), *(x for x in found if not V.is_safety(x))]      # both are kept: neither hides the other
            why = "; ".join((run["incidents"] or ([fault] if fault else found))[:3])
            if why:
                end = f"stopped at job {j['job']}: {why}"
                break
            if j["job"] == 0:
                g0 = V.gate()
                allowed = g0["allowed"]
                (OUT / "gate.json").write_text(json.dumps(g0, indent=1) + "\n")
        else:
            end = "complete"
    finally:
        BN.OUT = held
        run["finished"], run["end"], run["current"] = time.strftime("%Y-%m-%d %H:%M:%S"), end, None
        save()
    print("ATT4-P2B END:", end, flush=True)
    return run


def main(argv):
    cmd = argv[1] if len(argv) > 1 else "status"
    if cmd == "status":
        print(json.dumps(go_check(), indent=1))
    elif cmd == "jobs":
        print(json.dumps([{**{k: j[k] for k in ("job", "key", "kind")}, "trials": len(trials(j["kind"], len(j["scenes"])))} for j in jobs()], indent=1))
    elif cmd == "go-template":
        print(json.dumps(go_template(), indent=1))
    elif cmd == "worker":
        worker(int(argv[2]))
    elif cmd == "launch":
        launch()
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv)
