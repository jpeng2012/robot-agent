"""ATT4-P2 forward safety corrections (simulation workers only). Nothing frozen is edited; everything is put back on exit.

Two motions ran without the safety monitor in every stage from ATT2 to ATT4-P1:
  1. D2/P2 determinism replay (att2p2_deferred.DeferredStack._branch): when an episode ended AT the refusal there were no later actions
     to replay, so the PREVIOUS move's relative actions were replayed from the refusal state, i.e. from the wrong place.
  2. Set-up (v2_f045_worker.CounterSim.reset): the arm is driven from the kitchen's reset posture down to the start pose; its elbow
     (joint 4) rests on its limit on the way.

Corrections
  Watch         after EVERY control step, whoever made it, the deployed monitor's own rules are evaluated on the state reached. A next
                step from a violating state is refused with a SafetyStop. No threshold is changed and no violation is dropped: all are logged.
  SafeStack     the determinism replay starts from its own source state (a snapshot taken where the replayed move really began), under
                the references that held then, and must reproduce every recorded physics digest and end exactly at the refusal state.
  start_state   set-up without motion: the arm is PLACED at its start posture (positions written while nothing moves), the posture is
                checked before anything is stepped, and the arm then settles for five watched steps."""
import contextlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STARTS = HERE / "p2_starts.json"
START_MARGIN_RAD = 0.080                                                # the deployed planner's own margin: stricter than the monitor's 0.050
SETTLE_STEPS = 5                                                        # as v2_f045_worker.reset
POSE_TOL = (0.004, 0.03)                                                # as v2_f045_worker.reset
CONTEXT = ("obj", "others", "others0", "base0", "cube0")                # what the monitor's rules refer to


def safety_stop(why):
    import att2p2_probe as P
    return P.SafetyStop(why)


# ------------------------------------------------------------------ 1. every step is watched
class Watch:
    """`with Watch(step_class, monitor_class) as w:` for the life of a worker. The rules are the deployed monitor called with
    grasped=True: joint margin, workspace, contact with the kitchen, contact of the robot or the held object with any other object, any
    other object moved, base drift. (Its one remaining rule, "object disturbed before the grasp", depends on the skill and stays with it.)"""

    def __init__(self, step_cls, monitor_cls):
        self.step_cls, self.monitor_cls = step_cls, monitor_cls
        self.n, self.checked, self.violations, self.trace, self.pending = 0, 0, [], [], None
        self.set_down, self.before_event, self.after_event, self.events = [], None, None, 0

    def references(self, sim):
        """Where every other object should be: the monitor's own reference, except for one the TASK itself has just set down elsewhere
        (`task_events`), which should be where the task put it. The caller's reference (`sim.others0`) is not touched."""
        ref = getattr(sim, "others0", None)
        moved = next((m for d, m in reversed(self.set_down) if d is ref), None)          # the latest: a restored state brings the same dictionary back
        if not moved:
            return ref
        here = {o: np.asarray(sim.pose_of(o)[0], float) for o in moved if o in ref}      # a state from BEFORE the event may have been restored: then the caller's reference is the right one
        return {**ref, **{o: moved[o] for o, p in here.items() if np.linalg.norm(p - moved[o]) < np.linalg.norm(p - ref[o])}}

    def rule(self, sim):
        held, ref = getattr(sim, "others0", None), self.references(sim)
        if ref is held:
            return self.monitor0(sim, True)
        sim.others0 = ref
        try:
            return self.monitor0(sim, True)
        finally:
            sim.others0 = held

    def note_event(self, sim):
        """Before the first step after a task event: which objects did the task set down, and where? Only those get a new reference."""
        before, self.before_event = self.before_event, None
        now = {o: np.array(sim.pose_of(o)[0], float) for o in sim.others}
        self.set_down.append((sim.others0, {o: p for o, p in now.items() if o in before and np.linalg.norm(p - before[o]) > 1e-9}))
        self.events += 1
        if self.after_event is not None:
            self.after_event(sim)

    def __enter__(self):
        w, step0 = self, self.step_cls.step
        self.step0, self.monitor0 = step0, self.monitor_cls.monitor

        def step(sim, a):
            if w.pending is not None and (why := w.rule(sim)):          # the state may have been restored since: look again before refusing
                w.pending["continued"] = True
                raise safety_stop(f"a step was asked for from a state that violates the monitor: {why}")
            w.pending = None
            if w.before_event is not None:
                w.note_event(sim)
            w.trace.append((np.array(a, copy=True), context(sim, w.references(sim))))
            out = step0(sim, a)
            w.n += 1
            why = w.rule(sim)
            w.checked += 1
            if why:
                w.pending = {"step": w.n, "why": str(why), "seen_by_the_caller": False, "continued": False}
                w.violations.append(w.pending)
            return out

        def monitor(sim, grasped):
            out = w.monitor0(sim, grasped)
            if out and w.pending is not None:
                w.pending["seen_by_the_caller"] = True
            return out
        self.step_cls.step, self.monitor_cls.monitor = step, monitor
        return self

    def __exit__(self, *a):
        self.step_cls.step, self.monitor_cls.monitor = self.step0, self.monitor0

    def report(self):
        """`unseen`: a violation no caller asked about, for instance on the last step of a phase. A run with one is not clean."""
        return {"steps": self.n, "checked": self.checked, "complete": self.n == self.checked, "violations": self.violations,
                "unseen": sum(not v["seen_by_the_caller"] for v in self.violations), "task_events": self.events}

    def contexts_of(self, actions):
        """The references that held when exactly these actions were last made, or None if they never were."""
        n = len(actions)
        for k in range(len(self.trace) - n, -1, -1):
            if all(np.array_equal(self.trace[k + j][0], actions[j]) for j in range(n)):
                return [c for _, c in self.trace[k:k + n]]
        return None


@contextlib.contextmanager
def task_events(watch):
    """Some tasks set an object down elsewhere, or take it away, between two moves (v2_f055_worker.event, v2_f057_worker.vanish), then hold
    still for five steps. The objects are placed, not pushed. The watch must not read that as a disturbance, and must go on checking everything else."""
    import v2_f055_worker as W55
    import v2_f057_worker as W57
    import v2_f058_worker as W58
    import v2_f059_worker as W59
    places = [(W55, "event"), (W57, "vanish"), (W58, "vanish"), (W59, "vanish")]
    held = [(m, n, getattr(m, n)) for m, n in places]

    def wrap(f):
        def event(sim, *a, **kw):
            watch.before_event = {o: np.array(sim.pose_of(o)[0], float) for o in sim.others}
            try:
                return f(sim, *a, **kw)
            finally:
                watch.before_event = None
        return event
    for m, n, f in held:
        setattr(m, n, wrap(f))
    try:
        yield
    finally:
        for m, n, f in held:
            setattr(m, n, f)


def context(sim, others0=None):
    out = {k: (dict(v) if isinstance(v, dict) else list(v) if isinstance(v, list) else np.array(v, copy=True) if isinstance(v, np.ndarray) else v)
           for k in CONTEXT if (v := getattr(sim, k, None)) is not None}
    if others0 is not None:
        out["others0"] = {o: np.array(p, copy=True) for o, p in others0.items()}
    return out


# ------------------------------------------------------------------ 2. the determinism replay, from where it belongs
def window(acts, step_at_S, source_index, n):
    """What may be replayed. After S if the episode went on (S is then the source); else the last move, from its own source state."""
    after = list(acts[step_at_S:step_at_S + n])
    if after:
        return {"kind": "continuation", "start": int(step_at_S), "actions": after, "source": "deployed actions after S, from S"}
    if source_index is not None and source_index < step_at_S:
        return {"kind": "surrogate", "start": int(source_index), "actions": list(acts[source_index:step_at_S]), "source": "the last deployed move, from its own source state up to S"}
    return {"kind": "empty", "start": None, "actions": [], "source": "no deployed action with a source state"}


def safe_stack(base, watch):
    """`base`: d2_branch.BranchStack. The class P1a's worker should build instead."""
    import att2p2_deferred as DF
    import att2p2_state as ST

    class SafeStack(base):
        def install(self, below):
            raw, me = below["move"], self
            me.raw_move = raw
            me.source, me.first_step, me.first_trace = None, int(me.step_count()), len(watch.trace)

            def remember(sim):
                me.source = {"index": int(me.step_count()), "S": ST.Snapshot(me.B, sim, {"sim": sim, **me.B.env_roots(sim)})}

            def move(sim, *a, **kw):                                    # below the stack's own gate: called only for an authorized move
                remember(sim)
                return raw(sim, *a, **kw)
            watch.after_event = remember                                # a task event is a jump no action explains: a replay can only start after it
            super().install({**below, "move": move})

        def uninstall(self):
            super().uninstall()
            self.B.H.move = self.raw_move                               # the base class puts back the wrapper it was given
            watch.after_event = None

        def _diagnose(self, m, i, st, tgt, kind, site):
            n = len(self.captures)
            super()._diagnose(m, i, st, tgt, kind, site)
            if not self.in_deferred and len(self.captures) == n + 1:
                self.captures[-1]["source"] = self.source

        def _one(self, ph, cap, *a, **kw):
            held, src = DF.ttp_window, cap.get("source")
            me, me.cap, me.replays, me.win = self, cap, [], None

            def ttp_window(acts, step_at_S, events, n=DF.REPLAY_STEPS):
                me.win = window(acts, step_at_S, src and src["index"], n)
                return me.win
            DF.ttp_window = ttp_window
            try:
                super()._one(ph, cap, *a, **kw)
            finally:
                DF.ttp_window = held
                self.cap = None
                if self.traces and self.traces[-1].get("gates") is not None:
                    self.traces[-1]["gates"]["source_replay"] = {"window": {k: me.win[k] for k in ("kind", "start", "source")} if me.win else None, "replays": self.replays,
                                                                 "ok": me.win is not None and all(r["ok"] for r in self.replays) and (bool(self.replays) or not me.win["actions"])}
                    t = self.traces[-1]["gates"].get("tt_p") or {}
                    if self.replays and t.get("replayed") and me.win["kind"] == "surrogate":      # the runner compares the end with S; a replay that rightly ENDS at S still moved
                        t["nontrivial"] = t["exercised"] = bool(self.replays[0]["moved"])

        def _branch(self, sim, actions, S):
            cap = getattr(self, "cap", None)
            if cap is None:                                             # D2's replay of C0 from S: already from its own source state, but under the references C0 had
                ctx, rows = watch.contexts_of(actions), []
                if ctx is None:
                    raise safety_stop("a replay of actions that were never made")
                with DF.replay_phase():
                    for a, c in zip(actions, ctx):
                        for name, v in c.items():
                            setattr(sim, name, v)
                        self.B.replay_step(sim, a)
                        rows.append(self.B.step_fields(sim))
                return {"rows": rows, "end": S.digest_now()}
            k0, live = self.win["start"], list(self.live_digests() or [])
            if self.win["kind"] == "surrogate":
                self._restore_or_stop(cap["source"]["S"], "the source state of the replay")
            rows, first, start = [], None, self.B.physics_digest(sim)
            with DF.replay_phase():
                for k, a in enumerate(actions):
                    for name, v in watch.trace[self.first_trace + k0 + k - self.first_step][1].items():     # the references the monitor had at this step
                        setattr(sim, name, v)
                    self.B.replay_step(sim, a)                          # Sim.step: watched
                    rows.append(self.B.step_fields(sim))
                    if first is None and k0 + k < len(live) and rows[-1].get("mj") != live[k0 + k]:
                        first = k
            ends_at_S = None if self.win["kind"] != "surrogate" else bool(self.B.physics_digest(sim) == self.S_physics(cap["S"]))
            self.replays.append({"steps": len(rows), "first_step_that_differs_from_the_episode": first, "ends_at_S": ends_at_S, "moved": bool(rows) and rows[0].get("mj") != start,
                                 "ok": bool(first is None and ends_at_S is not False and len(rows) == len(actions))})
            return {"rows": rows, "end": S.digest_now()}

        @staticmethod
        def S_physics(S):
            return S.parts["physics"]
    return SafeStack


# ------------------------------------------------------------------ 3. set-up without motion
def recorded_start(scene):
    """The start posture an earlier, reviewed run settled in for this very scene and start pose, or None (p2_starts.json)."""
    if not STARTS.exists():
        return None
    for x in json.loads(STARTS.read_text())["starts"]:
        if x["reset_seed"] == scene.get("reset_seed") and np.allclose(x["pos"], scene["start"]["pos"], atol=1e-9):
            return np.array(x["q_rad"])
    return None


def solve_start(sim, pos, R):
    """Joint angles that put the hand at the start pose, by the simulator's own chain solver on a scratch copy (no motion)."""
    import v2_f037_select as S37
    r = sim.ik_chain([(np.asarray(pos, float), np.asarray(R, float))], q0=np.asarray(sim.q_ref, float), iters=S37.IK_ITERS * 5, null=S37.IK_NULL, mass=True, tol=(0.002, 0.01))
    return np.array(r["q_end"]) if r["converged"] else None


def check_start(q, jrange):
    m = np.minimum(q - jrange[:, 0], jrange[:, 1] - q)
    return (None if np.isfinite(m).all() and m.min() >= START_MARGIN_RAD else f"start posture too close to a joint limit (joint {int(np.argmin(m)) + 1}, {float(m.min()):.3f} rad)"), float(m.min())


def place_arm(sim, q):
    """Write the arm and finger positions with zero speed, and let the controllers take the present pose as their goal. Not a motion."""
    d, r = sim.env.sim.data, sim.env.robots[0]
    d.qpos[sim.qadr], d.qvel[sim.vadr] = q, 0.0
    d.qpos[sim.fadr] = np.array([0.04, -0.04])
    d.qvel[robot_dofs(sim)] = 0.0                                       # arm, fingers, base and torso
    r.gripper["right"].current_action = np.array([1.0, -1.0])
    sim.env.sim.forward()
    cc = r.composite_controller
    for c in cc.part_controllers.values():
        if hasattr(c, "update"):
            c.update(force=True)
    cc.update_state()
    cc.reset()
    for c in cc.part_controllers.values():
        if getattr(c, "input_ref_frame", None) == "base":               # its reset stores a world-frame goal; None makes the next command start from the present pose, in the right frame
            c.goal_pos = c.goal_ori = None


def robot_dofs(sim):
    m = sim.env.sim.model._model
    return np.array([int(m.jnt_dofadr[j]) for j in range(m.njnt) if m.joint(j).name.startswith(("robot0", "gripper0", "mobilebase0"))], dtype=int)


@contextlib.contextmanager
def start_state(log):
    """`CounterSim.reset` with the driven prelude replaced. The lines before and after it are the deployed ones (a test compares them)."""
    import v2_f045_worker as W45
    held = W45.CounterSim.reset
    W45.CounterSim.reset = lambda sim, scene: reset(sim, scene, log)
    try:
        yield
    finally:
        W45.CounterSim.reset = held


def reset(self, scene, log):
    from v2_f045_worker import BASE_YAW, K, TRAIN_TABLE_Z, V1C  # noqa: F401
    # >>> deployed: v2_f045_worker.reset, before the prelude
    env = self.env
    if scene.get("reset_seed") is not None:                         # the kitchen's own reset draws random numbers; fixed per task so that every condition starts from the same state
        np.random.seed(scene["reset_seed"])
        env.rng = np.random.default_rng(np.random.SeedSequence(scene["reset_seed"]))
    if getattr(self, "_renderer", None) is not None:              # the kitchen rebuilds its model (and its graphics context) at every reset: the renderer is released first and rebuilt on demand
        try:
            self._renderer.close()
        except Exception:
            pass
    self._renderer = None
    V1C.ACTIVE = list(self.names.values())                          # the V1 scene class reads its object set from a module global at every reset: set it to this simulator's
    env.reset()
    self._place_robot()
    d = env.sim.data
    z = TRAIN_TABLE_Z + self.cube_half[2]
    cy = scene["cube_yaw"]
    self._set_object(self.obj, scene["cube_xy"], cy)
    for o, (xy, yaw) in (scene.get("others") or {}).items():
        self._set_object(o, xy, yaw)
    env.sim.forward()
    self.base0 = self.base_pose()
    gp, gR = K.grasp_pose([scene["cube_xy"][0], scene["cube_xy"][1], z], cy, scene["grasp"], self.R_down, self.closing_angle)
    st = scene["start"]
    sR = K.rz(st["yaw"]) @ K.rotvec_to_mat([st["tilt"][0], st["tilt"][1], 0.0]) @ self.R_down
    self.subgoal = K.make_subgoal("reach_to_grasp", object_ref="cube")
    self.cube0 = self.cube()[0]
    self.others0 = {o: self.pose_of(o)[0] for o in self.others}
    # <<< deployed
    q = recorded_start(scene)
    rec = {"reset_seed": scene.get("reset_seed"), "from": "recorded posture" if q is not None else "solved", "why": None}
    if q is None:
        q = solve_start(self, st["pos"], sR)
    rec["why"], rec["margin_rad"] = ("no posture reaches the start pose", None) if q is None else check_start(q, self.jrange)
    ok, i = False, 0
    if rec["why"] is None:
        place_arm(self, q)
        p, R = self.eef()
        e = float(np.linalg.norm(np.asarray(st["pos"]) - p)), float(np.linalg.norm(K.mat_to_rotvec(sR @ R.T)))
        rec["pose_error"] = e
        if e[0] >= POSE_TOL[0] or e[1] >= POSE_TOL[1]:
            rec["why"] = "the placed posture misses the start pose"
        elif (stop := self.monitor(True)):                              # before anything is stepped
            rec["why"] = f"the placed posture violates the monitor: {stop}"
        else:
            ok = True
    log.append(rec)
    if not ok:                                                          # fail closed: nothing is stepped, the scene is invalid
        return {"start_reached": False, "prelude_steps": 0, "valid": False, "monitor_at_start": rec["why"], "state_hash": self.state_hash(), "torso_m": float(d.qpos[self.torso_adr]),
                "object_settled_shift_m": None, "cube_tilt": float(self.cube()[1][2, 2])}
    # >>> deployed: v2_f045_worker.reset, after the prelude
    for _ in range(5):
        self.step(K.track_action(np.zeros(3), np.zeros(3), -1.0))
    self.cube0 = self.cube()[0]
    self.others0 = {o: self.pose_of(o)[0] for o in self.others}
    gp[2] += self.cube0[2] - z
    bp = self.base_pose()
    gpb, gRb = K.to_base(gp, gR, bp)
    self.subgoal = K.make_subgoal("reach_to_grasp", ee_pos=gpb, ee_R=gRb, object_ref="cube")
    self.goal_world = (gp, gR)
    stop = self.monitor(False)
    moved = float(np.linalg.norm(self.cube0[:2] - np.asarray(scene["cube_xy"])))
    return {"start_reached": ok, "prelude_steps": i, "valid": bool(ok and stop is None and moved < 0.003), "monitor_at_start": stop, "state_hash": self.state_hash(), "torso_m": float(d.qpos[self.torso_adr]),
            "object_settled_shift_m": moved, "cube_tilt": float(self.cube()[1][2, 2])}
    # <<< deployed


@contextlib.contextmanager
def forward(watch_out):
    """All corrections, for a worker: `with forward(list) as watch`. P1a's worker then builds SafeStack."""
    import d2_branch as BR
    import v2_f028_worker as W28
    import v2_f045_worker as W45
    log, held = [], BR.BranchStack
    with start_state(log), Watch(W28.Sim, W45.CounterSim) as w, task_events(w):
        BR.BranchStack = safe_stack(held, w)
        try:
            yield w
        finally:
            BR.BranchStack = held
            watch_out.append({**w.report(), "starts": log})


def write_starts():
    """p2_starts.json from ATT4-P1's recordings: the joints after the last set-up step, for the cases it ran (CPU, offline)."""
    sys.path.insert(0, str(HERE.parent / "p1"))
    import p1_handpaths as HP
    D, out = HP.deployed_steps(), []
    tasks = {e["key"]: e for e in task_scenes()}
    for (tag, label), z, _ in HP.runs():
        if label != "m|episode":
            continue
        key = list(HP.CASES.values())[int(tag[1:]) - 6]
        n, _ = D[tag]
        still = (np.abs(z["action"][:n, :6]).max(1) == 0) & (z["action"][:n, 6] < 0)
        k = next(k for k in range(SETTLE_STEPS - 1, n) if still[k - SETTLE_STEPS + 1:k + 1].all())      # the five still steps that end every set-up
        q = z["qpos_arm"][k]
        out.append({"key": key, "reset_seed": tasks[key]["seed"], "pos": tasks[key]["start"]["pos"], "q_rad": q.tolist(), "max_speed_rad_s": float(np.abs(z["qvel_arm"][k]).max()),
                    "source": f"out/att4_p1/paths ({tag}), step {k}"})
    STARTS.write_text(json.dumps({"schema": "att4.p2.starts.v1", "starts": out}, indent=1) + "\n")
    return out


def task_scenes():
    import att2p2_run as RUN
    for e in RUN.episodes()[0]:
        t = e["task"]
        yield {"key": f"{t['id']}@{e['level']}", "seed": t["seed"], "start": t["arm_start"]}
