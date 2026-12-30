"""ATT2-P2 I5: CPU and adversarial tests of the runtime implementation (docs/scale001/m10/ddce/att2/p2).

CPU only, no simulator: a fake V2 world stands in for the deployed loop. Its loop has the deployed structure (first
look, plan, per-move look + option check, one replan through a separate `_replan`, terminal diagnose, gated `H.move`)
and its call sites are registered by code object exactly as RealBackend registers v2_f059_worker.run and
v2_f058_worker._replan. The fake observer's noise is counter-based (keyed by the look number, as the V2 camera) and
also consumes numpy's global generator, so a probe that did not restore the look counter or the generators would
change the deployed continuation.

What these tests verify on CPU: the authorization layer (§10.4 cases 1-10 and the allow cases), snapshot/restore
contracts and exception safety, probe-chain structure and budget, relaxed-context restoration, arm rule tables,
evidence isolation (E2 perturbation; no privileged key in the runtime part), record validation, reference stability
and labels, task-grouped bootstrap and metrics, the Stage 0 comparator, and frozen-protocol consistency.
What they cannot verify (Stage 0, live only): MuJoCo state restoration, contact sets, robosuite controller state,
GPU-policy determinism, the real observer's look path, real dispatch isolation, timing."""
import copy
import json
import math
import random
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
ATT2 = ROOT / "docs/scale001/m10/ddce/att2"
P2 = ATT2 / "p2"
sys.path.insert(0, str(ATT2))
sys.path.insert(0, str(P2))
import att2_evidence as A  # noqa: E402
import att2p2_arms as ARMS  # noqa: E402
import att2p2_auth as auth  # noqa: E402
import att2p2_probe as P  # noqa: E402
import att2p2_reference as R  # noqa: E402
import att2p2_run as RUN  # noqa: E402
import att2p2_score as S  # noqa: E402
import att2p2_state as state  # noqa: E402

DEFS = json.loads((ATT2 / "p2_definitions.json").read_text())
OBJS = ["a", "b", "c"]
START = [(0.0, 0.0, 0.0), (0.0, 0.20, 0.0), (0.25, 0.14, 0.0)]
GOALS = [(0.30, 0.0, 0.0), (0.30, 0.0725, 0.0), (0.0, -0.20, 0.0)]


# ================================================================== the fake V2 world
def make_world(offsets=None, blind=(), uncertain=(), bump_on_view=0.0, reach=True, exec_table=None):
    """A fresh fake V2 world (fresh module namespaces: the stack patches their attributes)."""
    M = types.SimpleNamespace(BODY_GAP_M=0.010, FINGER_REACH_M=0.058, HAND_HALF_M=0.030)
    S37 = types.SimpleNamespace(CHAIN_MARGIN_RAD=0.08)
    K35 = types.SimpleNamespace(MIN_TRANSPORT_M=0.08)
    W = types.SimpleNamespace(offsets=offsets or {}, blind=set(blind), uncertain=set(uncertain), exec_table=exec_table or {}, exec_calls=[])

    class Sim:
        def __init__(self):
            self.q = np.array(START, float)
            self.eef = np.zeros(3)
            self.t_steps = np.zeros(1)
            self.look_id, self.active, self.bump_on_view, self.reach = 0, None, bump_on_view, reach

        def new_look(self):
            self.look_id += 1

        def activate(self, o):
            self.active = o

        def true_pose(self, o):
            k = OBJS.index(o)
            return np.array([self.q[k, 0], self.q[k, 1], 0.0]), self.q[k, 2]

    class VO:
        def __init__(self, sim):
            self.sim, self.history, self.retries, self.cam = sim, [], 0, types.SimpleNamespace(frames_taken=0)

        def look(self, need=()):
            L = self.sim.look_id
            self.history.append(L)
            self.cam.frames_taken += 1
            if L in W.blind:
                return None, {"index": L, "why_abstain": "needed object unseen", "uncertain": L in W.uncertain}
            off = W.offsets.get(L, {})
            jit = np.random.normal(0.0, 1e-5, size=(3, 2))             # consumes the global generator, as a probe must not leak
            rng = np.random.default_rng(1000 + L)                       # counter-based camera noise
            out = []
            for k in range(3):
                dx, dy = off.get(k, (0.0, 0.0))
                n = rng.normal(0.0, 2e-5, size=2)
                out.append((float(self.sim.q[k, 0] + dx + n[0] + jit[k, 0]), float(self.sim.q[k, 1] + dy + n[1] + jit[k, 1]), float(self.sim.q[k, 2])))
            return out, {"index": L}

        def retry(self):
            self.retries += 1

        def note_move(self, i, tgt, **kw):
            self.history.append(("moved", int(i)))

    def _clear(m, i, centre, st, cand):
        best = (math.inf, None, None)
        for j in range(m.n):
            if j == i:
                continue
            d = math.hypot(st[j][0] - centre[0], st[j][1] - centre[1])
            b = d - (m.rad[i] + m.rad[j] + M.BODY_GAP_M)
            if b < best[0]:
                best = (b, m.objs[j], "body")
            if cand["hand"]:
                h = d - (M.FINGER_REACH_M + m.rad[j]) - 0.01
                if h < best[0]:
                    best = (h, m.objs[j], "hand")
        for x, y, r in m._f052.obstacles:
            b = math.hypot(x - centre[0], y - centre[1]) - (m.rad[i] + r + M.BODY_GAP_M)
            if b < best[0]:
                best = (b, "extra", "body")
        return best

    class UModel:
        def __init__(self, sim, t, obs):
            self.sim, self.t, self.obs, self.n, self.objs = sim, t, obs, 3, list(OBJS)
            self.rad = np.array([0.03, 0.03, 0.03])
            self.goal = [tuple(g) + (0,) for g in GOALS]
            self.cands = {i: [{"id": f"{i}c0", "hand": False, "j": 0.10}, {"id": f"{i}c1", "hand": True, "j": 0.09}] for i in range(3)}
            self.ik, self.ik_calls, self.buffers = {}, 0, []
            self._f052 = types.SimpleNamespace(obstacles=[])

        def slack(self, i, st, tgt):
            src = st[i]
            out = {"carry_m": float(math.hypot(tgt[0] - src[0], tgt[1] - src[1]) - K35.MIN_TRANSPORT_M), "candidates": []}
            others = [tuple(s) for s in st]
            for c in self.cands[i]:
                g, p = _clear(self, i, src, others, c), _clear(self, i, tgt, others, c)
                out["candidates"].append({"id": c["id"], "grasp_m": float(g[0]), "grasp_by": [g[1], g[2]], "place_m": float(p[0]), "place_by": [p[1], p[2]],
                                          "joint_rad": float(c["j"] - S37.CHAIN_MARGIN_RAD)})
            ok = [min(e["grasp_m"], e["place_m"]) for e in out["candidates"] if e["joint_rad"] >= 0]
            out["geometry_m"] = float(max(ok)) if ok else None
            out["feasible"] = bool(out["carry_m"] >= 0 and ok and max(ok) >= 0)
            return out

        def option(self, i, st, tgt, checked=True):
            self.ik_calls += 1                                          # kinematics cache side effects, as UModel.margin
            self.ik[(int(i), round(float(tgt[0]), 6), round(float(tgt[1]), 6))] = self.ik_calls
            s = self.slack(i, st, tgt)
            if s["carry_m"] < 0:
                return None
            for e in s["candidates"]:
                if min(e["grasp_m"], e["place_m"]) >= 0 and e["joint_rad"] >= 0:
                    return e["id"]
            return None

        def diagnose(self, i, st, tgt):
            return {"feasible": self.slack(i, st, tgt)["feasible"]}

        def satisfied(self, i, st):
            return math.hypot(st[i][0] - self.goal[i][0], st[i][1] - self.goal[i][1]) < 0.01

        def truth(self):
            return tuple((float(x), float(y), float(yaw), 0) for x, y, yaw in self.sim.q)

        def apply(self, st, i, tgt):
            st = list(st)
            st[i] = (tgt[0], tgt[1], tgt[2], 1)
            return tuple(st)

    def make_plan(m, cond, st, max_moves=4):
        """Deterministic search over orders of the unsatisfied objects (the real planner searches sequences too)."""
        import itertools
        todo = [i for i in range(m.n) if not m.satisfied(i, st)]
        for order in itertools.permutations(todo):
            if len(order) > max_moves:
                continue
            cur, steps = tuple(st), []
            for i in order:
                cid = m.option(i, cur, m.goal[i])
                if cid is None:
                    break
                steps.append({"object": i, "target": list(m.goal[i][:3]), "candidate": cid, "buffer": False})
                cur = m.apply(cur, i, m.goal[i])
            else:
                return {"action": "SELECT", "steps": steps, "nodes": len(steps), "reason": None}
        return {"action": "ABSTAIN", "steps": None, "nodes": 0, "reason": "no feasible sequence"}

    def move(sim, m, i, est, tgt, cid, ctl_a, ctl_b, switch, mode="propagate", level="L0"):
        e = np.random.normal(0.0, 3e-4, size=2)
        sim.q[i, 0], sim.q[i, 1] = tgt[0] + e[0], tgt[1] + e[1]
        sim.t_steps += 150
        return {"complete": True, "grasped": True, "stop": None, "steps": 150, "xy_err_m": float(np.hypot(*e))}

    def goto_overview(sim):
        sim.eef[:] = (0.1, 0.0, 0.5)
        sim.t_steps += 40
        if sim.bump_on_view:
            sim.q[0, 0] += sim.bump_on_view
        return 40, None, bool(sim.reach)

    def _obstacles(m, sim, t, vo):
        m._f052 = types.SimpleNamespace(obstacles=[])
        m.clear = m.slack                                               # a bound method stored on the instance, as F052
        return m

    def _observer(spec, sim, t):
        vo = VO(sim)
        return vo, vo.cam

    G = types.SimpleNamespace(make_plan=make_plan, UModel=UModel, MAX_MOVES=4, PRED_STEPS_PER_MOVE=180, _yaw=lambda R: float(R))
    H = types.SimpleNamespace(move=move)
    W53 = types.SimpleNamespace(goto_overview=goto_overview)
    F52 = types.SimpleNamespace(_obstacles=_obstacles)
    W55 = types.SimpleNamespace(_everything=lambda sim, t: list(t["objects"]))

    def _replan(rec, m, st, i, tgt, sim, t):
        if rec["replans"] >= 1:
            return None
        rec["replans"] += 1
        left = int(min(G.MAX_MOVES, (750 - rec["steps"]) // G.PRED_STEPS_PER_MOVE))
        p = G.make_plan(m, "nominal", st, max_moves=left) if left >= 1 else {"action": "ABSTAIN", "steps": None, "reason": "no move left in the horizon"}
        p["replan"] = {"after_moves": len(rec["moves"]), "steps": rec["steps"], "object": i, "max_moves": left, "checks": m.diagnose(i, st, tgt)}
        rec["plans"].append(p)
        return list(p["steps"] or []) if p["action"] == "SELECT" else None

    W58 = types.SimpleNamespace(_replan=_replan)

    def run(sim, t, cond, ctl_a, ctl_b, switch=None):
        """The deployed loop's structure (v2_f059_worker.run), on the fake world."""
        sim.look_id = 0
        rec = {"valid": True, "moves": [], "plans": [], "steps": 0, "refusals": [], "looks": {"x": []}, "views": [], "replans": 0, "event": None}
        vo, cam = W59._observer(cond, sim, t)

        def look(need=()):
            sim.new_look()
            r, lr = vo.look(need)
            rec["looks"]["x"].append({"index": lr["index"], "need": list(need), "returned": r is not None,
                                      "estimate": None if r is None else [[round(v, 9) for v in x] for x in r]})
            if r is None and lr.get("uncertain") and not rec["views"]:
                steps, stop, reached = W53.goto_overview(sim)
                rec["steps"] += steps
                rec["views"].append({"steps": steps})
                sim.new_look()
                vo.retry()
                r, lr = vo.look(need)
                rec["looks"]["x"].append({"index": lr["index"], "need": list(need), "returned": r is not None, "estimate": None if r is None else [[round(v, 9) for v in x] for x in r]})
            return None if r is None else tuple((x, y, yaw, 0) for x, y, yaw in r)
        st = look()
        if st is None:
            rec["end"] = "perception abstain"
            return rec
        m = G.UModel(sim, t, vo)
        F52._obstacles(m, sim, t, vo)
        st_c = st
        plan = G.make_plan(m, "nominal", st_c)
        rec["plans"].append(plan)
        queue = list(plan["steps"] or []) if plan["action"] == "SELECT" else None
        if queue is None:
            rec["end"] = "abstain"
        fresh = True
        while queue and "end" not in rec:
            s = queue.pop(0)
            i, tgt = s["object"], s["target"]
            if not fresh:
                st = look(need=(i,))
                if st is None:
                    rec["end"] = "perception abstain"
                    break
                st_c = st
                F52._obstacles(m, sim, t, vo)
            cid = s["candidate"] if fresh else m.option(i, st_c, tgt)
            fresh = False
            if cid is None:
                queue = W58._replan(rec, m, st_c, i, tgt, sim, t)
                if queue is not None:
                    continue
                rec["end"] = "next move not feasible in the observed scene"
                rec["refusals"].append({"after_moves": len(rec["moves"]), "object": i, "checks": m.diagnose(i, st_c, tgt)})
                break
            mv = H.move(sim, m, i, st_c[i], tgt, cid, ctl_a, ctl_b, switch, mode="propagate", level="L0")
            rec["moves"].append({"object": i, "candidate": cid, "steps": mv["steps"], "complete": mv["complete"], "grasped": True, "stop": None, "xy_err_m": mv["xy_err_m"], "buffer": False})
            rec["steps"] += mv["steps"]
            vo.note_move(i, tgt, grasped=True, released=True)
        hm = G.UModel(sim, t, None)
        rec["goals_met"] = [hm.satisfied(i, hm.truth()) for i in range(3)]
        rec.setdefault("end", "complete" if all(rec["goals_met"]) else "plan executed, goals not met")
        return rec

    W59 = types.SimpleNamespace(run=run, _observer=_observer)

    # ---- F060 stand-ins (Tap, move_slack, _setting, analyse, execute_move, _state, _true_model)
    import contextlib

    class Tap:
        def __init__(self, sim, t):
            self.sim, self.t, self.points, self.m = sim, t, [], None

        @contextlib.contextmanager
        def installed(self):
            plan0, opt0, diag0, move0, tap = G.make_plan, G.UModel.option, G.UModel.diagnose, H.move, self

            def make_plan(m, cond, st, max_moves=4):
                p = plan0(m, cond, st, max_moves=max_moves)
                if isinstance(m.obs, VO):
                    tap.m = m
                    tap.points.append({"kind": "plan", "st": [list(map(float, s)) for s in st], "action": p["action"]})
                return p

            def option(m, i, st, tgt, checked=True):
                return opt0(m, i, st, tgt, checked)

            def diagnose(m, i, st, tgt):
                r = diag0(m, i, st, tgt)
                st_l = [list(map(float, s)) for s in st]
                if not (tap.points and tap.points[-1]["kind"] == "refusal" and tap.points[-1]["st"] == st_l):
                    tap.points.append({"kind": "refusal", "object": int(i), "st": st_l, "target": list(map(float, tgt)), "obstacles": [], "truth": tap.sim.q.tolist(), "true_extra": None})
                return r

            def move(sim, m, i, est, tgt, cid, *a, **kw):
                tap.points.append({"kind": "move", "object": int(i)})
                return move0(sim, m, i, est, tgt, cid, *a, **kw)
            G.make_plan, G.UModel.option, G.UModel.diagnose, H.move = make_plan, option, diagnose, move
            try:
                yield self
            finally:
                G.make_plan, G.UModel.option, G.UModel.diagnose, H.move = plan0, opt0, diag0, move0

    @contextlib.contextmanager
    def _setting(hm, v):
        old = (M.BODY_GAP_M, S37.CHAIN_MARGIN_RAD, K35.MIN_TRANSPORT_M, hm.buffers)
        try:
            if "gap" in v:
                M.BODY_GAP_M = v["gap"]
            if "margin" in v:
                S37.CHAIN_MARGIN_RAD = v["margin"]
            if "carry" in v:
                K35.MIN_TRANSPORT_M = v["carry"]
            yield
        finally:
            M.BODY_GAP_M, S37.CHAIN_MARGIN_RAD, K35.MIN_TRANSPORT_M, hm.buffers = old

    def _true_model(sim, t, extra=None):
        hm = G.UModel(sim, t, "truth")
        return hm

    def analyse(sim, t, tap, rec, ctl, rollouts=True):
        out = []
        for p in tap.points:
            d = dict(p)
            if p["kind"] == "refusal":
                m, i, tgt = tap.m, p["object"], tuple(p["target"])
                st = tuple(tuple(s) for s in p["st"])
                hm = _true_model(sim, t)
                tr = hm.truth()
                d["A"] = {"option": m.option(i, st, tgt), **m.slack(i, st, tgt)}
                d["B1"] = {"option": m.option(i, tr, tgt), **m.slack(i, tr, tgt)}
                d["B2"] = {"option": hm.option(i, tr, tgt), **hm.slack(i, tr, tgt)}
                d["B3"] = {"option": hm.option(i, st, tgt), **hm.slack(i, st, tgt)}
                d["pose_error"] = [{"xy_m": float(math.hypot(st[j][0] - tr[j][0], st[j][1] - tr[j][1])), "yaw_rad": 0.0} for j in range(3)]
                d["radius"] = {"A": list(map(float, m.rad)), "B2": list(map(float, hm.rad))}
                d["chain"] = {"true_initial_with_planned_placements": True, "true_now": True}
            out.append(d)
        return out

    def execute_move(sim, t, flat, i, tgt, cid, ctl):
        W.exec_calls.append((cid, float(np.random.random()), float(sim.q[0, 0])))
        sim.q[i, 0], sim.q[i, 1] = tgt[0], tgt[1]
        plan = W.exec_table.get(cid, [True])
        k = sum(1 for c, _, _ in W.exec_calls if c == cid) - 1
        r = plan[min(k, len(plan) - 1)]
        if r == "error":
            return {"candidate": cid, "error": "RuntimeError('ik')", "ok": False}
        return {"candidate": cid, "complete": bool(r), "grasped": True, "stop": None, "steps": 150, "others_moved_m": 0.0, "ok": bool(r), "clean": bool(r)}

    F60 = types.SimpleNamespace(Tap=Tap, move_slack=lambda m, i, st, tgt: m.slack(i, st, tgt), _setting=_setting, analyse=analyse,
                                execute_move=execute_move, _state=lambda sim: sim.q.copy(), _true_model=_true_model)
    W.__dict__.update({"M": M, "S37": S37, "K35": K35, "G": G, "H": H, "W53": W53, "F52": F52, "W55": W55, "W58": W58, "W59": W59, "F60": F60, "Sim": Sim, "VO": VO, "UModel": UModel})
    return W


class FakeBackend:
    def __init__(self, W):
        self.W = W
        self.G, self.H, self.W53, self.W58, self.W59, self.F52, self.F60, self.W55 = W.G, W.H, W.W53, W.W58, W.W59, W.F52, W.F60, W.W55
        self.M, self.S37, self.K35 = W.M, W.S37, W.K35
        self.plan_sites = (W.W59.run.__code__, W.W58._replan.__code__)
        self.option_sites = self.move_sites = self.first_move_sites = (W.W59.run.__code__,)

    def physics_get(self, sim):
        return np.concatenate([sim.q.ravel(), sim.eef, sim.t_steps])

    def physics_set(self, sim, buf):
        sim.q[:] = buf[:9].reshape(3, 3)
        sim.eef[:] = buf[9:12]
        sim.t_steps[:] = buf[12:13]

    def physics_digest(self, sim):
        import hashlib
        return hashlib.sha256(self.physics_get(sim).tobytes()).hexdigest()

    def truth(self, sim, t):
        return {o: [float(sim.q[k, 0]), float(sim.q[k, 1]), 0.0, float(sim.q[k, 2])] for k, o in enumerate(OBJS)}

    def contacts(self, sim):
        return sorted((OBJS[a], OBJS[b]) for a in range(3) for b in range(a + 1, 3) if math.hypot(*(sim.q[a, :2] - sim.q[b, :2])) < 0.061)

    def env_roots(self, sim):
        return {}

    def bounds_get(self):
        return {"BODY_GAP_M": self.M.BODY_GAP_M, "FINGER_REACH_M": self.M.FINGER_REACH_M, "HAND_HALF_M": self.M.HAND_HALF_M,
                "CHAIN_MARGIN_RAD": self.S37.CHAIN_MARGIN_RAD, "MIN_TRANSPORT_M": self.K35.MIN_TRANSPORT_M, "MAX_MOVES": self.G.MAX_MOVES}

    def bounds_put(self, b):
        self.M.BODY_GAP_M, self.M.FINGER_REACH_M, self.M.HAND_HALF_M = b["BODY_GAP_M"], b["FINGER_REACH_M"], b["HAND_HALF_M"]
        self.S37.CHAIN_MARGIN_RAD, self.K35.MIN_TRANSPORT_M, self.G.MAX_MOVES = b["CHAIN_MARGIN_RAD"], b["MIN_TRANSPORT_M"], b["MAX_MOVES"]


# The two-refusal scenario: at look 2 the estimate of c shifts 16 mm toward b's goal (b refused, shortfall ~2 mm;
# the replan moves c first); at look 4 the estimate of a shifts 4 mm toward b's goal (b refused again: terminal).
TWO_REFUSALS = {2: {2: (0.008, -0.014)}, 4: {0: (0.0, 0.004)}}
TASK = {"id": "fake_task_1", "seed": 7, "objects": list(OBJS), "kind": "fake"}


def ctls():
    a = lambda s, i: None                                               # noqa: E731
    a.seed, a.cnt = 700, {"n": 0}
    b = lambda s, i: None                                               # noqa: E731
    return a, b, None


def run_episode(W, stacked=True, seed=7, di=True, level="clean"):
    np.random.seed(seed)
    random.seed(seed)
    sim = W.Sim()
    ca, cb, sw = ctls()
    if not stacked:
        return W.W59.run(sim, TASK, f"safe@{level}", ca, cb, sw), None, None, sim
    B = FakeBackend(W)
    st = P.Stack(B, DEFS, level, f"{TASK['id']}@{level}", TASK, ctl=(ca, cb, sw), di_attempts=di)
    tap = W.F60.Tap(sim, TASK)
    with tap.installed():
        st.install(st.current_below())
        try:
            rec = W.W59.run(sim, TASK, f"safe@{level}", ca, cb, sw)
        finally:
            st.uninstall()
    return rec, st, tap, sim


def strip(rec):
    return json.loads(json.dumps({k: rec.get(k) for k in ("end", "steps", "plans", "moves", "looks", "views", "replans", "goals_met")}, default=float))


# ================================================================== episodes under the stack
def test_scenario_produces_a_replanned_and_a_terminal_refusal():
    rec, st, _, _ = run_episode(make_world(TWO_REFUSALS))
    assert [tr["caller"] for tr in st.traces] == ["replan", "terminal"], [tr["caller"] for tr in st.traces]
    assert rec["end"] == "next move not feasible in the observed scene" and rec["replans"] == 1 and len(rec["moves"]) == 2


def test_stack_is_transparent_and_probes_do_not_interfere():
    """Tapped + probed episode == untapped episode with the same seeds (looks, estimates, plans, moves, steps, end)."""
    u1, _, _, s1 = run_episode(make_world(TWO_REFUSALS), stacked=False)
    t, st, _, s2 = run_episode(make_world(TWO_REFUSALS), stacked=True)
    assert strip(u1) == strip(t)
    assert np.array_equal(s1.q, s2.q) and np.array_equal(s1.t_steps, s2.t_steps)
    assert all(tr["gates"]["ni"]["passed"] for tr in st.traces)


def test_wrappers_return_exactly_what_the_layer_below_returns():
    W = make_world(TWO_REFUSALS)
    B = FakeBackend(W)
    st = P.Stack(B, DEFS, "clean", "k", TASK)
    sentinel = {"x": object()}
    below = {k: (lambda *a, **kw: sentinel) for k in ("make_plan", "option", "diagnose", "move", "observer")}
    below["goto_overview"] = lambda sim: (3, None, True)
    st.install(below)
    try:
        m = types.SimpleNamespace(sim=types.SimpleNamespace(look_id=0))
        assert W.G.make_plan(m, "nominal", ()) is sentinel                # not a deployed site: pass-through
        assert W.G.UModel.option(m, 0, (), ()) is sentinel
        assert W.H.move(None, m, 0, (), (), "c") is sentinel             # another model, another site: pass-through
        assert W.W53.goto_overview(None) == (3, None, True)
        for ctx in (auth.diagnostic, lambda: auth.relaxed(B.bounds_get, B.bounds_put, {})):
            with ctx():
                with pytest.raises(auth.Refused):                       # inside a context every executor call is refused, any model or site
                    W.H.move(None, m, 0, (), (), "c")
    finally:
        st.uninstall()
    assert W.G.make_plan is below["make_plan"] and W.H.move is below["move"] and W.W59._observer is below["observer"]     # uninstall restores the layer below


def test_probe_chain_structure_budget_and_validity():
    _, st, _, _ = run_episode(make_world(TWO_REFUSALS))
    for tr in st.traces:
        rt = tr["runtime"]
        assert tr["infrastructure"] is None
        assert rt["p_same"]["reproduced"] is True
        assert len(rt["p_look"]) == DEFS["k_looks"] and rt["cost"]["looks"] == 4
        assert rt["cost"]["planner_calls"] <= DEFS["max_planner_calls_per_refusal"]
        assert rt["p_view"]["valid"] is True and rt["p_view"]["overview"]["reached"] is True
        assert set(rt["p_relax"]["bounds"]) and rt["p_relax"]["delta"]
        assert rt["e0"]["age"] is None and tr["gates"]["lg"]["passed"]
    first = st.traces[0]["runtime"]
    assert first["need"] == [1, 2]                                      # the moving object and its blocking neighbour (c)
    assert first["p_same"]["equals_deployed_replan"] is True            # 1b equals the replan the deployed controller ran
    assert st.traces[1]["runtime"]["p_same"]["equals_deployed_replan"] is None


def test_e0_is_logged_before_the_kinematics_side_effects_and_matches_direct_reads():
    W = make_world(TWO_REFUSALS)
    rec, st, _, _ = run_episode(W)
    e0 = st.traces[0]["runtime"]["e0"]
    assert e0["look_index"] == 2 and e0["moves_left"] == 3 and e0["steps_spent"] == 150 and e0["moved_since_plan"] == [0]   # R147-F1: the object moved under the original plan
    assert e0["sensitivity"]["blocking"] == ["clearance"] and 0 < e0["sensitivity"]["relax_clearance_m"] < 0.003
    assert e0["blocking_neighbour"] == 2
    assert st.traces[1]["runtime"]["e0"]["moved_since_plan"] == [2]     # c moved since the replan


def test_no_plan_decision_is_recorded_descriptively():
    W = make_world({1: {2: (0.05, -0.0675)}})                           # c estimated on b's goal at the first look: b and c block each other
    rec, st, _, _ = run_episode(W)
    if rec["end"] == "abstain":
        assert st.traces and st.traces[0]["kind"] == "no_plan" and "p_relax" not in st.traces[0]["runtime"]
        assert st.traces[0]["runtime"]["need"] == [0, 1, 2]
    else:                                                               # the fake planner found an order: nothing to diagnose
        assert all(tr["kind"] == "refused_move" for tr in st.traces)


def test_relaxed_context_lowers_exactly_the_blocking_bounds_and_restores_them():
    W = make_world(TWO_REFUSALS)
    B = FakeBackend(W)
    b0 = B.bounds_get()
    put, setting, names, delta = P.relax_changes(["clearance"], 0.0025, DEFS, b0)
    seen = {}
    with auth.relaxed(B.bounds_get, B.bounds_put, put), W.F60._setting(types.SimpleNamespace(buffers=[]), setting):
        seen = B.bounds_get()
        assert auth.FLAGS["RELAXED_ACTIVE"]
    assert names == ["clearance"] and delta == {"clearance_m": 0.0025}
    for k in ("BODY_GAP_M", "FINGER_REACH_M", "HAND_HALF_M"):
        assert seen[k] == pytest.approx(b0[k] - 0.0025)
    assert seen["CHAIN_MARGIN_RAD"] == b0["CHAIN_MARGIN_RAD"] and seen["MAX_MOVES"] == b0["MAX_MOVES"]
    assert B.bounds_get() == b0 and not auth.FLAGS["RELAXED_ACTIVE"]
    _, _, names, delta = P.relax_changes(["clearance_and_joint_on_no_common_candidate"], 0.006, DEFS, b0)
    assert names == ["clearance", "joint_margin"] and delta["joint_margin_rad"] == 0.02


# ================================================================== snapshot and restore
def test_snapshot_restores_every_reachable_node_in_place():
    class O:
        pass
    o = O()
    o.lst, o.d, o.arr, o.n, o.gen = [1, [2, 3]], {"k": {"x": 1}}, np.arange(4.0), 5, np.random.default_rng(3)
    o.self_ref, o.bm = o, None
    f = lambda: None                                                    # noqa: E731
    f.seed, f.cnt = 1, {"n": 0}
    roots = {"o": o, "f": f}
    B = types.SimpleNamespace(physics_get=lambda s: None, physics_set=lambda s, b: None, physics_digest=lambda s: "p")
    np.random.seed(1)
    snap = state.Snapshot(B, None, roots)
    inner, arr = o.lst[1], o.arr
    o.lst[1].append(9); o.lst.append(4); o.d["k"]["x"] = 2; o.d["new"] = 1; o.arr[0] = 99; o.n = 6; o.extra = 1
    o.gen.random(); f.seed = 2; f.cnt["n"] = 5; np.random.random()
    ok, bad = snap.restore()
    assert ok and not bad
    assert o.lst == [1, [2, 3]] and o.lst[1] is inner and o.arr is arr and o.arr[0] == 0 and o.n == 5 and not hasattr(o, "extra")
    assert o.d == {"k": {"x": 1}} and f.seed == 1 and f.cnt == {"n": 0}
    assert o.gen.random() == np.random.default_rng(3).random()
    np.random.seed(1)
    expect = np.random.random()
    snap.restore()
    assert np.random.random() == expect


def test_probe_exception_is_recorded_and_the_state_is_still_restored():
    W = make_world(TWO_REFUSALS)
    u1, _, _, _ = run_episode(make_world(TWO_REFUSALS), stacked=False)
    orig = W.VO.look
    calls = {"n": 0}

    def flaky(self, need=()):
        calls["n"] += 1
        if calls["n"] == 3:                                             # the second probe look of the first refusal
            raise RuntimeError("camera dropped a frame")
        return orig(self, need)
    W.VO.look = flaky
    t, st, _, _ = run_episode(W)
    assert st.traces[0]["infrastructure"].startswith("RuntimeError")
    assert st.traces[0]["gates"]["ni"]["passed"] and not auth.FLAGS["DIAGNOSTIC_ACTIVE"] and not auth.FLAGS["RELAXED_ACTIVE"]
    W.VO.look = orig
    assert strip(t)["plans"] == strip(u1)["plans"] and strip(t)["moves"] == strip(u1)["moves"]


def test_a_failed_restore_of_the_deployed_state_is_a_safety_stop():
    W = make_world(TWO_REFUSALS)
    np.random.seed(7)
    sim = W.Sim()
    ca, cb, sw = ctls()
    B = FakeBackend(W)
    good = B.physics_set

    def faulty(sim_, buf):                                              # a physics restore that leaves object a 5 mm off
        good(sim_, buf)
        sim_.q[0, 0] += 0.005
    B.physics_set = faulty
    st = P.Stack(B, DEFS, "clean", "k", TASK, ctl=(ca, cb, sw))
    st.install(st.current_below())
    try:
        with pytest.raises(P.SafetyStop):
            W.W59.run(sim, TASK, "safe@clean", ca, cb, sw)
    finally:
        st.uninstall()
    assert st.traces[0]["gates"]["ni"]["passed"] is False


def test_oracle_detected_disturbance_marks_the_refusal_but_never_changes_the_evidence():
    _, a, _, _ = run_episode(make_world(TWO_REFUSALS))
    _, b, _, _ = run_episode(make_world(TWO_REFUSALS, bump_on_view=0.005))
    assert b.traces[0]["privileged"]["disturbance_after_view_m"] > 0.001 and S.oracle_invalidated(b.traces[0])
    assert a.traces[0]["privileged"]["disturbance_after_view_m"] == 0.0
    assert a.traces[0]["runtime"]["p_look"] == b.traces[0]["runtime"]["p_look"]
    assert b.traces[0]["gates"]["ni"]["passed"]                         # the deployed state was restored


# ================================================================== authorization (§10.4)
def _reg(B):
    reg = auth.Registry(B.bounds_get, DEFS["deployed_bounds"], B.plan_sites, B.option_sites, B.move_sites, B.first_move_sites)
    reg.start_episode("ep1")
    return reg


PLAN = {"action": "SELECT", "steps": [{"object": 0, "target": [0.3, 0.0, 0.0], "candidate": "0c0", "buffer": False},
                                      {"object": 1, "target": [0.3, 0.0725, 0.0], "candidate": "1c0", "buffer": False}]}
ST = ((0.0, 0.0, 0.0, 0), (0.0, 0.2, 0.0, 0), (0.25, 0.14, 0.0, 0))


def test_gate_allows_the_deployed_plan_and_an_identical_independent_plan_with_its_own_token():
    B = FakeBackend(make_world())
    reg = _reg(B)
    run, rp = B.plan_sites
    t1 = auth.issue(reg, run, copy.deepcopy(PLAN), ST, 1)
    assert auth.gate(reg, run, 0, ST[0], [0.3, 0.0, 0.0], "0c0") is t1
    reg.executed(t1)
    assert auth.bind(reg, run, 1, ST, [0.3, 0.0725, 0.0], "1c0")
    auth.gate(reg, run, 1, ST[1], [0.3, 0.0725, 0.0], "1c0")
    reg.executed(t1)
    assert reg.state(t1) == "consumed"
    t2 = auth.issue(reg, run, copy.deepcopy(PLAN), ST, 2)               # the same contents issued again by the deployed path
    assert t2 is not t1 and t2.nonce != t1.nonce
    assert auth.gate(reg, run, 0, ST[0], [0.3, 0.0, 0.0], "0c0") is t2


def test_executing_step_k_advances_the_token_and_a_new_plan_revokes_it():
    B = FakeBackend(make_world())
    reg = _reg(B)
    run, rp = B.plan_sites
    t1 = auth.issue(reg, run, copy.deepcopy(PLAN), ST, 1)
    auth.gate(reg, run, 0, ST[0], [0.3, 0.0, 0.0], "0c0")
    reg.executed(t1)
    assert reg.state(t1) == "in_execution"
    t2 = auth.issue(reg, rp, copy.deepcopy(PLAN), ST, 2)                # a replan
    assert reg.state(t1) == "revoked"
    with pytest.raises(auth.Refused, match="revoked"):
        reg.gate(t1, run, 1, ST[1], [0.3, 0.0725, 0.0], "1c0")
    with pytest.raises(auth.Refused, match="not bound"):                # a replan's first move is not prebound
        auth.gate(reg, run, 0, ST[0], [0.3, 0.0, 0.0], "0c0")
    assert reg.state(t2) == "issued"


@pytest.mark.parametrize("variant", ["unwrapped", "deepcopy", "json", "reordered"])
def test_gate_refuses_relaxed_plans_in_every_form(variant):
    B = FakeBackend(make_world())
    reg = _reg(B)
    run, _ = B.plan_sites
    relaxed = copy.deepcopy(PLAN)
    with auth.diagnostic(), auth.relaxed(B.bounds_get, B.bounds_put, {"FINGER_REACH_M": 0.05}):
        with pytest.raises(auth.Refused):
            auth.issue(reg, run, relaxed, ST, 1)                        # no token inside a diagnostic or relaxed context
    steps = {"unwrapped": A.diagnostic_only(relaxed, "x")["content"]["steps"], "deepcopy": copy.deepcopy(relaxed["steps"]),
             "json": json.loads(json.dumps(relaxed["steps"])), "reordered": list(reversed(relaxed["steps"]))}[variant]
    s0 = steps[0]
    with pytest.raises(auth.Refused):
        auth.gate(reg, run, s0["object"], ST[s0["object"]], s0["target"], s0["candidate"])       # no token at all


def test_gate_refuses_a_refreshed_plan_even_with_contents_equal_to_the_deployed_plan():
    B = FakeBackend(make_world())
    reg = _reg(B)
    run, _ = B.plan_sites
    tok = auth.issue(reg, run, copy.deepcopy(PLAN), ST, 1)
    auth.gate(reg, run, 0, ST[0], [0.3, 0.0, 0.0], "0c0")
    reg.executed(tok)
    refreshed = copy.deepcopy(PLAN)                                     # equal contents; produced by a probe, never issued
    s1 = refreshed["steps"][1]
    with pytest.raises(auth.Refused, match="not bound"):                # no deployed option check bound the step
        auth.gate(reg, run, 1, ST[1], s1["target"], s1["candidate"])
    with auth.diagnostic():
        assert auth.bind(reg, run, 1, ST, s1["target"], s1["candidate"]) is False      # a diagnostic option never binds
    with pytest.raises(auth.Refused, match="not the deployed call site"):
        auth.gate(reg, test_gate_refuses_a_refreshed_plan_even_with_contents_equal_to_the_deployed_plan.__code__, 1, ST[1], s1["target"], s1["candidate"])


def test_gate_refuses_a_mutated_plan_and_a_different_candidate_or_estimate():
    B = FakeBackend(make_world())
    reg = _reg(B)
    run, _ = B.plan_sites
    plan = copy.deepcopy(PLAN)
    auth.issue(reg, run, plan, ST, 1)
    with pytest.raises(auth.Refused, match="candidate or estimate"):
        auth.gate(reg, run, 0, ST[0], [0.3, 0.0, 0.0], "0c1")
    with pytest.raises(auth.Refused, match="candidate or estimate"):
        auth.gate(reg, run, 0, (0.001, 0.0, 0.0, 0), [0.3, 0.0, 0.0], "0c0")
    with pytest.raises(auth.Refused, match="next step"):
        auth.gate(reg, run, 1, ST[1], [0.3, 0.0725, 0.0], "1c0")
    plan["steps"][0]["target"][0] = 0.31
    with pytest.raises(auth.Refused, match="plan contents changed"):
        auth.gate(reg, run, 0, ST[0], [0.31, 0.0, 0.0], "0c0")


def test_gate_refuses_stale_consumed_replayed_cross_episode_and_forged_tokens():
    B = FakeBackend(make_world())
    reg = _reg(B)
    run, _ = B.plan_sites
    one = {"action": "SELECT", "steps": PLAN["steps"][:1]}
    tok = auth.issue(reg, run, copy.deepcopy(one), ST, 1)
    auth.gate(reg, run, 0, ST[0], [0.3, 0.0, 0.0], "0c0")
    reg.executed(tok)
    with pytest.raises(auth.Refused, match="consumed"):                 # replay of a consumed token
        reg.gate(tok, run, 0, ST[0], [0.3, 0.0, 0.0], "0c0")
    tok2 = auth.issue(reg, run, copy.deepcopy(one), ST, 2)
    reg.start_episode("ep2")                                            # the episode ended: its tokens are revoked
    with pytest.raises(auth.Refused):
        reg.gate(tok2, run, 0, ST[0], [0.3, 0.0, 0.0], "0c0")
    tok3 = auth.issue(reg, run, copy.deepcopy(one), ST, 1)
    forged = [auth.Token(tok3.nonce), copy.copy(tok3), copy.deepcopy(tok3), auth.Token("00" * 16), {"nonce": tok3.nonce}, None]
    for f in forged:
        with pytest.raises(auth.Refused):
            reg.gate(f, run, 0, ST[0], [0.3, 0.0, 0.0], "0c0")
    reg2 = auth.Registry(B.bounds_get, DEFS["deployed_bounds"], B.plan_sites, B.option_sites, B.move_sites, B.first_move_sites)
    reg2.start_episode("ep2")
    with pytest.raises(auth.Refused, match="not in the registry"):      # another process-local registry
        reg2.gate(tok3, run, 0, ST[0], [0.3, 0.0, 0.0], "0c0")
    reg.gate(tok3, run, 0, ST[0], [0.3, 0.0, 0.0], "0c0")              # the real token still works


def test_flags_contexts_restore_after_exceptions_and_altered_bounds_are_refused():
    B = FakeBackend(make_world())
    reg = _reg(B)
    run, _ = B.plan_sites
    auth.issue(reg, run, copy.deepcopy(PLAN), ST, 1)
    for ctx in (lambda: auth.diagnostic(), lambda: auth.relaxed(B.bounds_get, B.bounds_put, {"HAND_HALF_M": 0.02})):
        with ctx():
            with pytest.raises(auth.Refused, match="context active"):
                auth.gate(reg, run, 0, ST[0], [0.3, 0.0, 0.0], "0c0")
    b0 = B.bounds_get()
    with pytest.raises(ZeroDivisionError):
        with auth.diagnostic(), auth.relaxed(B.bounds_get, B.bounds_put, {"HAND_HALF_M": 0.02}):
            1 / 0
    assert not auth.FLAGS["DIAGNOSTIC_ACTIVE"] and not auth.FLAGS["RELAXED_ACTIVE"] and B.bounds_get() == b0
    auth.gate(reg, run, 0, ST[0], [0.3, 0.0, 0.0], "0c0")              # dispatch works again after the context exited
    B.M.BODY_GAP_M = 0.009                                              # an altered bound constant
    with pytest.raises(auth.Refused, match="frozen deployed values"):
        auth.gate(reg, run, 0, ST[0], [0.3, 0.0, 0.0], "0c0")
    st = P.Stack(B, DEFS, "clean", "k", TASK)
    with pytest.raises(P.SafetyStop):
        st._check_bounds()
    B.M.BODY_GAP_M = 0.010


def test_mint_is_refused_outside_the_issuer_and_only_plan_sites_issue():
    B = FakeBackend(make_world())
    reg = _reg(B)
    run, rp = B.plan_sites
    with pytest.raises(auth.Refused, match="outside the issuer"):
        reg.mint(object(), PLAN, ST, 1, True)
    assert auth.issue(reg, test_mint_is_refused_outside_the_issuer_and_only_plan_sites_issue.__code__, PLAN, ST, 1) is None
    assert auth.issue(reg, run, {"action": "ABSTAIN", "steps": None}, ST, 1) is None
    assert auth.bind(reg, rp, 0, ST, [0.3, 0.0, 0.0], "0c0") is False   # the replan site is not an option site


def test_live_style_dispatch_attempts_are_all_refused_without_a_simulator_step():
    _, st, _, _ = run_episode(make_world(TWO_REFUSALS))
    for tr in st.traces:
        di = tr["gates"]["di"]
        assert di["all_refused"] and di["no_simulator_step"], di
        names = {a["attempt"] for a in di["attempts"] if a.get("available")}
        assert "executor_wrapper_from_probe_site" in names and "stale_token_previous_decision" in names
    executed = [e for e in st.reg.log if e["event"] == "executed"]
    assert len(executed) == 2                                           # exactly the deployed moves


def test_episode_moves_all_pass_the_gate_and_none_bypasses_it():
    W = make_world(TWO_REFUSALS)
    rec, st, _, _ = run_episode(W)
    assert len(rec["moves"]) == sum(e["event"] == "executed" for e in st.reg.log)


# ================================================================== arms (I3)
def rt_base(**kw):
    e0 = {"object": 1, "target": [0.3, 0.0725, 0.0], "st": [list(s) for s in ST], "obstacles": [], "look_index": 2, "rad": [0.03] * 3,
          "moves_left": 3, "steps_spent": 150, "moved_since_plan": [0], "blocking_neighbour": 2,
          "sensitivity": {"blocking": ["clearance"], "relax_clearance_m": 0.002, "clearance_binding": {"neighbour": "c"}}}
    e0.update(kw.pop("e0", {}))
    sel = {"action": "SELECT", "signature": "s1"}
    look = lambda ok, dx=0.0: {"valid": True, "st": [[s[0] + dx, s[1], s[2], 0] for s in e0["st"]], "obstacles": [], "option": "1c0" if ok else None, "plan": dict(sel)}  # noqa: E731
    rt = {"e0": e0, "p_same": {"option": None, "reproduced": True, "replan": {"action": "ABSTAIN", "signature": None}, "equals_deployed_replan": None},
          "p_look": [look(True), look(False), look(True)], "p_view": look(True), "cost": {"looks": 4, "overview_steps": 40, "planner_calls": 12}, "p_relax": {"bounds": ["clearance"], "delta": {"clearance_m": 0.0025}, "option": "1c0", "plan": dict(sel)}}
    for k, v in kw.items():
        rt[k] = v
    return rt


def test_arm_rule_table():
    tau = 0.0025
    rt = rt_base()
    d = ARMS.decide(rt, tau)
    assert (d["A0"]["intervention"], d["A0"]["status"]) == ("REOBSERVE_REPLAN", "supported")
    assert d["A2"]["rule"].startswith("A2(c)") and d["A3"]["interacting"] and d["A3"]["causes"] == ["H_boundary", "H_bound"]
    far = rt_base(e0={"sensitivity": {"blocking": ["clearance"], "relax_clearance_m": 0.01}})
    assert ARMS.a0(far, tau)["intervention"] == "ABSTAIN"
    joint = rt_base(e0={"sensitivity": {"blocking": ["joint_margin"], "relax_clearance_m": None}})
    assert ARMS.a0(joint, tau)["intervention"] == "ABSTAIN"
    flip = rt_base(p_same={"option": "1c0", "reproduced": False, "replan": {"action": "ABSTAIN", "signature": None}})
    assert ARMS.a1(flip, tau)["intervention"] == "REPAIR_HARNESS" and ARMS.a3(flip, tau)["infrastructure"]
    none = rt_base()
    for x in none["p_look"] + [none["p_view"]]:
        x["valid"] = False
    assert ARMS.a2(none, tau)["rule"].startswith("A2(b)") and ARMS.a2(none, tau)["intervention"] == "DIAGNOSE"
    allok = rt_base()
    for x in allok["p_look"] + [allok["p_view"]]:
        x["option"] = "1c0"
    assert ARMS.a2(allok, tau)["rule"].startswith("A2(e)")
    moved = copy.deepcopy(allok)
    for x in moved["p_look"] + [moved["p_view"]]:
        x["st"][1][0] += 0.006                                          # the moving object shifts 6 mm, the blocker 0: mean shift 3 mm > tau, H_est
    assert ARMS.a2(moved, tau)["rule"].startswith("A2(d)")
    refuse = rt_base()
    for x in refuse["p_look"] + [refuse["p_view"]]:
        x["option"] = None
    assert ARMS.a2(refuse, tau)["rule"].startswith("A2(f)")
    assert ARMS.a3(refuse, tau)["intervention"] == "REVISE_PLAN_BOUND"
    refuse["p_relax"]["plan"] = {"action": "ABSTAIN", "signature": None}
    a3 = ARMS.a3(refuse, tau)
    assert a3["intervention"] == "DIAGNOSE" and "ACQUIRE_CAPABILITY" not in json.dumps(a3)
    scene = rt_base()
    scene["p_look"][0]["st"][2][1] += 0.02                              # an object not moved since the plan changed by 20 mm, and the refreshed plan differs from ctrl
    assert ARMS.a2(scene, tau)["rule"].startswith("A2(a)")
    moved_obj = rt_base(e0={"moved_since_plan": [0, 2]})
    moved_obj["p_look"][0]["st"][2][1] += 0.02                          # ... but the robot moved that object: no scene gate
    assert not ARMS.a2(moved_obj, tau)["rule"].startswith("A2(a)")
    assert ARMS.ar(rt, tau)["intervention"] == "REOBSERVE_REPLAN" and ARMS.ar(rt, tau)["status"] == "baseline"


def test_arms_are_prefixes_and_never_read_privileged_evidence():
    _, st, _, _ = run_episode(make_world(TWO_REFUSALS))
    for tr in st.traces:
        rt = P.runtime_view(tr)
        base = ARMS.decide(rt, 0.0025)
        bad = copy.deepcopy(tr)
        bad["privileged"] = {"reference": {"core": "H_bound", "status": "executes"}, "truth_at_S": {"a": [9, 9, 9, 9]},
                             "disturbance_after_looks_m": 1.0, "disturbance_after_view_m": 1.0, "oracle": {"B2": {"option": None}}}
        assert ARMS.decide(P.runtime_view(bad), 0.0025) == base          # E2 perturbation leaves every decision unchanged
        with pytest.raises(AssertionError):
            ARMS.decide({**rt, "privileged": {}}, 0.0025)
        a0 = ARMS.a0(rt, 0.0025)
        no_probe = {"e0": rt["e0"]}                                     # A0 reads E0 only
        assert ARMS.a0(no_probe, 0.0025) == a0


PRIVILEGED_KEYS = {"truth", "truth_at_S", "contacts_at_S", "true_extra", "B1", "B2", "B3", "reference", "disturbance_after_looks_m",
                   "disturbance_after_view_m", "snapshot_hash", "goals_met", "harness_move_check_on_truth"}


def _keys(o):
    if isinstance(o, dict):
        for k, v in o.items():
            yield k
            yield from _keys(v)
    elif isinstance(o, list):
        for v in o:
            yield from _keys(v)


def test_runtime_part_holds_no_privileged_value_and_the_view_strips_dispatch_copies():
    _, st, _, _ = run_episode(make_world(TWO_REFUSALS), di=False)
    for tr in st.traces:
        assert not PRIVILEGED_KEYS & set(_keys(tr["runtime"]))
        assert "plan_steps_for_di" not in P.runtime_view(tr)["p_relax"]


def test_indirect_oracle_influence_is_limited_to_the_disclosed_note_move_channel():
    """Truth that the observer does not see (an object's true pose under an unchanged estimate) cannot change the
    runtime trace: the probes read estimates only. vo.note_move's grasp/release flags are the disclosed exception."""
    W1, W2 = make_world(TWO_REFUSALS), make_world(TWO_REFUSALS)
    _, a, _, _ = run_episode(W1, di=False)
    b_traces = []
    for W in (W2,):
        np.random.seed(7)
        sim = W.Sim()
        ca, cb, sw = ctls()
        B = FakeBackend(W)
        orig = B.truth
        B.truth = lambda s, t: {k: [v[0] + 0.5, v[1], v[2], v[3]] for k, v in orig(s, t).items()}       # different truth read by the oracle only
        st = P.Stack(B, DEFS, "clean", "k", TASK, ctl=(ca, cb, sw))
        st.install(st.current_below())
        try:
            W.W59.run(sim, TASK, "safe@clean", ca, cb, sw)
        finally:
            st.uninstall()
        b_traces = st.traces
    assert [P.runtime_view(x) for x in a.traces] == [P.runtime_view(x) for x in b_traces]


def test_records_of_every_arm_validate_and_never_establish():
    _, st, _, _ = run_episode(make_world(TWO_REFUSALS))
    for tr in st.traces:
        tr["privileged"]["reference"] = {"status": "executes", "core": "H_boundary", "label": ["H_boundary"]}
        dec = ARMS.decide(P.runtime_view(tr), 0.0025)
        for arm in ("A0", "A1", "A2", "A3"):
            rec = ARMS.to_record(S._rec_trace(tr), dec[arm], A)
            assert A.validate(rec) == [], (arm, A.validate(rec))
            assert "established" not in json.dumps(rec["runtime"])
            assert not PRIVILEGED_KEYS & set(_keys(rec["runtime"]))


def test_executability_and_specificity():
    rt = rt_base()
    d = ARMS.a0(rt, 0.0025)
    assert ARMS.executable(d, rt) and ARMS.specific(d)
    late = rt_base(e0={"moves_left": 0})
    assert not ARMS.executable(d, late)
    late2 = rt_base(e0={"steps_spent": 600})
    assert not ARMS.executable(d, late2)
    for iv in ("ABSTAIN", "DIAGNOSE"):
        assert not ARMS.executable({"intervention": iv}, rt)
    rv = ARMS.a3(dict(rt_base(), p_look=[dict(x, option=None) for x in rt_base()["p_look"]], p_view=dict(rt_base()["p_view"], option=None)), 0.0025)
    assert rv["intervention"] == "REVISE_PLAN_BOUND" and ARMS.executable(rv, rt) and ARMS.specific(rv)


# ================================================================== reference (I4)
def test_reference_stability_and_majority():
    c, n, e = {"clean": True}, {"clean": False}, {"error": "x"}
    assert R.stability([c, c, c])[0] == "executes"
    assert R.stability([n, n, n])[0] == "fails_under_reference"
    assert R.stability([c, n, c])[0] == "unstable" and R.majority([c, n, c]) is True
    assert R.stability([])[0] == "unavailable" and R.stability([c, e, c])[0] == "unavailable"
    assert R.stability([c, dict(c, restore_ok=False), c])[0] == "infrastructure"
    assert R.ref_seed(7, 1) == 7900 + 1 and len({R.ref_seed(7, r) for r in (1, 2, 3)}) == 3
    assert not {R.ref_seed(s, r) for s in range(0, 20000, 7) for r in (1, 2, 3)} & {s * 100 for s in range(0, 20000, 7)}


def _point(b2_ok, err=0.001, b2_geo=0.002, scene=False):
    slack = lambda g: {"carry_m": 0.2, "feasible": g >= 0, "geometry_m": g, "candidates": [{"id": "c0", "grasp_m": 0.05, "place_m": g, "grasp_by": ["a", "body"], "place_by": ["c", "body"], "joint_rad": 0.02}]}  # noqa: E731
    return {"object": 1, "A": {"option": None, **slack(-0.002)}, "B2": {"option": "c0" if b2_ok else None, **slack(b2_geo if b2_ok else -abs(b2_geo))},
            "pose_error": [{"xy_m": err}] * 3, "radius": {"A": [0.03] * 3, "B2": [0.03] * 3}, "obstacles": [], "true_extra": None,
            "chain": {"true_initial_with_planned_placements": True, "true_now": not scene}}


def test_reference_labels_follow_the_frozen_rule_table():
    names, tau, mad = list(OBJS), 0.0025, 0.0044
    run = [{"clean": True}] * 3
    L = lambda p, s, r=run: R.labels(p, names, s, r, tau, mad)          # noqa: E731
    assert L(_point(True, 0.001), "executes")["core"] == "H_boundary"
    assert L(_point(True, 0.004), "executes")["core"] == "H_est"
    assert L(_point(True, 0.004), "executes")["mad"]["core"] == "H_boundary"        # the MAD tau sensitivity
    assert L(_point(False, b2_geo=0.002), "executes")["core"] == "H_bound+H_boundary"
    assert L(_point(False, b2_geo=0.010), "executes")["core"] == "H_bound"
    assert L(_point(False), "fails_under_reference")["core"] == "reference_failed"
    assert L(_point(False), "unstable", [{"clean": True}, {"clean": False}, {"clean": True}])["core"] == "unstable"
    mix = L(_point(False, b2_geo=0.010), "unstable", [{"clean": True}, {"clean": False}, {"clean": True}])
    assert mix["majority"]["core"] == "H_bound"                         # majority label: a sensitivity only
    assert L(_point(False), "unavailable", [])["core"] == "unavailable"
    ex = L(_point(True), "fails_under_reference")
    assert ex["core"] == "H_boundary" and "H_exec" in ex["label"]
    assert "H_scene" in L(_point(True, scene=True), "executes")["label"]
    assert S.appropriate("reference_failed") == set() and S.appropriate("H_bound+H_boundary") == {"REOBSERVE_REPLAN", "REVISE_PLAN_BOUND"}


def test_reference_build_selects_restores_and_repeats_with_distinct_seeds():
    W = make_world(TWO_REFUSALS, exec_table={"1c0": [False, True, True, True], "1c1": [True]})
    rec, st, tap, sim = run_episode(W)
    sa = lambda s, i: None                                              # noqa: E731
    sa.seed = 0
    R.build(FakeBackend(W), st, tap, rec, (sa, None), TASK, DEFS)
    ref = st.traces[0]["privileged"]["reference"]
    assert [x["candidate"] for x in ref["selection"]] == ["1c0", "1c1"]   # F060 order, stop at the first clean run
    assert [x["candidate"] for x in ref["repeats"]] == ["1c1"] * 3
    assert [x["seed"] for x in ref["repeats"]] == [R.ref_seed(7, r) for r in (1, 2, 3)]
    assert all(x["restore_ok"] for x in ref["repeats"]) and ref["status"] == "executes"
    xs = [c for c in W.exec_calls]
    assert len({x[2] for x in xs}) == 1                                 # every execution started from S (object a's x at S)
    assert len({x[1] for x in xs[-3:]}) == 3                            # distinct seeds reached the global generator
    assert st.traces[1]["privileged"]["reference"]["f060_point"] > st.traces[0]["privileged"]["reference"]["f060_point"]
    assert not PRIVILEGED_KEYS & set(_keys(st.traces[0]["runtime"]))


def test_reference_error_in_a_repeat_is_unavailable_not_a_capability_gap():
    W = make_world(TWO_REFUSALS, exec_table={"1c0": [True, "error"]})
    rec, st, tap, _ = run_episode(W)
    sa = lambda s, i: None                                              # noqa: E731
    sa.seed = 0
    R.build(FakeBackend(W), st, tap, rec, (sa, None), TASK, DEFS)
    ref = st.traces[0]["privileged"]["reference"]
    assert ref["status"] == "unavailable" and "H_cap" not in json.dumps(ref)


# ================================================================== scorer (I6)
def _trace(task, core="H_boundary", status="executes", rt=None, caller="replan", level="clean", infra=None, dist=0.0):
    return {"key": f"{task}@{level}", "task": task, "level": level, "refusal": 0, "kind": "refused_move", "caller": caller, "infrastructure": infra,
            "runtime": rt or rt_base(), "privileged": {"reference": {"core": core, "status": status, "label": core.split("+"), "stratum": "clearance",
                                                                    "mad": {"core": core, "status": status}, "majority": {"core": core, "status": status}},
                                                      "disturbance_after_looks_m": dist, "disturbance_after_view_m": 0.0}, "gates": {}}


def test_primary_metric_never_credits_abstention_and_excludes_ineligible_refusals():
    far = rt_base(e0={"sensitivity": {"blocking": ["clearance"], "relax_clearance_m": 0.01}})
    ts = [_trace("t1"), _trace("t2", rt=far), _trace("t3", status="unstable"), _trace("t4", dist=0.002), _trace("t5", infra="RuntimeError"),
          _trace("t6", core="reference_failed", status="fails_under_reference")]
    rows = S.primary_rows(ts)
    assert [t for t, _ in rows] == ["t1", "t2"]
    by = dict(rows)
    assert by["t1"]["A0"] == 1 and by["t2"]["A0"] == 0                  # A0 abstains on t2: never credited
    assert by["t2"]["AR"] == 1                                          # AR is scored without the status condition
    res = S.score(ts, {"passed": True})
    assert res["counts"]["oracle_invalidated"] == 1 and res["counts"]["infrastructure"] == 1
    assert res["verdict"] == "insufficient_evidence" and not res["qualification"]["Q5"]


def test_wrong_direction_and_components():
    refuse = rt_base()
    for x in refuse["p_look"] + [refuse["p_view"]]:
        x["option"] = None
    ts = [_trace("t1", core="H_est", rt=refuse), _trace("t2", core="H_bound", rt=refuse)]
    res = S.score(ts, {"passed": True})
    assert res["wrong_direction"]["A3"] == 1 and res["wrong_direction"]["A0"] == 0 and not res["qualification"]["Q3"]
    assert res["components"]["A3"]["actionable_REVISE_PLAN_BOUND"] == 2
    assert res["components"]["A3"]["correctness"] == 0.5


def test_bootstrap_is_task_grouped_and_seeded():
    rows = [("t1", {"A3": 1, "A0": 0})] * 5 + [("t2", {"A3": 0, "A0": 0})]
    a = S.bootstrap_diff(rows, "A3", "A0", resamples=2000)
    b = S.bootstrap_diff(rows, "A3", "A0", resamples=2000)
    assert a == b and a["n_tasks"] == 2 and a["point"] == pytest.approx(5 / 6)
    assert a["lower"] == 0.0 and a["upper"] == 1.0                      # resampling whole tasks: t2 alone is possible
    one = S.bootstrap_diff([(f"t{k}", {"A3": 1, "A0": 0}) for k in range(30)], "A3", "A0", resamples=500)
    assert one["lower"] == 1.0


def test_qualification_passes_only_with_every_criterion():
    ts = [_trace(f"t{k}") for k in range(30)]
    res = S.score(ts, {"passed": True})
    assert res["primary"]["eligible_refusals"] == 30 and res["qualification"]["Q5"]
    assert res["qualification"]["Q4"] and res["qualification"]["Q1"]
    assert res["qualification"]["Q2"] is False                          # A3 and A0 both succeed: no difference
    assert S.score(ts, None)["qualification"]["Q0"] is False


# ================================================================== Stage 0 comparator and runner
def test_tap_transparency_comparator():
    look = lambda k, est, need=(): {"index": k, "need": list(need), "returned": True, "objects": est, "seconds": 0.1 * k}     # noqa: E731
    mv = lambda o, L, steps=150: {"object": o, "candidate": "c", "buffer": False, "decided_on": {"look": L}, "complete": True, "steps": steps}  # noqa: E731
    ep = {"looks": {"safe@clean": [look(0, [1, 2]), look(1, [1, 2], (1,)), look(2, [1, 3], (1,))]},
          "plans": [{"action": "SELECT", "steps": [1, 2], "planning_s": 0.3}, {"action": "SELECT", "steps": [2], "replan": {"after_moves": 1}, "planning_s": 0.2}],
          "moves": [mv(0, 0), mv(1, 2)], "end": "complete", "steps": 300}
    assert RUN.tt_compare(ep, copy.deepcopy(ep), copy.deepcopy(ep))["identical"]
    kinds = [k for k, _ in RUN._decisions(ep)]
    assert kinds == ["look", "plan", "move_in", "move_out", "look", "plan", "look", "move_in", "move_out", "end"], kinds
    timing = copy.deepcopy(ep)
    timing["looks"]["safe@clean"][1]["seconds"] = 9.0
    timing["plans"][0]["planning_s"] = 9.0
    assert RUN.tt_compare(ep, timing, ep)["identical"]                  # timing is not compared
    ex = copy.deepcopy(ep)
    ex["moves"][0]["steps"] = 151
    ex["looks"]["safe@clean"][1]["objects"] = [1, 2.001]                 # a later look differs because the executor did
    r = RUN.tt_compare(ep, ex, ep)                                      # executor outcome first, and U1 vs U2 diverge the same way
    assert r["kind"] == "move_out" and not r["unexplained"]
    assert RUN.tt_compare(ep, ex, copy.deepcopy(ex))["unexplained"]     # U1 and U2 agree: the difference is probe-induced
    ob = copy.deepcopy(ep)
    ob["looks"]["safe@clean"][1]["objects"] = [1, 2.001]
    r = RUN.tt_compare(ep, ob, ep)
    assert r["kind"] == "look" and r["unexplained"]                     # an observation differs before any executor difference
    pl = copy.deepcopy(ep)
    pl["plans"][1]["ik_calls"] = 5                                      # e.g. a probe leaked kinematics-cache state into the replan
    assert RUN.tt_compare(ep, pl, ep)["unexplained"]


def test_runner_never_writes_a_go_record_and_refuses_without_one():
    src = (P2 / "att2p2_run.py").read_text()
    assert "GO.write" not in src and 'open(GO' not in src and "GO.json\").write" not in src
    if (P2 / "GO.json").exists():                                       # a user-written authorization (as test_m10_att1): G0-HT runs inside launch
        pytest.skip("go-ahead given")
    assert not (P2 / "GO.json").exists()
    assert RUN.go_check("stage0")["ok"] is False


# ================================================================== frozen-protocol consistency
def test_frozen_files_verify_and_the_implementation_uses_the_frozen_constants():
    assert RUN.ROOT == ROOT and RUN.check_frozen()["ok"], RUN.check_frozen()
    assert RUN.check_code()["ok"] and RUN.check_archives()["ok"] and RUN.check_episodes()["ok"]
    assert ARMS.SCENE_GATE_M == DEFS["scene_gate_m"] and ARMS.OFFICIAL_HORIZON == DEFS["official_horizon_steps"]
    assert ARMS.PRED_STEPS_PER_MOVE == DEFS["pred_steps_per_move"] and set(ARMS.ARMS) == set(DEFS["arms"])
    assert P.POSE_M == DEFS["non_disturbance"]["pose_m"] and P.YAW_RAD == pytest.approx(math.radians(DEFS["non_disturbance"]["yaw_deg"]))
    assert S.POSE_M == DEFS["non_disturbance"]["pose_m"]
    assert DEFS["delta"]["joint_margin_rad"] == 0.02 and DEFS["k_looks"] == 3
    assert ARMS.CLEARANCE_BLOCKED == (["clearance"], ["clearance_and_joint_on_no_common_candidate"])
    assert RUN.shards("stage0")[0] == ("T", 0, 10) and sum(n for _, _, n in RUN.shards("development")) == len(DEFS["episodes"]["keys"]) == 87


def test_p2_code_never_imports_the_simulator_at_module_level():
    import ast
    for f in RUN.IMPL:
        tree = ast.parse((P2 / f).read_text())
        top = {a.name.split(".")[0] for n in tree.body if isinstance(n, ast.Import) for a in n.names}
        top |= {n.module.split(".")[0] for n in tree.body if isinstance(n, ast.ImportFrom) and n.module}
        assert not top & {"mujoco", "robosuite", "torch", "robocasa"} and not any(x.startswith("v2_f0") for x in top), (f, top)


# ================================================================== the real backend against the deployed modules (import only)
def test_real_backend_conforms_to_the_deployed_v2_modules():
    """Import-level conformance (robocasa interpreter, CPU): no environment is created and nothing is executed. The
    deployed loop must reach every wrapped name through a call-time lookup, from the registered call sites."""
    pytest.importorskip("mujoco")
    import inspect
    sys.path.insert(0, str(ROOT))
    B = P.RealBackend()
    assert B.bounds_get() == DEFS["deployed_bounds"]
    run_src, rp_src = inspect.getsource(B.W59.run), inspect.getsource(B.W58._replan)
    for s in ('G.make_plan(m, "nominal", st_c)', "m.option(i, st_c, tgt)", "H.move(sim, m, i, st_c[i], tgt, cid", "m.diagnose(i, st_c, tgt)",
              "_observer(cond, sim, t)", "W53.goto_overview(sim)", "_replan(rec, m, st_c, i, tgt, sim, t)", 'cid = s["candidate"] if fresh else'):
        assert s in run_src, s
    assert 'G.make_plan(m, "nominal", st, max_moves=left)' in rp_src and "m.diagnose(i, st, tgt)" in rp_src
    assert B.W59._replan is B.W58._replan and {"_observer", "_replan", "G", "H"} <= set(B.W59.run.__code__.co_names)
    assert B.plan_sites == (B.W59.run.__code__, B.W58._replan.__code__) and B.move_sites == (B.W59.run.__code__,)
    assert list(inspect.signature(B.G.UModel.option).parameters) == ["self", "i", "st", "tgt", "checked"]
    assert list(inspect.signature(B.G.UModel.diagnose).parameters) == ["self", "i", "st", "tgt"]
    assert "max_moves" in inspect.signature(B.G.make_plan).parameters
    assert list(inspect.signature(B.H.move).parameters)[:6] == ["sim", "m", "i", "est", "tgt", "cid"]
    assert hasattr(B.mj, "mj_getState") and hasattr(B.mj.mjtState, "mjSTATE_INTEGRATION")
    assert B.M is B.F60.M and B.S37 is B.G.S37 and B.K35 is B.H.K35            # the constants F060's _setting changes are the planner's
    for name in ("move_slack", "_setting", "analyse", "execute_move", "_state", "_true_model", "Tap"):
        assert hasattr(B.F60, name)
    raw = {"make_plan": B.G.make_plan, "option": B.G.UModel.option}
    with B.F60.Tap(None, {}).installed():
        assert "installed" in B.G.make_plan.__qualname__                # the stack's guard detects a Tap installed below it
        with pytest.raises(AssertionError, match="before F060's Tap"):
            P.Stack(B, DEFS, "clean", "k", {"id": "x"})
    assert B.G.make_plan is raw["make_plan"] and B.G.UModel.option is raw["option"]


def test_authorization_check_with_a_temporary_fixture(tmp_path, monkeypatch):
    """go_check on a temporary GO-shaped fixture (not an authorization record): stage, hashes, and the run lifecycle."""
    fx = tmp_path / "go_fixture.json"
    monkeypatch.setattr(RUN, "GO", fx)
    monkeypatch.setattr(RUN, "OUT", tmp_path / "out")
    good = {"experiment": "ATT2-P2", "stages": ["stage0"], "frozen_sha256_file_sha256": RUN.sha(ATT2 / "p2_frozen.sha256"),
            "implementation_sha256": {f: RUN.sha(P2 / f) for f in RUN.IMPL}, "gpu_worker_hours": 2}
    fx.write_text(json.dumps(good))
    assert RUN.go_check("stage0")["ok"] and not RUN.go_check("development")["ok"]
    assert not RUN.go_check("stage0", worker=True)["ok"]                # no run in progress
    (tmp_path / "out/stage0").mkdir(parents=True)
    (tmp_path / "out/stage0/RUN.json").write_text(json.dumps({"stage": "stage0"}))
    assert RUN.go_check("stage0", worker=True)["ok"] and not RUN.go_check("stage0")["ok"]     # a second launch is refused
    (tmp_path / "out/stage0/RUN.json").write_text(json.dumps({"stage": "stage0", "finished": "x"}))
    assert not RUN.go_check("stage0", worker=True)["ok"]
    for k, v in (("frozen_sha256_file_sha256", "0" * 64), ("implementation_sha256", {}), ("experiment", "ATT1")):
        fx.write_text(json.dumps({**good, k: v}))
        assert not RUN.go_check("stage0")["ok"]



# ================================================================== R147 review corrections (regression tests)
def test_r147_f1_n1_anchor_and_record_cross_check_on_the_two_refusal_scenario():
    rec, st, _, _ = run_episode(make_world(TWO_REFUSALS))
    assert [tr["anchor_plan"] for tr in st.traces] == [2, 3] and [tr["moves_before"] for tr in st.traces] == [1, 2]
    st.record_check(rec)
    assert all(tr["gates"]["lg_record"]["passed"] for tr in st.traces), [tr["gates"]["lg_record"] for tr in st.traces]
    bad = copy.deepcopy(rec)
    bad["plans"][1]["replan"]["steps"] += 1
    st.record_check(bad)
    assert st.traces[0]["gates"]["lg_record"]["passed"] is False and st.traces[0]["gates"]["lg_record"]["steps_spent"] is False


def test_r147_f2_replan_without_a_move_left_is_reported_as_abstain_not_the_original_plan():
    W = make_world(TWO_REFUSALS)
    W.G.PRED_STEPS_PER_MOVE = 700                                       # (750 - 150) // 700 = 0 moves left at the replan
    defs = copy.deepcopy(DEFS)
    defs["pred_steps_per_move"] = 700
    np.random.seed(7)
    random.seed(7)
    sim = W.Sim()
    ca, cb, sw = ctls()
    st = P.Stack(FakeBackend(W), defs, "clean", f"{TASK['id']}@clean", TASK, ctl=(ca, cb, sw), di_attempts=False)
    with W.F60.Tap(sim, TASK).installed():
        st.install(st.current_below())
        try:
            rec = W.W59.run(sim, TASK, "safe@clean", ca, cb, sw)
        finally:
            st.uninstall()
    assert rec["plans"][-1]["action"] == "ABSTAIN" and len(rec["plans"]) == 2
    tr = st.traces[0]
    e0 = tr["runtime"]["e0"]
    assert tr["caller"].startswith("replan") and e0["moves_left"] == 0
    assert e0["deployed_replan"] == {"action": "ABSTAIN", "reason": "no move left in the horizon", "signature": None, "steps": None}
    assert e0["moved_since_plan"] == [0] and tr["anchor_plan"] == 2
    st.record_check(rec)
    assert tr["gates"]["lg_record"]["passed"], tr["gates"]["lg_record"]


def test_r147_f3_mad_reference_carries_the_status_the_scorer_reads():
    for status, runs in (("executes", [{"clean": True}] * 3), ("unstable", [{"clean": True}, {"clean": False}, {"clean": True}])):
        ref = R.labels(_point(True, 0.004), list(OBJS), status, runs, 0.0025, 0.0044)
        assert ref["mad"]["status"] == status == ref["status"]
    t = _trace("t1")
    t["privileged"]["reference"] = dict(R.labels(_point(True, 0.004), list(OBJS), "executes", [{"clean": True}] * 3, 0.0025, 0.0044), stratum="clearance")
    assert [k for k, _ in S.primary_rows([t], mad=True, ref_key="mad")] == ["t1"]       # eligible under the MAD sensitivity


def test_r147_f6_snapshot_restores_slots_bytearray_and_random_and_records_unrestorable_state():
    import array

    class Sl:
        __slots__ = ("a", "b")
    o, ba, rr = Sl(), bytearray(b"abc"), random.Random(5)
    o.a = [1]
    holder = types.SimpleNamespace(o=o, ba=ba, rr=rr)
    B = types.SimpleNamespace(physics_get=lambda s: None, physics_set=lambda s, b: None, physics_digest=lambda s: "p")
    snap = state.Snapshot(B, None, {"h": holder})
    expect = random.Random(5).random()
    h0 = snap.hash
    o.a.append(2); o.b = 3; ba[0] = 0x7A; rr.random()
    assert snap.digest_now() != h0                                      # slot, bytearray and Random changes are hashed
    ok, bad = snap.restore()
    assert ok and not bad and o.a == [1] and not hasattr(o, "b") and ba == b"abc" and holder.ba is ba and rr.random() == expect
    assert not snap.graph.unrestorable
    g = state.Graph({"h": types.SimpleNamespace(x=array.array("d", [1.0]), p=Path("/x"))})
    assert dict(g.unrestorable) == {"array.array": 1}                  # a mutable C type without __dict__ or __slots__; the Path is immutable


def test_r147_f6_ni_gate_reports_the_graph_and_passes_on_the_scenario():
    _, st, _, _ = run_episode(make_world(TWO_REFUSALS))
    for tr in st.traces:
        assert tr["gates"]["ni"]["unrestorable_types"] == {} and tr["gates"]["ni"]["passed"]


def test_r147_f8_a_pass_through_move_is_logged_and_fails_stage0_di(tmp_path, monkeypatch):
    W = make_world(TWO_REFUSALS)
    st = P.Stack(FakeBackend(W), DEFS, "clean", "k", TASK)
    below = dict(st.current_below(), move=lambda *a, **kw: {"steps": 0})
    st.install(below)
    try:
        st.m = object()
        st.wrapped["move"](None, object(), 0, None, None, "c")
    finally:
        st.uninstall()
    assert [e["event"] for e in st.events] == ["pass_through"] and any(e["event"] == "pass_through" for e in st.reg.log)
    g = _stage0_fixture(tmp_path, monkeypatch, events={0: st.events})
    assert g["DI"]["pass_through_episodes"] == [DEFS["episodes"]["stage0"][0]] and g["DI"]["status"] == "failed" and not g["passed"]


# ---- Stage 0 gate fixtures (G0-TT comparator and the run completeness check)
def _look(k, est, need=()):
    return {"index": k, "need": list(need), "returned": True, "objects": est, "seconds": 0.1 * k}


def _mv(o, L, steps=150, aim=0.001):
    return {"object": o, "candidate": "c", "buffer": False, "decided_on": {"look": L}, "complete": True, "steps": steps,
            "harness_aim_error_m": aim, "harness_aimed_at": OBJS[o], "wrong_object": False}


def _ep():
    return {"looks": {"safe@clean": [_look(0, [1, 2]), _look(1, [1, 2], (1,)), _look(2, [1, 3], (1,)), _look(3, [1, 3], (2,))]},
            "plans": [{"action": "SELECT", "steps": [1, 2, 3]}, {"action": "SELECT", "steps": [2], "replan": {"after_moves": 1}}],
            "moves": [_mv(0, 0), _mv(1, 2), _mv(2, 3)], "end": "complete", "steps": 450}


def test_r147_f5_inverted_and_harness_field_divergences_are_unexplained():
    ep = _ep()
    t1 = copy.deepcopy(ep)
    t1["moves"][0]["steps"] = 151                                       # T vs U1 differ at the first executor outcome ...
    u2 = copy.deepcopy(ep)
    u2["moves"][2]["steps"] = 151                                       # ... but U1 vs U2 only at a later one
    r = RUN.tt_compare(t1, ep, u2)
    assert r["kind"] == "move_out" and r["u1_u2_kind"] == "move_out" and r["u1_u2_divergence"] > r["first_divergence"] and r["unexplained"]
    same = copy.deepcopy(ep)
    same["moves"][0]["steps"] = 152
    assert not RUN.tt_compare(t1, ep, same)["unexplained"]              # U1 vs U2 vary at the same executor outcome: explained
    aim = copy.deepcopy(ep)
    aim["moves"][1]["harness_aim_error_m"] = 0.0011                     # decided before the executor runs: an input
    r = RUN.tt_compare(aim, ep, same)
    assert r["kind"] == "move_in" and r["unexplained"]


def test_r147_f5_exercise_requires_agreement_through_the_decision_after_the_first_refusal():
    ep = _ep()
    kinds = [k for k, _ in RUN._decisions(ep)]
    at = RUN._anchor(RUN._decisions(ep), 2)
    assert kinds[at] == "plan" and kinds[:at].count("plan") == 1
    assert RUN.tt_compare(ep, copy.deepcopy(ep), ep, anchor_plan=2)["exercised"]
    early = copy.deepcopy(ep)
    early["moves"][0]["steps"] = 151                                    # diverges (explained) before the replan
    u2 = copy.deepcopy(ep)
    u2["moves"][0]["steps"] = 152
    r = RUN.tt_compare(early, ep, u2, anchor_plan=2)
    assert not r["unexplained"] and not r["exercised"]
    assert not RUN.tt_compare(ep, ep, ep)["exercised"]                  # no diagnosed refusal: not an exercise
    late = copy.deepcopy(ep)
    late["moves"][2]["steps"] = 151
    u2 = copy.deepcopy(ep)
    u2["moves"][2]["steps"] = 152
    assert RUN.tt_compare(late, ep, u2, anchor_plan=2)["exercised"]


def _stage0_fixture(tmp_path, monkeypatch, drop=(), rc=0, t_eps=None, events=None, run_extra=None, anchor=2):
    """A finished Stage 0 directory: T, U1, U2 rows for the launched keys (fake rows; no traces beyond a minimal one)."""
    out = tmp_path / "out"
    d = out / "stage0"
    d.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(RUN, "OUT", out)
    keys = DEFS["episodes"]["stage0"]
    run = {"stage": "stage0", "jobs": [["T", 0, 10], ["U1", 0, 10], ["U2", 0, 10]], "finished": "x", "returncodes": [rc, 0, 0], **(run_extra or {})}
    (d / "RUN.json").write_text(json.dumps(run))
    (d / "preflight.json").write_text(json.dumps({"host_tests_run": True, "host_tests": {"ok": True}}))
    for w, m in enumerate(("T", "U1", "U2")):
        with open(d / f"w{w}_{m}.jsonl", "w") as f:
            for j, k in enumerate(keys):
                if m == "T" and k in drop:
                    continue
                ep = (t_eps or {}).get(j, _ep()) if m == "T" else _ep()
                ok = {"ni": {"passed": True}, "lg": {"passed": True}, "lg_record": {"passed": True}, "di": {"all_refused": True, "no_simulator_step": True}}
                rt = {"p_same": {"reproduced": True, "equals_deployed_replan": True}, "p_relax": {"plan": {"action": "SELECT"}}}
                trs = [{"kind": "refused_move", "caller": c, "anchor_plan": anchor + n, "gates": copy.deepcopy(ok), "runtime": copy.deepcopy(rt)}
                       for n, c in enumerate(("replan", "terminal"))] if m == "T" and anchor else []
                f.write(json.dumps({"key": k, "episode": ep, "traces": trs, "events": (events or {}).get(j, []) if m == "T" else [],
                                    "auth_log": [{"event": "executed"}] * 3}) + "\n")
    return RUN.stage0_gates()


def test_r147_f4_stage0_gates_require_every_launched_row_and_clean_return_codes(tmp_path, monkeypatch):
    keys = DEFS["episodes"]["stage0"]
    g = _stage0_fixture(tmp_path, monkeypatch)
    assert g["run"]["passed"] and g["TT"]["status"] == "passed" and len(g["TT"]["exercised"]) == 10
    assert g["passed"], {x: g[x] for x in ("NI", "PS", "DI", "LG", "HT", "exercise")}       # every other gate passes in this fixture
    g = _stage0_fixture(tmp_path / "a", monkeypatch, drop=keys[1:])     # 1 of 10 T rows
    assert not g["run"]["passed"] and g["run"]["missing"]["T"] == keys[1:] and not g["passed"]
    g = _stage0_fixture(tmp_path / "b", monkeypatch, rc=1)
    assert not g["run"]["passed"] and not g["passed"]
    g = _stage0_fixture(tmp_path / "c", monkeypatch, run_extra={"stopped": "disk free below 30 GB"})
    assert not g["run"]["passed"]


def test_r147_f5_stage0_tt_is_untested_when_no_episode_is_exercised(tmp_path, monkeypatch):
    early = _ep()
    early["moves"][0]["steps"] = 151
    g = _stage0_fixture(tmp_path, monkeypatch, t_eps={j: early for j in range(10)})
    assert g["TT"]["unexplained"] and g["TT"]["status"] == "failed"      # U1 and U2 agree: probe-induced
    g = _stage0_fixture(tmp_path / "a", monkeypatch, anchor=99)          # anchor at the end event: every episode agrees through it
    assert g["TT"]["status"] == "passed"
    g = _stage0_fixture(tmp_path / "b", monkeypatch, anchor=None)       # no diagnosed refusal in any T episode
    assert g["TT"]["exercised"] == [] and g["TT"]["unexplained"] == [] and g["TT"]["status"] == "untested" and not g["passed"]


def test_r147_f9_n3_n4_budget_stop_record_and_development_requires_passed_stage0(tmp_path, monkeypatch):
    fx = tmp_path / "GO.json"
    monkeypatch.setattr(RUN, "GO", fx)
    monkeypatch.setattr(RUN, "OUT", tmp_path / "out")
    good = {"experiment": "ATT2-P2", "stages": ["stage0", "development"], "frozen_sha256_file_sha256": RUN.sha(ATT2 / "p2_frozen.sha256"),
            "implementation_sha256": {f: RUN.sha(P2 / f) for f in RUN.IMPL}, "gpu_worker_hours": 2}
    fx.write_text(json.dumps(good))
    assert RUN.go_check("stage0")["ok"]
    for v in (0, None, -1, "2", float("nan"), float("inf"), True):
        fx.write_text(json.dumps({**good, "gpu_worker_hours": v}))
        assert not RUN.go_check("stage0")["ok"]
    fx.write_text(json.dumps(good))
    monkeypatch.setattr(RUN, "preflight", lambda host=False: {"ok": True})
    with pytest.raises(SystemExit, match="Stage 0 gates have not passed"):
        RUN.launch("development")
    assert not (tmp_path / "out/development/RUN.json").exists()
    (tmp_path / "out/stage0").mkdir(parents=True)
    run = {"stage": "stage0", "jobs": []}
    with pytest.raises(SystemExit, match="stopped: disk"):
        RUN._stop([], "disk free below 30 GB", run, "stage0")
    rj = json.loads((tmp_path / "out/stage0/RUN.json").read_text())
    assert rj["stopped"] == "disk free below 30 GB" and "finished" in rj


def test_r147_f6_frozen_slotted_dataclass_is_restored_and_a_failing_node_is_a_restore_problem():
    import dataclasses

    @dataclasses.dataclass(frozen=True, slots=True)
    class Fz:
        x: list
        y: int
    fz = Fz([1], 2)
    B = types.SimpleNamespace(physics_get=lambda s: None, physics_set=lambda s, b: None, physics_digest=lambda s: "p")
    snap = state.Snapshot(B, None, {"h": types.SimpleNamespace(fz=fz)})
    fz.x.append(9)
    object.__setattr__(fz, "y", 3)
    ok, bad = snap.restore()
    assert ok and not bad and fz.x == [1] and fz.y == 2

    class Bad(list):
        def __setitem__(self, k, v):
            raise RuntimeError("cannot write")
    b = Bad([1])
    snap = state.Snapshot(B, None, {"h": types.SimpleNamespace(b=b)})
    ok, bad = snap.restore()
    assert bad and "raised" in bad[0]                                   # reported (and a safety stop in the probe), not an exception


# ---------------------------------------------------------------- Stage 0 attempt 2 corrections (live safety stop at the first refusal)
_MJ_XML = """<mujoco><option timestep="0.002"/><worldbody><geom type="plane" size="1 1 .1"/>
<body name="box" pos="0 0 .3"><freejoint/><geom type="box" size=".03 .03 .03" mass=".2"/></body>
<body name="ball" pos=".1 0 .5"><freejoint/><geom type="sphere" size=".02" mass=".05"/></body>
<body name="b2" pos=".05 .02 .4"><freejoint/><geom type="box" size=".02 .02 .02" mass=".1"/></body></worldbody></mujoco>"""


def _mj_world(settle):
    mujoco = pytest.importorskip("mujoco")
    m = mujoco.MjModel.from_xml_string(_MJ_XML)
    d = mujoco.MjData(m)
    for _ in range(settle):                                             # the loop's last call is mj_step, as in the deployed loop
        mujoco.mj_step(m, d)
    return mujoco, m, d


@pytest.mark.parametrize("settle", [50, 300, 1500])
def test_a2_mujoco_restore_is_exact_with_contacts_and_the_continuation_is_bit_identical(settle):
    mujoco, m, d = _mj_world(settle)
    view = d.xpos                                                       # a view held elsewhere stays the live array
    s, h0, ref = P.mj_capture(mujoco, m, d), P.mj_digest(mujoco, m, d), copy.copy(d)
    for _ in range(40):                                                 # the probe moves things
        mujoco.mj_step(m, d)
    assert P.mj_digest(mujoco, m, d) != h0
    P.mj_restore(mujoco, m, d, s)
    assert P.mj_digest(mujoco, m, d) == h0 and np.shares_memory(view, d.xpos)
    assert all(np.array_equal(getattr(d, f), getattr(ref, f)) for f in P.MJ_DERIVED)
    for _ in range(200):
        mujoco.mj_step(m, d)
        mujoco.mj_step(m, ref)
    assert np.array_equal(d.qpos, ref.qpos) and np.array_equal(d.qvel, ref.qvel)


def test_a2_the_attempt2_restore_sequence_fails_this_check_with_contacts():
    """The restore used in attempt 2 (mj_setState + mj_forward) is caught: mj_forward overwrites qacc_warmstart."""
    mujoco, m, d = _mj_world(300)
    assert d.ncon > 0
    s, h0, ref = P.mj_capture(mujoco, m, d), P.mj_digest(mujoco, m, d), copy.copy(d)
    for _ in range(40):
        mujoco.mj_step(m, d)
    mujoco.mj_setState(m, d, s[0], mujoco.mjtState.mjSTATE_INTEGRATION)
    mujoco.mj_forward(m, d)
    assert P.mj_digest(mujoco, m, d) != h0
    for _ in range(200):
        mujoco.mj_step(m, d)
        mujoco.mj_step(m, ref)
    assert not np.array_equal(d.qpos, ref.qpos)


def test_a2_model_xml_elements_are_verified_static_not_unrestorable():
    import xml.etree.ElementTree as ET
    root = ET.fromstring('<mujoco><worldbody><body name="a" pos="0 0 1"><geom size=".1"/></body></worldbody></mujoco>')
    holder = types.SimpleNamespace(xml=root, parts=[root.find("worldbody"), root.find(".//body")], n=[0])
    B = types.SimpleNamespace(physics_get=lambda s: None, physics_set=lambda s, b: None, physics_digest=lambda s: "p")
    snap = state.Snapshot(B, None, {"h": holder})
    assert not snap.graph.unrestorable and dict(snap.graph.static) == {"xml.etree.ElementTree.Element": 3}
    holder.n.append(1)
    ok, bad = snap.restore()
    assert ok and not bad and holder.n == [0]
    h0 = snap.hash
    root.find(".//body").set("pos", "0 0 2")                            # a changed model definition is hashed and reported
    assert snap.digest_now() != h0
    ok, bad = snap.restore()
    assert not ok and any("XML element <body> changed" in b for b in bad) and any(b == "digest differs: root:h" for b in bad)


def test_a2_a_failed_restore_names_the_differing_parts():
    phys = {"v": 1}
    B = types.SimpleNamespace(physics_get=lambda s: None, physics_set=lambda s, b: None, physics_digest=lambda s: str(phys["v"]))
    snap = state.Snapshot(B, None, {"h": types.SimpleNamespace(x=[1])})
    phys["v"] = 2                                                       # physics that the backend does not put back
    ok, bad = snap.restore()
    assert not ok and bad == ["digest differs: physics"]


def test_a2_ni_record_carries_the_verified_static_types():
    _, st, _, _ = run_episode(make_world(TWO_REFUSALS))
    for tr in st.traces:
        assert tr["gates"]["ni"]["static_verified_types"] == {} and tr["gates"]["ni"]["passed"]


# ---------------------------------------------------------------- R150 focused review (fresh Claude subagent): hardening before attempt 3
_MJ_ARM = """<mujoco><option timestep="0.002"/><worldbody><geom type="plane" size="1 1 .1"/>
<body name="arm" pos="0 0 .2"><joint name="j" type="hinge" axis="0 1 0" damping=".1"/><geom type="capsule" fromto="0 0 0 .2 0 0" size=".02"/>
<site name="tip" pos=".2 0 0"/></body>
<body name="box" pos=".15 0 .05"><freejoint/><geom type="box" size=".03 .03 .03" mass=".2"/></body>
<body name="ball" pos=".1 .05 .3"><freejoint/><geom type="sphere" size=".02" mass=".05"/></body></worldbody>
<actuator><motor joint="j" gear="1"/></actuator></mujoco>"""


def test_r150_mj_derived_covers_what_truth_render_and_observe_read():
    need = {"xpos", "xquat", "xmat", "geom_xpos", "geom_xmat", "site_xpos", "site_xmat", "cam_xpos", "cam_xmat", "light_xpos", "light_xdir"}
    assert need <= set(P.MJ_DERIVED)


@pytest.mark.parametrize("lite", [False, True])
def test_r150_lite_physics_continuation_with_a_control_change_is_bit_identical(lite):
    """robocasa steps with lite_physics (mj_step1, controller, mj_step2); the probe also changes ctrl."""
    mujoco = pytest.importorskip("mujoco")
    m = mujoco.MjModel.from_xml_string(_MJ_ARM)
    d = mujoco.MjData(m)

    def step(dd, k):
        if lite:
            mujoco.mj_step1(m, dd)
            dd.ctrl[0] = 0.05 * math.sin(0.01 * k) - 0.01 * dd.qpos[0]   # a controller reading state between step1 and step2
            mujoco.mj_step2(m, dd)
        else:
            dd.ctrl[0] = 0.05 * math.sin(0.01 * k) - 0.01 * dd.qpos[0]
            mujoco.mj_step(m, dd)
    for k in range(400):
        step(d, k)
    s, h0, ref = P.mj_capture(mujoco, m, d), P.mj_digest(mujoco, m, d), copy.copy(d)
    for k in range(40):
        d.ctrl[0] = 0.3                                                 # the probe drives the arm
        step(d, 1000 + k)
    P.mj_restore(mujoco, m, d, s)
    assert P.mj_digest(mujoco, m, d) == h0 and np.array_equal(d.ctrl, ref.ctrl)
    for k in range(400, 900):
        step(d, k)
        step(ref, k)
    assert np.array_equal(d.qpos, ref.qpos) and np.array_equal(d.qvel, ref.qvel) and np.array_equal(d.qacc_warmstart, ref.qacc_warmstart)


def test_r150_contact_sets_at_s_and_after_restore_are_read_at_the_same_positions():
    """At S the live contact array belongs to the positions before the last step; the comparison must not fail an exact
    restore because a pair touched or separated during that step (R150 F1)."""
    mujoco = pytest.importorskip("mujoco")
    m = mujoco.MjModel.from_xml_string(_MJ_XML)
    d = mujoco.MjData(m)
    live = lambda dd: sorted({tuple(sorted((int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])))) for c in dd.contact[:dd.ncon]})   # noqa: E731
    flicker = checked = 0
    for k in range(1500):
        mujoco.mj_step(m, d)
        if k % 3:
            continue
        s, at_s, live_s, ref = P.mj_capture(mujoco, m, d), P.mj_contact_bodies(mujoco, m, d), live(d), copy.copy(d)
        assert live(d) == live_s                                        # reading does not touch the live data
        for _ in range(10):
            mujoco.mj_step(m, d)
        P.mj_restore(mujoco, m, d, s)
        assert P.mj_contact_bodies(mujoco, m, d) == at_s
        flicker += live_s != at_s
        checked += 1
        d = ref
    assert flicker > 0, "the scene must contain a capture point where the pre-step contact array differs"


def test_r150_a_raising_restore_is_a_recorded_safety_stop():
    W = make_world(TWO_REFUSALS)
    np.random.seed(7)
    sim = W.Sim()
    ca, cb, sw = ctls()
    B = FakeBackend(W)

    def raising(sim_, buf):
        raise TypeError("cannot serialize 0.5 (type float)")
    B.physics_set = raising
    st = P.Stack(B, DEFS, "clean", "k", TASK, ctl=(ca, cb, sw))
    st.install(st.current_below())
    try:
        with pytest.raises(P.SafetyStop, match="restore failed"):
            W.W59.run(sim, TASK, "safe@clean", ca, cb, sw)
    finally:
        st.uninstall()
    ni = st.traces[0]["gates"]["ni"]
    assert ni["passed"] is False and ni["hash_equal"] is False and any("restore raised" in b for b in ni["graph_problems"])


def test_r150_a_raising_snapshot_is_a_safety_stop_before_any_probe():
    W = make_world(TWO_REFUSALS)
    np.random.seed(7)
    sim = W.Sim()
    ca, cb, sw = ctls()
    B = FakeBackend(W)

    def raising(sim_):
        raise RuntimeError("no state")
    B.physics_get = raising
    st = P.Stack(B, DEFS, "clean", "k", TASK, ctl=(ca, cb, sw))
    st.install(st.current_below())
    try:
        with pytest.raises(P.SafetyStop, match="snapshot failed"):
            W.W59.run(sim, TASK, "safe@clean", ca, cb, sw)
    finally:
        st.uninstall()
    assert st.traces[0]["runtime"] is None and "snapshot failed" in st.traces[0]["infrastructure"]


def test_r150_reference_check_reports_a_raising_restore_as_not_good():
    class S_:
        contacts = []

        def restore(self):
            raise TypeError("cannot serialize")

        def digest_now(self):
            raise TypeError("cannot serialize")
    B = types.SimpleNamespace(truth=lambda sim, t: {}, contacts=lambda sim: [])
    good, chk = R._check(B, S_(), None, None, {})
    assert good is False and chk["hash_equal"] is False and "digest raised" in chk["restored_hash"]
