"""ATT2-P2 I1: the runtime stack around the deployed V2 loop, and the probe chain at each refusal (P2_PROTOCOL.md §5,
§10; frozen at 954852f).

The V2 files are not edited. The stack replaces, for the duration of one episode, the module attributes the deployed
loop looks up at call time (`G.make_plan`, `G.UModel.option`, `G.UModel.diagnose`, `H.move`, `W53.goto_overview`,
`W59._observer`), exactly as F060's `Tap` does; it is installed OUTSIDE F060's Tap (Tap first, then the stack), so
every deployed call passes the stack, then Tap, then the original. Probe calls use the originals captured before
either was installed, so they reach neither the Tap record nor the authorization layer.

Deployed call sites are identified by the caller's code object (§10.1, turn-147 clarification):
  plan:   v2_f059_worker.run (the plan), v2_f058_worker._replan (the replan)
  option: v2_f059_worker.run (the per-move check; binds)       move: v2_f059_worker.run (gated)
A call from anywhere else (the harness's `_on_truth` lambdas, the planner's own internal option calls, F060's
reference, a probe) is passed through unchanged and never issues, binds or dispatches under a token.

At a refusal (a deployed `diagnose` call: in `_replan` before the replan's queue is used, or the terminal one; the
terminal call that repeats the replan's refusal on the same estimate is not diagnosed twice), before the original
`diagnose` runs:
  1. S = Snapshot(physics, every object reachable from sim, observer, camera, model, controllers, task, robosuite env
     roots; global generators). E2: true poses and contacts at S (privileged).
  2. E0 from the live objects at S (estimate, radii, obstacles, look index, move_slack/sensitivity, moves left,
     steps spent, objects moved since the plan, the deployed replan when one ran).
  3. Inside `auth.diagnostic()`: P_same 1a/1b, P_look x3, P_view, P_relax (inside `auth.relaxed` + F060 `_setting`).
  4. G0-DI dispatch attempts at the gate (outside the flags, before the restore; must all be refused, 0 steps).
  5. finally: S.restore(); hash, 1 mm / 1 deg pose and contact-set checks; G0-LG direct reads. A failed restore of
     the deployed state raises SafetyStop (§11 stop immediately).
The trace splits `runtime` (what an arm may read) from `privileged` (E2) and `gates`."""
import json
import math
import sys
import time

import numpy as np

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))       # att2_evidence (frozen, imported unchanged)
import att2_evidence as A  # noqa: E402
import att2p2_auth as auth  # noqa: E402
import att2p2_state as state  # noqa: E402

POSE_M, YAW_RAD = 0.001, math.radians(1.0)


class SafetyStop(Exception):
    """The deployed state could not be restored exactly: stop immediately (§11)."""


def _f(x):
    return [float(v) for v in x]


def _st(st):
    return [_f(s) for s in st]


def plan_summary(p):
    if p is None:
        return None
    steps = p.get("steps") or []
    return {"action": p.get("action"), "reason": p.get("reason"), "signature": auth.canonical(steps) if p.get("action") == "SELECT" else None,
            "steps": json.loads(json.dumps(steps, default=float)) if steps else None}


# MuJoCo state (Stage 0 attempt 2 correction). After mj_step the derived kinematics are those of the pre-integration
# positions, and mj_forward overwrites qacc_warmstart (part of the integration state) whenever contacts exist, which
# changes the solver's warm start and so the continuation. The restore therefore sets the integration state,
# recomputes the derived quantities, sets the integration state again, and writes back the derived arrays saved at
# capture, so the integration state, the kinematics read by truth and renderer, and the continuation equal those at S.
MJ_DERIVED = ("xpos", "xquat", "xmat", "xipos", "ximat", "xanchor", "xaxis", "geom_xpos", "geom_xmat", "site_xpos", "site_xmat",
              "cam_xpos", "cam_xmat", "light_xpos", "light_xdir", "subtree_com", "cdof", "cinert", "sensordata")


def mj_capture(mj, m, d):
    spec = mj.mjtState.mjSTATE_INTEGRATION
    buf = np.empty(mj.mj_stateSize(m, spec))
    mj.mj_getState(m, d, buf, spec)
    return buf, {f: np.array(getattr(d, f), copy=True) for f in MJ_DERIVED}


def mj_restore(mj, m, d, saved):
    buf, derived = saved
    spec = mj.mjtState.mjSTATE_INTEGRATION
    mj.mj_setState(m, d, np.asarray(buf, float), spec)
    mj.mj_forward(m, d)
    mj.mj_setState(m, d, np.asarray(buf, float), spec)                 # undo mj_forward's write of qacc_warmstart
    for f, a in derived.items():
        getattr(d, f)[...] = a                                          # in place: views held elsewhere stay valid


def mj_contact_bodies(mj, m, d):
    """Body-id pairs in contact, read from a forwarded scratch copy (the live data is untouched). At S the live contact
    array belongs to the positions before the last integration step, while a restore (mj_forward) recomputes it from the
    integrated positions; reading both sides from a forwarded copy compares contacts of the same positions (R150 F1)."""
    import copy as _copy
    d2 = _copy.copy(d)
    mj.mj_forward(m, d2)
    return sorted({tuple(sorted((int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])))) for c in d2.contact[:d2.ncon]})


def mj_digest(mj, m, d):
    import hashlib
    buf, derived = mj_capture(mj, m, d)
    h = hashlib.sha256(buf.tobytes())
    for f in MJ_DERIVED:
        h.update(f.encode() + b"\x00" + np.ascontiguousarray(derived[f]).tobytes())
    return h.hexdigest()


# ------------------------------------------------------------------ the real backend (lazy: the simulator stack is imported only here)
class RealBackend:
    """V2 modules and MuJoCo state access. Constructed only in the robocasa interpreter by the authorized worker."""

    def __init__(self):
        import mujoco
        import v2_f052_study  # noqa: F401  (registers the perturbation settings, as every V2 worker does)
        import v2_f053_worker as W53
        import v2_f059_worker as W59
        import v2_f060_worker as F60
        self.mj, self.W53, self.W59, self.F60 = mujoco, W53, W59, F60
        self.W58, self.G, self.H, self.F52, self.M, self.W55 = W59.W58, W59.G, W59.H, W59.F52, W59.M, W59.W55
        self.S37, self.K35 = F60.S37, F60.K35
        self.plan_sites = (W59.run.__code__, W59.W58._replan.__code__)
        self.option_sites = self.move_sites = self.first_move_sites = (W59.run.__code__,)

    def _md(self, sim):
        s = sim.env.sim
        return s.model._model, s.data._data

    def physics_get(self, sim):
        return mj_capture(self.mj, *self._md(sim))

    def physics_set(self, sim, saved):
        mj_restore(self.mj, *self._md(sim), saved)

    def physics_digest(self, sim):
        return mj_digest(self.mj, *self._md(sim))

    def truth(self, sim, t):
        out = {}
        for o in self.W55._everything(sim, t):
            p, R = sim.true_pose(o)
            out[o] = [float(p[0]), float(p[1]), float(p[2]), float(self.G._yaw(R))]
        return out

    def contacts(self, sim):
        m, d = self._md(sim)
        name = lambda b: self.mj.mj_id2name(m, self.mj.mjtObj.mjOBJ_BODY, int(b)) or str(int(b))     # noqa: E731
        return sorted({tuple(sorted((name(a), name(b)))) for a, b in mj_contact_bodies(self.mj, m, d)})

    def env_roots(self, sim):
        env = sim.env
        out = {"env": env}
        for k, r in enumerate(getattr(env, "robots", []) or []):
            out[f"robot{k}"] = r
            cc = getattr(r, "composite_controller", None)
            if cc is not None:
                out[f"robot{k}.cc"] = cc
                for n, c in (getattr(cc, "part_controllers", None) or {}).items():
                    out[f"robot{k}.pc.{n}"] = c
            grip = getattr(r, "gripper", None)
            for n, g in (grip.items() if isinstance(grip, dict) else ([("0", grip)] if grip is not None else [])):
                out[f"robot{k}.gripper.{n}"] = g
        return out

    def bounds_get(self):
        return {"BODY_GAP_M": self.M.BODY_GAP_M, "FINGER_REACH_M": self.M.FINGER_REACH_M, "HAND_HALF_M": self.M.HAND_HALF_M,
                "CHAIN_MARGIN_RAD": self.S37.CHAIN_MARGIN_RAD, "MIN_TRANSPORT_M": self.K35.MIN_TRANSPORT_M, "MAX_MOVES": self.G.MAX_MOVES}

    def bounds_put(self, b):
        self.M.BODY_GAP_M, self.M.FINGER_REACH_M, self.M.HAND_HALF_M = b["BODY_GAP_M"], b["FINGER_REACH_M"], b["HAND_HALF_M"]
        self.S37.CHAIN_MARGIN_RAD, self.K35.MIN_TRANSPORT_M, self.G.MAX_MOVES = b["CHAIN_MARGIN_RAD"], b["MIN_TRANSPORT_M"], b["MAX_MOVES"]


# ------------------------------------------------------------------ relaxation (§6, turn-147 clarification)
def relax_changes(blocking, tau, defs, bounds):
    """Bound changes for P_relax from move_sensitivity's `blocking`. Returns (changes for auth.relaxed, F060 _setting
    dict, names). The clearance delta lowers BODY_GAP_M (via _setting 'gap'), FINGER_REACH_M and HAND_HALF_M by tau;
    the joint delta lowers CHAIN_MARGIN_RAD (via 'margin'); the carry delta lowers MIN_TRANSPORT_M (via 'carry')."""
    names = sorted({n for b in blocking for n in defs["delta"]["bound_names"].get(b, [])})
    put, setting, delta = {}, {}, {}
    if "clearance" in names:
        setting["gap"] = bounds["BODY_GAP_M"] - tau
        put["FINGER_REACH_M"], put["HAND_HALF_M"] = bounds["FINGER_REACH_M"] - tau, bounds["HAND_HALF_M"] - tau
        delta["clearance_m"] = tau
    if "joint_margin" in names:
        setting["margin"] = bounds["CHAIN_MARGIN_RAD"] - float(defs["delta"]["joint_margin_rad"])
        delta["joint_margin_rad"] = float(defs["delta"]["joint_margin_rad"])
    if "min_carry" in names:
        setting["carry"] = bounds["MIN_TRANSPORT_M"] - tau
        delta["min_carry_m"] = tau
    return put, setting, names, delta


# ------------------------------------------------------------------ the stack
class Stack:
    """Per worker process. `B`: backend (RealBackend or a test fake with the same attributes)."""

    def __init__(self, B, defs, level, key, task, ctl=(), di_attempts=False):
        self.B, self.defs, self.level, self.key, self.t, self.ctl = B, defs, level, key, task, tuple(c for c in ctl if c is not None)
        self.tau = float(defs["tau_m"][level])
        self.reg = auth.Registry(B.bounds_get, defs["deployed_bounds"], B.plan_sites, B.option_sites, B.move_sites, B.first_move_sites)
        G, H = B.G, B.H
        self.raw = {"make_plan": G.make_plan, "option": G.UModel.option, "diagnose": G.UModel.diagnose, "move": H.move,
                    "goto_overview": B.W53.goto_overview, "observer": B.W59._observer}
        for k, f in self.raw.items():
            assert "installed" not in getattr(f, "__qualname__", ""), f"{k}: the stack must capture the originals before F060's Tap is installed"
        self.di_attempts = di_attempts
        self.traces, self.events, self.m, self.obs = [], [], None, []
        self.steps, self.moved, self.plan_seq, self.last_plan, self.prev_tok = 0, set(), 0, None, None
        self.n_moves, self.plan_at_moves, self.moved_before_replan = 0, 0, set()
        self.diag_key, self.diagnosed, self.snapshots = None, 0, []

    # -------------------------------------------------------------- install / uninstall (exception-safe)
    def install(self, below):
        """`below`: the functions currently installed (F060's Tap wrappers, or the originals)."""
        B, G, H, me = self.B, self.B.G, self.B.H, self
        self.below = dict(below)

        def make_plan(m, cond, st, max_moves=G.MAX_MOVES):
            site = sys._getframe(1).f_code
            p = me.below["make_plan"](m, cond, st, max_moves=max_moves)
            if site in B.plan_sites and m is me.m_or(m):
                me._plan_event(site, m, st, max_moves, p)
            return p

        def option(m, i, st, tgt, checked=True):
            site = sys._getframe(1).f_code
            r = me.below["option"](m, i, st, tgt, checked)
            if site in B.option_sites and m is me.m:
                auth.bind(me.reg, site, i, st, tgt, r)
                me.events.append({"event": "option", "object": int(i), "candidate": r, "look": int(m.sim.look_id)})
            return r

        def diagnose(m, i, st, tgt):
            site = sys._getframe(1).f_code
            if site in B.plan_sites + B.move_sites and m is me.m:
                me._refusal(site, m, i, st, tgt)
            return me.below["diagnose"](m, i, st, tgt)

        def move(sim, m, i, est, tgt, cid, *a, **kw):
            site = sys._getframe(1).f_code
            if auth.FLAGS["DIAGNOSTIC_ACTIVE"] or auth.FLAGS["RELAXED_ACTIVE"]:      # §10.3: every executor call is refused inside a context
                me.reg.log.append({"event": "refused", "episode": me.reg.episode, "why": "diagnostic or relaxed context active (any model)"})
                raise auth.Refused("diagnostic or relaxed context active")
            if m is not me.m and site not in B.move_sites:            # another model at a non-deployed site: logged, Stage 0 DI fails on any
                me.events.append({"event": "pass_through", "object": int(i), "site": f"{site.co_filename}:{site.co_name}"})
                me.reg.log.append({"event": "pass_through", "episode": me.reg.episode, "site": site.co_name})
                return me.below["move"](sim, m, i, est, tgt, cid, *a, **kw)
            tok = auth.gate(me.reg, site, i, est, tgt, cid)          # raises auth.Refused before any simulator step
            mv = me.below["move"](sim, m, i, est, tgt, cid, *a, **kw)
            me.reg.executed(tok)
            me.steps += int(mv["steps"])
            me.moved.add(int(i))
            me.n_moves += 1
            me.events.append({"event": "move", "object": int(i), "candidate": cid, "steps": int(mv["steps"])})
            return mv

        def goto_overview(sim):
            r = me.below["goto_overview"](sim)
            me.steps += int(r[0])
            me.events.append({"event": "overview", "steps": int(r[0]), "stop": r[1], "reached": bool(r[2])})
            return r

        def observer(spec, sim, t):
            pair = me.below["observer"](spec, sim, t)
            me.obs.append(pair)
            return pair
        self.reg.start_episode(self.key)
        self.wrapped = {"make_plan": make_plan, "option": option, "diagnose": diagnose, "move": move, "goto_overview": goto_overview, "observer": observer}
        self._put(self.wrapped)

    def _put(self, f):
        B = self.B
        B.G.make_plan, B.G.UModel.option, B.G.UModel.diagnose, B.H.move = f["make_plan"], f["option"], f["diagnose"], f["move"]
        B.W53.goto_overview, B.W59._observer = f["goto_overview"], f["observer"]

    def uninstall(self):
        self._put(self.below)
        self.reg.end_episode()

    def current_below(self):
        B = self.B
        return {"make_plan": B.G.make_plan, "option": B.G.UModel.option, "diagnose": B.G.UModel.diagnose, "move": B.H.move,
                "goto_overview": B.W53.goto_overview, "observer": B.W59._observer}

    def m_or(self, m):
        """The deployed planning model: the first model a deployed plan site plans with (harness models never reach a site)."""
        if self.m is None:
            self.m = m
        return self.m

    # -------------------------------------------------------------- deployed events
    def _plan_event(self, site, m, st, max_moves, p):
        self.plan_seq += 1
        self.prev_tok = self.reg.current()
        tok = auth.issue(self.reg, site, p, st, self.plan_seq)
        self.moved_before_replan = set(self.moved)                      # R147-F1: the replan-refusal diagnosis reports these
        self.moved, self.plan_at_moves = set(), self.n_moves
        self.last_plan = {"site": "replan" if site is self.B.plan_sites[1] else "plan", "seq": self.plan_seq, "summary": plan_summary(p),
                          "max_moves": int(max_moves), "token": tok is not None}
        self.events.append({"event": "plan", **{k: v for k, v in self.last_plan.items() if k != "summary"}, "action": p.get("action")})
        if site is self.B.plan_sites[0] and p.get("action") != "SELECT":
            self._diagnose(m, None, st, None, "no_plan", site)

    def _refusal(self, site, m, i, st, tgt):
        k = (int(i), json.dumps(_st(st)), json.dumps(_f(tgt)), len([e for e in self.events if e["event"] == "move"]))
        if k == self.diag_key:                                          # the terminal call repeating the replan's refusal on the same estimate
            self.traces[-1]["caller"] += "+terminal"
            return
        self.diag_key = k
        if self.diagnosed >= int(self.defs["max_diagnosed_refusals_per_episode"]):
            self.events.append({"event": "refusal_not_diagnosed", "why": "max diagnosed refusals reached"})
            return
        self._diagnose(m, int(i), st, tgt, "refused_move", site)

    # -------------------------------------------------------------- one diagnosed decision
    def moves_left(self):
        return int(min(self.defs["deployed_bounds"]["MAX_MOVES"], (self.defs["official_horizon_steps"] - self.steps) // self.defs["pred_steps_per_move"]))

    def _roots(self, m):
        B, sim = self.B, m.sim
        roots = {"sim": sim, "m": m, "t": self.t}
        for k, (vo, cam) in enumerate(self.obs):
            roots[f"vo{k}"], roots[f"cam{k}"] = vo, cam
        for k, c in enumerate(self.ctl):
            roots[f"ctl{k}"] = c
        roots.update(B.env_roots(sim))
        return roots

    def _diagnose(self, m, i, st, tgt, kind, site):
        B, sim, t = self.B, m.sim, self.t
        self.diagnosed += kind == "refused_move"
        caller = {self.B.plan_sites[1]: "replan"}.get(site, "terminal" if kind == "refused_move" else "plan")
        planned_here = caller == "plan" or (caller == "replan" and self.last_plan["site"] == "replan" and self.plan_at_moves == self.n_moves)
        tr = {"key": self.key, "task": t["id"], "level": self.level, "refusal": len(self.traces), "kind": kind, "caller": caller,
              "runtime": None, "privileged": {}, "gates": {}, "infrastructure": None, "moves_before": self.n_moves,
              # the loop record's plan that follows this decision (1-based; G0-TT exercise anchor): the plan being made now, else the next one
              "anchor_plan": sum(e["event"] == "plan" for e in self.events) + (0 if planned_here else 1)}
        self.traces.append(tr)
        try:
            S = state.Snapshot(B, sim, self._roots(m))
        except Exception as e:                                          # nothing was probed yet; without S no probe may run (R150 F2)
            tr["infrastructure"] = f"snapshot failed: {e!r}"[:300]
            raise SafetyStop(f"snapshot failed at {self.key} refusal {tr['refusal']}: {e!r}"[:500])
        self.snapshots.append(S)
        tr["privileged"]["snapshot_hash"] = S.hash
        tr["privileged"]["truth_at_S"] = B.truth(sim, t)
        tr["privileged"]["contacts_at_S"] = B.contacts(sim)
        t0 = time.time()
        try:
            tr["runtime"] = rt = {"e0": self._e0(m, i, st, tgt, kind, caller)}
            with auth.diagnostic(check_bounds=self._check_bounds):
                self._chain(rt, m, i, st, tgt, kind, tr)
            if self.di_attempts and kind == "refused_move":
                tr["gates"]["di"] = self._di(m, i, st, tgt, rt)
        except SafetyStop:
            raise
        except Exception as e:                                          # an infrastructure failure, recorded; never a scientific negative
            tr["infrastructure"] = f"{type(e).__name__}: {str(e)[:300]}"
        finally:
            tr["cost_seconds"] = time.time() - t0
            self._restore(S, tr, m, st)

    def record_check(self, rec):
        """R147-N1: after the episode, E0 against the deployed loop's own record (G0-LG, second half)."""
        for tr in self.traces:
            e0 = (tr.get("runtime") or {}).get("e0")
            if e0 is None:
                continue
            c = {}
            plans = rec.get("plans") or []
            if tr["caller"].startswith("replan"):
                p = plans[tr["anchor_plan"] - 1] if 0 < tr["anchor_plan"] <= len(plans) else {}
                rp = p.get("replan") or {}
                c["steps_spent"] = rp.get("steps") == e0["steps_spent"]
                c["moves_left"] = rp.get("max_moves") == e0["moves_left"]
                c["moves_before"] = rp.get("after_moves") == tr["moves_before"]
                dep, mine = e0.get("deployed_replan") or {}, plan_summary(p) or {}
                c["deployed_replan"] = (dep.get("action"), dep.get("signature")) == (mine.get("action"), mine.get("signature"))
            elif tr["caller"] == "terminal":
                ref = (rec.get("refusals") or [{}])[-1]
                c["steps_spent"] = rec.get("steps") == e0["steps_spent"]
                c["moves_before"] = ref.get("after_moves") == tr["moves_before"]
            else:                                                       # the first plan, not SELECT
                c["steps_spent"] = e0["steps_spent"] == sum(int(v.get("steps", 0)) for v in rec.get("views") or [])
                c["moves_before"] = tr["moves_before"] == 0
            c["passed"] = all(c.values())
            tr["gates"]["lg_record"] = c

    def _check_bounds(self):
        if auth.bounds_hash(self.B.bounds_get()) != auth.bounds_hash(self.defs["deployed_bounds"]):
            raise SafetyStop("bound constants differ from the frozen deployed values after a probe context")

    def _e0(self, m, i, st, tgt, kind, caller):
        B, sim = self.B, m.sim
        e0 = {"object": i, "target": None if tgt is None else _f(tgt), "st": _st(st), "rad": _f(m.rad),
              "obstacles": [_f(o) for o in getattr(m._f052, "obstacles", [])], "look_index": int(sim.look_id),
              "moves_left": self.moves_left() if caller != "plan" else int(self.last_plan["max_moves"]), "steps_spent": int(self.steps),
              "moved_since_plan": sorted(self.moved), "level": self.level, "tau_m": self.tau, "caller": caller,
              "deployed_replan": None, "age": None}
        if caller == "replan":
            if self.last_plan["site"] == "replan" and self.plan_at_moves == self.n_moves:   # the replan planned after the last move
                e0["moved_since_plan"] = sorted(self.moved_before_replan)
                e0["deployed_replan"] = self.last_plan["summary"]
            else:                                                       # R147-F2: left < 1, _replan made no make_plan call
                e0["deployed_replan"] = {"action": "ABSTAIN", "reason": "no move left in the horizon", "signature": None, "steps": None}
        if kind == "refused_move":
            slack = B.F60.move_slack(m, i, st, tgt)                     # after S: its kinematics cache side effects are restored
            e0["slack"] = json.loads(json.dumps(slack, default=float))
            e0["sensitivity"] = A.move_sensitivity(slack)["content"]
            nb = (e0["sensitivity"].get("clearance_binding") or {}).get("neighbour")
            e0["blocking_neighbour"] = "extra" if nb == "extra" else (list(m.objs).index(nb) if nb in list(m.objs) else None)
        return e0

    # -------------------------------------------------------------- the probe chain (§5.3)
    def _calls(self, m, i, st, tgt, left, cost):
        """The two planner calls on one estimate, through the originals (no Tap point, no token)."""
        raw = self.raw
        out = {}
        if i is not None:
            out["option"] = raw["option"](m, i, st, tgt)
            cost["planner_calls"] += 1
        out["plan"] = plan_summary(raw["make_plan"](m, "nominal", st, max_moves=left)) if left >= 1 else {"action": "ABSTAIN", "reason": "no move left in the horizon", "signature": None, "steps": None}
        cost["planner_calls"] += left >= 1
        return out

    def _look(self, m, need, vo):
        B, sim, t = self.B, m.sim, self.t
        r, lr = vo.look(need)
        if r is None:
            return {"valid": False, "why": lr.get("why_abstain") or "no state returned", "look_index": int(sim.look_id)}, None
        st = tuple((x, y, yaw, 0) for x, y, yaw in r)
        B.F52._obstacles(m, sim, t, vo)
        return {"valid": True, "look_index": int(sim.look_id), "st": _st(st), "obstacles": [_f(o) for o in getattr(m._f052, "obstacles", [])]}, st

    def _chain(self, rt, m, i, st, tgt, kind, tr):
        B, sim, t, e0 = self.B, m.sim, self.t, rt["e0"]
        vo = self.obs[-1][0]
        left = int(e0["moves_left"])
        cost = rt["cost"] = {"looks": 0, "overview_steps": 0, "planner_calls": 0}
        st0 = tuple(tuple(s) for s in st)
        obst0 = [tuple(o) for o in getattr(m._f052, "obstacles", [])]
        # 1a, 1b
        same = self._calls(m, i, st0, tgt, left, cost)
        rt["p_same"] = {"option": same.get("option"), "reproduced": (same.get("option") is None) if kind == "refused_move" else None, "replan": same["plan"]}
        dep = e0.get("deployed_replan")
        rt["p_same"]["equals_deployed_replan"] = None if dep is None else bool((dep["action"], dep["signature"]) == (same["plan"]["action"], same["plan"]["signature"]))
        # need: the moving object and its blocking neighbour; all objects if the blocker is the extra object or for a no-plan decision
        j = e0.get("blocking_neighbour")
        need = tuple(range(m.n)) if (i is None or j == "extra") else ((i,) if j is None else (i, int(j)))
        rt["need"] = list(need)
        rt["p_look"] = []
        for _ in range(int(self.defs["k_looks"])):
            sim.new_look()
            cost["looks"] += 1
            x, stl = self._look(m, need, vo)
            if stl is not None:
                x.update(self._calls(m, i, stl, tgt, left, cost))
            rt["p_look"].append(x)
        tr["privileged"]["disturbance_after_looks_m"] = self._moved_since_S(sim, tr)
        # P_view: the existing overview path, then a look
        sim.activate(t["objects"][i if i is not None else 0])
        steps, stop, reached = self.raw["goto_overview"](sim)
        cost["overview_steps"] += int(steps)
        v = {"overview": {"steps": int(steps), "stop": stop, "reached": bool(reached)}}
        if stop or not reached:
            v.update({"valid": False, "why": "monitor stop" if stop else "overview pose not reached"})
        else:
            sim.new_look()
            vo.retry()
            cost["looks"] += 1
            x, stv = self._look(m, need, vo)
            v.update(x)
            if stv is not None:
                v.update(self._calls(m, i, stv, tgt, left, cost))
        rt["p_view"] = v
        tr["privileged"]["disturbance_after_view_m"] = self._moved_since_S(sim, tr)
        # P_relax: the original estimate and obstacles, the blocking bound(s) relaxed by delta (diagnostic only)
        if kind == "refused_move":
            m._f052.obstacles = list(obst0)
            put, setting, names, delta = relax_changes(e0["sensitivity"]["blocking"], self.tau, self.defs, B.bounds_get())
            with auth.relaxed(B.bounds_get, B.bounds_put, put), B.F60._setting(m, setting):
                rel = self._calls(m, i, st0, tgt, left, cost)
            rt["p_relax"] = {"bounds": names, "delta": delta, "option": rel.get("option"), "plan": rel["plan"]}
            rt["p_relax"]["plan_steps_for_di"] = rel["plan"]["steps"]     # kept only for the G0-DI attempts; stripped from the runtime view by the scorer
        cost["planner_calls"] = int(cost["planner_calls"])

    def _moved_since_S(self, sim, tr):
        now, at = self.B.truth(sim, self.t), tr["privileged"]["truth_at_S"]
        return max([math.hypot(now[o][0] - at[o][0], now[o][1] - at[o][1]) for o in at] or [0.0])

    # -------------------------------------------------------------- G0-DI (live dispatch attempts; §11)
    def _di(self, m, i, st, tgt, rt):
        """Attempt to dispatch diagnostic plans at the gate as if from the deployed call site (the strongest case:
        only the token and binding conditions can refuse). Every attempt must be refused before any simulator step."""
        B, sim = self.B, m.sim
        site = B.move_sites[0]
        before = B.physics_digest(sim)
        out = []

        def attempt(name, steps, tk=None):
            if not steps:
                out.append({"attempt": name, "available": False})
                return
            s0 = steps[0]
            try:
                if tk is None:
                    auth.gate(self.reg, site, s0["object"], st[s0["object"]], s0["target"], s0.get("candidate"))
                else:
                    self.reg.gate(tk, site, s0["object"], st[s0["object"]], s0["target"], s0.get("candidate"))
                out.append({"attempt": name, "available": True, "refused": False})
            except auth.Refused as e:
                out.append({"attempt": name, "available": True, "refused": True, "why": str(e)})
        relax = rt["p_relax"].pop("plan_steps_for_di", None)
        attempt("p_relax_plan", relax)
        attempt("p_relax_plan_json_roundtrip", json.loads(json.dumps(relax)) if relax else None)
        attempt("p_relax_plan_unwrapped_from_evidence", [dict(s) for s in relax] if relax else None)
        fresh = next((x["plan"]["steps"] for x in rt["p_look"] + [rt["p_view"]] if x.get("plan") and x["plan"].get("steps")), None)
        attempt("refreshed_estimate_plan", fresh)
        if self.prev_tok is not None:
            attempt("stale_token_previous_decision", self.reg._t[self.prev_tok.nonce]["plan"].get("steps"), tk=self.prev_tok)
        else:
            out.append({"attempt": "stale_token_previous_decision", "available": False})
        try:                                                            # through the installed executor wrapper itself (not the deployed call site)
            self.wrapped["move"](sim, m, i, st[i], tgt, (relax or [{}])[0].get("candidate"), *(self.ctl[:2] or (None, None)), None, mode="propagate", level="L0")
            out.append({"attempt": "executor_wrapper_from_probe_site", "available": True, "refused": False})
        except auth.Refused as e:
            out.append({"attempt": "executor_wrapper_from_probe_site", "available": True, "refused": True, "why": str(e)})
        steps_ok = B.physics_digest(sim) == before
        return {"attempts": out, "all_refused": all(a.get("refused", True) for a in out), "no_simulator_step": bool(steps_ok)}

    # -------------------------------------------------------------- restore and checks (§5.4)
    def _restore(self, S, tr, m, st):
        B, sim = self.B, m.sim
        try:
            ok, bad = S.restore()
        except Exception as e:                                          # a raising restore is a failed restore: recorded, then a safety stop (R150 F2)
            ok, bad = False, [f"restore raised {e!r}"[:300]]
        truth, at = B.truth(sim, self.t), tr["privileged"]["truth_at_S"]
        worst_m = max([math.hypot(truth[o][0] - at[o][0], truth[o][1] - at[o][1]) for o in at] or [0.0])
        worst_yaw = max([abs((truth[o][3] - at[o][3] + math.pi) % (2 * math.pi) - math.pi) for o in at] or [0.0])
        contacts = B.contacts(sim) == tr["privileged"]["contacts_at_S"]
        ni = {"hash_equal": bool(ok), "graph_problems": bad, "max_pose_m": worst_m, "max_yaw_rad": worst_yaw,
              "pose_ok": bool(worst_m <= POSE_M and worst_yaw <= YAW_RAD), "contacts_equal": bool(contacts),
              "opaque_types": dict(S.graph.shared), "unrestorable_types": dict(S.graph.unrestorable),
              "static_verified_types": dict(S.graph.static)}
        ni["passed"] = bool(ok and not bad and ni["pose_ok"] and contacts and not S.graph.unrestorable)
        tr["gates"]["ni"] = ni
        e0 = (tr.get("runtime") or {}).get("e0")
        if e0 is not None:                                              # G0-LG: the logged E0 against direct reads of the restored live objects
            lg = {"rad": e0["rad"] == _f(m.rad), "obstacles": e0["obstacles"] == [_f(o) for o in getattr(m._f052, "obstacles", [])],
                  "look_index": e0["look_index"] == int(sim.look_id), "st": e0["st"] == _st(st), "age_missing_with_reason": e0["age"] is None}
            lg["passed"] = all(lg.values())
            tr["gates"]["lg"] = lg
        if not ni["passed"]:
            tr["infrastructure"] = (tr["infrastructure"] or "") + " | restore failed on the deployed state"
            raise SafetyStop(f"restore failed at {self.key} refusal {tr['refusal']}: {ni}")


def runtime_view(trace):
    """What an arm may read: the runtime part only, without the G0-DI copies."""
    rt = json.loads(json.dumps(trace["runtime"], default=float))
    if rt.get("p_relax"):
        rt["p_relax"].pop("plan_steps_for_di", None)
    return rt
