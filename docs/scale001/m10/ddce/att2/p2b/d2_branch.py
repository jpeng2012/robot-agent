"""ATT2-P2b-D2: branch execution from a captured refusal snapshot S (simulator side; CPU-tested with fakes; not run).

Execution semantics (item 1): one intervention at the refusal, then the ordinary deployed loop.
  - Every branch restores S (full restore and the §5.4 checks, `att2p2_reference._check`), applies the repeat's seeds,
    and runs the deployed code that lies between S and the point where the refusal's decision is used (the rest of
    `_replan`'s record, `replan_tail`; identical in every branch). The state digest there must be equal across the
    branches of a repeat (matched start).
  - C0 then does what the deployed loop did: continue with the deployed replan's queue, or complete the refusal
    record and stop (`stop_record`). C1 (nominal replan on the decision estimate) and C2 (one fresh look as P_look[0],
    then a nominal replan) replace that decision once. C3 is a persistent planner-configuration intervention: the
    eligible planning-margin revision is applied at the refusal, a nominal replan is made on the decision estimate,
    and the revision stays in force for the rest of the episode (every later per-move check plans under it), with
    a true-scene check of the dispatched candidate before every move (turn 165 decision).
  - After it, `resume` runs the deployed loop's own code from its `while` to its outcome record: per-move looks,
    feasibility checks, the bounded replan (whose one-per-episode budget is already spent at every refusal), monitor
    stops and the harness goal check. The intervention is never invoked again. `resume`, `look`, `replan_tail` and
    `stop_record` are verbatim copies of v2_f059_worker.run and v2_f058_worker._replan (a test compares them).
  - Budgets are the episode's own: steps continue from S's count, the official horizon is 750 steps from the start,
    the replan budget and the overview budget are those at S.
Isolation (item 4): C0-C2 dispatch through `Guard.deployed` (deployed constants by hash, no flag set, phase D); C3 runs
in a later phase of the same process, after every C0-C2 branch, through `Guard.isolated`: the revision is active
only there (auth.relaxed sets RELAXED_ACTIVE, so any deployed gate refuses), every C3 move is checked on the true
scene first (`F52._on_truth`, the harness's own move check, under the revised planning margins and the unchanged
hand geometry and carry bound) and a rejection stops the branch. No branch issues, binds or presents a token; the
live registry is ended before branching; the pilot runner compares its digest before and after the phases (F5). The process exits after the C3 phase."""
import contextlib
import copy
import math
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
P2 = HERE.parent / "p2"
for p in (HERE.parent, P2, HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import numpy as np  # noqa: E402

import att2p2_auth as auth  # noqa: E402
import att2p2_deferred as DF  # noqa: E402
import att2p2_probe as P  # noqa: E402
import att2p2_reference as R  # noqa: E402
import d2_outcome as O  # noqa: E402

REPEATS = (1, 2, 3)
D_KINDS = ("C0", "C1", "C2")
ELIGIBLE = {"clearance": ("gap", "BODY_GAP_M"), "joint_margin": ("margin", "CHAIN_MARGIN_RAD")}   # d2_margin_audit: planning-only


class SafetyRejection(Exception):
    """The isolated harness's true-scene check refused a C3 move before dispatch."""


def rep_seed(task_seed, r):
    """Repeat 1 keeps S's own generator and controller state (the deployed randomness); repeats 2 and 3 reseed."""
    return None if int(r) == 1 else int(task_seed) * 1000 + 950 + int(r)


def seed_all(s, ctl):
    """numpy's and Python's global generators, torch's if loaded, and every controller's `seed` attribute (the
    policy request seed is seed + the policy-start counter). Rendering is not controlled by any seed (D0)."""
    np.random.seed(s)
    random.seed(s)
    t = sys.modules.get("torch")
    if t is not None:
        t.manual_seed(s)
    return R._seed(ctl, s)


# ------------------------------------------------------------------ capture of the deployed loop's local state
def capture_loop(B, f):
    """Read the deployed loop's locals from the caller frames at a capture (pure reads and copies)."""
    run_code, rp_code = B.W59.run.__code__, B.W58._replan.__code__
    rp = None
    while f is not None and f.f_code is not run_code:
        if f.f_code is rp_code:
            rp = f
        f = f.f_back
    if f is None:
        raise P.SafetyStop("a capture outside the deployed loop")
    L = f.f_locals
    out = {"site": "replan" if rp is not None else "terminal", "rec": copy.deepcopy(L["rec"]), "moved": sorted(int(x) for x in L["moved"]),
           "i": int(L["i"]), "tgt": [float(v) for v in L["tgt"]], "st_c": [list(map(float, s)) for s in L["st_c"]],
           "cond": L["cond"], "oracle": bool(L["oracle"]), "active": bool(L["active"]),
           "refs": {k: L[k] for k in ("obs", "sim", "t", "m", "ctl_a", "ctl_b", "switch")}}
    if rp is not None:
        q = rp.f_locals
        out["replan"] = {"p": copy.deepcopy(q["p"]), "left": int(q["left"]), "st": [list(map(float, s)) for s in q["st"]]}
    return out


class BranchStack(DF.DeferredStack):
    """The deferred stack, unchanged, plus the deployed loop's local state at each capture."""

    def _diagnose(self, m, i, st, tgt, kind, site):
        n = len(self.captures)
        super()._diagnose(m, i, st, tgt, kind, site)
        if self.in_deferred or len(self.captures) != n + 1:
            return
        cap, c0 = self.captures[-1], self._counters()
        if kind != "refused_move":                                       # the initial plan: the loop has no move state yet
            cap["loop"], cap["loop_capture_transparent"] = None, True
            return
        cap["loop"] = capture_loop(self.B, sys._getframe(1))
        cap["loop_capture_transparent"] = bool(cap["S"].digest_now() == cap["S"].hash and self._counters() == c0)
        if not cap["loop_capture_transparent"]:
            raise P.SafetyStop(f"the loop-state capture changed the deployed state at {self.key}")


# ------------------------------------------------------------------ verbatim copies of the deployed code
def replan_tail(rec, m, st, i, tgt, sim, t, p, left, F52):
    """The rest of v2_f058_worker._replan after S (S is taken inside its `m.diagnose` call)."""
    # >>> verbatim: v2_f058_worker._replan tail
    p["replan"] = {"after_moves": len(rec["moves"]), "steps": rec["steps"], "object": i, "max_moves": left, "checks": m.diagnose(i, st, tgt),
                   "harness_move_check_on_truth": F52._on_truth(sim, t, lambda hm: hm.option(i, hm.truth(), tgt))}     # the truth is read after the decision, for the record only
    rec["plans"].append(p)
    return list(p["steps"] or []) if p["action"] == "SELECT" else None
    # <<< verbatim


def stop_record(rec, m, st_c, i, tgt, sim, t, oracle, F52):
    """The deployed loop's refusal record and stop (the C0 decision when no replan queue exists)."""
    if True:
        if True:
            # >>> verbatim: v2_f059_worker.run stop
                rec["end"] = "next move not feasible in the observed scene"
                rec["refusals"].append({"after_moves": len(rec["moves"]), "object": i, "checks": m.diagnose(i, st_c, tgt),
                                        **({} if oracle else {"harness_move_check_on_truth": F52._on_truth(sim, t, lambda hm: hm.option(i, hm.truth(), tgt))})})
            # <<< verbatim


def resume(N, ctx, rec, queue, moved, st_c):
    """The deployed loop from its `while` with `fresh = False`, then its outcome record (v2_f059_worker.run).
    N: the module namespace the deployed loop resolves its globals in (the V2 worker module); ctx: the loop's locals."""
    import v2_f053_worker as W53                                        # as the deployed loop (a local import in run)
    W56, W55, F52, H, G, np = N.W56, N.W55, N.F52, N.H, N.G, N.np                             # noqa: F841
    OFFICIAL_HORIZON, MAX_VIEWS, _replan, _decided, vanish, _restore = N.OFFICIAL_HORIZON, N.MAX_VIEWS, N._replan, N._decided, N.vanish, N._restore
    sim, t, cond, m, obs = ctx["sim"], ctx["t"], ctx["cond"], ctx["m"], ctx["obs"]
    oracle, active, ctl_a, ctl_b, switch = ctx["oracle"], ctx["active"], ctx["ctl_a"], ctx["ctl_b"], ctx["switch"]

    # >>> verbatim: v2_f059_worker.run look
    def look(need=(), left=3):
        sim.new_look()
        st = None
        for s, (vo, cam) in obs.items():
            t0 = time.time()
            r, lr = vo.look(need)
            lr["seconds"] = time.time() - t0
            lr["after_event"] = rec["event"] is not None
            lr["need"] = list(need)
            lr["returned"] = r is not None
            rec["looks"][s].append(W56.record(sim, t, vo, lr))
            if s == cond and active and r is None and lr.get("uncertain") and len(rec["views"]) < MAX_VIEWS and rec["steps"] + W53.OVERVIEW_MAX_STEPS + G.PRED_STEPS_PER_MOVE * left <= OFFICIAL_HORIZON:
                sim.activate(t["objects"][need[0] if need else 0])
                steps, stop, reached = W53.goto_overview(sim)
                rec["steps"] += steps
                v = {"after_moves": len(rec["moves"]), "look": lr["index"], "steps": steps, "stop": stop, "reached": reached, "why": lr.get("why_abstain")}
                rec["views"].append(v)
                if stop:
                    rec["end"] = "monitor stop"
                    return None
                sim.new_look()
                vo.retry()
                t0 = time.time()
                r, lr = vo.look(need)
                lr.update({"seconds": time.time() - t0, "after_event": rec["event"] is not None, "after_overview": True, "need": list(need), "returned": r is not None})
                rec["looks"][s].append(W56.record(sim, t, vo, lr))
                v["resolved"] = r is not None
            if s == cond:
                st = None if r is None else tuple((x, y, yaw, 0) for x, y, yaw in r)
        return st
    # <<< verbatim
    fresh = False
    if True:
        # >>> verbatim: v2_f059_worker.run loop
        while queue and "end" not in rec:
            s = queue.pop(0)
            i, tgt = s["object"], s["target"]
            if not fresh:
                st = look(need=(i,), left=len(queue) + 1)
                if oracle:
                    if (rec["event"] or {}).get("task_object_vanished") == t["objects"][i]:
                        rec["end"] = "scripted execution stopped: the object to move has been taken away"
                        break
                    st_c = m.observe()
                    F52._obstacles(m, sim, t, None)
                elif st is None:
                    rec.setdefault("end", "perception abstain")
                    break
                else:
                    st_c = st
                    F52._obstacles(m, sim, t, obs[cond][0])
            cid = s["candidate"] if fresh else m.option(i, st_c, tgt)
            fresh = False
            if cid is None:
                queue = _replan(rec, m, st_c, i, tgt, sim, t)                 # F058
                if queue is not None:                                         # F058
                    continue                                                  # F058
                rec["end"] = "next move not feasible in the observed scene"
                rec["refusals"].append({"after_moves": len(rec["moves"]), "object": i, "checks": m.diagnose(i, st_c, tgt),
                                        **({} if oracle else {"harness_move_check_on_truth": F52._on_truth(sim, t, lambda hm: hm.option(i, hm.truth(), tgt))})})
                break
            true = {o: sim.true_pose(o)[0][:2] for o in W55._everything(sim, t)}
            aimed = min(true, key=lambda o: float(np.hypot(st_c[i][0] - true[o][0], st_c[i][1] - true[o][1])))
            miss = float(np.hypot(st_c[i][0] - true[t["objects"][i]][0], st_c[i][1] - true[t["objects"][i]][1]))
            decided = None if oracle else _decided(obs[cond][0], i)
            mv = H.move(sim, m, i, st_c[i], tgt, cid, ctl_a, ctl_b, switch, mode="propagate", level="L0")
            mv.update({"buffer": s["buffer"], "harness_aimed_at": aimed, "wrong_object": bool(aimed != t["objects"][i]), "harness_aim_error_m": miss, "decided_on": decided})
            rec["moves"].append(mv)
            rec["steps"] += mv["steps"]
            moved.add(i)
            for vo, _ in obs.values():
                if hasattr(vo, "unverified"):
                    vo.note_move(i, tgt, grasped=bool(mv["grasped"]), released=bool(mv["complete"]))
                else:
                    vo.note_move(i, tgt)
            if mv["stop"]:
                rec["end"] = "monitor stop"
            elif not mv["grasped"]:
                rec["end"] = "no grasp"
            elif t.get("event") and rec["event"] is None and len(rec["moves"]) == W55.EVENT_AFTER_MOVES and queue:
                rec["event"] = vanish(sim, t, moved, queue) if t["event"]["kind"] == "vanish" else W55.event(sim, t, moved, queue)
        # <<< verbatim
    return epilogue(N, ctx, rec)


def epilogue(N, ctx, rec):
    """The deployed loop's outcome record (also after a C3 safety rejection, with rec['end'] already set)."""
    G, OFFICIAL_HORIZON, _restore = N.G, N.OFFICIAL_HORIZON, N._restore
    sim, t, obs = ctx["sim"], ctx["t"], ctx["obs"]
    # >>> verbatim: v2_f059_worker.run epilogue
    _restore(sim)
    sim.set_geometry(None)
    hm = G.UModel(sim, t, G.Observer(sim, t, "L0"))                     # harness: the outcome is scored on the true scene with the simulator's geometry
    truth = hm.truth()
    rec["goals_met"] = [hm.satisfied(i, truth) for i in range(hm.n)]
    if "end" not in rec:
        rec["end"] = "complete" if all(rec["goals_met"]) else "plan executed, goals not met"
    rec["complete"] = bool(rec["end"] == "complete")
    rec["within_official_horizon"] = bool(rec["complete"] and rec["steps"] <= OFFICIAL_HORIZON)
    for s, (vo, cam) in obs.items():
        rec["frames"][s] = cam.frames_taken
    return rec
    # <<< verbatim


# ------------------------------------------------------------------ the revision (C3) and the executors
def eligible_revision(blocking, tau, defs):
    """F060 `_setting` values for the eligible part of the frozen P_relax delta (d2_margin_audit): BODY_GAP_M - tau
    when clearance blocks, CHAIN_MARGIN_RAD - delta when the joint margin blocks. FINGER_REACH_M, HAND_HALF_M and
    MIN_TRANSPORT_M are never changed. Empty when nothing eligible blocks."""
    names = sorted({n for b in (blocking or []) for n in defs["delta"]["bound_names"].get(b, [])})
    dep, out = defs["deployed_bounds"], {}
    if "clearance" in names:
        out["gap"] = float(dep["BODY_GAP_M"]) - float(tau)
    if "joint_margin" in names:
        out["margin"] = float(dep["CHAIN_MARGIN_RAD"]) - float(defs["delta"]["joint_margin_rad"])
    if any(v <= 0 for v in out.values()):
        raise P.SafetyStop(f"a revised planning margin is not positive: {out}")
    return out


def revised_bounds(defs, setting):
    b = {k: float(v) for k, v in defs["deployed_bounds"].items()}
    if "gap" in setting:
        b["BODY_GAP_M"] = setting["gap"]
    if "margin" in setting:
        b["CHAIN_MARGIN_RAD"] = setting["margin"]
    return b


@contextlib.contextmanager
def revision(B, m, setting):
    """RELAXED_ACTIVE (any deployed gate refuses) and the eligible margins changed; both restored in finally."""
    with auth.relaxed(B.bounds_get, B.bounds_put, {}), B.F60._setting(m, setting):
        yield


class Guard:
    """The only executors during the branch phases. `raw` is the deployed executor captured before any wrapper."""

    def __init__(self, B, defs, t, raw):
        self.B, self.defs, self.t, self.raw = B, defs, t, raw
        self.frozen = auth.bounds_hash(defs["deployed_bounds"])
        self.phase, self.expected, self.log, self.moves = None, None, [], []

    def _others(self, sim, i, before):
        after = self.B.truth(sim, self.t)
        name = self.t["objects"][int(i)]
        return max([math.hypot(after[o][0] - before[o][0], after[o][1] - before[o][1]) for o in before if o != name] or [0.0])

    def _dispatch(self, sim, m, i, est, tgt, cid, *a, **kw):
        before = self.B.truth(sim, self.t)
        mv = self.raw(sim, m, i, est, tgt, cid, *a, **kw)
        d = self._others(sim, i, before)
        self.moves.append({"phase": self.phase, "object": int(i), "others_moved_m": d, "stop": mv.get("stop"), "steps": int(mv.get("steps", 0))})
        return mv

    def deployed(self, sim, m, i, est, tgt, cid, *a, **kw):
        why = ("not in the deployed-constraint phase" if self.phase != "D" else
               "a diagnostic or relaxed context is active" if any(auth.FLAGS.values()) else
               "bound constants differ from the frozen deployed values" if auth.bounds_hash(self.B.bounds_get()) != self.frozen else None)
        self.log.append({"executor": "deployed", "phase": self.phase, "refused": why})
        if why:
            raise P.SafetyStop(f"deployed-constraint dispatch refused: {why}")
        return self._dispatch(sim, m, i, est, tgt, cid, *a, **kw)

    def isolated(self, sim, m, i, est, tgt, cid, *a, **kw):
        why = ("not in the isolated C3 phase" if self.phase != "C3" else
               "the relaxed context is not active" if not auth.FLAGS["RELAXED_ACTIVE"] or auth.FLAGS["DIAGNOSTIC_ACTIVE"] else
               "bound constants differ from the authorized revision" if auth.bounds_hash(self.B.bounds_get()) != self.expected else None)
        if why:
            self.log.append({"executor": "isolated", "phase": self.phase, "refused": why})
            raise P.SafetyStop(f"isolated dispatch refused: {why}")
        t, F52 = self.t, self.B.F52
        ok = F52._on_truth(sim, t, lambda hm: only(hm, i, cid).option(i, hm.truth(), tgt))
        cur = self.B.bounds_get()
        self.B.bounds_put({k: float(v) for k, v in self.defs["deployed_bounds"].items()})
        try:                                                           # descriptive: would the deployed margins allow it on the true scene?
            ok_deployed = F52._on_truth(sim, t, lambda hm: only(hm, i, cid).option(i, hm.truth(), tgt))
        finally:
            self.B.bounds_put(cur)
        if auth.bounds_hash(self.B.bounds_get()) != self.expected:
            raise P.SafetyStop("the revision was not restored after the deployed-margin truth check")
        self.log.append({"executor": "isolated", "phase": self.phase, "object": int(i), "candidate": cid, "truth_check": ok, "truth_check_deployed_margins": ok_deployed})
        if ok is None or ok != cid:
            raise SafetyRejection(f"object {int(i)}: candidate {cid} does not pass the true-scene check")
        return self._dispatch(sim, m, i, est, tgt, cid, *a, **kw)


def only(hm, i, cid):
    """The harness model `F52._on_truth` builds for one call, restricted to the dispatched candidate of object i, so
    that `option` checks exactly that candidate (review R164-1). The model is fresh per call; nothing shared changes."""
    hm.cands[i] = [c for c in hm.cands[i] if c["id"] == cid]
    return hm


# ------------------------------------------------------------------ one branch run
class Env:
    """Everything one refusal's branches share. `N`: the deployed loop's module namespace; `stack`: the BranchStack
    after its deferred phase; `k`: the capture index; `trace`: its diagnosed trace; `ctl`: the controllers."""

    def __init__(self, B, N, stack, k, trace, task, defs, ctl, raw_move, goal_fn=O.goals):
        self.B, self.N, self.stack, self.k, self.trace, self.task, self.defs, self.ctl = B, N, stack, k, trace, task, defs, ctl
        self.goal_fn = goal_fn
        self.cap = stack.captures[k]
        self.L = self.cap["loop"]
        self.S = self.cap["S"]
        self.S.contacts = trace["privileged"]["contacts_at_S"]
        self.at = trace["privileged"]["truth_at_S"]
        self.tau = float(defs["tau_m"][stack.level])
        self.goals_S = goal_fn(task, self.at)
        self.guard = Guard(B, defs, task, raw_move)
        self.start_digest = {}                                          # repeat -> the digest at the decision point
        self.order = []

    def restore(self, why):
        good, chk = R._check(self.B, self.S, self.L["refs"]["sim"], self.task, self.at)
        if not good:
            raise P.SafetyStop(f"restore of S failed before {why}: {chk}"[:500])
        return chk


def _left(N, rec):
    return int(min(N.G.MAX_MOVES, (N.OFFICIAL_HORIZON - rec["steps"]) // N.G.PRED_STEPS_PER_MOVE))   # _replan's rule


def decide(env, kind, rec, st_c, setting=None):
    """The one-time intervention. Returns (decision record, queue or None)."""
    N, L = env.N, env.L
    m, sim, t, i, tgt = L["refs"]["m"], L["refs"]["sim"], L["refs"]["t"], L["i"], tuple(L["tgt"])
    left = _left(N, rec)
    if left < 1:
        return {"available": False, "why": "no move left in the horizon", "left": left}, None
    d = {"left": left}
    if kind == "C1":
        plan = N.G.make_plan(m, "nominal", st_c, max_moves=left)
    elif kind == "C2":
        vo = L["refs"]["obs"][L["cond"]][0]
        need = tuple(env.trace["runtime"]["need"])
        sim.new_look()
        x, st2 = env.stack._look(m, need, vo)                         # the probe chain's P_look code, unchanged
        d["look"] = x
        if st2 is None:
            return {**d, "available": False, "why": "the fresh look returned no state: " + str(x.get("why"))}, None
        plan = N.G.make_plan(m, "nominal", st2, max_moves=left)
    elif kind == "C3":
        d["revision"] = dict(setting)
        plan = N.G.make_plan(m, "nominal", st_c, max_moves=left)
    else:
        raise ValueError(kind)
    d["plan"] = P.plan_summary(plan)
    d["available"] = plan.get("action") == "SELECT"
    if not d["available"]:
        d["why"] = plan.get("reason") or "no plan"
    return d, (list(plan["steps"] or []) if d["available"] else None)


def run_record(env, kind, r, s, chk, start, d, rec0, rec, executed, why_not, rejection, t0, alias=None):
    L, guard = env.L, env.guard
    cond = L["cond"]
    mine = [x for x in guard.moves if x.get("run") == (kind, r)]
    truth_end = env.B.truth(L["refs"]["sim"], env.task)
    g_end = env.goal_fn(env.task, truth_end)
    return {"branch": kind, "repeat": r, "seed": s, "restore_ok": True, "restore": chk, "start_digest": start,
            "start_digest_equal": start == env.start_digest.get(r), "decision": d, "executed": bool(executed), "not_executable_why": why_not,
            "alias_of": alias, "end": rec.get("end"), "steps": int(rec["steps"]), "within_horizon": bool(rec["steps"] <= env.N.OFFICIAL_HORIZON),
            "goals_end": g_end, "goals_S": list(env.goals_S), "goal_check_agrees": g_end == [bool(x) for x in rec.get("goals_met", g_end)],
            "moves": [{k: mv.get(k) for k in ("object", "candidate", "steps", "complete", "grasped", "stop", "xy_err_m", "wrong_object")} for mv in rec["moves"][len(rec0["moves"]):]],
            "refusals": rec["refusals"][len(rec0["refusals"]):],
            "safety": {"monitor_stop": bool(any(x["stop"] for x in mine) or any(v.get("stop") for v in rec["views"][len(rec0["views"]):]) or rec.get("end") == "monitor stop"),
                       "safety_rejection": rejection,
                       "disturbed_max_m": max([x["others_moved_m"] for x in mine] or [0.0]),
                       "disturbed": any(x["others_moved_m"] > float(env.B.F60.DISTURBED_M) for x in mine)},
            "cost": {"steps": int(rec["steps"] - rec0["steps"]), "moves": len(rec["moves"]) - len(rec0["moves"]),
                     "looks": len(rec["looks"].get(cond, [])) - len(rec0["looks"].get(cond, [])) + (1 if kind == "C2" else 0),
                     "overviews": len(rec["views"]) - len(rec0["views"]), "seconds": time.time() - t0},
            "infrastructure": None}


def branch(env, kind, r, setting=None, record_actions=None):
    """One branch run of one repeat from S. Returns its record. `record_actions(start)`/`(stop)` optional hooks."""
    B, N, L = env.B, env.N, env.L
    sim, t, m = L["refs"]["sim"], L["refs"]["t"], L["refs"]["m"]
    if kind in D_KINDS and env.guard.phase != "D":
        raise P.SafetyStop(f"{kind} outside the deployed-constraint phase (phase {env.guard.phase})")
    if kind == "C3" and env.guard.phase != "C3":
        raise P.SafetyStop("C3 outside the isolated phase")
    env.order.append((env.guard.phase, kind, r))
    t0 = time.time()
    chk = env.restore(f"{kind} repeat {r}")
    s = rep_seed(env.task["seed"], r)
    if s is not None:
        seed_all(s, env.ctl)
    rec0, rec, moved = copy.deepcopy(L["rec"]), copy.deepcopy(L["rec"]), set(L["moved"])
    i, tgt, st_c = L["i"], tuple(L["tgt"]), tuple(tuple(x) for x in L["st_c"])
    if L["site"] == "replan":
        rp = L["replan"]
        dep = replan_tail(rec, m, tuple(tuple(x) for x in rp["st"]), i, tgt, sim, t, copy.deepcopy(rp["p"]), rp["left"], N.F52)
    else:
        dep = None
    start = env.S.digest_now()
    env.start_digest.setdefault(r, start)                             # the repeat's first branch (C0) sets the reference
    ctx = {"sim": sim, "t": t, "m": m, "obs": L["refs"]["obs"], "cond": L["cond"], "oracle": L["oracle"], "active": L["active"],
           "ctl_a": L["refs"]["ctl_a"], "ctl_b": L["refs"]["ctl_b"], "switch": L["refs"]["switch"]}
    n_moves = len(env.guard.moves)

    def tag():
        for x in env.guard.moves[n_moves:]:
            x["run"] = (kind, r)
    if kind == "C0":
        d = {"available": True, "plan": None if dep is None else {"queue_signature": auth.canonical(dep)}, "deployed": "continue" if dep is not None else "stop"}
        if record_actions:
            record_actions("start")
        try:
            if dep is None:                                             # no replan queue: the loop's refusal record and stop
                stop_record(rec, m, st_c, i, tgt, sim, t, L["oracle"], N.F52)
                epilogue(N, ctx, rec)
            else:
                resume(N, ctx, rec, dep, moved, st_c)
        finally:
            if record_actions:
                record_actions("stop")
            tag()
        return run_record(env, kind, r, s, chk, start, d, rec0, rec, True, None, None, t0)
    rec.pop("end", None)                                               # an intervention replaces the deployed decision to stop
    ctxm = revision(B, m, setting) if kind == "C3" else contextlib.nullcontext()
    rejection, why_not, executed = None, None, False
    with ctxm:
        if kind == "C3":
            env.guard.expected = auth.bounds_hash(revised_bounds(env.defs, setting))
            if auth.bounds_hash(B.bounds_get()) != env.guard.expected:
                raise P.SafetyStop("the C3 revision is not the authorized one")
        d, q = decide(env, kind, rec, st_c, setting)
        if q is not None:
            executed = True
            try:
                resume(N, ctx, rec, q, moved, st_c)
            except SafetyRejection as e:
                rejection = {"move": len(rec["moves"]) - len(rec0["moves"]), "why": str(e)}
                if rejection["move"] == 0:
                    executed, why_not = False, "safety rejection before the first move"
                rec["end"] = "safety rejection by the isolated harness"
                epilogue(N, ctx, rec)
            finally:
                tag()
        else:
            rec["end"] = "intervention not available"
            epilogue(N, ctx, rec)
    if kind == "C3" and auth.bounds_hash(B.bounds_get()) != env.guard.frozen:
        raise P.SafetyStop("bound constants not restored after the C3 branch")
    return run_record(env, kind, r, s, chk, start, d, rec0, rec, executed, why_not, rejection, t0)


@contextlib.contextmanager
def authority_watch():
    """During the branch phases no token may be issued, bound or presented: every entry point of the deployed
    authorization layer raises SafetyStop and is counted. Restored in finally."""
    calls, held = [], (auth.issue, auth.bind, auth.gate, auth.Registry.mint, auth.Registry.gate)

    def stop(name):
        def f(*a, **kw):
            calls.append(name)
            raise P.SafetyStop(f"authorization entry point {name} reached during the branch phases")
        return f
    auth.issue, auth.bind, auth.gate = stop("issue"), stop("bind"), stop("gate")
    auth.Registry.mint, auth.Registry.gate = stop("Registry.mint"), stop("Registry.gate")
    try:
        yield calls
    finally:
        auth.issue, auth.bind, auth.gate, auth.Registry.mint, auth.Registry.gate = held


class ReplayRecorder:
    """Instance-level `sim.step` tap: each step's action, the physics digest before it and after it. A pre-step digest
    that differs from the previous post-step digest (or, for the first step, from the digest at the branch start)
    marks a state change made outside `step` (an environment event, a reset): an action replay can be compared with
    the recording only up to the first such change. Removed by `undo`, which keeps any tap installed below it."""

    def __init__(self, sim, digest):
        self.sim, self.actions, self.digests, self.breaks = sim, [], [], []
        last = [digest(sim)]
        step0, own = sim.step, sim.__dict__.get("step")

        def step(a, *x, **kw):
            if digest(sim) != last[0]:
                self.breaks.append(len(self.actions))
            out = step0(a, *x, **kw)
            self.actions.append([float(v) for v in a])
            last[0] = digest(sim)
            self.digests.append(last[0])
            return out
        sim.step = step

        def undo():
            if sim.__dict__.get("step") is step:
                if own is None:
                    del sim.step
                else:
                    sim.step = own
        self.undo = undo


class ActionReplay:
    """Recorded-action replay of C0 repeat 1 from S (item 5). The branch's actions and per-step physics digests are
    recorded while it runs (`ReplayRecorder`); then S is restored and the actions up to the first state change made
    outside `step` are replayed by DeferredStack._branch (DF replay phase; backend replay_step/step_fields). Identical
    digests show the branch infrastructure's physical determinism. They say nothing about rendering or policy
    determinism, which an autonomous rerun under native rendering does not have (D0; attempt 4 T vs U1)."""

    def __init__(self, B, sim):
        self.B, self.sim, self.rec, self.actions, self.digests, self.breaks = B, sim, None, [], [], []

    def hook(self, what):
        if what == "start":
            self.rec = ReplayRecorder(self.sim, self.B.physics_digest)
        else:
            self.rec.undo()
            self.actions, self.digests, self.breaks = list(self.rec.actions), list(self.rec.digests), list(self.rec.breaks)

    def check(self, env):
        n = self.breaks[0] if self.breaks else len(self.actions)
        base = {"steps_recorded": len(self.actions), "steps_comparable": n, "state_changes_outside_step_at": self.breaks[:20]}
        if not n:
            why = ("C0 repeat 1 stepped the simulator 0 times (a terminal refusal stops at S)" if not self.actions
                   else "the state changed outside `step` before the first step")
            return {**base, "exercised": False, "why": why}
        env.restore("the recorded-action replay")
        out = env.stack._branch(self.sim, self.actions[:n], env.S)
        first = DF.first_index([row.get("mj") for row in out["rows"]], self.digests[:n])
        return {**base, "exercised": True, "steps": n, "identical": first is None, "first_differing_step": first}


def queue_signature(run):
    d = run["decision"]
    if run["branch"] == "C0":
        return ("C0", (d.get("plan") or {}).get("queue_signature"), d.get("deployed"))
    return (None, (d.get("plan") or {}).get("signature"), "plan") if d.get("available") else None


def not_run(kind, r, why):
    return {"branch": kind, "repeat": r, "not_run": why, "decision": None, "executed": None}


def phases(env, c3_setting, replay=None, can_start=None):
    """All branches of one refusal: phase D (C0, C1, C2 per repeat, behaviourally identical decisions not executed
    twice), then phase C3 (isolated), then no executor at all. `replay` is the optional recorded-action replay check
    of C0 repeat 1 (physical determinism of the branch infrastructure). `can_start(group)` (group "D1".."D3", "C3")
    is asked before each matched group; a group it refuses, and every later one, is recorded as not run, never cut
    part-way. The state is restored to S at the end, also after an exception."""
    B = env.B
    held = B.H.move
    runs, out = {}, {"aliases": {}, "replay": None, "not_run_groups": []}
    stopped, finished = None, False
    try:
        env.guard.phase = "D"
        B.H.move = env.guard.deployed
        for r in REPEATS:
            if stopped is None and can_start and not can_start(f"D{r}"):
                stopped = f"budget reserve before group D{r}"
            if stopped:
                out["not_run_groups"].append(f"D{r}")
                for kind in D_KINDS:
                    runs[(kind, r)] = not_run(kind, r, stopped)
                continue
            sigs = {}
            for kind in D_KINDS:
                if kind != "C0":                                       # decide first; an identical decision is not executed again
                    probe = _decision_only(env, kind, r)
                    sig = (None, (probe.get("plan") or {}).get("signature"), "plan") if probe.get("available") else None
                    same = next((k for k, v in sigs.items() if v is not None and sig is not None and v[1] == sig[1]), None) if probe.get("start_digest_equal") else None
                    if same is not None:
                        runs[(kind, r)] = {**runs[(same, r)], "branch": kind, "alias_of": same, "decision": probe}
                        continue
                rec_hook = replay.hook if (replay and kind == "C0" and r == 1) else None
                run = branch(env, kind, r, record_actions=rec_hook)
                runs[(kind, r)] = run
                sigs[kind] = queue_signature(run)
            if replay and r == 1:
                out["replay"] = replay.check(env)
        env.guard.phase = "C3"
        B.H.move = env.guard.isolated
        if stopped is None and c3_setting and can_start and not can_start("C3"):
            stopped = "budget reserve before group C3"
        if stopped:
            out["not_run_groups"].append("C3")
        for r in REPEATS:
            if stopped:
                runs[("C3", r)] = not_run("C3", r, stopped)
            elif c3_setting:
                runs[("C3", r)] = branch(env, "C3", r, setting=c3_setting)
            else:
                runs[("C3", r)] = {"branch": "C3", "repeat": r, "decision": {"available": False, "why": "no eligible revision (only ineligible bounds block)"},
                                   "executed": False, "restore_ok": True, "start_digest_equal": True}
        finished = True
    finally:
        env.guard.phase = "done"
        B.H.move = held
        try:
            env.restore("the end of the branch phases")
        except P.SafetyStop:
            if finished:                                               # after an exception, that exception propagates
                raise
    for (kind, r), run in runs.items():
        if run.get("alias_of"):
            out["aliases"].setdefault(kind, set()).add(run["alias_of"])
    out["aliases"] = {k: sorted(v)[0] for k, v in out["aliases"].items() if len(v) == 1 and all(runs[(k, r)].get("alias_of") for r in REPEATS)}
    out["runs"] = {b: {r: runs[(b, r)] for r in REPEATS} for b in O.BRANCHES}
    out["order"] = env.order
    return out


def _decision_only(env, kind, r):
    """Restore, seed, the common tail, and the decision (no execution), to detect a decision identical to one already
    executed in this repeat. Restored again by the next branch."""
    L, N = env.L, env.N
    env.restore(f"{kind} decision check, repeat {r}")
    s = rep_seed(env.task["seed"], r)
    if s is not None:
        seed_all(s, env.ctl)
    rec = copy.deepcopy(L["rec"])
    m, sim, t, i, tgt = L["refs"]["m"], L["refs"]["sim"], L["refs"]["t"], L["i"], tuple(L["tgt"])
    if L["site"] == "replan":
        rp = L["replan"]
        replan_tail(rec, m, tuple(tuple(x) for x in rp["st"]), i, tgt, sim, t, copy.deepcopy(rp["p"]), rp["left"], N.F52)
    rec.pop("end", None)
    start = env.S.digest_now()
    d, _ = decide(env, kind, rec, tuple(tuple(x) for x in L["st_c"]))
    d["start_digest_equal"] = start == env.start_digest.get(r)         # review R164-8: an alias needs the matched start
    return d
