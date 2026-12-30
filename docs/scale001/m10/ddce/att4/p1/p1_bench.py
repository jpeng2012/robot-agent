"""ATT4-P1 bench: are two hand-written actions, an arm retreat (A) and a held partial opening (B), executable and useful?
A FEASIBILITY test of human-written code. Not autonomous acquisition, no agent, no API call. Every command that starts a
simulator needs GO_att4_p1.json, which is used once.

  python p1_bench.py status | jobs | go-template        CPU only
  python p1_bench.py launch                              the whole bench, once, in the order below (needs the GO)

Steps (one worker; a later step starts only if the gate before it allows it):
  a1  opening bench, scripted arm    3 objects x 3 openings x 8 scenes, one object alone  -> controller, grasp, transport, placement
  a2  the same with the frozen policy -> compatibility with the learned skill
  m   matched refusals: D03, U10 (posture), D04, D08 (opening), D13 (negative control). From one restored state S and
      three repeats: C0, the five library arms, K_HS, K_HX (P1b's own code, unchanged), LK (a fresh look and the unchanged
      planner: RT without the retreat), RT (retreat, then exactly LK), and PA (opening-aware planning and dispatch) only if a1 and a2 passed.

Reuse: P1b's worker, references, branch phases, controls and adjudicated records (imported unchanged; the P1b modules are
pointed at this bench's directory for the life of a worker, as p1b_d09.py did), F049's single-object loop, D2's `resume`."""
import contextlib
import copy
import hashlib
import json
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ATT4 = HERE.parent
P1B = ATT4.parent / "att3" / "p1b"
for _p in (ATT4.parent / "att3" / "p1a", P1B, ATT4 / "hand_model", HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import p1b_pilot as PI  # noqa: E402

ROOT = PI.ROOT
EXPERIMENT = "ATT4-P1"
GO, PROTOCOL, CONTRACTS = HERE / "GO_att4_p1.json", HERE / "ATT4_P1_PROTOCOL.md", HERE / "ATT4_P1_SAFETY_CONTRACTS.md"
OUT = ROOT / "out/att4_p1"
CAP_H_MAX, WORKERS = 2.0, 1
CODE = ["docs/scale001/m10/ddce/att4/p1/p1_actions.py", "docs/scale001/m10/ddce/att4/p1/p1_bench.py", "docs/scale001/m10/ddce/att4/p1/p1_kin.py", "docs/scale001/m10/ddce/att4/p1/p1_record.py",
        "docs/scale001/m10/ddce/att4/hand_model/hm.py", "tests/test_m10_att4_p1.py"]
TESTS = ("tests/test_m10_att4_p1.py", "tests/test_m10_att3_p1b_host_v2.py")
REFERENCE_STAGE = ROOT / "out/att3p1b_att2"                              # P1b's sealed references of the development refusals (read only)

OBJECTS = ("ice_cube_l", "ice_cube_s", "cookie_dough")                  # widest box, a small box, the round one
OPENINGS = ("full", "wide", "tight")                                    # deployed 40 mm; object + 10 mm; object + 7 mm a side
VIEWS = {"a1": ("offset",), "a2": ("open", "true")}                     # the finger reading a controller is shown at a partial opening (p1_actions.Limiter.view)
FIRST_SEED, N_SCENES, MAX_TRIED = 431000, 8, 24                         # unused split; the first 8 seeds whose reset is valid
AIM_ERROR_M = (0.0, 0.005, -0.005, 0.0, 0.005, -0.005, 0.0, 0.0)        # per scene, along the closing axis: 5 mm is the 95th percentile of the position estimate's error
CASES = {"D03": "similar_cycle_571111@nominal", "U10": "distinct_crowded_560204@clean", "D04": "distinct_crowded_570205@clean",
         "D08": "similar_crowded_561200@clean", "D13": "similar_crowded_571204@clean"}
EXPECT = {"D03": "RT", "U10": "RT", "D04": "PA", "D08": "PA", "D13": None}   # registered before the run
STEP_OF = ("a1", "a2", "m")
TIMEOUT_S = {"a1": 900, "a2": 1200, "m": 1800}
START_S = {"a1": 450, "a2": 600, "m": 1400}                             # cap needed to start a job; m: P1b's 450 s group reserve, the slowest measured case (490 s) and room for the added arms
MAX_DROP, MAX_DROP_OBJECT = 0.20, 2                                     # gate: largest accepted loss of complete moves against the full opening: overall, and of 8 per object
END_MARGIN_S = 60
GRACE_S = 35                                                            # inside a job's limit: time to write its records after it is told to stop, before it is ended
POLICY = "9f8da81d"                                                     # joint_s1000; the full hash is the ATT2 definitions' `checkpoint` entry
INHIBITOR = "att4_p1"                                                   # systemd-inhibit --who=att4_p1 ... p1_bench.py launch
GPU_FREE_MB, GPU_WAIT_S, SAMPLE_S = 500, 600, 5


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def impl_hashes():
    return {**PI.impl_hashes(), **{c: sha(ROOT / c) for c in CODE}}


# ------------------------------------------------------------------ jobs and authorization
def jobs():
    out = [{"job": k, "step": s, "object": o} for k, (s, o) in enumerate((s, o) for s in ("a1", "a2") for o in OBJECTS)]
    li = {e["key"]: e["list_index"] for v in PI.panels()["panels"].values() for e in v}
    return out + [{"job": len(out) + k, "step": "m", "case": c, "key": key, "list_index": li[key]} for k, (c, key) in enumerate(CASES.items())]


def go_check(worker=False):
    """Why nothing may run. Its own GO: no P1b, Q0 or IQ record is accepted."""
    if not GO.exists():
        return {"ok": False, "why": [f"no {GO.name}: ATT4-P1 is not authorized to run"]}
    g, why = json.loads(GO.read_text()), []
    if g.get("experiment") != EXPERIMENT:
        why.append("not an ATT4-P1 record")
    for name, f in (("protocol_sha256", PROTOCOL), ("contracts_sha256", CONTRACTS)):
        if not f.exists() or g.get(name) != sha(f):
            why.append(f"{f.name} differs from the authorized one")
    if g.get("sha256") != impl_hashes():
        why.append("code differs from the authorized hashes")
    if set(g.get("contracts_approved") or []) != {"R", "A"}:
        why.append("the GO must name the approved safety contracts R and A")
    cap = g.get("hard_cap_gpu_worker_hours")
    if not isinstance(cap, (int, float)) or isinstance(cap, bool) or not 0 < cap <= CAP_H_MAX:
        why.append(f"no valid GPU cap (0 < cap <= {CAP_H_MAX})")
    if g.get("workers") != WORKERS or g.get("api_usd") != 0:
        why.append("exactly one worker and no paid call")
    run = json.loads((OUT / "RUN.json").read_text()) if (OUT / "RUN.json").exists() else None
    if worker:
        if not run or run.get("finished") or run.get("go_sha256") != sha(GO):
            why.append("no run in progress under this GO")
    elif run:
        why.append("the bench was already started: a GO is used once")
    return {"ok": not why, "why": why, "cap_h": cap, "go_sha256": sha(GO)}


def go_template():
    return {"experiment": EXPERIMENT, "hard_cap_gpu_worker_hours": CAP_H_MAX, "workers": WORKERS, "api_usd": 0, "contracts_approved": ["R", "A"],
            "protocol_sha256": sha(PROTOCOL), "contracts_sha256": sha(CONTRACTS), "sha256": impl_hashes()}


# ------------------------------------------------------------------ steps a1 and a2: one object alone
def cells(step):
    """(opening, view) in the order run: the deployed opening has no view."""
    return [("full", None)] + [(o, v) for o in OPENINGS[1:] for v in VIEWS[step]]


def episode(sim, G, H, move_at, opening_for, obj, seed, k, opening, view, ctl, scene_for):
    """One pick-and-place from the scene's own reset, the object's pose known up to the registered aim error."""
    import numpy as np
    import p1_actions as AC
    scene = scene_for(seed, obj)
    rec = {"object": obj, "seed": seed, "scene": k, "opening": opening, "view": view, "valid": False}
    if scene["destination"] is None:
        return rec
    AC.MARKS["phase"] = "reset"
    r0 = sim.reset_task(scene)
    AC.MARKS["phase"] = None
    rec.update({"valid": bool(r0["valid"]), "reset_hash": r0["state_hash"]})
    if not rec["valid"]:
        return rec
    t = {"seed": seed, "objects": [obj], "yaw": [scene["cube_yaw"]], "dest": [scene["destination"]], "kind": "single"}
    m = G.UModel(sim, t, G.Observer(sim, t, "L0"))
    st, tgt = m.observe(), m.goal[0]
    cid = m.option(0, st, tgt)                                          # the deployed check chooses the grasp, on the exact pose: the same for every opening
    if cid is None:
        return {**rec, "valid": False, "why": "the deployed check has no grasp for this scene"}
    c = next(x for x in m.cands[0] if x["id"] == cid)
    _, gR = m._hand(0, st[0], c)
    u = (gR @ sim.close_hand)[:2]
    e = AIM_ERROR_M[k] * u / np.linalg.norm(u)
    est = (st[0][0] + float(e[0]), st[0][1] + float(e[1]), *st[0][2:])
    half = float(max(sim.half[obj][:2]))
    w = None if opening == "full" else opening_for(half, 0.010 if opening == "wide" else 0.007)
    ca, cb, sw = ctl
    ca.seed = seed * 100
    if hasattr(ca, "cnt"):
        ca.cnt["n"] = 0
    mv = move_at(sim, w, H.move, m, 0, est, tgt, c["id"], ca, cb, sw, mode="propagate", level="L0", **({} if w is None else {"view": view}))
    return {**rec, "w_m": w, "half_m": half, "aim_error_m": AIM_ERROR_M[k], "move": mv, "stage": stage_reached(mv)}


ORDER = ("none", "controller", "grasp", "transport", "complete")


def stage_reached(mv):
    """The last level a move reached. controller: the opening was reached and held; grasp: stable closure; transport: carried to
    the destination; complete: placed, released, stable, hand clear."""
    b = mv.get("skill_b") or {}
    if mv.get("skill_a") is None:
        return "none"
    if not mv.get("grasped"):
        return "controller"
    if mv.get("complete"):
        return "complete"
    return "grasp" if (b.get("reason") or "").startswith(("1 ", "2 ")) or b.get("stop") else "transport"


def contract_stop(mv):
    return bool(((mv.get("aperture") or {}).get("stop") or "").startswith("contract"))


def policy_sha256():
    import p1a_pilot as PP
    h = PP.RUN.DEFS["checkpoint"]["model_safetensors_sha256"]
    if not h.startswith(POLICY):
        raise SystemExit("the definitions name another checkpoint")
    return h


@contextlib.contextmanager
def recording(tag):
    """For the life of a worker: the passive recorder, and the check of the checkpoint the policy server was started with."""
    import p1_actions as AC
    import p1_record as RC
    import v2_f028_worker as W28
    import v2_f037_worker as W37
    import v2_f045_worker as W45

    def note(x):
        with open(OUT / "policy_checkpoints.jsonl", "a") as f:
            f.write(json.dumps({"worker": tag, **x}) + "\n")
    undo = RC.checked_policy(W37.Client, policy_sha256(), note)
    rec = RC.Recorder(OUT / "paths", tag, AC.MARKS).install(W28.Sim, W45.CounterSim)

    def ended(*a):
        raise SystemExit(143)
    signal.signal(signal.SIGTERM, ended)                                # told to stop at its limit: leave through `finally`, so the recorder writes what it holds
    try:
        yield rec
    finally:
        rec.close()
        undo()


def opening_worker(step, obj, job, rec=None):
    import p1_actions as AC
    import v2_f046_worker as M46
    import v2_f049_worker as H
    out = OUT / f"w{job:02d}_{step}.jsonl"
    sim = H.CamSim([obj])
    ca, cb, sw, pol = H._controllers(str(out), step == "a1")
    k = tried = 0
    try:
        with open(out, "a") as f:
            while k < N_SCENES and tried < MAX_TRIED:
                seed, tried, ok = FIRST_SEED + tried, tried + 1, True
                for opening, view in cells(step):                       # one scene: every cell from the same reset
                    if rec is not None:
                        rec.source = lambda k=k, seed=seed, o=opening, v=view: f"{step}|{obj}|{seed}|{k}|{o}|{v}"
                    r = episode(sim, H.G, H, AC.move_at, AC.opening_for, obj, seed, k, opening, view, (ca, cb, sw), M46.scene_for)
                    f.write(json.dumps({"step": step, **r}, default=float) + "\n")
                    f.flush()
                    if not r["valid"]:                                  # decided by the reset and the deployed check, before any arm
                        ok = False
                        break
                k += ok
    finally:
        if pol is not None:
            pol.close()


def gate_opening(rows, step):
    """Per partial opening: may it go on, and with which view? Complete moves lost against the full opening on the same
    scenes (overall and per object), contract stops, and evidence for every planned cell. Pure."""
    by = {(r["object"], r["scene"], r["opening"], r.get("view")): r for r in rows if r.get("step") == step and r.get("valid")}
    n = len(OBJECTS) * N_SCENES
    out = {"planned": n, "cells": {}, "usable": {}, "view": {}}

    def cell(o, v):
        rs = {k: r for k, r in by.items() if k[2:] == (o, v)}
        return {"n": len(rs), "complete": sum(r["stage"] == "complete" for r in rs.values()), "per_object": {x: sum(r["stage"] == "complete" for k, r in rs.items() if k[0] == x) for x in OBJECTS},
                "stages": {s: sum(r["stage"] == s for r in rs.values()) for s in ORDER}, "contract_stops": sum(contract_stop(r["move"]) for r in rs.values())}
    C = {(o, v): cell(o, v) for o, v in cells(step)}
    full = C[("full", None)]
    out["cells"] = {f"{o}/{v}": c for (o, v), c in C.items()}
    out["bench_valid"] = bool(all(c["n"] == n for c in C.values()) and full["complete"] >= 0.8 * n)       # the full opening must itself work, or nothing can be compared
    for o in OPENINGS[1:]:
        ok = [v for v in VIEWS[step] if out["bench_valid"] and full["complete"] - C[(o, v)]["complete"] <= MAX_DROP * n and C[(o, v)]["contract_stops"] == 0
              and all(full["per_object"][x] - C[(o, v)]["per_object"][x] <= MAX_DROP_OBJECT for x in OBJECTS)]
        out["usable"][o] = bool(ok)
        out["view"][o] = max(ok, key=lambda v: (C[(o, v)]["complete"], -VIEWS[step].index(v))) if ok else None
    return out


# ------------------------------------------------------------------ step m: the two arms added to P1b's matched group
class Openings:
    """Contract A's planning side, for one planning model, inside a `with`: a move the deployed check refuses may be planned
    with a partial opening if, for one grasp candidate, all of these hold: the deployed body gap; the deployed rectangle
    with only its finger reach shortened by the finger's own displacement; the REAL collision geometry at that
    opening at least 8 mm from every neighbour on approach and retreat (estimates); the deployed joint margin.
    No constant changes: `m.option` is replaced on this model object only and put back."""

    def __init__(self, m, sides, hand=None):
        import hm
        import p1_actions as AC
        self.m, self.sides, self.hand, self.AC, self.hm = m, tuple(sorted(sides, reverse=True)), hand or hm.Hand(), AC, hm
        self.width, self.log, self.real = {}, [], {}

    def __enter__(self):
        self.had, self.option0 = vars(self.m).get("option"), self.m.option
        self.m.option = self.option
        return self

    def __exit__(self, *a):
        vars(self.m).pop("option", None)
        if self.had is not None:
            self.m.option = self.had

    @staticmethod
    def key(i, src, tgt, cid):
        return int(i), tuple(round(float(v), 6) for v in src[:3]), tuple(round(float(v), 6) for v in tgt[:3]), cid

    def _shape(self, j):
        from v2_f046_worker import SHAPE
        round_ = SHAPE.get(self.m.objs[j], "box") == "cylinder"
        r = float(self.m.rad[j])
        return ("cylinder", r) if round_ else ("box", r / math.sqrt(2))

    def solids(self, i, st):
        z = lambda j: float(self.m.rest_z[j]) - 0.8                                                            # noqa: E731
        out = [(self.m.objs[j], *self._shape(j), z(j), st[j][0], st[j][1], st[j][2]) for j in range(self.m.n) if j != i]
        return out + [("extra", "cylinder", float(r), self.AC.TALLEST_M / 2, float(x), float(y), 0.0) for x, y, r in getattr(self.m._f052, "obstacles", [])]

    def rect(self, i, centre, u, st, w):
        import numpy as np
        from v2_f046_worker import BODY_GAP_M, FINGER_REACH_M, HAND_HALF_M
        reach, v, c = FINGER_REACH_M - (self.AC.FULL_M - w), np.array([-u[1], u[0]]), np.asarray(centre[:2], float)
        nb = [(st[j][0], st[j][1], self.m.rad[j]) for j in range(self.m.n) if j != i] + [tuple(o) for o in getattr(self.m._f052, "obstacles", [])]
        for x, y, r in nb:
            d = np.array([x, y]) - c
            if np.linalg.norm(d) < self.m.rad[i] + r + BODY_GAP_M or (abs(d @ u) < reach + r and abs(d @ v) < HAND_HALF_M + r):
                return False
        return True

    def option(self, i, st, tgt, checked=True):
        import numpy as np
        import v2_f028_skill as K
        from v2_f035_skill import MIN_TRANSPORT_M
        from v2_f037_select import CHAIN_MARGIN_RAD
        cid = self.option0(i, st, tgt, checked)
        if cid is not None or not checked:
            self.width.pop(self.key(i, st[i], tgt, cid), None)          # a width kept from another scene state never outlives the deployed check
            return cid                                                  # the deployed check passes: the deployed full opening
        m, src = self.m, st[i]
        if np.hypot(tgt[0] - src[0], tgt[1] - src[1]) < MIN_TRANSPORT_M:
            return None
        kind, half = self._shape(i)
        D, solids = K.rz(tgt[2] - src[2]), None
        for side in self.sides:                                         # the widest opening that passes
            w = self.AC.opening_for(half, side)
            if w >= self.AC.FULL_M:
                continue
            for c in m.cands[i]:
                _, gR = m._hand(i, src, c)
                u = (gR @ m.sim.close_hand)[:2]
                u = u / np.linalg.norm(u)
                u2 = (D @ np.array([u[0], u[1], 0.0]))[:2]
                if not (self.rect(i, src, u, st, w) and self.rect(i, tgt, u2, st, w)):
                    continue
                solids = self.solids(i, st) if solids is None else solids
                k = (int(i), c["id"], w, tuple(float(v) for v in src[:3]), tuple(float(v) for v in tgt[:3]), repr(solids))
                real = self.real.get(k) or self.real.setdefault(k, self.hand.move((kind, half, float(m.rest_z[i]) - 0.8), src, tgt, c, w, solids))    # the planner asks the same move many times
                if min(real["approach"][0], real["retreat"][0]) < self.AC.A["real_clear_m"] or m.margin(i, src, tgt, c) < CHAIN_MARGIN_RAD:
                    continue
                self.width[self.key(i, src, tgt, c["id"])] = w
                self.log.append({"object": int(i), "candidate": c["id"], "w_m": w, "real_mm": {k: round(1000 * v[0], 1) for k, v in real.items()}})
                return c["id"]
        return None


def _ctx(L):
    return {"sim": L["refs"]["sim"], "t": L["refs"]["t"], "m": L["refs"]["m"], "obs": L["refs"]["obs"], "cond": L["cond"], "oracle": L["oracle"], "active": L["active"],
            "ctl_a": L["refs"]["ctl_a"], "ctl_b": L["refs"]["ctl_b"], "switch": L["refs"]["switch"]}


def authority(env):
    """What the deployed guard checks before a move, for the motion that runs outside it."""
    import p1a_branch as PB
    if any(PB.auth.FLAGS.values()) or PB.auth.bounds_hash(env.B.bounds_get()) != env.guard.frozen or env.guard.phase != "D":
        raise PB.P.SafetyStop("an ATT4 motion outside the deployed constants, flags or phase")


def watched(env, sim, i, f):
    """Run motion `f()` -> (result, steps, stop) and record how far every object but `i` (None: every object, for an empty
    hand) moved over all of it, on the truth (safety record only), in the guard's own list: P1b's "disturbed" rule then covers pre-shaping, reopening and the retreat."""
    authority(env)
    before, n = env.B.truth(sim, env.guard.t), len(env.guard.moves)
    x, steps, stop = f()
    after, name = env.B.truth(sim, env.guard.t), None if i is None else env.guard.t["objects"][int(i)]
    moved = max([math.hypot(after[o][0] - before[o][0], after[o][1] - before[o][1]) for o in before if o != name] or [0.0])
    if len(env.guard.moves) > n:
        g = env.guard.moves[-1]
        g.update({"others_moved_m": max(moved, g["others_moved_m"]), "stop": g["stop"] or stop, "steps": int(steps)})
    else:
        env.guard.moves.append({"phase": env.guard.phase, "object": None if i is None else int(i), "others_moved_m": moved, "stop": stop, "steps": int(steps), "att4": True})
    return x


def run_arm(env, kind, r, sides=(), hand=None, act=None):
    """`_run_arm` with the executor put back afterwards, whatever happens."""
    held = env.B.H.move
    try:
        return _run_arm(env, kind, r, sides, hand, act)
    finally:
        env.B.H.move = held


def _run_arm(env, kind, r, sides, hand, act):
    """One run of LK, RT or PA from S: P1a's preamble (restore, seed, common tail), the intervention once, then the deployed loop.
      LK  clears the planner's joint-margin cache, takes a fresh look and plans with the unchanged planner
      RT  the retreat, then exactly LK's steps (on a case that needs no retreat it IS LK)
      PA  the nominal planner on the decision estimate, and every later per-move check, with contract A's option"""
    import p1_actions as AC
    import p1a_branch as PB
    act, BR, P = act or AC, PB.BR, PB.P
    B, N, L = env.B, env.N, env.L
    if env.guard.phase != "D":
        raise P.SafetyStop(f"{kind} outside the deployed-constraint phase")
    env.order.append((env.guard.phase, kind, r))
    t0 = time.time()
    chk, s, rec0, rec, moved, start = PB._prepare(env, kind, r, f"{kind} repeat {r}")
    if start != env.start_digest.get(r):
        raise P.SafetyStop(f"{kind} repeat {r} does not start from the matched state")
    ctx, st_c, n0, executed = _ctx(L), tuple(tuple(x) for x in L["st_c"]), len(env.guard.moves), False
    sim, m, d = ctx["sim"], ctx["m"], {"available": False}

    def go_on(plan, st):
        d.update({"plan": P.plan_summary(plan), "left": BR._left(N, rec), "available": plan.get("action") == "SELECT"})
        if not d["available"]:
            d["why"], rec["end"] = plan.get("reason") or "no plan", "intervention not available"
            BR.epilogue(N, ctx, rec)
            return False
        BR.resume(N, ctx, rec, copy.deepcopy(list(plan["steps"])), moved, st)
        return True
    try:
        if kind in ("LK", "RT"):
            B.H.move = env.guard.deployed
            x = {"status": "none", "steps": 0}
            if kind == "RT":
                sim.activate(ctx["t"]["objects"][L["i"]])

                def go():
                    z = act.retreat(sim)
                    return z, z["steps"], z.get("stop")
                x = d["retreat"] = watched(env, sim, None, go)
            rec["steps"] += x["steps"]
            if x["status"] in ("refused", "stopped"):
                d["why"], rec["end"] = x["why"], ("monitor stop" if x["status"] == "stopped" else "intervention not available")
                BR.epilogue(N, ctx, rec)
            else:
                m.ik.clear()                                            # the planner's joint-margin cache does not record the arm posture it was computed from
                sim.new_look()
                look, st = env.stack._look(m, tuple(env.trace["runtime"]["need"]), L["refs"]["obs"][L["cond"]][0])
                d["look"] = look
                if st is None:
                    d["why"], rec["end"] = "the look after the retreat returned no state", "intervention not available"
                    BR.epilogue(N, ctx, rec)
                elif BR._left(N, rec) < 1:
                    d["why"], rec["end"] = "no move left after the retreat", "intervention not available"
                    BR.epilogue(N, ctx, rec)
                else:
                    executed = go_on(N.G.make_plan(m, "nominal", st, max_moves=BR._left(N, rec)), st)
        elif kind == "PA":
            views = dict(sides)                                         # {room per side: the view that passed the gate}
            with Openings(m, tuple(views), hand) as O:
                def w_side(m_, i, w):
                    return next(x for x in views if abs(act.opening_for(O._shape(i)[1], x) - w) < 1e-9)

                def dispatch(sim_, m_, i, est, tgt, cid, *a, **kw):
                    w = O.width.get(O.key(i, est, tgt, cid))
                    if w is None:
                        return env.guard.deployed(sim_, m_, i, est, tgt, cid, *a, **kw)

                    def go():
                        mv = act.move_at(sim_, w, env.guard.deployed, m_, i, est, tgt, cid, *a, view=views[w_side(m_, i, w)], **kw)
                        return mv, mv["steps"], mv["stop"]
                    return watched(env, sim_, i, go)
                B.H.move = dispatch
                executed = go_on(N.G.make_plan(m, "nominal", st_c, max_moves=BR._left(N, rec)), st_c)
                d["openings"] = O.log[-40:]
        else:
            raise ValueError(kind)
    finally:
        for x in env.guard.moves[n0:]:
            x["run"] = (kind, r)
    if PB.auth.bounds_hash(B.bounds_get()) != env.guard.frozen:
        raise P.SafetyStop(f"bound constants changed during {kind} repeat {r}")
    run = BR.run_record(env, kind, r, s, chk, start, d, rec0, rec, executed, None, None, t0)
    new = rec["moves"][len(rec0["moves"]):]
    run["safety"]["monitor_stop"] = bool(run["safety"]["monitor_stop"] or any(mv.get("stop") for mv in new))   # a contract stop outside the deployed executor counts
    run["apertures"] = [mv.get("aperture") for mv in new]
    if "look" in d:
        run["cost"]["looks"] += 1                                       # run_record counts the extra look of C2 only
    return run


def extra_arms(env, kinds, sides=(), hand=None, act=None, can_start=None):
    """LK, RT and PA for the three repeats, after P1b's own group, from the same verified S. S is restored at the end.
    A repeat that does not fit the worker's deadline is not started, nor any later one (never cut part-way)."""
    import p1a_branch as PB
    B, held, runs, finished = env.B, env.B.H.move, {}, False
    try:
        env.guard.phase = "D"
        for r in PB.REPEATS:
            if can_start and not can_start(f"ATT4-{r}"):
                break
            for kind in kinds:
                runs.setdefault(kind, {})[r] = run_arm(env, kind, r, sides, hand, act)
        finished = True
    finally:
        env.guard.phase, B.H.move = "done", held
        try:
            env.restore("the end of the ATT4 arms")
        except PB.P.SafetyStop:
            if finished:
                raise
    return runs


@contextlib.contextmanager
def as_bench(kinds, sides, rec=None):
    """P1b's worker pointed at this bench: its directory, jobs and gate; P1b's sealed references read from P1b's own
    stage; the two arms added after P1b's group. Everything is put back."""
    import p1b_branch as GB
    phases0, ref0 = GB.phases, PI.reference_of

    def phases(env, artifacts, kit, library=False, replay=None, can_start=None):
        if rec is not None:                                             # whose step it is: the last arm started, and how many moves the guard has finished
            rec.source = lambda: "|".join(["m", *(str(x) for x in (env.order[-1][1:] if env.order else ("S", 0))), str(len(env.guard.moves))])
        out = phases0(env, artifacts, kit, library=library, replay=replay, can_start=can_start)
        if not out["not_run_groups"]:
            out["runs"].update(extra_arms(env, kinds, sides, can_start=can_start))
            out["not_run_groups"] += [f"ATT4-{r}" for r in (1, 2, 3) if any(r not in out["runs"].get(k, {}) for k in kinds)]
            out["order"] = env.order
        return out

    def reference_of(rnd, mode, target):
        held, PI.OUT = PI.OUT, REFERENCE_STAGE
        try:
            return ref0("final", mode, target)
        finally:
            PI.OUT = held
    new = {"OUT": OUT, "worker_gate": lambda rnd: worker_gate() or [], "plan_jobs": lambda rnd, stage=None: [("refusal_final", j["list_index"], k) for k, j in enumerate(x for x in jobs() if x["step"] == "m")],
           "reference_of": reference_of}
    held = {k: getattr(PI, k) for k in new}
    GB.phases = phases
    for k, v in new.items():
        setattr(PI, k, v)
    try:
        yield
    finally:
        GB.phases = phases0
        for k, v in held.items():
            setattr(PI, k, v)


# ------------------------------------------------------------------ the verdicts (pure)
COMPARATORS = ("C0", "C1", "C2", "B1", "B3", "B13", "K_HS", "K_HX", "LK")


def matched_verdict(runs, arm, comparators=COMPARATORS):
    """One case: the arm against every comparator from the same state (repeat keys int or str). Goals are the harness's own check
    on the true final scene (evaluation only: no arm sees it). A run over the horizon keeps only the goals it started with.
    A comparator with an unsafe repeat is no competitor. None: evidence is missing for the arm or a comparator."""
    def cell(k, r):
        x = (runs.get(k) or {}).get(r, (runs.get(k) or {}).get(str(r)))
        if not isinstance(x, dict) or not isinstance(x.get("goals_end"), list) or not x.get("restore_ok", True) or not x.get("start_digest_equal", True):
            return None
        g, s, sf = x["goals_end"], x["goals_S"], x["safety"]
        inside = bool(x["within_horizon"])
        return {"met": sum(g) if inside else min(sum(g), sum(s)), "all": inside and all(g), "lost": sum(a and not b for a, b in zip(s, g)),
                "safe": not (sf["monitor_stop"] or sf["disturbed"] or sf.get("safety_rejection")), "executed": bool(x["executed"])}
    C = {k: [cell(k, r) for r in (1, 2, 3)] for k in (arm, *comparators)}
    if any(c is None for v in C.values() for c in v) or all(any(not c["safe"] for c in C[k]) for k in comparators):
        return None
    me = C[arm]
    out = {"complete": all(c["all"] and c["safe"] for c in me), "unsafe": any(not c["safe"] for c in me), "lost_goal": any(c["lost"] for c in me), "executed": all(c["executed"] for c in me),
           "gain_over_C0": min(a["met"] - b["met"] for a, b in zip(me, C["C0"])), "gain_over_LK": min(a["met"] - b["met"] for a, b in zip(me, C["LK"])) if "LK" in C else None,
           "unsafe_comparators": sorted(k for k in comparators if any(not c["safe"] for c in C[k]))}
    out["best_comparator"] = max((min(c["met"] for c in C[k]) for k in comparators if k not in out["unsafe_comparators"]), default=0)
    out["beats_all_comparators"] = bool(not out["unsafe"] and not out["lost_goal"] and min(c["met"] for c in me) > out["best_comparator"])
    return out


def conclusion(gates, cases):
    """The registered reading. No outcome is called an acquisition."""
    def arm(k, names):
        v = {c: (cases[c] or {}).get(k) or {} for c in cases}
        return {"useful_on": [c for c in names if v.get(c, {}).get("beats_all_comparators")], "harmful_on": [c for c in v if v[c].get("unsafe") or v[c].get("lost_goal")],
                "no_evidence_on": [c for c in names if not v.get(c)]}
    rt, pa = arm("RT", ("D03", "U10")), arm("PA", ("D04", "D08"))
    a1, a2 = gates.get("a1"), gates.get("a2")
    both = next_openings(gates)

    def pa_verdict():
        if not a1 or not a1["bench_valid"]:
            return "bench invalid"
        if not any(a1["usable"].values()):
            return "controller not viable"
        if not a2 or not a2["bench_valid"]:
            return "bench invalid"
        if not both:
            return "needs training: the scripted arm can, the learned skill cannot"
        return "harmful" if pa["harmful_on"] else "useful" if pa["useful_on"] else "no evidence" if pa["no_evidence_on"] else "works alone, not shown useful"
    return {"RT": {**rt, "verdict": "harmful" if rt["harmful_on"] else "useful: better access to existing skills" if rt["useful_on"] else "no evidence" if rt["no_evidence_on"] else "not shown useful"},
            "PA": {**pa, "openings_usable_with_the_learned_skill": both, "verdict": pa_verdict()}, "is_autonomous_acquisition": False}


# ------------------------------------------------------------------ run
def worker_gate():
    g = go_check(worker=True)
    if not g["ok"]:
        sys.exit(f"not authorized: {g['why']}")


def worker(job):
    worker_gate()
    j = jobs()[job]
    with recording(f"w{job:02d}") as rec:
        return _worker(job, j, rec)


def _worker(job, j, rec):
    if j["step"] != "m":
        return opening_worker(j["step"], j["object"], job, rec)
    rec.source = lambda: "m|episode"                                    # the episode up to the refusal, and P1a's deferred probes
    run = json.loads((OUT / "RUN.json").read_text())
    sides = {{"wide": 0.010, "tight": 0.007}[o]: run["gates"]["a2"]["view"][o] for o in run["openings_for_m"]}
    k = [x["job"] for x in jobs() if x["step"] == "m"].index(job)
    with as_bench(("LK", "RT", "PA") if sides else ("LK", "RT"), sides, rec):
        PI.worker("final", j["list_index"], k)


def rows_of(step):
    return [json.loads(x) for f in sorted(OUT.glob(f"w*_{step}.jsonl")) for x in f.read_text().splitlines() if x.strip()]


def tests():
    env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "CLAUDE_CODE_MESSAGING_TOKEN")}
    import p1a_pilot as PP
    r = subprocess.run([PP.RUN.DEFS["resources"]["interpreter"], "-m", "pytest", "-p", "no:cacheprovider", "-q", *TESTS], cwd=ROOT, capture_output=True, text=True, timeout=1800, env={**env, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": "."})
    tail = (r.stdout.strip().splitlines() or [""])[-1]
    return {"ok": r.returncode == 0 and "failed" not in tail and "skipped" not in tail, "summary": tail}


def references():
    """Load every sealed reference the replayed cases need, exactly as their workers will (reference, observer images, snapshot, row and
    all digests), and compare what it binds with this machine. {case: None, or why it cannot be replayed}."""
    import p1a_pilot as PP
    out, by = {}, {e["key"]: e for v in PI.panels()["panels"].values() for e in v}
    for c, key in CASES.items():
        if not c.startswith("D"):
            continue
        try:
            with as_bench((), {}):
                x = PI.reference_of("final", "refusal_final", by[key])
            out[c] = None if x["ref"]["components"]["provenance"] == json.loads(json.dumps(PI.reference_provenance(PP))) else "bound to another implementation, policy or library version"
        except (SystemExit, OSError, KeyError, ValueError, TypeError) as e:
            out[c] = str(e)[:200] or type(e).__name__
    return out


def preflight():
    import p1a_pilot as PP
    refs = references()
    pf = {"p1a": PP.preflight(), "tests": tests(), "p1b_frozen": PI.frozen_check(), "references": refs}
    pf["host"] = host_problems()
    pf["ok"] = bool(not pf["host"] and pf["p1a"]["ok"] and pf["tests"]["ok"] and pf["p1b_frozen"]["ok"] and not any(refs.values()))
    return pf


def stop_reason(j, rows):
    """A stop rule after a job of step m: P1b's own rules (safety stop, infrastructure, any unsafe run of any arm), a proposed arm that
    loses a goal, or groups that did not run. A case whose refusal was not reproduced is missing evidence, not a reason to
    stop. In the single-object bench a contract stop is an outcome: nothing is near the hand."""
    if j["step"] != "m":
        return None
    mine = [r for r in rows if r.get("key") == j["key"]]
    if len(mine) != 1:
        return f"{len(mine)} rows for {j['key']}"
    why = PI.stop_rules(mine, None, None, 0)["stop"]
    br = mine[0].get("branches") or {}
    if why:
        return why
    if br.get("not_run_groups"):
        return f"groups not run in {j['key']}: {br['not_run_groups']}"
    for arm in ("RT", "PA"):
        for r, x in (((br.get("refusal") or {}).get("runs") or {}).get(arm) or {}).items():
            if any(a and not b for a, b in zip(x["goals_S"], x["goals_end"])):
                return f"{arm} lost a goal in {j['key']} repeat {r}"
    return None


def _cmd(*a):
    try:
        return subprocess.run(a, capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError) as x:
        return f"{a[0]} failed: {type(x).__name__}"                     # read as "busy" or "not inhibited", never as clear


def host_problems():
    """Between jobs, when no worker of ours runs: is the GPU free, is the machine on AC power, is suspend inhibited?"""
    out, apps = [], _cmd("nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader")
    used = _cmd("nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits")
    if apps or not used.isdigit() or int(used) > GPU_FREE_MB:
        out.append(f"GPU busy: {apps or used + ' MiB'}")
    if "1" not in [f.read_text().strip() for f in Path("/sys/class/power_supply").glob("A*/online")]:
        out.append("not on AC power")
    if INHIBITOR not in _cmd("systemd-inhibit", "--list"):
        out.append("suspend is not inhibited")
    return out


def wait_for_host(problems=host_problems, sleep=time.sleep, limit_s=GPU_WAIT_S):
    """Two clear looks 5 s apart, or the reasons after `limit_s`. Waiting is not GPU-worker time."""
    waited = clear = 0
    while True:
        why = problems()
        clear = 0 if why else clear + 1
        if clear == 2 or waited >= limit_s:
            return [] if clear == 2 else why or ["no two clear looks in a row"]
        sleep(5)
        waited += 5


@contextlib.contextmanager
def sampling(job, period_s=SAMPLE_S):
    """GPU, power and memory every few seconds while a job runs, to a file. It decides nothing."""
    import threading
    stop = threading.Event()

    def loop():
        while not stop.is_set():
            try:
                g = _cmd("nvidia-smi", "--query-gpu=memory.used,utilization.gpu,temperature.gpu,power.draw", "--format=csv,noheader,nounits")
                mem = dict(x.split(":")[:2] for x in Path("/proc/meminfo").read_text().splitlines())["MemAvailable"].split()[0]
                ac = "1" in [f.read_text().strip() for f in Path("/sys/class/power_supply").glob("A*/online")]
                with open(OUT / "resources.jsonl", "a") as f:
                    f.write(json.dumps({"t": round(time.time(), 1), "job": job, "gpu": g, "ram_available_mb": int(mem) // 1024, "ac": ac}) + "\n")
            except Exception:                                           # monitoring never ends a run
                pass
            stop.wait(period_s)
    th = threading.Thread(target=loop, daemon=True)
    th.start()
    try:
        yield
    finally:
        stop.set()
        th.join(10)


def next_openings(gates):
    return [o for o in ("wide", "tight") if all((gates.get(s) or {}).get("usable", {}).get(o) for s in ("a1", "a2"))]


def launch(spawn=None, clock=time.time, host=wait_for_host):
    """Once. One worker at a time; the cap is hard (a worker is ended at the cap); a step that its gate closes is not started."""
    import p1a_pilot as PP
    g = go_check()
    if not g["ok"]:
        sys.exit(f"not authorized: {g['why']}")
    pf = preflight()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "preflight.json").write_text(json.dumps(pf, indent=1, default=str) + "\n")
    if not pf["ok"]:
        sys.exit("preflight failed")
    run = {"experiment": EXPERIMENT, "go_sha256": g["go_sha256"], "cap_h": g["cap_h"], "processes": [], "gates": {}, "openings_for_m": [], "finished": None, "end": None}

    def save():
        (OUT / "RUN.json").write_text(json.dumps(run, indent=1, default=str) + "\n")
    save()

    def default_spawn(job, log, left):
        env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")}
        env.update({**PP.RUN.DEFS["resources"]["env"], "PYTHONPATH": str(ROOT), "P1A_DEADLINE_EPOCH": str(time.time() + left - END_MARGIN_S)})   # `left`: this job's own limit, so P1b's budget rule acts before the kill
        return subprocess.Popen([PP.RUN.DEFS["resources"]["interpreter"], str(HERE / "p1_bench.py"), "worker", str(job)], stdout=log, stderr=subprocess.STDOUT, cwd=ROOT, env=env)
    end = "complete"
    for j in jobs():
        if j["step"] == "a2" and "a1" not in run["gates"]:
            run["gates"]["a1"] = gate_opening(rows_of("a1"), "a1")
        if j["step"] == "a2" and not any(run["gates"]["a1"]["usable"].values()):
            continue                                                    # the scripted arm cannot: the policy is not tried
        if j["step"] == "m" and "a2" not in run["gates"]:
            run["gates"]["a2"] = gate_opening(rows_of("a2"), "a2") if any(run["gates"]["a1"]["usable"].values()) else None     # None: not run
            run["openings_for_m"] = next_openings(run["gates"])
        left = g["cap_h"] * 3600 - sum(p["seconds"] for p in run["processes"])
        if left < START_S[j["step"]]:
            end = f"job {j['job']} not started: {left:.0f} s of the cap left"
            break
        why = host()
        if why:
            end = f"job {j['job']} not started: {'; '.join(why)}"
            break
        save()
        t0 = clock()
        with open(OUT / f"job{j['job']:02d}.log", "w") as log, sampling(j["job"]):
            limit = min(left, TIMEOUT_S[j["step"]])
            p = (spawn or default_spawn)(j["job"], log, limit)
            try:
                rc = p.wait(timeout=limit - GRACE_S)
            except subprocess.TimeoutExpired:
                p.terminate()
                try:
                    p.wait(timeout=GRACE_S)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
                rc = "timeout"
        run["processes"].append({**j, "rc": rc, "seconds": round(clock() - t0, 1)})
        save()
        rows = PP.rows(OUT / "roundfinal") if j["step"] == "m" else []
        why = f"worker ended with {rc}" if rc != 0 else stop_reason(j, rows)
        if why:
            end = f"stopped at job {j['job']}: {why}"
            break
    run["finished"], run["end"] = time.strftime("%Y-%m-%d %H:%M:%S"), end
    save()
    print("ATT4-P1 END:", end, flush=True)
    return run


def main(argv):
    cmd = argv[1] if len(argv) > 1 else "status"
    if cmd == "status":
        print(json.dumps(go_check(), indent=1))
    elif cmd == "jobs":
        print(json.dumps(jobs(), indent=1))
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
