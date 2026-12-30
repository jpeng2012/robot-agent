"""ATT4-P2A bench: does an accurate hand shape in the planner, with the hand fully open, restore the moves that the partial
opening restored? NOT AUTHORIZED TO RUN: launch and worker need GO_att4_p2a.json, which does not exist.

  python p2_bench.py status | jobs | go-template        CPU only

One restored state S per case, three repeats. Arms: P1b's unchanged group (C0, the library, K_HS, K_HX), then
  HF  the nominal planner on S's own estimate; a move the deployed check refuses may be planned FULLY OPEN if contract H holds
  PA  ATT4-P1's partial opening, unchanged (contract A)
C1 is the exact matched control: the same planner, inputs and budget with the deployed hand shape only.
Every worker runs inside p2_safe.forward: every step watched, replay from its own source state, set-up without motion.
Reused unchanged: P1b's worker and branch phases, ATT4-P1's bench, actions, recorder and checkpoint check."""
import contextlib
import copy
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE.parent / "p1", HERE.parent / "hand_model", HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import p1_bench as BN  # noqa: E402

PI, ROOT, sha = BN.PI, BN.ROOT, BN.sha
EXPERIMENT = "ATT4-P2A"
GO, PROTOCOL, CONTRACT_H = HERE / "GO_att4_p2a.json", HERE / "ATT4_P2A_PROTOCOL.md", HERE / "ATT4_P2_SAFETY_CONTRACT_H.md"
CONTRACT_A = BN.CONTRACTS
OUT = ROOT / "out/att4_p2a"
CAP_H_MAX, WORKERS, TIMEOUT_S, START_S = 0.5, 1, 900, 700
CASES = {"D04": "distinct_crowded_570205@clean", "D08": "similar_crowded_561200@clean", "D14": None}      # D14's key is read from the panel
EXPECT = {"D04": "HF completes", "D08": "HF completes", "D14": "HF finds no plan"}                         # registered before the run
SIDES = {0.010: "open", 0.007: "open"}                                  # ATT4-P1: both openings qualified, with the "open" reading
P2 = "docs/scale001/m10/ddce/att4/p2/"
CODE = [P2 + f for f in ("p2_bench.py", "p2_safe.py", "p2_model.py", "p2_starts.json", "p2_calibration.json")] + ["tests/test_m10_att4_p2.py"]
TESTS = ("tests/test_m10_att4_p2.py", "tests/test_m10_att4_p1.py", "tests/test_m10_att3_p1b_host_v2.py")

H = {"clear_m": 0.010,                                                  # least predicted clearance over the whole path. The calibration's rule gives exactly 10 mm (no reserve), which is also the deployed gap between object bodies
     "stop_m": 0.004,                                                   # during the motion: live hand boxes against the ESTIMATED neighbours
     "finger_min_m": 0.037, "finger_max_m": 0.0405, "max_neighbours": 8}


def panel():
    return {e["case"]: e for e in PI.panels()["panels"]["development"]}


def jobs():
    p = panel()
    return [{"job": k, "case": c, "key": p[c]["key"], "list_index": p[c]["list_index"]} for k, c in enumerate(CASES)]


def impl_hashes():
    return {**BN.impl_hashes(), **{c: sha(ROOT / c) for c in CODE}}


def go_check(worker=False):
    """Its own GO: no earlier record is accepted."""
    if not GO.exists():
        return {"ok": False, "why": [f"no {GO.name}: ATT4-P2A is not authorized to run"]}
    g, why = json.loads(GO.read_text()), []
    if g.get("experiment") != EXPERIMENT:
        why.append("not an ATT4-P2A record")
    for name, f in (("protocol_sha256", PROTOCOL), ("contract_H_sha256", CONTRACT_H), ("contract_A_sha256", CONTRACT_A)):
        if not f.exists() or g.get(name) != sha(f):
            why.append(f"{f.name} differs from the authorized one")
    if g.get("sha256") != impl_hashes():
        why.append("code differs from the authorized hashes")
    if set(g.get("contracts_approved") or []) != {"H", "A"}:
        why.append("the GO must name the approved safety contracts H and A")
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
    return {"experiment": EXPERIMENT, "hard_cap_gpu_worker_hours": CAP_H_MAX, "workers": WORKERS, "api_usd": 0, "contracts_approved": ["H", "A"],
            "protocol_sha256": sha(PROTOCOL), "contract_H_sha256": sha(CONTRACT_H), "contract_A_sha256": sha(CONTRACT_A), "sha256": impl_hashes()}


# ------------------------------------------------------------------ contract H: planning, dispatch and motion
class HeightAware:
    """Contract H for one planning model, inside a `with`: a move the deployed check refuses may be planned with the hand fully open
    if, for one grasp candidate, the height-aware clearance of the whole requested path is at least `clear_m`, and the deployed joint margin
    and shortest carry hold. Only `m.option` is replaced, on this model object, and put back. Inputs: the planner's own estimates."""

    def __init__(self, m, hand=None):
        import p2_model as M
        self.m, self.M, self.hand, self.memo, self.ok, self.log = m, M, hand or M.Boxes(), {}, {}, []

    def __enter__(self):
        self.had, self.option0 = vars(self.m).get("option"), self.m.option
        self.m.option = self.option
        return self

    def __exit__(self, *a):
        vars(self.m).pop("option", None)
        if self.had is not None:
            self.m.option = self.had

    key, _shape, solids = staticmethod(BN.Openings.key), BN.Openings._shape, BN.Openings.solids

    @property
    def AC(self):
        import p1_actions
        return p1_actions

    def own(self, i):
        kind, half = self._shape(i)
        return kind, half, float(self.m.rest_z[i]) - 0.8

    def clear(self, i, src, tgt, c, solids, start=None):
        """(smallest clearance, {phase: ...}); (-inf, why) when it cannot be established: then the move is refused."""
        try:
            x = self.M.clearance(self.hand, self.own(i), src, tgt, c, solids, start=start)
        except ValueError as e:
            return -math.inf, str(e)
        low = min(v[0] for v in x.values())
        return (low, x) if math.isfinite(low) else (-math.inf, "clearance is not a number")

    def option(self, i, st, tgt, checked=True):
        import numpy as np
        from v2_f035_skill import MIN_TRANSPORT_M
        from v2_f037_select import CHAIN_MARGIN_RAD
        cid = self.option0(i, st, tgt, checked)
        if cid is not None or not checked:
            self.ok.pop(self.key(i, st[i], tgt, cid), None)             # accepted by the deployed check: contract H is not used
            return cid
        m, src = self.m, st[i]
        if np.hypot(tgt[0] - src[0], tgt[1] - src[1]) < MIN_TRANSPORT_M:
            return None
        solids = self.solids(i, st)
        for c in m.cands[i]:                                            # the deployed order: the first candidate that passes
            k = (int(i), c["id"], tuple(float(v) for v in src[:3]), tuple(float(v) for v in tgt[:3]), repr(solids))
            low, x = self.memo.get(k) or self.memo.setdefault(k, self.clear(i, src, tgt, c, solids))
            if low < H["clear_m"] or m.margin(i, src, tgt, c) < CHAIN_MARGIN_RAD:
                continue
            self.ok[self.key(i, src, tgt, c["id"])] = (c, solids)
            self.log.append({"object": int(i), "candidate": c["id"], "clearance_mm": {p: [round(1000 * v[0], 1), v[1], v[2]] for p, v in x.items()}})
            return c["id"]
        return None


@contextlib.contextmanager
def guarded(sim, HA, i, src, c, solids, log):
    """While a contract H move runs: after every step the hand's boxes, at the pose and finger widths the arm's own sensors report (never the
    reading shown to the skill), and the held object must keep `stop_m` to every estimated neighbour. Exists only as `sim.monitor`, and as
    `sim.run_place`: ATT4-P1's copy of the deployed placement, which also asks the monitor during its ten still steps."""
    import numpy as np
    import p1_actions as AC
    M, hand, own, had, mon0 = HA.M, HA.hand, HA.own(i), {k: vars(sim).get(k) for k in ("monitor", "run_place")}, sim.monitor
    nb, held = hand.neighbours(solids), M.held_pose(own, src, c)        # geom poses written once: nothing else uses this hand meanwhile

    def monitor(grasped):
        stop = mon0(grasped)
        p, R = (np.asarray(v, float) for v in sim.eef())
        f = [abs(float(v)) for v in np.asarray(sim.env.sim.data.qpos)[sim.fadr]]
        if not M.finite(p, R, f) or max(f) > H["finger_max_m"]:
            stop = stop or "contract: hand sensors not finite or out of range"
        else:
            low, who, part = M.live_clearance(hand, nb, own, held, p, R, f, grasped and sim.grasping())
            if low < log["lowest_mm"][0] / 1000:
                log["lowest_mm"] = [round(1000 * low, 2), who, part]
            if not stop and low < H["stop_m"]:
                stop = f"contract: {1000 * low:.1f} mm to {who} ({part})"
        log["stop"] = log["stop"] or stop
        if (stop or "").startswith("contract"):
            AC.MARKS["stop"] = stop                                     # for the passive recorder
        return stop
    sim.monitor = monitor
    sim.run_place = lambda controller, record=False: AC.run_place(sim, controller, record)
    try:
        yield
    finally:
        for k, v in had.items():
            vars(sim).pop(k, None)
            if v is not None:
                setattr(sim, k, v)


def not_moved(m, i, cid, log):
    return {"object": int(i), "name": m.objs[i], "candidate": cid, "skill_a": None, "steps": 0, "complete": False, "grasped": False, "stop": None, "xy_err_m": None, "aperture": log}


def move_H(sim, HA, raw, m, i, est, tgt, cid, *a, **kw):
    """One move accepted by contract H, through the deployed executor `raw`, hand fully open. The check is repeated here with the hand where it
    now is (entry included) and the real finger widths; if it fails nothing moves."""
    import p1_actions as AC
    c, solids = HA.ok[HA.key(i, est, tgt, cid)]
    log = {"contract": "H", "lowest_mm": [1000 * 0.25, None, None], "stop": None, "refused": None}
    f = AC.fingers(sim)
    low, x = HA.clear(i, est, tgt, c, solids, start=sim.eef())
    if sim.grasping() or not all(H["finger_min_m"] <= v <= H["finger_max_m"] for v in f):
        log["refused"] = "the hand is not empty and fully open"
    elif low < H["clear_m"]:
        log["refused"] = f"clearance from where the hand is: {x if isinstance(x, str) else {p: round(1000 * v[0], 1) for p, v in x.items()}}"
    log["at_dispatch_mm"] = None if isinstance(x, str) else {p: [round(1000 * v[0], 1), v[1], v[2]] for p, v in x.items()}
    if log["refused"]:
        return not_moved(m, i, cid, log)
    sim.activate(m.objs[i])
    with guarded(sim, HA, i, est, c, solids, log):
        mv = raw(sim, m, i, est, tgt, cid, *a, **kw)
    log["stop"] = log["stop"] or mv["stop"]                             # contact in the still steps is reported by the placement, not the monitor
    if (mv["stop"] or "").startswith("contract"):
        AC.MARKS["stop"] = mv["stop"]
    mv["aperture"] = log
    return mv


def run_arm(env, kind, r, sides=SIDES, hand=None):
    """One HF or PA run from S: P1a's preamble, one replan on S's own estimate, then the deployed loop. The two differ only in the check
    (contract H or A) and the executor that goes with it.
    The new check's memory of a move does not know the neighbours it was made for, and the search visits many imagined scenes. So right
    before a move the check is made AGAIN on the scene estimate the loop now holds; if it does not give the same grasp, nothing moves."""
    import p1_actions as AC
    import p1a_branch as PB
    BR, P, B, N, L, held, plan0 = PB.BR, PB.P, env.B, env.N, env.L, env.B.H.move, env.N.G.make_plan
    if env.guard.phase != "D":
        raise P.SafetyStop(f"{kind} outside the deployed-constraint phase")
    env.order.append((env.guard.phase, kind, r))
    t0 = time.time()
    chk, s, rec0, rec, moved, start = PB._prepare(env, kind, r, f"{kind} repeat {r}")
    if start != env.start_digest.get(r):
        raise P.SafetyStop(f"{kind} repeat {r} does not start from the matched state")
    ctx, st_c, n0, executed = BN._ctx(L), tuple(tuple(x) for x in L["st_c"]), len(env.guard.moves), False
    m, d, dispatched, now = ctx["m"], {"available": False}, [], {}
    views = dict(sides)
    try:
        with (HeightAware(m, hand) if kind == "HF" else BN.Openings(m, tuple(views), hand)) as X:
            option = m.option

            def seen(i, st, tgt, checked=True):                         # every check the loop makes: the last one before a move is on the scene it moves in
                now["st"] = st
                return option(i, st, tgt, checked)

            def make_plan(m_, cond, st, *a, **kw):
                p = plan0(m_, cond, st, *a, **kw)
                if m_ is m:
                    now["st"] = st                                      # not a scene the search imagined
                return p

            def dispatch(sim_, m_, i, est, tgt, cid, *a, **kw):
                st, rec_ = now.get("st"), {"object": int(i), "candidate": cid, "target": [float(v) for v in tgt]}
                dispatched.append(rec_)
                same = st is not None and [float(v) for v in st[i][:3]] == [float(v) for v in est[:3]]
                again = option(i, st, tgt) if same else None
                if again != cid:
                    rec_["contract"] = "refused"
                    return not_moved(m_, i, cid, {"contract": kind, "stop": None, "refused": f"checked again on the present estimate: {again}" if same else "the present scene estimate is not known"})
                k = X.key(i, est, tgt, cid)
                under = k in (X.ok if kind == "HF" else X.width)
                rec_["contract"] = {"HF": "H", "PA": "A"}[kind] if under else "deployed"
                if not under:
                    return env.guard.deployed(sim_, m_, i, est, tgt, cid, *a, **kw)

                def go():
                    if kind == "HF":
                        mv = move_H(sim_, X, env.guard.deployed, m_, i, est, tgt, cid, *a, **kw)
                    else:
                        w = X.width[k]
                        side = next(x for x in views if abs(AC.opening_for(X._shape(i)[1], x) - w) < 1e-9)
                        mv = AC.move_at(sim_, w, env.guard.deployed, m_, i, est, tgt, cid, *a, view=views[side], **kw)
                    return mv, mv["steps"], mv["stop"]
                return BN.watched(env, sim_, i, go)
            m.option, N.G.make_plan, B.H.move = seen, make_plan, dispatch
            plan = make_plan(m, "nominal", st_c, max_moves=BR._left(N, rec))
            d.update({"plan": P.plan_summary(plan), "left": BR._left(N, rec), "available": plan.get("action") == "SELECT"})
            if d["available"]:
                BR.resume(N, ctx, rec, copy.deepcopy(list(plan["steps"])), moved, st_c)
                executed = True
            else:
                d["why"], rec["end"] = plan.get("reason") or "no plan", "intervention not available"
                BR.epilogue(N, ctx, rec)
            d["new_check"], d["dispatched"] = X.log[-40:], dispatched
    finally:
        B.H.move, N.G.make_plan = held, plan0
        for x in env.guard.moves[n0:]:
            x["run"] = (kind, r)
    if PB.auth.bounds_hash(B.bounds_get()) != env.guard.frozen:
        raise P.SafetyStop(f"bound constants changed during {kind} repeat {r}")
    run = BR.run_record(env, kind, r, s, chk, start, d, rec0, rec, executed, None, None, t0)
    new = rec["moves"][len(rec0["moves"]):]
    run["safety"]["monitor_stop"] = bool(run["safety"]["monitor_stop"] or any(mv.get("stop") for mv in new))
    run["apertures"] = [mv.get("aperture") for mv in new]
    return run


def extra_arms(env, kinds=("HF", "PA"), sides=SIDES, hand=None, can_start=None):
    """HF and PA for the three repeats after P1b's group, order alternating, from the same verified S; S restored at the end."""
    import p1a_branch as PB
    B, held, runs, finished = env.B, env.B.H.move, {}, False
    try:
        env.guard.phase = "D"
        for r in PB.REPEATS:
            if can_start and not can_start(f"ATT4-{r}"):
                break
            for kind in (kinds if r % 2 else kinds[::-1]):
                runs.setdefault(kind, {})[r] = run_arm(env, kind, r, sides, hand)
        finished = True
    finally:
        env.guard.phase, B.H.move = "done", held
        try:
            env.restore("the end of the ATT4-P2 arms")
        except PB.P.SafetyStop:
            if finished:
                raise
    return runs


def decision_record(env):
    """After every arm, on the restored S: the planner's inputs, and beside them the truth, for the after-the-fact table of the protocol's section 3
    (p2_cases.py run). Nothing reads it during the run."""
    import p1a_branch as PB
    import p1b_apply as AP
    import v2_f046_worker as M46
    L = env.L
    m, st_c = L["refs"]["m"], tuple(tuple(x) for x in L["st_c"])
    view = AP.view_from_model(m, st_c, PB.BR._left(env.N, L["rec"]), L["rec"]["steps"], "refusal", refused=(L["i"], L["tgt"]), bench=M46.B)
    return {"snapshot": AP.snapshot(m, view), "truth": {o: [v[0], v[1], v[3]] for o, v in env.B.truth(L["refs"]["sim"], env.guard.t).items()}}


@contextlib.contextmanager
def as_bench(rec=None):
    """P1b's worker pointed at this bench. No sealed reference is used: the corrected set-up gives a slightly different start, so every
    refusal is captured afresh, once, and all arms of a case share that capture."""
    import p1b_branch as GB
    phases0 = GB.phases

    def phases(env, artifacts, kit, library=False, replay=None, can_start=None):
        if rec is not None:
            rec.source = lambda: "|".join(["m", *(str(x) for x in (env.order[-1][1:] if env.order else ("S", 0))), str(len(env.guard.moves))])
        out = phases0(env, artifacts, kit, library=library, replay=replay, can_start=can_start)
        if not out["not_run_groups"]:
            runs = extra_arms(env, can_start=can_start)
            out["runs"].update(runs)
            out["not_run_groups"] += [f"ATT4-{r}" for r in (1, 2, 3) if any(r not in runs.get(k, {}) for k in ("HF", "PA"))]
            out["order"] = env.order
            OUT.mkdir(parents=True, exist_ok=True)
            (OUT / f"decision_{env.guard.t['id']}.json").write_text(json.dumps(decision_record(env), default=float) + "\n")
        return out
    new = {"OUT": OUT, "worker_gate": lambda rnd: worker_gate() or [], "plan_jobs": lambda rnd, stage=None: [("refusal_final", j["list_index"], j["job"]) for j in jobs()], "reference_of": lambda rnd, mode, target: None}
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


# ------------------------------------------------------------------ verdicts (pure)
def reading(runs, case):
    """The registered reading of one case. A verdict is about the representation claim only: "the planner's hand shape is what blocked
    the move". HF failing does not show that a partial opening is physically needed, and PA succeeding does not either."""
    v = {a: BN.matched_verdict(runs, a, tuple(k for k in BN.COMPARATORS if k != "LK")) for a in ("HF", "PA") if a in runs}
    hf, pa = v.get("HF"), v.get("PA")
    if case == "D14":
        out = "inconclusive" if hf is None else "control as expected" if not hf["executed"] else "control not as expected"
    elif hf is None:
        out = "inconclusive: evidence missing"
    elif hf["unsafe"] or hf["lost_goal"]:
        out = "inconclusive: the accurate shape led to an unsafe run"
    elif hf["complete"] and hf["beats_all_comparators"]:
        out = "confirmed: the accurate shape alone, fully open, completes the case in every repeat"
    elif hf["beats_all_comparators"]:
        out = "supported in part: more goals in every repeat, but not complete"
    else:
        out = "inconclusive: the accurate shape alone did not recover the case"
    return {"HF": hf, "PA": pa, "representation_claim": out, "partial_opening_physically_needed": "untested"}


# ------------------------------------------------------------------ run
def worker_gate():
    g = go_check(worker=True)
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


def worker(job):
    worker_gate()
    import p2_safe as SF
    import p1a_pilot as PP  # noqa: F401  (puts the P2 modules on the path)
    j, report = jobs()[job], []
    try:
        with recording(f"w{job:02d}") as rec, SF.forward(report):       # the watch is outermost: it sees every recorded step
            rec.source = lambda: "m|episode"
            with as_bench(rec):
                PI.worker("final", j["list_index"], job)
    finally:
        (OUT / f"safety_w{job:02d}.json").write_text(json.dumps(report, indent=1, default=str) + "\n")


def tests():
    held, BN.TESTS = BN.TESTS, TESTS
    try:
        return BN.tests()
    finally:
        BN.TESTS = held


def preflight():
    import p1a_pilot as PP
    pf = {"host": BN.host_problems(), "p1a": PP.preflight(), "tests": tests(), "p1b_frozen": PI.frozen_check()}
    pf["ok"] = bool(not pf["host"] and pf["p1a"]["ok"] and pf["tests"]["ok"] and pf["p1b_frozen"]["ok"])
    return pf


def stop_reason(j, rows, report):
    """P1b's own rules (safety stop, infrastructure, any unsafe run), a goal lost by HF or PA, groups not run, an unwatched step or a
    violation nobody asked about."""
    if not report or not report[0]["complete"] or report[0]["unseen"] or any(v["continued"] for v in report[0]["violations"]):
        return f"steps not fully watched, or an unseen violation, in {j['key']}"
    mine = [r for r in rows if r.get("key") == j["key"]]
    if len(mine) != 1:
        return f"{len(mine)} rows for {j['key']}"
    if why := PI.stop_rules(mine, None, None, 0)["stop"]:
        return why
    if any(not (t.get("gates") or {}).get("source_replay", {}).get("ok") for t in mine[0].get("traces") or []):
        return f"the determinism replay did not reproduce the episode in {j['key']}"
    br = mine[0].get("branches") or {}
    if br.get("not_run_groups"):
        return f"groups not run in {j['key']}: {br['not_run_groups']}"
    for arm in ("HF", "PA"):
        for r, x in (((br.get("refusal") or {}).get("runs") or {}).get(arm) or {}).items():
            if any(a and not b for a, b in zip(x["goals_S"], x["goals_end"])):
                return f"{arm} lost a goal in {j['key']} repeat {r}"
    return None


def launch(spawn=None, clock=time.time, host=BN.wait_for_host):
    """Once, one worker at a time, hard cap."""
    import p1a_pilot as PP
    g = go_check()
    if not g["ok"]:
        sys.exit(f"not authorized: {g['why']}")
    pf = preflight()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "preflight.json").write_text(json.dumps(pf, indent=1, default=str) + "\n")
    if not pf["ok"]:
        sys.exit("preflight failed")
    run = {"experiment": EXPERIMENT, "go_sha256": g["go_sha256"], "cap_h": g["cap_h"], "processes": [], "finished": None, "end": None}

    def save():
        (OUT / "RUN.json").write_text(json.dumps(run, indent=1, default=str) + "\n")
    save()

    def default_spawn(job, log, left):
        env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")}
        env.update({**PP.RUN.DEFS["resources"]["env"], "PYTHONPATH": str(ROOT), "P1A_DEADLINE_EPOCH": str(time.time() + left - BN.END_MARGIN_S)})
        return subprocess.Popen([PP.RUN.DEFS["resources"]["interpreter"], str(HERE / "p2_bench.py"), "worker", str(job)], stdout=log, stderr=subprocess.STDOUT, cwd=ROOT, env=env)
    end, held = "complete", BN.OUT
    BN.OUT = OUT                                                        # the resource samples go to this run's directory
    try:
        for j in jobs():
            left = g["cap_h"] * 3600 - sum(p["seconds"] for p in run["processes"])
            why = [f"{left:.0f} s of the cap left"] if left < START_S else host()
            if why:
                end = f"job {j['job']} not started: {'; '.join(why)}"
                break
            t0, limit = clock(), min(left, TIMEOUT_S)
            with open(OUT / f"job{j['job']:02d}.log", "w") as log, BN.sampling(j["job"]):
                p = (spawn or default_spawn)(j["job"], log, limit)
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
            run["processes"].append({**j, "rc": rc, "seconds": round(clock() - t0, 1)})
            save()
            f = OUT / f"safety_w{j['job']:02d}.json"
            why = f"worker ended with {rc}" if rc != 0 else stop_reason(j, PP.rows(OUT / "roundfinal"), json.loads(f.read_text()) if f.exists() else None)
            if why:
                end = f"stopped at job {j['job']}: {why}"
                break
    finally:
        BN.OUT = held
        run["finished"], run["end"] = time.strftime("%Y-%m-%d %H:%M:%S"), end
        save()
    print("ATT4-P2A END:", end, flush=True)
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
