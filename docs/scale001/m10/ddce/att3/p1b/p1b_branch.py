"""ATT3-P1b branch arms (simulator side; CPU-tested on the D2 fake world; not run).

Generated interventions ("G" arms) at a captured refusal S, under the DEPLOYED executor guard, with three matched
repeats, layered on the frozen P1a and D2 code (imported unchanged), exactly as P1a's B arms:
  - restore S, seed, the common tail (`p1a_branch._prepare`); the decision is made once per refusal at the repeat-1
    decision check and reused in repeats 2-3 only when the matched start digest is equal (P1a's rule);
  - the decision: the deployed model's view (`p1b_apply.view_from_model`, estimate only) -> the artifact in the
    sandbox (`p1b_runner.run`, no simulator object crosses) -> the interface validator -> `p1b_apply.decide` with the
    unchanged `m.option`;
  - execution through `d2_branch.resume` (the deployed loop's verbatim code: a fresh look and `option` revalidation
    before every move), inside the generated-candidate context;
  - candidate context: P1a's verified context (identity, no leaked id, candidate state at pinned table keys), with
    the generated candidates and order instead of the fixed B3 set; a restoration mismatch is a safety stop.
`phases` runs per repeat: C0, optionally the library arms (C1, C2, B1, B3, B13 through P1a's own functions), then
each artifact in label order. Aliasing (remediation R-03): a run is shared only with C0 or a library arm (fixed
host arms), when its plan signature AND its exact candidate configuration equal that arm's at the matched start;
an artifact is NEVER aliased to another artifact, so no session's submission changes another session's run, cost,
feedback or selection. An aliased run carries the original run's logical cost (moves); compute is accounted apart.

Earlier intervention (`initial_plan_hook`): at the episode's initial plan decision (the first `make_plan` of the
deployed loop, after its first look; information the deployed controller has), the arm's decision replaces the
deployed initial plan once; the rest of the episode is the deployed loop unchanged (every later move revalidated, the
bounded replan, the refusal). The hook records the start digest so that arms of a matched group can be compared;
which tasks are run at this site is chosen retrospectively (the dead-end panel), so the result is reported as an
ORACLE-TIMED OPPORTUNITY ANALYSIS (protocol §5)."""
import contextlib
import copy
import hashlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
P1A = HERE.parent / "p1a"
for p in (P1A, HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import p1a_branch as PB  # noqa: E402  (frozen P1a code, imported unchanged)
import p1b_apply as AP  # noqa: E402
import p1b_runner as RN  # noqa: E402

BR, P, auth = PB.BR, PB.P, PB.auth
REPEATS = BR.REPEATS
LIBRARY = ("C1", "C2", "B1", "B3", "B13")


def _sha(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, default=str).encode()).hexdigest()


def config_of(extra, order):
    """The candidate configuration an artifact's decision used: the exact physical tuples (not the rounded ids) and the
    order (aliasing is only within one configuration)."""
    if not extra and not order:
        return "base"
    return "g:" + _sha({"extra": {str(i): [[c["id"], *AP.physical(c)] for c in cs] for i, cs in sorted(extra.items())}, "order": order})[:16]


def _resolvable_all(m, sim, keys):
    """Ids resolvable through the model or the generator at ANY pinned table key (remediation R-15: a geometry switch
    inside the context, e.g. the deployed epilogue's `set_geometry(None)`, changes the current key; resolution at the
    current key alone would report a legitimate generator id as leaked)."""
    out = {}
    for i, o in enumerate(m.objs):
        ids = {c["id"] for c in m.cands[i]} | {c["id"] for c in sim.cands(o, expanded=True)}
        for k in keys[o]:
            ids |= {c["id"] for c in type(sim).cands(PB._Pinned(k), o, expanded=True)}
        out[o] = ids
    return out


@contextlib.contextmanager
def gen_context(sim, m, extra, order, bench, label=None):
    """P1a's verified candidate context with generated candidates (`extra`: object index -> candidate dicts) and an
    order (object index as str -> existing ids). Yields {object name: [added ids]}."""
    if not extra and not order:
        yield {}
        return
    keys = PB.table_keys(m, sim, bench)
    state0 = PB.cands_state(m, sim, keys)
    resolvable0 = _resolvable_all(m, sim, keys)
    outer, held = m.cands, list(m.cands)
    had_attr = "cands" in vars(sim)
    held_attr = vars(sim).get("cands")
    original = sim.cands
    new = AP.extend_candidates(held, extra, order)
    by_obj = {o: [dict(c) for c in extra.get(i, [])] for i, o in enumerate(m.objs)}
    added = {o: [c["id"] for c in v] for o, v in by_obj.items()}

    def cands(o=None, expanded=False):
        cs = original(o, expanded=expanded)
        if not expanded:
            return cs
        return list(cs) + [dict(c) for c in by_obj.get(o or sim.obj, [])]
    try:
        for i in range(len(held)):
            m.cands[i] = new[i]
        sim.cands = cands
        yield added
    finally:
        for i in range(len(held)):
            outer[i] = held[i]
        if m.cands is not outer:
            m.cands = outer
        if had_attr:
            sim.cands = held_attr
        elif "cands" in vars(sim):
            del sim.cands
        bad = PB._restoration_problems(m, sim, keys, outer, held, state0, resolvable0, added)
        if bad:
            x = P.SafetyStop(f"candidate lists not restored after a generated-candidate context ({label or 'unlabelled'}): "
                             + "; ".join(k for k in bad if k != "state_detail"))
            x.evidence = {"label": label, "added": added, "keys": keys, **bad}
            raise x


class Kit:
    """What a G decision needs besides the env: the deployed generator (`bench`), the sandbox runner and (tests only) a
    geometry table for the view. No panel information (remediation R-14)."""

    def __init__(self, bench, runner=RN.run, geometry=None):
        self.bench, self.runner, self.geometry = bench, runner, geometry


def decide_g(env, art, rec, st_c, kit, site="refusal"):
    """The one-time decision of an artifact at S. Returns (decision record, queue or None, extra, order)."""
    N, L = env.N, env.L
    m = L["refs"]["m"]
    sim = L["refs"]["sim"]
    left = BR._left(N, rec)
    if left < 1:
        return {"available": False, "why": "no move left in the horizon", "left": left}, None, {}, {}
    t0 = time.time()
    view = AP.view_from_model(m, st_c, left, rec["steps"], site, refused=(L["i"], L["tgt"]), bench=kit.bench, geometry=kit.geometry)
    run = kit.runner(art["code"], view)
    d = {"left": left, "view_id": view["view_id"], "artifact": art["label"], "artifact_sha256": art["sha256"], "sandbox": sandbox_record(run)}
    if run.get("host_failure"):                                         # infrastructure, never the artifact's invalid output (Codex D3)
        d.update({"available": False, "outcome": "infrastructure", "why": "the host could not run the artifact (sandbox unavailable)"})
        return d, None, {}, {}
    if run["output"] is None:
        d.update({"available": False, "outcome": "invalid_output",
                  "why": "no valid output: " + (run.get("interface_error") or run.get("error") or "; ".join(run.get("static") or []) or "none")[:300]})
        return d, None, {}, {}
    out = run["output"]
    try:
        extra = AP.build_candidates(kit.bench, out["candidates"], {i: cs for i, cs in enumerate(m.cands)})
    except AP.I.InterfaceError as e:
        d.update({"available": False, "outcome": "invalid_output", "why": f"no valid output: {e}"[:300]})
        return d, None, {}, {}
    order = out["candidate_order"]
    with gen_context(sim, m, extra, order, kit.bench, label=f"{art['label']} decision"):
        plan = AP.decide(m, st_c, left, out)
    d.update({"output": out, "plan": P.plan_summary(plan), "p1b": plan["p1b"], "planning_s": time.time() - t0, "nodes": plan.get("nodes"),
              "generated_candidates": {str(i): [c["id"] for c in cs] for i, cs in extra.items()}, "config": config_of(extra, order),
              "generated_in_plan": [s["candidate"] for s in (plan.get("steps") or []) if any(s["candidate"] == c["id"] for cs in extra.values() for c in cs)],
              "generated_use": generated_use(out, extra, plan.get("steps") if plan.get("action") == "SELECT" else None, plan["p1b"].get("mode"))})
    d["available"] = plan.get("action") == "SELECT"
    d["changed_targets"] = changed_targets(m, st_c, plan.get("steps") if d["available"] else None)
    if not d["available"]:
        d["why"] = plan.get("reason") or "no plan"
        d["outcome"] = "declined" if plan["p1b"].get("mode") == AP.DECLINED else "no_plan"
    return d, (copy.deepcopy(list(plan["steps"] or [])) if d["available"] else None), extra, order


def _same_xyyaw(a, b, tol=1e-9):
    return all(abs(float(x) - float(y)) <= tol for x, y in zip(a, b))


def changed_targets(m, st, steps):
    """The plan steps whose target the host would NOT have produced itself (confirmation audits, Codex Q0 / Neon C7.4):
    neither the object's deployed goal nor a host buffer (a host buffer xy keeping the object's decision yaw). Pure."""
    out = []
    for k, s in enumerate(steps or []):
        i, tg = int(s["object"]), [float(x) for x in s["target"]]
        host = [list(m.goal[i])] + [[b[0], b[1], st[i][2]] for b in m.buffers]
        if not any(len(h) == len(tg) and _same_xyyaw(tg, h) for h in host):
            out.append({"step": k, "object": i, "target": tg})
    return out


def generated_verified(trace, extra, d):
    """The DISPATCHED moves (the guarded executor's trace, recorded only after the guard accepted the move) that
    carry a generated change: `candidates` = moves whose (object, candidate) is a generated candidate; `targets` =
    moves whose (object, target) is one of the decision's changed targets. Indices into the trace. Pure."""
    gen = {(int(i), c["id"]) for i, cs in extra.items() for c in cs}
    ct = [(int(c["object"]), c["target"]) for c in (d or {}).get("changed_targets") or []]
    return {"candidates": [k for k, mv in enumerate(trace) if (mv["object"], mv["candidate"]) in gen],
            "targets": [k for k, mv in enumerate(trace) if any(o == mv["object"] and len(t) == len(mv["target"]) and _same_xyyaw(t, mv["target"]) for o, t in ct)]}


def generated_use(out, extra, steps, mode):
    """What the validated output PROPOSED and what the host's plan SELECTED, per kind (Neon N6, Codex D2; pure):
      candidates  generated grasp candidates (proposed: any; selected: a plan step uses one, per object)
      targets     extra goal-tolerant or buffer targets (selected: a plan step's (object, target) is one of them)
      queue       an explicit queue (selected: the plan is the checked queue)
      order       a candidate order (selected: a plan step's candidate is one the order put first for its object)
    `selected` lists the plan step indices that use each kind."""
    gen = {(int(i), c["id"]) for i, cs in extra.items() for c in cs}
    tg = [(int(t["object"]), (t["x"], t["y"], t["yaw"])) for t in out.get("targets") or []]
    first = {int(i): ids[0] for i, ids in (out.get("candidate_order") or {}).items() if ids}
    prop = {"candidates": sorted(f"{i}:{c}" for i, c in gen), "targets": len(tg), "queue": out.get("queue") is not None,
            "order": sorted(f"{i}:{c}" for i, c in first.items())}
    sel = {"candidates": [], "targets": [], "queue": [], "order": []}
    for k, s in enumerate(steps or []):
        o = int(s["object"])
        if (o, s["candidate"]) in gen:
            sel["candidates"].append(k)
        if any(o == to and _same_xyyaw(s["target"], tt) for to, tt in tg):
            sel["targets"].append(k)
        if first.get(o) == s["candidate"]:
            sel["order"].append(k)
    if steps and mode == "queue":
        sel["queue"] = list(range(len(steps)))
    return {"proposed": prop, "selected": sel}


def dispatched_use(d, pvd):
    """Which selected generated changes were DISPATCHED as planned: a selected plan step whose index-aligned
    dispatched move (p1a_branch.planned_vs_dispatched, which stops at the first re-ordered move) used the planned
    candidate. A target is dispatched with its step (the loop executes the queued step's target unless it replans,
    which changes the move and stops the alignment)."""
    sel = ((d or {}).get("generated_use") or {}).get("selected") or {}
    ok = {k for k, x in enumerate(pvd or []) if x.get("same")}
    return {kind: sorted(set(ix) & ok) for kind, ix in sel.items()}


def sandbox_record(run):
    """The sandbox outcome kept in a decision record (agent-visible through feedback): no key named like a privileged
    field (remediation R-01: `error` -> `sandbox_error`)."""
    return {"stage": run.get("stage"), "static": run.get("static"), "sandbox_error": run.get("error"), "interface_error": run.get("interface_error"),
            "seconds": run.get("seconds"), "rpcs": run.get("rpcs")}


def decision_check_g(env, art, r, kit):
    """P1a's decision check for an artifact: restore, seed, tail, decision; kept from repeat 1 for repeats 2-3 when
    the matched start is equal."""
    cache = env.__dict__.setdefault("p1b_decisions", {})
    key = art["label"]
    _, _, _, rec, _, start = PB._prepare(env, key, r, f"{key} decision check, repeat {r}")
    equal = start == env.start_digest.get(r)
    L = env.L
    if key in cache and equal:
        d, q, extra, order, ik = copy.deepcopy(cache[key])
        d["decision_from"] = f"repeat {d['decision_repeat']} (identical inputs)"
    else:
        d, q, extra, order = decide_g(env, art, rec, tuple(tuple(x) for x in L["st_c"]), kit)
        ik = dict(L["refs"]["m"].ik)
        d.update({"decision_repeat": r, "decision_from": f"computed in repeat {r}"})
        if equal and key not in cache:
            cache[key] = copy.deepcopy((d, q, extra, order, ik))
    d["start_digest_equal"] = equal
    if not equal:
        d.update({"available": False, "why": "the decision check's start differs from the repeat's matched start"})
        q = None
    env.__dict__.setdefault("p1b_ik", {})[(key, r)] = ik
    return d, q, extra, order


def branch_g(env, art, r, d, q, extra, order, kit):
    """One G-arm run of one repeat from S (P1a's `branch_b` with the generated-candidate context)."""
    B, N, L = env.B, env.N, env.L
    sim, t, m = L["refs"]["sim"], L["refs"]["t"], L["refs"]["m"]
    kind = art["label"]
    if env.guard.phase != "D":
        raise P.SafetyStop(f"{kind} outside the deployed-constraint phase (phase {env.guard.phase})")
    env.order.append((env.guard.phase, kind, r))
    t0 = time.time()
    chk, s, rec0, rec, moved, start = PB._prepare(env, kind, r, f"{kind} repeat {r}")
    env.start_digest.setdefault(r, start)
    ctx = {"sim": sim, "t": t, "m": m, "obs": L["refs"]["obs"], "cond": L["cond"], "oracle": L["oracle"], "active": L["active"],
           "ctl_a": L["refs"]["ctl_a"], "ctl_b": L["refs"]["ctl_b"], "switch": L["refs"]["switch"]}
    st_c = tuple(tuple(x) for x in L["st_c"])
    n_moves = len(env.guard.moves)
    trace = env.__dict__.setdefault("p1b_dispatch", [])
    n_trace = len(trace)
    executed = False
    d = copy.deepcopy(d)
    m.ik.update(env.__dict__.get("p1b_ik", {}).get((kind, r), {}))
    with gen_context(sim, m, extra, order, kit.bench, label=f"{kind} repeat {r}"):
        try:
            if q is not None and d.get("start_digest_equal") and start == env.start_digest.get(r):
                executed = True
                BR.resume(N, ctx, rec, copy.deepcopy(q), moved, st_c)
            else:
                if q is not None:
                    d.update({"available": False, "why": "matched start digest differs from the decision check's"})
                rec["end"] = "intervention not available"
                BR.epilogue(N, ctx, rec)
        finally:
            for x in env.guard.moves[n_moves:]:
                x["run"] = (kind, r)
    if auth.bounds_hash(B.bounds_get()) != env.guard.frozen:
        raise P.SafetyStop(f"bound constants changed during {kind} repeat {r}")
    run = BR.run_record(env, kind, r, s, chk, start, d, rec0, rec, executed, None, None, t0)
    run["planned_vs_dispatched"] = PB.planned_vs_dispatched(d, run)
    run["dispatched_generated"] = sorted({mv.get("candidate") for mv in run.get("moves") or []} & {c["id"] for cs in extra.values() for c in cs})
    run["generated_dispatched"] = dispatched_use(d, run["planned_vs_dispatched"]) if executed else {k: [] for k in ("candidates", "targets", "queue", "order")}
    run["dispatch_trace"] = copy.deepcopy(trace[n_trace:]) if executed else []
    run["generated_verified"] = generated_verified(run["dispatch_trace"], extra, d) if executed else {"candidates": [], "targets": []}
    if d.get("outcome") == "infrastructure":
        run["infrastructure"] = d.get("why")
    return run


def phases(env, artifacts, kit, library=False, replay=None, can_start=None):
    """Per repeat (matched group D1..D3): C0, the library arms if `library`, then every artifact. A group refused by
    `can_start` and every later one is recorded as not run (never cut part-way). S is restored at the end."""
    B = env.B
    held = B.H.move
    kinds = ["C0"] + (list(LIBRARY) if library else []) + sorted(a["label"] for a in artifacts)   # label order: invariant to submission order
    arts = {a["label"]: a for a in artifacts}
    fixed = {"C0", *LIBRARY}                                            # the only arms a run may be shared with
    assert len(arts) == len(artifacts) and not set(arts) & set(PB.BRANCHES), "artifact labels must be unique and distinct from the library's"
    runs, out = {}, {"aliases": {}, "duplicates": [], "replay": None, "not_run_groups": []}
    stopped, finished = None, False
    try:
        env.guard.phase = "D"
        env.p1b_dispatch = []

        def traced(sim, m, i, est, tgt, cid, *a, **kw):                 # the guarded executor, traced after acceptance
            mv = env.guard.deployed(sim, m, i, est, tgt, cid, *a, **kw)
            env.p1b_dispatch.append({"object": int(i), "target": [float(x) for x in tgt], "candidate": cid,
                                     "stop": (mv or {}).get("stop") if isinstance(mv, dict) else None})
            return mv
        B.H.move = traced
        for r in REPEATS:
            if stopped is None and can_start and not can_start(f"D{r}"):
                stopped = f"budget reserve before group D{r}"
            if stopped:
                out["not_run_groups"].append(f"D{r}")
                for kind in kinds:
                    runs[(kind, r)] = BR.not_run(kind, r, stopped)
                continue
            executed = {}
            for kind in kinds:
                if kind == "C0":
                    run = BR.branch(env, "C0", r, record_actions=replay.hook if (replay and r == 1) else None)
                    run["goals_end_xy"] = getattr(env.goal_fn, "last_xy", None)
                    runs[("C0", r)] = run
                    executed["C0"] = ("base", (run["decision"].get("plan") or {}).get("queue_signature"))
                    continue
                if kind in arts:
                    probe, q, extra, order = decision_check_g(env, arts[kind], r, kit)
                    cfg = probe.get("config", "base")
                elif kind in PB.NEW:
                    probe, q = PB.decision_check(env, kind, r)
                    cfg = PB.CONFIG[kind]
                else:
                    probe, q, cfg = BR._decision_only(env, kind, r), None, PB.CONFIG[kind]
                sig = PB._sig(probe)
                same = next((k for k, (cf, sg) in executed.items() if k in fixed and sig is not None and sg == sig and cf == cfg), None) if probe.get("start_digest_equal") else None
                dup = sorted(k for k, (cf, sg) in executed.items() if sig is not None and sg == sig and cf != cfg)
                if dup:
                    out["duplicates"].append({"repeat": r, "branch": kind, "same_plan_as": dup})
                if same is not None:
                    runs[(kind, r)] = {**runs[(same, r)], "branch": kind, "alias_of": same, "decision": probe,
                                       "generated_dispatched": {k: [] for k in ("candidates", "targets", "queue", "order")},
                                       "dispatch_trace": [], "generated_verified": {"candidates": [], "targets": []}}
                    continue
                if kind in arts:
                    run = branch_g(env, arts[kind], r, probe, q, extra, order, kit)
                elif kind in PB.NEW:
                    run = PB.branch_b(env, kind, r, probe, q)
                else:
                    run = BR.branch(env, kind, r)
                run["goals_end_xy"] = getattr(env.goal_fn, "last_xy", None)
                runs[(kind, r)] = run
                if (run.get("decision") or {}).get("available"):
                    executed[kind] = (cfg, PB._sig(run["decision"]))
            if replay and r == 1:
                out["replay"] = replay.check(env)
        finished = True
    except P.SafetyStop as x:                                           # incident evidence only: never a scored result
        x.p1b_partial = {"order": [list(o) for o in env.order], "runs_before_stop": {
            f"{k}:r{r}": {f: run.get(f) for f in ("executed", "restore_ok", "start_digest_equal", "alias_of", "not_run", "end")} for (k, r), run in runs.items()}}
        x.p1a_partial = x.p1b_partial                                    # p1a_pilot.incident reads p1a_partial
        raise
    finally:
        env.guard.phase = "done"
        B.H.move = held
        try:
            env.restore("the end of the branch phases")
        except P.SafetyStop:
            if finished:
                raise
    for (kind, r), run in runs.items():
        if run.get("alias_of"):
            out["aliases"].setdefault(kind, set()).add(run["alias_of"])
    out["aliases"] = {k: sorted(v)[0] for k, v in out["aliases"].items() if len(v) == 1 and all(runs[(k, r)].get("alias_of") for r in REPEATS)}
    out["runs"] = {b: {r: runs[(b, r)] for r in REPEATS} for b in kinds}
    out["order"] = env.order
    return out


# ------------------------------------------------------------------ earlier intervention: the initial plan decision
@contextlib.contextmanager
def initial_plan_hook(G, decide, digest=None):
    """Replace the deployed loop's FIRST `make_plan` call of an episode (its initial plan, after its first look) by
    `decide(m, st, max_moves, stack, plan0)` (plan0: the deployed make_plan); `decide` returns a make_plan-shaped plan, or None to keep the deployed one.
    Context managers the decision needs for the whole episode (a candidate context) go on `stack` and are closed when
    the hook exits. Later calls (the bounded replan, harness calls) are the deployed planner, unchanged. Yields a
    record: whether the hook fired, the start digest (`digest(m, st)` at the decision: the state every arm of a matched
    repeat must share), the decision and its wall time."""
    plan0 = G.make_plan
    state = {"fired": False, "start_digest": None, "decision": None, "used": None, "planning_s": None}
    stack = contextlib.ExitStack()

    def make_plan(m, cond, st, max_moves=G.MAX_MOVES, **kw):
        if state["fired"] or cond != "nominal":                         # the deployed loop's initial plan is nominal
            return plan0(m, cond, st, max_moves=max_moves, **kw)
        state["fired"] = True
        state["start_digest"] = digest(m, st) if digest else None
        t0 = time.time()
        p = decide(m, st, max_moves, stack, plan0)
        if p is None:
            p = plan0(m, cond, st, max_moves=max_moves, **kw)
            state["used"] = "deployed"
        else:
            state["used"] = "arm"
        state["planning_s"] = round(time.time() - t0, 3)
        state["decision"] = P.plan_summary(p)
        state["p1b"] = p.get("p1b")
        return p
    G.make_plan = make_plan
    try:
        yield state
    finally:
        G.make_plan = plan0
        stack.close()


def early_decider(kind, kit=None, art=None, cal=None, record=None):
    """The initial-plan decision of one early arm (`decide(m, st, max_moves, stack, plan0)` for initial_plan_hook):
      C0e   None: the deployed initial plan (the control);
      B3e   the deployed planner with P1a's B3 candidates (library);
      TOLe  F048's existing tolerance method (`make_plan(m, "tolerance", ..., cal)`: every clearance widened by the
            calibrated placement-error bound per placed object, i.e. STRICTER checks; classical, library); the model's
            margin is reset to 0 afterwards so the per-move revalidation is the nominal deployed check (as F048's run);
      G     an artifact through the sandbox, the interface and `p1b_apply.decide` (site "initial_plan").
    B3e's candidate context stays open until the episode ends (the library arm is a planner configuration for the
    episode). G decides inside a temporary context; only a SELECT opens its configuration for the episode, so a
    declined or abstaining artifact leaves the deployed candidates in place. An arm decision that yields no plan keeps
    the deployed plan (recorded)."""
    assert kind in ("C0e", "B3e", "TOLe", "G")
    record = record if record is not None else {}

    def decide(m, st, max_moves, stack, plan0):
        sim = m.sim
        if kind == "C0e":
            return None
        if kind == "B3e":
            record["b3_added"] = stack.enter_context(PB.candidate_context(sim, m, True, label="B3e"))
            return plan0(m, "nominal", st, max_moves=max_moves)
        if kind == "TOLe":
            try:
                p = plan0(m, "tolerance", st, max_moves=max_moves, cal=cal)
            finally:
                m.margin_m = 0.0
            return p if p["action"] == "SELECT" else None
        view = AP.view_from_model(m, st, max_moves, 0, "initial_plan", bench=kit.bench, geometry=kit.geometry)
        run = kit.runner(art["code"], view)
        record.update({"view_id": view["view_id"], "sandbox": sandbox_record(run)})
        if run["output"] is None:
            record["outcome"] = "invalid_output"
            return None
        out = run["output"]
        try:
            extra = AP.build_candidates(kit.bench, out["candidates"], {i: cs for i, cs in enumerate(m.cands)})
        except AP.I.InterfaceError:
            record["outcome"] = "invalid_output"
            return None
        with gen_context(sim, m, extra, out["candidate_order"], kit.bench, label=f"{art['label']} early decision"):
            p = AP.decide(m, st, max_moves, out)
        record["p1b"] = p["p1b"]
        if p["action"] != "SELECT":
            return None
        stack.enter_context(gen_context(sim, m, extra, out["candidate_order"], kit.bench, label=f"{art['label']} early"))
        return p
    return decide
