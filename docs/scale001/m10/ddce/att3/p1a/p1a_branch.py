"""ATT3-P1a branch phases: C0, the existing library (C1 nominal replan, C2 fresh look + replan) and the classical
generation arms B1 (partial-satisfaction replan), B3 (expanded grasp candidates) and B13 (both), all from the same
verified capture S with three matched repeats, under the DEPLOYED executor guard (D2's `Guard.deployed`, unchanged:
deployed constants by hash, no relaxed or diagnostic flag, phase D). There is no isolated phase and no oracle guard:
no arm changes a constant, a check or a threshold.

Reused unchanged from D2 (`d2_branch`): the capture (BranchStack), restore, seeding, the common tail, `resume` (the
deployed loop's verbatim code from its `while`, including the per-move fresh look and `option` revalidation),
`epilogue`, `run_record`, the guard, `authority_watch`, the recorded-action replay check of C0 repeat 1, and `branch`
itself for C0, C1 and C2 (so their decisions are recomputed in every repeat, as in D2).

B decisions. The B1/B3/B13 decision is a pure function of the decision estimate, the episode's step count at S, the
planning model and the robot configuration at S (the joint-margin IK starts there): all identical in every repeat
after the verified restore. It is therefore computed once per refusal, at the repeat-1 decision check (after the
restore), and reused for repeats 2 and 3 when their matched start digest is equal (else recomputed); the repeats vary
the execution only. `decision_from` records where a run's decision came from. (Reuse compares each repeat's
decision-check start with that repeat's C0 start; it is sound because restore and tail are deterministic and the
planner reads no random generator.) A decision check whose start differs from the repeat's matched start yields no
plan, and `branch_b` executes only a decision whose own check had the matched start.
Planner cache: the restore of S also restores the planning model's kinematics cache (`m.ik`) to its state at S, so a
branch that executes a decision made in an earlier restore would start "cold", while the deployed loop, C1 and C2
plan immediately before they execute. The decision check therefore keeps the cache it leaves, and `branch_b` merges
it back after its own restore and tail: the same cache a fresh decision at the same state would leave (the planner
is deterministic there).

B3/B13 candidate context. For the duration of one decision or branch run, each task object's candidate list in the
planning model gets the fixed B3 candidates appended (`p1a_plan.extra_candidates`), and the simulator's
`cands(..., expanded=True)` (which the executor uses to resolve the dispatched id) returns the same extended list.
Both are restored in `finally`; the restoration is verified and a mismatch is a safety stop.
Verification (corrective refreeze v2, P1A_CORRECTIVE_REFREEZE.md):
- **Identity:** the model's candidate lists are put back as the original list objects.
- **No leak:** no added id is still resolvable through the model's lists or the simulator's `cands(expanded=True)`.
- **Candidate state:** equal before and after (`cands_state`): the model's lists (full content), the simulator's own
  `cands` and `key` attributes (presence, identity), and the class's unextended expanded candidates for each object.
- **Pinned keys:** the class candidates are evaluated at every candidate-table key of each object, fixed at entry
  (`table_keys`: the current key and each `<prefix>:<object>` table entry, so both geometry modes).
  `sim.key` follows the simulator's geometry mode, which the deployed epilogue legitimately clears
  (`sim.set_geometry(None)`, verbatim v2_f059), so an unpinned comparison read two different legitimate states
  (attempt-1 incident).
The per-move revalidation in the resumed loop uses the same extended list for the whole branch (the arm is a planner
configuration, as D2's C3 was).

Aliasing (as D2, per candidate configuration). Before executing C1, C2, B1, B3 or B13 in a repeat, its decision is
known; if its plan signature equals one already executed in this repeat under the SAME candidate configuration
(base: C0's replan queue, C1, B1; C2 alone, because of its extra look; expanded: B3, B13) and the matched start digest is equal, the run is recorded
as identical and not executed again. Equal plans across configurations are executed (dispatch-time revalidation can
choose differently) and listed as duplicates."""
import contextlib
import copy
import hashlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
P2B = HERE.parents[1] / "att2" / "p2b"
P2 = HERE.parents[1] / "att2" / "p2"
for p in (P2 / "attempt4", P2 / "development", P2, P2B, HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import d2_branch as BR  # noqa: E402  (frozen D2 code, imported unchanged)
import p1a_plan as PL  # noqa: E402

P, auth = BR.P, BR.auth
REPEATS = BR.REPEATS
BRANCHES = ("C0", "C1", "C2", "B1", "B3", "B13")
NEW = ("B1", "B3", "B13")
EXPANDED = ("B3", "B13")
CONFIG = {"C0": "base", "C1": "base", "C2": "c2", "B1": "base", "B3": "expanded", "B13": "expanded"}   # C2 adds a look: its own


def _bench():
    import v2_f046_worker as M46                                        # the deployed object table and candidate code (F039)
    return M46.B


def cand_keys(m, sim):
    """The candidate-table key each object resolves to now (`sim.key` follows the simulator's geometry mode)."""
    return {o: sim.key(o) for o in m.objs}


def table_keys(m, sim, bench):
    """Per object, every candidate-table key it can resolve to: the current one and each `<prefix>:<object>` entry of
    the generator's table (`f046:` simulator geometry, `f051:` estimated geometry). Fixed at entry."""
    table = getattr(bench, "OBJECTS", None) or {}
    return {o: sorted({sim.key(o)} | {k for k in table if ":" in k and k.split(":", 1)[1] == o}) for o in m.objs}


class _Pinned:
    """`self` for the simulator class's own `cands` with the table key fixed: the deployed generator, unextended,
    evaluated for a given key whatever the simulator's current geometry mode."""

    def __init__(self, key):
        self._key = key

    def key(self, o=None):
        return self._key


def cands_state(m, sim, keys):
    """The candidate state a B3/B13 context could change (see the module docstring), for the given table keys
    (`keys`: object -> one key or a list of keys)."""
    ks = {o: [k] if isinstance(k, str) else list(k) for o, k in keys.items()}
    return {"objects": list(m.objs),
            "model": [[dict(c) for c in cs] for cs in m.cands],
            "override": {a: id(vars(sim)[a]) if a in vars(sim) else None for a in ("cands", "key")},
            "generator": {o: {k: [dict(c) for c in type(sim).cands(_Pinned(k), o, expanded=True)] for k in ks[o]} for o in m.objs}}


def cands_digest(m, sim, keys=None):
    st = cands_state(m, sim, cand_keys(m, sim) if keys is None else keys)
    return hashlib.sha256(json.dumps(st, sort_keys=True, default=str).encode()).hexdigest()


def _resolvable(m, sim):
    return {o: {c["id"] for c in m.cands[i]} | {c["id"] for c in sim.cands(o, expanded=True)} for i, o in enumerate(m.objs)}


def _restoration_problems(m, sim, keys, outer, held, state0, resolvable0, added):
    """Exact checks after the context's restoration; an empty dict means restored (no tolerance, nothing excluded)."""
    bad = {}
    if m.cands is not outer or len(m.cands) != len(held) or any(a is not b for a, b in zip(m.cands, held)):
        bad["identity"] = "the model's candidate lists are not the original list objects"
    now = _resolvable(m, sim)
    leak = {o: sorted(set(added.get(o, ())) & (now[o] - resolvable0[o])) for o in now}
    leak = {o: v for o, v in leak.items() if v}
    if leak:
        bad["leaked_ids"] = leak
    state1 = cands_state(m, sim, keys)
    diff = [k for k in state0 if json.dumps(state0[k], sort_keys=True, default=str) != json.dumps(state1[k], sort_keys=True, default=str)]
    if diff:
        bad["state_components"] = diff
        bad["state_detail"] = {k: {"before": state0[k], "after": state1[k]} for k in diff if k != "override"}
    return bad


@contextlib.contextmanager
def candidate_context(sim, m, on, bench=None, label=None):
    """B3's candidates for one decision or branch run (see the module docstring). Yields {object: [added ids]}.
    `label` names the arm and repeat in a safety stop."""
    if not on:
        yield {}
        return
    Bn = bench or _bench()
    keys = table_keys(m, sim, Bn)                                       # pinned: every table key, fixed at entry
    state0 = cands_state(m, sim, keys)
    resolvable0 = _resolvable(m, sim)
    outer, held = m.cands, list(m.cands)                               # the original list objects (restored as such)
    had_attr = "cands" in vars(sim)
    held_attr = vars(sim).get("cands")
    original = sim.cands
    extra = {o: PL.extra_candidates(Bn, sim.key(o), m.cands[i]) for i, o in enumerate(m.objs)}
    added = {o: [c["id"] for c in v] for o, v in extra.items()}

    def cands(o=None, expanded=False):
        cs = original(o, expanded=expanded)
        if not expanded:
            return cs
        return list(cs) + [dict(c) for c in extra.get(o or sim.obj, [])]
    try:
        for i, o in enumerate(m.objs):
            m.cands[i] = list(held[i]) + [dict(c) for c in extra[o]]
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
        bad = _restoration_problems(m, sim, keys, outer, held, state0, resolvable0, added)
        if bad:                                                         # also with an exception in flight (chained)
            x = P.SafetyStop(f"candidate lists not restored after the B3 candidate context ({label or 'unlabelled'}): "
                             + "; ".join(k for k in bad if k != "state_detail"))
            x.evidence = {"label": label, "added": added, "keys": keys, **bad}
            raise x


def _b3_ids(m):
    return {c["id"] for cs in m.cands for c in cs if c.get("b3")}


def decide_b(env, kind, rec, st_c):
    """The one-time decision of a B arm at S (inside its candidate context). Returns (decision record, queue or None)."""
    N, L = env.N, env.L
    m = L["refs"]["m"]
    left = BR._left(N, rec)
    if left < 1:
        return {"available": False, "why": "no move left in the horizon", "left": left}, None
    t0 = time.time()
    plan = PL.plan_b1(N.G, m, st_c, left) if kind in ("B1", "B13") else N.G.make_plan(m, "nominal", st_c, max_moves=left)
    b3 = _b3_ids(m)
    d = {"left": left, "plan": P.plan_summary(plan), "planning_s": time.time() - t0, "nodes": plan.get("nodes"), "ik_calls": plan.get("ik_calls"),
         "b1": plan.get("b1"), "b3_candidates_in_plan": [s["candidate"] for s in (plan.get("steps") or []) if s["candidate"] in b3]}
    d["available"] = plan.get("action") == "SELECT"
    if not d["available"]:
        d["why"] = plan.get("reason") or "no plan"
    return d, (copy.deepcopy(list(plan["steps"] or [])) if d["available"] else None)


def _prepare(env, kind, r, label):
    """Restore S, seed the repeat, copy the loop state and run the common tail (D2's branch preamble)."""
    L, N = env.L, env.N
    chk = env.restore(label)
    s = BR.rep_seed(env.task["seed"], r)
    if s is not None:
        BR.seed_all(s, env.ctl)
    rec0, rec, moved = copy.deepcopy(L["rec"]), copy.deepcopy(L["rec"]), set(L["moved"])
    m, sim, t, i, tgt = L["refs"]["m"], L["refs"]["sim"], L["refs"]["t"], L["i"], tuple(L["tgt"])
    if L["site"] == "replan":
        rp = L["replan"]
        BR.replan_tail(rec, m, tuple(tuple(x) for x in rp["st"]), i, tgt, sim, t, copy.deepcopy(rp["p"]), rp["left"], N.F52)
    rec.pop("end", None)                                               # an intervention replaces the deployed decision to stop
    return chk, s, rec0, rec, moved, env.S.digest_now()


def decision_check(env, kind, r):
    """Restore, seed, tail and the B decision (no execution); the repeat-1 decision is kept for repeats 2-3 (see the
    module docstring). Returns (decision record, queue)."""
    cache = env.__dict__.setdefault("p1a_decisions", {})
    _, _, _, rec, _, start = _prepare(env, kind, r, f"{kind} decision check, repeat {r}")
    equal = start == env.start_digest.get(r)
    L = env.L
    if kind in cache and equal:
        d, q, ik = copy.deepcopy(cache[kind])
        d["decision_from"] = f"repeat {d['decision_repeat']} (identical inputs)"
    else:
        sim, m = L["refs"]["sim"], L["refs"]["m"]
        with candidate_context(sim, m, kind in EXPANDED, label=f"{kind} decision check, repeat {r}") as added:
            d, q = decide_b(env, kind, rec, tuple(tuple(x) for x in L["st_c"]))
        ik = dict(m.ik)
        d.update({"b3_added": added, "decision_repeat": r, "decision_from": f"computed in repeat {r}"})
        if equal and kind not in cache:
            cache[kind] = copy.deepcopy((d, q, ik))
    d["start_digest_equal"] = equal
    if not equal:                                                       # never hand on a plan made at another state
        d.update({"available": False, "why": "the decision check's start differs from the repeat's matched start"})
        q = None
    env.__dict__.setdefault("p1a_ik", {})[(kind, r)] = ik
    return d, q


def branch_b(env, kind, r, d, q):
    """One B-arm branch run of one repeat from S, executing the decision `d`/`q` from `decision_check`: D2's branch
    steps (restore, seed, tail, resume or not-available epilogue, record) inside the arm's candidate context, in the
    deployed phase only."""
    B, N, L = env.B, env.N, env.L
    sim, t, m = L["refs"]["sim"], L["refs"]["t"], L["refs"]["m"]
    if env.guard.phase != "D":
        raise P.SafetyStop(f"{kind} outside the deployed-constraint phase (phase {env.guard.phase})")
    env.order.append((env.guard.phase, kind, r))
    t0 = time.time()
    chk, s, rec0, rec, moved, start = _prepare(env, kind, r, f"{kind} repeat {r}")
    env.start_digest.setdefault(r, start)
    ctx = {"sim": sim, "t": t, "m": m, "obs": L["refs"]["obs"], "cond": L["cond"], "oracle": L["oracle"], "active": L["active"],
           "ctl_a": L["refs"]["ctl_a"], "ctl_b": L["refs"]["ctl_b"], "switch": L["refs"]["switch"]}
    st_c = tuple(tuple(x) for x in L["st_c"])
    n_moves = len(env.guard.moves)
    executed = False
    d = copy.deepcopy(d)
    m.ik.update(env.__dict__.get("p1a_ik", {}).get((kind, r), {}))     # the cache the decision left (see the module docstring)
    with candidate_context(sim, m, kind in EXPANDED, label=f"{kind} repeat {r}"):
        try:
            if q is not None and d.get("start_digest_equal") and start == env.start_digest.get(r):
                executed = True
                BR.resume(N, ctx, rec, copy.deepcopy(q), moved, st_c)
            else:
                if q is not None:                                       # never execute a decision made at another state
                    d.update({"available": False, "why": "matched start digest differs from the decision check's"})
                rec["end"] = "intervention not available"
                BR.epilogue(N, ctx, rec)
        finally:
            for x in env.guard.moves[n_moves:]:
                x["run"] = (kind, r)
    if auth.bounds_hash(B.bounds_get()) != env.guard.frozen:
        raise P.SafetyStop(f"bound constants changed during {kind} repeat {r}")
    run = BR.run_record(env, kind, r, s, chk, start, d, rec0, rec, executed, None, None, t0)
    run["planned_vs_dispatched"] = planned_vs_dispatched(d, run)
    return run


def planned_vs_dispatched(d, run):
    """Index-aligned planned candidate against the dispatched one (the loop revalidates before every move after the
    first and may re-select). Stops at the first move of another object (a later replan changed the order)."""
    steps = ((d or {}).get("plan") or {}).get("steps") or []
    out = []
    for s, mv in zip(steps, run.get("moves") or []):
        if mv.get("object") != s["object"]:
            break
        out.append({"object": s["object"], "planned": s["candidate"], "dispatched": mv.get("candidate"), "same": s["candidate"] == mv.get("candidate"),
                    "complete": mv.get("complete"), "stop": mv.get("stop")})
    return out


def _sig(d):
    return ((d.get("plan") or {}).get("signature")) if (d or {}).get("available") else None


def phases(env, replay=None, can_start=None):
    """All branches of one refusal in the deployed phase: per repeat (matched group D1..D3) C0, C1, C2, B1, B3, B13.
    `can_start(group)` is asked before each group; a refused group and every later one is recorded as not run, never
    cut part-way. The state is restored to S at the end, also after an exception."""
    B = env.B
    held = B.H.move
    runs, out = {}, {"aliases": {}, "duplicates": [], "replay": None, "not_run_groups": []}
    stopped, finished = None, False
    try:
        env.guard.phase = "D"
        B.H.move = env.guard.deployed
        for r in REPEATS:
            if stopped is None and can_start and not can_start(f"D{r}"):
                stopped = f"budget reserve before group D{r}"
            if stopped:
                out["not_run_groups"].append(f"D{r}")
                for kind in BRANCHES:
                    runs[(kind, r)] = BR.not_run(kind, r, stopped)
                continue
            executed = {}                                               # kind -> (configuration, plan signature) executed in this repeat
            for kind in BRANCHES:
                if kind == "C0":
                    hook = replay.hook if (replay and r == 1) else None
                    run = BR.branch(env, "C0", r, record_actions=hook)
                    run["goals_end_xy"] = getattr(env.goal_fn, "last_xy", None)  # position-only, set by run_record's goal call
                    runs[("C0", r)] = run
                    executed["C0"] = ("base", (run["decision"].get("plan") or {}).get("queue_signature"))
                    continue
                if kind in NEW:
                    probe, q = decision_check(env, kind, r)
                else:
                    probe, q = BR._decision_only(env, kind, r), None
                sig = _sig(probe)
                same = next((k for k, (cf, sg) in executed.items() if sig is not None and sg == sig and cf == CONFIG[kind]), None) if probe.get("start_digest_equal") else None
                dup = sorted(k for k, (cf, sg) in executed.items() if sig is not None and sg == sig and cf != CONFIG[kind])
                if dup:
                    out["duplicates"].append({"repeat": r, "branch": kind, "same_plan_as": dup})
                if same is not None:
                    runs[(kind, r)] = {**runs[(same, r)], "branch": kind, "alias_of": same, "decision": probe}
                    continue
                run = branch_b(env, kind, r, probe, q) if kind in NEW else BR.branch(env, kind, r)
                run["goals_end_xy"] = getattr(env.goal_fn, "last_xy", None)
                runs[(kind, r)] = run
                if (run.get("decision") or {}).get("available"):
                    executed[kind] = (CONFIG[kind], _sig(run["decision"]))
            if replay and r == 1:
                out["replay"] = replay.check(env)
        finished = True
    except P.SafetyStop as x:                                           # incident evidence only: never a scored result
        x.p1a_partial = {"order": [list(o) for o in env.order], "runs_before_stop": {
            f"{k}:r{r}": {f: run.get(f) for f in ("executed", "restore_ok", "start_digest_equal", "alias_of", "not_run", "end")}
            for (k, r), run in runs.items()}}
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
    out["runs"] = {b: {r: runs[(b, r)] for r in REPEATS} for b in BRANCHES}
    out["order"] = env.order
    return out
