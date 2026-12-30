#!/usr/bin/env python3
"""ARL000 (agent-level RL feasibility) simulator side. FEASIBILITY ONLY: no policy is trained, no controller, planner,
monitor, evaluator or checkpoint is changed, and nothing here is a candidate for adoption.

Everything that decides or executes is V2's, imported unchanged: F047's prediction model, move check and multi-step
search (v2_f047_worker.Model / plan_multistep), F046's simulator and move (v2_f046_worker.MultiSim / move), the adopted
policy (docs/v2_baseline_policy.json, served as joint_s1000) and evaluator v2-sym (v2_f065_evaluator). New here:
a task generator and reset for FOUR and FIVE task objects (F047's are written for three), a longer step budget, and
read-only analysis.

Information: exact object poses (F047's setting, noise level L0) for every planner and every condition. Nothing in
this file has more information than another condition; there is no oracle condition.

  python arl000_worker.py tasks   <out.json> <first_seed> <per_kind>            the development suite (4 and 5 objects)
  python arl000_worker.py plan    <out.jsonl> <tasks.json> <first> <n>          plan-level analysis, no execution
  python arl000_worker.py abstract <out.jsonl> <tasks.json> <first> <n> <errors.json>   the planner's model as a skill-level simulator with measured noise
  python arl000_worker.py compose <out.jsonl> <tasks.json> <first> <n> conds=once,replan [scripted=1]
                                  (every move, plan and reset is timed; scripted=1 uses the scripted experts, which do not render)

Conditions (closed loop, same model, same information):
  once     plan with F047's search at its own limits (4000 nodes, 60 s); execute; verify each next move on the observed
           scene; end at a refused or failed move. This is how the F063 stack sequences (it does not replan).
  replan   reference: the same search with a larger budget; after a refused or failed (not stopped) move, plan again
           from the observed scene with the moves the budget still allows, as often as needed.
A monitor stop ends an episode in every condition."""
import contextlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import v2_f047_worker as F  # noqa: E402

M, K35, Wk = F.M, F.K35, F.Wk
OBJECTS = ["cookie_dough", "ice_cube_m", "ice_cube_l", "ice_cube_s", "sugar_cube"]     # the low objects of F055-F067's scenes
KINDS = ["cycle", "two_swaps", "swap_cycle", "chain", "crowded"]
STEPS_PER_MOVE = F.PRED_STEPS_PER_MOVE                                  # 180, F047's planning estimate
MOVE_BUDGET = {4: 8, 5: 10}                                             # high-level actions allowed; the step budget is this times 180
SEP_M = 0.085                                                           # starts and destinations at least this far apart (F047: 0.10; its crowded kind: 0.08)
REF_NODES, REF_SECONDS = 60000, 300.0                                   # the reference search's budget (F047's own: 4000 nodes, 60 s)
RANDOM_ROLLOUTS = 100


def step_budget(n):
    return MOVE_BUDGET[n] * STEPS_PER_MOVE


# --------------------------------------------------------------------------------------------------------------- tasks
def structure(kind, n):
    """(on, free): `on` maps object i to the object whose START its destination is on; `free` objects get a free
    destination. cycle: one n-cycle. two_swaps: (0 1)(2 3). swap_cycle: (0 1) and a cycle of the rest (n = 5) or a
    chain 2 -> 3 (n = 4). chain: i -> i + 1, the last free (ordering only, no temporary placement needed).
    crowded: a swap (0 1); the others have free destinations 8-11 cm from the swap's starts."""
    if kind == "cycle":
        return {i: (i + 1) % n for i in range(n)}, []
    if kind == "two_swaps":
        return {0: 1, 1: 0, 2: 3, 3: 2}, list(range(4, n))
    if kind == "swap_cycle":
        return ({0: 1, 1: 0, 2: 3, 3: 4, 4: 2}, []) if n == 5 else ({0: 1, 1: 0, 2: 3}, [3])
    if kind == "chain":
        return {i: i + 1 for i in range(n - 1)}, [n - 1]
    if kind == "crowded":
        return {0: 1, 1: 0}, list(range(2, n))
    raise ValueError(kind)


def min_moves(kind, n):
    """Lower bound on moves from the dependency structure alone: one per object, plus one per cycle."""
    on, _ = structure(kind, n)
    seen, cycles = set(), 0
    for i in on:
        j, path = i, []
        while j in on and j not in path:
            path.append(j)
            j = on[j]
        if j in path and j not in seen:
            cycles += 1
            seen.update(path[path.index(j):])
    return n + cycles


def task(seed, kind, n):
    r = np.random.default_rng([1000, int(seed), KINDS.index(kind), int(n)])
    BOX = F.BOX
    far = lambda a, b, m: np.linalg.norm(np.asarray(a) - np.asarray(b)) >= m     # noqa: E731
    pt = lambda: np.array([r.uniform(*BOX[0]), r.uniform(*BOX[1])])              # noqa: E731
    inside = lambda p: BOX[0][0] <= p[0] <= BOX[0][1] and BOX[1][0] <= p[1] <= BOX[1][1]     # noqa: E731

    def near(c, lo, hi):
        a = r.uniform(-np.pi, np.pi)
        return np.asarray(c) + r.uniform(lo, hi) * np.array([np.cos(a), np.sin(a)])
    on, free = structure(kind, n)
    objs = [OBJECTS[k] for k in r.permutation(len(OBJECTS))[:n]]
    for _ in range(40000):
        s = [pt() for _ in range(n)]
        if not all(far(s[i], s[j], SEP_M) for i in range(n) for j in range(i)):
            continue
        d = [near(s[on[i]], 0.0, 0.03) if i in on else (near(s[int(r.integers(0, 2))], 0.08, 0.11) if kind == "crowded" else pt()) for i in range(n)]
        if not all(inside(x) for x in d) or not all(far(d[i], s[i], K35.MIN_TRANSPORT_M) for i in range(n)):
            continue
        if not all(far(d[i], d[j], SEP_M) for i in range(n) for j in range(i)):
            continue
        if not all(far(d[i], s[j], SEP_M) for i in range(n) for j in range(n) if i != j and on.get(i) != j):
            continue
        base = Wk.scene_for(seed, objs[0])
        return {"id": f"{kind}{n}_{seed}", "seed": int(seed), "kind": kind, "n": int(n), "objects": objs, "start": [x.tolist() for x in s], "yaw": [float(r.uniform(-np.pi / 4, np.pi / 4)) for _ in range(n)],
                "dest": [{"xy": d[i].tolist(), "yaw": float(r.uniform(-K35.DEST_YAW, K35.DEST_YAW)), "radius_m": K35.REGION_RADIUS_M} for i in range(n)], "stay": [False] * n,
                "arm_start": base["start"], "grasp": base["grasp"], "min_moves_structure": min_moves(kind, n), "move_budget": MOVE_BUDGET[n], "step_budget": step_budget(n)}
    return None


class Sim(M.MultiSim):
    def true_pose(self, o):
        """For the evaluator only (v2_f065_evaluator.installed reads it)."""
        return M.MultiSim.pose_of(self, o)


def reset_n(sim, t):
    """v2_f046_worker.reset3 for any number of task objects."""
    objs, n = t["objects"], len(t["objects"])
    if sim.obj != objs[0]:
        sim.activate(objs[0])
    scene = {"cube_xy": t["start"][0], "cube_yaw": t["yaw"][0], "start": t["arm_start"], "grasp": t["grasp"], "destination": t["dest"][0], "object": objs[0], "reset_seed": t["seed"],
             "others": {objs[i]: (t["start"][i], t["yaw"][i]) for i in range(1, n)}}
    r0 = sim.reset_task(scene)
    goals = [{"dest": t["dest"][i], "yaw_goal": M._yaw(sim.pose_of(objs[i])[1]) + t["dest"][i]["yaw"]} for i in range(n)]
    return r0, goals


SLOTS_DX = (-0.24, -0.12, 0.0, 0.12, 0.24)                              # initial slots for five objects (the existing scene has four: -0.18, -0.06, 0.06, 0.18)


@contextlib.contextmanager
def five_slots():
    """The existing counter scene (f040_robocasa_worker) pairs its objects with FOUR initial slots, so a fifth object
    is silently not created. For the block only, in this process: the same scene class with five slots. Nothing else
    of the scene differs; the slots only matter until the first reset, which sets every object's pose itself."""
    V1C, make0 = Wk.V1C, Wk.V1C._make_scene_class

    def make():
        import os
        Base = make0()

        class ARL000Counter5(Base):
            def _get_obj_cfgs(self):
                return [dict(name=k, obj_groups=os.path.join(V1C.ASSET_ROOT, V1C.MODELS[k]), graspable=True,
                             placement=dict(fixture=self.counter, sample_region_kwargs=dict(ref=self.counter), size=(0.6, 0.3), pos=(0, -1.0), offset=(dx, 0.0)))
                        for k, dx in zip(V1C.ACTIVE, SLOTS_DX)]
        return ARL000Counter5
    V1C._make_scene_class = make
    try:
        yield
    finally:
        V1C._make_scene_class = make0


def _sim_for(t, sims):
    """One simulator at a time: a kitchen simulator holds about 2.5 GB, and the suite's object lists differ from task to
    task, so the previous one is released when the list changes."""
    key = tuple(t["objects"])
    if key not in sims:
        import gc
        for k in list(sims):
            old = sims.pop(k)
            with contextlib.suppress(Exception):
                old.env.close()
            del old
        gc.collect()
        if len(key) > 4:
            with five_slots():
                sims[key] = Sim(list(key))
        else:
            sims[key] = Sim(list(key))                                  # four objects: the existing scene, unchanged
    return sims[key]


# ------------------------------------------------------------------------------------------------------------ planning
@contextlib.contextmanager
def search_budget(nodes, seconds):
    """F047's search with another node and time budget, in this process, for the block only."""
    old = (F.MAX_NODES, F.MAX_PLAN_S)
    F.MAX_NODES, F.MAX_PLAN_S = nodes, seconds
    try:
        yield
    finally:
        F.MAX_NODES, F.MAX_PLAN_S = old


def plan(m, st, max_moves, reference=False):
    if max_moves < 1:
        return {"action": "ABSTAIN", "steps": None, "reason": "no move left in the budget", "nodes": 0, "planning_s": 0.0, "max_moves": int(max_moves)}
    if not reference:
        return F.make_plan(m, "multistep", st, max_moves)
    with search_budget(REF_NODES, REF_SECONDS):
        return F.make_plan(m, "multistep", st, max_moves)


def actions(m, st):
    """Every high-level action the interface offers in `st`: object i to its goal (if not there) or to a cell of
    F047's grid of temporary placements; with the move check's verdict."""
    out = []
    for i in range(m.n):
        tg = ([(m.goal[i], "goal")] if not m.satisfied(i, st) else []) + [((b[0], b[1], st[i][2]), "buffer") for b in m.buffers]
        for tgt, kind in tg:
            out.append({"object": i, "target": [float(x) for x in tgt], "kind": kind, "feasible": m.option(i, st, tgt) is not None})
    return out


def analyse(m, st0, budget, rng):
    """Plan-level decision structure in the planner's own model (no execution): the F047 search at its own budget and
    with the reference budget; and, along the reference sequence, what every feasible action at each decision leads
    to (the shortest continuation the reference search finds, within the moves left)."""
    p0 = plan(m, st0, budget)
    out = {"f047": {k: v for k, v in p0.items() if k != "steps"}}
    ref = plan(m, st0, budget, reference=True)
    out["reference"] = {k: v for k, v in ref.items() if k != "steps"}
    out["f047"]["moves"] = len(p0["steps"]) if p0["action"] == "SELECT" else None
    out["reference"]["moves"] = len(ref["steps"]) if ref["action"] == "SELECT" else None
    out["decisions"] = []
    if ref["action"] != "SELECT":
        return out
    st, best = st0, len(ref["steps"])
    for k, s in enumerate(ref["steps"]):
        left = budget - k
        acts = [a for a in actions(m, st) if a["feasible"]]
        by_obj = {}
        for a in acts:
            with search_budget(8000, 20.0):
                r = plan(m, m.apply(st, a["object"], tuple(a["target"])), left - 1) if not all(m.satisfied(i, m.apply(st, a["object"], tuple(a["target"]))) for i in range(m.n)) else {"action": "SELECT", "steps": []}
            cost = (1 + len(r["steps"])) if r["action"] == "SELECT" else None
            a["total_moves_if_taken"] = None if cost is None else k + cost
            a["outcome"] = "dead end within the budget" if cost is None else "shortest" if k + cost == best else "longer"
            a["unresolved"] = r.get("reason") == "planning budget"
            key = (a["object"], a["kind"])
            by_obj.setdefault(key, []).append(a["outcome"])
        c = {o: sum(a["outcome"] == o for a in acts) for o in ("shortest", "longer", "dead end within the budget")}
        out["decisions"].append({"index": k, "moves_left": left, "feasible_actions": len(acts), "all_actions": len(actions(m, st)), **c, "unresolved": sum(a["unresolved"] for a in acts),
                                 "object_choices": {f"{o}:{kd}": {x: v.count(x) for x in set(v)} for (o, kd), v in by_obj.items()},
                                 "chosen": {"object": s["object"], "buffer": s["buffer"]}})
        st = m.apply(st, s["object"], tuple(s["target"]))
    # how often undirected choices succeed: uniformly random feasible actions, and a greedy rule (a feasible goal move if there is one, else a random feasible temporary placement)
    for name in ("random", "greedy"):
        ok, moves = 0, []
        for _ in range(RANDOM_ROLLOUTS):
            st, n = st0, 0
            while n < budget and m.unsat(st):
                acts = [a for a in actions(m, st) if a["feasible"]]
                if name == "greedy":
                    g = [a for a in acts if a["kind"] == "goal"]
                    acts = g or acts
                if not acts:
                    break
                a = acts[int(rng.integers(len(acts)))]
                st, n = m.apply(st, a["object"], tuple(a["target"])), n + 1
            if not m.unsat(st):
                ok, moves = ok + 1, moves + [n]
        out[name] = {"rollouts": RANDOM_ROLLOUTS, "solved": ok, "mean_moves_when_solved": float(np.mean(moves)) if moves else None}
    return out


def plan_level(out, tasks, first, n):
    import v2_f035_worker as X35
    ts, done, sims = json.loads(Path(tasks).read_text())[first:first + n], X35._append(out, "id"), {}
    with open(out, "a") as f:
        for t in ts:
            if t["id"] in done:
                continue
            sim = _sim_for(t, sims)
            t0 = time.time()
            r0, goals = reset_n(sim, t)
            rec = {"id": t["id"], "kind": t["kind"], "n": t["n"], "seed": t["seed"], "valid": bool(r0["valid"]), "reset_s": time.time() - t0, "min_moves_structure": t["min_moves_structure"], "move_budget": t["move_budget"]}
            if r0["valid"]:
                m = F.Model(sim, t, goals)
                t1 = time.time()
                rec.update(analyse(m, m.observe(), t["move_budget"], np.random.default_rng([1000, t["seed"]])))
                rec.update({"analysis_s": time.time() - t1, "move_checks": int(m.nodes), "ik_calls": int(m.ik_calls)})
            f.write(json.dumps(rec, default=float) + "\n")
            f.flush()
            print(t["id"], rec["valid"], (rec.get("f047") or {}).get("action"), (rec.get("f047") or {}).get("moves"), (rec.get("reference") or {}).get("moves"), (rec.get("random") or {}).get("solved"), (rec.get("greedy") or {}).get("solved"),
                  round(rec.get("analysis_s", 0)), flush=True)


# ----------------------------------------------------------------------------------------------------------- execution
def satisfied_sym(m, objs, st):
    """The episode's goal test under v2-sym: F047's position tolerance, the evaluator's yaw error."""
    import v2_f065_evaluator as EV
    return [bool(np.hypot(st[i][0] - g[0], st[i][1] - g[1]) <= F.SATISFIED_M and EV.yaw_error(o, st[i][2], g[2]) <= F.SATISFIED_YAW) for i, (o, g) in enumerate(zip(objs, m.goal))]


def _st(st):
    return [[float(v) for v in s[:3]] for s in st]


def _slack(m, i, st, tgt):
    """F060's read-only margins of a move in the planner's model (clearances and joint margin of the best candidate)."""
    import types

    import v2_f060_worker as D
    try:
        if not hasattr(m, "_f052"):
            m._f052 = types.SimpleNamespace(obstacles=[])               # F060's helper reads F052's extra obstacles; there are none here
        return D.move_slack(m, i, tuple(tuple(s) for s in st), tuple(tgt))
    except Exception as e:                                              # a record, never a reason to end an episode
        return {"error": repr(e)[:120]}


def run(sim, t, cond, ctl_a, ctl_b, switch=None, clock=None):
    """One episode (v2_f047_worker.run's loop for n objects and the task's budgets). `clock`: wall-time accounting."""
    import v2_f065_evaluator as EV
    t0 = time.time()
    r0, goals = reset_n(sim, t)
    rec = {"valid": bool(r0["valid"]), "condition": cond, "reset_hash": r0["state_hash"], "moves": [], "plans": [], "steps": 0, "complete": False, "replans": 0, "decisions": [], "reset_s": time.time() - t0}
    if not rec["valid"]:
        return rec
    m, B, H, ref = F.Model(sim, t, goals), t["move_budget"], t["step_budget"], cond == "replan"
    p = plan(m, m.observe(), B, ref)
    rec["plans"].append({k: v for k, v in p.items() if k != "steps"} | {"moves": len(p["steps"] or [])})
    queue = list(p["steps"] or [])
    if p["action"] != "SELECT":
        rec["end"] = "abstain"
    with EV.installed(sim):
        while queue and "end" not in rec:
            s, st, why = queue.pop(0), m.observe(), None
            cid = m.option(s["object"], st, s["target"]) if rec["moves"] else s["candidate"]
            n_feasible = None
            if cid is None:
                why = "next move not feasible in the observed scene"
                rec["decisions"].append({"kind": "refusal", "object": s["object"], "target": [float(x) for x in s["target"]], "buffer": s["buffer"], "state": _st(st), "slack": _slack(m, s["object"], st, s["target"])})
            else:
                i, tgt = s["object"], s["target"]
                t1 = time.time()
                mv = M.move(sim, t, {i: {"dest": {"xy": tgt[:2], "yaw": float(tgt[2] - st[i][2]), "radius_m": K35.REGION_RADIUS_M}, "yaw_goal": tgt[2]}}, i, cid, ctl_a, ctl_b, switch)
                mv.update({"buffer": s["buffer"], "wall_s": time.time() - t1, "target": [float(x) for x in tgt], "state_before": _st(st), "state_after": _st(m.observe()), "slack": _slack(m, i, st, tgt)})     # records only
                rec["moves"].append(mv)
                rec["steps"] += mv["steps"]
                rec["decisions"].append({"kind": "move", "object": i, "buffer": s["buffer"], "steps": mv["steps"], "complete": mv["complete"], "stop": mv["stop"], "feasible_actions": n_feasible})
                if mv["complete"]:
                    continue
                if mv["stop"]:
                    rec["end"] = "monitor stop"
                    break
                why = "move failed"
            left = max(0, min(B - len(rec["moves"]), (H - rec["steps"]) // STEPS_PER_MOVE))
            if not ref or sim.grasping() or left < 1:
                rec["end"] = why if (not ref or sim.grasping()) else "budget exhausted after: " + why
                break
            rec["replans"] += 1
            p = plan(m, m.observe(), left, True)
            rec["plans"].append({k: v for k, v in p.items() if k != "steps"} | {"moves": len(p["steps"] or []), "replan_after": why})
            rec["decisions"].append({"kind": "replan", "after": why, "found": p["action"] == "SELECT"})
            if p["action"] != "SELECT":
                rec["end"] = "abstain after replanning"
                break
            queue = list(p["steps"])
    st = m.observe()
    rec["goals_met"] = satisfied_sym(m, t["objects"], st)
    if "end" not in rec:
        rec["end"] = "complete" if all(rec["goals_met"]) else "plan executed, goals not met"
    rec["complete"] = bool(rec["end"] == "complete")
    rec["within_budget"] = bool(rec["complete"] and rec["steps"] <= H)
    rec["wall_s"] = time.time() - t0
    rec["planning_s"] = float(sum(x["planning_s"] for x in rec["plans"]))
    return rec


def _controllers(out, scripted):
    """(ctl_a, ctl_b, switch, policy client). The adopted policy is registered as joint_s1000 in this process only."""
    if scripted:
        return M.E3[0], M.E3[1], None, None
    import v2_baseline_policy as BP
    import v2_f038_study as P38
    import v2_f039_worker as W39
    P38.CKPT["joint_s1000"] = str(ROOT / BP.pointer()["path"])
    pol = W39._client("joint_s1000", out)
    cnt = {"n": 0, "seed": 0}

    cnt.update({"inf_n": 0, "inf_s": 0.0})

    def bank():                                                         # the client clears its timing list at every start
        cnt["inf_n"] += len(pol.inference_s)
        cnt["inf_s"] += float(sum(pol.inference_s))

    def ctl_a(s, i):
        bank()
        cnt["n"] += 1
        pol.start(cnt["seed"] + cnt["n"], "reach_to_grasp")
        return pol
    ctl_a.cnt, ctl_a.bank = cnt, bank
    return ctl_a, (lambda s, i: pol), (lambda: pol.switch("transport_and_place")), pol


def compose(out, tasks, first, n, conds, scripted=False):
    import v2_f035_worker as X35
    ts, done, sims = json.loads(Path(tasks).read_text())[first:first + n], X35._append(out, "id"), {}
    ctl_a, ctl_b, switch, pol = _controllers(out, scripted)
    with open(out, "a") as f:
        for t in ts:
            if t["id"] in done:
                continue
            rec, h0 = {"id": t["id"], "seed": t["seed"], "kind": t["kind"], "n": t["n"], "scripted": bool(scripted), "conditions": {}}, None
            for cond in conds:
                if pol is not None:
                    ctl_a.bank()
                    ctl_a.cnt.update({"n": 0, "seed": t["seed"] * 100, "inf_n": 0, "inf_s": 0.0})
                    pol.inference_s.clear()
                e = run(_sim_for(t, sims), t, cond, ctl_a, ctl_b, switch)
                if pol is not None:
                    ctl_a.bank()
                    pol.inference_s.clear()
                    e["inference_calls"], e["inference_s"] = ctl_a.cnt["inf_n"], ctl_a.cnt["inf_s"]
                h0 = h0 or e["reset_hash"]
                e["reset_identical"] = bool(e["reset_hash"] == h0)
                rec["conditions"][cond] = e
            f.write(json.dumps(rec, default=float) + "\n")
            f.flush()
            print(t["id"], {k: (v.get("end"), v.get("steps"), len(v.get("moves", [])), v.get("replans"), round(v.get("wall_s", 0))) for k, v in rec["conditions"].items()}, flush=True)
    if pol is not None:
        pol.close()


# --------------------------------------------------------------------------------------------- skill-level abstraction
def abstract(out, tasks, first, n, errors, rollouts=40):
    """The planner's model as a skill-level simulator, with the measured outcome noise: a move the model accepts ends
    at its target displaced by a placement error drawn from `errors` (the learned policy's recorded errors: distance
    from the file, direction uniform, yaw error with random sign) and fails outright with the recorded failure rate
    (the object stays where it was). No physics, no rendering, no policy. Conditions `once` and `replan` as in `run`,
    with every move costing the recorded mean steps. Written next to the full simulator's rows for comparison."""
    import v2_f035_worker as X35
    E = json.loads(Path(errors).read_text())
    ts, done, sims = json.loads(Path(tasks).read_text())[first:first + n], X35._append(out, "id"), {}
    with open(out, "a") as f:
        for t in ts:
            if t["id"] in done:
                continue
            sim = _sim_for(t, sims)
            r0, goals = reset_n(sim, t)
            rec = {"id": t["id"], "kind": t["kind"], "n": t["n"], "valid": bool(r0["valid"]), "rollouts": rollouts}
            if r0["valid"]:
                m, B, H, r = F.Model(sim, t, goals), t["move_budget"], t["step_budget"], np.random.default_rng([1001, t["seed"]])
                st0, t0, checks0 = m.observe(), time.time(), m.nodes
                p0 = plan(m, st0, B, True)
                for cond in ("once", "replan"):
                    ok, refused, moves, decisions = 0, 0, [], 0
                    for _ in range(rollouts):
                        st, queue, made, steps = st0, list(p0["steps"] or []), 0, 0
                        while queue:
                            s = queue.pop(0)
                            decisions += 1
                            fail = m.option(s["object"], st, tuple(s["target"])) is None if made else False
                            if not fail:
                                made, steps = made + 1, steps + E["steps_per_move"]
                                if r.uniform() < E["move_failure_rate"]:
                                    fail = True
                                else:
                                    d, a, y = float(r.choice(E["xy_err_m"])), r.uniform(-np.pi, np.pi), float(r.choice(E["yaw_err_rad"])) * r.choice([-1, 1])
                                    st = m.apply(st, s["object"], (s["target"][0] + d * np.cos(a), s["target"][1] + d * np.sin(a), s["target"][2] + y))
                                    continue
                            else:
                                refused += 1
                            left = max(0, min(B - made, int((H - steps) // STEPS_PER_MOVE)))
                            if cond == "once" or left < 1:
                                break
                            with search_budget(8000, 20.0):
                                q = plan(m, st, left)
                            decisions += 1
                            if q["action"] != "SELECT":
                                break
                            queue = list(q["steps"])
                        solved = not queue and all(satisfied_sym(m, t["objects"], st)) and steps <= H
                        ok, moves = ok + solved, moves + [made]
                    rec[cond] = {"solved": int(ok), "refusals": int(refused), "moves_mean": float(np.mean(moves)), "decisions": int(decisions)}
                rec.update({"wall_s": time.time() - t0, "move_checks": int(m.nodes - checks0)})
            f.write(json.dumps(rec, default=float) + "\n")
            f.flush()
            print(t["id"], rec.get("once"), rec.get("replan"), round(rec.get("wall_s", 0)), flush=True)


def gen(out, first, per_kind):
    ts = []
    for n in (4, 5):
        for kind in KINDS:
            got, seed = 0, int(first)
            while got < int(per_kind) and seed < int(first) + 400:
                t = task(seed, kind, n)
                seed += 1
                if t is not None:
                    ts.append(t)
                    got += 1
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(ts, indent=1) + "\n")
    print(len(ts), {f"{k}{n}": sum(t["kind"] == k and t["n"] == n for t in ts) for n in (4, 5) for k in KINDS})


if __name__ == "__main__":
    cmd, a = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    kw = dict(x.split("=", 1) for x in a if "=" in x)
    a = [x for x in a if "=" not in x]
    if cmd == "tasks":
        gen(a[0], a[1], a[2])
    elif cmd == "plan":
        plan_level(a[0], a[1], int(a[2]), int(a[3]))
    elif cmd == "abstract":
        abstract(a[0], a[1], int(a[2]), int(a[3]), a[4])
    elif cmd == "compose":
        compose(a[0], a[1], int(a[2]), int(a[3]), kw.get("conds", "once,replan").split(","), scripted=kw.get("scripted") == "1")
    else:
        sys.exit(__doc__)
