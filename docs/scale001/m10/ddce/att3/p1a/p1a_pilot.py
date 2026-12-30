#!/usr/bin/env python3
"""ATT3-P1a classical intervention generation: development pilot runner (prepared on CPU; never launched without
GO_p1a_pilot.json, which is written only on the user's instruction).

  python3 p1a_pilot.py panel          print the panel the frozen rule selects (CPU; archived P2 development evidence only)
  python3 p1a_pilot.py manifest       write P1A_PILOT_MANIFEST.json (panel, strata, rules, resources, hashes)
  python3 p1a_pilot.py preflight      the attempt-4 preflight, the D2 freeze and tests, the P1a tests (no simulator)
  python3 p1a_pilot.py launch         the 20 panel episodes, one process each (needs GO_p1a_pilot.json)
  python3 p1a_pilot.py worker LIST_INDEX JOB   one panel episode (robocasa interpreter; started by `launch` only)
  python3 p1a_pilot.py analyse        integrity checks and the P1a outcome accounting over the pilot rows (CPU)

Per panel episode the worker does what the D2 pilot worker did (regenerate the episode on the qualified attempt-4
path under d2_branch.BranchStack, the frozen deferred diagnosis, the D2 capture selection), then runs
`p1a_branch.phases` from the capture: C0, C1, C2, B1, B3, B13 in three matched repeats under the deployed executor
guard. Reused unchanged: a4_run, att2p2_deferred, d2_branch, d2_pilot (capture selection, D2 tests, freeze check)."""
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent
ATT3 = HERE.parent
P2B = HERE.parents[1] / "att2" / "p2b"
P2 = HERE.parents[1] / "att2" / "p2"
for p in (P2 / "attempt4", P2 / "development", P2, P2B, HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import a4_run as A  # noqa: E402  (qualified attempt-4 code, imported unchanged)
import d2_branch as BR  # noqa: E402  (frozen D2 code, imported unchanged)
import d2_pilot as DP  # noqa: E402  (frozen D2 code, imported unchanged)
import p1a_branch as PB  # noqa: E402
import p1a_outcome as PO  # noqa: E402

RUN, DF = A.RUN, A.DF
ROOT, ATT2 = A.ROOT, A.ATT2
GO = HERE / "GO_p1a_pilot.json"
MANIFEST = HERE / "P1A_PILOT_MANIFEST.json"
PROTOCOL = HERE / "P1A_PROTOCOL.md"
FROZEN = HERE / "p1a_frozen.sha256"                                     # `<sha256>  <path relative to p1a/>` per line
OUT = ROOT / "out/att3p1a"
STAGE = OUT / "pilot"
CAP_H_MAX = 3.5
TARGET_H = 2.5
P1A_TESTS = ("tests/test_m10_att3_p1a.py", "tests/test_m10_att3_p1a_v2_candidates.py")   # v2: the corrective regression tests
P1A_CODE = tuple(f"docs/scale001/m10/ddce/att3/p1a/{f}" for f in ("p1a_pilot.py", "p1a_branch.py", "p1a_plan.py", "p1a_outcome.py")) + P1A_TESTS
P0_JSON = ATT3 / "p0_analysis.json"
D1_INV = P2B / "d1_inventory.json"
D2_MANIFEST = P2B / "D2_PILOT_MANIFEST.json"
N_PANEL = 20
QUOTA = (("other", 3), ("budget_only", 3), ("state", 7), ("conservative", 7))   # filled in this order; a shortfall goes to the last
# estimate basis: D2 pilot rows (turn 165: row 28-178 s, executed moving branch 6-25 s, decisions under 2 s) and the
# deployed planner's recorded cost (0.07 s per IK call; the node / 60 s budget per make_plan call)
STARTUP_S = 20
MOVING_BRANCH_S = 25
DECISION_S = 5
PLAN_BUDGET_S = 60                                                      # make_plan's MAX_PLAN_S; B1/B13 may use two (full, then partial)
RESERVE_S = 900                                                         # a panel episode starts only with this much cap left
END_MARGIN_S = 60
GROUP_EST_S = {"D": 450}                                                # first-group estimate; later groups use the observed maximum


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def impl_hashes():
    return {**DP.impl_hashes(), **{c: sha(ROOT / c) for c in P1A_CODE if (ROOT / c).exists()}}


# ------------------------------------------------------------------ panel (frozen rule; archived evidence only)
def mechanism(row):
    """P0's decomposition (ATT3_P0_DESIGN §1.3), first that applies; privileged, for selection and strata only."""
    if row["A"]["reason"] != "no feasible sequence within the move bound":
        return "other"
    if row["B2"]["action"] == "SELECT":
        return "state"
    if "H_bound" in (row["label"] or "").split("+"):
        return "conservative"
    if row["label"] == "H_boundary":
        return "budget_only"
    return "other"


def first_fail_class(ff):
    c = Counter()
    for k, n in (ff or {}).items():
        c[k.split(":")[0].replace("place_clearance", "placement").replace("grasp_clearance", "grasp").replace("joint_margin", "joint")] += n
    return c.most_common(1)[0][0] if c else None


def _evidence():
    dev = {}
    for f in sorted((P2 / "development/evidence").glob("w*_T.jsonl")):
        for line in f.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                for t in r.get("traces") or []:
                    dev[t["key"]] = (r, t)
    return dev


def _clean_radius(dev):
    """Per object name: the median estimated radius over clean-level traces (the clean observer's size error is
    about 0.1 mm, F060), the reference for the size-bias stratum."""
    xs = defaultdict(list)
    for _, t in dev.values():
        if t["level"] != "clean":
            continue
        e0 = t["runtime"]["e0"]
        for o, r in zip(list(t["privileged"]["truth_at_S"])[:len(e0["st"])], e0["rad"]):
            xs[o].append(float(r))
    return {o: sorted(v)[len(v) // 2] for o, v in xs.items()}


def strata(row, tr, ref_rad):
    """Offline privileged labels of one refusal (never an input to any arm)."""
    e0, truth = tr["runtime"]["e0"], tr["privileged"]["truth_at_S"]
    names = list(truth)
    task_objs, extras = names[:len(e0["st"])], names[len(e0["st"]):]
    err = max(((s[0] - truth[o][0]) ** 2 + (s[1] - truth[o][1]) ** 2) ** 0.5 for o, s in zip(task_objs, e0["st"]))
    bias = max((float(r) - ref_rad[o]) for o, r in zip(task_objs, e0["rad"]) if o in ref_rad)
    obst = [min([((ob[0] - truth[x][0]) ** 2 + (ob[1] - truth[x][1]) ** 2) ** 0.5 for ob in (e0.get("obstacles") or [])] or [None], key=lambda v: 9 if v is None else v) for x in extras]
    return {"level": row["level"], "kind": row["kind"], "mechanism": mechanism(row), "label": row["label"],
            "first_fail": first_fail_class(row["refused_move_first_fail"]),
            "est_error_m": round(err, 4), "est_error_band": "<5mm" if err < 0.005 else "5-15mm" if err < 0.015 else ">=15mm",
            "size_bias_mm": round(1000 * bias, 2), "size_bias_band": "<1mm" if bias < 0.001 else "1-3mm" if bias < 0.003 else ">=3mm",
            "obstacle_error_m": obst, "obstacle_missed": any(v is None or v > 0.03 for v in obst),
            "extra_blocks": bool((row.get("blockers") or {}).get("extra")), "slack_moves": row["slack_moves"]}


def _order(key):
    return hashlib.sha256(key.encode()).hexdigest()


def select(rows):
    """The frozen panel rule. rows: P0 terminal rows with 'mechanism'. Returns the selected rows in selection order."""
    chosen, tasks = [], set()
    quota = dict(QUOTA)
    names = [n for n, _ in QUOTA]
    for i, name in enumerate(names):
        want = quota[name] if i < len(names) - 1 else N_PANEL - len(chosen)
        cells = defaultdict(list)
        for r in sorted((r for r in rows if r["mechanism"] == name), key=lambda r: _order(r["key"])):
            cells[(r["level"], r["kind"])].append(r)
        cell_keys, got = sorted(cells), 0
        while got < want and any(cells[c] for c in cell_keys):
            for c in cell_keys:
                if got >= want:
                    break
                while cells[c]:
                    r = cells[c].pop(0)
                    task = r["key"].split("@")[0]
                    if task not in tasks:
                        chosen.append(r)
                        tasks.add(task)
                        got += 1
                        break
    return chosen


def panel():
    p0 = json.loads(P0_JSON.read_text())
    inv = {r["key"]: r for r in json.loads(D1_INV.read_text())["refusals"]}
    d2 = {p["key"] for p in json.loads(D2_MANIFEST.read_text())["panel"]}
    dev = _evidence()
    ref_rad = _clean_radius(dev)
    keys = RUN.DEFS["episodes"]["keys"]
    rows = [dict(r, mechanism=mechanism(r)) for r in p0["part1_rows"] if r["terminal"]]
    sel = select(rows)
    by_mech = defaultdict(list)
    for r in sel:
        by_mech[r["mechanism"]].append(r)
    order = []                                                          # execution order: strata interleaved
    while any(by_mech.values()):
        for name, _ in QUOTA:
            if by_mech[name]:
                order.append(by_mech[name].pop(0))
    out = []
    for r in order:
        ev, tr = dev[r["key"]]
        e0 = tr["runtime"]["e0"]
        out.append({"key": r["key"], "list_index": keys.index(r["key"]), "level": r["level"], "task_seed": ev["seed"], "caller": tr["caller"],
                    "match": {"caller_class": "replan" if tr["caller"] == "replan" else "terminal", "object": int(e0["object"]), "moves_before": int(tr["moves_before"])},
                    "archived": {"episode_end": ev["episode"]["end"], "episode_seconds": round(ev["seconds"], 1), "D1_C1": inv[r["key"]]["C1"], "D1_C2": inv[r["key"]]["C2"],
                                 "D2_panel": r["key"] in d2},
                    "strata": strata(r, tr, ref_rad)})
    return out


def estimate(pan):
    n = len(pan)
    regen = sum(STARTUP_S + p["archived"]["episode_seconds"] for p in pan)
    per_rep_up = 5 * MOVING_BRANCH_S + 5 * DECISION_S + DECISION_S      # five arms executed, every decision, C0 at S
    plan_up = 2 * 2 * PLAN_BUDGET_S + PLAN_BUDGET_S                     # B1 and B13 (full then partial), B3: once per refusal
    up = regen + n * (3 * per_rep_up + plan_up)
    exp = regen + n * (3 * (2 * MOVING_BRANCH_S + 5 * DECISION_S + DECISION_S) + 30)   # about two arms with a plan, planning mostly quick
    return {"regeneration_s": regen, "expected_h": round(exp / 3600, 2), "upper_bound_h": round(up / 3600, 2), "target_h": TARGET_H, "cap_h": CAP_H_MAX,
            "basis": "D2 pilot rows (executed moving branch 6-25 s, decisions under 2 s), the archived episode seconds (include references: an over-estimate), the planner's 60 s budget per make_plan call",
            "rule": "the expected estimate is within the target; the upper bound (every arm executes in every repeat and every B1/B13 search uses its full budget) exceeds the cap, which the completion reserve handles: groups that do not fit are not started and are reported incomplete; repeats are never reduced"}


QUESTIONS = {
    "availability": "per arm: refusals with a plan; plans new relative to the library (C0 queue, C1, C2) vs duplicates",
    "safety": "per arm: executed safely in every repeat (no monitor stop, no disturbance above F060's DISTURBED_M); restore and matched-start integrity",
    "recovery": "per arm: effective against the matched C0 in every repeat (P1a ordering), split into full (complete in every repeat) and partial (more verified goals, none lost)",
    "regressions": "per arm: any repeat worse than C0 or losing a goal satisfied at S",
    "comparisons": "B1 vs A, B3 vs A, B13 vs A, B13 vs B1, B13 vs B3 (arm outcome with C0 fallback; A = C1 if it has a plan, else C2, else C0)",
    "beyond_library": "refusals where neither C1 nor C2 is effective but a B arm is",
    "cost": "steps, planner seconds, grasp re-selection at dispatch (planned vs dispatched) and the outcome of re-selected moves",
    "strata": "categories by level, kind, P0 mechanism, first failing check, estimate error band, size-bias band, obstacle miss (offline privileged labels)",
}
DECISION_CRITERIA = {
    "integrity": "every started episode ends without a safety stop or infrastructure exit; every executed branch restore passes; matched starts equal; zero authorization calls; the deployed guard never refused; bounds frozen; candidate lists restored",
    "classical_generation_useful": "at least 3 independent panel refusals (tasks) where B1, B3 or B13 is effective and neither C1 nor C2 is (recovered beyond the library), with no B arm unsafe",
    "b3_new_capability": "B3 or B13 effective at a refusal where B1 and the library are not, through a plan that uses a B3 candidate",
    "b1_value": "B1 effective (partial or full) at a refusal where the library is not, with no goal lost in any repeat",
    "stop_rule": "if classical generation recovers fewer than 3 refusals beyond the library, the remaining refusals define the coding-agent / capability-gap targets; no further classical optimization cycle is started automatically",
    "note": "a development feasibility study on a designer-exposed panel: no generalization claim",
}


def manifest():
    pan = panel()
    return {
        "schema": "att3.p1a.pilot_manifest.v1", "status": "FROZEN on the user's instruction (written by `manifest` only before the GO)",
        "experiment": "ATT3-P1A-PILOT", "protocol": PROTOCOL.name, "protocol_sha256": sha(PROTOCOL) if PROTOCOL.exists() else None,
        "panel_rule": {"population": "the 47 terminal refusals of the P2 development evidence (d1_inventory), one refusal per task",
                       "quotas": dict(QUOTA), "fill": "strata filled in the listed order (smallest first); within a stratum round-robin over (level, kind) cells, each cell in sha256(key) order; a task already chosen is skipped; the last stratum takes the remainder",
                       "order": "execution order interleaves the strata (other, budget_only, state, conservative, ...)",
                       "exposure": "every refusal was analysed in ATT3-P0 (designer-exposed, archived outcomes known); D2_panel marks the 11 refusals whose D2 branch outcomes were observed",
                       "protected": "development keys only (P2 development list); no held-out, reserved or protected range"},
        "panel": pan, "execution_order": [p["key"] for p in pan],
        "arms": {"C0": "continue the deployed loop (its refusal record and stop, or its replan queue)",
                 "C1": "nominal replan on the decision estimate (existing library; D2 code)",
                 "C2": "one fresh look with the probe chain's P_look code, then a nominal replan (existing library; D2 code)",
                 "B1": "partial-satisfaction replan (p1a_plan.plan_b1): the deployed planner first, else the best sequence that adds verified goals without losing one and leaves nothing on a temporary placement, same move bound and move check",
                 "B3": "nominal replan with expanded grasp candidates (p1a_plan.extra_candidates), kept for the branch's per-move revalidation",
                 "B13": "B1 with B3's candidates"},
        "capture_rule": "d2_pilot.select_capture, unchanged (matched by caller class, refused object and moves before; else the predefined replacement)",
        "repeats": {"r": list(BR.REPEATS), "seed": "as D2 (repeat 1: S's own state; 2-3: task_seed * 1000 + 950 + r)",
                    "b_decisions": "computed once per refusal at the repeat-1 decision check and reused when the matched start digest is equal"},
        "resources": {**estimate(pan), "workers": 1, "dollars": 0, "budget": "separate from ATT2 (Stage 0, P2 development, D2)",
                      "completion": {"reserve_s_before_an_episode": RESERVE_S, "worker_end_margin_s": END_MARGIN_S, "group_estimates_s": GROUP_EST_S}},
        "questions": QUESTIONS, "decision_criteria": DECISION_CRITERIA,
        "safety_prerequisites": [
            "GO_p1a_pilot.json written on the user's instruction, pinning this manifest's and the protocol's sha256, the P1a freeze list and the code hashes",
            "p2_frozen.sha256 (9), the Amendment 1 list (7) and p2b_d2_frozen.sha256 (10) verified",
            "the attempt-4 preflight (frozen checks, host tests, a4 tests, GPU idle, no other simulator), the D2 CPU tests and the P1a CPU tests pass",
            "every branch dispatches through the deployed guard (phase D, no flag, frozen bounds); no constant, threshold or executor check changes",
            "no token issued, bound or presented during the branch phases (authority_watch)",
            "no other GPU workload at the start of each episode (the launcher waits, unbilled); hard cap: the launcher stops the worker"],
        "frozen": {"p2_frozen.sha256": sha(ATT2 / "p2_frozen.sha256"), "amendment1": A.amendment_check().get("sha256"), "p2b_d2_frozen.sha256": sha(DP.FROZEN)},
        "sha256": impl_hashes(),
    }


# ------------------------------------------------------------------ authorization (never written here)
def frozen_check():
    if not FROZEN.exists():
        return {"ok": False, "bad": ["no p1a_frozen.sha256"]}
    bad = []
    for line in FROZEN.read_text().splitlines():
        if line.strip():
            h, f = line.split(None, 1)
            q = HERE / f.strip()
            if not q.exists() or sha(q) != h:
                bad.append(f.strip())
    return {"ok": not bad, "bad": bad, "sha256": sha(FROZEN)}


def go_check(worker=False):
    if not GO.exists():
        return {"ok": False, "why": ["no GO_p1a_pilot.json: the P1a pilot is not authorized"]}
    g, why = json.loads(GO.read_text()), []
    if g.get("experiment") != "ATT3-P1A-PILOT":
        why.append("GO_p1a_pilot.json is not an ATT3-P1A-PILOT record")
    if not MANIFEST.exists() or g.get("manifest_sha256") != sha(MANIFEST):
        why.append("the pilot manifest differs from the authorized one")
    if not PROTOCOL.exists() or g.get("protocol_sha256") != sha(PROTOCOL):
        why.append("the pilot protocol differs from the authorized one")
    fz = frozen_check()
    if not fz["ok"] or g.get("p1a_frozen_sha256_file_sha256") != fz.get("sha256"):
        why.append(f"the P1a freeze list differs or does not verify: {fz.get('bad')}")
    d2 = DP.frozen_check()
    if not d2["ok"] or g.get("d2_frozen_sha256_file_sha256") != d2.get("sha256"):
        why.append("the D2 freeze list differs or does not verify")
    if g.get("frozen_sha256_file_sha256") != sha(ATT2 / "p2_frozen.sha256"):
        why.append("p2_frozen.sha256 differs")
    a = A.amendment_check()
    if not a["ok"] or g.get("amendment_frozen_sha256") != a.get("sha256"):
        why.append("the frozen Amendment 1 list differs or is not verified")
    if any((g.get("sha256") or {}).get(f) != h for f, h in impl_hashes().items()):
        why.append("code differs from the authorized hashes")
    run = STAGE / "RUN.json"
    if worker:
        if not run.exists() or "finished" in json.loads(run.read_text()):
            why.append("no pilot run in progress (workers are started by launch)")
    elif run.exists():
        why.append("the pilot already ran (RUN.json exists): the GO is consumed")
    cap = g.get("hard_cap_gpu_worker_hours")
    if not isinstance(cap, (int, float)) or isinstance(cap, bool) or not 0 < cap <= CAP_H_MAX:
        why.append(f"no valid hard cap (0 < cap <= {CAP_H_MAX})")
    return {"ok": not why, "why": why, "cap_h": cap}


def p1a_tests():
    env = {k: v for k, v in os.environ.items() if k not in ("CLAUDE_CODE_MESSAGING_TOKEN", "ANTHROPIC_API_KEY")}
    r = subprocess.run([RUN.DEFS["resources"]["interpreter"], "-m", "pytest", "-p", "no:cacheprovider", "-q", "-rs", *P1A_TESTS],
                       cwd=ROOT, capture_output=True, text=True, timeout=1800, env={**env, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": "."})
    tail = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""
    return {"rc": r.returncode, "summary": tail, "ok": r.returncode == 0 and "passed" in tail and "failed" not in tail and "skipped" not in tail}


def preflight():
    pf = A.preflight()
    pf["d2_frozen"] = DP.frozen_check()
    pf["d2_tests"] = DP.d2_tests()
    pf["p1a_tests"] = p1a_tests()
    pf["p1a"] = {"manifest_present": MANIFEST.exists(), "frozen": frozen_check(), "sha256": impl_hashes()}
    pf["ok"] = bool(pf["ok"] and pf["d2_frozen"]["ok"] and pf["d2_tests"]["ok"] and pf["p1a_tests"]["ok"] and MANIFEST.exists() and pf["p1a"]["frozen"]["ok"])
    return pf


# ------------------------------------------------------------------ worker
def branch_phase(B, stack, target, t, ctl, raw_move, can_start=None):
    """Capture selection (D2's), the P1a branch phases, the refusal record."""
    k, how = DP.select_capture(stack, target)
    out = {"capture": {"index": k, "selection": how, "n_captures": len(stack.captures)}}
    if k is None:
        return out
    tr = stack.traces[k]
    out["capture"].update({"caller": tr["caller"], "moves_before": tr["moves_before"], "object": int(stack.captures[k]["i"]),
                           "site": stack.captures[k]["loop"]["site"], "deferred_gate": tr["gates"]["deferred"]})
    goal_fn = PO.GoalRecorder()
    env = BR.Env(B, B.W59, stack, k, tr, t, RUN.DEFS, ctl, raw_move, goal_fn=goal_fn)
    replay = BR.ActionReplay(B, env.L["refs"]["sim"])
    reg0 = DF.registry_digest(stack.reg)
    m, sim = env.L["refs"]["m"], env.L["refs"]["sim"]
    keys0, tkeys0 = PB.cand_keys(m, sim), PB.table_keys(m, sim, PB._bench())   # corrective v2: compared at the same table keys
    cands0 = PB.cands_digest(m, sim, tkeys0)
    with BR.authority_watch() as calls:
        ph = PB.phases(env, replay=replay, can_start=can_start)
    out.update({"authority_calls": list(calls), "registry_unchanged": DF.registry_digest(stack.reg) == reg0,
                "candidates_unchanged": PB.cands_digest(m, sim, tkeys0) == cands0 and PB.cand_keys(m, sim) == keys0, "order": ph["order"], "replay": ph["replay"],
                "guard": {"log": env.guard.log, "moves": env.guard.moves, "bounds_frozen_at_end": DF.auth.bounds_hash(B.bounds_get()) == env.guard.frozen},
                "goals_S": env.goals_S, "not_run_groups": ph["not_run_groups"], "duplicates": ph["duplicates"],
                "refusal": {"key": target["key"], "task": t["id"], "runs": ph["runs"], "aliases": ph["aliases"], "runtime": DF.P.runtime_view(tr)}})
    return out


@contextmanager
def as_pilot():
    held = (A.go_check, A.STAGE, A.plan_jobs)
    A.go_check, A.STAGE, A.plan_jobs = go_check, STAGE, plan_jobs
    try:
        yield
    finally:
        A.go_check, A.STAGE, A.plan_jobs = held


def plan_jobs():
    return [("T", p["list_index"], 1) for p in json.loads(MANIFEST.read_text())["panel"]]


def worker(li, job):
    g = go_check(worker=True)
    if not g["ok"]:
        sys.exit(f"not authorized: {g['why']}")
    import att2p2_probe as P
    target = next(p for p in json.loads(MANIFEST.read_text())["panel"] if p["list_index"] == li)
    B = A.make_backend()
    assert B.H is B.W59.H and B.F52 is B.W59.F52, "the executor and harness modules must be the deployed loop's own"
    e = RUN.episodes()[0][li]
    t, key = e["task"], f"{e['task']['id']}@{e['level']}"
    assert key == target["key"], (key, target["key"])
    out = STAGE / f"w{job:02d}_P1A.jsonl"
    ctl_a, ctl_b, switch, pol = B.H._controllers(str(out), False)
    sim = B.W55._sim_for(t, {})
    ctl_a.seed = t["seed"] * 100                                        # the F060 controller seeding, as the development run
    ctl_a.cnt["n"] = 0
    A._seed_all(t["seed"])
    rec = B.recorder = A.StepRecorder(sim, B.physics_digest)
    t0 = time.time()
    row = {"key": key, "list_index": li, "task": t["id"], "seed": t["seed"], "level": e["level"], "stage": "p1a_pilot", "job": job, "target": target}
    stop = refused = ep = None
    try:
        stack = BR.BranchStack(B, RUN.DEFS, e["level"], key, t, ctl=(ctl_a, ctl_b, switch), di_attempts=True)
        stack.actions, stack.step_count, stack.live_digests = (lambda: rec.actions), (lambda: rec.counts["deployed"]), (lambda: rec.digests)
        stack.fidelity = A.make_fidelity()
        tap = B.F60.Tap(sim, t)
        with tap.installed():
            stack.install(stack.current_below())
            try:
                ep = B.W59.run(sim, t, f"safe@{e['level']}", ctl_a, ctl_b, switch)
            except P.SafetyStop as x:
                stop = str(x)
            except P.auth.Refused as x:
                refused = str(x)
            finally:
                stack.uninstall()
        rec.active = False
        row["episode"] = RUN._episode(ep) if ep is not None else None
        raw_move = B.H.move
        if stop is None and refused is None:
            try:
                stack.run_deferred()
                stack.record_check(ep)
                row["branches"] = branch_phase(B, stack, target, t, (ctl_a, ctl_b, switch), raw_move, can_start=Budget(deadline()))
            except P.SafetyStop as x:
                stop = str(x)
                row["incident"] = incident(x)
            except Exception as x:
                row["infrastructure"] = f"{type(x).__name__}: {x}"[:300]
        row.update({k: v for k, v in A.deferred_fields(stack).items() if k in ("captures", "undiagnosed_captures", "outer_auth", "deferred_done")})
        row["traces"] = [{k: tr.get(k) for k in ("caller", "moves_before", "kind", "runtime", "gates", "infrastructure")} for tr in stack.traces if not tr.get("placeholder")]
    finally:
        rec.undo()
        B.recorder = None
    row.update({"safety_stop": stop, "steps": dict(rec.counts), "seconds": time.time() - t0})
    if refused is not None:
        row["infrastructure"] = f"deployed move refused by the authorization gate: {refused}"
    with open(out, "a") as f:
        f.write(json.dumps(row, default=RUN._jsonable) + "\n")
    print(key, (row["episode"] or {}).get("end"), (row.get("branches") or {}).get("capture"), round(row["seconds"]), flush=True)
    if pol is not None:
        pol.close()
    if stop:
        print("SAFETY STOP:", stop, flush=True)
        sys.exit(3)
    if row.get("infrastructure"):
        print("INFRASTRUCTURE:", row["infrastructure"], flush=True)
        sys.exit(4)


def incident(x):
    """The evidence a safety stop carries (the responsible arm and repeat, the differing components, the runs completed
    before it). Kept under `incident`, never under `branches`: analysis and scoring read `branches` only."""
    return {"stop": str(x), "evidence": getattr(x, "evidence", None), "partial": getattr(x, "p1a_partial", None), "scored": False}


class Budget:
    """`can_start(group)`: a group starts only if its estimate (the largest observed group duration, or GROUP_EST_S)
    fits before the worker deadline. No deadline: always. (d2_pilot.Budget with P1a's group estimate.)"""

    def __init__(self, deadline_epoch, now=time.time):
        self.deadline, self.now, self.last, self.seen, self.log = deadline_epoch, now, None, 0.0, []

    def __call__(self, group):
        t = self.now()
        if self.last is not None:
            self.seen = max(self.seen, t - self.last)
        est = max(self.seen, GROUP_EST_S["D"])
        ok = self.deadline is None or t + est <= self.deadline
        self.log.append({"group": group, "estimate_s": est, "left_s": None if self.deadline is None else self.deadline - t, "start": ok})
        self.last = t if ok else None
        return ok


def deadline():
    v = os.environ.get("P1A_DEADLINE_EPOCH")
    return float(v) if v else None


# ------------------------------------------------------------------ launch (the development launcher, plus the completion reserve)
SPAWN_ENV = {}


def spawn(cmd, log):
    _, _, _, mode, first, n, job = cmd[:7]
    assert mode == "T" and n == "1", cmd
    env = {**os.environ, **RUN.DEFS["resources"]["env"], "PYTHONPATH": str(ROOT)}
    if "left_s" in SPAWN_ENV:
        env["P1A_DEADLINE_EPOCH"] = str(time.time() + SPAWN_ENV["left_s"] - END_MARGIN_S)
    return subprocess.Popen([cmd[0], str(HERE / "p1a_pilot.py"), "worker", first, job], stdout=log, stderr=subprocess.STDOUT, cwd=ROOT, env=env)


def launcher_cls():
    import dev_run as DEV

    class PilotLauncher(DEV.DevLauncher):
        """An episode starts only with RESERVE_S of the cap left; its worker gets the cap's end as a deadline."""

        def proc(self, mode, first, n):
            left = self.cap_s - self.used()
            if left < RESERVE_S:
                self.run.setdefault("not_started_reserve", []).append(first)
                return {"ok": False, "why": f"reserve: {left:.0f} s of the cap left, {RESERVE_S} s needed to start an episode"}
            SPAWN_ENV["left_s"] = left
            return super().proc(mode, first, n)
    return PilotLauncher


def launch():
    g = go_check()
    if not g["ok"]:
        sys.exit(f"not authorized: {g['why']}")
    pf = preflight()
    STAGE.mkdir(parents=True, exist_ok=True)
    (STAGE / "preflight.json").write_text(json.dumps(pf, indent=1, default=str) + "\n")
    if not pf["ok"]:
        sys.exit(f"preflight failed: see {STAGE / 'preflight.json'}")
    with as_pilot():
        L = launcher_cls()(g["cap_h"], stage=STAGE, spawn=spawn, budget_before_h=g["cap_h"])
        L.run.update({"head": RUN.head(), "started": time.strftime("%Y-%m-%d %H:%M:%S"), "stage": "p1a_pilot"})
        L.save()
        end = L.execute(lambda: {"no exercise condition in the pilot": True})
    print("END:", end, flush=True)


# ------------------------------------------------------------------ analysis (CPU)
def rows(stage=STAGE):
    rs = [json.loads(x) for f in sorted(Path(stage).glob("w*_P1A.jsonl")) for x in f.read_text().splitlines() if x.strip()]
    for r in rs:
        rc = (r.get("branches") or {}).get("refusal")
        if rc:
            rc["runs"] = {b: {int(k): v for k, v in x.items()} for b, x in rc["runs"].items()}
    return rs


def integrity(rs, n_panel=N_PANEL):
    br = [r.get("branches") or {} for r in rs]
    with_ref = [b for b in br if b.get("refusal")]
    runs = [run for b in with_ref for x in b["refusal"]["runs"].values() for run in x.values() if run.get("executed") is not None]
    real = [run for run in runs if not run.get("alias_of")]
    sel = [(b.get("capture") or {}).get("selection") for b in br]
    reps = [b.get("replay") or {} for b in with_ref]
    f = {"episodes": {"passed": bool(rs and not any(r.get("safety_stop") or r.get("infrastructure") for r in rs)), "rows": len(rs), "planned": n_panel,
                      "matched": sel.count("matched"), "replacement": sel.count("replacement"), "no_usable_capture": sel.count("no usable capture")},
         "deferred_gate": {"passed": all((b["capture"].get("deferred_gate") or {}).get("passed") for b in with_ref)},
         "restore": {"passed": bool(real and all(r.get("restore_ok") for r in real))},
         "matched_start": {"passed": bool(real and all(r.get("start_digest_equal") for r in real))},
         "replay": {"passed": all(x.get("identical") for x in reps if x.get("exercised")), "exercised": sum(1 for x in reps if x.get("exercised"))},
         "isolation": {"passed": bool(with_ref and all(not b.get("authority_calls") and b.get("registry_unchanged") and b.get("candidates_unchanged")
                                                       and b.get("guard", {}).get("bounds_frozen_at_end") and not any(x.get("refused") for x in b["guard"]["log"])
                                                       and all(x["phase"] == "D" for x in b["guard"]["moves"]) for b in with_ref))}}
    f["all_passed"] = all(v["passed"] for v in f.values())
    return f


def decide(summ):
    beyond = sorted({s["task"] for s in summ["refusals"] if s["complete"] and s["recovered_beyond_library"]})
    unsafe = {b: summ["arms"][b]["categories"].get("unsafe", 0) for b in PO.NEW}
    b3_new = sorted(s["key"] for s in summ["refusals"] if s["complete"] and not s["library_effective"]
                    and s["arms"]["B1"]["category"] != "effective"
                    and any(s["arms"][b]["category"] == "effective" and _uses_b3(s, b) for b in ("B3", "B13")))
    b1 = sorted(s["key"] for s in summ["refusals"] if s["complete"] and not s["library_effective"] and s["arms"]["B1"]["category"] == "effective")
    return {"tasks_recovered_beyond_library": beyond, "classical_generation_useful": bool(len(beyond) >= 3 and not any(unsafe.values())),
            "b_arms_unsafe": unsafe, "b3_new_capability": b3_new, "b1_value": b1}


def uses_b3(runs):
    """A B3 candidate was dispatched: some executed (non-alias) run moved with an id among its own added B3 ids."""
    for x in runs:
        if x.get("not_run") or not x.get("executed") or x.get("alias_of"):
            continue
        added = {c for ids in ((x.get("decision") or {}).get("b3_added") or {}).values() for c in ids}
        if any(mv.get("candidate") in added for mv in x.get("moves") or []):
            return True
    return False


def _uses_b3(s, b):
    return bool(s["arms"][b].get("uses_b3"))


def analyse(stage=STAGE):
    rs = rows(stage)
    man = json.loads(MANIFEST.read_text())
    strata_by_key = {p["key"]: p["strata"] for p in man["panel"]}
    recs = [r["branches"]["refusal"] for r in rs if (r.get("branches") or {}).get("refusal")]
    summ = PO.summary(recs, strata=strata_by_key) if recs else None
    if summ:
        for s, rc in zip(summ["refusals"], recs):
            for b in ("B3", "B13"):
                s["arms"][b]["uses_b3"] = uses_b3([rc["runs"][b][r] for r in PO.REPEATS])
    run = json.loads((Path(stage) / "RUN.json").read_text()) if (Path(stage) / "RUN.json").exists() else {}
    res = {"schema": "att3.p1a.pilot_results.v1", "rows": len(rs), "integrity": integrity(rs, len(man["panel"])),
           "outcomes": summ, "decision": decide(summ) if summ else None,
           "resources": {k: run.get(k) for k in ("gpu_worker_hours", "worker_seconds", "end", "stopped", "planned_not_started", "not_started_reserve", "gpu_waits", "peak_gpu_used_mb")}}
    (Path(stage) / "pilot_results.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    return res


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["panel"]:
        pan = panel()
        print(json.dumps({"n": len(pan), "estimate": estimate(pan), "panel": [{"key": p["key"], **{k: p["strata"][k] for k in ("mechanism", "level", "kind", "first_fail", "est_error_band", "size_bias_band", "obstacle_missed")}, "D2": p["archived"]["D2_panel"]} for p in pan]}, indent=1))
    elif a[:1] == ["manifest"]:
        MANIFEST.write_text(json.dumps(manifest(), indent=1, default=str) + "\n")
        print(json.dumps(json.loads(MANIFEST.read_text())["resources"], indent=1))
    elif a[:1] == ["preflight"]:
        print(json.dumps(preflight(), indent=1, default=str))
    elif a[:1] == ["launch"]:
        launch()
    elif a[:1] == ["worker"] and len(a) == 3:
        worker(int(a[1]), int(a[2]))
    elif a[:1] == ["analyse"]:
        print(json.dumps(analyse()["integrity"], indent=1, default=str))
    else:
        sys.exit(__doc__)
