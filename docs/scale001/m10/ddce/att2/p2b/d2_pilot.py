#!/usr/bin/env python3
"""ATT2-P2b-D2 executed-intervention pilot runner (prepared on CPU; not frozen, never launched without GO_d2_pilot.json).

  python3 d2_pilot.py manifest            write D2_PILOT_MANIFEST.json (frozen pilot manifest: panel, rules, resources, hashes)
  python3 d2_pilot.py preflight           the attempt-4 preflight, the D2 CPU tests and the margin audit (no simulator)
  python3 d2_pilot.py launch              the 13 panel episodes, one process each (needs GO_d2_pilot.json; never written here)
  python3 d2_pilot.py worker LIST_INDEX JOB   one panel episode (robocasa interpreter; started by `launch` only)
  python3 d2_pilot.py analyse             feasibility F1-F6 and the offline outcome scoring over the pilot rows (CPU)

Per panel episode the worker regenerates the episode on the qualified attempt-4 path (fresh process, the F060 seeding,
the deployed loop under the deferred stack, here `d2_branch.BranchStack`, which also keeps the loop's local state at
each capture), runs the frozen deferred diagnosis (runtime evidence, no references and no fidelity renders), selects the
capture that matches the archived refusal, and runs the branch phases of `d2_branch.phases` from it: phase D (C0, C1,
C2, three matched repeats, under the deployed executor guard) and then phase C3 (isolated). The archived snapshot
cannot be regenerated bit for bit (d2_offline: reruns diverge after 107-243 steps), so each branch set starts from the
fresh capture and is compared with its own executed C0; the archived C0 outcome is reported beside it, never used as
the control. Reused unchanged: `a4_run` (backend, step recorder, seeding, launcher, preflight), `att2p2_deferred`,
`att2p2_reference._check`/`_seed`, the deployed loop's code (verbatim blocks in d2_branch)."""
import hashlib
import json
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent
P2 = HERE.parent / "p2"
for p in (P2 / "attempt4", P2 / "development", HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import a4_run as A  # noqa: E402  (qualified attempt-4 code, imported unchanged)
import d2_branch as BR  # noqa: E402
import d2_margin_audit as MA  # noqa: E402
import d2_outcome as O  # noqa: E402

RUN, DF = A.RUN, A.DF
ROOT, ATT2 = A.ROOT, A.ATT2
GO = HERE / "GO_d2_pilot.json"
MANIFEST = HERE / "D2_PILOT_MANIFEST.json"                              # frozen (turn 165); the PROPOSED file is the turn-164 draft
PROTOCOL = HERE / "P2B_D2_PILOT_PROTOCOL.md"
FROZEN = HERE / "p2b_d2_frozen.sha256"                                  # `<sha256>  <path relative to p2b/>` per line
OUT = ROOT / "out/att2p2b_d2"
STAGE = OUT / "pilot"
CAP_H_MAX = 1.5
D2_TESTS = ("tests/test_m10_att2_p2b_d2.py",)
D2_CODE = tuple(f"docs/scale001/m10/ddce/att2/p2b/{f}" for f in ("d2_pilot.py", "d2_branch.py", "d2_outcome.py", "d2_margin_audit.py")) + D2_TESTS
# throughput for the estimate (development rows, turn 161: 87 processes, 7923 worker-seconds)
STARTUP_S = 20
MOVING_BRANCH_S = 40                                                    # up to 3 moves of about 153 steps plus looks
DECISION_S = 5                                                          # restore, tail, one plan (C2: plus one look)
TERMINAL_C0_S = 5                                                       # restore, record, harness check
RESERVE_S = 600                                                         # a panel episode starts only with this much cap left
END_MARGIN_S = 60                                                       # a worker stops starting groups this long before the cap
GROUP_EST_S = {"D": 150, "C3": 120}                                     # first-group estimates; later groups use the observed maximum


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def impl_hashes():
    return {**A.impl_hashes(), **{c: sha(ROOT / c) for c in D2_CODE if (ROOT / c).exists()}}


# ------------------------------------------------------------------ the panel (D1 rule, unchanged) and the manifest
def panel():
    inv = json.loads((HERE / "d1_inventory.json").read_text())
    off = {p["key"]: p for p in json.loads((HERE / "d2_offline.json").read_text())["panel"]}
    keys = RUN.DEFS["episodes"]["keys"]
    dev = {}
    for f in sorted((P2 / "development/evidence").glob("w*_T.jsonl")):
        for line in f.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                dev[r["key"]] = r
    out = []
    for p in inv["panel"]:
        r = dev[p["key"]]
        tr = next(t for t in r["traces"] if t["caller"] == p["caller"])
        e0 = tr["runtime"]["e0"]
        out.append({"cell": p["cell"].split()[0], "key": p["key"], "list_index": keys.index(p["key"]), "level": p["level"], "task_seed": r["seed"],
                    "caller": p["caller"], "terminal": bool(p["terminal"]),
                    "match": {"caller_class": "replan" if p["caller"] == "replan" else "terminal", "object": int(e0["object"]), "moves_before": int(tr["moves_before"])},
                    "archived": {"C0": p["C0"], "C1": p["C1"], "C2": p["C2"], "C3": p["C3"], "episode_end": r["episode"]["end"],
                                 "episode_moves": len(r["episode"]["moves"]), "episode_seconds": round(r["seconds"], 1)},
                    "eligible_C3_offline": off[p["key"]]["eligible_C3"]})
    return out


def branch_counts(pan):
    """Upper bound (every branch executed in every repeat) and the expectation from the archived availability."""
    up = {"refusals": len(pan), "repeats": len(BR.REPEATS), "branch_runs": len(pan) * len(BR.REPEATS) * len(O.BRANCHES),
          "decision_checks": len(pan) * len(BR.REPEATS) * 2}
    exp = {"C0_moving": 0, "C0_terminal_stop": 0, "C1": 0, "C2": 0, "C3": 0}
    for p in pan:
        n = len(BR.REPEATS)
        exp["C0_terminal_stop" if p["terminal"] else "C0_moving"] += n
        if p["terminal"] and p["archived"]["C1"] == "available":
            exp["C1"] += n
        if p["archived"]["C2"].startswith("available") and "same plan as C1" not in p["archived"]["C2"]:
            exp["C2"] += n
        if p["eligible_C3_offline"]["revision"]:
            exp["C3"] += n                                              # planner availability under the revision is decided at S
    return {"upper_bound": up, "expected_moving_or_executed": exp}


def estimate(pan, counts):
    regen = sum(STARTUP_S + p["archived"]["episode_seconds"] for p in pan)   # archived seconds include references: an over-estimate
    e = counts["expected_moving_or_executed"]
    moving = (e["C0_moving"] + e["C1"] + e["C2"] + e["C3"]) * MOVING_BRANCH_S
    checks = counts["upper_bound"]["decision_checks"] * DECISION_S + e["C0_terminal_stop"] * TERMINAL_C0_S
    replay = sum(1 for p in pan if not p["terminal"]) * MOVING_BRANCH_S
    up_moving = (counts["upper_bound"]["branch_runs"] - e["C0_terminal_stop"]) * MOVING_BRANCH_S
    total = regen + moving + checks + replay
    return {"regeneration_s": regen, "branch_moving_s": moving, "checks_s": checks, "replay_s": replay, "total_h": round(total / 3600, 3),
            "upper_bound_h": round((regen + up_moving + checks + replay) / 3600, 3), "cap_h": CAP_H_MAX,
            "basis": "development throughput (turn 161); a moving branch is at most 3 moves of about 153 steps plus looks"}


def manifest():
    pan = panel()
    counts = branch_counts(pan)
    return {
        "schema": "att2.p2b.d2.pilot_manifest.v2", "status": "FROZEN (turn 165, on the user's instruction)",
        "experiment": "ATT2-P2B-D2-PILOT", "protocol": PROTOCOL.name, "protocol_sha256": sha(PROTOCOL) if PROTOCOL.exists() else None,
        "panel": pan, "execution_order": [p["key"] for p in pan],
        "capture_rule": {"planned": "the capture whose caller class (replan / terminal), refused object and moves before equal the archived refusal's",
                         "unavailable": "no such capture: the planned refusal is recorded as not reproduced (unavailable)",
                         "replacement": "predefined, not outcome-driven: the first refused-move capture of the regenerated episode with loop state, evaluated and reported separately as a replacement",
                         "pairing": "branches are compared only with the matched C0 of the same capture and repeat; outcomes from different refusal states are never paired"},
        "branches": {"C0": "continue the deployed loop (its replan queue, or its refusal record and stop)",
                     "C1": "nominal replan on the decision estimate (the nominal-replan control; executed only when its plan differs from C0's queue)",
                     "C2": "one fresh look with the probe chain's P_look code, then a nominal replan (executed only when its plan differs from an executed branch's)",
                     "C3": "a persistent planner-configuration intervention: the eligible planning-margin revision (d2_margin_audit: BODY_GAP_M and CHAIN_MARGIN_RAD only) applied at the refusal and kept for the rest of the episode, a nominal replan, a true-scene check of the dispatched candidate before every move (an oracle guard: success under it is not deployability); isolated phase after every C0-C2 branch"},
        "repeats": {"r": list(BR.REPEATS), "seed": {"1": "S's own generator and controller state (the deployed randomness)",
                                                   "2-3": "task_seed * 1000 + 950 + r into numpy, random, torch and the controllers' seed"},
                    "controlled": ["in-process global generators", "policy request seed (controller seed + policy-start counter)"],
                    "not_controlled": ["native rendering (renderer history; D0)", "closure-held policy-client state (restarted every move)"]},
        "branch_counts": counts, "resources": {**estimate(pan, counts), "workers": 1, "gpu": "one policy worker at a time; GPU idle check before each episode",
                                              "dollars": 0, "budget": "separate from P2 development and Stage 0",
                                              "completion": {"reserve_s_before_an_episode": RESERVE_S, "worker_end_margin_s": END_MARGIN_S, "group_estimates_s": GROUP_EST_S,
                                                             "rule": "episodes in the fixed execution order; a matched group (D1, D2, D3, C3) starts only if its estimate fits before the cap; groups not started, and refusals with any, are reported incomplete and are not matched evidence; repeats are never reduced"}},
        "larger_experiment_rule": "justified only if F1-F6 pass and at least 3 independent panel refusals (complete matched groups) have an intervention that is effective against C0; the panel is small and designer-exposed: no generalization claim",
        "safety_prerequisites": [
            "GO_d2_pilot.json written on the user's instruction, pinning this manifest's sha256 and the code hashes",
            "p2_frozen.sha256 (9 entries) and the Amendment 1 list (7 entries) verified",
            "d2_margin_audit.check() returns no violation; only BODY_GAP_M and CHAIN_MARGIN_RAD may change",
            "the attempt-4 preflight (frozen checks, host tests, a4 tests, GPU idle, no other simulator) and the D2 CPU tests pass",
            "no other GPU workload (vlm_sg2 included) at the start of each episode (the launcher waits, unbilled)",
            "C3 only in the isolated phase, after every C0-C2 branch; every C3 move checked on the true scene before dispatch",
            "no token issued, bound or presented during the branch phases (authority_watch)",
            "hard cap: the launcher stops the worker at the cap"],
        "feasibility": FEASIBILITY, "questions": QUESTIONS,
        "frozen": {"p2_frozen.sha256": sha(ATT2 / "p2_frozen.sha256"), "amendment1": A.amendment_check().get("sha256")},
        "sha256": impl_hashes(),
    }


FEASIBILITY = {
    "F1": "integrity: every started episode ends without a safety stop or infrastructure exit; every selected capture is transparent and passes the deferred gate; every executed branch restore passes the hash-equal and §5.4 checks. Reproduction of the planned refusals (matched / replaced / unavailable) is reported, not gated",
    "F2": "executed C0 controls: C0 runs in all three repeats of every complete refusal; the recorded-action replay of C0 repeat 1 is digest-identical up to the first state change outside `step`, wherever it steps; C0 repeat agreement and the archived C0 outcome are reported descriptively",
    "F3": "C2 look (descriptive since turn 165): every C2 decision uses the probe chain's P_look code at S; the live look against the trace's P_look[0] at the same S, the spread of the C2 looks over the repeats, and the frozen render-fidelity diagnostic are reported",
    "F4": "matched starts: the decision-point digest is equal across the branches of each repeat",
    "F5": "isolation: phase order D before C3, zero authorization calls, deployed guard never refused, bounds restored to the frozen hash, a true-scene check before every C3 dispatch",
    "F6": "determinacy: at most 2 uncertain branch types over the complete refusals (else decision rule E)",
}
QUESTIONS = {
    "A": "availability: refusals with an intervention distinct from C0 that has a plan",
    "B": "executability: refusals with an intervention that passes the safety validation and executes safely in every repeat",
    "C": "effectiveness: refusals with an intervention better than the matched C0 in every repeat",
    "D": "passive selection: passive policies against C0 (exploratory)",
    "E": "active value: active policies against the strongest passive policy (exploratory)",
    "controls": "always_C2, always_C3 and the hindsight-best branch are descriptive controls; hindsight and oracle information never reach a policy",
}


# ------------------------------------------------------------------ authorization (never written here)
def go_check(worker=False):
    if not GO.exists():
        return {"ok": False, "why": ["no GO_d2_pilot.json: the D2 pilot is not authorized"]}
    g, why = json.loads(GO.read_text()), []
    if g.get("experiment") != "ATT2-P2B-D2-PILOT":
        why.append("GO_d2_pilot.json is not an ATT2-P2B-D2-PILOT record")
    if not MANIFEST.exists() or g.get("manifest_sha256") != sha(MANIFEST):
        why.append("the pilot manifest differs from the authorized one")
    if not PROTOCOL.exists() or g.get("protocol_sha256") != sha(PROTOCOL):
        why.append("the pilot protocol differs from the authorized one")
    fz = frozen_check()
    if not fz["ok"] or g.get("d2_frozen_sha256_file_sha256") != fz.get("sha256"):
        why.append(f"the D2 freeze list differs or does not verify: {fz.get('bad')}")
    if g.get("frozen_sha256_file_sha256") != sha(ATT2 / "p2_frozen.sha256"):
        why.append("p2_frozen.sha256 differs")
    a = A.amendment_check()
    if not a["ok"] or g.get("amendment_frozen_sha256") != a.get("sha256"):
        why.append("the frozen Amendment 1 list differs or is not verified")
    if any((g.get("sha256") or {}).get(f) != h for f, h in impl_hashes().items()):
        why.append("code differs from the authorized hashes")
    if MA.check():
        why.append("the margin audit reports a violation")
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


def frozen_check():
    if not FROZEN.exists():
        return {"ok": False, "bad": ["no p2b_d2_frozen.sha256"]}
    bad = []
    for line in FROZEN.read_text().splitlines():
        if line.strip():
            h, f = line.split(None, 1)
            q = HERE / f.strip()
            if not q.exists() or sha(q) != h:
                bad.append(f.strip())
    return {"ok": not bad, "bad": bad, "sha256": sha(FROZEN)}


def d2_tests():
    env = {k: v for k, v in os.environ.items() if k not in ("CLAUDE_CODE_MESSAGING_TOKEN", "ANTHROPIC_API_KEY")}
    r = subprocess.run([RUN.DEFS["resources"]["interpreter"], "-m", "pytest", "-p", "no:cacheprovider", "-q", "-rs", *D2_TESTS],
                       cwd=ROOT, capture_output=True, text=True, timeout=1800, env={**env, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": "."})
    tail = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""
    return {"rc": r.returncode, "summary": tail, "ok": r.returncode == 0 and "passed" in tail and "failed" not in tail and "skipped" not in tail}


def preflight():
    pf = A.preflight()
    pf["d2_tests"] = d2_tests()
    audit = MA.check()
    pf["d2"] = {"margin_audit_violations": audit, "manifest_present": MANIFEST.exists(), "sha256": impl_hashes()}
    pf["ok"] = bool(pf["ok"] and pf["d2_tests"]["ok"] and not audit and MANIFEST.exists())
    return pf


# ------------------------------------------------------------------ worker
def select_capture(stack, target):
    """The capture matching the archived refusal (caller class, object, moves before): "matched". Otherwise the
    planned refusal is unavailable, and the predefined replacement is the first refused-move capture of the
    regenerated episode: "replacement". Otherwise None. Only captures whose loop state was kept are usable."""
    usable = [(k, c) for k, c in enumerate(stack.captures) if c.get("loop") and k < len(stack.traces) and not stack.traces[k].get("placeholder")]
    m = target["match"]
    for k, c in usable:
        tr = stack.traces[k]
        cls = "replan" if tr["caller"] == "replan" else "terminal"
        if cls == m["caller_class"] and int(c["i"]) == m["object"] and int(tr["moves_before"]) == m["moves_before"]:
            return k, "matched"
    return (usable[0][0], "replacement") if usable else (None, "no usable capture")


def refusal_record(key, task, env, trace, ph):
    runs = ph["runs"]
    return {"key": key, "task": task["id"], "runs": runs, "aliases": ph["aliases"], "runtime": DF.P.runtime_view(trace), "tau": env.tau,
            "planning_available": {b: any((runs[b][r].get("decision") or {}).get("available") for r in BR.REPEATS) for b in ("C1", "C3")}}


def branch_phase(B, stack, ep, target, t, ctl, raw_move, goal_fn=O.goals, can_start=None):
    """Everything after the deferred phase: capture selection, the branch phases, the refusal record."""
    k, how = select_capture(stack, target)
    out = {"capture": {"index": k, "selection": how, "n_captures": len(stack.captures)}}
    if k is None:
        return out
    tr = stack.traces[k]
    out["capture"].update({"caller": tr["caller"], "moves_before": tr["moves_before"], "object": int(stack.captures[k]["i"]),
                           "site": stack.captures[k]["loop"]["site"], "deferred_gate": tr["gates"]["deferred"]})
    env = BR.Env(B, B.W59, stack, k, tr, t, RUN.DEFS, ctl, raw_move, goal_fn=goal_fn)
    blocking = ((tr["runtime"]["e0"].get("sensitivity") or {}).get("blocking")) or []
    setting = BR.eligible_revision(blocking, env.tau, RUN.DEFS)
    replay = BR.ActionReplay(B, env.L["refs"]["sim"])
    reg0 = DF.registry_digest(stack.reg)                                # review R164-7: the live registry is untouched by the branches
    with BR.authority_watch() as calls:
        ph = BR.phases(env, setting, replay=replay, can_start=can_start)
    reg_same = DF.registry_digest(stack.reg) == reg0
    out.update({"c3_setting": setting, "blocking": blocking, "authority_calls": list(calls), "registry_unchanged": reg_same, "order": ph["order"], "replay": ph["replay"],
                "guard": {"log": env.guard.log, "moves": env.guard.moves, "bounds_frozen_at_end": DF.auth.bounds_hash(B.bounds_get()) == env.guard.frozen},
                "p_look0": (tr["runtime"].get("p_look") or [None])[0], "goals_S": env.goals_S, "not_run_groups": ph["not_run_groups"],
                "fidelity": tr.get("fidelity"),
                "refusal": refusal_record(target["key"], t, env, tr, ph)})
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
    out = STAGE / f"w{job:02d}_D2.jsonl"
    ctl_a, ctl_b, switch, pol = B.H._controllers(str(out), False)
    sim = B.W55._sim_for(t, {})
    ctl_a.seed = t["seed"] * 100                                        # the F060 controller seeding, as the development run
    ctl_a.cnt["n"] = 0
    A._seed_all(t["seed"])
    rec = B.recorder = A.StepRecorder(sim, B.physics_digest)
    t0 = time.time()
    row = {"key": key, "list_index": li, "task": t["id"], "seed": t["seed"], "level": e["level"], "stage": "d2_pilot", "job": job, "target": target}
    stop = refused = ep = None
    try:
        stack = BR.BranchStack(B, RUN.DEFS, e["level"], key, t, ctl=(ctl_a, ctl_b, switch), di_attempts=True)
        stack.actions, stack.step_count, stack.live_digests = (lambda: rec.actions), (lambda: rec.counts["deployed"]), (lambda: rec.digests)
        stack.fidelity = A.make_fidelity()                              # the frozen render-fidelity diagnostic (descriptive)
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
                row["branches"] = branch_phase(B, stack, ep, target, t, (ctl_a, ctl_b, switch), raw_move, can_start=Budget(deadline()))
            except P.SafetyStop as x:
                stop = str(x)
            except Exception as x:
                row["infrastructure"] = f"{type(x).__name__}: {x}"[:300]
        row.update({k: v for k, v in A.deferred_fields(stack).items() if k in ("captures", "undiagnosed_captures", "outer_auth", "deferred_done")})
        row["traces"] = [{k: tr.get(k) for k in ("caller", "moves_before", "kind", "runtime", "gates", "infrastructure", "fidelity")} for tr in stack.traces if not tr.get("placeholder")]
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


class Budget:
    """`can_start(group)` for d2_branch.phases: a group starts only if its estimate (the largest observed duration of
    a group of its kind, or GROUP_EST_S) fits before the worker deadline. No deadline: always."""

    def __init__(self, deadline_epoch, now=time.time):
        self.deadline, self.now, self.last, self.seen, self.log = deadline_epoch, now, None, {}, []

    def __call__(self, group):
        t = self.now()
        if self.last is not None:                                       # the previous group has ended
            k0, t0 = self.last
            self.seen[k0] = max(self.seen.get(k0, 0.0), t - t0)
        kind = "C3" if group == "C3" else "D"
        est = max(self.seen.get(kind, 0.0), GROUP_EST_S[kind])
        ok = self.deadline is None or t + est <= self.deadline
        self.log.append({"group": group, "estimate_s": est, "left_s": None if self.deadline is None else self.deadline - t, "start": ok})
        self.last = (kind, t) if ok else None
        return ok


def deadline():
    v = os.environ.get("D2_DEADLINE_EPOCH")
    return float(v) if v else None


# ------------------------------------------------------------------ launch (the development launcher, plus the completion reserve)
SPAWN_ENV = {}


def spawn(cmd, log):
    _, _, _, mode, first, n, job = cmd[:7]
    assert mode == "T" and n == "1", cmd
    env = {**os.environ, **RUN.DEFS["resources"]["env"], "PYTHONPATH": str(ROOT)}
    if "left_s" in SPAWN_ENV:                                           # set at spawn: an unbilled GPU wait does not shorten it
        env["D2_DEADLINE_EPOCH"] = str(time.time() + SPAWN_ENV["left_s"] - END_MARGIN_S)
    return subprocess.Popen([cmd[0], str(HERE / "d2_pilot.py"), "worker", first, job], stdout=log, stderr=subprocess.STDOUT, cwd=ROOT, env=env)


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
        L.run.update({"head": RUN.head(), "started": time.strftime("%Y-%m-%d %H:%M:%S"), "stage": "d2_pilot"})
        L.save()
        end = L.execute(lambda: {"no exercise condition in the pilot": True})
    print("END:", end, flush=True)


# ------------------------------------------------------------------ analysis (CPU)
def rows(stage=STAGE):
    return _int_repeats([json.loads(x) for f in sorted(Path(stage).glob("w*_D2.jsonl")) for x in f.read_text().splitlines() if x.strip()])


def _int_repeats(rs):
    """Rows are JSON: repeat keys come back as strings."""
    for r in rs:
        rc = (r.get("branches") or {}).get("refusal")
        if rc:
            rc["runs"] = {b: {int(k): v for k, v in x.items()} for b, x in rc["runs"].items()}
    return rs


def complete(rc):
    return not any(run.get("not_run") for b in rc["runs"].values() for run in b.values())


def feasibility(rs, n_panel=13):
    br = [r.get("branches") or {} for r in _int_repeats(rs)]
    with_ref = [b for b in br if b.get("refusal")]
    recs = [b["refusal"] for b in with_ref if complete(b["refusal"])]
    runs = [run for b in with_ref for x in b["refusal"]["runs"].values() for run in x.values() if run.get("executed") is not None]
    real = [run for run in runs if not run.get("alias_of")]
    sel = [(b.get("capture") or {}).get("selection") for b in br]
    f = {}
    f["F1"] = {"passed": bool(rs and not any(r.get("safety_stop") or r.get("infrastructure") for r in rs)
                              and all((b["capture"].get("deferred_gate") or {}).get("passed") for b in with_ref)
                              and all(r.get("restore_ok") for r in real)),
               "episodes": len(rs), "planned": n_panel, "matched": sel.count("matched"), "replacement": sel.count("replacement"),
               "no_usable_capture": sel.count("no usable capture"), "reproduction_rate": sel.count("matched") / n_panel}
    c0 = [rc["runs"]["C0"][r] for rc in recs for r in BR.REPEATS]
    reps = [b.get("replay") or {} for b in with_ref]
    f["F2"] = {"passed": bool(c0 and all(x.get("executed") for x in c0) and all(x.get("identical") for x in reps if x.get("exercised"))),
               "replays_exercised": sum(1 for x in reps if x.get("exercised")), "replays": reps,
               "c0_repeats_agree": {rc["key"]: O.c0_determinacy(rc["runs"]["C0"]) for rc in recs}}
    c2 = [(b, b["refusal"]["runs"]["C2"][r]) for b in with_ref for r in BR.REPEATS if not b["refusal"]["runs"]["C2"][r].get("not_run")]
    looks = [(b, x) for b, x in c2 if (x.get("decision") or {}).get("look") is not None]
    f["F3"] = {"passed": bool(all((x.get("decision") or {}).get("look") is not None or (x.get("decision") or {}).get("why") == "no move left in the horizon" for _, x in c2)),
               "descriptive": True, "looks": len(looks),
               "look_equals_p_look0": sum(1 for b, x in looks if (b.get("p_look0") or {}).get("st") == x["decision"]["look"].get("st"))}
    f["F4"] = {"passed": bool(real and all(r.get("start_digest_equal") for r in real))}
    f["F5"] = {"passed": bool(with_ref and all(not b.get("authority_calls") and b.get("registry_unchanged") and b.get("guard", {}).get("bounds_frozen_at_end")
                                              and not any(x.get("refused") for x in b["guard"]["log"])
                                              and _order_ok(b["order"])
                                              and sum(1 for x in b["guard"]["log"] if x["executor"] == "isolated") >= sum(1 for x in b["guard"]["moves"] if x["phase"] == "C3")
                                              for b in with_ref))}
    summ = [O.refusal(rc) for rc in recs]
    unc = sum(1 for s in summ for v in s["branches"].values() if v["category"] == "uncertain")
    f["F6"] = {"passed": unc <= 2, "uncertain_branch_types": unc}
    f["all_passed"] = all(v["passed"] for v in f.values() if isinstance(v, dict))
    return f


def _order_ok(order):
    ph = [p for p, _, _ in order]
    return "C3" not in ph or all(p == "C3" for p in ph[ph.index("C3"):])


def _xy_spread(sts):
    sts = [s for s in sts if s]
    out = 0.0
    for a in sts:
        for b in sts:
            out = max([out] + [((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2) ** 0.5 for p, q in zip(a, b)])
    return out


def accounting(rs, man):
    """Planned against captured refusals, and every branch and repeat."""
    by = {r["key"]: r for r in rs}
    plan = []
    for p in man["panel"]:
        r = by.get(p["key"])
        b = (r or {}).get("branches") or {}
        st = ("not started" if r is None else "safety stop" if r.get("safety_stop") else "infrastructure" if r.get("infrastructure")
              else {"matched": "reproduced", "replacement": "not reproduced (unavailable); replacement evaluated"}.get((b.get("capture") or {}).get("selection"), "not reproduced (unavailable); no usable capture"))
        rc = b.get("refusal")
        plan.append({"key": p["key"], "cell": p["cell"], "planned": p["match"], "status": st, "captured": {k: (b.get("capture") or {}).get(k) for k in ("caller", "object", "moves_before", "site")},
                     "complete": bool(rc and complete(rc)), "not_run_groups": b.get("not_run_groups"),
                     "runs": None if not rc else {br: {r: ("not run" if x.get("not_run") else "alias of " + x["alias_of"] if x.get("alias_of") else
                                                            "executed" if x.get("executed") else "not executable" if (x.get("decision") or {}).get("available") else "not available")
                                                         for r, x in rc["runs"][br].items()} for br in O.BRANCHES}})
    return plan


def fidelity(rs):
    out = []
    for r in rs:
        b = r.get("branches") or {}
        rc = b.get("refusal")
        if not rc:
            continue
        looks = [((rc["runs"]["C2"][k].get("decision") or {}).get("look") or {}).get("st") for k in BR.REPEATS]
        p0 = (b.get("p_look0") or {}).get("st")
        fd = b.get("fidelity") or {}
        out.append({"key": r["key"], "c2_look_spread_over_repeats_m": _xy_spread(looks), "c2_look_vs_p_look0_m": max([_xy_spread([l, p0]) for l in looks if l and p0] or [None], key=lambda v: -1 if v is None else v),
                    "render_fidelity_max_shift_over_tau": fd.get("max_shift_over_tau"), "renders": fd.get("k")})
    return out


def oracle_guard(rs):
    log = [x for r in rs for x in ((r.get("branches") or {}).get("guard") or {}).get("log", []) if x.get("executor") == "isolated" and "truth_check" in x]
    return {"c3_move_checks": len(log), "passed": sum(x["truth_check"] is not None and x["truth_check"] == x.get("candidate") for x in log),
            "rejected": sum(not (x["truth_check"] is not None and x["truth_check"] == x.get("candidate")) for x in log),
            "would_also_pass_with_deployed_margins": sum(x.get("truth_check_deployed_margins") == x.get("candidate") for x in log),
            "note": "the true-scene check is oracle information available only in simulation; C3 success under it is not evidence of deployability without it"}


def analyse(stage=STAGE):
    rs = rows(stage)
    man = json.loads(MANIFEST.read_text())
    recs = [r["branches"]["refusal"] for r in rs if (r.get("branches") or {}).get("refusal")]
    feas = feasibility(rs, n_panel=len(man["panel"]))
    out = O.score(recs) if recs else None
    run = json.loads((Path(stage) / "RUN.json").read_text()) if (Path(stage) / "RUN.json").exists() else {}
    eff = (out or {}).get("questions", {}).get("C_effective", 0)
    res = {"schema": "att2.p2b.d2.pilot_results.v2", "rows": len(rs), "feasibility": feas, "accounting": accounting(rs, man),
           "outcomes": out, "oracle_guard": oracle_guard(rs), "observation": fidelity(rs),
           "archived_vs_executed_C0": [{"key": r["key"], "archived_C0": r["target"]["archived"]["C0"], "archived_episode_end": r["target"]["archived"]["episode_end"],
                                         "executed_C0_ends": [((r.get("branches") or {}).get("refusal") or {}).get("runs", {}).get("C0", {}).get(k, {}).get("end") for k in BR.REPEATS]} for r in rs],
           "resources": {k: run.get(k) for k in ("gpu_worker_hours", "worker_seconds", "end", "stopped", "planned_not_started", "not_started_reserve", "gpu_waits", "peak_gpu_used_mb")},
           "larger_experiment": {"feasibility_passed": feas["all_passed"], "refusals_with_effective_intervention": eff,
                                 "justified": bool(feas["all_passed"] and eff >= 3), "rule": man["larger_experiment_rule"]}}
    (Path(stage) / "pilot_results.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    return res


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["manifest"]:
        MANIFEST.write_text(json.dumps(manifest(), indent=1, default=str) + "\n")
        print(json.dumps({k: v for k, v in json.loads(MANIFEST.read_text()).items() if k in ("branch_counts", "resources")}, indent=1))
    elif a[:1] == ["preflight"]:
        print(json.dumps(preflight(), indent=1, default=str))
    elif a[:1] == ["launch"]:
        launch()
    elif a[:1] == ["worker"] and len(a) == 3:
        worker(int(a[1]), int(a[2]))
    elif a[:1] == ["analyse"]:
        print(json.dumps(analyse()["feasibility"], indent=1, default=str))
    else:
        sys.exit(__doc__)
