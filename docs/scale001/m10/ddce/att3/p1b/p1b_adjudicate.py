"""ATT3-P1b common adjudication of matched runs (pure; CPU). Remediation R-02 / R-09 (Neon F2, Codex 2 and 9).

One function, `adjudicate`, classifies every repeat of an arm against the matched C0 BEFORE any aggregation; the
agent-facing feedback (p1b_evidence) and the host scoring (p1b_rounds) are both derived from it, so they cannot
disagree. Per repeat, the status is exactly one of:

  missing           no run recorded for the repeat (no capture, a lost row)
  malformed         a run record without a field its status needs, or with the wrong arm or repeat (Codex D3): never
                    evidence, never a decline or a no-plan
  not_run           a matched group the GPU reserve did not start (budget skip)
  infrastructure    an infrastructure, restore or goal-check fault (uncertain)
  unverified_match  the run's start differed from the repeat's matched start (not matched evidence)
  invalid_output    the artifact produced no valid output (static gate, sandbox, interface, candidate identity)
  declined          the artifact declined (apply=false)
  no_plan           the host found no admissible plan for the artifact's output
  not_executable    a plan existed but was not dispatched
  unfinished        dispatched, but the run has no end (a cut episode): not an outcome
  executed          the arm's plan was dispatched; the outcome vector exists

Safety and lost goals are read from EVERY recorded run, whatever its status: an unsafe run or a lost goal can never be
hidden by another repeat being missing, skipped, uncertain or disagreeing (`unsafe`, `goals_lost_S`, `worse_vs_c0`).
`complete_coverage` holds only when all three repeats of the arm and of C0 are present and determinate (C0 executed;
the arm executed, invalid_output, declined, no_plan or not_executable): only then may a result earn credit."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
P1A = HERE.parent / "p1a"
for _p in (P1A, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import p1a_outcome as PO  # noqa: E402  (frozen)

REPEATS = PO.REPEATS
COMMON = ("branch", "repeat", "seed", "restore_ok", "start_digest", "start_digest_equal", "decision", "executed", "end", "goals_S",
          "goals_end", "goal_check_agrees", "safety")                   # every recorded run (d2_branch.run_record)
EXECUTED = ("within_horizon", "steps", "cost")                          # plus these for a dispatched run
SAFETY = ("monitor_stop", "safety_rejection", "disturbed")
DETERMINATE = ("executed", "invalid_output", "declined", "no_plan", "not_executable")
STATUS_TEXT = {"missing": "no run recorded", "not_run": "not run (budget reserve)", "infrastructure": "infrastructure fault (no result)",
               "unverified_match": "not run: the matched start did not verify", "invalid_output": "your code produced no valid output",
               "declined": "your code declined (apply=false)", "no_plan": "no admissible plan for your output",
               "not_executable": "plan not dispatched", "executed": "executed",
               "malformed": "no valid run record (host)", "unfinished": "dispatched; the run has no end (host)"}
CODE = {"executed": "X", "declined": "D", "no_plan": "N", "invalid_output": "I", "not_executable": "U", "missing": "M", "malformed": "M",
        "not_run": "R", "infrastructure": "F", "unverified_match": "V", "unfinished": "F"}   # compact feedback codes


def record_problems(run, arm=None, repeat=None):
    """Why a run record cannot be used as evidence: wrong arm or repeat, or a field its status needs is absent. Not-run
    and infrastructure records need only their identity (they are never outcomes)."""
    if not isinstance(run, dict):
        return ["not a record"]
    bad = []
    if arm is not None and run.get("branch") not in (arm, None) and not run.get("alias_of"):
        bad.append(f"branch {run.get('branch')!r} is not {arm!r}")
    if repeat is not None and run.get("repeat") is not None and int(run["repeat"]) != int(repeat):
        bad.append(f"repeat {run.get('repeat')!r} is not {repeat}")
    if run.get("not_run") or run.get("infrastructure"):
        return bad
    bad += [f"no {k}" for k in COMMON if k not in run]
    if not isinstance(run.get("decision"), dict):
        bad.append("decision is not a record")
    if not isinstance(run.get("safety"), dict) or any(k not in run["safety"] for k in SAFETY):
        bad.append("safety flags incomplete")
    if run.get("executed"):
        bad += [f"no {k}" for k in EXECUTED if k not in run]
        d = run.get("decision")
        if arm not in (None, "C0") and isinstance(d, dict) and (d.get("available") is not True or not isinstance(d.get("plan"), dict)):
            bad.append("executed without an available decision and its plan")   # status-specific decision fields (Codex D2)
    return bad


def identity_problems(run, c0, r):
    """Why a run's identity does not match the C0 run of its repeat (Codex D1-D3; the one check every consumer uses
    through `adjudicate`). The start digest hashes the physics, the object graph and every generator's state
    (att2p2_state.digest_now), so an equal digest certifies the initial physical state, the RNG provenance and the
    controller context. Repeat 1 keeps S's restored generators (d2_branch.rep_seed: seed None, recorded explicitly as
    restored randomness); repeats 2-3 reseed. An equality flag must agree with the digests it claims to compare.
    Not-run and infrastructure records carry no identity."""
    if not isinstance(run, dict) or not isinstance(c0, dict) or run.get("not_run") or run.get("infrastructure") or c0.get("not_run") or c0.get("infrastructure"):
        return []
    bad = []
    for who, x in (("run", run), ("C0", c0)):
        if (int(r) == 1) != (x.get("seed") is None):
            bad.append(f"{who}: seed provenance (repeat 1 keeps S's restored generators, repeats 2-3 reseed)")
    if run is c0:
        return bad
    same = run.get("start_digest") is not None and run.get("start_digest") == c0.get("start_digest")
    if not same:
        bad.append("the start digest is missing or differs from C0's")
    if run.get("seed") != c0.get("seed"):
        bad.append("the seed differs from C0's")
    for where, flag in (("run", run.get("start_digest_equal")), ("decision", (run.get("decision") or {}).get("start_digest_equal"))):
        if flag is not None and bool(flag) != same:
            bad.append(f"the {where}'s start_digest_equal contradicts the digests")
    return bad


def run_status(run, arm=None, repeat=None, c0=None):
    """The run's status; with `c0` (the matched C0 run, or the run itself for C0) its identity is checked too: a run
    whose identity does not match is "unverified_match", never an outcome."""
    if not isinstance(run, dict):
        return "missing"
    if record_problems(run, arm, repeat):
        return "malformed"
    if c0 is not None and repeat is not None and identity_problems(run, c0, repeat):
        return "unverified_match"
    v = PO.vector(run)
    d = run.get("decision") or {}
    if v["status"] == "not_run":
        return "not_run"
    if v["status"] == "uncertain":
        return "unverified_match" if run.get("start_digest_equal") is False or d.get("start_digest_equal") is False else "infrastructure"
    if v["status"] == "not_available":
        if d.get("start_digest_equal") is False:
            return "unverified_match"
        return d.get("outcome") if d.get("outcome") in ("invalid_output", "declined", "no_plan") else "no_plan"
    if v["status"] == "executed" and run.get("end") is None:
        return "unfinished"
    return v["status"]                                                  # not_executable | executed


def unsafe_run(run):
    if not isinstance(run, dict):
        return False
    s = run.get("safety") or {}
    return bool(s.get("monitor_stop") or s.get("safety_rejection") or s.get("disturbed") or run.get("safety_stop") or run.get("end") == "monitor stop")


def _goals(run, k):
    g = run.get(k) if isinstance(run, dict) else None
    return [bool(x) for x in g] if isinstance(g, (list, tuple)) else None


def adjudicate(runs, c0_runs, arm=None):
    """`runs`, `c0_runs`: {repeat: run} (repeat as int or str); `arm` the label the runs must carry. Returns the
    per-repeat table and the host flags. Safety is read from every record that has safety flags, malformed or not."""
    runs = {int(r): v for r, v in (runs or {}).items()}
    c0_runs = {int(r): v for r, v in (c0_runs or {}).items()}
    extra = sorted((set(runs) | set(c0_runs)) - set(REPEATS))
    reps, unsafe, lost_s, worse = {}, False, {}, False
    for r in REPEATS:
        a, c = runs.get(r), c0_runs.get(r)
        sa, sc = run_status(a, arm, r, c0=c if isinstance(c, dict) else None), run_status(c, "C0", r, c0=c)
        row = {"status": sa, "c0_status": sc, "unsafe": unsafe_run(a), "c0_unsafe": unsafe_run(c),
               "monitor_stop": bool(((a or {}).get("safety") or {}).get("monitor_stop")) if isinstance(a, dict) else False}
        unsafe = unsafe or row["unsafe"]
        g0, ge, gc = _goals(a, "goals_S"), _goals(a, "goals_end"), _goals(c, "goals_end")
        if g0 is not None and ge is not None:                           # host only (goals at S are evaluator truth)
            row["lost_since_S"] = [i for i, (x, y) in enumerate(zip(g0, ge)) if x and not y]
            if row["lost_since_S"]:
                lost_s[r] = row["lost_since_S"]
        if ge is not None and gc is not None:
            row["gained_vs_c0"] = [i for i, (x, y) in enumerate(zip(ge, gc)) if x and not y]
            row["lost_vs_c0"] = [i for i, (x, y) in enumerate(zip(ge, gc)) if y and not x]
        if sa == "malformed":
            row["problems"] = record_problems(a, arm, r)
        elif sa == "unverified_match":
            row["problems"] = identity_problems(a, c if isinstance(c, dict) else {}, r)
        if sc == "malformed":
            row["c0_problems"] = record_problems(c, "C0", r)
        if sa == "executed" and sc == "executed":
            va, vc = PO.vector(a), PO.c0_vector(c)
            row.update({"complete": va["complete"], "c0_complete": vc["complete"], "compare": PO.compare(va, vc)})
            worse = worse or row["compare"] == "worse"
        reps[r] = row
    coverage = not extra and all(reps[r]["status"] in DETERMINATE and reps[r]["c0_status"] == "executed" for r in REPEATS)
    return {"repeats": reps, "complete_coverage": coverage, "unexpected_repeats": extra, "unsafe": unsafe,
            "goals_lost_S": sum(len(v) for v in lost_s.values()), "lost_goal_ids_S": lost_s, "worse_vs_c0": worse,
            "executed_repeats": sum(1 for r in REPEATS if reps[r]["status"] == "executed")}


def feedback_view(adj):
    """The agent-facing projection (development feedback; B and C alike): per repeat the status text and, where both
    ran, which goal indices the artifact gained or lost against the matched C0 (from the end-of-episode verdicts both
    conditions receive under D11). Nothing about goals at the decision state (host only)."""
    out = {}
    for r, row in adj["repeats"].items():
        x = {"status": STATUS_TEXT[row["status"]], "c0": STATUS_TEXT[row["c0_status"]], "monitor_stop": row["monitor_stop"]}   # never the offline audit
        for k in ("complete", "c0_complete", "gained_vs_c0", "lost_vs_c0"):
            if k in row:
                x[k] = row[k]
        out[str(r)] = x
    return out
