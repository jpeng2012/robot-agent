#!/usr/bin/env python3
"""ATT3-P1b launcher and worker (prepared on CPU; NEVER launched without GO_p1b_pilot.json, which is written only on
the user's instruction; the simulator worker modes are untested on the simulator).

  python3 p1b_pilot.py go-check               why the experiment may not start (CPU)
  python3 p1b_pilot.py preflight              P1a's preflight (attempt-4, D2 freeze and tests, P1a tests) + P1b tests,
                                              the P1b freeze list and the panels (no simulator)
  python3 p1b_pilot.py plan ROUND             the jobs of a round (0 export, 1..4 development, final)
  python3 p1b_pilot.py manifest-proposed      write P1B_FREEZE_MANIFEST_PROPOSED.json (what the freeze would pin)
  python3 p1b_pilot.py export               phase "export": round 0 on the GPU (needs the GO naming it)
  python3 p1b_pilot.py develop              phase "develop": the four agent sessions and development rounds 1..4, then
                                              the session close, the selection and the final pin (GO + the user's
                                              paid-call authorization record; paid and GPU)
  python3 p1b_pilot.py final                phase "final": the pinned artifacts, C0, the 5 library arms and the 2 host
                                              controls (K_HS, K_HX) on every panel (GPU)
  python3 p1b_pilot.py early                DEFERRED (2026-12-20 core-only scope): refused under any GO in this version
                                              (implementation preserved; N1, N2, N7, Codex D7 outstanding)
  python3 p1b_pilot.py analyse              the final results (CPU; after the final phase)
  python3 p1b_pilot.py worker ROUND LI JOB    one panel episode (robocasa interpreter; started by the launcher only)

Authorization lifecycle (`lifecycle`, tested): the GO names its phases in `scope`; a phase runs at most once, ever
(GO_CONSUMED.jsonl records its start and its end; an interrupted phase is not restarted without a protocol
amendment); develop needs export ended complete; final needs develop ended complete and the final pin; a worker runs
only inside a phase started under the current GO. Core only: a GO whose scope names a phase outside export, develop
and final is invalid, and the early phase is refused whatever the GO says. develop ends complete only with a verified
pin AND a verified pin-bound membership audit; final verifies both before it is consumed.

Rounds (protocol §3): round 0 regenerates the 15 development captures and exports, per case, the decision view, the
plan_check snapshot (estimate and the planner's kinematics cache at S) and the evidence bundles (B and C); rounds
1..4: each session's submission of the round is executed on the 15 development cases (C0 + every round artifact, 3
matched repeats, the deployed guard); `final`: the frozen artifacts (at most one per session, the pre-declared rule)
with C0, the 5 library arms and the 2 host-search controls on the 36 refusals; `early` (its own phase): the
initial-plan arms on the 6 dead-end tasks (D14 option B; oracle-timed). Reused unchanged: p1a_pilot (preflight, Budget, launcher, worker structure), a4_run,
d2_branch, d2_pilot, p1a_branch; p1b_branch for the generated arms.

Stop rules (checked by `stop_rules`, before every round and after every row):
  any safety stop, unsafe run (any repeat, whatever the other repeats), restore failure        -> P1b stops (interface fix)
  an artifact with a regression, a lost goal or an audit rejection                             -> that artifact is rejected
  the GPU cap reserve                                                                          -> groups / episodes not started
  a session at its API cap, the stage at its API cap                                           -> that session ends / no session advances
  an infrastructure failure, a missing row or an unstarted group                              -> the round is incomplete, reported
  the round-1 forecast exceeding a cap                                                         -> HOLD.json; no further spending
                                                                                                  until the user writes CONTINUE"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
P1A = HERE.parent / "p1a"
for p in (P1A, HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

ROOT = HERE.parents[5]
ATTEMPT = 2                                                             # core attempt 1 (Sonnet 5.5) was interrupted for the model change: preserved, never resumed
GO = HERE / "GO_p1b_pilot_att2.json"
CONSUMED_CORE_GOS = ("607a1dd3d330ff8d6893ecf24b31cc37da3623f65be3cd7d2ad858e2101540b4",)   # attempt 1: never reused
MANIFEST = HERE / "P1B_FREEZE_MANIFEST_PROPOSED.json"                   # becomes P1B_FREEZE_MANIFEST.json at the freeze
FINAL_MANIFEST = HERE / "P1B_FREEZE_MANIFEST_ATT2.json"
PROTOCOL = HERE / "P1B_PROTOCOL.md"
FROZEN = HERE / "p1b_frozen_att2.sha256"
OUT = ROOT / "out/att3p1b_att2"
CAP_H_MAX = 12.0                                                        # hard cap, one worker (the user 2026-12-21; planning target 8.95 h; was 9.0)
# The usable panel (predeclared before the freeze; the user 2026-12-21, "Historical capture treatment"). A case is
# USABLE when its capture is the same historical failure (p1b_equiv class A or B) or, for an agent-unseen case with no
# archive, when its refusal was reproduced (class N). A different (C) or unreproduced (D) refusal stays in the fixed
# denominator, earns no historical recovery credit, is reported separately, and is never substituted or recaptured.
# It stops nothing by itself. Minimum usable cases per panel: at least 80% (rounded up) of 15 / 5 / 16. Development
# is checked at round 0, BEFORE any paid session: below it the export phase ends "stopped" (no agent has seen a case
# and nothing was spent on the API). Regression and agent-unseen are captured in the final round only: below the
# minimum that panel's endpoints are reported as descriptive (not interpretable as the predeclared comparison).
MIN_USABLE = {"development": 12, "regression": 4, "unexposed": 13}
USABLE_CLASSES = ("A", "B", "N")
CAP_SESSION_USD, CAP_STAGE_USD = 16.20, 64.80                           # core attempt 2 (the user 2026-12-21): with attempt 1's $3.17 under the $68 experiment cap (D18 was 17 / 68)
RESERVE_S = 900
ROUNDS = ("0", "1", "2", "3", "4", "final", "early")
PHASES = {"export": ("0",), "develop": ("1", "2", "3", "4"), "final": ("final",), "early": ("early",)}
PREVIOUS = {"develop": "export", "final": "develop", "early": "final"}
CORE = ("export", "develop", "final")                                   # the core experiment (the user's 2026-12-20 scope)
DEFERRED = {"early": ("the earlier-intervention phase is DEFERRED to a separately authorized experiment: Neon N1 (early row reader), "
                      "N2 (per-authorization GPU accounting), N7 (lifecycle edges) and Codex D7 (admission vs reserve) are outstanding; "
                      "it needs a protocol amendment, a new freeze and its own GO")}
CONSUMED = OUT / "GO_CONSUMED.jsonl"
CAL = ROOT / "docs/v2_f048/calibration.json"                            # F048's placement-error bound (TOLe)
EARLY_EST_S = 600.0                                                     # an early episode before one is observed
P1B_TESTS = ("tests/test_m10_att3_p1b.py", "tests/test_m10_att3_p1b_remediation.py", "tests/test_m10_att3_p1b_core.py", "tests/test_m10_att3_p1b_confirm.py",
             "tests/test_m10_att3_p1b_equiv.py")
P1B_CODE = tuple(f"docs/scale001/m10/ddce/att3/p1b/{f}" for f in (
    "p1b_interface.py", "p1b_child.py", "p1b_runner.py", "p1b_apply.py", "p1b_plancheck.py", "p1b_branch.py", "p1b_evidence.py",
    "p1b_artifact.py", "p1b_session.py", "p1b_panels.py", "p1b_pilot.py", "p1b_rounds.py", "p1b_early.py", "p1b_transport.py",
    "p1b_api_budget.py", "p1b_opportunity_audit.py", "capability_artifact.schema.json", "schema_env/requirements.lock", "schema_env/check_schema.py",
    "p1b_panels.json", "p1b_gap_analysis.py", "p1b_gap_analysis.json", "p1b_budget.py", "p1b_adjudicate.py", "p1b_controls.py",
    "p1b_api_replay.py", "p1b_equiv.py", "p1b_reference.py", "p1b_prices.py", "p1b_model_check.py")) + P1B_TESTS
SESSIONS = (("s1", "B_ordinary_logs"), ("s2", "B_ordinary_logs"), ("s3", "C_structured_evidence"), ("s4", "C_structured_evidence"))
ORDERS = {"1": ("s1", "s3", "s2", "s4"), "2": ("s3", "s1", "s4", "s2"), "3": ("s2", "s4", "s1", "s3"), "4": ("s4", "s2", "s3", "s1")}
# R-05: the B/C order in which sessions advance is counterbalanced over the rounds (each session first once; B first in
# rounds 1 and 3, C first in 2 and 4). Sessions are independent: the order changes only waits, never information.
HOLD, CONTINUE = "HOLD.json", "CONTINUE"
CONTROL_LABELS = ("K_HS", "K_HX")                                       # p1b_controls.TAGS (final round only; R-07)
DEAD_ENDS = ("distinct_crowded_570205@clean", "similar_crowded_561207@nominal", "similar_swap_571002@clean",
             "distinct_cycle_560108@clean", "twin_crowded_572205@nominal", "distinct_cycle_560102@nominal")
EARLY_ARMS = ("C0e", "B3e", "TOLe")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def impl_hashes():
    """Every pinned file's hash; a missing file is an error, never skipped (F7)."""
    missing = [c for c in P1B_CODE if not (ROOT / c).exists()]
    if missing:
        raise FileNotFoundError(f"pinned P1b files missing: {missing}")
    return {c: sha(ROOT / c) for c in P1B_CODE}


# ------------------------------------------------------------------ authorization (never written here)
def frozen_check():
    if not FROZEN.exists():
        return {"ok": False, "bad": ["no p1b_frozen.sha256 (written only at the freeze)"]}
    bad, listed = [], set()
    for line in FROZEN.read_text().splitlines():
        if line.strip():
            parts = line.split(None, 1)
            if len(parts) != 2 or len(parts[0]) != 64 or any(ch not in "0123456789abcdef" for ch in parts[0]):
                bad.append(f"malformed line: {line[:80]!r}")
                continue
            h, f = parts[0], parts[1].strip()
            listed.add(f)
            q = ROOT / f
            if not q.exists() or sha(q) != h:
                bad.append(f)
    bad += [f"not pinned: {c}" for c in P1B_CODE if c not in listed]   # an empty or partial list never verifies (F7)
    return {"ok": not bad, "bad": bad, "sha256": sha(FROZEN)}


def phase_of(rnd):
    return next(ph for ph, rs in PHASES.items() if str(rnd) in rs)


def consumption(path=None):
    path = Path(path or CONSUMED)
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def lifecycle(phase, go_sha, scope, rows, starting, pin_exists=False):
    """Why `phase` may not start (`starting`) or may not be running under the GO `go_sha` (a worker, a round inside
    the phase). `rows`: GO_CONSUMED.jsonl. Pure; tested."""
    if phase not in PHASES:
        return [f"unknown phase {phase!r}"]
    if not isinstance(scope, (list, tuple)) or not all(isinstance(s, str) for s in scope):
        return [f"the GO's scope must be a list of phase names, not {type(scope).__name__}"]   # never a substring test (F12)
    if phase in DEFERRED:
        return [DEFERRED[phase]]
    why = [] if phase in scope else [f"phase {phase!r} is not in the GO's scope {list(scope)}"]
    if not set(scope) <= set(CORE):
        why.append(f"the GO's scope {list(scope)} names a phase outside the core experiment {list(CORE)}")
    mine = [r for r in rows if r.get("phase") == phase]
    if any(r.get("event") == "end" for r in mine):
        why.append(f"phase {phase!r} has ended: a phase never runs twice")
    if starting:
        if mine:
            why.append(f"phase {phase!r} was already started (GO {mine[0].get('go_sha256', '?')[:12]}): consumed; an interrupted phase needs a protocol amendment")
        prev = PREVIOUS.get(phase)
        if prev and not any(r.get("phase") == prev and r.get("event") == "end" and r.get("outcome") == "complete" for r in rows):
            why.append(f"phase {prev!r} has not ended complete")
        if phase == "final" and not pin_exists:
            why.append("the final artifacts are not pinned")
    elif not any(r.get("event") == "start" and r.get("go_sha256") == go_sha for r in mine):
        why.append(f"phase {phase!r} is not running under this GO")
    return why


def _consume(event, phase, go_sha, **kw):
    CONSUMED.parent.mkdir(parents=True, exist_ok=True)
    with open(CONSUMED, "a") as f:
        f.write(json.dumps({"event": event, "phase": phase, "go_sha256": go_sha, "t": time.strftime("%Y-%m-%d %H:%M:%S"), **kw}, default=str) + "\n")


def develop_pin():
    """The final pin's hash as the develop phase's end row recorded it (None before)."""
    return next((r.get("pin_sha256") for r in consumption() if r.get("phase") == "develop" and r.get("event") == "end"), None)


def develop_audit():
    """The membership audit's digest as the COMPLETED develop phase's end row recorded it (None otherwise): final
    launch, every final worker and the analysis bind to exactly this audit (confirmation audits: Neon C3, Codex D5)."""
    return next((r.get("audit_sha256") for r in consumption() if r.get("phase") == "develop" and r.get("event") == "end"
                 and r.get("outcome") == "complete"), None)


def go_check(worker=False, paid=False, phase=None, starting=False):
    """Why the experiment may not run. `paid`: the session phase also needs the user's paid-call authorization record
    named in the GO (read by m8_real.paid_step through acquisition_harness_v2.paid_step_v2). `phase`: the lifecycle
    (`starting` a phase, or running inside one)."""
    if not GO.exists():
        return {"ok": False, "why": [f"no {GO.name}: ATT3-P1b is not authorized (GPU, simulator and paid calls need a separate GO)"]}
    g, why = json.loads(GO.read_text()), []
    if sha(GO) in CONSUMED_CORE_GOS:
        why.append("this GO was consumed by core attempt 1: never reused")
    if g.get("experiment") != "ATT3-P1B":
        why.append(f"{GO.name} is not an ATT3-P1B record")
    if g.get("attempt") != ATTEMPT:
        why.append(f"{GO.name} is not an attempt-{ATTEMPT} record")
    final = FINAL_MANIFEST
    if not final.exists() or g.get("manifest_sha256") != sha(final):
        why.append("no frozen manifest, or it differs from the authorized one")
    if not PROTOCOL.exists() or g.get("protocol_sha256") != sha(PROTOCOL):
        why.append("the protocol differs from the authorized one")
    fz = frozen_check()
    if not fz["ok"] or g.get("p1b_frozen_sha256_file_sha256") != fz.get("sha256"):
        why.append(f"the P1b freeze list differs or does not verify: {fz.get('bad')}")
    if any((g.get("sha256") or {}).get(f) != h for f, h in impl_hashes().items()):
        why.append("code differs from the authorized hashes")
    cap = g.get("hard_cap_gpu_worker_hours")
    if not isinstance(cap, (int, float)) or isinstance(cap, bool) or not 0 < cap <= CAP_H_MAX:
        why.append(f"no valid GPU cap (0 < cap <= {CAP_H_MAX})")
    usd = g.get("api_caps_usd") or {}
    if usd.get("session") != CAP_SESSION_USD or usd.get("stage") != CAP_STAGE_USD:
        why.append(f"the API caps must be {CAP_SESSION_USD} per session and {CAP_STAGE_USD} for the stage")
    if paid:
        why += paid_problems(g.get("paid_authorization"))
    if phase is not None:
        why += lifecycle(phase, sha(GO), g.get("scope"), consumption(), starting, pin_exists=(OUT / "roundfinal" / "FINAL_PIN.json").exists())
    return {"ok": not why, "why": why, "cap_h": cap, "go_sha256": sha(GO), "paid_authorization": g.get("paid_authorization")}


def paid_problems(path):
    """The paid-call authorization record named in the GO must exist and authorize exactly the stage cap (F7)."""
    if not path or not Path(path).exists():
        return ["no paid-call authorization record named in the GO"]
    try:
        a = json.loads(Path(path).read_text())
    except ValueError:
        return ["the paid-call authorization record is not JSON"]
    cap = a.get("api_usd_cap") if isinstance(a, dict) else None
    if not isinstance(cap, (int, float)) or isinstance(cap, bool) or abs(cap - CAP_STAGE_USD) > 1e-9:
        return [f"the paid-call authorization's api_usd_cap ({cap!r}) is not the stage cap {CAP_STAGE_USD}"]
    return []


# ------------------------------------------------------------------ stop rules (pure; tested)
def stop_rules(rows, ledger, cap_h, used_h):
    """Decisions from the rows so far and the API ledger. Returns {"stop": reason or None, "reject": {artifact: why},
    "sessions_ended": [...], "advance": bool}."""
    import p1b_rounds as RD
    out = {"stop": None, "reject": {}, "sessions_ended": [], "advance": True}
    for r in rows:
        if r.get("safety_stop") or r.get("incident"):
            out["stop"] = f"safety stop in {r.get('key')}: P1b stops for an interface review"
        if r.get("infrastructure"):
            out["stop"] = out["stop"] or f"infrastructure failure in {r.get('key')}: the round stops"
        if (r.get("branches") or {}).get("stop"):                       # e.g. an export that does not match the archive
            out["stop"] = out["stop"] or r["branches"]["stop"]
        for arm, reps in (((r.get("branches") or {}).get("refusal") or {}).get("runs") or {}).items():   # every arm, C0 and library included (Neon C4)
            for rr, run in (reps or {}).items():
                if RD.AJ.unsafe_run(run):
                    out["stop"] = f"{arm} unsafe in {r.get('key')} repeat {rr}: P1b stops for an interface review"
        for label, res in ((r.get("scored") or {}).get("artifacts") or {}).items():
            if res.get("unsafe"):                                       # any repeat, complete evidence or not (R-02)
                out["stop"] = f"{label} unsafe in {r.get('key')}: P1b stops for an interface fix"
            if res.get("regression") or res.get("goals_lost") or res.get("audit_rejections"):
                out["reject"].setdefault(label, f"regression, lost goal or audit rejection in {r.get('key')}")
    total = 0.0
    for name, usd in (ledger or {}).items():
        total += usd
        if usd >= CAP_SESSION_USD - 1e-9:
            out["sessions_ended"].append(name)
    if total >= CAP_STAGE_USD - 1e-9:
        out["advance"] = False
    if cap_h is not None and (cap_h - used_h) * 3600 < RESERVE_S:
        out["stop"] = out["stop"] or "GPU cap reserve reached"
    return out


def selection_rule(results):
    """The frozen artifact of a session (pre-declared). QUALIFIED: complete matched evidence on every expected
    development case, never rejected, never unsafe, a dispatched plan on at least one case (Neon N5) and at least one
    full or partial development recovery. Among the qualified, the most development cases recovered completely in
    every repeat; ties: more partial recoveries, more cases with a dispatched plan, more cases with a valid output,
    fewer logical moves (aliases included), the later round. None: NO QUALIFIED ARTIFACT, an explicit result (an
    always-declining or never-executing artifact, incomplete evidence or an invalid submission never wins, and the
    zero-move tie-break cannot favour abstention). results: [{"label", "round", "rejected", "unsafe",
    "complete_coverage", "executed_cases", "valid_cases", "full", "partial", "moves"}]."""
    ok = [r for r in results if not r["rejected"] and not r["unsafe"] and r.get("complete_coverage") is True
          and r.get("executed_cases", 0) > 0 and r.get("full", 0) + r.get("partial", 0) >= 1]
    if not ok:
        return None
    return max(ok, key=lambda r: (r["full"], r["partial"], r["executed_cases"], r["valid_cases"], -r["moves"], r["round"]))["label"]


# ------------------------------------------------------------------ jobs
def panels():
    import p1b_panels as PN
    return PN.load()


def early_arms(stage=None):
    """The early arms of the final round: the controls, then the pinned artifacts (none before the pin)."""
    f = Path(stage or OUT) / "roundfinal" / "artifacts.json"
    return list(EARLY_ARMS) + ([a["label"] for a in json.loads(f.read_text())] if f.exists() else [])


def plan_jobs(rnd, stage=None):
    """(mode, list_index, job[, arm, repeat]) per process: one panel episode per job; the early arms one full episode
    per (task, repeat, arm) process, a repeat's arms consecutive (a matched group; `launch_round` starts a group only
    if all of it fits the cap)."""
    pan = panels()["panels"]
    dev = pan["development"]
    if rnd == "0":
        return [("export", e["list_index"], k) for k, e in enumerate(dev)]
    if rnd in ("1", "2", "3", "4"):
        return [("refusal", e["list_index"], k) for k, e in enumerate(dev)]
    if rnd == "final":                                                  # unexposed first: a stop costs transfer data last
        allc = pan["unexposed"] + pan["regression"] + dev
        return [("refusal_final", e["list_index"], k) for k, e in enumerate(allc)]
    if rnd == "early":                                                  # its own phase (R-10): reported apart, authorized apart
        li, jobs = {e["key"]: e["list_index"] for e in dev}, []
        for key in DEAD_ENDS:
            for r in (1, 2, 3):
                for arm in early_arms(stage):
                    jobs.append(("early", li[key], len(jobs), arm, r))
        return jobs
    raise ValueError(f"unknown round {rnd!r}")


def artifacts_of(rnd):
    """The artifacts executed in a round: every session's submission of that round (development), or the frozen ones
    (final). Each: {"label", "code", "sha256"}; Type II gap reports are never executed."""
    import p1b_rounds as RD
    d = OUT / f"round{rnd}" / "artifacts.json"
    arts = json.loads(d.read_text()) if d.exists() else []
    for a in arts:                                                      # reverified at execution (R-12)
        bad = RD.binding_problems(a)
        if bad:
            raise RuntimeError(f"artifact {a['label']}: {bad}")
    return arts


EXPORT_TOL = 1e-6                                                       # historical (Q0 attempt 1); no longer the export criterion (p1b_equiv)


def ARCHIVED_E0_ST(key):
    """P1a attempt 2's archived decision estimate at the refusal (development cases only)."""
    import p1b_gap_analysis as GA
    r = GA.rows().get(key)
    return None if r is None else [list(x) for x in r["branches"]["refusal"]["runtime"]["e0"]["st"]]


def capture_verdicts(rows, archive=None):
    """Every row's captured refusal against P1a's archived refusal of the same case (p1b_equiv.classify; Q0 attempt 1
    and the REP diagnostic showed the capture is not bit-reproducible across processes). {key: verdict}. A case with no
    archived refusal (the unexposed panel) is only checked for a captured decision record: class "N", or D without one.
    A key captured twice is D (never one of the two chosen). A row that is neither a capture (the worker's `capture`
    field) nor carries a decision record is left to `completeness`."""
    import p1b_equiv as EQ
    if archive is None:
        import p1b_gap_analysis as GA
        archive = GA.rows()
    out, seen = {}, {}
    for r in rows:
        seen[r.get("key")] = seen.get(r.get("key"), 0) + 1
    for r in rows:
        k, br = r.get("key"), r.get("branches") or {}
        cap = EQ.record(r, "export" if "export" in br else "refusal")
        if cap is None and "capture" not in br:                         # not a capture row (malformed: `completeness` reports it)
            continue
        if seen[k] > 1:
            out[k] = {"class": "D", "why": [f"{seen[k]} rows for one case"], "identity_differs": [], "beyond_envelope": [], "metrics": None}
        elif k not in archive:
            out[k] = ({"class": "N", "why": ["no archived refusal (not a P1a case): reproduction only"], "identity_differs": [], "beyond_envelope": [],
                       "metrics": None} if cap is not None else EQ.classify(None, None) | {"why": ["the refusal was not reproduced"]})
        else:
            out[k] = EQ.classify(EQ.record(archive[k], "archive"), cap)
    return out


def capture_stop(rows, archive=None):
    """The stop reason of a round from its captures, else None. A different (C) or unreproduced (D) historical refusal
    does NOT stop a round (the user 2026-12-21): the case stays in the denominator without historical credit
    (`usable_panel`, `analyse`). Two stops remain: a case captured more than once (an integrity fault: never one of
    the two chosen), and a development panel that can no longer reach its predeclared usable minimum."""
    if archive is None:
        import p1b_gap_analysis as GA
        archive = GA.rows()
    v = capture_verdicts(rows, archive)
    dup = sorted(k for k, x in v.items() if any("rows for one case" in w for w in x["why"]))
    if dup:
        return f"a case captured more than once: {', '.join(dup)}"[:500]
    dev = [e["key"] for e in panels()["panels"]["development"]]
    lost = sorted(k for k in dev if k in v and v[k]["class"] not in USABLE_CLASSES)
    if len(lost) > len(dev) - MIN_USABLE["development"]:
        return ("usable development panel below the predeclared minimum (%d of %d): %s"
                % (MIN_USABLE["development"], len(dev), "; ".join(k + ": " + v[k]["class"] for k in lost)))[:500]
    return None


def usable_panel(verdicts, keys, panel):
    """A panel's usable cases against its predeclared minimum, and the cases without historical credit (their class
    and reason). A case without any row is not usable and is listed as "no row" (an evidence gap, reported by
    `completeness`; never a scientific negative)."""
    cls = {k: (verdicts.get(k) or {}).get("class") for k in keys}
    usable = sorted(k for k in keys if cls[k] in USABLE_CLASSES)
    return {"panel": panel, "expected": len(keys), "usable": len(usable), "minimum": MIN_USABLE[panel], "met": len(usable) >= MIN_USABLE[panel],
            "usable_cases": usable,
            "no_historical_credit": {k: {"class": cls[k] or "no row", "why": (verdicts.get(k) or {}).get("why") or ["no capture row"]}
                                     for k in keys if cls[k] not in USABLE_CLASSES}}


def not_reproduced(rows):
    """Keys whose single row records that the refusal was not reproduced: a capture was looked for and none selected
    (the worker's `capture` with no index), so the row carries neither an export nor a refusal. Not an infrastructure
    row and not a missing row."""
    by = {}
    for r in rows:
        by.setdefault(r.get("key"), []).append(r)
    out = set()
    for k, rs in by.items():
        br = rs[0].get("branches") or {}
        cap = br.get("capture")
        if len(rs) == 1 and isinstance(cap, dict) and cap.get("index") is None and not br.get("export") and not br.get("refusal") \
                and not rs[0].get("infrastructure") and not rs[0].get("safety_stop"):
            out.add(k)
    return out


def unreproduced_dev(stage=None):
    """Development cases whose round-0 capture did not reproduce the refusal: there is no state S, no reference and no
    evidence, so no later round starts a job on them, no session is given them, and every score counts them as
    "not reproduced" (in the denominator, no credit)."""
    import p1a_pilot as PP
    dev = {e["key"] for e in panels()["panels"]["development"]}
    return not_reproduced(PP.rows(Path(stage or OUT) / "round0")) & dev


def library_at_S(env, BR, PB, library, safety_stop):
    """The library arms' DECISIONS at the captured S, recomputed on this capture (repeat 1; no execution): the same
    decision-only calls the branch phases make before executing an arm (`p1a_branch.decision_check` for the B arms,
    `d2_branch._decision_only` for C1 and C2), inside the deployed-constraint phase and the authority watch. The
    repeat's reference start digest must be set (`env.start_digest[1]`). An arm whose decision cannot be recomputed is
    recorded as missing with the reason (never filled from the archive); a safety stop is never swallowed. S is
    restored at the end."""
    out, t0, held = {}, time.time(), env.guard.phase
    try:
        env.guard.phase = "D"
        with BR.authority_watch() as calls:
            for kind in library:
                try:
                    d = PB.decision_check(env, kind, 1)[0] if kind in PB.NEW else BR._decision_only(env, kind, 1)
                    out[kind] = {"decision": d}
                except safety_stop:
                    raise
                except Exception as x:                                  # noqa: BLE001  (recorded: the evidence says missing)
                    out[kind] = {"missing": f"not recomputed on this capture: {type(x).__name__}: {x}"[:300]}
    finally:
        env.guard.phase = held
        env.restore("after the library decisions at S")
    return {"source": "recomputed at this capture's S (repeat-1 decision only; nothing executed)", "repeat": 1, "arms": out,
            "authority_calls": list(calls), "seconds": time.time() - t0}


# ------------------------------------------------------------------ worker (simulator side; untested on the simulator)
def worker_gate(rnd):
    """A worker's authorization, before it reads any case (tested on the production path): the phase is not
    deferred, the GO verifies and the phase is running under it, the round is in progress (its RUN.json exists and
    is not finished), and in the final round the pin and the pin-bound membership audit verify. Exits otherwise.
    Returns the pinned artifacts (final round) or []."""
    import p1b_rounds as RD
    if phase_of(rnd) in DEFERRED:                                       # core-only: never under any GO in this version
        sys.exit(f"not authorized: {DEFERRED[phase_of(rnd)]}")
    g = go_check(worker=True, phase=phase_of(rnd))
    if not g["ok"]:
        sys.exit(f"not authorized: {g['why']}")
    run_f = OUT / f"round{rnd}" / "RUN.json"
    if not run_f.exists():
        sys.exit("not authorized: no round in progress (workers are started by the launcher)")
    if json.loads(run_f.read_text()).get("finished"):
        sys.exit(f"round {rnd} has finished: no worker starts after its end (F12)")
    if rnd != "final":
        return []
    pin = develop_pin()
    if pin is None:
        sys.exit("no final pin recorded by the develop phase")
    try:
        arts = RD.verify_pin(OUT, pin)
        RD.verify_audit(OUT, pin, develop_audit())                      # the pin-bound, recorded audit (Codex D5, Neon C3)
    except PermissionError as x:
        sys.exit(f"not authorized: {x}")
    return arts


def reference_of(rnd, mode, target):
    """The reference session of a job (p1b_reference; qualified by Q0 attempt 5, where the Q0 driver installs its own
    rule). Round 0 records each development refusal once, as a sealed reference. Every later round re-creates a
    DEVELOPMENT case from that reference by recorded-action replay and runs no arm before the replay is verified
    exactly (p1b_reference.admit), so every round's arms start from the one captured refusal. A regression or
    agent-unseen case has no reference (it is first run in the final round): None, a fresh capture, as before.
    A development case without a valid reference does not start."""
    import p1a_pilot as PP
    import p1b_reference as REF
    if str(rnd) == "0":
        return {"mode": "record"}
    key = target["key"]
    if key not in {e["key"] for e in panels()["panels"]["development"]}:
        return None
    st = OUT / "round0"
    rows = [r for r in PP.rows(st) if r.get("key") == key]
    exp = ((rows[0].get("branches") or {}).get("export") or {}) if len(rows) == 1 else {}
    if not exp.get("reference"):
        sys.exit("not started: round 0 recorded no single reference of this case (nothing to replay)")
    try:
        ref = REF.load(reference_path(st, key), expect=exp["reference"])
        store = REF.load_store(REF.store_path(reference_path(st, key)), ref)   # the recorded observer images the reference seals
        snap = json.loads((st / f"{key.replace('@', '__')}.snapshot.json").read_text())
    except (REF.ReplayError, OSError, ValueError) as x:
        sys.exit(f"not started: {x}"[:400])
    dec = ref["components"]["decision"]
    if dec.get("view_id") != exp.get("view_id") or dec.get("snapshot_sha256") != REF.digest(snap):
        sys.exit("not started: the exported view or snapshot is not the one the reference binds")
    return {"mode": "replay", "ref": ref, "observer_store": store}


def replay_problems(rows, stage=None):
    """Why a later round's development rows are not arms run on the verified replay of round 0's references (empty:
    they are): each row carries a verified replay, with every component compared and the channel released by the
    verification, of the reference and the decision view its round-0 row sealed. Rows of other panels are not
    replays and are left out."""
    import p1a_pilot as PP
    import p1b_reference as REF
    dev = {e["key"] for e in panels()["panels"]["development"]}
    exp = {r.get("key"): ((r.get("branches") or {}).get("export") or {}) for r in PP.rows(Path(stage or OUT) / "round0")}
    bad = []
    for r in rows:
        if r.get("key") not in dev or r.get("safety_stop") or r.get("infrastructure"):
            continue
        x, e = (r.get("branches") or {}).get("replay") or {}, exp.get(r.get("key")) or {}
        if not (x.get("verified") is True and x.get("channel_released") is True and x.get("observer_released") is True
                and not REF.boundary_problems(x.get("boundary")) and not REF.boundary_problems(x.get("after_arms"))
                and x.get("components") == list(REF.EXACT)
                and x.get("seal") and x.get("seal") == (e.get("reference") or {}).get("seal") and x.get("view_id") and x.get("view_id") == e.get("view_id")):
            bad.append(r.get("key"))
    return bad


def reference_path(stage, key):
    return Path(stage) / f"{key.replace('@', '__')}.reference.json.gz"


def reference_provenance(PP):
    """What a reference binds beyond the trajectory: the pinned implementation, the run definitions (simulator and
    controller configuration), the policy checkpoint's identity and the library versions."""
    import importlib.metadata as MD
    import v2_baseline_policy as BP
    ptr = BP.pointer()
    ver = {}
    for name in ("mujoco", "robosuite", "robocasa", "numpy"):
        try:
            ver[name] = MD.version(name)
        except MD.PackageNotFoundError:
            ver[name] = None
    return {"implementation_sha256": impl_hashes(), "run_definitions_sha256": hashlib.sha256(json.dumps(PP.RUN.DEFS, sort_keys=True, default=str).encode()).hexdigest(),
            "policy": {k: ptr.get(k) for k in ("name", "path", "model_sha256", "files_sha256", "step", "run")}, "versions": ver,
            "python": sys.version.split()[0]}


def worker(rnd, li, job):
    import contextlib
    import p1a_pilot as PP
    import p1b_apply as AP
    import p1b_branch as GB
    import p1b_controls as CT
    import p1b_reference as REF
    pin_arts = worker_gate(rnd)
    pan = panels()
    allc = {e["list_index"]: e for v in pan["panels"].values() for e in v}
    spec = plan_jobs(rnd)[job]                                          # the mode is the job's: a dead-end task has several jobs
    mode, li_job = spec[0], spec[1]
    if li_job != li:
        sys.exit(f"job {job} of round {rnd} is list index {li_job}, not {li}")
    target = allc[li]
    stage = OUT / f"round{rnd}"
    stage.mkdir(parents=True, exist_ok=True)
    import v2_f046_worker as M46
    kit = GB.Kit(M46.B, runner=CT.runner)                              # no panel information in the kit (R-14)
    if rnd in ("final", "early"):                                       # the pinned artifacts only, checked before any case is read
        arts = pin_arts + (CT.artifacts() if rnd == "final" else [])
    else:
        arts = artifacts_of(rnd) if mode != "export" else []
    if mode == "early":
        return early_worker(PP, GB, target, kit, stage, job, spec[3], spec[4], arts)
    refst = reference_of(rnd, mode, target)                             # None, {"mode": "record"} or {"mode": "replay", "ref": ...}

    def decision_view(env, m):
        """The decision view at S, as the export computes it (S is restored before and after)."""
        _, _, _, rec, _, start = PP.PB._prepare(env, "EXPORT", 1, "export at S")
        st_c = tuple(tuple(x) for x in env.L["st_c"])
        view = AP.view_from_model(m, st_c, PP.BR._left(env.N, rec), rec["steps"], "refusal", refused=(env.L["i"], env.L["tgt"]), bench=M46.B)
        env.restore("after the export")
        return view, st_c, start

    def components(B, env, stack, k, tr, t, m, view):
        return REF.observe(refst, B, env, stack.captures[k], t, target, PP.DF.P.runtime_view(tr), view["view_id"], AP.snapshot(m, view),
                           reference_provenance(PP), episode=PP.RUN._episode,
                           jsonable=lambda x: json.loads(json.dumps(x, default=PP.RUN._jsonable)))

    def phase(B, stack, tgt, t, ctl, raw_move, can_start=None):
        k, how = PP.DP.select_capture(stack, tgt)
        out = {"capture": {"index": k, "selection": how, "n_captures": len(stack.captures)}}
        if k is None:
            return out
        tr = stack.traces[k]
        env = PP.BR.Env(B, B.W59, stack, k, tr, t, PP.RUN.DEFS, ctl, raw_move, goal_fn=PP.PO.GoalRecorder())
        m, sim = env.L["refs"]["m"], env.L["refs"]["sim"]
        if mode == "export":                                            # the decision view and the plan_check snapshot at S
            view, st_c, start = decision_view(env, m)
            env.start_digest.setdefault(1, start)                       # the repeat-1 reference a C0 branch would set
            comp = components(B, env, stack, k, tr, t, m, view) if refst is not None else None   # before the library decisions
            out["export"] = {"view_id": view["view_id"], "st_c": [list(x) for x in st_c], "archived_st": ARCHIVED_E0_ST(tgt["key"]),
                             "runtime": PP.DF.P.runtime_view(tr)}
            # the snapshot of THIS capture (every arm and every agent works on it); its archive equivalence is decided
            # at the stage from the whole row (p1b_equiv via capture_verdicts), never by a numeric identity here
            (stage / f"{tgt['key'].replace('@', '__')}.snapshot.json").write_text(json.dumps(AP.snapshot(m, view)) + "\n")
            # the library's decisions on THIS capture (agent evidence never uses the archive's; after the snapshot is written)
            out["export"]["library"] = library_at_S(env, PP.BR, PP.PB, GB.LIBRARY, GB.P.SafetyStop)
            if refst is not None:                                       # the immutable reference of this refusal (sealed once, never rewritten)
                f = reference_path(stage, tgt["key"])
                if f.exists() or REF.store_path(f).exists():
                    raise GB.P.SafetyStop(f"a reference of {tgt['key']} already exists: a refusal is captured once")
                if not comp["observer_channel"]:                        # the colour hook saw nothing: a replay could not substitute the observers' input
                    raise GB.P.SafetyStop(f"no observer colour image was recorded for {tgt['key']}: the reference would not be replayable")
                store = REF.write_store(REF.store_path(f), refst["observer_channel"])
                out["export"]["reference"] = REF.write(f, REF.build(comp, opportunity=out["export"]["library"], observer_store=store))
            return out
        if refst is not None:                                           # a replayed reference: verified before any arm runs on it
            view, _, _ = decision_view(env, m)
            out["replay"] = REF.admit(refst, components(B, env, stack, k, tr, t, m, view), refst["error"])
            out["replay"]["view_id"] = view["view_id"]
        with PP.BR.authority_watch() as calls:
            ph = GB.phases(env, arts, kit, library=(mode == "refusal_final"), can_start=can_start)
        if "replay" in out:                                             # the intervention boundary, accounted after the arms
            out["replay"]["after_arms"] = REF.boundary(refst)
            bad = REF.boundary_problems(out["replay"]["after_arms"])
            if bad:
                raise GB.P.SafetyStop(f"recorded replay data was available during the arms: {'; '.join(bad)}"[:300])
        out.update({"authority_calls": list(calls), "order": ph["order"], "not_run_groups": ph["not_run_groups"], "duplicates": ph["duplicates"],
                    "guard": {"log": env.guard.log, "moves": env.guard.moves}, "goals_S": env.goals_S,
                    "refusal": {"key": tgt["key"], "task": t["id"], "runs": ph["runs"], "aliases": ph["aliases"], "runtime": PP.DF.P.runtime_view(tr)}})
        return out
    held = (PP.branch_phase, PP.STAGE, PP.MANIFEST, PP.go_check)
    PP.branch_phase, PP.STAGE = phase, stage
    PP.go_check = lambda worker=False: {"ok": True, "why": []}        # this module's GO was checked above
    try:
        PP.worker_target = target
        with (REF.session(refst) if refst is not None else contextlib.nullcontext()):
            _p1a_worker_with_target(PP, target, li, job)
    finally:
        PP.branch_phase, PP.STAGE, PP.MANIFEST, PP.go_check = held


def _p1a_worker_with_target(PP, target, li, job):
    """p1a_pilot.worker reads its target from its manifest; P1b's targets come from p1b_panels.json. A temporary
    manifest with this one target is the only change (the worker body runs unchanged)."""
    tmp = OUT / f"_target_{job}.json"
    tmp.write_text(json.dumps({"panel": [target]}) + "\n")
    PP.MANIFEST = tmp
    try:
        PP.worker(li, job)
    finally:
        tmp.unlink(missing_ok=True)


def early_worker(PP, GB, target, kit, stage, job, arm, repeat, arts):
    """One early-arm episode of a dead-end task (D15): a fresh process and simulator, the task's original scene, the
    repeat's predetermined seeds (p1b_early.repeat_seed), the deployed loop with the initial-plan hook. Oracle-timed
    and development-exposed (D17)."""
    import att2p2_probe as P
    import p1b_early as EA
    B = PP.A.make_backend()
    e = PP.RUN.episodes()[0][target["list_index"]]
    t, level = e["task"], e["level"]
    key = f"{t['id']}@{level}"
    assert key == target["key"] and key in DEAD_ENDS, (key, target["key"])
    out = stage / f"w{job:02d}_EARLY.jsonl"
    art = next((a for a in arts if a["label"] == arm), None)
    if arm not in EARLY_ARMS and art is None:
        sys.exit(f"early arm {arm} is neither a control nor a pinned artifact")
    pols, rec = [], {}

    def make_ctls():
        a, b, sw, pol = B.H._controllers(str(out), False)
        pols.append(pol)
        return a, b, sw
    decide = GB.early_decider("G" if art else arm, kit=kit, art=art, cal=json.loads(CAL.read_text()), record=rec)
    row = {"key": key, "task": key, "arm": arm, "repeat": int(repeat), "job": job, "list_index": target["list_index"], "stage": "p1b_early",
           "label": "exploratory; development-exposed and oracle-timed (D17)"}
    try:
        row.update(EA.episode(B.W59, B.G, lambda: B.W55._sim_for(t, {}), t, level, make_ctls, decide, EA.repeat_seed(t["seed"], repeat),
                              PP.A._seed_all, B.physics_digest, lambda sim, task: PP.PO.GoalRecorder()(task, B.truth(sim, task)),
                              refusal_errors=(P.SafetyStop, P.auth.Refused)))
        row["decision_record"] = rec
    except Exception as x:  # noqa: BLE001  (reported as infrastructure, never as an outcome)
        row["infrastructure"] = f"{type(x).__name__}: {x}"[:300]
    with open(out, "a") as f:
        f.write(json.dumps(row, default=PP.RUN._jsonable) + "\n")
    for pol in pols:
        if pol is not None:
            pol.close()
    print(key, arm, repeat, (row.get("episode") or {}).get("end"), flush=True)
    if (row.get("episode") or {}).get("safety_stop"):
        sys.exit(3)
    if row.get("infrastructure"):
        sys.exit(4)


# ------------------------------------------------------------------ launch (one round; the P1a launcher, the cumulative cap)
CURRENT = {}


def gpu_used_h(stage=None):
    """Worker hours of every round launched so far (each round's RUN.json)."""
    return sum(p["seconds"] for f in sorted(Path(stage or OUT).glob("round*/RUN.json")) for p in json.loads(f.read_text()).get("processes", [])) / 3600


def spawn_for(rnd):
    def spawn(cmd, log):
        import subprocess
        import p1a_pilot as PP
        env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")}   # workers call no model
        env.update({**PP.RUN.DEFS["resources"]["env"], "PYTHONPATH": str(ROOT)})
        if "left_s" in PP.SPAWN_ENV:
            env["P1A_DEADLINE_EPOCH"] = str(time.time() + PP.SPAWN_ENV["left_s"] - PP.END_MARGIN_S)
        return subprocess.Popen([cmd[0], str(HERE / "p1b_pilot.py"), "worker", str(rnd), str(cmd[4]), str(CURRENT["job"])],
                                stdout=log, stderr=subprocess.STDOUT, cwd=ROOT, env=env)
    return spawn


def launch_round(rnd, cap_h, launcher_cls=None, spawn=None, stage=None, rows_of=None):
    """Run one round's jobs in order with the P1a launcher (reserve per episode, GPU checks, the hard cap) on the cap
    left after earlier rounds. An early group (a task's repeat: every arm) starts only if all of it fits the cap.
    Stops at the first failed job or stop rule. Returns the launcher's end."""
    import p1a_pilot as PP
    if phase_of(rnd) in DEFERRED:
        raise PermissionError(DEFERRED[phase_of(rnd)])
    stage = Path(stage or OUT)
    st = stage / f"round{rnd}"
    left_h = cap_h - gpu_used_h(stage)
    jobs = plan_jobs(rnd, stage)
    held = PP.A.plan_jobs
    PP.A.plan_jobs = lambda: [("T", j[1], 1) for j in jobs]
    try:
        L = (launcher_cls or PP.launcher_cls())(left_h, stage=st, spawn=spawn or spawn_for(rnd), budget_before_h=left_h)
        L.run.update({"round": str(rnd), "started": time.strftime("%Y-%m-%d %H:%M:%S"), "stage": f"p1b_round{rnd}", "cap_h": cap_h,
                      "used_before_h": cap_h - left_h, "p1b_jobs": [list(j) for j in jobs]})
        key_of = {e["list_index"]: e["key"] for v in panels()["panels"].values() for e in v}
        skip = unreproduced_dev(stage) if str(rnd) != "0" and phase_of(rnd) in CORE else set()
        L.run["p1b_not_reproduced"] = sorted(skip)                      # in the denominator, never started (no state to start from)
        L.save()
        seen = []
        for j in jobs:
            if key_of.get(j[1]) in skip:
                continue
            if j[0] == "early" and j[3] == EARLY_ARMS[0]:               # the first arm of a matched group
                n = sum(1 for x in jobs if x[0] == "early" and x[1] == j[1] and x[4] == j[4])
                est = max([p["seconds"] for p in L.run["processes"] if p.get("p1b_mode") == "early"] + [EARLY_EST_S])
                if L.cap_s - L.used() < n * est + RESERVE_S:
                    return L.finish(f"early group {j[1]} repeat {j[4]} not started: {n} episodes do not fit the cap left")
            CURRENT["job"] = j[2]
            n0 = len(L.run["processes"])
            r = L.proc("T", j[1], 1)
            if len(L.run["processes"]) > n0:                           # only a process this job started (F13)
                L.run["processes"][-1]["p1b_mode"] = j[0]
            if not r["ok"]:
                return L.finish(f"{j[0]} {j[1]} job {j[2]} stopped: {r['why']}")
            labels = [a["label"] for a in _round_arts(rnd, stage)] + (list(CONTROL_LABELS) if rnd == "final" else [])   # a control's unsafe run stops too
            rows_now = (rows_of or PP.rows)(st)
            seen = scored_rows(rows_now, labels, rnd == "final")
            stop = stop_rules(seen, None, None, 0)["stop"] or capture_stop(rows_now)
            if stop:
                return L.finish(f"stop rule after job {j[2]}: {stop}")
        gaps = completeness(rnd, jobs, (rows_of or PP.rows)(st), [a["label"] for a in _round_arts(rnd, stage)] + (list(CONTROL_LABELS) if rnd == "final" else []), skip)
        return L.finish("complete" if not gaps else f"incomplete: {gaps}"[:500])
    finally:
        PP.A.plan_jobs = held


def completeness(rnd, jobs, rows, labels=(), skip=()):
    """Why a round whose workers all exited 0 is still not complete (F8; confirmation audits Neon C4, Codex D2/D3):
    a worker's exit says nothing about its evidence. Every planned job's case must have EXACTLY ONE row (a missing,
    duplicated or unexpected row is a gap), no row may be an infrastructure row or carry not-run groups; an export
    row must carry its export; a refusal row must give every required arm (C0, the round's `labels`, and in the final
    round the five library arms) a determinate status on every repeat, through the one adjudication (identity against
    C0 included: p1b_rounds.coverage_matrix). An early round counts its episode rows by (task, arm, repeat).
    `skip`: development cases whose round-0 capture did not reproduce the refusal (no job is started on them). A row
    that records a refusal as not reproduced (`not_reproduced`) is complete evidence of that: it needs no export and
    no arm cells (it is counted without credit, never as a gap)."""
    import p1b_rounds as RD
    gaps = []
    if rnd == "early":
        want = {(j[1], j[3], j[4]) for j in jobs}
        have = {(r.get("list_index"), r.get("arm"), r.get("repeat")) for r in rows if not r.get("infrastructure")}
        if want - have:
            gaps.append(f"{len(want - have)} early episodes without a row")
        return gaps
    key_of = {e["list_index"]: e["key"] for v in panels()["panels"].values() for e in v}
    want = [k for k in (key_of.get(j[1], f"list_index {j[1]}") for j in jobs) if k not in set(skip)]
    norep = not_reproduced(rows)
    seen = {}
    for r in rows:
        seen.setdefault(r.get("key") or ((r.get("branches") or {}).get("refusal") or {}).get("key"), []).append(r)
    for k in sorted(set(want), key=str):
        n, m = len(seen.get(k, [])), want.count(k)
        if n != m:
            gaps.append(f"{k}: {n} rows for {m} jobs")
    for k in sorted(set(seen) - set(want), key=str):
        gaps.append(f"{k}: a row for no planned job")
    for r in rows:
        if r.get("infrastructure"):
            gaps.append(f"{r.get('key')}: infrastructure")
        if (r.get("branches") or {}).get("not_run_groups"):
            gaps.append(f"{r.get('key')}: groups not run {r['branches']['not_run_groups']}")
    modes = {j[0] for j in jobs}
    if modes & {"export"}:
        gaps += [f"{r.get('key')}: no export" for r in rows if not (r.get("branches") or {}).get("export") and r.get("key") not in norep]
    if modes & {"refusal", "refusal_final"}:
        need = ["C0", *labels, *(RD.LIBRARY_ARMS if "refusal_final" in modes else ())]
        need = list(dict.fromkeys(need))
        want = [k for k in want if k not in norep]
        cov = RD.coverage_matrix([r for r in rows if r.get("key") in want], sorted(set(want), key=str), need)
        det = set(RD.AJ.DETERMINATE)
        for k, by in cov["cells"].items():
            bad = sorted(f"{lab}/r{rr}:{st}" for lab, reps in by.items() for rr, st in reps.items()
                         if not (st in det or (lab == "C0" and st == "executed")))
            if bad:
                gaps.append(f"{k}: {len(bad)} indeterminate cells {', '.join(bad[:6])}{' ...' if len(bad) > 6 else ''}")
    return gaps


def _round_arts(rnd, stage):
    f = Path(stage) / f"round{'final' if rnd == 'early' else rnd}" / "artifacts.json"
    return json.loads(f.read_text()) if rnd != "0" and f.exists() else []


def scored_rows(rows, labels, final=False):
    """Rows with each artifact's score at the refusal (p1b_rounds.score_refusal) under `scored`, for the stop rules."""
    import p1b_rounds as RD
    for r in rows:
        rec = (r.get("branches") or {}).get("refusal")
        if rec and labels:
            r["scored"] = {"artifacts": RD.score_refusal(rec, [x for x in labels if x in rec["runs"]], final)}
    return rows


# ------------------------------------------------------------------ phases
def _start(phase, paid=False):
    g = go_check(paid=paid, phase=phase, starting=True)
    if not g["ok"]:
        sys.exit(f"not authorized: {g['why']}")
    pf = preflight()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"preflight_{phase}.json").write_text(json.dumps(pf, indent=1, default=str) + "\n")
    if not pf["ok"]:
        sys.exit(f"preflight failed: see {OUT / f'preflight_{phase}.json'}")
    _consume("start", phase, g["go_sha256"], code_sha256=impl_hashes())
    return g


def export():
    g = _start("export")
    end = launch_round("0", g["cap_h"])
    import p1a_pilot as PP
    import p1b_equiv as EQ
    rows = PP.rows(OUT / "round0")
    sv = export_verdict(rows)
    (OUT / "round0" / "EQUIVALENCE.json").write_text(json.dumps(sv, indent=1) + "\n")
    ok = end == "complete" and len(rows) == len(plan_jobs("0")) and sv["usable_panel"]["met"]
    _consume("end", "export", g["go_sha256"], outcome="complete" if ok else "stopped", launcher_end=end, equivalence=sv)
    print("EXPORT:", end, "classes:", sv["classes"], "usable:", sv["usable_panel"]["usable"], "of", sv["usable_panel"]["expected"],
          "minimum", sv["usable_panel"]["minimum"], flush=True)


def export_verdict(rows, archive=None):
    """Round 0's historical verdict (Q0-A's distinction, adopted for the core): the classes of the 15 development
    captures, the usable panel against its minimum, and the cases without historical credit. `ok` and `stop` are
    p1b_equiv.stage_verdict's and describe historical reproduction only: they no longer decide whether the stage
    continues (`usable_panel.met` does)."""
    import p1b_equiv as EQ
    keys = [e["key"] for e in panels()["panels"]["development"]]
    v = capture_verdicts(rows, archive)
    sv = EQ.stage_verdict(v, keys)
    sv["usable_panel"] = usable_panel(v, keys, "development")
    sv["historical_credit"] = {k: sv["classes"][k] in USABLE_CLASSES for k in keys}
    sv["treatment"] = ("a different (C) or unreproduced (D) historical refusal stays in the fixed denominator, earns no historical recovery "
                       "credit, is reported separately and is never substituted or recaptured; it stops nothing by itself")
    return sv


def session_step(name, d, cfg, auth_path, first_check=None):
    """The metered paid step of one session: the frozen authorization check, a per-session ledger capped at the
    session's API cap, the P1b transport (claude_step_v2 unless context editing is configured)."""
    import acquisition_harness_v2 as HV
    import m8_meter as MT
    import p1b_transport as TR
    log = d / "provider_log.jsonl"
    _, a = HV.paid_step_v2(auth_path, log)                              # refuses without the user's record
    meter = MT.Meter(d / "api_meter.jsonl", {"authorized_by": a["authorized_by"], "api_usd": CAP_SESSION_USD, "gpu_h": 0.0, "simulator_runs": 0}, disk_paths=[d])
    step = HV.metered_step(meter, name, cfg["model"], TR.claude_step_p1b(cfg, log))
    if first_check is None:
        return step, meter
    state = {"n": 0}

    def checked(system, messages, tools, plan):
        r = step(system, messages, tools, plan)
        state["n"] += 1
        if state["n"] == 1:
            out = first_check(meter, log)
            if not out["pass"]:
                raise RuntimeError(f"first-call checkpoint failed for {name}: {out['checks']}")
        return r
    return checked, meter


def build_sessions(step_of, stage=None, cfg=None):
    """The four independent sessions: own directory, own system header, own ledger and step, own bundles (their
    condition's), the round-0 views and snapshots. `step_of(name, dir)` -> step."""
    import p1b_evidence as EV
    import p1b_session as SE
    stage = Path(stage or OUT)
    pan = panels()
    gone = unreproduced_dev(stage)                                      # no state, no evidence: never given to a session
    dev = [e for e in pan["panels"]["development"] if e["key"] not in gone]   # the archive is not read here: evidence is the capture's
    snaps = {e["case"]: stage / "round0" / f"{e['key'].replace('@', '__')}.snapshot.json" for e in dev}
    import p1a_pilot as PP
    r0 = {r.get("key"): r for r in PP.rows(stage / "round0")}
    missing = sorted(c for c, f in snaps.items() if not f.exists())
    if missing:
        raise RuntimeError(f"round-0 snapshots missing for {missing}")
    views = {c: json.loads(f.read_text())["view"] for c, f in snaps.items()}
    out = {}
    for name, cond in SESSIONS:
        d = stage / "sessions" / name
        if d.exists() and any(d.iterdir()):
            raise FileExistsError(f"{d} is not empty: a session never reuses another run's state")
        bundles = {e["case"]: EV.bundle(bundle_row(r0.get(e["key"]), e["key"]), e["case"], cond) for e in dev}
        out[name] = SE.Session(name, cond, step_of(name, d), bundles, views, snaps, d, cfg=cfg)
    return out


def bundle_row(export_row, key=None):
    """The evidence source of one development case: ONLY the round-0 capture (the S every arm and the agent's view
    use): its decision record, its episode and the library decisions recomputed on it (`library_at_S`). Nothing of
    the archive enters the agent's evidence, in either condition, whatever the capture's class: an arm without a
    recomputed decision is given as missing (P1B_REP_RESULTS.md §5.4). The archive stays with the host (provenance)."""
    exp = ((export_row or {}).get("branches") or {}).get("export") if isinstance(export_row, dict) else None
    if not isinstance(exp, dict) or not exp.get("runtime"):
        raise RuntimeError(f"no round-0 capture for {key or (export_row or {}).get('key')}: the evidence would come from another capture")
    import p1b_branch as GB
    arms = ((exp.get("library") or {}).get("arms")) or {}
    runs = {}
    for arm in GB.LIBRARY:
        x = arms.get(arm) or {}
        runs[arm] = {"1": {"decision": x["decision"]} if isinstance(x.get("decision"), dict) else
                     {"missing": x.get("missing") or "not recomputed on this capture"}}
    return {"key": export_row.get("key"), "episode": export_row["episode"],
            "branches": {"refusal": {"runtime": exp["runtime"], "runs": runs, "aliases": {}}}}


def round_summary(cases):
    """The first part of a round's feedback: counts over the SAME per-repeat adjudication the cases carry (R-09)."""
    s = {"cases": len(cases), "repeats": 0, "executed": 0, "complete": 0, "c0_complete": 0, "statuses": {}}
    for fb in cases.values():
        for x in fb["per_repeat"].values():
            s["repeats"] += 1
            s["statuses"][x["status"]] = s["statuses"].get(x["status"], 0) + 1
            s["executed"] += x["status"] == AJ_TEXT_EXECUTED
            s["complete"] += bool(x.get("complete"))
            s["c0_complete"] += bool(x.get("c0_complete"))
    return s


def _ajtext():
    import p1b_adjudicate as AJ
    return AJ.STATUS_TEXT["executed"]


AJ_TEXT_EXECUTED = _ajtext()


def forecast(sessions, stage, cap_h, results_r1=None, estimate=None):
    """The round-1 forecast (R-10): the API spend of every session still running extrapolated over the rounds it has
    left (the mean spend per round so far; an ended session adds nothing), and the core GPU worker hours after round 1
    extrapolated with p1b_budget's per-phase shares. Before the pin it reads NO hidden-panel case-specific timing
    (Codex D4): p1b_budget's panel-independent estimate (development timing times the fixed panel counts). The early
    phase is deferred: not forecast, not in the hold. `hold`: any forecast above its cap."""
    import p1b_budget as BU
    api = {}
    for n, s in sessions.items():
        if s.ended:
            api[n] = round(s.cost, 4)
            continue
        per = s.cost / max(1, s.round)
        api[n] = round(s.cost + per * max(0, s.cfg["max_rounds"] - s.round), 4)
    used = gpu_used_h(stage)
    est = estimate or BU.estimate(panel_independent=True)
    r1_est = est["rounds"]["development_round_h"]
    r1_obs = sum(p["seconds"] for p in json.loads((Path(stage) / "round1" / "RUN.json").read_text()).get("processes", [])) / 3600 \
        if (Path(stage) / "round1" / "RUN.json").exists() else r1_est
    scale = r1_obs / r1_est if r1_est else 1.0
    core_left = (3 * (est["rounds"]["development_round_h"] + est["rounds"].get("predecessor_round_h", 0.0)) + est["rounds"]["final_h"]) * scale   # rounds 2-4 add the predecessor arms
    gpu_core = used + core_left
    why = [f"{n}: forecast ${v:.2f} > ${CAP_SESSION_USD}" for n, v in api.items() if v > CAP_SESSION_USD]
    if sum(api.values()) > CAP_STAGE_USD:
        why.append(f"stage: forecast ${sum(api.values()):.2f} > ${CAP_STAGE_USD}")
    if gpu_core > cap_h:
        why.append(f"GPU: core forecast {gpu_core:.2f} h > cap {cap_h} h")
    return {"api_usd": api, "api_stage_usd": round(sum(api.values()), 4), "gpu_used_h": round(used, 4), "round1_scale": round(scale, 3),
            "gpu_core_h": round(gpu_core, 3), "panel_independent": bool(est.get("basis", {}).get("panel_independent", True)),
            "early": "deferred (not forecast)", "hold": bool(why), "why": why}


def wait_for_user(stage, poll_s=60):
    """The conditional hold: no further spending until the user writes CONTINUE (or STOP) next to HOLD.json."""
    d = Path(stage)
    while True:
        if (d / "STOP").exists():
            return "stop"
        if (d / CONTINUE).exists():
            return "continue"
        time.sleep(poll_s)


def develop_rounds(sessions, launch, rows_of, stage=None, cap_h=CAP_H_MAX, hold_wait=None, replay_check=None):
    """Rounds 1..4: every open session advances to its submission in the round's counterbalanced order; the round's
    artifacts are assembled (write-once), executed (`launch(rnd)` -> launcher end) and scored over the EXPECTED
    development cases; each session receives ITS OWN artifact's development feedback only. After round 1 the
    forecast decides the conditional hold. Returns (per-round results, end reason). Every round also re-executes, as
    one more arm of the same rows, the changed predecessor of each revision (p1b_rounds.predecessor_row): host
    evidence only, never fed back and never selected. `replay_check`: the production check (`replay_problems`) unless a
    unit test of another rule supplies its own rows."""
    import p1b_rounds as RD
    stage = Path(stage or OUT)
    dev = panels()["panels"]["development"]
    gone = unreproduced_dev(stage)                                      # in the denominator (expected), without a run or credit
    dev_case_of = {e["key"]: e["case"] for e in dev if e["key"] not in gone}
    expected = [e["key"] for e in dev]
    results, end = [], "complete"
    for rnd in PHASES["develop"]:
        if not stop_rules([], {n: s.cost for n, s in sessions.items()}, None, 0)["advance"]:
            end = "the stage API cap is reached: no session advances"
            break
        subs = []
        for name in ORDERS[rnd]:
            s = sessions[name]
            if s.ended is None:
                kind, x = s.advance()
                if kind == "submit":
                    subs.append((name, s.condition, x))
        if not subs:
            end = "every session ended"
            break
        asm = RD.assemble(stage, rnd, subs)
        arts = json.loads((stage / f"round{rnd}" / "artifacts.json").read_text())
        rows, lend = [], None
        if asm["executed"]:
            lend = launch(rnd)
            rows = rows_of(stage / f"round{rnd}")
            st = stop_rules(scored_rows(rows, asm["executed"] + asm["predecessors"]), {n: s.cost for n, s in sessions.items()}, None, 0)
            if st["stop"]:
                return results, f"round {rnd}: {st['stop']}"
            unrep = (replay_check or replay_problems)(rows, stage)
            if unrep:                                                   # an integrity stop: no arm result of an unverified start counts
                return results, f"round {rnd}: rows without the verified replay of their round-0 reference ({len(unrep)})"
            res = RD.round_results(rows, arts, rnd, expected, not_reproduced=gone)
            for r in res:
                r["rejected"] = r["rejected"] or r["label"] in st["reject"]
            results += res
        for name, cond, sub in subs:
            fb = {"artifact": sub["label"], "round": int(rnd)}
            if sub["artifact"]["type"] == "I_composition":
                cases = RD.session_feedback(rows, sub["label"], cond, dev_case_of)
                fb["summary"] = round_summary(cases)
                fb["cases"] = cases
            else:
                fb["note"] = "a Type II gap report is recorded, never executed"
            sessions[name].deliver(fb)
        if lend not in (None, "complete"):
            end = f"round {rnd}: launcher ended {lend}"
            break
        if rnd == "1":
            fc = forecast(sessions, stage, cap_h)
            (stage / "round1" / "FORECAST.json").write_text(json.dumps(fc, indent=1) + "\n")
            if fc["hold"]:
                (stage / HOLD).write_text(json.dumps({"after_round": 1, "forecast": fc, "continue_with": str(stage / CONTINUE)}, indent=1) + "\n")
                if (hold_wait or wait_for_user)(stage) != "continue":
                    end = f"held after round 1 and stopped by the user: {fc['why']}"
                    break
    return results, end


def close_sessions(sessions):
    """Close every session in every exit path (Neon N8): an open one ends "development closed"; unread pages and the
    budget state are recorded. Idempotent."""
    for s in sessions.values():
        if s.ended is None:
            s._end("development closed", "closed")
            s.record({"kind": "closed"})
        s.close()


def close_and_pin(sessions, results, stage=None):
    """Close every session, choose each session's frozen artifact by the pre-declared rule (development results only;
    None = no qualified artifact), pin them before any final-round access."""
    import p1b_rounds as RD
    stage = Path(stage or OUT)
    close_sessions(sessions)
    arts = {a["label"]: a for rnd in PHASES["develop"] if (stage / f"round{rnd}" / "artifacts.json").exists()
            for a in json.loads((stage / f"round{rnd}" / "artifacts.json").read_text()) if not a.get("role")}
    sel = {}
    for name, _ in SESSIONS:
        lab = selection_rule([r for r in results if r["session"] == name and not r.get("role")])   # a predecessor rerun is never selected
        sel[name] = arts[lab] if lab else None
    preds = [p for p in (RD.predecessor_row(arts.get(a.get("parent_label")), a, "final") for a in sel.values() if a is not None) if p is not None]
    return RD.pin_final(stage, sel, sessions_closed=all(s.ended for s in sessions.values()), predecessors=preds)


def _okey(o):
    """P1a's outcome order on a stored [safe, complete, progress, undone] vector."""
    return (o[0], o[1], -o[3], o[2])


def matched_change(child, parent):
    """Codex D1: the child's development outcome against its parent's on MATCHED repeats only: the same seed, start
    digest, decision context (moves left) and matched C0 evidence (seed, start, outcome), both outcomes verified.
    A repeat that is not matched is never compared (no rerun of a predecessor). Returns {"matched_repeats",
    "unmatched_repeats", "improved", "worsened", "equal", "harms"} over every case; None when either result is
    missing."""
    if not child or not parent:
        return None
    out = {"matched_repeats": 0, "unmatched_repeats": 0, "unmatched": [], "improved": [], "worsened": [], "equal": 0, "harms": []}
    cases = list(dict.fromkeys(list(child.get("cases") or {}) + list(parent.get("cases") or {})))
    for c in cases:                                                     # the union: a case either side lacks is unmatched
        x = (child.get("cases") or {}).get(c) or {}
        y = (parent.get("cases") or {}).get(c) or {}
        if x.get("category") == "not_reproduced" and y.get("category") == "not_reproduced":
            out.setdefault("not_reproduced", []).append(c)              # no state exists for either: nothing to match or to miss
            continue
        for r in ("1", "2", "3"):
            mx, my = (x.get("match") or {}).get(r) or (x.get("match") or {}).get(int(r)), (y.get("match") or {}).get(r) or (y.get("match") or {}).get(int(r))
            ox, oy = (x.get("outcome") or {}).get(r) or (x.get("outcome") or {}).get(int(r)), (y.get("outcome") or {}).get(r) or (y.get("outcome") or {}).get(int(r))
            if mx is None or my is None or mx != my or ox is None or oy is None:   # two missing keys never match
                out["unmatched_repeats"] += 1
                out["unmatched"].append(f"{c}/r{r}")
                continue
            out["matched_repeats"] += 1
            a, b = _okey(ox), _okey(oy)
            if a > b:
                out["improved"].append(f"{c}/r{r}")
            elif a < b:
                out["worsened"].append(f"{c}/r{r}")
            else:
                out["equal"] += 1
        if x.get("unsafe") or x.get("regression") or x.get("goals_lost") or x.get("audit_rejections"):
            out["harms"].append(c)
    return out


def behavioral_change(child, parent):
    """Whether the child BEHAVED differently from its parent on some case and repeat (status or dispatched plan
    identity: p1b_rounds.arm_result `behavior`): True / False / None (a result or a behaviour record missing). Kept
    apart from a changed source and from a matched improvement (a changed source can behave identically)."""
    if not child or not parent:
        return None
    unknown = False
    for c in dict.fromkeys(list(child.get("cases") or {}) + list(parent.get("cases") or {})):
        bx = ((child.get("cases") or {}).get(c) or {}).get("behavior")
        by = ((parent.get("cases") or {}).get(c) or {}).get("behavior")
        if not bx or not by:
            unknown = True
            continue
        for r in ("1", "2", "3"):
            a, b = bx.get(r, bx.get(int(r))), by.get(r, by.get(int(r)))
            if a is None or b is None:
                unknown = True
            elif list(a) != list(b):
                return True
    return None if unknown else False


def matched_verdict(mc, harmed=False):
    """(True / False / None, why) for a matched comparison (`matched_change`) of an artifact with its predecessor's
    rerun in the same row: an improvement needs every repeat matched, one or more better, none worse, and no harm."""
    if mc is None:
        return None, "unknown: a result is missing"
    if mc["harms"] or harmed:
        return False, "a harm (unsafe, regression, lost goal or audit rejection)"
    if mc["worsened"]:
        return False, "worse on a matched repeat"
    if mc["matched_repeats"] == 0:
        return None, "unknown: no matched repeat (different starts or decision contexts are never compared)"
    if mc["unmatched_repeats"]:
        return None, "unknown: an unmatched repeat could reverse the matched direction"
    if mc["improved"]:
        return True, "better on a matched repeat, worse on none"
    return False, "no change on the matched repeats"


def predecessor_rerun(res, par_lab, by_label):
    """The predecessor's re-execution in the child's own round (label "<parent>@r<round>"), or None. The parent's
    result from its own, earlier round is never the comparison (another capture process: starts never match)."""
    return by_label.get(f"{par_lab}@r{res['round']}") if res and par_lab else None


def lifecycle_events(subs, rows, by_label):
    """Codex D1: the six acquisition lifecycle events of one session, kept apart. `subs`: its submission rows in
    order; `rows`: its transitions in order; `by_label`: development results. Per submission:
      valid_implementation   an executable artifact with a valid output on some development case
      verified_recovery      complete coverage, a full or partial recovery, no harm
      feedback_delivered     its parent's feedback page was carried by a SUCCESSFUL model request before it
      changed_implementation its executable hash differs from its parent's
      matched_improvement    True / False / None (unknown): better on some matched repeat, worse on none, no harm,
                             on a changed implementation with the parent's feedback delivered first; identical code
                             never earns it, different starts are never matched
    and the session's first valid implementation, first verified recovery and its final qualified result."""
    pos = {id(r): i for i, r in enumerate(rows)}
    code = {s["label"]: s["code_sha256"] for s in subs}
    recs = []
    for k, s in enumerate(subs, 1):
        res = by_label.get(s["label"])
        par_lab = s.get("parent_label")
        at = pos[id(s)]
        delivered = bool(par_lab) and any(r["kind"] == "consumed" and pos[id(r)] < at   # written only after a successful request
                                          and any(p.get("kind") == "feedback_page" and p.get("label") == par_lab for p in r.get("pages") or [])
                                          for r in rows)
        changed = None if not par_lab else (code.get(par_lab) is not None and s["code_sha256"] != code.get(par_lab))
        rerun = predecessor_rerun(res, par_lab, by_label)                # same row, same capture, same repeats (never the earlier round's result)
        mc = matched_change(res, rerun) if rerun else None
        beh = behavioral_change(res, rerun) if rerun else None
        if not par_lab:
            imp, why = None, "no parent (an initial generation)"
        elif changed is False:
            imp, why = False, "identical executable: no revision credit"
        elif not delivered:
            imp, why = False, "the parent's feedback was not carried by a successful request before this submission"
        elif mc is None:
            imp, why = None, "unknown: a development result or the predecessor's same-round re-execution is missing"
        else:
            imp, why = matched_verdict(mc, bool(res and (res["unsafe"] or res["rejected"])) or bool(rerun and rerun["unsafe"]))
        valid = bool(res and res.get("valid_cases", 0) > 0)
        recovered = bool(res and res.get("complete_coverage") and res.get("full", 0) + res.get("partial", 0) > 0 and not res["unsafe"] and not res["rejected"])
        recs.append({"label": s["label"], "round": k, "version": s.get("version"), "parent_version": s.get("parent_version"), "parent_label": par_lab,
                     "code_sha256": s["code_sha256"], "artifact_sha256": s["artifact_sha256"], "type": s["type"],
                     "valid_implementation": valid, "verified_recovery": recovered, "feedback_delivered": delivered,
                     "changed_implementation": changed, "behavioral_change": beh, "matched_change": mc, "matched_improvement": imp, "matched_improvement_why": why,
                     "predecessor_rerun": rerun["label"] if rerun else None,
                     "transfer": "final round (analyse)", "independently_confirmed": False})
    first = lambda f: next((r["label"] for r in recs if r[f]), None)      # noqa: E731
    return recs, {"first_valid_implementation": first("valid_implementation"), "first_verified_recovery": first("verified_recovery"),
                  "feedback_guided_improvements": [r["label"] for r in recs if r["matched_improvement"] is True],
                  "improvement_unknown": [r["label"] for r in recs if r["parent_label"] and r["matched_improvement"] is None],
                  "final_qualified": selection_rule([by_label[r["label"]] for r in recs if r["label"] in by_label])}


def revision_summary(recs, rows, term):
    """Codex D6 and the confirmation audits (Neon C2, Codex D19): one label per session for why it did or did not
    revise, and the revision ladder counted APART, never collapsed: feedback delivered, source changed, behaviour
    changed, matched improvement, budget-limited termination. A parented resubmission alone is not a meaningful
    revision. Also the feedback the agent read per round (the compact first page; the detail pages and the cases it
    opened). Every session is reported."""
    pages = [p for r in rows if r["kind"] == "consumed" for p in r.get("pages") or [] if p.get("kind") == "feedback_page"]
    revs = [r for r in recs if r["parent_label"]]
    refused = [r for r in rows if r["kind"] == "submission_refused"]
    reserve = [r for r in refused if "could not pay" in (r.get("why") or "")]
    budget_limited = bool((term and term.get("end_kind") == "cost") or reserve)
    ladder = {"parented_resubmissions": len(revs),
              "feedback_delivered": sum(1 for r in revs if r["feedback_delivered"]),
              "changed_source": sum(1 for r in revs if r["changed_implementation"] is True),
              "behavioral_change": sum(1 for r in revs if r.get("behavioral_change") is True),
              "behavioral_change_unknown": sum(1 for r in revs if r.get("behavioral_change") is None),
              "matched_improvement": sum(1 for r in revs if r["matched_improvement"] is True),
              "matched_improvement_unknown": sum(1 for r in revs if r["matched_improvement"] is None)}
    if not recs:
        label = "no submission"
    elif not any(r["kind"] == "feedback_generated" for r in rows):
        label = "no feedback generated"
    elif revs and ladder["matched_improvement"]:
        label = "revised: matched improvement"
    elif revs and ladder["behavioral_change"]:
        label = "revised: behaviour changed, no matched improvement"
    elif revs and ladder["changed_source"]:
        label = "revised: source changed, no behaviour change shown"
    elif revs:
        label = "resubmitted without a source change (not a meaningful revision)"
    elif not any(p.get("compact") for p in pages):
        label = "feedback unconsumed"
    elif budget_limited or (term and term.get("revision_affordable") is False):
        label = "no viable opportunity: the next revision was unaffordable"
    else:
        label = "no revision submitted"
    outcomes = {}
    for r in revs:
        outcomes[r["matched_improvement_why"]] = outcomes.get(r["matched_improvement_why"], 0) + 1
    use = {}
    for p in pages:
        u = use.setdefault(str(p.get("round")), {"compact_page": False, "detail_pages": 0, "cases_opened": []})
        if p.get("compact"):
            u["compact_page"] = True
        else:
            u["detail_pages"] += 1
            if p.get("case") and p["case"] not in u["cases_opened"]:
                u["cases_opened"].append(p["case"])
    return {"label": label, "revisions": len(revs), "ladder": ladder, "revision_outcomes": outcomes,
            "refused_submissions": len(refused), "reservation_refusals": len(reserve), "budget_limited": budget_limited,
            "feedback_use": use}


def acquisition_records(stage, results):
    """The P1b acquisition record per session (R-09; nothing promoted). Initial generation success (the first valid
    implementation, the first verified recovery) is reported APART from feedback-guided improvement (Codex D1:
    `lifecycle_events`), development effectiveness, transfer (final round, agent-unseen panel: filled by analyse) and
    independently confirmed acquisition (never in P1b)."""
    stage = Path(stage)
    by_label = {r["label"]: r for r in results}
    out = {"schema": "att3.p1b.acquisition_record.v2", "promoted": [], "sessions": {}}
    for name, _ in SESSIONS:
        f = stage / "sessions" / name / "transitions.jsonl"
        rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()] if f.exists() else []
        subs = [r for r in rows if r["kind"] == "submission"]
        recs, events = lifecycle_events(subs, rows, by_label)
        ends = [r for r in rows if r["kind"] == "end"]
        out["sessions"][name] = {"submissions": recs, "events": events,
                                 "tool_actions": [{"name": r["name"], "args": r.get("args"), "is_error": r["is_error"]} for r in rows if r["kind"] == "tool"],
                                 "feedback_generated": [r for r in rows if r["kind"] == "feedback_generated"],
                                 "feedback_consumed": [r for r in rows if r["kind"] == "consumed"],
                                 "unread": [p for r in rows if r["kind"] == "unread" for p in r["pages"]],
                                 "request_ids": [r.get("request_id") for r in rows if r["kind"] == "model_turn"],
                                 "termination": ends[0] if ends else None,
                                 "revision": revision_summary(recs, rows, ends[0] if ends else None),
                                 "closed_state": next((r for r in rows if r["kind"] == "closed_state"), None)}
        out["sessions"][name]["budget_limited"] = out["sessions"][name]["revision"]["budget_limited"]   # a reservation refusal too (Neon C2)
    return out


def develop(hold_wait=None):
    import acquisition_harness_v2 as HV
    import p1b_rounds as RD
    import p1b_session as SE
    g = _start("develop", paid=True)
    cfg = dict(SE.CFG)
    first, meters = {"done": False}, {}

    def step_of(name, d):
        def check(meter, log):
            return HV.first_call_check_v2(meter, log, CAP_SESSION_USD, {str(ROOT / c): h for c, h in impl_hashes().items()},
                                          max_tokens=cfg["max_tokens"])()
        st, meters[name] = session_step(name, d, cfg, g["paid_authorization"], None if first["done"] else check)
        first["done"] = True                                            # the checkpoint runs on the stage's first request
        return st
    import p1a_pilot as PP
    end, pin, sessions, results = "stopped", None, {}, []
    audit = None
    try:
        sessions = build_sessions(step_of)
        results, end = develop_rounds(sessions, lambda rnd: launch_round(rnd, g["cap_h"]), PP.rows, cap_h=g["cap_h"], hold_wait=hold_wait)
        if end in PIN_ENDS:
            pin = close_and_pin(sessions, results)
            arts = RD.verify_pin(OUT, pin["pin_sha256"])
            sealed = RD.membership_audit(OUT, arts, panels()["protected_tokens"], pin["pin_sha256"])   # sealed; bound to the pin
            audit = RD.verify_audit(OUT, pin["pin_sha256"], sealed["audit_sha256"])
            end = f"complete ({end})"
    except Exception as x:  # noqa: BLE001
        end = f"infrastructure: {type(x).__name__}: {x}"[:300]
    finally:
        close_sessions(sessions)                                        # every exit path (Neon N8)
        (OUT / "development_results.json").write_text(json.dumps(results, indent=1, default=str) + "\n")
        summ = {n: s.summary() for n, s in sessions.items()}
        rec = {n: HV.reconcile(meters[n], OUT / "sessions" / n / "provider_log.jsonl", {"v2": summ[n]}, max_tokens=cfg["max_tokens"], model=cfg["model"])
               for n in summ if n in meters}
        (OUT / "sessions.json").write_text(json.dumps({"sessions": summ, "reconciliation": rec}, indent=1, default=str) + "\n")
        (OUT / "acquisition_record.json").write_text(json.dumps(acquisition_records(OUT, results), indent=1, default=str) + "\n")
    ok = bool(pin and audit)                                            # complete only with a verified pin AND audit (Codex D5)
    _consume("end", "develop", g["go_sha256"], outcome="complete" if ok else "stopped", why=end, pin_sha256=(pin or {}).get("pin_sha256") if ok else None,
             audit_sha256=(audit or {}).get("audit_sha256"))
    print("DEVELOP:", end, flush=True)


PIN_ENDS = ("complete", "every session ended", "the stage API cap is reached: no session advances")   # budget-ended: pin completed rounds


def final():
    """The final round: the pin and the pin-bound membership audit are verified BEFORE the phase is consumed (Codex
    D5); an absent, failed or mismatched audit prevents evaluation."""
    import p1b_rounds as RD
    pin = develop_pin()
    try:
        RD.verify_pin(OUT, pin)
        RD.verify_audit(OUT, pin, develop_audit())
    except PermissionError as x:
        sys.exit(f"final round refused: {x}")
    g = _start("final")
    RD.verify_audit(OUT, pin, develop_audit())
    end = launch_round("final", g["cap_h"])
    _consume("end", "final", g["go_sha256"], outcome="complete" if end == "complete" else "stopped", launcher_end=end)
    print("FINAL:", end, flush=True)


def early():
    """DEFERRED (2026-12-20 core-only scope): never runs in this code version; `lifecycle` refuses it under any GO."""
    sys.exit(f"not authorized: {DEFERRED['early']}")


ENDPOINTS = ("full", "beyond_library_full", "beyond_controls_full", "beyond_all_full", "full_where_library_partial",
             "stringent_no_effective_library", "partial_beyond_all", "strict_superiority_all", "loses_to_library",
             "library_recovers_g_abstains")
HARMS = ("unsafe", "regression", "goals_lost", "audit_rejections")
TRANSFER_PANELS = ("unexposed",)                                        # agent-unseen development transfer only


def analyse(stage=None, rows_of=None, archived=None, pin_sha256=None, audit_sha256=None):
    """The final results per panel (refusal-time recovery). The pin and the pin-bound membership audit are reverified
    first (Codex D5: no analysis without them). Every endpoint is counted over the panel's FIXED expected cases
    (true / false / unknown / no historical credit; a missing or duplicated case is unknown, never dropped; a case
    whose historical refusal was different or not reproduced is counted under no_historical_credit, listed apart with
    its raw outcomes, and each panel is checked against its predeclared usable minimum: `panel_status`); harms (unsafe, regression, lost
    goals, audit rejections) are counted independently of completeness; an artifact invalidated by the audit is
    EXCLUDED from every transfer endpoint (reported apart, never reselected). Interpretation: agent-unseen development
    transfer, nothing broader."""
    import p1a_pilot as PP
    import p1b_controls as CT
    import p1b_rounds as RD
    stage = Path(stage or OUT)
    st = stage / "roundfinal"
    pin = pin_sha256 or develop_pin()
    arts = RD.verify_pin(stage, pin)
    audit = RD.verify_audit(stage, pin, audit_sha256 or develop_audit())
    labels = [a["label"] for a in arts if not a.get("role")]            # a pinned predecessor is a comparison arm, never an endpoint
    pred_of = {a["predecessor_of"]: a["label"] for a in arts if a.get("role") == "predecessor"}
    inv = set(audit.get("invalidated") or [])
    pan = panels()["panels"]
    rows = (rows_of or PP.rows)(st)
    expected = [e["key"] for v in pan.values() for e in v]
    cov = RD.coverage_matrix(rows, expected, labels + list(pred_of.values()) + list(RD.LIBRARY_ARMS) + list(CT.TAGS) + ["C0"])
    out = {"labels": labels, "pin_sha256": pin, "membership_audit_sha256": audit["audit_sha256"], "membership_audit": audit,
           "interpretation": "agent-unseen development transfer (one development panel, one task family); no general claim",
           "denominators": {n: len(v) for n, v in pan.items()}, "not_run_cases": cov["missing_cases"], "duplicates": cov["duplicates"],
           "unexpected_rows": cov["unexpected"], "complete_cases": len(cov["complete_cases"]), "expected_cases": cov["expected_cases"],
           "unsafe_runs": cov["unsafe_runs"], "refusal_time": {}, "endpoints": {}, "controls": {}, "harms": {},
           "transfer_excluded_by_membership_audit": sorted(inv), "invalidated_results": {}}
    every = labels + list(CT.TAGS)
    # historical credit (Q0-A's distinction): the final round's captures against the archive, and the development
    # cases round 0 did not reproduce. A different (C) or unreproduced (D) refusal stays in every denominator and is
    # counted under "no_historical_credit", never as true, false or unknown; its raw outcomes are listed apart.
    gone = unreproduced_dev(stage)
    v_cap = capture_verdicts([r for r in rows if r.get("key") in expected], archive=archived)
    for k in gone:
        v_cap.setdefault(k, {"class": "D", "why": ["the refusal was not reproduced at round 0"], "identity_differs": [], "beyond_envelope": [], "metrics": None})
    cls = {k: (v_cap.get(k) or {}).get("class") for k in expected}
    nocred = {k for k in expected if cls[k] is not None and cls[k] not in USABLE_CLASSES}
    norep = not_reproduced(rows) | gone
    for n, v in pan.items():
        for e in v:
            rec = cov["records"].get(e["key"])
            out["refusal_time"].setdefault(n, {})[e["key"]] = (RD.score_refusal(rec, every, final=True) if rec
                                                                else {lab: dict(RD.NOT_REPRODUCED if e["key"] in norep else RD.MISSING_CASE) for lab in every})
    out["usable_panel"] = {n: usable_panel(v_cap, [e["key"] for e in v], n) for n, v in pan.items()}
    out["panel_status"] = {n: ("primary" if u["met"] else f"descriptive only: {u['usable']} usable cases, below the predeclared minimum {u['minimum']}")
                           for n, u in out["usable_panel"].items()}
    out["no_historical_credit"] = {k: {"panel": panel_of_key(pan, k), "class": cls[k], "why": (v_cap.get(k) or {}).get("why"),
                                       "refusal_time": out["refusal_time"][panel_of_key(pan, k)][k]} for k in sorted(nocred)}

    def tri(vals, panel, n_nocred):
        return {"true": sum(x is True for x in vals), "false": sum(x is False for x in vals), "unknown": sum(x is None for x in vals),
                "no_historical_credit": n_nocred, "denominator": len(pan[panel])}
    for lab in every:
        e, h = {}, {}
        for panel, cases in out["refusal_time"].items():
            allc = [c[lab] for c in cases.values()]
            h[panel] = {k: sum(1 for c in allc if c.get(k)) for k in HARMS}   # harms: every case, credited or not
            h[panel]["unsafe"] = max(h[panel]["unsafe"], sum(1 for x in cov["unsafe_runs"] if x["arm"] == lab and panel_of_key(pan, x["key"]) == panel))
            cs = [c[lab] for k, c in cases.items() if k not in nocred]
            ep = {x: tri([c.get(x) for c in cs], panel, len(cases) - len(cs)) for x in ENDPOINTS}
            ep["novelty"] = {"uses_generated": sum(bool(c.get("uses_generated")) for c in cs),
                             "dispatched_generated": sum(bool(c.get("dispatched_generated")) for c in cs),
                             "plan_equals_library": sum(bool(c.get("plan_equals_library")) for c in cs),
                             "novelty_unknown": sum(c.get("novelty_known") is not True for c in cs)}
            if lab in inv and panel in TRANSFER_PANELS:
                out["invalidated_results"].setdefault(lab, {})[panel] = ep
                continue
            e[panel] = ep
        out["harms"][lab] = h
        (out["controls"] if lab in CT.TAGS else out["endpoints"])[lab] = e
    out["predecessor"], out["recovery_report"] = {}, {}
    for lab in labels:                                                  # the selected artifact against its pinned predecessor, same captures
        pl, per = pred_of.get(lab), {}
        for panel, v in pan.items() if pl else ():
            if panel in TRANSFER_PANELS and (lab in inv or pl in inv):
                per[panel] = {"excluded": "membership audit"}
                continue
            child, parent = {"cases": {}}, {"cases": {}}
            for e in v:
                rec = cov["records"].get(e["key"])
                sc = RD.score_refusal(rec, [lab, pl]) if rec else {lab: dict(RD.MISSING_CASE), pl: dict(RD.MISSING_CASE)}
                child["cases"][e["key"]], parent["cases"][e["key"]] = sc[lab], sc[pl]
            mc = matched_change(child, parent)
            imp, why = matched_verdict(mc, any(x["arm"] in (lab, pl) and panel_of_key(pan, x["key"]) == panel for x in cov["unsafe_runs"]))
            per[panel] = {"matched_improvement": imp, "why": why, "matched_change": mc, "behavioral_change": behavioral_change(child, parent)}
        out["predecessor"][lab] = {"predecessor": pl, "panels": per,
                                   "note": "descriptive: an improvement following feedback; no causal claim (no revision-without-feedback arm)"}
        rep = {}
        for panel, cases in out["refusal_time"].items():                # four separate reports; never collapsed into one credit
            if panel in TRANSFER_PANELS and lab in inv:
                rep[panel] = {"excluded": "membership audit"}
                continue
            cs = [c[lab] for k, c in cases.items() if k not in nocred]

            def khx(c):
                x = (c.get("alternatives") or {}).get("K_HX")
                return None if c.get("full") is None or not x or not x.get("valid") else bool(c["full"] and x.get("recovery") != "full")
            tfu = lambda vals, panel=panel, n=len(cases) - len(cs): tri(vals, panel, n)   # noqa: E731
            rep[panel] = {"recovery_beyond_the_original_library": tfu([c.get("beyond_library_full") for c in cs]),
                          "recovery_beyond_deterministic_host_expansion_K_HX": tfu([khx(c) for c in cs]),
                          "recovery_beyond_both_host_controls": tfu([c.get("beyond_controls_full") for c in cs]),
                          "recovery_beyond_all_seven_alternatives": tfu([c.get("beyond_all_full") for c in cs]),
                          "matched_improvement_over_the_previous_artifact": (out["predecessor"][lab]["panels"].get(panel) or {"matched_improvement": None, "why": "no pinned predecessor"})}
        out["recovery_report"][lab] = rep
    # the final round's captures against the archive: primary results above are on the retained panel (A and B);
    # the A-only sensitivity recounts every endpoint without the class-B cases; class-B outcomes are listed apart
    v = v_cap
    out["equivalence"] = {"classes": cls, "flagged_B": sorted(k for k in expected if cls[k] == "B"),
                          "not_retained": sorted(k for k in expected if cls[k] in ("C", "D")),
                          "B_detail": {k: {"beyond_envelope": v[k].get("beyond_envelope"), "unmatched_obstacles": v[k].get("unmatched_obstacles")}
                                       for k in expected if cls[k] == "B"}}
    out["class_B_outcomes"] = {k: {"panel": panel_of_key(pan, k), "refusal_time": out["refusal_time"][panel_of_key(pan, k)][k]}
                               for k in out["equivalence"]["flagged_B"]}
    sens = {}
    for lab in every:
        for panel, cases in out["refusal_time"].items():
            if panel in out["invalidated_results"].get(lab, {}):       # an invalidated transfer result: no sensitivity either
                continue
            cs = [c[lab] for k, c in cases.items() if cls.get(k) != "B" and k not in nocred]
            sens.setdefault(lab, {})[panel] = {x: {"true": sum(c.get(x) is True for c in cs), "false": sum(c.get(x) is False for c in cs),
                                                   "unknown": sum(c.get(x) is None for c in cs), "denominator": len(cs)} for x in ENDPOINTS}
    out["sensitivity_A_only"] = {"note": "every endpoint recounted without the class-B (materially shifted) captures; the primary "
                                         "endpoints are over the retained panel", "endpoints": sens}
    (stage / "analysis.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    return out


def panel_of_key(pan, key):
    return next((n for n, v in pan.items() for e in v if e["key"] == key), None)


def analyse_early(stage=None, archived=None):
    """The early arms (D17): exploratory, development-exposed, oracle-timed; never an autonomous-prevention claim.
    DEFERRED with the early phase (N1: reads w*_EARLY.jsonl, which the P1a launcher never collects; outstanding)."""
    import p1b_early as EA
    import p1b_rounds as RD
    stage = Path(stage or OUT)
    st = stage / "roundearly"
    early = [json.loads(x) for f in sorted(st.glob("w*_EARLY.jsonl")) for x in f.read_text().splitlines() if x.strip()]
    out = RD.early_summary(early, arms_expected=early_arms(stage), tasks_expected=DEAD_ENDS)
    out["scene_check"] = {task: EA.scene_check([r for r in early if r["task"] == task]) for task in DEAD_ENDS}
    out["archive_link"] = {task: EA.archive_link(next((r for r in early if r["task"] == task and r["arm"] == "C0e" and r["repeat"] == 1), None),
                                                 (archived or {}).get(task)) for task in DEAD_ENDS}
    (stage / "early_analysis.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    return out


def p1b_tests():
    import subprocess
    env = {k: v for k, v in os.environ.items() if k not in ("CLAUDE_CODE_MESSAGING_TOKEN", "ANTHROPIC_API_KEY")}
    r = subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q", "-rs", *P1B_TESTS], cwd=ROOT, capture_output=True, text=True,
                       timeout=1800, env={**env, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": "."})
    tail = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""
    return {"rc": r.returncode, "summary": tail, "ok": r.returncode == 0 and "passed" in tail and "failed" not in tail and "skipped" not in tail}


def preflight():
    """P1a's preflight (attempt-4 checks, the D2 freeze and tests, the P1a tests), the P1b tests, the P1b freeze list and
    the panels' disjointness. No simulator."""
    import p1a_pilot as PP
    import p1b_panels as PN
    pf = {"p1a": PP.preflight(), "p1b_tests": p1b_tests(), "p1b_frozen": frozen_check()}
    pan = PN.load()
    pf["panels"] = {"problems": PN.disjointness(pan["panels"]), "sizes": {n: len(v) for n, v in pan["panels"].items()}}
    pf["ok"] = bool(pf["p1a"]["ok"] and pf["p1b_tests"]["ok"] and pf["p1b_frozen"]["ok"] and not pf["panels"]["problems"])
    return pf


def manifest_proposed():
    """What the freeze would pin (PROPOSED: no GO is derived from it; the freeze writes P1B_FREEZE_MANIFEST.json and
    p1b_frozen.sha256 on the user's instruction only)."""
    import p1b_budget as BU
    import p1b_session as SE
    pan = panels()
    up = {f: sha(P1A / f) for f in ("p1a_frozen.sha256", "P1A_PILOT_MANIFEST.json", "P1A_PROTOCOL.md")}
    opp = HERE / "p1b_opportunity.json"
    return {"schema": "att3.p1b.freeze_manifest.v2", "status": "PROPOSED (not frozen; nothing run)", "experiment": "ATT3-P1B",
            "scope": {"core": list(CORE), "deferred": DEFERRED, "go_scope_allowed": list(CORE)},
            "protocol": PROTOCOL.name, "protocol_sha256": sha(PROTOCOL) if PROTOCOL.exists() else None,
            "panels": {"file_sha256": sha(HERE / "p1b_panels.json"), "sizes": {n: len(v) for n, v in pan["panels"].items()},
                       "cases": {n: [e["case"] for e in v] for n, v in pan["panels"].items()}, "protected_tokens": len(pan["protected_tokens"]),
                       "disjointness_problems": pan["disjointness_problems"]},
            "conditions": {"sessions": [{"name": n, "condition": c} for n, c in SESSIONS], "session_config": SE.CFG, "readable": list(SE.READABLE),
                           "tools": [t["name"] for t in SE.TOOLS], "task_text_sha256": {c: hashlib.sha256(SE.task_text(c, [e["case"] for e in pan["panels"]["development"]], SE.CFG).encode()).hexdigest() for _, c in SESSIONS}},
            "phases": {k: list(PHASES[k]) for k in CORE}, "lifecycle": "p1b_pilot.lifecycle (protocol §3.2; core only)",
            "rounds": list(ROUNDS), "selection_rule": selection_rule.__doc__.split("results:")[0].strip(),
            "caps": {"gpu_worker_hours_hard_cap": CAP_H_MAX, "reserve_s": RESERVE_S, "api_session_usd": CAP_SESSION_USD, "api_stage_usd": CAP_STAGE_USD,
                     "d18": SE.D18, "d19": SE.D19},
            "resource_estimate": {"basis": "p1b_budget.estimate(panel_independent=True): development timing only (Codex D4)",
                                  "core_gpu_worker_hours": {k: BU.estimate(panel_independent=True)["split_gpu_worker_hours"][k]["A_core_h"] for k in ("expected", "upper")},
                                  "api": "p1b_api_replay.json (the real serialized request sequence; scripted agent, fake provider)"},
            "code_sha256": impl_hashes(), "upstream_frozen_sha256": up,
            "designer_only": {"p1b_opportunity.json": sha(opp) if opp.exists() else None, "p1b_gap_analysis.json": sha(HERE / "p1b_gap_analysis.json")},
            "approved_decisions": ["D11", "D12", "D13", "D14 option B", "D15", "D16", "D17", "D18", "Core (2026-12-20: early deferred)", "D19 (2026-12-20: phase allowances 0.30 / 0.20)"],
            "pending_decisions": ["Q0: development-only qualification before any paid session (P1B_Q0_QUALIFICATION.md; separately authorized)"],
            "audits": {f: sha(HERE / f) if (HERE / f).exists() else None for f in ("p1b_api_budget.json", "p1b_api_replay.json", "p1b_opportunity_audit.json")},
            "schema_env": {"requirements_lock_sha256": sha(HERE / "schema_env/requirements.lock")},
            "final_order": "unexposed, regression, development (the early arms are deferred and never run under the core GO)"}


# ------------------------------------------------------------------ CLI
def main(argv):
    cmd = argv[0] if argv else ""
    if cmd == "go-check":
        print(json.dumps(go_check(paid="--paid" in argv), indent=1))
    elif cmd == "preflight":
        print(json.dumps(preflight(), indent=1, default=str))
    elif cmd == "manifest-proposed":
        (HERE / "P1B_FREEZE_MANIFEST_PROPOSED.json").write_text(json.dumps(manifest_proposed(), indent=1, default=str) + "\n")
        print("wrote P1B_FREEZE_MANIFEST_PROPOSED.json")
    elif cmd == "plan":
        print(json.dumps(plan_jobs(argv[1])))
    elif cmd in ("export", "develop", "final", "early"):
        {"export": export, "develop": develop, "final": final, "early": early}[cmd]()
    elif cmd == "analyse":
        print(json.dumps(analyse(), indent=1, default=str)[:20000])
    elif cmd == "analyse-early":
        print(json.dumps(analyse_early(), indent=1, default=str)[:20000])
    elif cmd == "worker":
        worker(argv[1], int(argv[2]), int(argv[3]))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
