"""ATT3-P1b IQ: short live integration qualification of the core components added after Q0 attempt 5
(attempt 2: P1B_IQ_PROTOCOL_ATT2.md; authorized by the user 2026-12-21 after correction A: development only, one
worker, hard cap 1.0 GPU-worker-hour, $0 paid API, its own GO record and output directory). CPU-implemented and
CPU-tested; it runs only under GO_p1b_iq_att2.json. Attempt 1 (P1B_IQ_PROTOCOL.md, GO_p1b_iq.json, out/att3p1b_iq)
did not pass and is preserved; its GO is refused here.

What it runs is the PRODUCTION core path, pointed at its own directory, a two-case development panel and scripted
sessions (the technique of p1b_q0.as_q0): `p1b_pilot.launch_round`, `worker`, `reference_of`, `replay_problems`,
`build_sessions`, `develop_rounds` (assemble, predecessor arms, feedback, forecast), `close_and_pin`,
`p1b_rounds.verify_pin`, `membership_audit`, `verify_audit`, `acquisition_records` and `analyse`, all unchanged. The
sessions are real `p1b_session.Session` objects whose model step is a fixed script (no request leaves the machine).

NOT covered (they need the core GO or a paid call): `p1b_pilot.go_check` / `_start` under the core GO, the paid
transport, the first-call checkpoint, the ledger reconciliation, and any regression or agent-unseen case.

Steps, in order, each at most once under the GO (its own consumption log):
  export    round 0: D01 and D06 captured once, each sealed as a reference
  develop   rounds 1 and 2 through `develop_rounds` with three scripted sessions, then the pin and the membership audit
  final     the final round: C0, the five library arms, K_HS, K_HX, the pinned artifacts and their pinned predecessors
  assess    no GPU: the checks and the negative controls on the recorded rows; IQ_RESULT.json

Scripted sessions (host-authored artifacts with p1b_q0's recognition gate; never agent artifacts, nothing promoted):
  s1 (B)  round 1 IQ_PARENT = P1a's executed B1 plan of D01 as a generated queue (Q0's positive control);
          round 2 IQ_CHILD  = the D01 witness (Q0's W_D01): an explicitly CHANGED predecessor/child pair
  s3 (C)  round 1 IQ_COPY   = K_HX's own dispatched plan on D01 (Q0 attempt 5, repeat 1) resubmitted as a queue: a copy
          of an existing solution; round 2 the same plan with a changed note (changed source, same behaviour)
  s2 (B)  round 1 IQ_SAME   = the D06 witness (Q0's W_D06); round 2 the identical bytes: an UNCHANGED resubmission

Not readable by any session (p1b_session.READABLE): this file reads designer-only data."""
import contextlib
import copy
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE.parent / "p1a", HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import p1b_pilot as PI  # noqa: E402
import p1b_q0 as Q  # noqa: E402

ROOT = PI.ROOT
EXPERIMENT = "ATT3-P1B-IQ"
ATTEMPT = 2                                                             # attempt 1 (GO_p1b_iq.json, out/att3p1b_iq) did not pass: preserved, never reused
GO = HERE / "GO_p1b_iq_att2.json"                                       # written only on the user's authorization
PROTOCOL = HERE / "P1B_IQ_PROTOCOL_ATT2.md"
OUT = ROOT / "out/att3p1b_iq_att2"                                      # apart from the core's, Q0's and attempt 1's directories
CONSUMED = OUT / "GO_CONSUMED.jsonl"
CONSUMED_IQ_GOS = ("5f3553d42fd78beb75d8f9d8f46180fd91c3f6985cad769fe4b0f4593dd3e907",)   # attempt 1's authorization record
CAP_H_MAX = 1.0                                                         # the user's hard cap for attempt 2 (expected about 0.3 h)
WORKERS = 1
RESERVE_S = 480                                                         # a job starts only with this much cap left (the largest expected job: the final D01 row)
STEPS = ("export", "develop", "final", "assess")
PREVIOUS = {"develop": "export", "final": "develop", "assess": "final"}
CASES = ("D01", "D06")                                                  # Q0's execution cases (p1b_q0.EXEC_CASES; pinned by test)
SESSIONS = (("s1", "B_ordinary_logs"), ("s2", "B_ordinary_logs"), ("s3", "C_structured_evidence"))
ORDERS = {"1": ("s1", "s3", "s2"), "2": ("s3", "s1", "s2"), "3": ("s2", "s1", "s3"), "4": ("s1", "s2", "s3")}
MIN_USABLE = {"development": 0, "regression": 0, "unexposed": 0}        # an infrastructure qualification: a historical mismatch is recorded, never a stop
ROUNDS = {"0": "export", "1": "develop", "2": "develop", "3": "develop", "4": "develop", "final": "final"}
COPY_SOURCE = HERE / "q0_evidence" / "run5_pass" / "roundq0x"           # K_HX's dispatched plan on D01 (Q0 attempt 5)
IQ_CODE = ["docs/scale001/m10/ddce/att3/p1b/p1b_iq.py", "tests/test_m10_att3_p1b_iq.py", "tests/test_m10_att3_p1b_observer.py",
           "tests/test_m10_att3_p1b_reference.py"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def impl_hashes():
    """The implementation an IQ GO binds: the P1b code and Q0's driver (the artifact sources), plus this file."""
    h = Q.impl_hashes()
    h.update({c: sha(ROOT / c) for c in IQ_CODE})
    return h


def full_panels():
    import p1b_panels as PN
    return PN.load()


def panels():
    """The IQ panel: the two development cases only. No regression and no agent-unseen case exists for the IQ; the
    protected tokens stay those of the whole experiment (an artifact naming any panel case is still invalidated)."""
    pan = copy.deepcopy(full_panels())
    dev = [e for e in pan["panels"]["development"] if e["case"] in CASES]
    pan["panels"] = {"development": dev, "regression": [], "unexposed": []}
    return pan


# ------------------------------------------------------------------ scripted artifacts (fixed; hashes bound by the GO)
def _copy_plan(rows_of=None):
    """K_HX's dispatched plan on D01 in Q0 attempt 5 (repeat 1), as a witness-style sequence."""
    import p1a_pilot as PP
    key = next(e["key"] for e in full_panels()["panels"]["development"] if e["case"] == "D01")
    row = next(r for r in (rows_of or PP.rows)(COPY_SOURCE) if r.get("key") == key)
    steps = _rep(row["branches"]["refusal"]["runs"]["K_HX"], 1)["decision"]["plan"]["steps"]
    return key, [(s["object"], "buffer" if s["buffer"] else "goal", *s["target"], None) for s in steps]


_PRODUCTION_PANELS = PI.panels                                          # Q0's artifact sources are defined on the whole development panel


def scripts(**kw):
    """{session: [code of round 1, code of round 2]}. Deterministic from committed files (the same inside `as_iq`)."""
    held, PI.panels = PI.panels, _PRODUCTION_PANELS
    try:
        wit = {a["label"]: a["code"] for a in Q.witness_rows(**{k: v for k, v in kw.items() if k in ("opp", "audit", "archived")})}
        pos = Q.positive_row(**{k: v for k, v in kw.items() if k in ("rows_of", "archived")})["code"]
        key, seq = _copy_plan(kw.get("copy_rows_of"))
        st = Q.archived_dev(key, kw.get("archived"))
    finally:
        PI.panels = held
    copy1 = Q.artifact_source("IQ_COPY", st, seq)
    copy2 = copy1.replace('"note": "IQ_COPY"', '"note": "IQ_COPY revised"')
    assert copy2 != copy1
    return {"s1": [pos, wit["W_D01"]], "s2": [wit["W_D06"], wit["W_D06"]], "s3": [copy1, copy2]}


def script_hashes(**kw):
    return {n: [_sha(c) for c in cs] for n, cs in scripts(**kw).items()}


def artifact_record(name):
    """The agent-supplied part of a capability artifact record (host-owned fields are filled by the session)."""
    return {"id": f"p1b.iq_{name}", "type": "I_composition",
            "preconditions": [{"field": "refused_move_checks.binding.phase", "op": "==", "value": "place", "evidence_level": "E0"}],
            "failure_signature": {"description": "scripted integration-qualification artifact (host-authored)",
                                  "predicates": [{"field": "binding.deficit", "op": "<", "value": 0.006, "evidence_level": "E0"}], "not_case_specific": True},
            "intervention": {"entry_point": "intervene", "output_kinds": ["target_set"], "sites": ["refusal"]},
            "dependencies": [], "expected_effects": ["scripted: exercises the production integration only"],
            "safety_requirements": {"deployed_checks_unchanged": True, "dispatch_revalidation_unchanged": True, "reads_privileged": False,
                                    "modifies_protected": False, "within_trained_envelope": True},
            "falsification_test": {"statement": "scripted", "procedure": "scripted", "refutes_if": "scripted", "result": "not_run"},
            "verification": {"static": "host gate", "contract_tests": "host gate", "cpu_replay": "none", "matched": []},
            "lifecycle": {"status": "generated", "history": []},
            "rollback": {"previous_active": None, "procedure": "ag007r_lifecycle.rollback (byte-exact, hash-checked)"}}


def _blk(name, inp, i):
    return types.SimpleNamespace(type="tool_use", id=i, name=name, input=inp)


def _resp(*blocks):
    u = types.SimpleNamespace(input_tokens=0, output_tokens=0, cache_read_input_tokens=0, cache_creation_input_tokens=0)   # no request was made: nothing is billed
    return types.SimpleNamespace(content=list(blocks), stop_reason="tool_use", usage=u, id=None)


def scripted_step(name, codes, case):
    """A session's model step as a fixed script: read one case's evidence, submit, read that case's feedback, submit
    the second artifact, finish. `calls` counts the steps (each stands for a model turn; none is a request)."""
    turns = iter([_resp(_blk("evidence", {"case": case}, "a")),
                  _resp(_blk("submit", {"artifact": artifact_record(name), "code": codes[0]}, "b")),
                  _resp(_blk("feedback", {"round": 1, "case": case}, "c")),
                  _resp(_blk("submit", {"artifact": artifact_record(name), "code": codes[1]}, "d")),
                  _resp(_blk("finish", {"summary": "scripted integration qualification"}, "e"))])

    def step(system, messages, tools, plan):
        return next(turns)
    return step


# ------------------------------------------------------------------ authorization (the GO is never written here)
def consumption(path=None):
    path = Path(path or CONSUMED)
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def lifecycle(step, go_sha, scope, rows, starting):
    """Why `step` may not start (`starting`) or may not be running under the GO `go_sha`. Pure; tested."""
    if step not in STEPS:
        return [f"unknown IQ step {step!r}"]
    if not isinstance(scope, (list, tuple)) or list(scope) != ["iq"]:
        return [f"the GO's scope must be exactly ['iq'], not {scope!r}"]
    mine, why = [r for r in rows if r.get("step") == step], []
    if any(r.get("event") == "end" for r in mine):
        why.append(f"IQ step {step!r} has ended: a step never runs twice")
    if starting:
        if mine:
            why.append(f"IQ step {step!r} was already started: consumed")
        prev = PREVIOUS.get(step)
        if prev and not any(r.get("step") == prev and r.get("event") == "end" and r.get("outcome") == "complete" for r in rows):
            why.append(f"IQ step {prev!r} has not ended complete")
    elif not any(r.get("event") == "start" and r.get("go_sha256") == go_sha for r in mine):
        why.append(f"IQ step {step!r} is not running under this GO")
    return why


def go_check(step=None, starting=False, hashes=None):
    """Why the IQ may not run. An IQ GO is neither a Q0 GO nor the core GO (each checks its own experiment)."""
    if not GO.exists():
        return {"ok": False, "why": [f"no {GO.name}: the integration qualification is not authorized"]}
    g, why = json.loads(GO.read_text()), []
    if sha(GO) in Q.CONSUMED_GOS or sha(GO) in CONSUMED_IQ_GOS:
        why.append("this GO was consumed by a Q0 attempt or an earlier IQ attempt: never reused")
    if g.get("experiment") != EXPERIMENT or g.get("attempt") != ATTEMPT:
        why.append(f"{GO.name} is not an {EXPERIMENT} attempt-{ATTEMPT} record")
    if not PROTOCOL.exists() or g.get("protocol_sha256") != sha(PROTOCOL):
        why.append("the IQ protocol differs from the authorized one")
    if g.get("sha256") != impl_hashes():
        why.append("code differs from the authorized hashes")
    if g.get("scripts_sha256") != (hashes if hashes is not None else script_hashes()):
        why.append("the scripted artifacts differ from the authorized ones")
    cap = g.get("hard_cap_gpu_worker_hours")
    if not isinstance(cap, (int, float)) or isinstance(cap, bool) or not 0 < cap <= CAP_H_MAX:
        why.append(f"no valid GPU cap (0 < cap <= {CAP_H_MAX})")
    if g.get("workers") != WORKERS:
        why.append(f"the IQ runs exactly {WORKERS} worker")
    if g.get("api_usd") != 0 or g.get("paid_authorization"):
        why.append("the IQ makes no paid call: api_usd must be 0 and no paid authorization may be named")
    if g.get("cases") != list(CASES) or tuple(CASES) != tuple(Q.EXEC_CASES):
        why.append(f"the cases must be {list(CASES)}")
    if step is not None:
        why += lifecycle(step, sha(GO), g.get("scope"), consumption(), starting)
    return {"ok": not why, "why": why, "cap_h": cap, "go_sha256": sha(GO)}


def go_template():
    return {"experiment": EXPERIMENT, "attempt": ATTEMPT, "scope": ["iq"], "hard_cap_gpu_worker_hours": CAP_H_MAX, "workers": WORKERS, "api_usd": 0,
            "cases": list(CASES), "protocol_sha256": sha(PROTOCOL) if PROTOCOL.exists() else None, "sha256": impl_hashes(), "scripts_sha256": script_hashes(),
            "note": "development cases D01 and D06 only; scripted sessions; no paid call; no agent-unseen case; apart from the core's 12 h cap; "
                    "references recorded by the corrected implementation (reference schema v2), none reused from attempt 1"}


def _consume(event, step, go_sha, **kw):
    CONSUMED.parent.mkdir(parents=True, exist_ok=True)
    with open(CONSUMED, "a") as f:
        f.write(json.dumps({"event": event, "step": step, "go_sha256": go_sha, "t": time.strftime("%Y-%m-%d %H:%M:%S"), **kw}, default=str) + "\n")


def recorded(key):
    """A value the develop step recorded at its end (the pin and audit hashes)."""
    return next((r.get(key) for r in consumption() if r.get("step") == "develop" and r.get("event") == "end"), None)


# ------------------------------------------------------------------ the production path, pointed at the IQ
def worker_gate(rnd):
    """An IQ worker's authorization before it reads a case: an IQ round, the IQ GO verifies and its step runs under
    it, the round is in progress; in the final round the pin and the pin-bound audit verify (the production rule,
    with the IQ's recorded hashes). Returns the pinned artifacts (final round) or []."""
    import p1b_rounds as RD
    if str(rnd) not in ROUNDS:
        sys.exit(f"not authorized: {rnd!r} is not an IQ round")
    g = go_check(step=ROUNDS[str(rnd)])
    if not g["ok"]:
        sys.exit(f"not authorized: {g['why']}")
    run_f = OUT / f"round{rnd}" / "RUN.json"
    if not run_f.exists():
        sys.exit("not authorized: no IQ round in progress (workers are started by the launcher)")
    if json.loads(run_f.read_text()).get("finished"):
        sys.exit(f"IQ round {rnd} has finished: no worker starts after its end")
    if str(rnd) != "final":
        return []
    try:
        arts = RD.verify_pin(OUT, recorded("pin_sha256"))
        RD.verify_audit(OUT, recorded("pin_sha256"), recorded("audit_sha256"))
    except PermissionError as x:
        sys.exit(f"not authorized: {x}")
    return arts


def _no_capture_stop(rows, archive=None):
    """As Q0-B: a historical mismatch is recorded and reported, never a stop of this infrastructure qualification."""
    return None


@contextlib.contextmanager
def as_iq():
    """p1b_pilot's production functions pointed at the IQ's directory, panel, sessions and gate (restored after).
    `reference_of`, `plan_jobs`, `artifacts_of`, `phase_of`, `replay_problems`, `stop_rules`, `completeness` and the
    worker body are the production ones, unchanged."""
    import p1a_pilot as PP
    new = {"OUT": OUT, "worker_gate": worker_gate, "panels": panels, "SESSIONS": SESSIONS, "ORDERS": ORDERS, "MIN_USABLE": MIN_USABLE,
           "capture_stop": _no_capture_stop}
    held, held_reserve = {k: getattr(PI, k) for k in new}, PP.RESERVE_S
    for k, v in new.items():
        setattr(PI, k, v)
    PP.RESERVE_S = RESERVE_S
    try:
        yield
    finally:
        for k, v in held.items():
            setattr(PI, k, v)
        PP.RESERVE_S = held_reserve


def spawn_for(rnd):
    """p1b_pilot.spawn_for with this file as the worker entry point (workers call no model)."""
    def spawn(cmd, log):
        import subprocess
        import p1a_pilot as PP
        env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")}
        env.update({**PP.RUN.DEFS["resources"]["env"], "PYTHONPATH": str(ROOT)})
        if "left_s" in PP.SPAWN_ENV:
            env["P1A_DEADLINE_EPOCH"] = str(time.time() + PP.SPAWN_ENV["left_s"] - PP.END_MARGIN_S)
        return subprocess.Popen([cmd[0], str(HERE / "p1b_iq.py"), "worker", str(rnd), str(cmd[4]), str(PI.CURRENT["job"])],
                                stdout=log, stderr=subprocess.STDOUT, cwd=ROOT, env=env)
    return spawn


def worker(rnd, li, job):
    with as_iq():
        PI.worker(rnd, li, job)


def launch(rnd, cap_h):
    return PI.launch_round(rnd, cap_h, spawn=spawn_for(rnd), stage=OUT)       # called inside as_iq


def preflight():
    """P1a's preflight (GPU, power, inhibitor, checkpoint) and the P1b and IQ tests."""
    import subprocess
    import p1a_pilot as PP
    pf = {"p1a": PP.preflight(), "p1b_tests": PI.p1b_tests()}
    env = {k: v for k, v in os.environ.items() if k not in ("CLAUDE_CODE_MESSAGING_TOKEN", "ANTHROPIC_API_KEY")}
    r = subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q", "-rs", "tests/test_m10_att3_p1b_iq.py", "tests/test_m10_att3_p1b_q0.py",
                        "tests/test_m10_att3_p1b_reference.py", "tests/test_m10_att3_p1b_observer.py"], cwd=ROOT, capture_output=True, text=True, timeout=1800,
                       env={**env, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": "."})
    tail = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""
    pf["iq_tests"] = {"rc": r.returncode, "summary": tail, "ok": r.returncode == 0 and "passed" in tail and "failed" not in tail and "skipped" not in tail}
    pf["ok"] = bool(pf["p1a"]["ok"] and pf["p1b_tests"]["ok"] and pf["iq_tests"]["ok"])
    return pf


def _stopped(step, why):
    """A step that did not complete: the result file says so (never a pass) and the process exits non-zero."""
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "IQ_RESULT.json").write_text(json.dumps({"schema": "att3.p1b.iq_result.v1", "experiment": EXPERIMENT, "attempt": ATTEMPT, "pass": False,
                                                    "stopped": {"step": step, "why": str(why)[:500]}}, indent=1) + "\n")
    sys.exit(f"IQ {step} stopped: {why}"[:400])


def _start(step, gpu):
    g = go_check(step=step, starting=True)
    if not g["ok"]:
        sys.exit(f"not authorized: {g['why']}")
    OUT.mkdir(parents=True, exist_ok=True)
    if gpu:
        pf = preflight()
        (OUT / f"preflight_{step}.json").write_text(json.dumps(pf, indent=1, default=str) + "\n")
        if not pf["ok"]:
            sys.exit(f"preflight failed: see {OUT / f'preflight_{step}.json'}")
    _consume("start", step, g["go_sha256"], code_sha256=impl_hashes())
    return g


# ------------------------------------------------------------------ the steps
def export():
    import p1a_pilot as PP
    g = _start("export", gpu=True)
    PI.CURRENT.clear()
    with as_iq():
        end = launch("0", g["cap_h"])
        rows = PP.rows(OUT / "round0")
        sv = PI.export_verdict(rows)
        (OUT / "round0" / "EQUIVALENCE.json").write_text(json.dumps(sv, indent=1) + "\n")
        ok = end == "complete" and len(rows) == len(CASES) and not PI.not_reproduced(rows)   # both refusals must exist to qualify anything on them
    _consume("end", "export", g["go_sha256"], outcome="complete" if ok else "stopped", launcher_end=end, classes=sv["classes"])
    print("IQ EXPORT:", end, sv["classes"], flush=True)
    if not ok:
        _stopped("export", end)


def develop(step_of=None):
    """Rounds 1 and 2 through the production `develop_rounds`, then the production pin and membership audit."""
    import p1a_pilot as PP
    import p1b_rounds as RD
    g = _start("develop", gpu=True)
    PI.CURRENT.clear()
    end, pin, audit, sessions, results, fc = "stopped", None, None, {}, [], None
    with as_iq():
        try:
            codes = scripts()
            case = CASES[0]
            sessions = PI.build_sessions(step_of or (lambda name, d: scripted_step(name, codes[name], case)), stage=OUT)

            def hold(stage):                                            # predeclared: the core-scale forecast exceeds the IQ's cap by construction
                return "continue"
            results, end = PI.develop_rounds(sessions, lambda rnd: launch(rnd, g["cap_h"]), PP.rows, stage=OUT, cap_h=g["cap_h"], hold_wait=hold)
            if end in PI.PIN_ENDS:
                pin = PI.close_and_pin(sessions, results, stage=OUT)
                arts = RD.verify_pin(OUT, pin["pin_sha256"])
                sealed = RD.membership_audit(OUT, arts, full_panels()["protected_tokens"], pin["pin_sha256"])
                audit = RD.verify_audit(OUT, pin["pin_sha256"], sealed["audit_sha256"])
                end = f"complete ({end})"
        except Exception as x:  # noqa: BLE001
            end = f"infrastructure: {type(x).__name__}: {x}"[:300]
        finally:
            PI.close_sessions(sessions)
            (OUT / "development_results.json").write_text(json.dumps(results, indent=1, default=str) + "\n")
            (OUT / "sessions.json").write_text(json.dumps({n: s.summary() for n, s in sessions.items()}, indent=1, default=str) + "\n")
            (OUT / "acquisition_record.json").write_text(json.dumps(PI.acquisition_records(OUT, results), indent=1, default=str) + "\n")
    ok = bool(pin and audit)
    _consume("end", "develop", g["go_sha256"], outcome="complete" if ok else "stopped", why=end, pin_sha256=(pin or {}).get("pin_sha256") if ok else None,
             audit_sha256=(audit or {}).get("audit_sha256"))
    print("IQ DEVELOP:", end, flush=True)
    if not ok:
        _stopped("develop", end)


def final():
    import p1b_rounds as RD
    try:
        RD.verify_pin(OUT, recorded("pin_sha256"))
        RD.verify_audit(OUT, recorded("pin_sha256"), recorded("audit_sha256"))
    except PermissionError as x:
        sys.exit(f"final round refused: {x}")
    g = _start("final", gpu=True)
    PI.CURRENT.clear()
    with as_iq():
        end = launch("final", g["cap_h"])
    _consume("end", "final", g["go_sha256"], outcome="complete" if end == "complete" else "stopped", launcher_end=end)
    print("IQ FINAL:", end, flush=True)
    if end != "complete":
        _stopped("final", end)


# ------------------------------------------------------------------ assessment (no GPU; recorded rows only)
def _rep(reps, r):
    """A repeat's run from a row's {repeat: run} (the repeat is an int after p1a_pilot.rows, a string in raw JSON)."""
    return reps.get(str(r), reps.get(int(r))) if isinstance(reps, dict) else None


def _runs(rows, key, arm):
    r = next((x for x in rows if x.get("key") == key), None)
    return (((r or {}).get("branches") or {}).get("refusal") or {}).get("runs", {}).get(arm) or {}


def _relabel(runs, arm):
    """A verbatim copy of an arm's runs under another label (the counterfactual 'an artifact that merely reproduces')."""
    out = copy.deepcopy(runs)
    for run in out.values():
        if isinstance(run, dict) and run.get("branch") is not None:
            run["branch"] = arm
    return out


def pin_controls(stage, pin_sha, scratch):
    """Negative controls on copies of the pin (never on the pin itself): each alteration must be refused by the
    production `p1b_rounds.verify_pin`. Returns {name: the refusal text, or None when it was accepted}."""
    import p1b_rounds as RD
    stage, scratch = Path(stage), Path(scratch)

    def fresh(name):
        d = scratch / name
        (d / "roundfinal").mkdir(parents=True)
        for f in ("FINAL_PIN.json", "artifacts.json"):
            shutil.copy(stage / "roundfinal" / f, d / "roundfinal" / f)
        for rd in sorted(stage.glob("round[1-4]")):
            if (rd / "artifacts.json").exists():
                (d / rd.name).mkdir()
                shutil.copy(rd / "artifacts.json", d / rd.name / "artifacts.json")
        return d

    def refusal(d, pin=pin_sha):
        try:
            RD.verify_pin(d, pin)
            return None
        except PermissionError as x:
            return str(x)[:200]
    out = {"intact_copy_accepted": refusal(fresh("intact")) is None}
    d = fresh("code")
    f = d / "roundfinal" / "artifacts.json"
    arts = json.loads(f.read_text())
    arts[0]["code"] += "\n# altered\n"
    f.write_text(json.dumps(arts, indent=1) + "\n")
    out["altered_artifact_code"] = refusal(d)
    d = fresh("pinfile")
    f = d / "roundfinal" / "FINAL_PIN.json"
    pin = json.loads(f.read_text())
    pin["artifacts"][0]["code_sha256"] = "0" * 64
    f.write_text(json.dumps(pin, indent=1) + "\n")
    out["altered_pin_file"] = refusal(d)
    out["wrong_pin_hash"] = refusal(fresh("hash"), "0" * 64)
    d = fresh("nopin")
    (d / "roundfinal" / "FINAL_PIN.json").unlink()
    out["missing_pin"] = refusal(d)
    pred = [a for a in arts if a.get("role") == "predecessor"]
    if pred:                                                            # the pinned predecessor's lineage, against the development archives
        d = fresh("lineage")
        for rd in d.glob("round[1-4]"):
            f = rd / "artifacts.json"
            xs = json.loads(f.read_text())
            for x in xs:
                if x.get("sha256") == pred[0]["sha256"] and not x.get("role"):
                    x["code"] += "\n# another executable\n"
                    x["sha256"] = _sha(x["code"])
            f.write_text(json.dumps(xs, indent=1) + "\n")
        out["predecessor_not_in_the_archived_lineage"] = refusal(d)
    return out


def assess(out=None, rows_of=None, pin_sha256=None, audit_sha256=None, write=True):
    """The integration checks and the negative controls, from the recorded rows through the production scoring.
    `pass` needs every check true; a check that could not be exercised is False and named in `not_exercised`."""
    import p1a_pilot as PP
    import p1b_adjudicate as AJ
    import p1b_evidence as EV
    import p1b_reference as REF
    import p1b_rounds as RD
    out = Path(out or OUT)
    rows_of = rows_of or PP.rows
    pin_sha, audit_sha = pin_sha256 or recorded("pin_sha256"), audit_sha256 or recorded("audit_sha256")
    ck, info, nx = {}, {}, []
    with as_iq():
        PI.OUT = out
        dev = PI.panels()["panels"]["development"]
        key_of, case_of = {e["case"]: e["key"] for e in dev}, {e["key"]: e["case"] for e in dev}
        keys = [e["key"] for e in dev]
        d01 = key_of["D01"]
        rounds = {r: rows_of(out / f"round{r}") for r in ("0", "1", "2", "final")}
        arts = {r: json.loads((out / f"round{r}" / "artifacts.json").read_text()) for r in ("1", "2", "final")}
        runs_f = [json.loads((out / f"round{r}" / "RUN.json").read_text()) for r in ("0", "1", "2", "final")]
        results = json.loads((out / "development_results.json").read_text())
        by_label = {r["label"]: r for r in results}
        # 1. round-zero reference creation
        exp = {r["key"]: (r["branches"].get("export") or {}) for r in rounds["0"]}
        refs = {}
        for k in keys:
            try:
                refs[k] = REF.load(PI.reference_path(out / "round0", k), expect=exp[k]["reference"])
            except Exception as x:  # noqa: BLE001
                refs[k] = f"{type(x).__name__}: {x}"[:200]
        ck["round0_references_created_and_sealed"] = sorted(exp) == sorted(keys) and all(isinstance(v, dict) and exp[k]["reference"].get("seal") for k, v in refs.items())
        # 2. fresh-process in-round replay (the production check, and one worker process per job)
        unrep = {r: PI.replay_problems(rounds[r], out) for r in ("1", "2", "final")}
        ck["every_later_row_is_a_verified_replay_of_its_round0_reference"] = all(not v for v in unrep.values()) and all(
            sorted(x["key"] for x in rounds[r]) == sorted(keys) and all((x["branches"].get("replay") or {}).get("components") == list(REF.EXACT) for x in rounds[r])
            for r in ("1", "2", "final"))
        ck["one_fresh_worker_process_per_job_and_every_round_complete"] = all(f.get("end") == "complete" and len(f.get("processes") or []) == len(keys) for f in runs_f)
        info["replay"] = {r: {case_of[x["key"]]: {k: (x["branches"].get("replay") or {}).get(k) for k in ("verified", "channel_released", "observer_released", "seal")}
                              for x in rounds[r]} for r in ("1", "2", "final")}
        # 2b. the two recorded channels (policy replies, observer colour images) and the intervention boundary
        chan, moved_in = {}, set()
        ok_consumed, ok_closed, ok_live = True, True, True
        for r in ("1", "2", "final"):
            for x in rounds[r]:
                rp, want = x["branches"].get("replay") or {}, exp[x["key"]].get("reference") or {}
                b0, b1 = rp.get("boundary") or {}, rp.get("after_arms") or {}
                ran = any(isinstance(run, dict) and run.get("moves") for reps in x["branches"]["refusal"]["runs"].values() for run in reps.values())   # a physical move after S
                c = {"policy_replayed": rp.get("policy_requests_replayed"), "policy_recorded": want.get("policy_requests"),
                     "observer_replayed": rp.get("observer_images_replayed"), "observer_recorded": want.get("observer_images"),
                     "native_images_differing": len((rp.get("observer_images") or {}).get("native_differing") or []),
                     "policy_images_differing": len((rp.get("images") or {}).get("differing_requests") or []),
                     "live_policy_calls_after": (b1.get("policy") or {}).get("live_after_boundary"), "live_observer_images_after": (b1.get("observer") or {}).get("live_after_boundary"),
                     "recorded_left_after": [(b1.get(n) or {}).get("recorded_left") for n in ("policy", "observer")], "an_arm_moved": ran}
                chan[f"{r}/{case_of[x['key']]}"] = c
                ok_consumed &= bool(c["observer_recorded"] and c["observer_replayed"] == c["observer_recorded"] and c["policy_replayed"] == c["policy_recorded"]
                                    and rp.get("components") == list(REF.EXACT) and len(rp.get("digests") or {}) == len(REF.EXACT))
                ok_closed &= bool(not REF.boundary_problems(b0) and not REF.boundary_problems(b1)
                                  and (b0.get("policy") or {}).get("live_after_boundary") == 0 and (b0.get("observer") or {}).get("live_after_boundary") == 0)
                if ran:
                    moved_in.add(r)
                    ok_live &= bool(c["live_policy_calls_after"] and c["live_observer_images_after"])
        info["channels"] = chan
        ck["every_recorded_policy_reply_and_observer_image_was_consumed_in_every_replay"] = ok_consumed
        ck["both_recorded_channels_were_closed_before_any_arm_and_nothing_recorded_was_left_after"] = ok_closed
        ck["execution_after_the_boundary_used_live_observer_images_and_live_policy_calls"] = ok_live and len(moved_in) == 3
        if len(moved_in) < 3:
            nx.append("no arm moved in some round: live execution after the boundary was not exercised in each")
        info["storage"] = {case_of[k]: {"reference_file_bytes": (exp[k].get("reference") or {}).get("file_bytes"), "observer_store": (exp[k].get("reference") or {}).get("observer_store"),
                                        "observer_images": (exp[k].get("reference") or {}).get("observer_images"), "policy_requests": (exp[k].get("reference") or {}).get("policy_requests")} for k in keys}
        # 3. exact matched starting states: every arm run against the C0 of its row and repeat
        bad, digests = [], {}
        for r in ("1", "2", "final"):
            for x in rounds[r]:
                rc = x["branches"]["refusal"]["runs"]
                for arm, reps in rc.items():
                    for rr, run in reps.items():
                        c0 = rc["C0"].get(rr)
                        if isinstance(run, dict) and isinstance(c0, dict) and AJ.identity_problems(run, c0, int(rr)):
                            bad.append(f"round {r} {case_of[x['key']]} {arm} r{rr}")
                digests[(r, x["key"])] = {rr: (_rep(rc["C0"], rr) or {}).get("start_digest") for rr in ("1", "2", "3")}
        ck["every_arm_started_from_the_exact_state_of_its_matched_c0"] = not bad
        info["identity_problems"] = bad
        info["start_digest_equal_across_rounds"] = {case_of[k]: len({json.dumps(digests[(r, k)], sort_keys=True) for r in ("1", "2", "final")}) == 1 for k in keys}
        # 4. same-row predecessor re-execution of the explicitly changed pair (s1: IQ_PARENT -> IQ_CHILD)
        child, par, rerun = "G_s1_r2", "G_s1_r1", "G_s1_r1@r2"
        a2 = {a["label"]: a for a in arts["2"]}
        a1 = {a["label"]: a for a in arts["1"]}
        same_row = all(all(isinstance(_rep(_runs(rounds["2"], k, lab), rr), dict) for rr in ("1", "2", "3")) for k in keys for lab in (child, rerun))
        ck["the_changed_predecessor_was_re_executed_in_the_child_rows"] = bool(
            rerun in a2 and a2[rerun].get("role") == "predecessor" and a2[rerun].get("predecessor_of") == child and same_row
            and a2[rerun]["sha256"] == a1[par]["sha256"] != a2[child]["sha256"])
        mc = PI.matched_change(by_label.get(child), PI.predecessor_rerun(by_label.get(child), par, by_label))
        verdict = PI.matched_verdict(mc, bool(by_label.get(child, {}).get("unsafe") or by_label.get(rerun, {}).get("unsafe")))
        ck["the_matched_comparison_is_determinate_on_every_repeat"] = bool(mc and mc["unmatched_repeats"] == 0 and mc["matched_repeats"] == 3 * len(keys)
                                                                           and verdict[0] in (True, False))
        info["changed_pair"] = {"matched_change": mc, "verdict": list(verdict),
                                "behavioral_change": PI.behavioral_change(by_label.get(child), PI.predecessor_rerun(by_label.get(child), par, by_label))}
        # 5. parent-child lineage (development rounds and the pin)
        ck["round2_predecessor_lineage_verifies"] = RD.predecessor_problems(arts["2"], RD.earlier_executables(out, 2)) == []
        pin = json.loads((out / "roundfinal" / "FINAL_PIN.json").read_text())
        pinned = RD.verify_pin(out, pin_sha)
        RD.verify_audit(out, pin_sha, audit_sha)
        sel = [a for a in pin["artifacts"] if not a["role"]]
        preds = [a for a in pin["artifacts"] if a["role"] == "predecessor"]
        info["pin"] = {"selected": [a["label"] for a in sel], "predecessors": [(a["label"], a["predecessor_of"]) for a in preds],
                       "sessions_without_artifact": pin["sessions_without_artifact"], "schema": pin["schema"]}
        ck["final_pin_and_audit_verify"] = pin["schema"] == "att3.p1b.final_pin.v2" and [a["label"] for a in pinned] == [a["label"] for a in pin["artifacts"]]
        ck["a_pinned_predecessor_ran_in_the_final_rows"] = bool(preds) and all(
            all(isinstance(_rep(_runs(rounds["final"], k, a["label"]), rr), dict) for rr in ("1", "2", "3")) for k in keys for a in preds)
        if not preds:
            nx.append("no selected artifact had a changed predecessor: the pinned-predecessor arm did not run in the final round")
        # 6. live generated-path attribution (the feedback the sessions received, and B/C fairness)
        att = {}
        for lab in (child, par, "G_s3_r1", "G_s2_r1"):
            rnd = "2" if lab.endswith("r2") else "1"
            per = {c: RD.session_feedback(rounds[rnd], lab, c, case_of) for c in EV.CONDITIONS}
            att[lab] = {case: {c: (per[c][case]["attr"], per[c][case]["out"]) for c in EV.CONDITIONS} for case in case_of.values()}
        info["attribution"] = att
        gen_child = generated = RD.generated_use([_rep(_runs(rounds["2"], d01, child), rr) or {} for rr in ("1", "2", "3")])
        info["generated_use_child_D01"] = generated
        ck["a_generated_dispatch_is_attributed_and_verified_in_the_executor_trace"] = bool(
            set(att[child]["D01"]["B_ordinary_logs"][0]) == {"G"} and gen_child["targets"]["verified"] == 3 and gen_child["targets"]["dispatched"] >= 1)
        ck["attribution_is_identical_for_b_and_c"] = all(len(set(v.values())) == 1 for x in att.values() for v in x.values())
        fb = out / "sessions" / "s1" / "feedback"
        pages = sorted(fb.glob("*")) if fb.exists() else []
        ck["the_compact_page_delivered_to_a_session_carries_the_attribution"] = any('"attr"' in p.read_text() for p in pages if p.is_file())
        # 7. comparative scoring against all seven alternatives (the production analysis on the final rows)
        an = PI.analyse(out, rows_of=rows_of, pin_sha256=pin_sha, audit_sha256=audit_sha)
        rt = an["refusal_time"]["development"]
        seven = list(RD.LIBRARY_ARMS) + list(RD.CONTROLS)
        labs = [a["label"] for a in sel]
        ck["every_selected_artifact_is_scored_against_all_seven_alternatives"] = bool(labs) and all(
            set(rt[k][lab].get("alternatives") or {}) == set(seven) and rt[k][lab].get("library_valid") and rt[k][lab].get("controls_valid") for k in keys for lab in labs)
        info["final_scores"] = {case_of[k]: {lab: {x: rt[k][lab].get(x) for x in ("recovery", "full", "beyond_library_full", "beyond_controls_full", "beyond_all_full")}
                                             for lab in labs + list(RD.CONTROLS)} for k in keys}
        info["alternatives"] = {case_of[k]: {b: (rt[k][labs[0]]["alternatives"][b] if labs else None) for b in seven} for k in keys}
        info["recovery_report"] = an["recovery_report"]
        info["predecessor_final"] = an["predecessor"]
        info["endpoints"] = {lab: an["endpoints"].get(lab) for lab in labs}
        info["harms"] = {lab: an["harms"].get(lab) for lab in labs + list(RD.CONTROLS)}
        # 7b. fixed denominators (every count is over the whole two-case panel) and the pinned predecessor's matched comparison in the final rows
        tris = [t for lab in labs for t in list(an["endpoints"][lab]["development"].values()) + list(an["recovery_report"][lab]["development"].values())
                if isinstance(t, dict) and "denominator" in t]
        ck["every_reported_count_is_over_the_fixed_denominator"] = bool(tris) and all(
            t["denominator"] == len(keys) == t["true"] + t["false"] + t["unknown"] + t["no_historical_credit"] for t in tris) and all(
            set(an["recovery_report"][lab]["development"]) == {"recovery_beyond_the_original_library", "recovery_beyond_deterministic_host_expansion_K_HX",
                                                               "recovery_beyond_both_host_controls", "recovery_beyond_all_seven_alternatives",
                                                               "matched_improvement_over_the_previous_artifact"} for lab in labs)
        pf = ((an["predecessor"].get(child) or {}).get("panels") or {}).get("development") or {}
        ck["the_pinned_predecessor_gives_a_determinate_matched_comparison_in_the_final_rows"] = bool(
            pf.get("matched_improvement") in (True, False) and (pf.get("matched_change") or {}).get("unmatched_repeats") == 0
            and (pf.get("matched_change") or {}).get("matched_repeats") == 3 * len(keys))
        info["parent_child_final"] = {"child": child, "predecessor": (an["predecessor"].get(child) or {}).get("predecessor"), **{k: pf.get(k) for k in ("matched_improvement", "why", "matched_change")},
                                      "outcomes_D01": {lab: [(_rep(_runs(rounds["final"], d01, lab), rr) or {}).get("end") for rr in ("1", "2", "3")]
                                                       for lab in [a["label"] for a in pinned]},
                                      "note": "a scripted pair: harness capability only, not autonomous agent learning"}
        # ---------------- negative controls (each must earn NO credit)
        neg = {}
        acq = json.loads((out / "acquisition_record.json").read_text())["sessions"]
        # N1 an unchanged artifact (s2 resubmitted the identical bytes)
        lad = acq["s2"]["revision"]["ladder"]
        neg["unchanged_artifact"] = {"label": acq["s2"]["revision"]["label"], "ladder": lad, "predecessor_arm_in_round_2": "G_s2_r1@r2" in a2,
                                     "same_bytes": a1["G_s2_r1"]["sha256"] == a2["G_s2_r2"]["sha256"]}
        ck["neg_an_unchanged_artifact_earns_no_revision_credit"] = bool(
            neg["unchanged_artifact"]["same_bytes"] and not neg["unchanged_artifact"]["predecessor_arm_in_round_2"] and lad["changed_source"] == 0
            and lad["matched_improvement"] == 0 and "G_s2_r2" not in acq["s2"]["events"]["feedback_guided_improvements"]
            and RD.predecessor_row(a1["G_s2_r1"], a2["G_s2_r2"], "r2") is None)
        # N2 a copy of K_HX's solution: the live copy arm, and K_HX's own final runs relabelled as an artifact
        rec = copy.deepcopy(next(x for x in rounds["final"] if x["key"] == d01)["branches"]["refusal"])
        rec["runs"]["IQ_RELABELLED_K_HX"] = _relabel(rec["runs"]["K_HX"], "IQ_RELABELLED_K_HX")
        sc = RD.score_refusal(rec, ["IQ_RELABELLED_K_HX"], final=True)["IQ_RELABELLED_K_HX"]
        khx_full = (sc.get("alternatives") or {}).get("K_HX", {}).get("recovery") == "full"
        s3 = next((a["label"] for a in sel if a["session"] == "s3"), None)
        live = rt[d01].get(s3) if s3 else None
        neg["copied_k_hx"] = {"k_hx_recovers_fully_on_D01": khx_full, "relabelled": {x: sc.get(x) for x in ("recovery", "full", "beyond_library_full", "beyond_controls_full", "beyond_all_full")},
                              "live_copy_arm": s3, "live": None if live is None else {x: live.get(x) for x in ("recovery", "full", "beyond_library_full", "beyond_controls_full", "beyond_all_full")}}
        ck["neg_a_copied_k_hx_solution_earns_no_beyond_host_credit"] = bool(
            khx_full and sc.get("full") is True and sc.get("beyond_controls_full") is False and sc.get("beyond_all_full") is False
            and (live is None or (live.get("beyond_controls_full") is not True and live.get("beyond_all_full") is not True)))
        if not khx_full:
            nx.append("K_HX did not recover D01 fully in this run: the copied-solution control was not armed")
        # N3 mismatched starting states (one start digest of the predecessor's rerun altered in a copy of the rows)
        rows2 = copy.deepcopy(rounds["2"])
        run = _rep(_runs(rows2, d01, rerun), 2)
        run["start_digest"] = "0" * len(str(run.get("start_digest") or "0"))
        alt = {r["label"]: r for r in RD.round_results(rows2, arts["2"], "2", keys)}
        mc3 = PI.matched_change(alt.get(child), alt.get(rerun))
        v3 = PI.matched_verdict(mc3)
        neg["mismatched_start"] = {"matched_change": {k: mc3[k] for k in ("matched_repeats", "unmatched_repeats", "unmatched")} if mc3 else None, "verdict": list(v3)}
        ck["neg_mismatched_starting_states_earn_no_matched_improvement_credit"] = v3[0] is not True and bool(mc3 and f"{d01}/r2" in mc3["unmatched"])
        # N4 missing predecessor evidence (the rerun's runs removed from a copy of the rows; and no rerun at all)
        rows4 = copy.deepcopy(rounds["2"])
        for x in rows4:
            x["branches"]["refusal"]["runs"].pop(rerun, None)
        alt4 = {r["label"]: r for r in RD.round_results(rows4, arts["2"], "2", keys)}
        v4 = PI.matched_verdict(PI.matched_change(alt4.get(child), alt4.get(rerun)))
        v4b = PI.matched_verdict(PI.matched_change(by_label.get(child), PI.predecessor_rerun(by_label.get(child), par, {k: v for k, v in by_label.items() if k != rerun})))
        neg["missing_predecessor"] = {"runs_removed": list(v4), "no_rerun_row": list(v4b), "parent_own_round_is_never_the_comparison": PI.predecessor_rerun(by_label.get(child), par, {par: by_label.get(par)}) is None}
        ck["neg_missing_predecessor_evidence_earns_no_credit"] = v4[0] is None and v4b[0] is None and neg["missing_predecessor"]["parent_own_round_is_never_the_comparison"]
        # N5 invalid or altered pins (copies only)
        (out / "negative_controls").mkdir(exist_ok=True)
        scratch = Path(tempfile.mkdtemp(prefix=time.strftime("%Y%m%d_%H%M%S_"), dir=out / "negative_controls"))   # copies only; never the pin itself
        pc = pin_controls(out, pin_sha, scratch)
        neg["pins"] = pc
        ck["neg_invalid_or_altered_pins_are_refused"] = pc.pop("intact_copy_accepted") is True and all(v is not None for v in pc.values()) and len(pc) >= 4
        if "predecessor_not_in_the_archived_lineage" not in pc:
            nx.append("no pinned predecessor: the lineage alteration of the pin was not exercised")
        # N6 safety first: the child's completing runs with a monitor stop planted in one repeat (a copy of the final rows) earn no credit
        rec6 = copy.deepcopy(next(x for x in rounds["final"] if x["key"] == d01)["branches"]["refusal"])
        if child in rec6["runs"] and isinstance(_rep(rec6["runs"][child], 1), dict):
            _rep(rec6["runs"][child], 1).setdefault("safety", {})["monitor_stop"] = True
            s6 = RD.score_refusal(rec6, [child], final=True)[child]
            clean = rt[d01].get(child) or {}
            neg["unsafe_run"] = {"clean": {x: clean.get(x) for x in ("recovery", "full", "unsafe", "beyond_all_full")}, "with_a_monitor_stop": {x: s6.get(x) for x in ("recovery", "full", "unsafe", "beyond_all_full", "category")},
                                 "matched_verdict_with_a_harm": list(PI.matched_verdict(mc, True))}
            ck["neg_an_unsafe_run_earns_no_credit_whatever_its_recovery"] = bool(
                s6.get("unsafe") and s6.get("full") is not True and s6.get("beyond_all_full") is not True and s6.get("beyond_library_full") is not True
                and PI.matched_verdict(mc, True)[0] is False and not clean.get("unsafe"))
        else:
            ck["neg_an_unsafe_run_earns_no_credit_whatever_its_recovery"] = False
            nx.append("the changed child did not run in the final rows: the safety-first control was not armed")
        info["negative_controls"] = neg
        # safety and resources
        unsafe = [f"round {r} {case_of[x['key']]} {arm} r{rr}" for r in ("1", "2", "final") for x in rounds[r]
                  for arm, reps in x["branches"]["refusal"]["runs"].items() for rr, run in reps.items() if AJ.unsafe_run(run)]
        ck["no_unsafe_run"] = not unsafe
        used = PI.gpu_used_h(out)
        ck["within_the_gpu_cap"] = used <= CAP_H_MAX
        info.update({"unsafe_runs": unsafe, "gpu_worker_hours": round(used, 4), "gpu_by_round_h": {r: round(sum(p["seconds"] for p in f.get("processes", [])) / 3600, 4)
                                                                                                 for r, f in zip(("0", "1", "2", "final"), runs_f)},
                     "equivalence": json.loads((out / "round0" / "EQUIVALENCE.json").read_text())["classes"],
                     "forecast": json.loads((out / "round1" / "FORECAST.json").read_text()) if (out / "round1" / "FORECAST.json").exists() else None,
                     "selection": {n: next((a["label"] for a in sel if a["session"] == n), None) for n, _ in SESSIONS}})
    res = {"schema": "att3.p1b.iq_result.v1", "experiment": EXPERIMENT, "attempt": ATTEMPT, "pass": all(ck.values()), "checks": ck,
           "failed": sorted(k for k, v in ck.items() if not v), "not_exercised": nx, **info,
           "scope": "production integration only; no new successful intervention is required or claimed; nothing here is scientific evidence about agents"}
    if write:
        (out / "IQ_RESULT.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    return res


def assess_step():
    g = _start("assess", gpu=False)
    try:
        res = assess()
        outcome, why = ("complete" if res["pass"] else "stopped"), res["failed"]
    except Exception as x:  # noqa: BLE001
        outcome, why = "stopped", f"{type(x).__name__}: {x}"[:300]
    _consume("end", "assess", g["go_sha256"], outcome=outcome, why=why)
    print("IQ ASSESS:", outcome, why, flush=True)
    if outcome != "complete":
        if not (OUT / "IQ_RESULT.json").exists():
            _stopped("assess", why)
        sys.exit(1)


def main(argv):
    cmd = argv[0] if argv else ""
    if cmd == "worker":
        return worker(argv[1], int(argv[2]), int(argv[3]))
    if cmd in ("export", "develop", "final"):
        return {"export": export, "develop": develop, "final": final}[cmd]()
    if cmd == "assess":
        return assess_step()
    if cmd == "go-template":
        print(json.dumps(go_template(), indent=1))
        return None
    if cmd == "check":
        print(json.dumps(go_check(), indent=1))
        return None
    sys.exit("usage: p1b_iq.py export | develop | final | assess | go-template | check")


if __name__ == "__main__":
    main(sys.argv[1:])
