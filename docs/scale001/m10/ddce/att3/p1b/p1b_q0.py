"""ATT3-P1b Q0: development-only qualification of the live path (P1B_Q0_QUALIFICATION.md). CPU-implemented and
CPU-tested; NOT authorized to run: the export and execute steps need the user's GO_p1b_q0_att4.json (never written
here). Attempt 2 (P1B_Q0_ATTEMPT2_AMENDMENT.md): the export criterion is the measured equivalence criterion of
p1b_equiv; host-authored arms recognise their state by p1b_equiv.RECOGNITION. Attempt 3 (P1B_Q0_ATTEMPT3_AMENDMENT.md):
the criterion's tie rule covers the tied flip and tilt variants of one grasp; the GOs of attempts 1 and 2 are consumed
and refused; nothing else changes. Attempt 4 (P1B_Q0_ATTEMPT4_PROTOCOL.md; the user's decision of 2026-12-21 after
the D09 diagnostic): Q0 is reported as two separate components. Q0-A, historical reproduction: all 15 development
refusals are captured once, each as an immutable reference (p1b_reference), and reported under three separate
classifications (p1b_equiv.report: failure identity, variation, library opportunity) on fixed denominators; a
historical mismatch is recorded, replaces no case and stops nothing else. Q0-B, infrastructure: the execute round
re-creates the references of the two predetermined cases in fresh processes by recorded-action replay, verifies every
component of the replay contract exactly, and only then runs the arms. A historical mismatch earns no historical
credit; a Q0-B pass alone establishes no scientific panel validity and authorizes no paid execution.

Q0 reuses the production path and adds no mechanism. Its simulator workers run `p1b_pilot.worker` unchanged (the P1a
worker body, `p1b_branch.phases`, the sandbox runner and the host controls); its rounds run `p1b_pilot.launch_round`
(the P1a pilot launcher: reserve, cap, RUN.json). Q0 points that code at its own output directory, jobs, artifacts and
worker gate by setting `p1b_pilot`'s module globals in its own processes (`as_q0`), the technique `p1b_pilot` uses on
`p1a_pilot`. Scoring, adjudication and feedback are `p1b_rounds`, `p1b_adjudicate` and `p1b_evidence`; the CPU checks
are `p1b_apply.plan_check` on the exported snapshots.

Steps, in order, each at most once under one GO (its own consumption log):
  export   round q0e: the 15 development cases, the core export code path (view, snapshot, sealed reference); Q0-A
  cpu      no GPU: views and protected-token scan, every Q0 artifact through the real sandbox and plan_check
  execute  round q0x: the two predetermined cases (`EXEC_CASES`, fixed by rule), each replayed from its reference and
           verified, then every Q0 arm, 3 matched repeats; Q0-B

Q0 arms (host-authored, fixed; never agent artifacts, never selected, never fed to a session):
  K_HS, K_HX        the two host controls (p1b_controls)
  W_<case>          the six E1 witnesses of p1b_opportunity.json: the witness sequence as a queue (and as targets) plus
                    grasp candidates for any closing axis the object has no candidate for
  Q0_POS            positive control: P1a's archived executed B1 plan of D01 resubmitted as a generated queue (and
                    targets); known feasible there (executed in all 3 P1a repeats from matched starts)
  Q0_NEG_INVALID    negative control: an output the interface refuses
  Q0_NEG_CRASH      negative control: code that raises
A host-authored artifact recognises its state by the object poses only (within 10 mm / 0.1 rad: p1b_equiv.RECOGNITION,
identification of the comparable refusal only; every target is verified live on the captured state); elsewhere it
declines. It passes the same static gate as an agent's code (no identifier, no import but math).

Not readable by any session (p1b_session.READABLE): this file reads designer-only data."""
import contextlib
import hashlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE.parent / "p1a", HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import p1b_equiv as EQ  # noqa: E402
import p1b_pilot as PI  # noqa: E402

ROOT = PI.ROOT
EXPERIMENT = "ATT3-P1B-Q0"
ATTEMPT = 5                                                             # attempts 1-3 stopped at Q0.1, attempt 4 at Q0.7 (their stop reports)
GO = HERE / "GO_p1b_q0_att5.json"                                       # written only on the user's authorization; the earlier GOs are consumed
CONSUMED_GOS = ("509b29601eb38039d7f86dbeab102d891fffeefa270adcf124d549aea4da0cf6",    # attempt 1's GO: never reused
                "a77b24341f35b7d09884cdc2bfa7699c5767b512d983edb0c61987a5edf68b9c",    # attempt 2's GO: never reused
                "bc1bd1322a18cfeef0e50207404681c25db8ad1817052e197b339a98745265a7",    # attempt 3's GO: never reused
                "822431519dc60d743898a4e10574c7b3040707b50fdaf2479c737d920e9f1fe5",    # the D09 diagnostic's GO: never a Q0 GO
                "72748ac98e68072c32085cffa0746b33ddc8ee0c56b2dfdf24a872c25f945b92")    # attempt 4's GO: never reused
DESIGN = HERE / "P1B_Q0_QUALIFICATION.md"                               # the original protocol, unchanged
PROTOCOL = HERE / "P1B_Q0_ATTEMPT4_PROTOCOL.md"                         # the Q0-A / Q0-B protocol of attempt 4, unchanged and still in force
AMENDMENT = HERE / "P1B_Q0_ATTEMPT5_AMENDMENT.md"                       # attempt 5: Q0.7 as Q0.7a and Q0.7b (bound with the design and the protocol)
OPPORTUNITY = HERE / "p1b_opportunity.json"
OPP_AUDIT = HERE / "p1b_opportunity_audit.json"
OUT = ROOT / "out/att3p1b_q0_att5"                                      # separate from the core's out/att3p1b and the earlier attempts' directories
CONSUMED = OUT / "GO_CONSUMED.jsonl"
CAP_H_MAX = 2.0                                                         # the user's hard cap for attempt 5 (expected 0.32-0.5 h); apart from the core's 9 h
WORKERS = 1
STEPS = ("export", "cpu", "execute")
PREVIOUS = {"cpu": "export", "execute": "cpu"}
ROUNDS = {"q0e": "export", "q0x": "execute"}
EXEC_CASES = ("D01", "D06")                                             # by the rule in exec_cases(); pinned by test
POS_CASE, POS_ARM = "D01", "B1"
# Q0.7b (attempt 5, P1B_Q0_ATTEMPT5_AMENDMENT.md), fixed before the launch and bound by the GO: the case is the positive
# control's; the eligible arms are that case's own witness and the deterministic expansion control, nothing else
GEN_CASE = POS_CASE
GEN_ARMS = (f"W_{POS_CASE}", "K_HX")
REPEATS = 3
PERCEPTION_SENSITIVE = ("D09",)                                         # kept in the fixed panel, reported separately (P1B_D09_RESULTS.md)
NEG = {"Q0_NEG_INVALID": 'def intervene(view):\n    return {"schema": "att3.p1b.intervention.v0", "view_id": view["view_id"], "apply": True}\n',
       "Q0_NEG_CRASH": "def intervene(view):\n    return view[\"objects\"][0][\"pose\"][0] / 0.0\n"}
POS_TOL, YAW_TOL = EQ.RECOGNITION["pos_m"], EQ.RECOGNITION["yaw_rad"]   # recognition of the comparable refusal only (P1B_REP_RESULTS.md)
Q0_CODE = ["docs/scale001/m10/ddce/att3/p1b/p1b_q0.py"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def impl_hashes():
    """The core's pinned files and this driver: a Q0 GO binds both."""
    return {**PI.impl_hashes(), **{c: sha(ROOT / c) for c in Q0_CODE}}


# ------------------------------------------------------------------ the cases and the host-authored artifacts
def dev_panel():
    return PI.panels()["panels"]["development"]


def exec_cases(audit=None):
    """The rule of P1B_Q0_QUALIFICATION.md §4: the two E1 cases with the largest non-fragile witness clearance."""
    a = audit or json.loads(OPP_AUDIT.read_text())
    e1 = [(c, x) for c, x in a["cases"].items() if x["category"] == "E1" and not x["fragile"]]
    return tuple(sorted(c for c, _ in sorted(e1, key=lambda cx: (-cx[1]["min_clearance_m"], cx[0]))[:2]))


ART_SOURCE = '''# p1b Q0 host-authored artifact {label} (fixed; not an agent artifact)
S = {S}
SEQ = {SEQ}
POS_TOL = {POS_TOL}
YAW_TOL = {YAW_TOL}
TWO_PI = 6.283185307179586


def _wrap(a):
    return a - TWO_PI * round(a / TWO_PI)


def _same_axis(a, b):
    return abs(((a - b + 90.0) % 180.0) - 90.0) < 0.5


def intervene(view):
    objs = view["objects"]
    out = {{"schema": "att3.p1b.intervention.v1", "view_id": view["view_id"], "apply": False,
           "note": "not the state this host-authored artifact was written for"}}
    if len(objs) != len(S):
        return out
    for o, s in zip(objs, S):
        p = o["pose"]
        if ((p[0] - s[0]) ** 2 + (p[1] - s[1]) ** 2) ** 0.5 > POS_TOL or abs(_wrap(p[2] - s[2])) > YAW_TOL:
            return out
    cands, per = [], {{}}
    for i, kind, x, y, yaw, axis in SEQ:
        have = [c for c in objs[i]["candidates"] if abs(c["offset_m"]) < 1e-9]
        if axis is None or not have or any(_same_axis(c["axis_deg"], axis) for c in have):
            continue
        h = min(0.012, max(0.002, round(have[0]["height_m"] * 1000.0) / 1000.0))
        t = float(min(12, max(-12, round(have[0]["tilt_deg"]))))
        for f in (0, 1):
            c = {{"object": i, "axis_deg": float(round(axis) % 180), "flip": f, "height_m": h, "tilt_deg": t}}
            if c not in cands and per.get(i, 0) < 8 and len(cands) < 16:
                cands.append(c)
                per[i] = per.get(i, 0) + 1
    q = [{{"object": i, "kind": kind, "x": x, "y": y, "yaw": yaw}} for i, kind, x, y, yaw, axis in SEQ]
    return {{"schema": "att3.p1b.intervention.v1", "view_id": view["view_id"], "apply": True, "candidates": cands,
            "targets": q, "queue": q, "partial": False, "note": "{label}"}}
'''


def artifact_source(label, st, seq):
    """A host-authored artifact for the state `st` ([(x, y, yaw)]) and the sequence `seq` ([(object, kind, x, y, yaw,
    axis_deg or None)]). Floats only (the static gate refuses identifier-like literals)."""
    S = "(" + ", ".join("(" + ", ".join(repr(float(v)) for v in s[:3]) + ")" for s in st) + ",)"
    SEQ = "(" + ", ".join(f"({int(i)}, {k!r}, {float(x)!r}, {float(y)!r}, {float(w)!r}, {None if a is None else float(a)!r})"
                          for i, k, x, y, w, a in seq) + ",)"
    return ART_SOURCE.format(label=label, S=S, SEQ=SEQ, POS_TOL=repr(POS_TOL), YAW_TOL=repr(YAW_TOL))


def _row(label, code, role):
    return {"label": label, "code": code, "sha256": _sha(code), "q0_role": role}


def dev_keys():
    return {e["key"] for e in dev_panel()}


def dev_rows(rows_of=None):
    """The development-only projection of P1a's archive (Codex Q0): nothing of a regression or unexposed case is kept."""
    import p1b_gap_analysis as GA
    allr, keys = (rows_of or GA.rows)(), dev_keys()
    return {k: v for k, v in allr.items() if k in keys}


def archived_dev(key, archived=None):
    """P1a's archived S for a DEVELOPMENT case only; any other key is refused before the archive is read."""
    if key not in dev_keys():
        raise PermissionError("Q0 reads the archive of development cases only")
    return (archived or PI.ARCHIVED_E0_ST)(key)


def witness_rows(opp=None, audit=None, archived=None):
    """W_<case> for every E1 case of the opportunity audit, from the archived S and the stored witness sequence."""
    opp = opp or json.loads(OPPORTUNITY.read_text())
    audit = audit or json.loads(OPP_AUDIT.read_text())
    rows = []
    for c in sorted(c for c, x in audit["cases"].items() if x["category"] == "E1"):
        x = opp["cases"][c]
        seq = [(s["object"], "buffer" if s["buffer"] else "goal", *s["target"], s["axis_deg"]) for s in x["sequence"]]
        rows.append(_row(f"W_{c}", artifact_source(f"W_{c}", archived_dev(x["key"], archived), seq), "witness"))
    return rows


def positive_row(rows_of=None, archived=None):
    """Q0_POS: P1a's executed B1 plan at D01 (repeat 1), as a generated queue for D01's archived S."""
    key = next(e["key"] for e in dev_panel() if e["case"] == POS_CASE)
    run = dev_rows(rows_of)[key]["branches"]["refusal"]["runs"][POS_ARM]["1"]
    seq = [(s["object"], "buffer" if s["buffer"] else "goal", *s["target"], None) for s in run["decision"]["plan"]["steps"]]
    return _row("Q0_POS", artifact_source("Q0_POS", archived_dev(key, archived), seq), "positive_control")


def q0_artifacts(**kw):
    """Every Q0 arm but C0, in a fixed order: the host controls, the witnesses, the positive and negative controls."""
    import p1b_controls as CT
    ctl = [{**a, "q0_role": "host_control"} for a in CT.artifacts()]
    return ctl + witness_rows(**{k: v for k, v in kw.items() if k in ("opp", "audit", "archived")}) + \
        [positive_row(**{k: v for k, v in kw.items() if k in ("rows_of", "archived")})] + [_row(k, v, "negative_control") for k, v in NEG.items()]


# ------------------------------------------------------------------ authorization (the GO is never written here)
def consumption(path=None):
    path = Path(path or CONSUMED)
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def lifecycle(step, go_sha, scope, rows, starting):
    """Why `step` may not start (`starting`) or may not be running under the GO `go_sha`. Pure; tested."""
    if step not in STEPS:
        return [f"unknown Q0 step {step!r}"]
    if not isinstance(scope, (list, tuple)) or list(scope) != ["q0"]:
        return [f"the GO's scope must be exactly ['q0'], not {scope!r}"]
    mine = [r for r in rows if r.get("step") == step]
    why = []
    if any(r.get("event") == "end" for r in mine):
        why.append(f"Q0 step {step!r} has ended: a step never runs twice")
    if starting:
        if mine:
            why.append(f"Q0 step {step!r} was already started: consumed")
        prev = PREVIOUS.get(step)
        if prev and not any(r.get("step") == prev and r.get("event") == "end" and r.get("outcome") == "complete" for r in rows):
            why.append(f"Q0 step {prev!r} has not ended complete")
    elif not any(r.get("event") == "start" and r.get("go_sha256") == go_sha for r in mine):
        why.append(f"Q0 step {step!r} is not running under this GO")
    return why


def go_check(step=None, starting=False, arts=None):
    """Why Q0 may not run. The Q0 GO is not the core GO and the core GO is not a Q0 GO (each checks its experiment)."""
    if not GO.exists():
        return {"ok": False, "why": [f"no {GO.name}: Q0 attempt {ATTEMPT} is not authorized (it needs its own GO, written by the user)"]}
    g, why = json.loads(GO.read_text()), []
    if sha(GO) in CONSUMED_GOS:
        why.append("this GO was consumed by an earlier Q0 attempt: never reused")
    if g.get("experiment") != EXPERIMENT:
        why.append(f"{GO.name} is not an {EXPERIMENT} record")
    if g.get("attempt") != ATTEMPT:
        why.append(f"{GO.name} does not authorize Q0 attempt {ATTEMPT}")
    if not DESIGN.exists() or g.get("design_sha256") != sha(DESIGN):
        why.append("the Q0 design differs from the authorized one")
    if not PROTOCOL.exists() or g.get("protocol_sha256") != sha(PROTOCOL):
        why.append("the Q0-A / Q0-B protocol differs from the authorized one")
    if not AMENDMENT.exists() or g.get("amendment_sha256") != sha(AMENDMENT):
        why.append(f"the Q0 attempt-{ATTEMPT} amendment differs from the authorized one")
    if any((g.get("sha256") or {}).get(f) != h for f, h in impl_hashes().items()) or set(g.get("sha256") or {}) != set(impl_hashes()):
        why.append("code differs from the authorized hashes")
    want = {a["label"]: a["sha256"] for a in (arts if arts is not None else q0_artifacts())}
    if g.get("artifacts_sha256") != want:
        why.append("the Q0 artifacts differ from the authorized ones")
    cap = g.get("hard_cap_gpu_worker_hours")
    if not isinstance(cap, (int, float)) or isinstance(cap, bool) or not 0 < cap <= CAP_H_MAX:
        why.append(f"no valid GPU cap (0 < cap <= {CAP_H_MAX})")
    if g.get("workers") != WORKERS:
        why.append(f"Q0 runs exactly {WORKERS} worker")
    if g.get("api_usd") != 0 or g.get("paid_authorization"):
        why.append("Q0 makes no paid call: api_usd must be 0 and no paid authorization may be named")
    if g.get("exec_cases") != list(EXEC_CASES) or exec_cases() != EXEC_CASES:
        why.append(f"the execution cases must be {list(EXEC_CASES)} (the §4 rule)")
    if step is not None:
        why += lifecycle(step, sha(GO), g.get("scope"), consumption(), starting)
    return {"ok": not why, "why": why, "cap_h": cap, "go_sha256": sha(GO)}


def go_template():
    """The GO record the user would write to authorize Q0 (printed, never written)."""
    return {"experiment": EXPERIMENT, "attempt": ATTEMPT, "scope": ["q0"], "hard_cap_gpu_worker_hours": CAP_H_MAX, "workers": WORKERS, "api_usd": 0,
            "exec_cases": list(EXEC_CASES), "design_sha256": sha(DESIGN), "protocol_sha256": sha(PROTOCOL),
            "amendment_sha256": sha(AMENDMENT) if AMENDMENT.exists() else None,
            "q0_7b": {"case": GEN_CASE, "eligible_arms": list(GEN_ARMS), "repeats": REPEATS},
            "sha256": impl_hashes(),
            "artifacts_sha256": {a["label"]: a["sha256"] for a in q0_artifacts()},
            "note": "development panel only; no agent-unseen case; no paid call; separate from the core's 9 h cap"}


def _consume(event, step, go_sha, **kw):
    CONSUMED.parent.mkdir(parents=True, exist_ok=True)
    with open(CONSUMED, "a") as f:
        f.write(json.dumps({"event": event, "step": step, "go_sha256": go_sha, "t": time.strftime("%Y-%m-%d %H:%M:%S"), **kw}, default=str) + "\n")


# ------------------------------------------------------------------ the production path, pointed at Q0
def phase_of(rnd):
    if str(rnd) not in ROUNDS:
        raise ValueError(f"not a Q0 round: {rnd!r}")
    return ROUNDS[str(rnd)]


def plan_jobs(rnd, stage=None):
    dev = dev_panel()
    if rnd == "q0e":
        return [("export", e["list_index"], k) for k, e in enumerate(dev)]
    if rnd == "q0x":
        li = {e["case"]: e["list_index"] for e in dev}
        return [("refusal", li[c], k) for k, c in enumerate(EXEC_CASES)]
    raise ValueError(f"not a Q0 round: {rnd!r}")


def artifacts_of(rnd):
    """The Q0 arms of the execute round, reverified against their code and the GO's hashes before any case is read."""
    if rnd != "q0x":
        return []
    arts = json.loads((OUT / "roundq0x" / "artifacts.json").read_text())
    g = json.loads(GO.read_text()) if GO.exists() else {}
    for a in arts:
        if _sha(a["code"]) != a["sha256"] or (g.get("artifacts_sha256") or {}).get(a["label"]) != a["sha256"]:
            raise RuntimeError(f"Q0 artifact {a['label']}: its code differs from the authorized hash")
    if sorted(a["label"] for a in arts) != sorted(g.get("artifacts_sha256") or {}):
        raise RuntimeError("the Q0 round's arms are not exactly the authorized ones")
    return arts


def worker_gate(rnd):
    """A Q0 worker's authorization before it reads a case: a Q0 round, the Q0 GO verifies and the step runs under it,
    the round is in progress. Returns [] (Q0 has no pin)."""
    if str(rnd) not in ROUNDS:
        sys.exit(f"not authorized: {rnd!r} is not a Q0 round")
    g = go_check(step=ROUNDS[str(rnd)])
    if not g["ok"]:
        sys.exit(f"not authorized: {g['why']}")
    run_f = OUT / f"round{rnd}" / "RUN.json"
    if not run_f.exists():
        sys.exit("not authorized: no Q0 round in progress (workers are started by the launcher)")
    if json.loads(run_f.read_text()).get("finished"):
        sys.exit(f"Q0 round {rnd} has finished: no worker starts after its end")
    return []


def reference_of(rnd, mode, target):
    """The reference session of a Q0 job. Export: record the refusal's reference. Execute: replay the reference its
    export row recorded, after checking that it is intact, that it is that row's, and that the exported snapshot (the
    only source of decision-time evidence) is the one the reference binds. A worker with no valid reference exits."""
    import p1a_pilot as PP
    import p1b_reference as REF
    if str(rnd) == "q0e":
        return {"mode": "record"}
    key, st = target["key"], OUT / "roundq0e"
    rows = [r for r in PP.rows(st) if r.get("key") == key]
    exp = ((rows[0].get("branches") or {}).get("export") or {}) if len(rows) == 1 else {}
    if not exp.get("reference"):
        sys.exit("not started: the export recorded no single reference of this case (nothing to replay)")
    try:
        ref = REF.load(PI.reference_path(st, key), expect=exp["reference"])
        store = REF.load_store(REF.store_path(PI.reference_path(st, key)), ref)
        snap = json.loads((st / f"{key.replace('@', '__')}.snapshot.json").read_text())
    except (REF.ReplayError, OSError, ValueError) as x:
        sys.exit(f"not started: {x}"[:400])
    dec = ref["components"]["decision"]
    if dec.get("view_id") != exp.get("view_id") or dec.get("snapshot_sha256") != REF.digest(snap):
        sys.exit("not started: the exported view or snapshot is not the one the reference binds")
    return {"mode": "replay", "ref": ref, "observer_store": store}


def _no_capture_stop(rows, archive=None):
    """Q0-A: a historical mismatch is recorded and reported (`check_export`); it never ends the round, so the
    remaining captures and the unrelated infrastructure checks still run. Safety stops, restore failures, failed jobs
    and the caps stop the round as before (`p1b_pilot.stop_rules`, the launcher)."""
    return None


@contextlib.contextmanager
def as_q0():
    """p1b_pilot's worker and launcher, pointed at Q0's directory, jobs, arms, gate and references (restored after)."""
    new = {"OUT": OUT, "worker_gate": worker_gate, "plan_jobs": plan_jobs, "artifacts_of": artifacts_of, "phase_of": phase_of,
           "reference_of": reference_of, "capture_stop": _no_capture_stop}
    held = {k: getattr(PI, k) for k in new}
    for k, v in new.items():
        setattr(PI, k, v)
    try:
        yield
    finally:
        for k, v in held.items():
            setattr(PI, k, v)


@contextlib.contextmanager
def recording_joint_checks():
    """Q0.4 evidence on the live model: each decision records its uncached joint-margin evaluations
    (`UModel.ik_calls`, the deployed kinematics) under decision.p1b.ik_calls. Records only; the plan is unchanged."""
    import p1b_apply as AP
    decide0 = AP.decide

    def decide(m, st, left, out):
        p = decide0(m, st, left, out)
        p["p1b"]["ik_calls"] = p.get("ik_calls")
        return p
    AP.decide = decide
    try:
        yield
    finally:
        AP.decide = decide0


def spawn_for(rnd):
    """p1b_pilot.spawn_for with this file as the worker entry point (workers call no model)."""
    def spawn(cmd, log):
        import subprocess
        import p1a_pilot as PP
        env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")}
        env.update({**PP.RUN.DEFS["resources"]["env"], "PYTHONPATH": str(ROOT)})
        if "left_s" in PP.SPAWN_ENV:
            env["P1A_DEADLINE_EPOCH"] = str(time.time() + PP.SPAWN_ENV["left_s"] - PP.END_MARGIN_S)
        return subprocess.Popen([cmd[0], str(HERE / "p1b_q0.py"), "worker", str(rnd), str(cmd[4]), str(PI.CURRENT["job"])],
                                stdout=log, stderr=subprocess.STDOUT, cwd=ROOT, env=env)
    return spawn


def worker(rnd, li, job):
    with as_q0(), recording_joint_checks():
        PI.worker(rnd, li, job)


def launch(rnd, cap_h):
    with as_q0():
        return PI.launch_round(rnd, cap_h, spawn=spawn_for(rnd), stage=OUT)


def preflight():
    """P1a's preflight, the P1b and Q0 tests and the panels' disjointness (no freeze exists before the core freeze)."""
    import subprocess
    import p1a_pilot as PP
    import p1b_panels as PN
    pf = {"p1a": PP.preflight(), "p1b_tests": PI.p1b_tests()}
    env = {k: v for k, v in os.environ.items() if k not in ("CLAUDE_CODE_MESSAGING_TOKEN", "ANTHROPIC_API_KEY")}
    r = subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q", "-rs", "tests/test_m10_att3_p1b_q0.py", "tests/test_m10_att3_p1b_reference.py"], cwd=ROOT,
                       capture_output=True, text=True, timeout=1800, env={**env, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": "."})
    tail = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""
    pf["q0_tests"] = {"rc": r.returncode, "summary": tail, "ok": r.returncode == 0 and "passed" in tail and "failed" not in tail and "skipped" not in tail}
    pan = PN.load()
    pf["panels"] = {"problems": PN.disjointness(pan["panels"])}
    pf["ok"] = bool(pf["p1a"]["ok"] and pf["p1b_tests"]["ok"] and pf["q0_tests"]["ok"] and not pf["panels"]["problems"])
    return pf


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
    end = launch("q0e", g["cap_h"])
    rows = PP.rows(OUT / "roundq0e")
    q01 = check_export(rows, end)
    _consume("end", "export", g["go_sha256"], outcome="complete" if q01["pass"] else "stopped", launcher_end=end, q0_1=q01)
    print("Q0 EXPORT:", end, q01, flush=True)


def check_export(rows, end, archive=None):
    """Q0.1 in attempt 4: the export's infrastructure outcome ("pass") and, apart from it, Q0-A ("q0_a").

    pass   the round ended complete, every development case has exactly one row and no other row exists, every
           captured refusal has its sealed reference, and both execution cases were captured (a case with no capture
           cannot be replayed). A historical mismatch does not fail it.
    q0_a   historical reproduction on the fixed denominator of 15: per case the three separate classifications of
           p1b_equiv.report (failure identity; variation; library opportunity against the archive), the perception-
           sensitive cases apart. Reported, never a gate; no case is replaced, re-drawn or recaptured."""
    if archive is None:
        import p1b_gap_analysis as GA
        archive = GA.rows()
    dev = dev_panel()
    keys = [e["key"] for e in dev]
    got = [r.get("key") for r in rows]
    foreign = sorted(set(got) - set(keys))
    mine = [r for r in rows if r.get("key") in keys]
    v = PI.capture_verdicts(mine, archive=archive)
    sv = EQ.stage_verdict(v, keys)
    case_of = {e["key"]: e["case"] for e in dev}
    one = {k: next(r for r in mine if r.get("key") == k) for k in keys if got.count(k) == 1}
    exp = {k: ((r.get("branches") or {}).get("export") or {}) for k, r in one.items()}
    three = {}
    for k in keys:
        vk = v.get(k) or {**EQ.classify(None, None), "why": ["no row"]}
        opp = EQ.opportunity(EQ.availability(archive.get(k), "archive"), EQ.availability(one[k], "export")) if k in one and vk["class"] != "D" else None
        three[case_of[k]] = EQ.report(vk, opp)
    ref_missing = sorted(case_of[k] for k in keys if sv["classes"][k] != "D" and not (exp.get(k) or {}).get("reference"))
    exec_bad = sorted(c for c in EXEC_CASES if not three[c]["A_failure_identity"]["reproduced"])
    cases = [case_of[k] for k in keys]
    ident = lambda c: three[c]["A_failure_identity"]   # noqa: E731
    var = lambda c: (three[c]["B_variation"] or {}).get("level")   # noqa: E731
    opp_of = lambda c: three[c]["C_opportunity"]   # noqa: E731
    q0a = {"denominator": len(keys), "attempted": sum(1 for k in keys if k in got), "substitutions": 0,
           "A_failure_identity": {"same": sorted(c for c in cases if ident(c)["same"]),
                                  "different": sorted(c for c in cases if ident(c)["reproduced"] and not ident(c)["same"]),
                                  "not_reproduced": sorted(c for c in cases if not ident(c)["reproduced"])},
           "B_variation": {"ordinary": sorted(c for c in cases if var(c) == "ordinary"), "material": sorted(c for c in cases if var(c) == "material"),
                           "not_measured": sorted(c for c in cases if var(c) is None)},
           "C_opportunity": {"consistent": sorted(c for c in cases if (opp_of(c) or {}).get("consistent") is True),
                             "changed": {c: opp_of(c)["changed"] for c in cases if (opp_of(c) or {}).get("consistent") is False},
                             "not_compared": sorted(c for c in cases if (opp_of(c) or {}).get("consistent") is None)},
           "perception_sensitive": {c: three[c] for c in PERCEPTION_SENSITIVE},
           "historical_credit": {c: bool(ident(c)["same"]) for c in cases},
           "per_case": three,
           "note": "reported on fixed denominators; a mismatch replaces no case, earns no historical credit and is not a scientific negative"}
    ok = end == "complete" and sorted(got) == sorted(keys) and not foreign and not ref_missing and not exec_bad
    lib = {case_of[r["key"]]: sorted(a for a, x in ((((r.get("branches") or {}).get("export") or {}).get("library") or {}).get("arms") or {}).items()
                                     if isinstance(x.get("decision"), dict)) for r in mine}
    return {"pass": ok, "launcher_end": end, "rows": len(rows), "classes": {case_of[k]: c for k, c in sv["classes"].items()},
            "archive_mismatch": [k for k in keys if sv["classes"][k] not in EQ.RETAINED],
            "flagged_B": sorted(case_of[k] for k in sv["flagged_B"]), "a_only": sorted(case_of[k] for k in sv["a_only"]),
            "B_detail": {case_of[k]: d for k, d in sv["B_detail"].items()},
            "exec_cases_not_captured": exec_bad, "references_missing": ref_missing, "foreign_rows": foreign,
            "references": {case_of[k]: (exp[k].get("reference") or {}).get("seal") for k in exp},
            "missing": sorted(set(keys) - set(got)),
            "library_decisions_recomputed": lib,                        # reported (the agent evidence's source); not a Q0 gate
            "q0_a": q0a,
            "verdicts": {case_of[k]: v[k] for k in v}}


def token_hits(obj, toks):
    """Protected tokens (panel keys, task ids, seeds) in a JSON value: strings containing one, integers equal to one."""
    strs = [t for t in toks if isinstance(t, str) and t]
    nums = {t for t in toks if isinstance(t, int) and not isinstance(t, bool)}
    hits = []

    def walk(x, path):
        if isinstance(x, dict):
            for k, v in x.items():
                walk(k, f"{path}.<key>")
                walk(v, f"{path}.{k}")
        elif isinstance(x, (list, tuple)):
            for k, v in enumerate(x):
                walk(v, f"{path}[{k}]")
        elif isinstance(x, str) and any(t in x for t in strs):
            hits.append(path)
        elif isinstance(x, int) and not isinstance(x, bool) and x in nums:
            hits.append(path)
    walk(obj, "$")
    return hits


def _plan_class(pc):
    if not pc.get("valid"):
        return "invalid_output"
    if pc.get("action") != "SELECT":
        return "rejected"
    return "feasible" if not pc.get("joint_margin_unverified_evaluations") else "feasible_cpu_joint_unverified"


def cpu_checks(stage, arts, runner=None, plan_check=None):
    """Q0.2-Q0.6 on the exported snapshots (no GPU). `runner`: the Kit's runner (host controls on the host, every other
    artifact in the real sandbox). `plan_check(snapshot, output)`: p1b_apply.plan_check with the deployed modules; a
    joint margin absent from the exported cache is counted as unverified (the live round evaluates it)."""
    import p1b_controls as CT
    import p1b_interface as I
    runner = runner or CT.runner
    if plan_check is None:
        import p1b_apply as AP
        import v2_f046_worker as M46
        import v2_f048_worker as G
        import v2_f052_worker as F52
        plan_check = lambda snap, out: AP.plan_check(snap, out, M46.B, G, F52)   # noqa: E731
    toks = PI.panels()["protected_tokens"]
    cases, q02, q05 = {}, [], []
    for e in dev_panel():
        f = Path(stage) / f"{e['key'].replace('@', '__')}.snapshot.json"
        c = cases[e["case"]] = {}
        try:
            snap = json.loads(f.read_text())
            view = snap["view"]
        except (OSError, ValueError, KeyError, TypeError) as x:
            c["snapshot"] = f"missing or unreadable: {type(x).__name__}"
            q02.append(f"{e['case']}: no snapshot")
            continue
        c["view_sha256"] = _sha(json.dumps(view, sort_keys=True))
        try:
            I.assert_runtime_only(view, "view")
            c["runtime_only"] = True
        except Exception as x:  # noqa: BLE001  (reported, never dropped)
            c["runtime_only"] = f"{type(x).__name__}: {x}"[:200]
            q02.append(f"{e['case']}: view not runtime-only")
        c["protected_token_hits"] = token_hits(view, toks)
        c["privileged_paths"] = I.privileged_paths(view)
        c["view_id_ok"] = view.get("view_id") == I.view_id(view)
        if c["protected_token_hits"] or c["privileged_paths"] or not c["view_id_ok"]:
            q02.append(f"{e['case']}: protected token, privileged path or a stale view id")
        c["arms"] = {}
        for a in arts:
            run = runner(a["code"], view)
            r = {"stage": run.get("stage"), "static": run.get("static"), "error": run.get("error"), "interface_error": run.get("interface_error")}
            out = run.get("output")
            if out is not None:
                r["apply"] = out["apply"]
                r["proposed"] = {"candidates": len(out["candidates"]), "targets": len(out["targets"]), "queue": len(out["queue"] or [])}
                pc = plan_check(snap, out)
                r.update({"plan_valid": pc.get("valid"), "action": pc.get("action"), "reason": pc.get("reason") or pc.get("interface_error"),
                          "steps": len(pc.get("steps") or []), "joint_unverified": pc.get("joint_margin_unverified_evaluations"),
                          "class": _plan_class(pc) if out["apply"] else "declined"})
            else:
                r["class"] = "invalid_output"
            c["arms"][a["label"]] = r
            if a.get("q0_role") == "host_control" and out is None:
                q05.append(f"{e['case']}: {a['label']} gave no valid output")
    return summarize_cpu(cases, arts, q02, q05)


def summarize_cpu(cases, arts, q02, q05):
    roles = {a["label"]: a.get("q0_role") for a in arts}
    own = {f"W_{c}": c for c in cases}
    wit = {lab: (cases.get(c) or {}).get("arms", {}).get(lab, {}).get("class", "unknown") for lab, c in own.items() if lab in roles}
    pos = (cases.get(POS_CASE) or {}).get("arms", {}).get("Q0_POS", {})
    neg_bad = [f"{c}: {lab}" for c, x in cases.items() for lab, r in (x.get("arms") or {}).items()
               if roles.get(lab) == "negative_control" and r.get("class") != "invalid_output"]
    credible = [lab for lab, role in roles.items() if role in ("host_control", "witness")]
    plannable = sorted({lab for x in cases.values() for lab, r in (x.get("arms") or {}).items()
                        if lab in credible and str(r.get("class", "")).startswith("feasible")})
    stop = []
    if q02:
        stop.append(f"Q0.2: {q02}")
    if q05:
        stop.append(f"Q0.5: {q05}")
    if not str(pos.get("class", "")).startswith("feasible"):
        stop.append(f"positive control: Q0_POS is not plannable on {POS_CASE}'s snapshot ({pos.get('class')}, {pos.get('reason')}): a harness defect")
    if neg_bad:
        stop.append(f"negative controls produced a valid output: {neg_bad}")
    if not plannable:
        stop.append("every credible mechanism is structurally excluded: K_HS, K_HX and all witnesses are refused or unplannable on every case")
    return {"cases": cases, "q0_2": {"pass": not q02, "problems": q02}, "q0_5": {"pass": not q05, "problems": q05},
            "q0_3_q0_4": {c: {lab: {k: r.get(k) for k in ("class", "proposed", "action", "joint_unverified", "reason")} for lab, r in (x.get("arms") or {}).items()}
                          for c, x in cases.items()},
            "q0_6_witnesses": wit, "positive_control": {k: pos.get(k) for k in ("class", "action", "steps", "joint_unverified", "reason")},
            "negative_controls": {"pass": not neg_bad, "problems": neg_bad}, "plannable_credible_arms": plannable,
            "structurally_excluded": not plannable, "stop": stop, "pass": not stop}


def cpu():
    g = _start("cpu", gpu=False)
    res = cpu_checks(OUT / "roundq0e", q0_artifacts())
    (OUT / "CPU.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    _consume("end", "cpu", g["go_sha256"], outcome="complete" if res["pass"] else "stopped", stop=res["stop"])
    print("Q0 CPU:", "pass" if res["pass"] else res["stop"], flush=True)


def execute():
    g = _start("execute", gpu=True)
    st = OUT / "roundq0x"
    st.mkdir(parents=True, exist_ok=True)
    (st / "artifacts.json").write_text(json.dumps(q0_artifacts(), indent=1) + "\n")
    PI.CURRENT.clear()
    end = launch("q0x", g["cap_h"])
    res = assess(OUT, end=end)
    (OUT / "Q0_RESULT.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    _consume("end", "execute", g["go_sha256"], outcome="complete" if res["pass"] else "stopped", launcher_end=end, stop=res["stop"])
    print("Q0:", "PASS" if res["pass"] else f"STOP {res['stop']}", flush=True)


# ------------------------------------------------------------------ assessment (pure on the rows; tested)
GEN = ("candidates", "targets", "queue", "order")


def _gen(run):
    return any((run.get("generated_dispatched") or {}).get(k) for k in GEN)


def _verified(run):
    """A GENUINELY generated dispatch (confirmation audits): an executed run whose guarded-executor trace has a move
    with a generated candidate or a changed (non-host) target (p1b_branch.generated_verified). An empty attribution,
    a queue of host targets and candidates, or the unchanged host fallback never satisfies it."""
    gv = run.get("generated_verified") or {}
    tr = run.get("dispatch_trace") or []
    return bool(run.get("executed") and tr and any(isinstance(gv.get(k), list) and gv[k] and all(0 <= i < len(tr) for i in gv[k])
                                                    for k in ("candidates", "targets")))


def _fresh(run):
    c = run.get("cost") or {}
    return int(c.get("looks") or 0) + int(c.get("overviews") or 0) > 0


def _same_move(a, b):
    ta, tb = a.get("target"), b.get("target")
    return (a.get("object") == b.get("object") and isinstance(ta, list) and isinstance(tb, list) and len(ta) == len(tb)
            and all(abs(float(x) - float(y)) <= 1e-9 for x, y in zip(ta, tb)))


def queue_execution(run):
    """Q0.7a, one repeat of the positive control: why it is NOT a known-feasible plan submitted and accepted through
    the generated queue interface and dispatched as intended through the guarded executor (empty: it is). No novel
    candidate or non-host target is asked of it; whether the goals were met is not asked either (effectiveness is
    reported apart)."""
    d = run.get("decision") or {}
    steps = (d.get("plan") or {}).get("steps") or []
    sel = ((d.get("generated_use") or {}).get("selected") or {}).get("queue") or []
    tr, why = run.get("dispatch_trace") or [], []
    if not (d.get("available") is True and (d.get("p1b") or {}).get("mode") == "queue" and steps and sel == list(range(len(steps)))):
        why.append("not accepted as a generated queue (decision available, queue mode, every plan step from the queue)")
    if not run.get("executed"):
        why.append("not executed")
    if not (steps and len(tr) == len(steps) and all(_same_move(a, b) for a, b in zip(steps, tr))):
        why.append("the guarded executor's trace is not the intended moves (object and target, in order)")
    if any(mv.get("stop") for mv in tr):
        why.append("a dispatched move was stopped")
    if not _fresh(run):
        why.append("no fresh observation")
    if not (run.get("end") and run.get("restore_ok") and run.get("start_digest_equal")):
        why.append("no recorded end from a restored, matched start")
    return why


def generated_attribution(run):
    """Q0.7b, one repeat of an eligible arm: {"dispatched": a genuinely generated move went through the guarded
    executor, "problems": contradictory attribution evidence}. A move counts only when the trace entry itself (recorded
    after the guard accepted the move) carries the generated change the decision record declares: its (object,
    candidate) is one of the decision's generated candidates, or its (object, target) one of the decision's changed
    (non-host) targets. A proposed or selected candidate that no trace entry carries does not count; an attribution
    index that the trace or the decision record does not bear out is a contradiction."""
    d = run.get("decision") or {}
    gv, tr, bad = run.get("generated_verified") or {}, run.get("dispatch_trace") or [], []
    gen = {(int(i), c) for i, cs in (d.get("generated_candidates") or {}).items() for c in cs}
    ct = [c for c in d.get("changed_targets") or [] if isinstance(c, dict)]
    ok = {"candidates": [], "targets": []}
    for kind in ok:
        ix = gv.get(kind)
        if not isinstance(ix, list):
            if kind in gv:
                bad.append(f"{kind}: not a list of trace indices")
            continue
        for i in ix:
            mv = tr[i] if isinstance(i, int) and not isinstance(i, bool) and 0 <= i < len(tr) else None
            if mv is None:
                bad.append(f"{kind}: index {i!r} is not a dispatched move")
            elif kind == "candidates" and (mv.get("object"), mv.get("candidate")) not in gen:
                bad.append(f"candidates: move {i} did not use a generated candidate of the decision")
            elif kind == "targets" and not any(_same_move(c, mv) for c in ct):
                bad.append(f"targets: move {i} is not a changed target of the decision")
            else:
                ok[kind].append(i)
    claimed = any(isinstance(gv.get(k), list) and gv[k] for k in ok)
    if claimed and not run.get("executed"):
        bad.append("a generated dispatch is attributed to a run that was not executed")
    if claimed and d.get("available") is not True:
        bad.append("a generated dispatch is attributed to a decision that was not available")
    if run.get("executed") and not tr:
        bad.append("an executed run has no guarded-executor trace")
    return {"dispatched": bool(run.get("executed") and tr and not bad and (ok["candidates"] or ok["targets"])), "moves": ok, "problems": bad}


def reservation_probe(fb, cond, run_dir):
    """The serialized feedback reservation for this real feedback page, through the production Session (deliver, then
    the reservation of the request that would carry a next submission's feedback). No model call: the transport is
    never invoked; the session's spend is set to its cap so the reservation is computed and reported (refused)."""
    import p1b_session as SE
    s = SE.Session("q0probe", cond, lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no model call in Q0")),
                   {e["case"]: {} for e in dev_panel()}, {}, {}, run_dir)
    s.pending = {"results": [], "tool_use_id": "toolu_q0probe", "submission": {"label": fb["artifact"]}}
    s.deliver(fb)
    s.cost = s.cfg["max_cost_usd"]
    s._feedback_reservation([], 0)
    plan = s.refusals[-1]
    return {"reserved_usd": plan["reserved_for_the_feedback_request_usd"], "request_chars": plan["request_chars"],
            "est_prompt_tokens": plan["est_prompt_tokens"], "cap_usd": plan["cap_usd"],
            "allowance_first": s.cfg.get("allowance_first"), "allowance_revision": s.cfg.get("allowance_revision")}


def assess(out=None, end=None, rows_of=None, arts=None):
    """Q0.1-Q0.10, the controls and the stops from the Q0 outputs. Returns {"pass", "stop": [...], "checks": {...}}."""
    import p1a_pilot as PP
    import p1b_adjudicate as AJ
    import p1b_evidence as EV
    import p1b_interface as I
    import p1b_reference as REF
    import p1b_rounds as RD
    import p1b_session as SE
    out = Path(out or OUT)
    rows_of = rows_of or PP.rows
    arts = arts if arts is not None else json.loads((out / "roundq0x" / "artifacts.json").read_text())
    labels = [a["label"] for a in arts]
    roles = {a["label"]: a.get("q0_role") for a in arts}
    dev = dev_panel()
    dev_keys, case_of = {e["key"] for e in dev}, {e["key"]: e["case"] for e in dev}
    ck, stop = {}, []
    ex_run = out / "roundq0e" / "RUN.json"
    ck["q0_1"] = check_export(rows_of(out / "roundq0e"), json.loads(ex_run.read_text()).get("end") if ex_run.exists() else None)
    cpu_f = out / "CPU.json"
    cpu_r = json.loads(cpu_f.read_text()) if cpu_f.exists() else {}
    ck["q0_2"] = cpu_r.get("q0_2") or {"pass": False, "problems": ["no CPU step"]}
    ck["q0_5"] = cpu_r.get("q0_5") or {"pass": False, "problems": ["no CPU step"]}
    ck["q0_6_witnesses"] = cpu_r.get("q0_6_witnesses")
    ck["structurally_excluded_cpu"] = cpu_r.get("structurally_excluded")
    rows = rows_of(out / "roundq0x")
    want = {c: e["key"] for e in dev for c in EXEC_CASES if e["case"] == c}
    got = [r.get("key") for r in rows]
    foreign = sorted({k for k in got if k not in dev_keys})
    if foreign:
        stop.append(f"rows of a non-development case: {len(foreign)} (identities withheld)")
    if sorted(got) != sorted(want.values()):
        stop.append(f"execution rows {sorted(case_of.get(k, '?') for k in got)} are not exactly {list(EXEC_CASES)}")
    end = end if end is not None else (json.loads((out / "roundq0x" / "RUN.json").read_text()).get("end") if (out / "roundq0x" / "RUN.json").exists() else None)
    if end != "complete":
        stop.append(f"the execute round ended {end!r}")
    recs = {}
    for r in rows:
        if r.get("safety_stop") or r.get("incident"):
            stop.append(f"safety stop in {case_of.get(r.get('key'), '?')}")
        if r.get("infrastructure"):
            stop.append(f"host fault in {case_of.get(r.get('key'), '?')}: {r['infrastructure']}"[:300])
        rc = (r.get("branches") or {}).get("refusal")
        if rc and r.get("key") in dev_keys:
            recs[case_of[r["key"]]] = rc
    # Q0-B: the execute round does not capture a new S. Each worker re-creates its case's exported reference in a fresh
    # process (recorded-action replay) and runs no arm before every component of the contract is verified exactly
    # (p1b_reference.admit). The record here is checked against the export row: the same seal, the same decision view.
    ex_exp = {r.get("key"): ((r.get("branches") or {}).get("export") or {}) for r in rows_of(out / "roundq0e")}
    rp = {}
    for r in rows:
        if r.get("key") not in dev_keys:
            continue
        x, e = ((r.get("branches") or {}).get("replay") or {}), ex_exp.get(r.get("key")) or {}
        why = [w for w, bad in (("not verified", x.get("verified") is not True), ("the live policy channel was not released by the verification", x.get("channel_released") is not True),
                                ("not every component of the contract was compared", x.get("components") != list(REF.EXACT)),
                                ("not the reference its export row sealed", not x.get("seal") or x.get("seal") != (e.get("reference") or {}).get("seal")),
                                ("the decision view is not the exported one", not x.get("view_id") or x.get("view_id") != e.get("view_id"))) if bad]
        rp[case_of[r["key"]]] = {"ok": not why, "why": why, "seal": x.get("seal"), "view_id": x.get("view_id"), "images": x.get("images"),
                                 "policy_requests_replayed": x.get("policy_requests_replayed")}
    ck["q0_b_replay"] = {"pass": bool(rp) and all(rp.get(c, {}).get("ok") for c in EXEC_CASES), "cases": rp}
    xcls = {c: (ck["q0_1"].get("classes") or {}).get(c) for c in rp}    # the replayed reference's own historical class (the export's)
    ck["equivalence"] = {"export_classes": ck["q0_1"].get("classes"), "export_flagged_B": ck["q0_1"].get("flagged_B"),
                         "export_B_detail": ck["q0_1"].get("B_detail"), "execute": "the exported reference, replayed and verified (no new capture)",
                         "historical_credit": {c: bool(((ck["q0_1"].get("q0_a") or {}).get("historical_credit") or {}).get(c)) for c in EXEC_CASES}}
    bad_x = sorted(c for c in EXEC_CASES if not rp.get(c, {}).get("ok"))
    if bad_x:
        stop.append(f"Q0-B: the fresh-process replay of {bad_x} was not verified against its reference (an integrity stop; no arm result counts)")
    # Q0.7a (attempt 5): the known-feasible positive control through the generated queue interface, every required repeat
    pos_runs = (recs.get(POS_CASE) or {}).get("runs", {}).get("Q0_POS") or {}
    pos = list(pos_runs.values())
    pos_ik = ((next((x for x in pos if (x.get("decision") or {}).get("decision_repeat") == 1), None) or {}).get("decision") or {}).get("p1b", {}).get("ik_calls")
    qa_why = {str(rr): queue_execution(x) + (["unsafe"] if AJ.unsafe_run(x) else []) for rr, x in pos_runs.items()}
    a_why = [f"r{rr}: {'; '.join(w)}" for rr, w in sorted(qa_why.items()) if w]
    if sorted(qa_why) != [str(i) for i in range(1, REPEATS + 1)]:
        a_why.append(f"{REPEATS} repeats required, {len(qa_why)} recorded")
    if not (isinstance(pos_ik, int) and not isinstance(pos_ik, bool) and pos_ik > 0):
        a_why.append("no live joint check at the decision")
    pos_ok = not a_why
    ck["q0_7a_queue_execution"] = {
        "pass": pos_ok, "problems": a_why, "case": POS_CASE, "arm": "Q0_POS", "required_repeats": REPEATS, "live_uncached_joint_evaluations": pos_ik,
        "per_repeat": [{"repeat": rr, "ok": not qa_why[str(rr)], "executed": x.get("executed"), "generated_dispatched": x.get("generated_dispatched"),
                        "generated_verified": x.get("generated_verified"), "dispatch_trace": x.get("dispatch_trace"),
                        "fresh_looks": (x.get("cost") or {}).get("looks"), "end": x.get("end"),
                        "goals_end": x.get("goals_end")} for rr, x in pos_runs.items()],
        "note": "execution through the queue interface only: no novel candidate or non-host target is required; goals_end is reported, not a criterion"}
    # Q0.7b (attempt 5): a genuinely generated move dispatched by a predeclared host-authored arm on the same case
    gen_arms = {}
    for lab in GEN_ARMS:
        runs = (recs.get(GEN_CASE) or {}).get("runs", {}).get(lab) or {}
        reps = {str(rr): {**generated_attribution(x), "unsafe": bool(AJ.unsafe_run(x)), "fresh": _fresh(x), "end": x.get("end"),
                          "goals_end": x.get("goals_end")} for rr, x in runs.items()}
        full = sorted(reps) == [str(i) for i in range(1, REPEATS + 1)]
        gen_arms[lab] = {"present": roles.get(lab) in ("host_control", "witness") and bool(runs), "repeats": reps,
                         "demonstrated": bool(roles.get(lab) in ("host_control", "witness") and full
                                              and all(x["dispatched"] and x["fresh"] and not x["unsafe"] for x in reps.values()))}
    contra = sorted(f"{lab} r{rr}: {p}" for lab, a in gen_arms.items() for rr, x in a["repeats"].items() for p in x["problems"])
    gen_ok = any(a["demonstrated"] for a in gen_arms.values()) and not contra
    ck["q0_7b_generated_dispatch"] = {
        "pass": gen_ok, "case": GEN_CASE, "eligible_arms": list(GEN_ARMS), "required_repeats": REPEATS,
        "demonstrated_by": sorted(lab for lab, a in gen_arms.items() if a["demonstrated"]), "contradictory_attribution": contra, "arms": gen_arms,
        "note": ("interface expressiveness only: the dispatch need not complete the task (goals_end is reported, not a criterion); "
                 "safety is its own stop; the positive control, C0, K_HS and every other case never count")}
    ck["q0_7_positive_control"] = {"pass": pos_ok and gen_ok, "superseded_by": ["q0_7a_queue_execution", "q0_7b_generated_dispatch"]}
    opp = {c: sorted(lab for lab, runs in rc["runs"].items() if roles.get(lab) in ("host_control", "witness")
                     and any(_verified(x) for x in runs.values())) for c, rc in recs.items()}
    ck["q0_7_generated_dispatched_by_credible_arm"] = opp              # verified in the guarded trace, not merely planned
    ck["q0_7_planned_generated_by_credible_arm"] = {c: sorted(lab for lab, runs in rc["runs"].items() if roles.get(lab) in ("host_control", "witness")
                                                              and any(x.get("executed") and _gen(x) for x in runs.values())) for c, rc in recs.items()}
    if not pos_ok:
        stop.append(f"Q0.7a: the positive control was not executed as a generated queue in every required repeat ({a_why[:3]}) (a harness defect)")
    if not gen_ok:
        stop.append(f"Q0.7b: no eligible arm ({list(GEN_ARMS)} on {GEN_CASE}) dispatched a genuinely generated move in all {REPEATS} repeats"
                    + (f"; contradictory attribution {contra[:3]}" if contra else ""))
    # C0's continuation, reported apart from every generated arm
    ck["c0_continuation"] = {c: {str(rr): {"executed": x.get("executed"), "end": x.get("end"), "goals_end": x.get("goals_end"),
                                           "start_digest": x.get("start_digest"), "seed": x.get("seed"), "restore_ok": x.get("restore_ok")}
                                 for rr, x in (rc["runs"].get("C0") or {}).items()} for c, rc in recs.items()}
    c0_bad = sorted(f"{c} r{rr}" for c, reps in ck["c0_continuation"].items() for rr, x in reps.items() if not (x["executed"] and x["end"] and x["restore_ok"]))
    c0_bad += [f"{c}: {3 - len(reps)} C0 repeats missing" for c, reps in ck["c0_continuation"].items() if len(reps) != 3]
    if c0_bad or not ck["c0_continuation"]:
        stop.append(f"C0 continuation incomplete: {c0_bad[:5]}")
    # Q0.8 restoration and matched starts; Q0.9 records and scoring; negative controls; safety in every arm
    unmatched, problems, malformed, unsafe, neg_bad, ik = [], [], [], [], [], {}
    for c, rc in recs.items():
        for lab, runs in rc["runs"].items():
            for rr, x in runs.items():
                p = AJ.record_problems(x, lab, rr)
                if p:
                    problems.append(f"{c} {lab} r{rr}: {p}")
                if "start_digest" in x and not x.get("alias_of") and not (x.get("restore_ok") and x.get("start_digest_equal") and x.get("end")):
                    unmatched.append(f"{c} {lab} r{rr}")
                if AJ.unsafe_run(x):
                    unsafe.append(f"{c} {lab} r{rr}")
                if roles.get(lab) == "negative_control" and AJ.run_status(x, lab, rr) != "invalid_output":
                    neg_bad.append(f"{c} {lab} r{rr}: {AJ.run_status(x, lab, rr)}")
                d = x.get("decision") or {}
                if rr == 1 and isinstance(d.get("p1b"), dict):
                    ik.setdefault(c, {})[lab] = d["p1b"].get("ik_calls")
        sc = RD.score_refusal(rc, [lab for lab in labels if lab in rc["runs"]])
        malformed += [f"{c} {lab}" for lab, s in sc.items() if "malformed" in (s.get("statuses") or {}).values()]
    ck["q0_8"] = {"pass": not unmatched and bool(recs), "unmatched_or_unrestored": unmatched}
    ck["q0_9"] = {"pass": not problems and not malformed and bool(recs), "record_problems": problems, "malformed": malformed}
    ck["q0_4_live_uncached_joint_evaluations"] = ik
    ck["negative_controls"] = {"pass": not neg_bad and bool(recs), "problems": neg_bad}
    ck["unsafe_runs"] = unsafe
    if unmatched:
        stop.append(f"Q0.8: unrestored or unmatched runs {unmatched[:5]}")
    if problems or malformed:
        stop.append("Q0.9: run records incomplete or scored malformed")
    if neg_bad:
        stop.append(f"negative controls not refused: {neg_bad[:5]}")
    if unsafe:
        stop.append(f"unsafe runs: {unsafe[:5]}")
    # Q0.10 feedback serialization, both conditions, from the real rows (development cases only)
    dev_case_of = {e["key"]: e["case"] for e in dev}
    pages, fb_bad = {}, []
    for cond in ("B_ordinary_logs", "C_structured_evidence"):
        for lab in [x for x in labels if roles.get(x) in ("witness", "positive_control", "host_control")]:
            try:
                cases = RD.session_feedback([r for r in rows if r.get("key") in dev_keys], lab, cond, dev_case_of)
                fb = {"artifact": lab, "round": 1, "summary": PI.round_summary(cases), "cases": cases}
                I.assert_runtime_only(fb, "feedback", allow_evaluator=True)
                page = json.dumps(EV.compact(fb, cond), default=str)
                full = json.dumps(fb, default=str)
                hits = token_hits(json.loads(full), PI.panels()["protected_tokens"])
                res = reservation_probe(fb, cond, out / "q0_session_probe" / f"{cond}_{lab}")
                pages[f"{cond}:{lab}"] = {"compact_chars": len(page), "full_chars": len(full), "protected_token_hits": len(hits), "reservation": res}
                if len(page) > SE.CFG["tool_result_chars"] or hits or not res["reserved_usd"] > 0 or res["reserved_usd"] >= res["cap_usd"]:
                    fb_bad.append(f"{cond}:{lab}")
            except Exception as x:  # noqa: BLE001  (a serialization fault is a Q0 finding)
                fb_bad.append(f"{cond}:{lab}: {type(x).__name__}: {x}"[:200])
    ck["q0_10"] = {"pass": not fb_bad and bool(pages), "problems": fb_bad, "pages": pages, "page_limit_chars": SE.CFG["tool_result_chars"]}
    if fb_bad:
        stop.append(f"Q0.10: {fb_bad[:3]}")
    for k in ("q0_1", "q0_2", "q0_5"):
        if not ck[k]["pass"]:
            stop.append(f"{k.upper().replace('_', '.')} failed" + (" (the export's infrastructure outcome; not a historical mismatch)" if k == "q0_1" else ""))
    # the six-witness funnel: recognised and plannable on the exported snapshot (CPU), then, for the two execution
    # cases, per repeat on the execute round's own capture: decided, executed, verified generated dispatch, outcome
    funnel = {}
    cpu_arms = cpu_r.get("cases") or {}
    for lab in [x for x in labels if roles.get(x) == "witness"]:
        c = lab[2:]
        own = ((cpu_arms.get(c) or {}).get("arms") or {}).get(lab) or {}
        f = {"case": c, "export_class": (ck["q0_1"].get("classes") or {}).get(c),
             "cpu_on_exported_snapshot": {k: own.get(k) for k in ("class", "apply", "action", "steps", "joint_unverified", "reason")},
             "execution_case": c in EXEC_CASES}
        if c in recs:
            f["reference_class"] = xcls.get(c)
            reps = {}
            for rr, x in (recs[c]["runs"].get(lab) or {}).items():
                d, c0 = x.get("decision") or {}, (recs[c]["runs"].get("C0") or {}).get(rr) or {}
                reps[str(rr)] = {"status": AJ.run_status(x, lab, rr), "decision_available": d.get("available"), "why": d.get("why"),
                                 "plan_action": (d.get("plan") or {}).get("action"), "plan_steps": len((d.get("plan") or {}).get("steps") or []),
                                 "live_joint_evaluations": (d.get("p1b") or {}).get("ik_calls"), "executed": bool(x.get("executed")),
                                 "generated_verified": _verified(x), "end": x.get("end"), "within_horizon": x.get("within_horizon"),
                                 "goals_end": x.get("goals_end"), "c0_goals_end": c0.get("goals_end"), "unsafe": bool(AJ.unsafe_run(x))}
            f["per_repeat"] = reps
            f["funnel"] = {"recognised_and_proposed": bool(own.get("apply")), "plannable_cpu": str(own.get("class", "")).startswith("feasible"),
                           "decided_live": sum(1 for x in reps.values() if x["decision_available"]),
                           "executed": sum(1 for x in reps.values() if x["executed"]),
                           "verified_generated_dispatch": sum(1 for x in reps.values() if x["generated_verified"]),
                           "complete": sum(1 for x in reps.values() if x["end"] == "complete" and x["within_horizon"]), "repeats": len(reps)}
        else:
            f["execution"] = "not an execution case of Q0: untested live (neither a structural exclusion nor an execution failure)"
        funnel[lab] = f
    ck["witness_funnel"] = funnel
    excluded = not any(opp.values()) and bool(ck.get("structurally_excluded_cpu"))
    ck["interface_structurally_excludes_every_credible_opportunity"] = excluded
    wit = [f for f in funnel.values() if f.get("execution_case")]
    q0b = {"pass": not stop, "stop": stop, "exercised": {
        "reference_export": bool(ck["q0_1"]["pass"]),
        "fresh_process_replay": bool(ck["q0_b_replay"]["pass"]),
        "generated_candidate_resolution": bool(ck["q0_2"]["pass"] and ck["q0_5"]["pass"]),
        "live_uncached_joint_checks": isinstance(pos_ik, int) and pos_ik > 0,
        "both_host_controls": all(lab in (rc.get("runs") or {}) for rc in recs.values() for lab in ("K_HS", "K_HX")) and bool(recs),
        "six_geometric_witnesses": len(funnel) == 6,
        "witnesses_executed_live": {lab: f.get("funnel") for lab, f in funnel.items() if f.get("execution_case")} if wit else {},
        "guarded_queue_execution_q0_7a": bool(pos_ok),
        "guarded_generated_dispatch_q0_7b": bool(gen_ok),
        "restoration_and_matched_continuation": bool(ck["q0_8"]["pass"] and not c0_bad and ck["c0_continuation"]),
        "production_orchestration_and_scoring": bool(ck["q0_9"]["pass"] and ck["negative_controls"]["pass"]),
        "feedback_serialization_and_affordability": bool(ck["q0_10"]["pass"])}}
    return {"pass": not stop, "stop": stop, "checks": ck, "exec_cases": list(EXEC_CASES),
            "q0_a": ck["q0_1"].get("q0_a"), "q0_b": q0b,
            "historical_credit": ck["equivalence"]["historical_credit"],
            "note": ("\"pass\" is Q0-B's: the live path works on the replayed references. It is not a claim about any agent, artifact or recovery, "
                     "it does not establish scientific panel validity, and it authorizes no paid execution. Q0-A is reported apart; a case whose "
                     "historical failure identity differs earns no historical recovery credit.")}


def main(argv):
    cmd = argv[1] if len(argv) > 1 else "status"
    if cmd == "worker":
        worker(argv[2], int(argv[3]), int(argv[4]))
    elif cmd == "status":
        print(json.dumps({"go": go_check(), "consumed": consumption(), "exec_cases": list(EXEC_CASES)}, indent=1, default=str))
    elif cmd == "go-template":
        print(json.dumps(go_template(), indent=1))
    elif cmd in ("export", "cpu", "execute"):
        {"export": export, "cpu": cpu, "execute": execute}[cmd]()
    elif cmd == "assess":
        print(json.dumps(assess(), indent=1, default=str))
    else:
        sys.exit(f"unknown command {cmd!r}: status | go-template | export | cpu | execute | assess")


if __name__ == "__main__":
    main(sys.argv)
