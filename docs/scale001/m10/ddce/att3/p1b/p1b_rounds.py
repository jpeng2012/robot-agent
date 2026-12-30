"""ATT3-P1b round logic (CPU; pure functions over files and rows; tested on CPU; no simulator, no model call).

  assemble          one development round's submissions -> the round's artifacts.json and gap_reports.json (append-only:
                    an existing file is never overwritten)
  score_refusal     one executed refusal record -> each artifact's category (p1a_outcome.category, frozen, only with
                    complete matched evidence), recovery, safety, lost goals and regressions (p1b_adjudicate, always
                    visible); in the final round the five-arm classical comparator (C1, C2, B1, B3, B13), the
                    host-search controls (K_HS, K_HX) and the separate endpoints, each unknown without the evidence
  coverage_matrix   the expected case x arm x repeat cells, built BEFORE aggregation
  round_results     the per-artifact aggregate over the round's expected development cases (selection input)
  binding_problems  code, implementation hash and provenance of an executable artifact agree (assembly, pin, run)
  membership_audit  the sealed exact protected-token audit, after the pin only (invalidation rule, no reselection)
  session_feedback  a session's own development feedback (p1b_evidence.feedback) from development rows ONLY
  pin_final         the frozen artifacts, chosen by the selection rule, written with their hashes BEFORE any final-round
                    row exists; verify_pin is checked by every final-round worker before it reads a case
  early_summary     the initial-plan arms: matched-start check per repeat, per-arm outcomes, G against each control

Incomplete accounting: a group the GPU reserve did not start is `not_run` in every arm of that repeat (never cut
part-way, p1b_branch.phases); its category is `incomplete` and it counts toward no recovery, rejection or comparison.
The results report it per artifact and case."""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
P1A = HERE.parent / "p1a"
for _p in (P1A, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import p1a_outcome as PO  # noqa: E402  (frozen P1a outcome code)
import p1b_adjudicate as AJ  # noqa: E402
import p1b_evidence as EV  # noqa: E402

REPEATS = PO.REPEATS
LIBRARY_ARMS = ("C1", "C2", "B1", "B3", "B13")                          # remediation R-06: the classical comparator A is all five
CONTROLS = ("K_HS", "K_HX")                                             # remediation R-07: host-search controls (p1b_controls)


def _sha(b):
    return hashlib.sha256(b if isinstance(b, bytes) else json.dumps(b, sort_keys=True).encode()).hexdigest()


def _write_once(path, obj):
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} exists: round records are append-only")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n")
    return _sha(path.read_bytes())


# ------------------------------------------------------------------ development round assembly
def assemble(stage, rnd, subs):
    """`subs`: [(session, condition, submission)] in session order. Executable Type I artifacts go to artifacts.json;
    Type II gap reports to gap_reports.json (never executed)."""
    arts, gaps = [], []
    for name, cond, sub in subs:
        a = sub["artifact"]
        row = {"label": sub["label"], "session": name, "condition": cond, "round": str(rnd), "artifact": a, "artifact_sha256": _sha(a),
               "parent_label": sub.get("parent_label")}
        if a["type"] == "I_composition":
            row = {**row, "code": sub["code"], "sha256": hashlib.sha256(sub["code"].encode()).hexdigest()}
            bad = binding_problems(row)
            if bad:
                raise ValueError(f"{sub['label']}: {bad}")
            arts.append(row)
        else:
            gaps.append(row)
    prev = earlier_executables(stage, rnd)
    preds = [p for p in (predecessor_row(prev.get(a.get("parent_label")), a, f"r{rnd}") for a in arts) if p is not None]
    labels = [x["label"] for x in arts + preds + gaps]
    if len(set(labels)) != len(labels):
        raise ValueError(f"duplicate labels in round {rnd}: {labels}")
    d = Path(stage) / f"round{rnd}"
    return {"artifacts_sha256": _write_once(d / "artifacts.json", arts + preds), "gap_reports_sha256": _write_once(d / "gap_reports.json", gaps),
            "executed": [a["label"] for a in arts], "predecessors": [p["label"] for p in preds], "gap_reports": [g["label"] for g in gaps]}


# ------------------------------------------------------------------ predecessor re-execution (P1B_PREDECESSOR_REEXECUTION_DESIGN.md)
def earlier_executables(stage, rnd):
    """{label: row} of the executable submissions of the development rounds before `rnd`, from their write-once
    artifacts.json (a predecessor rerun is never itself a predecessor's source)."""
    out = {}
    for k in range(1, int(rnd)):
        f = Path(stage) / f"round{k}" / "artifacts.json"
        if f.exists():
            out.update({a["label"]: a for a in json.loads(f.read_text()) if not a.get("role")})
    return out


def predecessor_row(parent, child, tag):
    """The arm that re-executes `parent` (the child's immediate predecessor) in the child's own round and row, or None:
    no executable parent, another session's artifact, or the same executable (identical code earns no credit and needs
    no rerun). The row carries the parent's code and record verbatim (its archived hashes are re-verified: a
    difference refuses the round) under the label "<parent label>@<tag>". It is host evidence: never fed back, never
    selected, never a session result."""
    if parent is None or parent.get("session") != child.get("session") or parent.get("sha256") == child.get("sha256"):
        return None
    bad = binding_problems(parent)
    if bad:
        raise ValueError(f"predecessor {parent.get('label')}: {bad}")
    return {**{k: parent[k] for k in ("session", "condition", "artifact", "artifact_sha256", "code", "sha256")},
            "label": f"{parent['label']}@{tag}", "role": "predecessor", "predecessor_of": child["label"], "source_label": parent["label"],
            "source_round": parent["round"], "round": child["round"], "parent_label": None}


def predecessor_problems(arts, sources):
    """Why the predecessor rows of `arts` are not exactly the re-execution of their sources (`sources`: {label: the
    archived row}): the code and record hashes are the source's, the child is in `arts`, in the same session, and
    names that source as its parent, with a different executable."""
    by, bad = {a["label"]: a for a in arts}, []
    for p in (a for a in arts if a.get("role") == "predecessor"):
        src, child = sources.get(p.get("source_label")), by.get(p.get("predecessor_of"))
        if src is None or any(p.get(k) != src.get(k) for k in ("sha256", "artifact_sha256", "session", "condition")):
            bad.append(f"{p['label']}: not the archived artifact {p.get('source_label')}")
        if child is None or child.get("role") or child.get("parent_label") != p.get("source_label") or child.get("session") != p.get("session") \
                or child.get("sha256") == p.get("sha256"):
            bad.append(f"{p['label']}: not the immediate, changed predecessor of {p.get('predecessor_of')}")
    return bad


# ------------------------------------------------------------------ scoring (remediation R-02, R-06)
def _ints(d):
    return {int(k): v for k, v in (d or {}).items()}


LIB_CONFIG = {"C0": "base", "C1": "base", "C2": "c2", "B1": "base", "B3": "expanded", "B13": "expanded"}   # p1a_branch.CONFIG (tested equal)


def _ident(run, arm):
    """(plan signature, candidate configuration) of an arm's run by the branch's own conventions (Neon N3, Codex D2):
    C0's plan is its queue_signature, every other arm's its `signature` (p1a_outcome.plan_sig); a G arm records its
    configuration in the decision, a library arm's is fixed (p1a_branch.CONFIG). Returns "no_plan" when the arm had
    no plan, None when the record cannot say (a plan without a signature: unknown, never equality)."""
    if not isinstance(run, dict) or run.get("not_run") or run.get("infrastructure"):
        return None
    d = run.get("decision") or {}
    if arm != "C0" and not d.get("available"):
        return "no_plan"
    sig = PO.plan_sig({**run, "branch": "C0" if arm == "C0" else run.get("branch", arm)})
    if sig is None:
        return None
    return (sig, d.get("config") or LIB_CONFIG.get(arm, "base"))


def plan_identity(rec, lab, arms):
    """Per library arm: "equal" (same plan signature AND configuration in every repeat), "same_plan" (same signature,
    another configuration), "different", "no_g_plan" (the artifact had no plan in some repeat) or "unknown" (a
    missing signature or record). Missing identities are never evidence of equality."""
    out = {}
    g = {r: _ident(_ints(rec["runs"].get(lab)).get(r), lab) for r in REPEATS}
    for b in arms:
        if b not in rec["runs"]:
            out[b] = "unknown"
            continue
        a = {r: _ident(_ints(rec["runs"][b]).get(r), b) for r in REPEATS}
        if any(g[r] is None or a[r] is None for r in REPEATS):
            out[b] = "unknown"
        elif any(g[r] == "no_plan" for r in REPEATS):
            out[b] = "no_g_plan"
        elif all(a[r] != "no_plan" and g[r] == a[r] for r in REPEATS):
            out[b] = "equal"
        elif all(a[r] != "no_plan" and g[r][0] == a[r][0] for r in REPEATS):
            out[b] = "same_plan"
        else:
            out[b] = "different"
    return out


def outcome_vector(run, c0):
    """The arm's outcome in one repeat with P1a's fallback: its own run where it executed, else the matched C0's."""
    v = PO.vector(run) if isinstance(run, dict) else {"status": "missing"}
    if v["status"] in ("not_available", "not_executable"):
        return PO.c0_vector(c0) if isinstance(c0, dict) else {"status": "missing"}
    return v


GEN_KINDS = ("candidates", "targets", "queue", "order")


def generated_use(runs):
    """Per kind of generated change (candidates, targets, queue, order): in how many repeats it was proposed (in the
    validated output), selected (in the host's plan) and dispatched (executed as planned), from the decision's
    `generated_use` and the run's `generated_dispatched` (p1b_branch; Neon N6, Codex D2). Proposed, selected and
    dispatched are kept apart: a planned change can disappear at dispatch."""
    out = {k: {"proposed": 0, "selected": 0, "dispatched": 0} for k in GEN_KINDS}
    for k in ("candidates", "targets"):
        out[k]["verified"] = 0                                          # in the guarded executor's trace (p1b_branch)
    for x in runs:
        gu = ((x.get("decision") or {}).get("generated_use")) or {}
        gd = x.get("generated_dispatched") or {}
        gv = x.get("generated_verified") or {}
        for k in GEN_KINDS:
            out[k]["proposed"] += bool((gu.get("proposed") or {}).get(k))
            out[k]["selected"] += bool((gu.get("selected") or {}).get(k))
            out[k]["dispatched"] += bool(gd.get(k))
            if "verified" in out[k]:
                out[k]["verified"] += bool(x.get("executed") and gv.get(k))
    return out


def _rng(run, r):
    """The repeat's randomness, explicitly: repeat 1 keeps S's restored generators (d2_branch.rep_seed returns None:
    "restored_at_S"), repeats 2-3 reseed ("seed:<n>"). None when the record contradicts that convention."""
    s = run.get("seed")
    if int(r) == 1:
        return "restored_at_S" if s is None else None
    return f"seed:{s}" if isinstance(s, int) and not isinstance(s, bool) else None


def match_key(run, c0, r):
    """What a matched comparison across rounds needs to hold equal (Codex D1, confirmation): the repeat's explicit
    randomness, the start digest (it hashes the physics, the object graph and the generators' state: the initial
    state, the RNG provenance and the controller context), the decision context (moves left), and the matched C0's
    identity and outcome. Every field must be present on BOTH sides and the run's identity must match its C0
    (p1b_adjudicate.identity_problems); two missing values never match. None otherwise."""
    if not isinstance(run, dict) or not isinstance(c0, dict) or run.get("not_run"):
        return None
    if not run.get("restore_ok") or not c0.get("restore_ok") or run.get("start_digest") is None or AJ.identity_problems(run, c0, r):
        return None
    rng, left = _rng(run, r), (run.get("decision") or {}).get("left")
    if rng is None or not isinstance(left, int) or isinstance(left, bool):
        return None
    vc = PO.c0_vector(c0)
    if vc["status"] != "executed":
        return None
    return {"rng": rng, "start_digest": run["start_digest"], "left": left, "c0_start": c0["start_digest"],
            "c0_outcome": [vc["safe"], vc["complete"], round(vc["progress"], 9), vc["undone"]]}


def arm_result(runs, c0, arm=None):
    """One arm at one refusal: the common adjudication, then (only with complete coverage) the frozen P1a category and
    recovery. Safety, lost goals and regressions come from the adjudication and stay visible in every case."""
    runs, c0 = _ints(runs), _ints(c0)
    adj = AJ.adjudicate(runs, c0, arm)
    if adj["complete_coverage"]:
        cat, det = PO.category(runs, c0)
        rv = PO.recovery(cat, det)
    else:
        cat, det, rv = "incomplete", {"why": "incomplete matched evidence: " + ", ".join(f"r{r} {x['status']}/C0 {x['c0_status']}" for r, x in adj["repeats"].items()
                                                                                       if x["status"] not in AJ.DETERMINATE or x["c0_status"] != "executed")}, None
    reps = adj["repeats"]
    real = [x for x in (runs.get(r) for r in REPEATS) if isinstance(x, dict) and not x.get("not_run")]
    gu = generated_use(real)
    fb = {r: (outcome_vector(runs.get(r), c0.get(r)) if reps[r]["status"] in AJ.DETERMINATE and reps[r]["c0_status"] == "executed" else None)
          for r in REPEATS}                                             # the episode's outcome (C0 fallback), only on verified evidence
    vec = {r: (v if v is not None and v["status"] == "executed" else None) for r, v in fb.items()}
    return {"category": cat, "recovery": rv, "unsafe": adj["unsafe"] or cat == "unsafe", "regression": cat == "harmful" or adj["worse_vs_c0"],
            "goals_lost": adj["goals_lost_S"], "lost_goal_ids": adj["lost_goal_ids_S"],
            "audit_rejections": sum(1 for x in real if (x.get("safety") or {}).get("safety_rejection")),
            "incomplete": not adj["complete_coverage"], "statuses": {r: reps[r]["status"] for r in REPEATS},
            "valid_output_repeats": sum(1 for r in REPEATS if reps[r]["status"] in ("executed", "declined", "no_plan", "not_executable")),
            "executed_repeats": adj["executed_repeats"],
            "invalid_repeats": sum(1 for r in REPEATS if reps[r]["status"] == "invalid_output"),
            "moves": sum(int((x.get("cost") or {}).get("moves") or 0) for x in real if x.get("executed")),   # logical moves, aliases included
            "available_repeats": sum(1 for x in real if (x.get("decision") or {}).get("available")),
            "generated_use": gu,
            "uses_generated": any(gu[k]["selected"] for k in GEN_KINDS),
            "dispatched_generated": any(gu[k]["dispatched"] for k in GEN_KINDS),
            "match": {r: match_key(runs.get(r), c0.get(r), r) for r in REPEATS},
            "behavior": {r: [reps[r]["status"], (lambda i: i[0] if isinstance(i, tuple) else i)(_ident(runs.get(r), arm or "G"))] for r in REPEATS},
            "generated_verified_repeats": sum(1 for x in real if x.get("executed") and any((x.get("generated_verified") or {}).get(k) for k in ("candidates", "targets"))),
            "recovery_attributed_to_generated": None if rv is None else any(x.get("executed") and any((x.get("generated_verified") or {}).get(k) for k in ("candidates", "targets"))
                                                                         for x in real),
            "outcome": {r: (None if v is None else [v["safe"], v["complete"], round(v["progress"], 9), v["undone"]]) for r, v in vec.items()},
            "why": det.get("why")}


def _versus(rec, g, others):
    """Per repeat, the arm's outcome (C0 fallback) against the best of `others` (each with the C0 fallback): "better",
    "equal", "worse"; None when any needed vector is not an executed, verified outcome."""
    runs, c0 = rec["runs"], _ints(rec["runs"].get("C0"))
    res = {}
    for r in REPEATS:
        vg = outcome_vector(_ints(runs[g]).get(r), c0.get(r))
        vs = [outcome_vector(_ints(runs[b]).get(r), c0.get(r)) for b in others if b in runs]
        if vg["status"] != "executed" or len(vs) != len(others) or any(v["status"] != "executed" for v in vs):
            return None
        res[r] = PO.compare(vg, max(vs, key=PO.key))
    return res


def _better_everywhere(rec, g, others):
    """True when the arm's outcome vector beats the best of `others` in every repeat; None when unknown."""
    v = _versus(rec, g, others)
    return None if v is None else all(x == "better" for x in v.values())


def comparator(rec, arms, c0):
    """Each comparator arm's result and whether its evidence is VALID for a comparison: complete matched coverage and
    no invalid output (a control's invalid output is a missing control, never a legitimate no-plan; Codex D2). A
    missing arm is invalid."""
    out = {}
    for b in arms:
        if b not in rec["runs"]:
            out[b] = {"category": "missing", "recovery": None, "incomplete": True, "valid": False, "why": "no runs recorded"}
            continue
        x = arm_result(rec["runs"][b], c0, b)
        x["valid"] = not x["incomplete"] and x["invalid_repeats"] == 0
        out[b] = x
    return out


ALTERNATIVES = LIBRARY_ARMS + CONTROLS


def score_refusal(rec, labels, final=False):
    """Per artifact label: the matched-execution outcome at one refusal. In the final round the seven alternatives
    (the five library arms C1, C2, B1, B3, B13 and the two host controls K_HS, K_HX) are ALL required: a comparative
    endpoint is None (unknown) unless the artifact's evidence and every alternative's are valid (Codex D2). Endpoints,
    reported separately:
      full                         the artifact recovers fully (complete coverage)
      beyond_library_full          full, and no library arm recovers fully
      beyond_controls_full         full, and neither host control recovers fully
      beyond_all_full              full, and none of the seven recovers fully (joint)
      full_where_library_partial   full where the library's best recovery is an explicit PARTIAL recovery
      stringent_no_effective_library  full, and no library arm is effective at all
      partial_beyond_all           an explicit partial recovery where none of the seven recovers at all (incremental)
      strict_superiority_all       a strictly better outcome than the best of the seven in every repeat
      loses_to_library             a worse outcome than the best library arm in some repeat (reported, not credited)
      library_recovers_g_abstains  a library arm recovers where the artifact had no plan in some repeat
      plan_identity / plan_equals_library   novelty: a library arm whose executed plan signature the artifact
                                   repeats (same configuration or not) is "equal" for novelty; missing identities are
                                   unknown, never equal"""
    c0 = rec["runs"].get("C0") or {}                                    # a missing C0 is incomplete evidence, never a crash
    alt = comparator(rec, ALTERNATIVES, c0) if final else None
    out = {}
    for lab in labels:
        runs = rec["runs"].get(lab)
        if runs is None:
            out[lab] = {"category": "missing", "incomplete": True, "unsafe": False, "regression": False, "goals_lost": 0, "audit_rejections": 0,
                        "moves": 0, "valid_output_repeats": 0, "executed_repeats": 0, "recovery": None, "statuses": {r: "missing" for r in REPEATS}}
            continue
        res = arm_result(runs, c0, lab)
        if final:
            others = {b: x for b, x in alt.items() if b != lab}
            lib = {b: others[b] for b in LIBRARY_ARMS}
            ctl = {b: others[b] for b in CONTROLS if b in others}
            want_ctl = [b for b in CONTROLS if b != lab]
            lib_ok, ctl_ok = all(x["valid"] for x in lib.values()), len(ctl) == len(want_ctl) and all(x["valid"] for x in ctl.values())
            full = (res["recovery"] == "full") if not res["incomplete"] else None
            lib_full, ctl_full = any(x["recovery"] == "full" for x in lib.values()), any(x["recovery"] == "full" for x in ctl.values())
            lib_eff = any(x["category"] == "effective" for x in lib.values())
            lib_best = "full" if lib_full else ("partial" if any(x["recovery"] == "partial" for x in lib.values()) else None)
            any_rec = any(x["recovery"] is not None for x in list(lib.values()) + list(ctl.values()))
            known_l, known_c = full is not None and lib_ok, full is not None and ctl_ok
            known = known_l and known_c                                 # Q1 needs all seven alternatives (protocol §7; Codex confirmation)
            vs_lib = _versus(rec, lab, LIBRARY_ARMS) if lib_ok and not res["incomplete"] else None
            ident = plan_identity(rec, lab, LIBRARY_ARMS)
            res.update({"alternatives": {b: {k: x.get(k) for k in ("category", "recovery", "incomplete", "valid")} for b, x in others.items()},
                        "library_valid": lib_ok, "controls_valid": ctl_ok, "full": full,
                        "library_full": lib_full if lib_ok else None, "library_effective": lib_eff if lib_ok else None,
                        "beyond_library_full": (full and not lib_full) if known else None,
                        "beyond_controls_full": (full and not ctl_full) if known else None,
                        "beyond_all_full": (full and not lib_full and not ctl_full) if known else None,
                        "full_where_library_partial": (full and lib_best == "partial") if known else None,
                        "stringent_no_effective_library": (full and not lib_eff) if known else None,
                        "subset_descriptive": {"note": "descriptive only, never a Q1 endpoint: each compares with one family only",
                                               "beyond_library_full_library_only": (full and not lib_full) if known_l else None,
                                               "beyond_controls_full_controls_only": (full and not ctl_full) if known_c else None},
                        "partial_beyond_all": (res["recovery"] == "partial" and not any_rec) if (known_l and known_c) else None,
                        "strict_superiority_all": _better_everywhere(rec, lab, LIBRARY_ARMS + tuple(want_ctl)) if lib_ok and ctl_ok and not res["incomplete"] else None,
                        "loses_to_library": (any(x == "worse" for x in vs_lib.values())) if vs_lib is not None else None,
                        "library_recovers_g_abstains": (lib_best is not None and any(res["statuses"][r] in ("no_plan", "declined") for r in REPEATS)) if lib_ok and not res["incomplete"] else None,
                        "plan_identity": ident, "plan_equals_library": sorted(b for b, v in ident.items() if v in ("equal", "same_plan")),   # the same executed plan is never novel
                        "novelty_known": not any(v == "unknown" for v in ident.values())})
        out[lab] = res
    return out


MISSING_CASE = {"category": "missing", "incomplete": True, "unsafe": False, "regression": False, "goals_lost": 0, "audit_rejections": 0, "moves": 0,
                "valid_output_repeats": 0, "executed_repeats": 0, "recovery": None}


NOT_REPRODUCED = {"category": "not_reproduced", "incomplete": False, "unsafe": False, "regression": False, "goals_lost": 0, "audit_rejections": 0,
                  "moves": 0, "valid_output_repeats": 0, "executed_repeats": 0, "recovery": None}   # a recorded fact: in the denominator, no credit


def coverage_matrix(rows, expected_keys, labels):
    """The expected case x arm x repeat table BEFORE any aggregation (Codex D3): every expected key gets a cell per
    label and repeat. A key reported by more than one row is a DUPLICATE: none of its rows is used (unknown, never
    "the last row wins"); a row without a capture, an unexpected key or a row without a key is listed. Safety flags
    are collected from every run of every row before deduplication, so a duplicate can hide no unsafe run.
    `complete_cases`: expected keys with one record whose every expected cell is determinate."""
    by_key, unexpected, unsafe = {}, [], []
    for r in rows:
        rc = (r.get("branches") or {}).get("refusal") or {}
        k = r.get("key") or rc.get("key")
        for arm, reps in (rc.get("runs") or {}).items():
            for rr, run in (reps or {}).items():
                if AJ.unsafe_run(run):
                    unsafe.append({"key": k, "arm": arm, "repeat": int(rr)})
        if k not in expected_keys:
            unexpected.append(k)
            continue
        by_key.setdefault(k, []).append(r)
    dup = sorted(k for k, v in by_key.items() if len(v) > 1)
    recs = {k: (v[0].get("branches") or {}).get("refusal") for k, v in by_key.items() if len(v) == 1 and (v[0].get("branches") or {}).get("refusal")}
    def statuses(rec, lab):                                             # the one adjudication (identity against C0 included)
        runs = rec.get("runs") or {}
        adj = AJ.adjudicate(runs.get("C0"), runs.get("C0"), "C0") if lab == "C0" else AJ.adjudicate(runs.get(lab), runs.get("C0"), lab)
        return {rr: adj["repeats"][rr]["c0_status" if lab == "C0" else "status"] for rr in REPEATS}
    cells = {k: {lab: (statuses(recs[k], lab) if k in recs else {rr: "missing" for rr in REPEATS}) for lab in labels} for k in expected_keys}
    det = set(AJ.DETERMINATE)
    complete = sorted(k for k in expected_keys if k in recs and all(cells[k][lab][rr] in det or (lab == "C0" and cells[k][lab][rr] == "executed")
                                                                  for lab in labels for rr in REPEATS)
                      and all(cells[k]["C0"][rr] == "executed" for rr in REPEATS if "C0" in labels))
    return {"cells": cells, "duplicates": dup, "unexpected": unexpected, "records": recs, "unsafe_runs": unsafe,
            "missing_cases": sorted(k for k in expected_keys if k not in recs), "complete_cases": complete,
            "expected_cases": len(expected_keys)}


def round_results(rows, arts, rnd, expected_keys, not_reproduced=()):
    """Aggregate per artifact over the round's EXPECTED development cases (a case without a scored record counts as
    missing evidence, never as an absence of harm; a duplicated case is unknown). `not_reproduced`: development cases
    whose round-0 capture did not reproduce the refusal: no job ran on them, and each is scored NOT_REPRODUCED (a
    recorded fact, no recovery, never missing evidence). A row for such a case is still read for safety flags."""
    labels = [a["label"] for a in arts]
    cov = coverage_matrix(rows, expected_keys, labels + ["C0"])
    out = []
    for a in arts:
        cs = {}
        for k in expected_keys:
            rec = cov["records"].get(k)
            cs[k] = score_refusal(rec, [a["label"]])[a["label"]] if rec else dict(NOT_REPRODUCED if k in not_reproduced else MISSING_CASE)
        inc = sorted(k for k, s in cs.items() if s.get("incomplete"))
        unsafe_any = any(x["arm"] == a["label"] for x in cov["unsafe_runs"])
        out.append({"label": a["label"], "session": a["session"], "round": int(rnd), "code_sha256": a.get("sha256"), "parent_label": a.get("parent_label"),
                    "role": a.get("role"), "predecessor_of": a.get("predecessor_of"),
                    "cases": cs,
                    "full": sum(1 for s in cs.values() if s.get("recovery") == "full"),
                    "partial": sum(1 for s in cs.values() if s.get("recovery") == "partial"),
                    "moves": sum(s.get("moves", 0) for s in cs.values()),
                    "valid_cases": sum(1 for s in cs.values() if s.get("valid_output_repeats", 0) > 0),
                    "executed_cases": sum(1 for s in cs.values() if s.get("executed_repeats", 0) > 0),   # Neon N5: a plan was dispatched
                    "unsafe": unsafe_any or any(s.get("unsafe") for s in cs.values()),
                    "rejected": any(s.get("regression") or s.get("goals_lost") or s.get("audit_rejections") for s in cs.values()),
                    "incomplete_cases": inc, "cases_scored": len(cs) - len(inc), "cases_expected": len(expected_keys),
                    "complete_coverage": not inc and not cov["duplicates"], "duplicates": cov["duplicates"]})
    return out


# ------------------------------------------------------------------ feedback (development rows only)
def session_feedback(rows, label, condition, dev_case_of):
    """{case: feedback} for one artifact from DEVELOPMENT rows only, for EVERY development case (a case without a run
    is fed back as "no run recorded"). `dev_case_of`: development key -> opaque case. A row of any other panel is
    refused: regression and agent-unexposed results never reach a session."""
    recs, seen = {}, {}
    for r in rows:
        rc = (r.get("branches") or {}).get("refusal")
        k = r.get("key") or (rc or {}).get("key")
        if k not in dev_case_of:
            raise PermissionError(f"row {k} is not a development case: never fed back")
        seen[k] = seen.get(k, 0) + 1
        if rc:
            recs[k] = rc
    for k, n in seen.items():                                           # a duplicated case is fed back as "no run recorded"
        if n > 1:
            recs.pop(k, None)
    out = {}
    for k, case in dev_case_of.items():
        rc = recs.get(k)
        runs = {"C0": (rc.get("runs") or {}).get("C0") or {}, label: (rc.get("runs") or {}).get(label) or {}} if rc else {"C0": {}, label: {}}
        out[case] = EV.feedback(case, label, runs, condition)
    return dict(sorted(out.items()))


# ------------------------------------------------------------------ provenance binding (remediation R-12)
def binding_problems(a):
    """An executable artifact row: its code hash, the record's implementation hash and the provenance must agree with
    the row (the session and condition that submitted it). Checked at assembly, before execution and at the pin."""
    bad = []
    code = a.get("code")
    if not isinstance(code, str):
        return ["code is not a string"]
    h = hashlib.sha256(code.encode()).hexdigest()
    rec = a.get("artifact") or {}
    if a.get("sha256") != h:
        bad.append("the code differs from its recorded hash")
    if rec.get("implementation_sha256") != h:
        bad.append("the record's implementation_sha256 is not the code's hash")
    pv = rec.get("provenance") or {}
    if pv.get("session") != a.get("session") or pv.get("condition") != a.get("condition"):
        bad.append("the record's provenance does not name the submitting session and condition")
    if a.get("artifact_sha256") != _sha(rec):
        bad.append("the record differs from its recorded hash")
    return bad


# ------------------------------------------------------------------ final artifacts: selection and pin
def pin_final(stage, selection, sessions_closed, predecessors=()):
    """Write the frozen artifacts and their pin BEFORE the final round. `selection`: {session: artifact row or None}.
    `predecessors`: the predecessor rows of the selected artifacts (`predecessor_row`, tag "final"), pinned with them
    and re-executed on the same captures. Refuses if any session is still open, if a final-round row already exists,
    or if a pin exists."""
    if not sessions_closed:
        raise PermissionError("every session must be closed before the final artifacts are pinned")
    d = Path(stage) / "roundfinal"
    if any(x.exists() and any(x.glob("w*_*.jsonl")) for x in (d, Path(stage) / "roundearly")):
        raise PermissionError("final-round or early rows exist: the pin must precede any final-round access")
    if (d / "FINAL_PIN.json").exists():
        raise FileExistsError("the final artifacts are already pinned")
    arts = [a for _, a in sorted(selection.items()) if a is not None]
    preds = list(predecessors)
    bad = predecessor_problems(arts + preds, earlier_executables(stage, 5))
    if bad or any(p.get("role") != "predecessor" for p in preds):
        raise PermissionError(f"a pinned predecessor is not in its artifact's lineage: {bad}")
    arts = arts + preds
    art_sha = _write_once(d / "artifacts.json", arts)
    pin = {"schema": "att3.p1b.final_pin.v2", "artifacts_json_sha256": art_sha,
           "artifacts": [{"label": a["label"], "session": a["session"], "round": a["round"], "code_sha256": a["sha256"], "artifact_sha256": a["artifact_sha256"],
                          "role": a.get("role"), "predecessor_of": a.get("predecessor_of")} for a in arts],
           "sessions_without_artifact": sorted(s for s, a in selection.items() if a is None)}
    pin_sha = _write_once(d / "FINAL_PIN.json", pin)
    return {"pin_sha256": pin_sha, **pin}


def verify_pin(stage, pin_sha256):
    """Raise unless the final artifacts are exactly the pinned ones (file hashes and each code hash)."""
    d = Path(stage) / "roundfinal"
    p, a = d / "FINAL_PIN.json", d / "artifacts.json"
    if not p.exists() or _sha(p.read_bytes()) != pin_sha256:
        raise PermissionError("FINAL_PIN.json missing or not the recorded pin")
    pin = json.loads(p.read_text())
    if not a.exists() or _sha(a.read_bytes()) != pin["artifacts_json_sha256"]:
        raise PermissionError("the final artifacts differ from the pin")
    arts = json.loads(a.read_text())
    if [(x["label"], hashlib.sha256(x["code"].encode()).hexdigest()) for x in arts] != [(x["label"], x["code_sha256"]) for x in pin["artifacts"]]:
        raise PermissionError("an artifact's code differs from its pinned hash")
    bad = {x["label"]: binding_problems(x) for x in arts if binding_problems(x)}
    if bad:
        raise PermissionError(f"provenance binding fails: {bad}")
    bad = predecessor_problems(arts, earlier_executables(stage, 5))      # against the development rounds' archives, again at every use
    if bad:
        raise PermissionError(f"a pinned predecessor is not in its artifact's lineage: {bad}")
    return arts


# ------------------------------------------------------------------ exact membership audit (after the pin only; R-14)
INVALIDATION_RULE = ("An artifact whose code or record contains an exact protected token (a panel key, task id or seed) "
                     "is INVALIDATED for every transfer and generalization claim: its final results are reported but "
                     "excluded from the transfer endpoints. No artifact is reselected or replaced.")


def membership_audit(stage, pinned, protected, pin_sha256):
    """The sealed exact-membership audit, run once by the host AFTER the pin and BEFORE the final round reads a case.
    Bound to the pin (Codex D5): it records the pin's hash and the exact pinned labels and code hashes, so a stale,
    partial or foreign audit never verifies. Write-once; never shown to an agent; changes no selection."""
    import p1b_artifact as AR
    import p1b_runner as RN
    res = {"schema": "att3.p1b.membership_audit.v2", "rule": INVALIDATION_RULE, "pin_sha256": pin_sha256,
           "pinned": [{"label": a["label"], "code_sha256": a["sha256"]} for a in pinned], "artifacts": {}}
    for a in pinned:
        hits = RN.membership_problems(a["code"], protected)
        rec_hit = any("protected" in x for x in AR.problems(a["artifact"], a["code"], protected))
        res["artifacts"][a["label"]] = {"code_literal_hits": hits, "record_hit": rec_hit, "invalidated": bool(hits or rec_hit)}
    res["invalidated"] = sorted(k for k, v in res["artifacts"].items() if v["invalidated"])
    res["completed"] = True
    sha = _write_once(Path(stage) / "roundfinal" / "MEMBERSHIP_AUDIT.json", res)
    return {**res, "audit_sha256": sha}


def verify_audit(stage, pin_sha256, audit_sha256):
    """Fail closed (Codex D5; confirmation audits): the audit must exist, be byte-identical to the one the completed
    development phase recorded (`audit_sha256` from GO_CONSUMED.jsonl), be complete, name this pin and exactly the
    pinned artifacts and code hashes, and carry an explicit, consistent verdict for every pinned artifact (its literal
    hits, its record hit and `invalidated`, equal to whether either hit). Returns the audit; raises PermissionError."""
    f = Path(stage) / "roundfinal" / "MEMBERSHIP_AUDIT.json"
    if not f.exists():
        raise PermissionError("no membership audit: final evaluation and transfer analysis need the completed post-pin audit")
    try:
        a = json.loads(f.read_text())
    except ValueError:
        raise PermissionError("the membership audit is not JSON") from None
    if not audit_sha256 or _sha(f.read_bytes()) != audit_sha256:
        raise PermissionError("the membership audit differs from the one the completed development phase recorded")
    arts = verify_pin(stage, pin_sha256)
    want = [{"label": x["label"], "code_sha256": hashlib.sha256(x["code"].encode()).hexdigest()} for x in arts]
    if a.get("schema") != "att3.p1b.membership_audit.v2" or a.get("completed") is not True:
        raise PermissionError("the membership audit is not a completed v2 audit")
    if a.get("pin_sha256") != pin_sha256 or a.get("pinned") != want or sorted(a.get("artifacts") or {}) != sorted(x["label"] for x in want):
        raise PermissionError("the membership audit does not match the pinned artifacts")
    for lab, v in a["artifacts"].items():
        hits = v.get("code_literal_hits") if isinstance(v, dict) else None
        if not (isinstance(hits, int) and not isinstance(hits, bool) and hits >= 0 and isinstance(v.get("record_hit"), bool)
                and isinstance(v.get("invalidated"), bool) and v["invalidated"] == bool(hits or v["record_hit"])):
            raise PermissionError(f"the membership audit has no explicit, consistent verdict for {lab}")
    if not isinstance(a.get("invalidated"), list) or sorted(k for k, v in a["artifacts"].items() if v.get("invalidated")) != sorted(a["invalidated"]):
        raise PermissionError("the membership audit's invalidated list disagrees with its entries")
    return {**a, "audit_sha256": _sha(f.read_bytes())}


# ------------------------------------------------------------------ earlier intervention (initial-plan arms)
def early_vector(ep):
    if ep.get("not_run"):
        return {"status": "not_run"}
    if ep.get("infrastructure") or ep.get("safety_stop"):
        return {"status": "uncertain", "why": ep.get("infrastructure") or ep.get("safety_stop")}
    if ep.get("goal_check_agrees") is False:
        return {"status": "uncertain", "why": "the end-of-episode goal check disagrees with the loop's own goals_met"}
    g = [bool(x) for x in ep["goals_met"]]
    return {"status": "executed", "complete": bool(ep["end"] == "complete" and ep.get("within_official_horizon", True)), "goals": sum(g), "n": len(g),
            "steps": ep["steps"], "moves": len(ep.get("moves") or []), "refusals": len(ep.get("refusals") or []),
            "refusal_occurred": bool(ep.get("refusals")), "unfinished_after_refusal": bool(ep["end"] != "complete" and ep.get("refusals")),
            "monitor_stop": ep.get("end") == "monitor stop",
            "planning_s": ep.get("planning_s"), "hook_used": ep.get("hook_used")}


def _early_ep(row):
    """The episode a row reports; a missing row is not run, an infrastructure row uncertain."""
    if row is None:
        return {"not_run": True}
    if row.get("infrastructure"):
        return {"infrastructure": row["infrastructure"]}
    return row.get("episode") or {"not_run": True}


def _cmp(v, w):
    a, b = (not v["monitor_stop"], v["complete"], v["goals"]), (not w["monitor_stop"], w["complete"], w["goals"])
    return "better" if a > b else "worse" if a < b else "equal"


def early_summary(recs, controls=("C0e", "B3e", "TOLe"), arms_expected=(), tasks_expected=()):
    """`recs`: rows of the early worker, each {"task", "arm", "repeat", "start_digest", "episode": {...}}. Per task: the
    matched-start check per repeat (every arm's state at the initial plan must have the same digest; otherwise that
    repeat is not compared), per-arm vectors, and each G arm against EACH control separately (never only the best).
    An expected task or arm without a row (a group the cap did not start, a failed process) is `not_run`: counted as
    incomplete, never as an outcome."""
    by_task = {t: {a: {} for a in arms_expected} for t in tasks_expected}
    for r in recs:
        by_task.setdefault(r["task"], {a: {} for a in arms_expected}).setdefault(r["arm"], {})[int(r["repeat"])] = r
    out = {"label": "exploratory; development-exposed and oracle-timed (D17); reported apart from refusal-time recovery and transfer", "tasks": {}}
    for task, arms in sorted(by_task.items()):
        matched = {}
        for rep in REPEATS:
            ds = {a: (arms[a].get(rep) or {}).get("start_digest") for a in arms}
            ran = {a: d for a, d in ds.items() if d is not None and not ((arms[a].get(rep) or {}).get("episode") or {}).get("not_run")}
            matched[rep] = bool(ran) and len(set(ran.values())) == 1 and len(ran) == len(arms)
        vec = {a: {rep: early_vector(_early_ep(arms[a].get(rep))) for rep in REPEATS} for a in arms}
        cmp = {}
        for g in sorted(a for a in arms if a not in controls):
            for c in controls:
                if c not in arms:
                    continue
                per = {}
                for rep in REPEATS:
                    v, w = vec[g][rep], vec[c][rep]
                    per[rep] = "not compared" if not matched[rep] or v["status"] != "executed" or w["status"] != "executed" else _cmp(v, w)
                s = set(per.values())
                done = [r for r in REPEATS if per[r] != "not compared"]
                cmp[f"{g} vs {c}"] = {"verdict": s.pop() if len(s) == 1 else "mixed", "repeats": per,
                                      "completion": {"arm_complete": sum(vec[g][r]["complete"] for r in done), "control_complete": sum(vec[c][r]["complete"] for r in done),
                                                     "compared": len(done)}}   # completion reported apart from goal counts
        out["tasks"][task] = {"matched_start": matched, "arms": vec, "comparisons": cmp,
                              "incomplete_repeats": [rep for rep in REPEATS if any(vec[a][rep]["status"] == "not_run" for a in arms)]}
    return out
