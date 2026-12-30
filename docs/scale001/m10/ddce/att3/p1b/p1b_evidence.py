"""ATT3-P1b evidence for the agent: conditions B (ordinary logs) and C (structured DDCE evidence and feedback).
Pure Python; reads archived P1a rows or round results; never the simulator.

Information design (protocol §4; the user's item 4):
  SHARED (B and C): the decision view (p1b_interface), the deployed episode's run-time log (an allowlist: what the
    deployed loop logs or itself reads), the deployed refusal's check table for the refused move (per candidate
    margins; run-time computable on the estimate, E0), the raw estimates of the later looks taken at S (E1), the
    existing library's recorded decisions at S (decision D16: the same underlying library decisions for B and C),
    the library and interface source, and the same tools.
  C ONLY: structure DERIVED from the shared items (binding check/part/neighbour/deficit, run-time groups, estimate
    shift of the later looks, an overview of the library decisions) and a structured feedback summary derived from
    the shared feedback. Every C-only item names its derivation in INFO_LEDGER; none is an extra observation, so C
    vs B measures structured presentation, not additional evidence.
  NEVER (either condition): simulator truth and anything computed from it (P0 classifications and mechanism labels,
    estimate errors, harness checks, true-scene replans, disturbance measurements, the offline audit), outcomes of
    other arms (future outcomes), the relaxed-bound diagnostic replan P_relax (a non-deployable computation B cannot
    reproduce: excluded so that C is a pure restructuring of B's information), human solution hints.
  FEEDBACK (both): the matched runs' run-time logs, plus the evaluator's verdict (goals satisfied at the end per
    object, complete within the horizon) for the artifact and the matched C0, under the single key
    `evaluator_verdict` (decision D11). The episode end string is mapped to its run-time part ("complete" and
    "plan executed, goals not met" are the harness's truth check: both become "plan executed")."""
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p1b_interface as I  # noqa: E402

MOVE_KEYS = ("object", "candidate", "steps", "grasped", "stop", "buffer")   # what the deployed loop reads of a move
RUNTIME_ENDS = {"complete": "plan executed", "plan executed, goals not met": "plan executed"}
CONDITIONS = ("B_ordinary_logs", "C_structured_evidence")

INFO_LEDGER = [
    # item, B, C, class, derivation of a C-only item from shared items (None: shared)
    ("objective, rules, interface documentation, library and planner source", True, True, "static", None),
    ("decision view (estimate, geometry, candidates, goals, obstacles, moves and steps left)", True, True, "E0", None),
    ("deployed episode log (plans, dispatched moves, refusals with check counts, run-time end)", True, True, "E0", None),
    ("refused-move check table (per candidate grasp/place clearance, neighbour, part, joint margin, carry)", True, True, "E0", None),
    ("later looks at S: raw estimates (3 looks and the overview view)", True, True, "E1", None),
    ("plan_check tool (deployed planner on the view; joint margins from the capture's cache)", True, True, "tool", None),
    ("library decisions at S (C1, C2, B1, B3, B13: plan steps or abstention reason, recomputed on this capture; an arm not "
     "recomputed is given as missing; never outcomes, never the archive's)", True, True, "E0",
     None),                                                             # D16: deployed-planner decisions at the exported S, both conditions
    ("binding check, part, neighbour and deficit of the best candidate", False, True, "derived", "maximum over the refused-move check table"),
    ("run-time groups (grasp/placement/joint; hand intrusion small/large; body gap)", False, True, "derived", "thresholds on the binding record"),
    ("estimate shift of the later looks against the decision estimate", False, True, "derived", "arithmetic on the shared raw looks"),
    ("library overview (which arms plan, abstain or are unavailable; their reasons grouped; moves each plan uses)", False, True, "derived",
     "counting and grouping of the shared library decisions"),
    ("per-repeat adjudication status and goals gained or lost against C0 (p1b_adjudicate.feedback_view)", True, True, "E0", None),
    ("intervention attribution per repeat (how far the artifact's own generated change got: output, proposal, selection in the "
     "plan, dispatch, and the run's end against C0), from the artifact's validated output, the host's plan and the dispatch record", True, True, "E0", None),
    ("structured feedback label (one line over the common adjudication)", False, True, "derived",
     "a fixed labelling of the shared per-repeat adjudication"),
]


def _f(x):
    return [float(v) for v in x]


# ------------------------------------------------------------------ shared items
def episode_log(ep):
    """The deployed episode's run-time log (allowlist)."""
    plans = []
    for p in ep.get("plans") or []:
        q = {k: p.get(k) for k in ("action", "reason", "max_moves", "method", "nodes")}
        q["steps"] = [{k: s[k] for k in ("object", "target", "candidate", "buffer")} for s in (p.get("steps") or [])]
        if p.get("replan"):
            q["replan_after"] = {k: p["replan"].get(k) for k in ("after_moves", "steps", "object", "max_moves", "checks")}
        plans.append(q)
    return {"end": RUNTIME_ENDS.get(ep.get("end"), ep.get("end")), "steps": ep.get("steps"), "replans": ep.get("replans"), "plans": plans,
            "moves": [{k: mv.get(k) for k in MOVE_KEYS} for mv in ep.get("moves") or []],
            "refusals": [{k: r.get(k) for k in ("after_moves", "object", "checks")} for r in ep.get("refusals") or []],
            "overview_views": [{k: v.get(k) for k in ("after_moves", "steps", "stop", "reached", "resolved")} for v in ep.get("views") or []]}


def refused_checks(e0):
    s = e0.get("slack") or {}
    return {"object": e0["object"], "target": _f(e0["target"]), "carry_margin_m": s.get("carry_m"),
            "candidates": [{"id": c["id"], "grasp_clearance_m": c["grasp_m"], "grasp_nearest": c["grasp_by"], "place_clearance_m": c["place_m"],
                            "place_nearest": c["place_by"], "joint_margin_rad": c.get("joint_rad")} for c in s.get("candidates") or []]}


def later_looks(rt):
    out = [{"look": k + 1, "returned": bool(x.get("valid")), "estimate": x.get("st"), "obstacles": x.get("obstacles")} for k, x in enumerate(rt.get("p_look") or [])]
    v = rt.get("p_view")
    if v:
        out.append({"look": "overview", "returned": bool(v.get("valid")), "estimate": v.get("st"), "obstacles": v.get("obstacles")})
    return out


def shared(row, case):
    rt = row["branches"]["refusal"]["runtime"]
    e0 = rt["e0"]
    return {"case": case, "episode_log": episode_log(row["episode"]),
            "decision": {"moves_left": e0["moves_left"], "steps_spent": e0["steps_spent"], "refused_object": e0["object"], "refused_target": _f(e0["target"])},
            "refused_move_checks": refused_checks(e0), "later_looks": later_looks(rt), "library_decisions_at_S": library_decisions(row)}


# ------------------------------------------------------------------ C-only structure (derived)
def binding(checks):
    best = None
    for c in checks["candidates"]:                                      # the candidate nearest to passing (P1b gap analysis rule)
        worst = min((("grasp", c["grasp_clearance_m"], c["grasp_nearest"]), ("place", c["place_clearance_m"], c["place_nearest"])), key=lambda x: x[1])
        jm = c.get("joint_margin_rad")
        key = (worst[1] >= 0 and (jm is None or jm >= 0), worst[1])
        if best is None or key > best[0]:
            best = (key, c, worst)
    if best is None:
        return None
    _, c, (phase, margin, by) = best
    jm = c.get("joint_margin_rad")
    if margin >= 0 and jm is not None and jm < 0:
        return {"candidate": c["id"], "check": "joint_margin", "deficit": -jm, "unit": "rad", "phase": "chain", "neighbour": None, "part": None}
    return {"candidate": c["id"], "check": f"{phase}_clearance", "deficit": max(0.0, -margin), "unit": "m", "phase": phase,
            "neighbour": by[0] if by else None, "part": by[1] if by else None}


def groups(b):
    if b is None:
        return []
    g = [{"grasp": "GRASP-CLEARANCE", "place": "PLACE-CLEARANCE", "chain": "JOINT-MARGIN"}[b["phase"]]]
    if b["part"] == "hand":
        g.append("HAND-INTRUSION-LARGE" if b["deficit"] >= 0.010 else "HAND-INTRUSION-SMALL")
    elif b["part"] == "body":
        g.append("BODY-GAP")
    return g


def estimate_shift(st0, looks):
    out = []
    for lk in looks:
        if not lk["returned"] or not lk["estimate"]:
            out.append({"look": lk["look"], "returned": False})
            continue
        out.append({"look": lk["look"], "returned": True,
                    "max_xy_shift_m": max(math.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(st0, lk["estimate"])),
                    "max_yaw_shift_rad": max(abs(I.wrap(a[2] - b[2])) for a, b in zip(st0, lk["estimate"]))})
    return out


def library_decisions(row):
    """The library arms' DECISIONS at S in repeat 1 (plan or reason). Outcomes are future outcomes: never included."""
    out = {}
    for arm, reps in row["branches"]["refusal"]["runs"].items():
        if arm == "C0":
            continue
        r1 = reps.get("1") or reps.get(1) or {}
        if not isinstance(r1.get("decision"), dict):                   # not recomputed on this capture: missing, never a stand-in
            out[arm] = {"missing": True, "why": str(r1.get("missing") or "no decision recorded on this capture")}
            continue
        d = r1["decision"]
        p = d.get("plan") or {}
        out[arm] = {"available": bool(d.get("available")), "why": d.get("why"), "action": p.get("action"), "reason": p.get("reason"),
                    "steps": [{k: s[k] for k in ("object", "target", "candidate", "buffer")} for s in (p.get("steps") or [])],
                    **({"b1_mode": d["b1"].get("mode"), "b1_dead_end_after": (d["b1"].get("after") or {}).get("dead_end")} if d.get("b1") else {})}
    return out


def library_overview(dec):
    """A grouping of the shared library decisions (no new information)."""
    out = {"plans": [], "abstains": {}, "unavailable": [], "missing": []}
    for arm, d in sorted(dec.items()):
        if d.get("missing"):
            out["missing"].append(arm)
        elif not d["available"]:
            out["unavailable"].append(arm)
        elif d["action"] == "SELECT":
            out["plans"].append({"arm": arm, "moves": len(d["steps"]), "objects": [s["object"] for s in d["steps"]],
                                 "uses_temporary_placement": any(s.get("buffer") for s in d["steps"])})
        else:
            out["abstains"].setdefault(str(d.get("reason") or d.get("why")), []).append(arm)
    return out


def structured(row, sh):
    e0 = row["branches"]["refusal"]["runtime"]["e0"]
    b = binding(sh["refused_move_checks"])
    return {"binding": b, "groups": groups(b), "estimate_shift_later_looks": estimate_shift(e0["st"], sh["later_looks"]),
            "library_overview": library_overview(sh["library_decisions_at_S"]),
            "derivations": {k: d for k, b_, c_, cls, d in INFO_LEDGER if d}}


def bundle(row, case, condition):
    """The initial evidence of one development case for one condition, checked for privileged fields."""
    assert condition in CONDITIONS
    sh = shared(row, case)
    out = {"condition": condition, "shared": sh}
    if condition == "C_structured_evidence":
        out["structured"] = structured(row, sh)
    return I.assert_runtime_only(out, f"{condition} bundle for {case}")


# ------------------------------------------------------------------ feedback (per submission round)
SANDBOX_KEYS = ("stage", "static", "sandbox_error", "interface_error", "seconds", "rpcs")


def run_log(run):
    """The run-time log of one matched run (allowlist; the end mapped to its run-time part). Remediation R-01/R-03:
    the sandbox record is projected onto SANDBOX_KEYS (no `error` key), and the only sharing disclosed is with the
    matched C0 (`same_as_c0`: your plan was C0's plan; never another session's arm)."""
    d = run.get("decision") or {}
    p = d.get("plan") or {}
    why = d.get("why")
    if isinstance(why, str) and "start" in why and ("digest" in why or "differs" in why):
        why = "not run: a host matching check did not hold"               # host bookkeeping, not the artifact's doing
    sb = d.get("sandbox")
    return {"available": bool(d.get("available")), "why": why, "same_as_c0": run.get("alias_of") == "C0", "executed": bool(run.get("executed")),
            "sandbox": None if not isinstance(sb, dict) else {k: sb.get(k) for k in SANDBOX_KEYS}, "p1b": d.get("p1b"),
            "plan": [{k: s[k] for k in ("object", "target", "candidate", "buffer")} for s in (p.get("steps") or [])],
            "moves": [{k: mv.get(k) for k in ("object", "candidate", "steps", "grasped", "stop")} for mv in run.get("moves") or []],
            "refusals": [{k: r.get(k) for k in ("after_moves", "object", "checks")} for r in run.get("refusals") or []],
            "end": RUNTIME_ENDS.get(run.get("end"), run.get("end")), "steps": run.get("steps"),
            "monitor_stop": bool((run.get("safety") or {}).get("monitor_stop"))}


def verdict(run):
    """The evaluator verdict admitted under D11 (exactly this content; p1b_interface.verdict_ok). `complete` is the
    scoring's own definition (d2_outcome.vector: end complete within the horizon), so feedback and scoring agree."""
    g = run.get("goals_end") if isinstance(run, dict) else None
    return {"goals_satisfied_at_end": None if g is None else [bool(x) for x in g],
            "complete": bool(isinstance(run, dict) and run.get("end") == "complete" and run.get("within_horizon"))}


GEN_KINDS = ("candidates", "targets", "queue", "order")                # p1b_rounds.GEN_KINDS (tested equal)
REACH_LEGEND = ("attr, per repeat, how far YOUR generated change got: I invalid output, D declined, R no plan found by the planner "
                "(planner rejection), 0 a plan with nothing generated proposed, H generated elements proposed but none is in the selected "
                "plan (host fallback: the deployed search's own plan), S a generated element is in the selected plan but none was "
                "dispatched, G a generated element was dispatched, - no result")
OUTCOME_LEGEND = ("out, per repeat, the run's end: C complete, P partial progress (goals gained against C0, none lost), = executed with "
                  "C0's goals, X execution failure (a planned move was not dispatched or stopped), L regression (a goal lost against "
                  "C0), M monitor stop, - not executed")


def attribution(run, row):
    """How far the artifact's own generated change got in one repeat, and how the run ended (the user 2026-12-21;
    identical for B and C). Facts only, each from a run-time record: the validated output and the host's plan
    (`generated_use`: proposed, selected), the dispatch record (`generated_dispatched`, and the guarded executor's
    trace `generated_verified`), the dispatched moves, the D11 verdict and the common adjudication's comparison with
    C0. `row`: this repeat's row of p1b_adjudicate.adjudicate. Nothing of the offline audit or simulator truth."""
    run = run if isinstance(run, dict) else {}
    d, st = run.get("decision") or {}, row["status"]
    gu = d.get("generated_use") or {}
    prop = [k for k in GEN_KINDS if (gu.get("proposed") or {}).get(k)]
    sel = [k for k in GEN_KINDS if (gu.get("selected") or {}).get(k)]
    disp = [k for k in GEN_KINDS if (run.get("generated_dispatched") or {}).get(k)]
    ver = [k for k in ("candidates", "targets") if run.get("executed") and (run.get("generated_verified") or {}).get(k)]
    if st == "invalid_output":
        reach = "I"
    elif st == "declined":
        reach = "D"
    elif st == "no_plan":
        reach = "R"
    elif st in ("executed", "not_executable"):
        reach = "G" if (disp or ver) else "S" if sel else "H" if prop else "0"
    else:
        reach = "-"
    steps, moves = ((d.get("plan") or {}).get("steps") or []), run.get("moves") or []
    if st != "executed":
        end = "-"
    elif row.get("monitor_stop"):
        end = "M"
    elif row.get("lost_vs_c0"):
        end = "L"
    elif verdict(run)["complete"]:
        end = "C"
    elif row.get("gained_vs_c0"):
        end = "P"
    elif len(moves) < len(steps) or any(mv.get("stop") or mv.get("grasped") is False for mv in moves):
        end = "X"
    else:
        end = "="
    return {"reach": reach, "outcome": end, "proposed": prop, "selected_in_plan": sel, "dispatched": disp, "verified_in_dispatch": ver}


def summary(adj):
    """C's structured feedback: a one-line label over the common adjudication (derived; no new information)."""
    reps = adj["repeats"].values()
    st = [x["status"] for x in reps]
    if any(x["monitor_stop"] for x in reps):
        label = "monitor stop"
    elif any(s in ("missing", "not_run", "infrastructure", "unverified_match", "malformed", "unfinished") for s in st):
        label = "incomplete evidence (some repeats have no verified result)"
    elif all(s == "invalid_output" for s in st):
        label = "no valid output"
    elif all(s in ("declined", "invalid_output") for s in st):
        label = "declined" if "declined" in st else "no valid output"
    elif any(s != "executed" for s in st):
        label = "executed in some repeats only" if "executed" in st else "no executed plan"
    elif any(x["c0_status"] != "executed" or "complete" not in x for x in reps):   # Codex D3: both statuses gate the comparison
        label = "incomplete evidence (C0 has no verified result in some repeat)"
    elif all(x["complete"] for x in reps):
        label = "complete in every repeat"
    elif all(x.get("gained_vs_c0") and not x.get("lost_vs_c0") for x in reps):
        label = "more goals than C0 in every repeat, none lost"
    elif all(not x.get("gained_vs_c0") and not x.get("lost_vs_c0") for x in reps):
        label = "same goals as C0"
    elif all(x.get("lost_vs_c0") for x in reps):
        label = "worse than C0"
    else:
        label = "repeats disagree"
    return {"overall": label}


def feedback(case, label, runs, condition):
    """Feedback for one artifact on one development case. `runs`: {"C0": {r: run}, label: {r: run}}. Both conditions
    get the common adjudication's per-repeat status first (compact), then the run logs and the D11 verdicts; C adds a
    one-line structured label derived from the same adjudication."""
    import p1b_adjudicate as AJ
    adj = AJ.adjudicate(runs[label], runs["C0"], arm=label)          # the runs must carry this label (Neon C5)
    out = {"case": case, "artifact": label, "per_repeat": AJ.feedback_view(adj), "repeats": {}}
    for r in AJ.REPEATS:
        a, c = runs[label].get(r, runs[label].get(str(r))), runs["C0"].get(r, runs["C0"].get(str(r)))
        out["repeats"][str(r)] = {"artifact_run": run_log(a) if isinstance(a, dict) else None, "c0_run": run_log(c) if isinstance(c, dict) else None,
                                  "attribution": attribution(a, adj["repeats"][r]),
                                  I.EVALUATOR_KEY: {"artifact": verdict(a), "c0": verdict(c)}}
    if condition == "C_structured_evidence":
        out["structured"] = summary(adj)
    out["reason"] = reason_code(adj, runs[label])
    out["attr"] = "".join(out["repeats"][str(r)]["attribution"]["reach"] for r in AJ.REPEATS)        # the compact page's two codes
    out["out"] = "".join(out["repeats"][str(r)]["attribution"]["outcome"] for r in AJ.REPEATS)
    return I.assert_runtime_only(out, f"feedback for {case}", allow_evaluator=True)


def reason_code(adj, runs):
    """A short reason for one case (compact page): the first non-executed repeat's host reason, else the last line of its
    sandbox or interface error (so a crash is visible without paging), else None."""
    import p1b_adjudicate as AJ
    for r in AJ.REPEATS:
        x = adj["repeats"][r]
        if x["status"] != "executed":
            a = runs.get(r, runs.get(str(r)))
            dec = ((a or {}).get("decision") or {}) if isinstance(a, dict) else {}
            why = dec.get("why")
            if not why:
                sb = dec.get("sandbox") or {}
                err = next((e for e in (sb.get("sandbox_error"), sb.get("interface_error")) if isinstance(e, str) and e.strip()), None)
                why = err.strip().splitlines()[-1] if err else None
            if isinstance(why, str) and "start" in why and ("digest" in why or "differs" in why):
                why = "a host matching check did not hold"
            if not why:
                return x["status"]
            lines = [s.strip() for s in str(why).strip().splitlines() if s.strip()]
            short = lines[0][:80] + (" ... " + lines[-1][:80] if len(lines) > 1 else "")   # a traceback's last line names the exception
            return f"{x['status']}: {short}"
    return None


def compact(fb, condition):
    """The first feedback page (Codex D6): every case's outcome in one line, for B and C alike: the per-repeat status
    codes (X executed, D declined, N no plan, I invalid output, U not dispatched, M missing, R not run, F host fault,
    V unmatched start), complete per repeat for the artifact and C0, goals gained and lost against C0, a monitor stop,
    a short reason, and the intervention attribution (`attr`: how far the artifact's own generated change got; `out`:
    how the run ended; `attribution`, the same two codes for B and C). C adds its one-line structured label per case (the B/C difference is unchanged: the same label
    is in C's detailed feedback). The detailed run logs stay available with `feedback(round, case)`."""
    import p1b_adjudicate as AJ
    out = {"artifact": fb.get("artifact"), "round": fb.get("round"), "summary": fb.get("summary"), "legend": "repeats r1/r2/r3: X executed, D declined, "
           "N no plan, I invalid output, U not dispatched, M missing, R not run, F host fault, V unmatched start", "attr": REACH_LEGEND, "out": OUTCOME_LEGEND,
           "cases": {}}
    if fb.get("note"):
        out["note"] = fb["note"]
    for case, x in sorted((fb.get("cases") or {}).items()):
        reps = [x["per_repeat"][str(r)] for r in AJ.REPEATS]
        code = "".join(AJ.CODE.get(next((k for k, t in AJ.STATUS_TEXT.items() if t == y["status"]), "missing"), "M") for y in reps)
        line = {"r": code, "attr": x.get("attr"), "out": x.get("out"), "complete": "".join("1" if y.get("complete") else "0" if "complete" in y else "-" for y in reps),
                "c0_complete": "".join("1" if y.get("c0_complete") else "0" if "c0_complete" in y else "-" for y in reps),
                "gained": sum(len(y.get("gained_vs_c0") or []) for y in reps), "lost": sum(len(y.get("lost_vs_c0") or []) for y in reps),
                "monitor_stop": any(y.get("monitor_stop") for y in reps), "reason": x.get("reason")}
        if condition == "C_structured_evidence" and x.get("structured"):
            line["structured"] = x["structured"].get("overall")
        out["cases"][case] = line
    out["detail"] = "call feedback with round=<round> and case=<case> for that case's run logs and verdicts (offset to page)"
    return I.assert_runtime_only(out, "compact feedback", allow_evaluator=False)
