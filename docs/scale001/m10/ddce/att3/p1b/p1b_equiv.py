"""ATT3-P1b archive equivalence of a re-captured refusal (ATT3-P1b-REP diagnostic; P1B_REP_RESULTS.md; approved by the
user 2026-12-21 with refinements: a tied-variant rule for the binding candidate, an outer validity envelope for class
B, explicit unmatched obstacles; Q0 attempt 3 amendment: the tie rule covers the flip AND tilt variants of one grasp).

Purpose and limit. The criterion only decides whether a refusal captured in a fresh process is a COMPARABLE instance
of the historical refusal P1a archived (the one the panels were built from). It never replaces exact state matching
among experimental arms, and it is used for historical archive matching only (`classify` is its one entry; candidate
identity during execution, safety checks, planner thresholds, intervention attribution, snapshot restoration and
predecessor-versus-revision credit never read this module's tie rule): within a round every arm runs on the same newly captured S, restored between arms, with
exact start-digest, randomness and C0 identity (p1b_adjudicate.identity_problems, unchanged), and a cross-round
comparison (p1b_rounds.match_key, p1b_pilot.matched_change) still needs equal digests. No tolerance here can create a
match there, and RECOGNITION (host-authored witness identification) is never a matching or credit criterion.

Inputs are run-time records only (the decision estimate e0 and the deployed episode record, the same structure in the
archive and in a capture); simulator truth is not used.

Classes (per case; the task is the unit, object deviations are reduced to the case maximum):
  A  equivalent refusal, ordinary numeric variation: every IDENTITY field equal, steps within STEPS_SPENT_MAX, every
     ENVELOPE quantity within its bound, the same obstacles
  B  equivalent refusal, materially shifted capture: identity and validity hold, an ENVELOPE bound is exceeded or one
     obstacle is unmatched, and every quantity is inside the OUTER validity envelope. Retained, reported separately
  C  different refusal, changed decision context or outside validity: an IDENTITY field differs (a changed binding
     candidate that is not a tied variant of the same grasp included), steps_spent differs by more than STEPS_SPENT_MAX, a
     VALIDITY check fails (object correspondence, finite geometry, the refusal mechanism, the obstacles), or an OUTER
     pose or geometry bound is exceeded (there is no OUTER bound on the refusal-margin difference)
  D  the refusal was not reproduced: no capture, no decision record, or no archived refusal to compare with

Three separate classifications (`report`; P1B_OPPORTUNITY_EQUIVALENCE_SPEC.md), never merged into one verdict:
  A_failure_identity   the same historical failure: the class above is A or B
  B_variation          geometric and perception variation: every numeric deviation, against ENVELOPE (reported only)
  C_opportunity        intervention opportunity consistency: the five library arms' availability, archive against the
                       reference (`opportunity`). A changed availability is reported explicitly; it is NOT by itself a
                       changed failure mechanism, and it never changes A_failure_identity
Scientific scoring never uses the archive's controls: the classical controls are run contemporaneously from the
verified reference state.

Treatment (P1B_REP_RESULTS.md §3.4): A and B are retained (B flagged and reported separately; primary results on the
retained panel with an A-only sensitivity analysis); any C or D of an archived case stops the stage for review. No
case is replaced or re-drawn."""
import math
import re

ENVELOPE = {                                                            # per case maxima: the A/B reporting bounds (approved)
    "est_pos_m": 0.002,
    "est_yaw_rad": 0.015,
    "obstacle_pos_m": 0.002,
    "obstacle_size_m": 0.002,                                          # an obstacle radius moves clearance as its position does
    "radius_m": 0.0005,
    "target_pos_m": 0.002,
    "target_yaw_rad": 0.015,
    "refusal_margin_m": 0.0015,
}
# The outer validity envelope of class B (beyond it: C). From the repeatability evidence (largest value in 30 captures)
# and the task geometry; P1B_REP_RESULTS.md §3.6 gives the derivation of each bound.
OUTER = {
    "est_pos_m": 0.005,                                                # observed 3.5 mm; 1/4 of REGION_RADIUS_M (20 mm)
    "est_yaw_rad": 0.10,                                               # observed 59 mrad; 38% of PLACE_YAW_TOL (262 mrad)
    "obstacle_pos_m": 0.005,                                           # as the objects (observed 0.65 mm)
    "obstacle_size_m": 0.005,
    "radius_m": 0.002,                                                 # object geometry is the scene's (observed 0)
    "target_pos_m": 0.005,                                             # the target is the decision's (observed 0)
    "target_yaw_rad": 0.10,
}
# No OUTER bound on the refusal-margin DIFFERENCE (removed on the user's decision of 2026-12-21, after the D09
# diagnostic, P1B_D09_RESULTS.md): the margin is a function of the estimate, and a MORE accurate observation of the
# same refusal moved it by more than the former 5 mm bound. The margin's sign and kind (the refusal mechanism, in
# `validity`), every pose bound above and every identity field still decide; the margin difference is still measured,
# recorded, and reported against its ENVELOPE bound (variation, never identity).
UNMATCHED_OBSTACLES_MAX = 1                                             # observed: one stale obstacle (D01); more: C
VARIANT_TIE_M = 1e-6                                                    # WITHIN one record: tied variants' binding margins (observed <= 1.4e-17 m)
STEPS_SPENT_MAX = 10                                                    # controller timing; moves_left (the decision budget) is exact
RECOGNITION = {"pos_m": 0.010, "yaw_rad": 0.10}                         # host-authored witness identification ONLY (never matching or credit)
RETAINED = ("A", "B")
LIBRARY_ARMS = ("C1", "C2", "B1", "B3", "B13")                          # p1b_branch.LIBRARY (pinned by test)
OBSTACLE_NAME = "extra"                                                 # how the deployed checks name an obstacle neighbour


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def record(row, source):
    """The comparable record of one refusal row: `source` "archive" (a P1a refusal row) or "export" (a P1b export
    row) or "refusal" (a P1b refusal-mode row). None when the row carries no decision record."""
    if not isinstance(row, dict):
        return None
    br = row.get("branches") or {}
    rt = ((br.get("export") if source == "export" else br.get("refusal")) or {}).get("runtime")
    if not isinstance(rt, dict) or not isinstance(rt.get("e0"), dict) or not isinstance(row.get("episode"), dict):
        return None
    return {"e0": rt["e0"], "episode": row["episode"]}


def _blocking(e0):
    sens = e0.get("sensitivity") or {}
    cb = sens.get("clearance_binding") or {}
    return sorted(sens.get("blocking") or []), cb.get("neighbour"), cb.get("phase"), cb.get("part")


_VARIANT_ID = re.compile(r"a(\d+)_f([01])_o([+-]\d+)_h([+-]\d+)_t([+-]\d+)")


def variant_of(cid):
    """(grasp, variant) of a candidate id a<axis>_f<flip>_o<offset>_h<height>_t<tilt>: the underlying grasp is
    (axis, offset, height); flip and tilt are its permitted variants. None for any other id."""
    m = _VARIANT_ID.fullmatch(cid) if isinstance(cid, str) else None
    return None if m is None else ((m.group(1), m.group(3), m.group(4)), (m.group(2), m.group(5)))


def tied_set(e0):
    """The binding candidate's tied set in ONE record: the ids of the candidates of the same underlying grasp (flip
    and tilt variants only) that were evaluated on that record's geometry, whose binding-phase margin equals the
    binding candidate's within VARIANT_TIE_M and is limited by the same neighbour and part. The binding candidate is
    one arbitrary member of this set (the argmin picks among exact ties on rounding). [] when the evidence is missing
    or malformed. The tie is a within-record equality of candidate margins; it says nothing about how far the
    geometry moved between two captures (that is `metrics`, ENVELOPE and OUTER)."""
    cb = (e0.get("sensitivity") or {}).get("clearance_binding") or {}
    cid, phase = cb.get("candidate"), cb.get("phase")
    cm = {c.get("id"): c for c in (e0.get("slack") or {}).get("candidates") or [] if isinstance(c, dict)}
    x, g = cm.get(cid), variant_of(cid)
    if x is None or g is None or phase not in ("grasp", "place"):
        return []
    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)   # noqa: E731
    mx, by = x.get(f"{phase}_m"), x.get(f"{phase}_by")
    if not num(mx) or not by:
        return []
    return sorted(k for k, c in cm.items() if (variant_of(k) or (None,))[0] == g[0] and num(c.get(f"{phase}_m"))
                  and abs(c[f"{phase}_m"] - mx) <= VARIANT_TIE_M and c.get(f"{phase}_by") == by)


def binding_candidate_equivalent(ea, eb):
    """The binding candidate's id may differ ONLY between tied variants (flip, tilt) of one underlying grasp: the
    binding phase is the same and each record's binding candidate is in the OTHER record's tied set (`tied_set`), so
    both variants were evaluated and tied in both records. Another axis, offset or height, an untied variant, a tie in
    one record only, or missing candidate evidence is a changed decision context. The object, target, neighbour, part,
    feasibility and refusal mechanism are compared by `identity`, `metrics` and `validity`, never relaxed here."""
    ca = ((ea.get("sensitivity") or {}).get("clearance_binding") or {}).get("candidate")
    cb = ((eb.get("sensitivity") or {}).get("clearance_binding") or {}).get("candidate")
    if ca == cb:
        return True
    return _blocking(ea)[2] == _blocking(eb)[2] and ca in tied_set(eb) and cb in tied_set(ea)


def identity(rec):
    """The discrete task and decision identity at the refusal. The binding candidate's id is compared separately
    (`binding_candidate_equivalent`); its neighbour, phase and part are here."""
    e0, ep = rec["e0"], rec["episode"]
    dep = e0.get("deployed_replan") or {}
    blocking, neighbour, phase, part = _blocking(e0)
    return {
        "n_objects": len(e0.get("st") or []), "level": e0.get("level"), "object": e0.get("object"), "caller": e0.get("caller"),
        "look_index": e0.get("look_index"),
        "moves_left": e0.get("moves_left"), "moved_since_plan": e0.get("moved_since_plan"), "tau_m": e0.get("tau_m"),
        "replan_action": dep.get("action"), "replan_reason": dep.get("reason"), "feasible": (e0.get("slack") or {}).get("feasible"),
        "blocking": blocking, "binding_neighbour": neighbour, "binding_phase": phase, "binding_part": part,
        "blocking_neighbour": e0.get("blocking_neighbour"),
        "candidate_ids": sorted(c.get("id") for c in (e0.get("slack") or {}).get("candidates") or []),
        "episode_valid": ep.get("valid"),
        "moves": [[m.get("object"), m.get("candidate"), m.get("buffer"), m.get("complete"), m.get("grasped")] for m in ep.get("moves") or []],
        "plan_actions": [p.get("action") for p in ep.get("plans") or []],
        "refusals": [[x.get("after_moves"), x.get("object"), x.get("checks")] for x in ep.get("refusals") or []],
        "event": [(ep.get("event") or {}).get("kind"), [m.get("object") for m in (ep.get("event") or {}).get("moved") or []]],
    }


def _d(p, q):
    return math.hypot(p[0] - q[0], p[1] - q[1])


def match_obstacles(ox, oy):
    """Obstacles of the archive (`ox`) and the capture (`oy`) paired greedily by nearest centre within the OUTER
    obstacle bound. Returns (pairs [(i, j)], unmatched archive indices, unmatched capture indices)."""
    cand = sorted((_d(p, q), i, j) for i, p in enumerate(ox) for j, q in enumerate(oy))
    pairs, ui, uj = [], set(range(len(ox))), set(range(len(oy)))
    for d, i, j in cand:
        if d <= OUTER["obstacle_pos_m"] and i in ui and j in uj:
            pairs.append((i, j))
            ui.discard(i)
            uj.discard(j)
    return sorted(pairs), sorted(ui), sorted(uj)


def _unmatched(e0, idx, where):
    """An unmatched obstacle, described for the report (never ignored): where it is, its size, its gap to the refused
    move's target and to the nearest object estimate (run-time records only)."""
    out = []
    st, rad, tgt, i = e0.get("st") or [], e0.get("rad") or [], e0.get("target") or [], e0.get("object")
    for k in idx:
        o = (e0.get("obstacles") or [])[k]
        r = o[2] if len(o) > 2 else 0.0
        ri = rad[i] if isinstance(i, int) and i < len(rad) else 0.0
        near = min(((_d(o, s), n) for n, s in enumerate(st)), default=(None, None))
        out.append({"in": where, "centre": [o[0], o[1]], "radius_m": r,
                    "gap_to_refused_target_m": (_d(o, tgt) - r - ri) if len(tgt) > 1 else None,
                    "nearest_object": near[1], "nearest_object_centre_distance_m": near[0]})
    return out


def _finite(x):
    if isinstance(x, (list, tuple)):
        return all(_finite(v) for v in x)
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def metrics(x, y):
    """Per case maxima of the numeric deviations (wrapped yaw; obstacles paired by `match_obstacles`)."""
    ex, ey = x["e0"], y["e0"]
    sx, sy = ex.get("st") or [], ey.get("st") or []
    pos = [_d(a, b) for a, b in zip(sx, sy)]
    yaw = [abs(wrap(a[2] - b[2])) for a, b in zip(sx, sy)]
    ox, oy = ex.get("obstacles") or [], ey.get("obstacles") or []
    pairs, ui, uj = match_obstacles(ox, oy)
    tx, ty = ex.get("target") or [], ey.get("target") or []
    gx, gy = (ex.get("slack") or {}).get("geometry_m"), (ey.get("slack") or {}).get("geometry_m")
    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)   # noqa: E731
    return {"est_pos_m": max(pos, default=0.0), "est_yaw_rad": max(yaw, default=0.0),
            "obstacle_count_equal": len(ox) == len(oy), "obstacle_pos_m": max((_d(ox[i], oy[j]) for i, j in pairs), default=0.0),
            "obstacle_size_m": max((abs(ox[i][2] - oy[j][2]) for i, j in pairs if len(ox[i]) > 2 and len(oy[j]) > 2), default=0.0),
            "unmatched_obstacles": _unmatched(ex, ui, "archive only") + _unmatched(ey, uj, "capture only"),
            "radius_m": max((abs(a - b) for a, b in zip(ex.get("rad") or [], ey.get("rad") or [])), default=0.0),
            "target_pos_m": _d(tx, ty) if len(tx) > 1 and len(ty) > 1 else math.inf,
            "target_yaw_rad": abs(wrap(tx[2] - ty[2])) if len(tx) > 2 and len(ty) > 2 else math.inf,
            "refusal_margin_m": abs(gx - gy) if num(gx) and num(gy) else (0.0 if gx == gy else math.inf),
            "refusal_margin": [gx, gy], "steps_spent": [ex.get("steps_spent"), ey.get("steps_spent")]}


def validity(x, y, m):
    """Why the capture is not a valid instance of the archived refusal whatever its discrete agreement (-> C): object
    correspondence, finite and consistent geometry, the refusal mechanism, the obstacles, the OUTER envelope."""
    ex, ey = x["e0"], y["e0"]
    sx, sy = ex.get("st") or [], ey.get("st") or []
    bad = []
    geo = [ey.get("st"), ey.get("rad"), ey.get("target"), ey.get("obstacles") or []]
    if not all(_finite(g) for g in geo) or any(r <= 0 for r in ey.get("rad") or []) or len(ey.get("rad") or []) != len(sy):
        bad.append("geometry: a non-finite or inconsistent value in the captured estimate")
    elif len(sx) == len(sy):
        swapped = [j for j, q in enumerate(sy) if min(range(len(sx)), key=lambda i: _d(sx[i], q)) != j]
        if swapped:
            bad.append(f"object correspondence: captured objects {swapped} are nearest to another archived object")
    gx, gy = m["refusal_margin"]
    if (gx is None) != (gy is None) or (isinstance(gx, (int, float)) and isinstance(gy, (int, float)) and (gx < 0) != (gy < 0)):
        bad.append("refusal mechanism: the refused move's geometric margin changed sign or kind")
    um = m["unmatched_obstacles"]
    if len(um) > UNMATCHED_OBSTACLES_MAX:
        bad.append(f"obstacles: {len(um)} unmatched (more than {UNMATCHED_OBSTACLES_MAX})")
    if um and OBSTACLE_NAME in (_blocking(ex)[1], _blocking(ey)[1], ex.get("blocking_neighbour"), ey.get("blocking_neighbour")):
        bad.append("obstacles: an obstacle is the refusal's neighbour and the obstacles differ (the mechanism cannot be confirmed)")
    bad += [f"outer envelope: {k} {m[k]:.4g} > {b}" for k, b in OUTER.items() if not m[k] <= b]
    return bad


def classify(archived, captured):
    """{"class", "why", "identity_differs", "beyond_envelope", "outside_validity", "unmatched_obstacles", "metrics"}
    for a captured refusal record against the archived one (records from `record`; None = not available)."""
    none = {"identity_differs": [], "beyond_envelope": [], "outside_validity": [], "unmatched_obstacles": [], "metrics": None,
            "binding": None}
    if archived is None:
        return {"class": "D", "why": ["no archived refusal to compare with"], **none}
    if captured is None:
        return {"class": "D", "why": ["the refusal was not reproduced: no captured decision record"], **none}
    ia, ic = identity(archived), identity(captured)
    differs = sorted(k for k in ia if ia[k] != ic[k])
    if not binding_candidate_equivalent(archived["e0"], captured["e0"]):
        differs.append("binding_candidate")
    m = metrics(archived, captured)
    s0, s1 = m["steps_spent"]
    if not (isinstance(s0, int) and isinstance(s1, int) and abs(s0 - s1) <= STEPS_SPENT_MAX):
        differs.append("steps_spent")
    ca, cc = (((r["e0"].get("sensitivity") or {}).get("clearance_binding") or {}).get("candidate") for r in (archived, captured))
    binding = {"archive": ca, "capture": cc, "tied_set_archive": tied_set(archived["e0"]), "tied_set_capture": tied_set(captured["e0"]),
               "relation": "identical" if ca == cc else ("tied variant" if "binding_candidate" not in differs else "different")}
    out = {**none, "metrics": m, "unmatched_obstacles": m["unmatched_obstacles"], "binding": binding}
    if differs:
        return {**out, "class": "C", "why": [f"decision context differs: {', '.join(differs)}"], "identity_differs": differs}
    invalid = validity(archived, captured, m)
    if invalid:
        return {**out, "class": "C", "why": [f"outside the validity envelope: {'; '.join(invalid)}"], "outside_validity": invalid}
    beyond = sorted(k for k, b in ENVELOPE.items() if not m[k] <= b)
    if m["unmatched_obstacles"]:
        beyond.append("unmatched_obstacle")
    if beyond:
        return {**out, "class": "B", "why": [f"equivalent refusal, materially shifted capture: {', '.join(beyond)}"], "beyond_envelope": beyond}
    return {**out, "class": "A", "why": []}


def availability(row, source):
    """{arm: True | False | None} of the library arms' repeat-1 DECISION at the refusal, from run-time records only:
    `source` "archive" (a P1a refusal row: the arms it ran) or "export" (a P1b export row: the decisions recomputed at
    the capture, p1b_pilot.library_at_S). None: not recorded (never filled from the other record)."""
    br = (row.get("branches") or {}) if isinstance(row, dict) else {}
    out = {}
    for a in LIBRARY_ARMS:
        if source == "archive":
            d = ((((br.get("refusal") or {}).get("runs") or {}).get(a) or {}).get("1") or {}).get("decision")
        else:
            d = ((((br.get("export") or {}).get("library") or {}).get("arms") or {}).get(a) or {}).get("decision")
        v = d.get("available") if isinstance(d, dict) else None
        out[a] = v if isinstance(v, bool) else None
    return out


def opportunity(archive, reference):
    """Intervention opportunity consistency (classification C): which library arms' availability differs between the
    archive and the reference (`availability` dicts). "consistent" is None when any arm is unrecorded on either side."""
    changed = sorted(a for a in LIBRARY_ARMS if isinstance(archive.get(a), bool) and isinstance(reference.get(a), bool) and archive[a] != reference[a])
    missing = sorted(a for a in LIBRARY_ARMS if not isinstance(archive.get(a), bool) or not isinstance(reference.get(a), bool))
    return {"consistent": None if missing else not changed, "changed": changed, "unrecorded": missing,
            "archive": {a: archive.get(a) for a in LIBRARY_ARMS}, "reference": {a: reference.get(a) for a in LIBRARY_ARMS},
            "note": "a changed library opportunity is reported; it does not by itself establish a changed failure mechanism"}


def report(verdict, opp):
    """The three separate classifications of one case from its `classify` verdict and its `opportunity` (None: not
    compared). The opportunity never changes the failure identity, and the variation is reported whatever the identity."""
    m = verdict.get("metrics")
    return {"A_failure_identity": {"same": verdict["class"] in RETAINED, "reproduced": verdict["class"] != "D", "class": verdict["class"],
                                   "differs": verdict.get("identity_differs") or [], "outside_validity": verdict.get("outside_validity") or [],
                                   "binding": verdict.get("binding"), "why": verdict.get("why") or []},
            "B_variation": None if m is None else {
                "level": "material" if (any(not m[k] <= b for k, b in ENVELOPE.items()) or m["unmatched_obstacles"]) else "ordinary",
                "beyond_envelope": sorted(k for k, b in ENVELOPE.items() if not m[k] <= b) + (["unmatched_obstacle"] if m["unmatched_obstacles"] else []),
                "deviations": {k: m[k] for k in ENVELOPE}, "refusal_margin": m["refusal_margin"], "steps_spent": m["steps_spent"],
                "unmatched_obstacles": m["unmatched_obstacles"]},
            "C_opportunity": opp}


def stage_verdict(verdicts, expected):
    """A capture stage over `expected` case keys: retained (A/B), flagged (B), the A-only subset (the sensitivity
    panel), and the stop reasons (any C or D, a missing case or a case captured twice). No case is replaced."""
    stop = []
    for k in expected:
        v = verdicts.get(k)
        if v is None:
            stop.append(f"{k}: D (no row)")
        elif v["class"] not in RETAINED:
            stop.append(f"{k}: {v['class']} ({'; '.join(v['why'])})")
    stop += [f"{k}: a row for no expected case" for k in sorted(set(verdicts) - set(expected))]
    cls = {k: (verdicts.get(k) or {}).get("class", "D") for k in expected}
    return {"ok": not stop, "stop": stop, "retained": sorted(k for k in expected if cls[k] in RETAINED),
            "a_only": sorted(k for k in expected if cls[k] == "A"), "flagged_B": sorted(k for k in expected if cls[k] == "B"),
            "B_detail": {k: {"beyond_envelope": verdicts[k].get("beyond_envelope"), "unmatched_obstacles": verdicts[k].get("unmatched_obstacles"),
                             "binding": verdicts[k].get("binding")}
                         for k in expected if cls[k] == "B"},
            "tied_variant": sorted(k for k in expected if ((verdicts.get(k) or {}).get("binding") or {}).get("relation") == "tied variant"),
            "classes": cls}


def recognises(view_states, anchor):
    """The recognition gate of a host-authored arm: the same object count and every pose within RECOGNITION of its
    anchor (identification of the comparable refusal only; feasibility is always checked live)."""
    if len(view_states) != len(anchor):
        return False
    return all(math.hypot(p[0] - s[0], p[1] - s[1]) <= RECOGNITION["pos_m"] and abs(wrap(p[2] - s[2])) <= RECOGNITION["yaw_rad"]
               for p, s in zip(view_states, anchor))
