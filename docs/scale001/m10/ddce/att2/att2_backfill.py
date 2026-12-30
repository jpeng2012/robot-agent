"""ATT2-P1a: backfill the evidence record from the recorded V2-F060 decisions (CPU, no simulator).

    python3 att2_backfill.py            # writes backfill_f060.jsonl and backfill_summary.json next to this file

Inputs (read only):
- `traces/v2/f060/diag/d_[0-2].jsonl`: the 87 diagnostic episodes. Per decision they hold the estimate the controller
  decided on (a read-only tap), the F060 arms and the references.
- `traces/v2/f059/tasks/f{1,2}/<set>.json`: the task specifications.

How runtime evidence is read:
- Only through RUNTIME_POINT and RUNTIME_EPISODE: whitelists of keys and sub-keys.
- Everything else (truth, oracle arms, references, harness fields, execution outcomes read from the simulator) goes only
  to `privileged` as E2.

Historical backfill shows what the records contain. It does not show that runtime instrumentation would collect the
same values correctly; that needs the live checks deferred to P1b/P2."""
import copy
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path.insert(0, str(HERE))
import att2_evidence as A  # noqa: E402

import os  # noqa: E402
# Input root: traces/v2, or a verified extraction of the committed archives (docs/v2_f060/results.tar.gz for f060/diag,
# docs/v2_f059/results.tar.gz for f059/tasks) named by ATT2_TRACES_V2. The summary pins the hashes either way.
V2 = Path(os.environ.get("ATT2_TRACES_V2", str(ROOT / "traces/v2")))
DIAG = [V2 / f"f060/diag/d_{k}.jsonl" for k in range(3)]
TASKS = V2 / "f059/tasks"
OUT_RECORDS, OUT_SUMMARY = HERE / "backfill_f060.jsonl", HERE / "backfill_summary.json"

# the planner's bounds (constants in the deployed code; verified by tests/test_m10_att2.py against the sources)
BOUNDS = {"BODY_GAP_M": 0.010, "FINGER_REACH_M": 0.058, "HAND_HALF_M": 0.030, "CHAIN_MARGIN_RAD": 0.08, "MIN_TRANSPORT_M": 0.08, "MAX_MOVES": 4}
BOUND_SOURCES = {"BODY_GAP_M": "v2_f046_worker.py", "FINGER_REACH_M": "v2_f046_worker.py", "HAND_HALF_M": "v2_f046_worker.py",
                 "CHAIN_MARGIN_RAD": "v2_f037_select.py", "MIN_TRANSPORT_M": "v2_f035_skill.py", "MAX_MOVES": "v2_f047_worker.py"}
TAU_QUANTILE = 0.95
GROSS_M = 0.010                                                         # a look-to-look change at least this large is a scene change, not noise (chosen after
                                                                        # inspecting P1a data; E2 validation in backfill_summary.json; MAD rule reported as sensitivity)
SEEN = ("accepted", "reacquired")                                       # statuses that mean the object was seen at this look

# ---- whitelists: the only keys the runtime side may read. True: the whole value; a tuple: only these sub-keys.
RUNTIME_POINT = {"kind": True, "object": True, "st": True, "target": True, "obstacles": True, "max_moves": True, "action": True,
                 "reason": True, "steps": True, "nodes": True, "remaining": True, "origin": True, "candidate": True, "checks": True,
                 "terminal": True, "move_steps_before": True}
RECOMPUTED_POINT = {"A": True, "consistent": True, "moves_left": True, "radius": ("A",), "replan": ("A",), "rest_of_plan": ("A",),
                    "direct_moves": ("A",), "unsatisfied": ("A",), "goal_configuration_clear": ("A",)}
RUNTIME_EPISODE = {"steps": True, "replans": True, "end": True, "frames": True,
                   "views": ("after_moves", "look", "steps", "reached", "why", "resolved"),
                   "plans": ("action", "steps", "reason", "nodes", "ik_calls", "planning_s", "max_moves", "method"),
                   "refusals": ("after_moves", "object", "checks"),
                   "moves": ("object", "name", "candidate", "steps", "decided_on", "buffer"),
                   "looks": True}
LOOK_KEYS = ("index", "first", "clusters", "candidates", "outside_the_region", "abstain", "need", "returned", "unverified",
             "unexplained_clusters", "reobserved", "why_abstain", "uncertain", "after_overview", "seconds", "support")
LOOK_OBJECT_KEYS = ("status", "first_status", "why", "fits", "moved_m", "kept", "reobserved", "support")
RUNTIME_ENDS = ("next move not feasible in the observed scene", "abstain")         # ends the controller decides itself


def _pick(src, spec):
    out = {}
    for k, sub in spec.items():
        if k in src:
            v = src[k]
            if sub is True:
                out[k] = v
            elif isinstance(v, list):
                out[k] = [{s: x[s] for s in sub if s in x} if isinstance(x, dict) else x for x in v]
            elif isinstance(v, dict):
                out[k] = {s: v[s] for s in sub if s in v}
    return out


def runtime_point(p):
    return _pick(p, RUNTIME_POINT), _pick(p, RECOMPUTED_POINT)


def runtime_episode(e, level):
    out = _pick(e, {k: v for k, v in RUNTIME_EPISODE.items() if k != "looks"})
    if out.get("end") not in RUNTIME_ENDS:
        out.pop("end", None)
    looks = e["looks"][f"safe@{level}"]
    out["looks"] = [{**{k: lk[k] for k in LOOK_KEYS if k in lk},
                     "objects": [{k: o[k] for k in LOOK_OBJECT_KEYS if k in o} for o in lk["objects"]] if "objects" in lk else None,
                     "identity_confidence": lk["identity"].get("confidence") if "identity" in lk else None,
                     "identity_hypotheses": lk["identity"].get("hypotheses") if "identity" in lk else None} for lk in looks]
    return out


# ------------------------------------------------------------------ helpers on runtime data
def look_index(ep_rt, n_moves_before):
    """The look a decision was taken on.
    - The next move records the look it was decided on.
    - A decision after the last move uses the last look.
    Recomputed: not logged per decision."""
    mv = ep_rt["moves"]
    if n_moves_before < len(mv) and mv[n_moves_before].get("decided_on"):
        return mv[n_moves_before]["decided_on"]["look"]
    return len(ep_rt["looks"]) - 1


def obs_age(looks, j, L):
    """Looks since object j was last seen (accepted or reacquired) up to look L, or None if never seen."""
    for k in range(L, -1, -1):
        objs = looks[k].get("objects")
        if objs and j < len(objs) and objs[j].get("status") in SEEN:
            return L - k
    return None


def task_spec(task_id, source):
    s = task_id.split("_")[0]
    for t in json.loads((TASKS / source[:2] / f"{s}.json").read_text()):
        if t["id"] == task_id:
            return t
    raise KeyError(task_id)


def quantile(xs, q):
    xs = sorted(xs)
    if not xs:
        return None
    k = (len(xs) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


# ------------------------------------------------------------------ look-to-look change (runtime estimates only)
def look_to_look(ep_rt, pts_rt, truth_pts=None):
    """Estimate change between successive looks for objects not commanded to move in between (flag 0 in both).
    Runtime-only: estimates and the move list.
    `truth_pts` (E2, optional): a validation count only. It flags pairs where the object truly moved by more than 1 mm."""
    snap, n = {}, 0
    for k, p in enumerate(pts_rt):
        L = look_index(ep_rt, n)
        snap.setdefault(L, (p["st"], k))
        n += p["kind"] == "move"
    out, skipped = [], 0
    Ls = sorted(snap)
    for a, b in zip(Ls, Ls[1:]):
        moved = {m["object"] for m in ep_rt["moves"] if m.get("decided_on") and a <= m["decided_on"]["look"] < b}
        sa, sb = snap[a][0], snap[b][0]
        d = [(j, math.hypot(sb[j][0] - sa[j][0], sb[j][1] - sa[j][1])) for j in range(len(sa))
             if j not in moved and sa[j][3] == 0 and sb[j][3] == 0]
        if d and all(x == 0.0 for _, x in d):
            skipped += 1                                                # identical snapshot: the tap fell back to the plan's state
            continue
        for j, x in d:
            dis = None
            if truth_pts is not None:
                ta, tb = truth_pts[snap[a][1]][j], truth_pts[snap[b][1]][j]
                dis = math.hypot(tb[0] - ta[0], tb[1] - ta[1]) > 0.001
            out.append((x, dis))
    return out, skipped


# ------------------------------------------------------------------ CPU cross-check of the recorded blocker (body part)
def body_recheck(slack, st, rad, obstacles, i, tgt, names):
    """For candidates whose recorded nearest-to-failing part is the body, recompute the body clearance from the recorded
    estimate, radii and obstacles. This is F060 clear_slack's body term, which needs no kinematics.
    Returns (checked, max |difference|, neighbour mismatches)."""
    def body_min(centre):
        best = (math.inf, None)
        for j in range(len(st)):
            if j != i:
                s = math.hypot(st[j][0] - centre[0], st[j][1] - centre[1]) - (rad[i] + rad[j] + BOUNDS["BODY_GAP_M"])
                best = min(best, (s, names[j]))
        for x, y, r in obstacles:
            best = min(best, (math.hypot(x - centre[0], y - centre[1]) - (rad[i] + r + BOUNDS["BODY_GAP_M"]), "extra"))
        return best
    checked, dmax, mism = 0, 0.0, 0
    for c in slack["candidates"]:
        for phase, centre in (("grasp", st[i]), ("place", tgt)):
            if c[f"{phase}_by"][1] == "body":
                s, who = body_min(centre)
                checked += 1
                dmax = max(dmax, abs(s - c[f"{phase}_m"]))
                mism += who != c[f"{phase}_by"][0]
    return checked, dmax, mism


# ------------------------------------------------------------------ offline reference (E2; accommodates H_boundary)
def _relevant(p, names):
    """Objects whose estimate error can matter for a refused move: the moving object, every neighbour named as binding
    a failing clearance on the estimate (arm A) or on the true scene (arm B2), and the extra obstacle if named."""
    rel, extra = {p["object"]}, False
    for arm in ("A", "B2"):
        for c in p[arm].get("candidates", []):
            for ph in ("grasp", "place"):
                if c[f"{ph}_m"] < 0:
                    who = c[f"{ph}_by"][0]
                    if who == "extra":
                        extra = True
                    elif who in names:
                        rel.add(names.index(who))
    return sorted(rel), extra


def _extra_error(p):
    """Estimated obstacle nearest the true extra object: (xy error, radius error); None if not estimated."""
    t = p.get("true_extra")
    if not t or not p["obstacles"]:
        return None
    o = min(p["obstacles"], key=lambda o: math.hypot(o[0] - t[0], o[1] - t[1]))
    return math.hypot(o[0] - t[0], o[1] - t[1]), abs(o[2] - t[2])


def offline_reference(kind, p, tau, names):
    """Provisional reference label (E2, evaluation only), following the P2 rules (P2_PROTOCOL.md §7) as far as the
    recorded F060 data allow. F060 executed each reference once (its `repeatable` flag repeats the first candidate
    and compares step counts), so stability in P2's sense is unknown here: `label` assumes the single execution;
    `label_nonrepeatable_unstable` treats F060-non-repeatable references as unstable.

    Refused move (estimate error over the relevant objects: pose xy, radius, extra obstacle):
    - the true scene (B2) accepts: H_boundary if error <= tau, else H_est;
    - B2 refuses, the reference executes cleanly: H_bound, plus H_boundary when B2's own clearance shortfall <= tau;
    - B2 refuses, the reference fails: 'reference_failed' (failure under the tested reference procedure, not H_cap); no reference: 'no reference';
    - H_scene added from F060's chain (passes on the true scene at the plan, fails on the true scene now).
    No-plan decision: B2's plan and the completeness sequences; error over all task objects (pose only; radii are not
    recorded at plan points)."""
    out = {"tau_m": tau}
    if kind == "refused_move":
        rel, extra = _relevant(p, names)
        parts = [p["pose_error"][j]["xy_m"] for j in rel] + [abs(p["radius"]["A"][j] - p["radius"]["B2"][j]) for j in rel]
        ex = _extra_error(p) if extra else None
        if extra and ex is None:
            out["extra_error"] = "blocking extra object not estimated"
            parts.append(math.inf)
        elif ex:
            parts += list(ex)
        err = max(parts)
        truth_ok = p["B2"]["option"] is not None
        ref = (p.get("reference") or {}).get("move")
        exec_ok = None if ref is None else bool(ref["clean"])
        g = p["B2"].get("geometry_m")
        b2_short = None if g is None or g >= 0 else -g                 # a shortfall only when B2 itself is clearance-blocked
        out.update({"relevant_objects": [names[j] for j in rel], "extra_relevant": extra, "b2_clearance_shortfall_m": b2_short,
                    "f060_repeatable": None if ref is None else ref.get("repeatable"),
                    "stratum": "clearance" if p["A"]["feasible"] is False and _blocking(p["A"]) == ["clearance"] else "joint_or_carry"})
    else:
        err = max(math.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(p["st"], p["truth"]))
        ex = _extra_error(p)
        if ex:
            err = max(err, *ex)
        truth_ok = p["B2"]["action"] == "SELECT"
        seqs = (p.get("reference") or {}).get("sequences")
        exec_ok = None if seqs is None else any(s["complete"] for s in seqs)
        b2_short, out["stratum"] = None, "no_plan"
    ch = p.get("chain")
    scene = bool(ch) and ch.get("true_initial_with_actual_placements", ch["true_initial_with_planned_placements"]) is True and ch["true_now"] is False
    label = _label(truth_ok, exec_ok, err, b2_short, tau, scene)
    unstable = out.get("f060_repeatable") is False and not truth_ok
    out.update({"label": label, "label_nonrepeatable_unstable": ["unstable"] if unstable else label, "truth_accepts": truth_ok,
                "reference_executes": exec_ok, "estimate_error_m": err})
    return out


def _label(truth_ok, exec_ok, err, b2_short, tau, scene):
    """A failed scripted reference is a failure under the tested reference procedure ('reference_failed'), not
    evidence of a missing capability (turn-146 review point 2)."""
    if truth_ok:
        label = ["H_boundary"] if err <= tau else ["H_est"]
    elif exec_ok is True:
        label = ["H_bound"] + (["H_boundary"] if b2_short is not None and b2_short <= tau else [])
    elif exec_ok is False:
        label = ["reference_failed"]
    else:
        label = ["no reference"]
    return label + (["H_scene"] if scene else [])


def mad_sensitivity(recs, mad):
    """R144 C: the MAD threshold (median + 3 scaled MAD) applied to both the reference labels and the passive decisions."""
    flips_ref, flips_dec = [], []
    for r in recs:
        tau = mad[r["episode_ref"].split("@")[1]]
        ref = r["privileged"].get("offline_reference")
        if ref:
            v = ref["value"]
            new = _label(v["truth_accepts"], v["reference_executes"], v["estimate_error_m"], v.get("b2_clearance_shortfall_m"), tau,
                         "H_scene" in v["label"])
            if new != v["label"]:
                flips_ref.append({"id": r["id"], "label": v["label"], "label_mad": new})
        c = copy.deepcopy(r)
        c["runtime"]["hypotheses"], c["runtime"]["assessment"] = [], None
        a = A.passive_assessment(c, tau)
        b = r["runtime"]["assessment"]
        sup = lambda hs: sorted(h["h"] for h in hs if h["status"] == "supported")  # noqa: E731
        if (a["status"], a["intervention"], sup(c["runtime"]["hypotheses"])) != (b["status"], b["intervention"], sup(r["runtime"]["hypotheses"])):
            flips_dec.append({"id": r["id"], "decision": f"{b['status']}/{b['intervention']}", "decision_mad": f"{a['status']}/{a['intervention']}",
                              "supported": sup(r["runtime"]["hypotheses"]), "supported_mad": sup(c["runtime"]["hypotheses"])})
    lab = [r for r in recs if r["privileged"].get("offline_reference")]
    return {"tau_mad_m": mad, "labelled_records": len(lab), "reference_label_changes": flips_ref, "passive_decision_changes": flips_dec,
            "terminal_refusal_label_changes": sum(1 for f in flips_ref if next(r for r in recs if r["id"] == f["id"])["privileged"]["category"]["value"] == "refused_move_terminal")}


def stability(recs):
    """Reference availability and F060 repeatability, by stratum (F060 repeated the first candidate and compared step
    counts, not P2's three clean/success repeats: indicative only)."""
    out = defaultdict(Counter)
    for r in recs:
        ref = r["privileged"].get("offline_reference")
        if not ref:
            continue
        v = ref["value"]
        key = f"{r['privileged']['category']['value']}/{v['stratum']}"
        out[key]["records"] += 1
        out[key]["reference_available" if v["reference_executes"] is not None or v["truth_accepts"] else "reference_unavailable"] += 1
        if v.get("f060_repeatable") is not None:
            out[key][f"f060_repeatable={v['f060_repeatable']}"] += 1
    return {k: dict(v) for k, v in out.items()}


def _blocking(slack):
    return A.move_sensitivity(slack)["content"]["blocking"]


# ------------------------------------------------------------------ one record
def build(x, k, task, ep_rt, pts_rt, rec_pts, tau):
    """The record for decision k of episode x.

    Runtime parts read only:
    - ep_rt, pts_rt: the whitelisted runtime data;
    - rec_pts: the F060 recomputations on the estimate.
    x[...] and the full points are read only for `privileged`."""
    p_rt, p_rc = pts_rt[k], rec_pts[k]
    kind = {"refusal": "refused_move", "plan": "no_plan", "move": "executed_move"}[p_rt["kind"]]
    n_before = sum(1 for q in pts_rt[:k] if q["kind"] == "move")
    rid = f"v2/{x['key']}#{k}"
    r = A.new_record(rid, "v2", x["key"], k, kind, unit=x["id"])
    rt = r["runtime"]
    tap = "F060 read-only tap: copy of the state the controller decided on"
    post = "F060 analysis after the episode, on the tapped estimate (planner on the estimate; no truth)"

    rt["goal"] = {"objects": A.ev(A.E0, task["objects"], "task specification"),
                  "destinations": A.ev(A.E0, task["dest"], "task specification"),
                  "stay": A.ev(A.E0, task["stay"], "task specification")}
    end = {"refused_move": "planner_refused", "no_plan": "no_plan", "executed_move": None}[kind]
    tri = A.defect_first(end)
    rt["defect_checks"] = {"harness_events": A.missing(A.E0, "not produced by the component", "not_produced", needs="an incident channel in the V2 episode record"),
                           "triage": A.ev(A.E0, tri, "att1_triage.t1 steps 1-2 on runtime evidence", status="recomputed",
                                          deploy="computable_not_logged", id="e0.triage")}

    L = look_index(ep_rt, n_before)
    looks = ep_rt["looks"]
    lk = looks[L]
    org = p_rt.get("origin")
    L_plan = look_index(ep_rt, sum(1 for q in pts_rt[:org] if q["kind"] == "move")) if org is not None else 0
    objs = []
    for j, name in enumerate(task["objects"]):
        o = (lk.get("objects") or [None] * len(task["objects"]))[j] if lk.get("objects") else None
        age = obs_age(looks, j, L)
        e = {"name": name,
             "pose": A.ev(A.E0, p_rt["st"][j][:3], tap, deploy="computable_not_logged"),
             "planned_flag": A.ev(A.E0, p_rt["st"][j][3], tap + " (1: placed by the plan, not re-seen)", deploy="computable_not_logged"),
             "size_radius_m": (A.ev(A.E0, p_rc["radius"]["A"][j], post + " (model radii at analysis time)", status="recomputed", deploy="computable_not_logged")
                               if "radius" in p_rc else A.missing(A.E0, "not recorded", "computable_not_logged")),
             "status": A.ev(A.E0, o["status"], "observer look record") if o else A.missing(A.E0, "not recorded", "logged"),
             "why": A.ev(A.E0, o["why"], "observer look record") if o and o.get("why") is not None else A.missing(A.E0, "not recorded", "logged"),
             "support": A.ev(A.E0, o["support"], "observer look record") if o and o.get("support") is not None else A.missing(A.E0, "not recorded", "logged"),
             "moved_m": A.ev(A.E0, o["moved_m"], "observer look record") if o and o.get("moved_m") is not None else A.missing(A.E0, "not recorded", "logged"),
             "age_looks": (A.ev(A.E0, age, "look sequence (statuses) up to the decision look", status="recomputed", deploy="computable_not_logged")
                           if age is not None else A.missing(A.E0, "not observable at run time", "computable_not_logged", needs="object never seen")),
             "age_seconds": A.missing(A.E0, "not recorded", "not_produced", needs="per-look time stamp (looks record a duration only)"),
             "age_sim_steps": A.missing(A.E0, "not recorded", "not_produced", needs="per-look step stamp"),
             "covariance": A.missing(A.E0, "not produced by the component", "not_produced", needs="observer uncertainty (sigma placeholder (0, 0))")}
        objs.append(e)
    own = {m["object"] for m in ep_rt["moves"] if m.get("decided_on") and L_plan <= m["decided_on"]["look"] < L}   # moved by the robot itself
    changed = any(bool(lv.get("objects")) and any(j not in own and (ob.get("status") not in SEEN or (ob.get("moved_m") or 0) > 0)
                                                  for j, ob in enumerate(lv["objects"]))
                  for lv in looks[L_plan + 1:L + 1])
    if org is not None:
        s0 = pts_rt[org]["st"]
        changed = changed or any(j not in own and s0[j][3] == 0 and p_rt["st"][j][3] == 0
                                 and math.hypot(p_rt["st"][j][0] - s0[j][0], p_rt["st"][j][1] - s0[j][1]) >= GROSS_M for j in range(len(s0)))
    rt["estimate"] = {"objects": objs,
                      "look_index": A.ev(A.E0, L, "next move's decided_on.look, or the last look", status="recomputed", deploy="computable_not_logged", id="e0.look"),
                      "plan_look_index": A.ev(A.E0, L_plan, "same rule at the plan the decision belongs to", status="recomputed", deploy="computable_not_logged"),
                      "identity_confidence": (A.ev(A.E0, lk["identity_confidence"], "observer identity record") if lk.get("identity_confidence") is not None
                                              else A.missing(A.E0, "not produced by the component", "not_produced")),
                      "look_flags": A.ev(A.E0, {f: lk.get(f) for f in ("abstain", "uncertain", "unverified", "reobserved", "after_overview") if lk.get(f) is not None},
                                         "observer look record"),
                      "changed_since_plan": A.ev(A.E0, bool(changed), "observer statuses and moved_m after the plan's look, or an estimate change >= GROSS_M of an object the robot did not move", status="recomputed",
                                                 deploy="computable_not_logged", id="e0.scene")}
    rt["planner_input"] = {"obstacles": A.ev(A.E0, p_rt["obstacles"], tap + " (estimated non-task clusters)", deploy="computable_not_logged"),
                           "bounds": A.ev(A.E0, BOUNDS, "deployed constants (sources in BOUND_SOURCES)"),
                           "remaining_plan": (A.ev(A.E0, p_rt["remaining"], tap, deploy="computable_not_logged") if "remaining" in p_rt
                                              else A.missing(A.E0, "not recorded", "computable_not_logged"))}
    if "max_moves" in p_rt:
        rt["planner_input"]["max_moves"] = A.ev(A.E0, p_rt["max_moves"], tap, deploy="computable_not_logged")
    of = rt["observed_failure"]
    if kind == "refused_move":
        of["refused"] = A.ev(A.E0, {"object": p_rt["object"], "target": p_rt["target"]}, tap, deploy="computable_not_logged")
        of["check_counts"] = A.ev(A.E0, p_rt["checks"], "UModel.diagnose counts (logged in the episode's refusal or replan record)")
        of["moves_left"] = A.ev(A.E0, p_rc["moves_left"], post + " (from steps spent)", status="recomputed", deploy="computable_not_logged")
        of["ended_episode"] = A.ev(A.E0, bool(p_rt["terminal"]), "F060 analysis terminal flag (the controller ended here: its replan failed or its one replan was used)",
                                   status="recomputed", deploy="computable_not_logged")
        own = k > 0 and pts_rt[k - 1]["kind"] == "plan" and pts_rt[k - 1]["st"] == p_rt["st"]            # the tap records a refusal's own replan just before it
        of["deployed_replan"] = A.ev(A.E0, pts_rt[k - 1]["action"] if own else "not attempted (the controller's one replan was already used)",
                                     tap + " (the plan decision on the same estimate just before the refusal)", status="recomputed", deploy="logged")
        of["replans_used_before"] = A.ev(A.E0, max(0, sum(1 for q in pts_rt[:k] if q["kind"] == "plan") - 1 - int(own)), tap + " (plan decisions before, minus the first and this refusal's own)",
                                         status="recomputed", deploy="computable_not_logged")
        of["sensitivity"] = A.ev(A.E0, A.move_sensitivity(p_rc["A"]), post + ": move_slack margins -> move_sensitivity", status="recomputed",
                                 deploy="computable_not_logged", id="e0.sens")
        b = of["sensitivity"]["value"]["content"]
        of["blocking"] = A.ev(A.E0, {"bounds": b["blocking"], "clearance_binding": b["clearance_binding"]}, post, status="recomputed",
                              deploy="computable_not_logged", id="e0.block")
    elif kind == "no_plan":
        of["planner_result"] = A.ev(A.E0, {"action": p_rt["action"], "reason": p_rt.get("reason"), "nodes": p_rt.get("nodes")}, tap, deploy="logged")
        if "direct_moves" in p_rc:
            sens = [A.move_sensitivity(s) for s in p_rc["direct_moves"]["A"]]
            of["direct_move_sensitivity"] = A.ev(A.E0, sens, post + ": each unsatisfied object's direct move", status="recomputed",
                                                 deploy="computable_not_logged", id="e0.sens")
        else:
            of["direct_move_sensitivity"] = A.missing(A.E0, "not recorded", "computable_not_logged")
        of["blocking_object"] = A.missing(A.E0, "not produced by the component", "not_produced", needs="search-level explanation (UModel.diagnose is per move)")
    else:
        i = p_rt["object"]
        of["commanded"] = A.ev(A.E0, {"object": i, "target": p_rt["target"], "candidate": p_rt["candidate"]}, tap, deploy="computable_not_logged")
        nxt = next((q for q in pts_rt[k + 1:]), None)                     # AFTER the decision: goes to a later-look step (R144 P1A-D1)
        if nxt is not None and nxt["st"][i][3] == 0:
            placed = A.ev(A.E1, math.hypot(nxt["st"][i][0] - p_rt["target"][0], nxt["st"][i][1] - p_rt["target"][1]),
                          "the deployed controller's next look: estimate of the moved object minus its target", deploy="computable_not_logged")
        else:
            placed = A.missing(A.E1, "not observable at run time", "requires_action",
                               needs="a look after the move that re-sees the moved object" if nxt is not None else "a look after the move")
        rt["execution"]["monitor_and_completion"] = A.missing(A.E0, "not observable at run time", "not_produced",
                                                              needs="no runtime monitor; the testbed's monitor and completion flag read simulator truth (in privileged)")

    # ---- diagnostic steps
    if "consistent" in p_rc:
        out = {"reproduced": A.ev(A.E1, bool(p_rc["consistent"]), post + ": the decision recomputed on the copied estimate",
                                  status="recomputed", deploy="requires_action", id=f"e1.same.{k}"),
               "consistent": A.ev(A.E1, bool(p_rc["consistent"]), "one copy (no repeat)", status="recomputed", deploy="requires_action")}
        if kind == "refused_move":
            out["replan_on_same_estimate"] = A.ev(A.E1, p_rc["replan"]["A"]["action"], post, status="recomputed", deploy="requires_action")
            out["rest_of_plan_on_same_estimate"] = A.ev(A.E1, p_rc["rest_of_plan"]["A"], post, status="recomputed", deploy="requires_action")
        A.add_step(r, "P_same", "control: the refusal must reproduce on the same estimate before any other probe is read",
                   ["e0.look"], out, executed_at="retrospective_copy")
    if kind == "executed_move":
        A.add_step(r, "next_look", "the deployed controller's own next look after the move (not a diagnostic action; available only after the decision)",
                   ["e0.look"], {"observed_placement_error_m": placed}, executed_at="runtime" if placed["status"] != "missing" else None)
    for probe, what, needs in (("P_look", "k fresh looks of the moving object and the blocker, then replan on each", "live observation"),
                               ("P_view", "the overview second view, then replan", "live observation from another viewpoint"),
                               ("P_relax", "replan on the original estimate with the blocking bound relaxed by a declared delta", "the planner with kinematics (simulator process)")):
        if kind != "executed_move":
            A.add_step(r, probe, what, ["e0.look"], {"result": A.missing(A.E1, "not attempted", "requires_action", needs=needs)}, executed_at=None)
    rt["missing_evidence"] = [
        {"item": "re-observation of the moving object and its blocker", "discriminates": ["H_est", "H_boundary", "H_bound"], "obtainable_by": "P_look"},
        {"item": "a second viewpoint", "discriminates": ["H_est", "H_boundary"], "obtainable_by": "P_view"},
        {"item": "replan with the blocking bound relaxed", "discriminates": ["H_bound", "H_cap"], "obtainable_by": "P_relax"},
        {"item": "estimate uncertainty (covariance)", "discriminates": ["H_est", "H_boundary"], "obtainable_by": None},
        {"item": "observation time stamps", "discriminates": ["H_scene"], "obtainable_by": None},
    ] if kind != "executed_move" else [
        {"item": "a look after the move with the result checked against the target", "discriminates": ["H_exec", "H_est"], "obtainable_by": "P_look"}]

    # ---- privileged (E2)
    full = x["points"][k]
    P = r["privileged"]
    src = "F060 oracle arms and references (simulator truth); evaluation only"
    P["truth_poses"] = A.ev(A.E2, full["truth"], src, deploy="oracle_only")
    P["true_extra"] = A.ev(A.E2, full["true_extra"], src, deploy="oracle_only") if full.get("true_extra") is not None else A.ev(A.E2, "none", src, deploy="oracle_only")
    P["harness_event"] = A.ev(A.E2, x["episode"]["event"] or "none", "harness injection record", deploy="oracle_only")
    P["episode_end"] = A.ev(A.E2, x["episode"]["end"], "episode record (monitor and goal check read truth)", deploy="oracle_only")
    if kind == "executed_move":
        P["move_outcome"] = A.ev(A.E2, full["outcome"], "simulator monitor and true final pose", deploy="oracle_only")
        P["category"] = A.ev(A.E2, "move_failed", "privileged move outcome", deploy="oracle_only")
    else:
        keep = ("option", "action", "reason", "geometry_m", "carry_m", "feasible")              # the verdicts and margins; full arms stay in the traces
        P["arms"] = A.ev(A.E2, {a: {k: full[a][k] for k in keep if k in full[a]} for a in ("B1", "B2", "B3") if a in full}, src + " (summary)", deploy="oracle_only")
        for key in ("pose_error", "chain"):
            if key in full:
                P[key] = A.ev(A.E2, full[key], src, deploy="oracle_only")
        if "completeness" in full:
            P["completeness"] = A.ev(A.E2, {v: r["action"] for v, r in full["completeness"].items()}, src + " (plan on the true scene, one setting changed)", deploy="oracle_only")
        if "reference" in full:
            ref = full["reference"]
            P["reference_execution"] = A.ev(A.E2, {"move": None if ref.get("move") is None else {k: ref["move"][k] for k in ("ok", "clean", "repeatable")},
                                                   "sequences": [{k: q[k] for k in ("found_with", "planned_moves", "end", "complete")} for q in ref.get("sequences", [])]},
                                            "scripted experts executed from the copied simulator state (summary)", deploy="oracle_only")
        P["offline_reference"] = A.ev(A.E2, offline_reference(kind, full, tau, task["objects"]), "att2_backfill.offline_reference (provisional)", deploy="oracle_only")
        P["category"] = A.ev(A.E2, kind + ("_terminal" if full["terminal"] else "_replanned"), "episode record", deploy="oracle_only")
    return r


def failure_decisions(x, pts_rt):
    """Indices of the decisions that become records:
    - every refused move;
    - a terminal no-plan that is not the deployed replan of a refusal;
    - every move whose outcome failed (a stratum chosen from privileged outcomes; the controller does not know it)."""
    out = []
    for k, p in enumerate(pts_rt):
        if p["kind"] == "refusal":
            out.append(k)
        elif p["kind"] == "plan" and p["action"] != "SELECT" and p.get("terminal"):
            out.append(k)
        elif p["kind"] == "move":
            o = x["points"][k]["outcome"]
            if not o["complete"] or o["stop"]:
                out.append(k)
    return out


def load():
    rows = [json.loads(l) for f in DIAG for l in f.open()]
    return rows


def run(write=True):
    rows = load()
    # look-to-look prior per level, from runtime estimates only (truth used only for the disturbance count)
    l2l, skipped = defaultdict(list), Counter()
    for x in rows:
        ep_rt = runtime_episode(x["episode"], x["level"])
        pts_rt = [runtime_point(p)[0] for p in x["points"]]
        d, s = look_to_look(ep_rt, pts_rt, [p["truth"] for p in x["points"]])
        l2l[x["level"]] += d
        skipped[x["level"]] += s
    tau = {lv: quantile([a for a, _ in v if a < GROSS_M], TAU_QUANTILE) for lv, v in l2l.items()}
    noise, mad_tau = {}, {}
    for lv, v in l2l.items():
        a = [d for d, _ in v]
        med = quantile(a, 0.5)
        mad = quantile([abs(d - med) for d in a], 0.5)
        mad_tau[lv] = med + 3 * 1.4826 * mad
        noise[lv] = {"pairs": len(v), "median_m": med, "max_m": max(a), "identical_snapshots_skipped": skipped[lv],
                     "at_or_above_gross": sum(1 for d in a if d >= GROSS_M), "tau_q95_below_gross_m": tau[lv],
                     "sensitivity_median_plus_3_scaled_mad_m": med + 3 * 1.4826 * mad,
                     "validation_E2": {"truly_moved_over_1mm_at_or_above_gross": sum(1 for d, t in v if t and d >= GROSS_M),
                                       "truly_moved_over_1mm_below_gross": sum(1 for d, t in v if t and d < GROSS_M),
                                       "q95_without_truly_moved": quantile([d for d, t in v if not t], TAU_QUANTILE)}}

    recs, order_ok, n_tasks = [], 0, set()
    bodies = [0, 0.0, 0]
    for x in rows:
        task = task_spec(x["id"], x["source"])
        ep_rt = runtime_episode(x["episode"], x["level"])
        both = [runtime_point(p) for p in x["points"]]
        pts_rt, rec_pts = [b[0] for b in both], [b[1] for b in both]
        lk0 = x["episode"]["looks"][f"safe@{x['level']}"][0]
        order_ok += [e["object"] for e in lk0["error"]] == task["objects"]                 # E2 field used only to validate the adapter
        for k in failure_decisions(x, pts_rt):
            r = build(x, k, task, ep_rt, pts_rt, rec_pts, tau[x["level"]])
            A.passive_assessment(r, tau[x["level"]])
            recs.append(r)
            n_tasks.add(x["id"])
            if r["decision_kind"] == "refused_move":
                c, dm, mm = body_recheck(rec_pts[k]["A"], pts_rt[k]["st"], rec_pts[k]["radius"]["A"], pts_rt[k]["obstacles"],
                                         pts_rt[k]["object"], pts_rt[k]["target"], task["objects"])
                bodies[0] += c
                bodies[1] = max(bodies[1], dm)
                bodies[2] += mm
    invalid = {r["id"]: A.validate(r) for r in recs if A.validate(r)}
    tasks = sorted(TASKS.glob("f[12]/*.json"))
    summary = {"inputs": {f"traces/v2/f060/diag/{f.name}": hashlib.sha256(f.read_bytes()).hexdigest() for f in DIAG},
               "task_inputs": {f"traces/v2/f059/tasks/{f.parent.name}/{f.name}": hashlib.sha256(f.read_bytes()).hexdigest() for f in tasks},
               "episodes": len(rows), "tasks_with_records": len(n_tasks), "records": len(recs), "invalid_records": invalid,
               "look_object_order_matches_task_order": f"{order_ok}/{len(rows)}",
               "look_to_look_m": noise, "tau_quantile": TAU_QUANTILE, "gross_m": GROSS_M,
               "body_recheck": {"entries_checked": bodies[0], "max_abs_difference_m": bodies[1], "neighbour_mismatches": bodies[2]},
               "categories": dict(Counter(r["privileged"]["category"]["value"] for r in recs)),
               "availability": availability(recs), "same_estimate": same_estimate(recs, rows),
               "blocking": blocking(recs), "passive": passive(recs), "offline_reference": reference(recs),
               "f060_cross_check": f060_check(recs), "mad_sensitivity": mad_sensitivity(recs, mad_tau),
               "reference_stability": stability(recs)}
    if write:
        with OUT_RECORDS.open("w") as f:
            for r in recs:
                f.write(json.dumps(r, sort_keys=True) + "\n")
        OUT_SUMMARY.write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n")
    return recs, summary


# ------------------------------------------------------------------ summaries
def _norm(path):
    import re
    return re.sub(r"\[\d+\]", "[]", path)


def availability(recs):
    """Per runtime field and category: present (recorded or recomputed) or missing, with class and deployment status."""
    tab = defaultdict(lambda: defaultdict(Counter))
    meta = {}
    for r in recs:
        cat = r["privileged"]["category"]["value"]
        for path, x in A._leaves(r["runtime"]):
            p = _norm(path)
            tab[p][cat][x["status"]] += 1
            meta[p] = {"class": x["ev"], "deploy": x["deploy"]}
    return {p: {"class": meta[p]["class"], "deploy": meta[p]["deploy"], "by_category": {c: dict(v) for c, v in cats.items()}} for p, cats in sorted(tab.items())}


def same_estimate(recs, rows):
    pts = [p for x in rows for p in x["points"]]
    steps = [s for r in recs for s in r["runtime"]["diagnostic_steps"] if s["probe"] == "P_same"]
    return {"all_decisions_reproduced": f"{sum(1 for p in pts if p['consistent'])}/{len(pts)}",
            "failure_records_with_P_same": len(steps), "reproduced": sum(1 for s in steps if s["outcome"]["reproduced"]["value"]),
            "executed_at": "retrospective_copy (F060 analysis); not re-run here: the planner needs the robot kinematics in the simulator process"}


def blocking(recs):
    c, near = Counter(), Counter()
    for r in recs:
        if r["decision_kind"] != "refused_move":
            continue
        s = r["runtime"]["observed_failure"]["sensitivity"]["value"]["content"]
        c["+".join(s["blocking"]) or "none"] += 1
        if s["clearance_binding"]:
            near[s["clearance_binding"]["part"] + "/" + ("extra" if s["clearance_binding"]["neighbour"] == "extra" else "task object")] += 1
    return {"blocking_bounds": dict(c), "clearance_binding_part": dict(near)}


def passive(recs):
    out = defaultdict(Counter)
    for r in recs:
        cat = r["privileged"]["category"]["value"]
        a = r["runtime"]["assessment"]
        out[cat][f"{a['status']}/{a['intervention']}"] += 1
        for h in r["runtime"]["hypotheses"]:
            if h["status"] == "supported":
                out[cat][f"supported {h['h']}"] += 1
    return {k: dict(v) for k, v in out.items()}


def reference(recs):
    out = defaultdict(Counter)
    agree = Counter()
    for r in recs:
        ref = r["privileged"].get("offline_reference")
        if not ref:
            continue
        cat = r["privileged"]["category"]["value"]
        lab = "+".join(ref["value"]["label"])
        out[cat][lab] += 1
        sup = {h["h"] for h in r["runtime"]["hypotheses"] if h["status"] == "supported"}
        if "H_boundary" in sup:
            agree["passive supports H_boundary: reference " + lab] += 1
    units = defaultdict(set)
    for r in recs:
        ref = r["privileged"].get("offline_reference")
        if ref and r["privileged"]["category"]["value"] == "refused_move_terminal":
            units["+".join(ref["value"]["label"])].add(r["unit"])
    scene = Counter()
    for r in recs:
        ref = r["privileged"].get("offline_reference")
        if ref and r["decision_kind"] == "refused_move":
            scene[f"runtime changed_since_plan={r['runtime']['estimate']['changed_since_plan']['value']} / reference H_scene={'H_scene' in ref['value']['label']}"] += 1
    return {"by_category": {k: dict(v) for k, v in out.items()}, "passive_boundary_vs_reference": dict(agree), "scene_flag_vs_reference": dict(scene),
            "terminal_refusal_tasks_per_label": {k: len(v) for k, v in units.items()}}


def f060_check(recs):
    t = [r for r in recs if r["privileged"]["category"]["value"] == "refused_move_terminal"]
    clean = sum(1 for r in t if r["privileged"]["reference_execution"]["value"]["move"]["clean"])
    return {"terminal_refusals": len(t), "reference_move_clean": clean, "f060_summary_says": "48 referenced refusals, 45 false infeasibility"}


if __name__ == "__main__":
    recs, s = run()
    print(json.dumps({k: s[k] for k in ("records", "tasks_with_records", "invalid_records", "categories", "body_recheck", "f060_cross_check",
                                       "look_object_order_matches_task_order", "same_estimate")}, indent=1))
