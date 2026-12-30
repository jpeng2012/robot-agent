#!/usr/bin/env python3
"""SCALE001-M10 capability transfer, fallback task, stage C1: pi0.5 baseline of RoboTwin put_object_cabinet. TRUSTED SIDE.
$0, no model request. Protocol (frozen before any launch): docs/scale001/m10/transfer/cabinet/C1_PROTOCOL.md. Assessment:
docs/scale001/m10/transfer/cabinet/C0_ASSESSMENT.md.

  ../external/scale001/policy-venv/bin/python -B m10_tr_cab.py check      CPU: pre-launch validation (no simulator)
  ../external/scale001/policy-venv/bin/python -B m10_tr_cab.py manifest   what the written authorization must repeat
  ../external/scale001/policy-venv/bin/python -B m10_tr_cab.py run        one generator run, one baseline launch, at most one
                                                                          conditional engineering retry; once, under the authorization
  ../external/scale001/policy-venv/bin/python -B m10_tr_cab.py finish     CPU: c1_result.json (stages, evaluator checks, gates)

A THIN ADAPTER over the frozen microwave baseline runner m10_mw_e0.py, loaded under another module name and not edited, exactly
as the laptop stage m10_tr_t1.py did: its plans, guard, driver configuration, generator step, launch, classification, retry
rule, run record and run-once rule are used as they are, with this task's constants. New here, and nothing else:
  - the launcher docs/scale001/m10/transfer/run_tr_cab.sh (the frozen launcher with the adapter m10_tr_cab_serve.py as server);
  - the trusted drawer stages from the frozen privileged recorder (handle contact, movement, reference opening) beside the
    official outcome, and the object stages after them;
  - the evaluator consistency check (the adapter's two scene values against two independent records and the official flag
    against the recomputed check);
  - this stage's gates.
Nothing writes an agent file. The scripted expert is neither read nor called by this module or by the adapter (the frozen
instruction generator runs the task's description step with motion disabled; its reported arm is a cross-check only)."""
import importlib.util
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import m10_tr_cab_serve as SV  # noqa: E402
import m10_tr_serve as LSV  # noqa: E402


def _base():
    spec = importlib.util.spec_from_file_location("m10_mw_e0_trc", ROOT / "m10_mw_e0.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["m10_mw_e0_trc"] = m
    spec.loader.exec_module(m)
    return m


B = _base()
TS = B.TS
STAGE, TASK = "m10_tr_c1", SV.TASK
SEEDS = list(range(17000, 17020))
RESERVED = (17100, 17139)                                  # held-out block of this task: never run, never inspected, never in an agent file
DOCS = ROOT / "docs/scale001/m10/transfer/cabinet"
LAUNCHER = ROOT / "docs/scale001/m10/transfer/run_tr_cab.sh"
FROZEN_LAUNCHER = B.LAUNCHER                               # run_ts3r3.sh
LAUNCHER_SHA256 = "067623b6770fecb8a8740ec8cdbad6cadb1a1990cec2d1415785d7e43a891d7e"
MODEL = DOCS / "cabinet_model.json"

# ------------------------------------------------------------------ the official rule (envs/put_object_cabinet.py) and tolerances
XY_M, Z_LO_M, Z_HI_M = 0.05, 0.007, 0.12                   # |object - point| < 0.05 in x and in y; 0.007 < z - origin_z < 0.12; the object arm's gripper open
BOUNDARY, P_TOL, LIMIT_TOL_M = 1e-6, 2e-6, 1e-3            # recorder rounding: closer than BOUNDARY to a threshold is undecidable
LATCH_TOL_M = 0.01                                         # the task latches success inside a step; the row after it may sit this far outside
MOVE_M = 0.01                                              # drawer movement: above record noise, below any useful opening (5.6% of travel)
LIFT_M = 0.02                                              # object carried: this far above its resting height while a finger touches it
G1_MIN, G3_MIN_AT_DRAWER, G3_MIN_SUCCESSES = 18, 5, 3
AT_DRAWER = ("drawer_contact_no_movement", "drawer_partial_opening")
CLASSES = ("success", "drawer_open_placement_failure", "other_drawer_moved", "no_drawer_contact") + AT_DRAWER

B.STAGE, B.TASK, B.SEEDS, B.RESERVED = STAGE, TASK, SEEDS, RESERVED
B.LABEL, B.RETRY_LABEL, B.INSTR_TAG = "tr_c1", "tr_c1_x", "tr_c1"
B.DOCS, B.PROTOCOL, B.VARIANTS, B.AUTH = DOCS, DOCS / "C1_PROTOCOL.md", MODEL, DOCS / "c1_authorization.json"
B.INSTR, B.RESULT = DOCS / "instructions_tr_c1.json", DOCS / "c1_result.json"
B.WORK = B.EXT / "out/m10trc"
B.LEDGER, B.RUN_RECORD, B.CLAIM = B.WORK / "gpu_ledger_c1.jsonl", B.WORK / "run_c1.json", B.WORK / "c1.claim"
B.LAUNCHER, B.LAUNCHER_SHA256 = LAUNCHER, LAUNCHER_SHA256
B.MODULES = B.MODULES + ["m10_mw_e0.py", "m10_tr_cab.py", "m10_tr_cab_serve.py", "m10_tr_serve.py"]
_manifest, _refusal = B.manifest, B.refusal


def _num(v):
    return type(v) in (int, float) and math.isfinite(v)


def _vec(v, n=3):
    return isinstance(v, list) and len(v) >= n and all(_num(x) for x in v[:n])


def model():
    return json.loads(MODEL.read_text())


def q_ref(m=None):
    return (m or model())["derived"]["reference_opening_m"]


# ------------------------------------------------------------------ the trusted drawer label (from the frozen privileged recorder)
def drawer(hdr, m):
    """The target drawer of a privileged header: ({articulation, index, joint, lower, upper, link, other_links, others}, None)
    or (None, why). Exactly one articulation must have the model's three joints with the model's limits."""
    arts = hdr.get("articulations") if isinstance(hdr, dict) else None
    if not isinstance(arts, list) or not all(isinstance(a, dict) and isinstance(a.get("joints"), list) for a in arts):
        return None, "the header has no well-formed articulation list"
    M, hit = m["model"], []
    for a in arts:
        lim = a.get("limits")
        if a["joints"] != M["joints"] or not isinstance(lim, list) or len(lim) != len(M["joints"]) or type(a.get("name")) is not str or not a["name"]:
            continue
        if all(isinstance(x, list) and len(x) == 2 and all(_num(v) for v in x) and all(abs(v - w) <= LIMIT_TOL_M for v, w in zip(x, M["limit_m"])) for x in lim):
            hit.append(a)
    if len(hit) != 1:
        return None, ("no articulation has the cabinet's three joints and limits" if not hit else f"{len(hit)} articulations match (ambiguous)")
    a, t = hit[0], M["target_drawer"]
    i = a["joints"].index(t["joint"])
    return {"articulation": a["name"], "index": i, "joint": t["joint"], "lower": a["limits"][i][0], "upper": a["limits"][i][1], "link": t["link"],
            "other_links": list(M["other_drawer_links"]), "others": [k for k in range(len(a["joints"])) if k != i]}, None


def _tri(v, limit, below=True):
    """True/False for v strictly below (or above) limit; None when closer to it than the recorder's rounding."""
    if v is None or abs(v - limit) < BOUNDARY:
        return None
    return v < limit if below else v > limit


def _and(*xs):
    return False if any(x is False for x in xs) else (None if any(x is None for x in xs) else True)


def recheck(e, arm, z0):
    """The official check recomputed from one adapter row: (position terms, all terms), each True, False or None."""
    o, p = e["object"], e["point"]
    pos = _and(_tri(abs(o[0] - p[0]), XY_M), _tri(abs(o[1] - p[1]), XY_M), _tri(o[2] - z0, Z_LO_M, below=False), _tri(o[2] - z0, Z_HI_M))
    return pos, _and(pos, bool(e[f"open_{arm}"]))


def evaluator_state(D, obj, hdr, rows, ehdr, erows, official_success, instr_arm):
    """('ok' | 'missing_state' | 'inconsistent_state', why, notes) for one official episode. rows: the privileged rows 0..M;
    ehdr, erows: the adapter's header and rows 0..M (None, [] when the file is absent). obj: the object's key in the privileged
    rows, or None. notes are reported and never fail."""
    notes = []
    if not isinstance(ehdr, dict) or ehdr.get("kind") != "header" or ehdr.get("arm") not in ("left", "right") or not _num(ehdr.get("origin_z")):
        return "missing_state", "the adapter wrote no header with an arm and a resting height", notes
    if ehdr.get("task") != hdr.get("task") or ehdr.get("seed") != hdr.get("seed"):
        return "inconsistent_state", "the adapter's record is of another task or seed", notes
    if len(erows) != len(rows):
        return "missing_state", f"the adapter wrote {len(erows)} rows for {len(rows)} privileged rows", notes
    for k, e in enumerate(erows):
        if not isinstance(e, dict) or "error" in e or not (_vec(e.get("object")) and _vec(e.get("point")) and _vec(e.get("drawers"), 3) and _num(e.get("origin_z_now"))
                                                          and e.get("arm_now") in ("left", "right") and type(e.get("open_left")) is bool and type(e.get("open_right")) is bool):
            return "missing_state", f"adapter row {k} is incomplete" + (f" ({e.get('error')})" if isinstance(e, dict) and e.get("error") else ""), notes
    arm, z0 = ehdr["arm"], ehdr["origin_z"]
    if any(e["arm_now"] != arm or abs(e["origin_z_now"] - z0) > P_TOL for e in erows):
        return "inconsistent_state", "the arm or the resting height changed during the episode", notes
    try:
        a1, z1 = SV.scene_state(ehdr.get("object_position"))
    except ValueError:
        return "missing_state", "the adapter's header has no object position", notes
    if a1 != arm or abs(z1 - z0) > P_TOL:
        return "inconsistent_state", "the recorded values are not the rule applied to the recorded position", notes
    p0 = (rows[0].get("objects") or {}).get(obj) if obj is not None else None
    if not _vec(p0):
        return "missing_state", "the privileged record holds no position of the task object", notes
    if SV.scene_state(p0[:3])[0] != arm or abs(p0[2] - z0) > P_TOL:
        return "inconsistent_state", "the arm or resting height recomputed from the privileged record differs", notes
    if instr_arm is None:
        notes.append("the instruction generator reported no arm for this seed")
    elif instr_arm != arm:
        return "inconsistent_state", f"the instruction generator reports the {instr_arm} arm for the object", notes
    off = [r.get("is_success") for r in rows]
    for k, (e, r) in enumerate(zip(erows, rows)):
        po, q = (r.get("objects") or {}).get(obj), B.door_angle(r, D)
        if not _vec(po) or q is None:
            return "missing_state", f"privileged row {k} lacks the object or the drawer", notes
        if abs(e["drawers"][D["index"]] - q) > P_TOL or any(abs(a - b) > P_TOL for a, b in zip(e["object"], po[:3])):
            return "inconsistent_state", f"the adapter's record differs from the privileged record at row {k}", notes
        if e.get("is_success") != off[k]:
            return "inconsistent_state", f"the two records hold different success flags at row {k}", notes
    last = len(rows) - 1
    if any(off[k] is True for k in range(last)):
        return "inconsistent_state", "a success flag before the last row", notes
    if bool(off[last]) != bool(official_success):
        return "inconsistent_state", "the client's outcome differs from the server's last flag", notes
    for k in range(1, len(rows)):
        e = erows[k]
        rep = recheck(e, arm, z0)[1]
        if rep is None or rep == bool(off[k]):
            continue
        o, p = e["object"], e["point"]
        if (off[k] is True and k == last and e[f"open_{arm}"] and max(abs(o[0] - p[0]), abs(o[1] - p[1])) < XY_M + LATCH_TOL_M
                and Z_LO_M - LATCH_TOL_M < o[2] - z0 < Z_HI_M + LATCH_TOL_M):
            notes.append("success latched inside the last step")
            continue
        return "inconsistent_state", f"the success flag differs from the recomputed check at row {k}", notes
    if official_success and erows[last]["drawers"][D["index"]] < MOVE_M:
        return "inconsistent_state", "official success with the target drawer closed", notes
    return "ok", None, notes


def classify(e, ref):
    """The diagnostic class of one labelled episode for the opening reference ref (metres). Pure."""
    if e["status"] == "official_success":
        return "success"
    if e["drawer_max"] >= ref:
        return "drawer_open_placement_failure"
    if e["drawer_max"] < MOVE_M and e["other_drawer_max"] >= MOVE_M:
        return "other_drawer_moved"
    if not e["drawer_contact_rows"]:
        return "no_drawer_contact"
    return "drawer_contact_no_movement" if e["drawer_max"] < MOVE_M else "drawer_partial_opening"


def label(hdr, rows, ehdr, erows, official_success, instr_arm, m=None):
    """One official episode: the trusted drawer stages, the object stages, the evaluator state. Pure. The class is added by
    gates() (it depends on the opening reference)."""
    m = m or model()
    D, why = drawer(hdr, m)
    if D is None:
        return {"label_ok": False, "why": why}
    q = [B.door_angle(r, D) for r in rows]
    if not rows or any(x is None for x in q):
        return {"label_ok": False, "why": "a row has no finite drawer position", "drawer": D}
    ents = sorted((rows[0].get("objects") or {}))
    name = (ehdr or {}).get("object_name") if isinstance(ehdr, dict) else None
    obj = name if name in ents else (ents[0] if len(ents) == 1 else None)
    state, swhy, notes = evaluator_state(D, obj, hdr, rows, ehdr, erows or [], official_success, instr_arm)
    fingers = {a: set(v) for a, v in (hdr.get("finger_links") or {}).items() if a in ("left", "right") and isinstance(v, list)}

    def touch(r, targets):
        out = set()
        for c in r.get("contacts") or []:
            if isinstance(c, list) and len(c) >= 2:
                for x, y in ((c[0], c[1]), (c[1], c[0])):
                    out |= {a for a, f in fingers.items() if x in f and y in targets}
        return out
    at = [touch(r, {D["link"]}) for r in rows]
    others = [max((r["articulations"][D["articulation"]]["qpos"][k] for k in D["others"]), default=0.0) for r in rows]
    res = {"label_ok": True, "drawer": D, "object_entity": obj, "evaluator_state": state, "evaluator_why": swhy, "notes": notes,
           "drawer_reset": round(q[0], 6), "drawer_max": round(max(q), 6), "drawer_end": round(q[-1], 6), "travel_fraction_max": round(max(q) / (D["upper"] - D["lower"]), 4),
           "first_move_row": next((k for k, x in enumerate(q) if x >= MOVE_M), None), "first_reference_row": next((k for k, x in enumerate(q) if x >= q_ref(m)), None),
           "drawer_contact_rows": sum(bool(a) for a in at), "first_drawer_contact_row": next((k for k, a in enumerate(at) if a), None),
           "drawer_contact_arms": sorted(set().union(*at)) if at else [], "other_drawer_contact_rows": sum(bool(touch(r, set(D["other_links"]))) for r in rows),
           "other_drawer_max": round(max(others), 6), "object_arm": None, "drawer_arm_by_design": None}
    if state == "ok":
        arm, z0 = ehdr["arm"], ehdr["origin_z"]
        held = [bool(touch(r, {obj})) for r in rows]
        rise = [e["object"][2] - z0 for e in erows]
        pos = [recheck(e, arm, z0)[0] for e in erows]
        xy = [_and(_tri(abs(e["object"][0] - e["point"][0]), XY_M), _tri(abs(e["object"][1] - e["point"][1]), XY_M)) for e in erows]
        res.update(object_arm=arm, drawer_arm_by_design="left" if arm == "right" else "right", object_model=ehdr.get("object_model"),
                   object_contact_rows=sum(held), object_carried=any(h and z >= LIFT_M for h, z in zip(held, rise)), object_rise_max=round(max(rise), 6),
                   object_over_point=any(x is True for x in xy), object_in_window=any(p is True for p in pos),
                   in_window_gripper_closed=any(p is True and not e[f"open_{arm}"] for p, e in zip(pos, erows)),
                   drawer_at_success=round(q[-1], 6) if official_success else None)
    return res


# ------------------------------------------------------------------ gates (C1_PROTOCOL.md section 6)
def _gate_set(off, ref):
    cls = {c: 0 for c in CLASSES}
    for e in off:
        c = classify(e, ref) if e.get("label_ok") else "unlabelled"
        cls[c] = cls.get(c, 0) + 1
    succ, at_drawer = cls["success"], sum(cls[c] for c in AT_DRAWER)
    opened = succ + cls["drawer_open_placement_failure"]
    return {"reference_opening_m": ref, "classes": cls, "at_drawer_failures": at_drawer, "reached_reference_or_completed": opened,
            "G3_drawer_gap": at_drawer >= G3_MIN_AT_DRAWER, "G3b_completion_follows_opening": opened > 0 and 2 * succ >= opened,
            "G3c_preservation_cases": succ >= G3_MIN_SUCCESSES}


def gates(n_instr, eps, ref=None):
    """eps: one row per planned seed with "status" and, for official episodes, the label and observation results. Pure. The
    opening-dependent gates are evaluated at the model's reference opening and, when an official success opened the drawer less
    than that, also at the smallest opening among the official successes; GO needs them at both."""
    ref = q_ref() if ref is None else ref
    off = [e for e in eps if e["status"] in ("official_success", "official_failure")]
    lab = [e for e in off if e.get("label_ok")]
    succ = [e for e in off if e["status"] == "official_success"]
    missing = {k: sum(e["status"] == k for e in eps) for k in ("no_instruction", "interrupted", "unstarted", "ambiguous", "not_run")}
    sets = [_gate_set(off, ref)]
    low = min((e["drawer_max"] for e in succ if e.get("label_ok")), default=None)
    if low is not None and low < ref:
        sets.append(_gate_set(off, low))
    g1 = n_instr >= G1_MIN and len(off) >= G1_MIN and missing["ambiguous"] == 0
    g2 = bool(off) and all(e.get("label_ok") and e.get("evaluator_state") == "ok" for e in off)
    g3, g3b, g3c = (all(s[k] for s in sets) for k in ("G3_drawer_gap", "G3b_completion_follows_opening", "G3c_preservation_cases"))
    g5 = bool(off) and all(e.get("observations_missing") is None for e in off)
    main, fail = sets[0], len(off) - len(succ)
    unsuitable = [w for ok, w in (
        (fail >= G3_MIN_AT_DRAWER, "the policy leaves no gap (too few failures)"),
        (fail < G3_MIN_AT_DRAWER or g3, "the failures are not at the drawer (reaching, the wrong drawer, or the object and placement stages)"),
        (g3c, "too few successes to check preservation"),
        (g3b, "placement after a sufficient opening mostly fails, so a drawer repair would not show in task completion")) if not ok]
    by_arm = {}
    for e in lab:
        d = by_arm.setdefault(str(e.get("drawer_arm_by_design")), {c: 0 for c in CLASSES})
        d[classify(e, ref)] += 1
    return {"G1_evaluator_compatibility": g1, "G2_evaluator_state_and_label": g2, "G3_drawer_gap": g3, "G3b_completion_follows_opening": g3b,
            "G3c_preservation_cases": g3c, "G5_observations": g5, "go": g1 and g2 and g3 and g3b and g3c and g5, "official": len(off),
            "official_successes": len(succ), "official_failures": fail, "missing_not_failures": missing, "instructions": n_instr,
            "unsuitable_because": unsuitable, "at_reference": main, "at_smallest_successful_opening": sets[1] if len(sets) > 1 else None,
            "G4_diagnostic_by_drawer_arm_by_design": by_arm,
            "G4_at_drawer_failures_with_left_drawer_arm": sum(classify(e, ref) in AT_DRAWER and e.get("drawer_arm_by_design") == "left" for e in lab),
            "G4_successes_within_upstream_step_limit": sum(e.get("steps", 10 ** 9) <= model()["step_limit"]["upstream"] for e in succ),
            "evaluator_states": {k: sum(e.get("evaluator_state") == k for e in off) for k in ("ok", "missing_state", "inconsistent_state")},
            "latched_inside_last_step": sum("success latched inside the last step" in (e.get("notes") or []) for e in off)}


def manifest():
    m = _manifest()
    m.pop("door_label")
    M = model()
    m["drawer_label"] = {"selected_by": "the one articulation with the cabinet's three joints and limits; target joint and link from the model file", "target": M["model"]["target_drawer"],
                         "limit_m": M["model"]["limit_m"], "move_m": MOVE_M, "reference_opening_m": q_ref(M), "lift_m": LIFT_M, "limit_tolerance_m": LIMIT_TOL_M,
                         "boundary": BOUNDARY, "latch_tolerance_m": LATCH_TOL_M}
    m["official_check"] = {"xy_m": XY_M, "z_above_origin_m": [Z_LO_M, Z_HI_M], "gripper": "the object arm's gripper open", "unchanged": True}
    m["evaluator"] = {"adapter": "m10_tr_cab_serve.py", "scene_values": "arm_tag: right if the object's x > 0 else left; origin_z: the object's z; both at reset",
                      "frozen_launcher": str(FROZEN_LAUNCHER.relative_to(ROOT)), "frozen_launcher_sha256": B.sha(FROZEN_LAUNCHER),
                      "trusted_record": "privileged/evalcheck_<task>_seed<seed>_ep<NN>.jsonl"}
    m["classes"] = {"all": list(CLASSES), "at_drawer": list(AT_DRAWER)}
    m["gates"] = {"G1_min_instructions_and_official_outcomes": G1_MIN,
                  "G2": "in every official episode: drawer label derivable and evaluator state ok",
                  "G3_min_at_drawer_failures": G3_MIN_AT_DRAWER, "G3b": "at least half of the episodes that reached the reference opening or completed are official successes",
                  "G3c_min_successes": G3_MIN_SUCCESSES,
                  "two_references": "G3, G3b and G3c must hold at the model's reference opening and, when an official success opened less, also at the smallest opening among official successes",
                  "G4": "diagnostic only (classes by designed drawer arm, left-arm at-drawer failures, successes within 700 steps); never a gate",
                  "G5": "agent-visible records complete in every official episode"}
    return json.loads(json.dumps(m))


def refusal():
    why = _refusal()
    return why.replace("E0", "C1") if why else None


B.manifest, B.refusal = manifest, refusal


def instruction_arms():
    """{seed: 'left' | 'right' | None}: the object arm in the frozen instruction generator's episode parameters ({a})."""
    d = json.loads(B.INSTR.read_text())["pairs"] if B.INSTR.exists() else {}
    out = {s: ((d.get(f"{TASK}|{s}") or {}).get("episode_params") or {}).get("{a}") for s in SEEDS}
    return {s: (v if v in ("left", "right") else None) for s, v in out.items()}


def finish():
    """CPU only. As the reused runner's finish(): the evidence launch is re-verified against the hashes committed at
    classification, then every official episode is labelled and checked, then the gates. No valid record, no gate result."""
    import m10_ts3_outcome as OC
    run = json.loads(B.RUN_RECORD.read_text()) if B.RUN_RECORD.exists() else None
    res = {"stage": STAGE, "task": TASK, "run": run, "record_problem": B.record_problem(run), "gates": None, "episodes": []}
    s = B.final_step(run) if run else None
    if res["record_problem"] is None and s is not None and s.get("phase") == "classified":
        ins, arms, plan, m = B.instructions(), instruction_arms(), B.plans(s["seeds"]), model()
        with B.task_records():
            snap = OC.Snapshot(B.RUNS / s["step"])
            st = OC.launch(snap, plan, ins)
            if snap.hashes() != s["evidence"]:
                res["record_problem"] = "the launch evidence differs from the hashes committed at classification"
            else:
                by = {e["seed"]: e for e in st["episodes"]}
                for seed in SEEDS:
                    e = by.get(seed)
                    row = {"seed": seed, "status": "no_instruction" if not ins.get(seed) else (e["status"] if e else "not_run"), "reason": (e or {}).get("reason")}
                    if e and e["status"] in OC.OFFICIAL:
                        prow, _ = snap.jsonl(TS.priv_file(snap.run, seed, e["index"]))
                        hdr = prow[0]
                        body = prow[1:-1] if prow[-1].get("kind") == "trailer" else prow[1:]
                        try:
                            erow, _ = snap.jsonl(snap.run / "privileged" / f"evalcheck_{TASK}_seed{seed}_ep{e['index']:02d}.jsonl")
                        except Exception:  # noqa: BLE001
                            erow = []
                        lab = label(hdr, body, erow[0] if erow else None, erow[1:], e["status"] == OC.OFFICIAL_SUCCESS, arms.get(seed), m)
                        steps, _ = snap.jsonl(snap.run / "record" / f"ep{e['index']:02d}_seed{seed}" / "steps.jsonl")
                        row.update(steps=e["steps"], **lab, observations_missing=B.observations_complete(snap.run, e["index"], seed, steps, hdr))
                        if lab.get("label_ok"):
                            row["class"] = classify(row, q_ref(m))
                    res["episodes"].append(row)
                res["gates"] = gates(sum(bool(v) for v in ins.values()), res["episodes"], q_ref(m))
    res["resources"] = {"gpu_used_s": round(B.gpu_used_s(), 1), "gpu_cap_s": B.GPU_CAP_S, "storage_gb": round(B.used_storage_gb(), 4), "storage_cap_gb": B.STORAGE_CAP_GB}
    B.RESULT.write_text(json.dumps(res, indent=1, default=str) + "\n")
    return res


def launcher_diff():
    """The lines in which run_tr_cab.sh differs from the frozen launcher: [(frozen, ours)]. One is expected besides our header
    line (absent from the frozen file): the server mount."""
    a, b = FROZEN_LAUNCHER.read_text().split("\n"), LAUNCHER.read_text().split("\n")
    b = b[:1] + b[2:]                                          # our header is line 2
    return [(x, y) for x, y in zip(a, b) if x != y] + ([("length", f"{len(a)} != {len(b)}")] if len(a) != len(b) else [])


def check():
    res = B.check()
    d = launcher_diff()
    old = "-v $R/scale001_serve_m3.py:/m0/serve_m1b2.py:ro"
    new = "-v $R/m10_tr_cab_serve.py:/m0/serve_m1b2.py:ro -v $R/m10_tr_serve.py:/m0/m10_tr_serve.py:ro -v $R/scale001_serve_m3.py:/m0/scale001_serve_m3.py:ro"
    if not (len(d) == 1 and d[0][0].replace(old, new) == d[0][1] and d[0][0].count(old) == 1):
        res["bad"].append("run_tr_cab.sh is not the frozen launcher with the one server mount changed")
    try:
        LSV.body((ROOT / SV.FROZEN).read_text())
    except ValueError as e:
        res["bad"].append(str(e))
    res["bad"] = [b.replace("E0", "C1") for b in res["bad"]]
    res["ok"] = not res["bad"] and res["guard"] is None
    return res


if __name__ == "__main__":
    cmd = (sys.argv[1:] or [""])[0]
    f = {"check": check, "manifest": manifest, "run": B.run, "finish": finish}.get(cmd)
    print(json.dumps(f(), indent=1, default=str) if f else __doc__, file=sys.stderr if cmd == "run" else sys.stdout)
