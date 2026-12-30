#!/usr/bin/env python3
"""SCALE001-M10 capability transfer, stage T1: pi0.5 baseline of RoboTwin open_laptop. TRUSTED SIDE. $0, no model request.
Protocol (frozen before any launch): docs/scale001/m10/transfer/t1/T1_PROTOCOL.md. Evaluator analysis:
docs/scale001/m10/transfer/t0/T0_EVALUATOR.md.

  ../external/scale001/policy-venv/bin/python -B m10_tr_t1.py check      CPU: pre-launch validation (no simulator)
  ../external/scale001/policy-venv/bin/python -B m10_tr_t1.py manifest   what the written authorization must repeat
  ../external/scale001/policy-venv/bin/python -B m10_tr_t1.py run        one generator run, one baseline launch, at most one
                                                                         conditional engineering retry; once, under the authorization
  ../external/scale001/policy-venv/bin/python -B m10_tr_t1.py finish     CPU: t1_result.json (labels, evaluator checks, gates)

A THIN ADAPTER over the frozen microwave baseline runner m10_mw_e0.py, which is loaded under another module name and not edited:
its plans, guard, driver configuration, generator step, launch, classification, retry rule, run record and run-once rule are
used as they are, with this task's constants. New here, and nothing else:
  - the launcher docs/scale001/m10/transfer/run_tr.sh (the frozen launcher with the evaluator adapter m10_tr_serve.py as server);
  - the trusted lid label, selected by joint name and limits from the eleven known laptop models;
  - the evaluator consistency check: the official flag against the adapter's own record, the independent joint criterion from
    the frozen privileged recorder, the acting arm recomputed from two records, and the arm the instruction generator reports;
  - this stage's gates.
The reused runner's own messages say "E0"; refusals are reworded here. Nothing writes an agent file. The scripted expert is
neither read nor called by this module or by the adapter (the frozen instruction generator, used for every task since M1, runs
the task's description step with motion disabled; its reported arm is used here as a cross-check only)."""
import importlib.util
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import m10_tr_serve as SV  # noqa: E402


def _base():
    spec = importlib.util.spec_from_file_location("m10_mw_e0_tr", ROOT / "m10_mw_e0.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["m10_mw_e0_tr"] = m
    spec.loader.exec_module(m)
    return m


B = _base()
TS = B.TS
STAGE, TASK = "m10_tr_t1", SV.TASK
SEEDS = list(range(16000, 16020))
RESERVED = (16100, 16139)                                  # held-out block of this task: never run, never inspected, never in an agent file
DOCS = ROOT / "docs/scale001/m10/transfer/t1"
LAUNCHER = ROOT / "docs/scale001/m10/transfer/run_tr.sh"
FROZEN_LAUNCHER = B.LAUNCHER                               # run_ts3r3.sh: run_tr.sh is its copy except the header line and the server mount
LAUNCHER_SHA256 = "b5a8695ef5560e6611e318b2a50989463c7e825dcaaccb3054b22d03e86ce93c"
VARIANTS = DOCS / "laptop_variants.json"

# ------------------------------------------------------------------ the official rule (envs/open_laptop.py) and tolerances
TARGET, NEAR_M = 0.4, 0.1                                  # qpos[0] >= lower + (upper - lower) * 0.4 and the acting hand within 0.1 m of the lid point
BOUNDARY, LIMIT_TOL_RAD, Q_TOL = 1e-6, 1e-3, 2e-6          # recorder rounding: closer than BOUNDARY to a threshold is undecidable
LATCH_TOL_RAD = 0.02                                       # the task latches success inside a step; the row after it may sit this far below
SYMMETRIC = 1e-5                                           # |face product| below this: a rounded record cannot confirm the sign
MOVE_RAD = TS.MOVE_RAD
G1_MIN, G3_MIN_AT_OBJECT_FAILURES, G3_MIN_SUCCESSES = 18, 5, 3
AT_OBJECT = ("contact_without_lid_movement", "partial_opening", "opened_hand_away")

B.STAGE, B.TASK, B.SEEDS, B.RESERVED = STAGE, TASK, SEEDS, RESERVED
B.LABEL, B.RETRY_LABEL, B.INSTR_TAG = "tr_t1", "tr_t1_x", "tr_t1"
B.DOCS, B.PROTOCOL, B.VARIANTS, B.AUTH = DOCS, DOCS / "T1_PROTOCOL.md", VARIANTS, DOCS / "t1_authorization.json"
B.INSTR, B.RESULT = DOCS / "instructions_tr_t1.json", DOCS / "t1_result.json"
B.WORK = B.EXT / "out/m10tr"
B.LEDGER, B.RUN_RECORD, B.CLAIM = B.WORK / "gpu_ledger_t1.jsonl", B.WORK / "run_t1.json", B.WORK / "t1.claim"
B.LAUNCHER, B.LAUNCHER_SHA256 = LAUNCHER, LAUNCHER_SHA256
B.MODULES = B.MODULES + ["m10_mw_e0.py", "m10_tr_t1.py", "m10_tr_serve.py"]
_manifest, _refusal = B.manifest, B.refusal


def _num(v):
    return type(v) in (int, float) and math.isfinite(v)


def variants():
    return json.loads(VARIANTS.read_text())["models"]


# ------------------------------------------------------------------ the trusted lid label (from the frozen privileged recorder)
def lid(hdr, models):
    """The lid joint of a privileged header: ({articulation, index, joint, model, lower, upper, threshold, links}, None), or
    (None, why). An articulation qualifies when it has exactly one joint whose name and limits are those of a known laptop
    model. None or several qualifying, or malformed limits, give a reason and no label."""
    arts = hdr.get("articulations") if isinstance(hdr, dict) else None
    if not isinstance(arts, list) or not all(isinstance(a, dict) and isinstance(a.get("joints"), list) for a in arts):
        return None, "the header has no well-formed articulation list"
    hit = []
    for a in arts:
        lim = a.get("limits")
        if len(a["joints"]) != 1 or not isinstance(lim, list) or len(lim) != 1 or type(a.get("name")) is not str or not a["name"]:
            continue
        lo_hi = lim[0][0] if isinstance(lim[0], list) and len(lim[0]) == 1 else lim[0]
        if not (isinstance(lo_hi, list) and len(lo_hi) == 2 and all(_num(x) for x in lo_hi) and lo_hi[1] > lo_hi[0]):
            continue
        for k, v in models.items():
            if v["joint"] == a["joints"][0] and all(abs(x - y) <= LIMIT_TOL_RAD for x, y in zip(lo_hi, v["limit_rad"])):
                hit.append((a, k, lo_hi))
    if not hit:
        return None, "no articulation has the one joint and the limits of a known laptop model"
    if len(hit) > 1:
        return None, f"{len(hit)} articulation and model pairs match (ambiguous)"
    a, k, (lo, hi) = hit[0]
    return {"articulation": a["name"], "index": 0, "joint": a["joints"][0], "model": k, "lower": lo, "upper": hi, "threshold": lo + (hi - lo) * TARGET,
            "links": sorted(x for x in a.get("links") or [] if type(x) is str)}, None


def above(q, threshold):
    """True (at or past the official threshold), False, or None when q is closer to it than the recorder's rounding."""
    if q is None or abs(q - threshold) < BOUNDARY:
        return None
    return q > threshold


def near(d):
    if d is None or abs(d - NEAR_M) < BOUNDARY:
        return None
    return d < NEAR_M


def _and(a, b):
    """Three-valued and: False wins, then unknown."""
    return False if a is False or b is False else (None if a is None or b is None else True)


def evaluator_state(L, hdr, rows, ehdr, erows, official_success, instr_arm):
    """('ok' | 'missing_state' | 'inconsistent_state', why, notes) for one official episode. rows: the privileged rows 0..M;
    ehdr, erows: the adapter's header and rows 0..M (None, [] when the file is absent). notes are reported and never fail."""
    notes = []
    if not isinstance(ehdr, dict) or ehdr.get("kind") != "header" or ehdr.get("arm") not in ("left", "right"):
        return "missing_state", "the adapter wrote no header with an acting arm", notes
    if ehdr.get("task") != hdr.get("task") or ehdr.get("seed") != hdr.get("seed"):
        return "inconsistent_state", "the adapter's record is of another task or seed", notes
    if len(erows) != len(rows):
        return "missing_state", f"the adapter wrote {len(erows)} rows for {len(rows)} privileged rows", notes
    keys = ("q", "lower", "upper", "d_left", "d_right")
    for k, e in enumerate(erows):
        if not isinstance(e, dict) or "error" in e or not all(_num(e.get(x)) for x in keys) or e.get("arm_now") not in ("left", "right"):
            return "missing_state", f"adapter row {k} is incomplete" + (f" ({e.get('error')})" if isinstance(e, dict) and e.get("error") else ""), notes
    arm = ehdr["arm"]
    if any(e["arm_now"] != arm for e in erows):
        return "inconsistent_state", "the acting arm changed during the episode", notes
    try:
        a1, fp1 = SV.acting_arm(ehdr.get("root_quat_wxyz"))
        root = rows[0]["articulations"][L["articulation"]]["root"]
        a2, fp2 = SV.acting_arm(list(root[3:7]))               # the frozen recorder writes [x y z qw qx qy qz]
    except (ValueError, KeyError, IndexError, TypeError) as e:
        return "missing_state", f"no laptop pose to recompute the arm from ({type(e).__name__})", notes
    if a1 != arm:
        return "inconsistent_state", "the recorded arm is not the rule applied to the recorded pose", notes
    if abs(fp2) < SYMMETRIC:
        notes.append("near-symmetric scene: the privileged pose cannot confirm the arm")
    elif a2 != arm:
        return "inconsistent_state", "the arm recomputed from the privileged record differs", notes
    if instr_arm is None:
        notes.append("the instruction generator reported no arm for this seed")
    elif instr_arm != arm:
        return "inconsistent_state", f"the instruction generator reports the {instr_arm} arm", notes
    q = [B.door_angle(r, L) for r in rows]
    off = [r.get("is_success") for r in rows]
    for k, (e, x) in enumerate(zip(erows, q)):
        if abs(e["q"] - x) > Q_TOL or abs(e["lower"] - L["lower"]) > LIMIT_TOL_RAD or abs(e["upper"] - L["upper"]) > LIMIT_TOL_RAD:
            return "inconsistent_state", f"the adapter's joint record differs from the privileged record at row {k}", notes
        if e.get("is_success") != off[k]:
            return "inconsistent_state", f"the two records hold different success flags at row {k}", notes
    last = len(rows) - 1
    if any(off[k] is True for k in range(last)):
        return "inconsistent_state", "a success flag before the last row", notes
    if bool(off[last]) != bool(official_success):
        return "inconsistent_state", "the client's outcome differs from the server's last flag", notes
    for k in range(1, len(rows)):
        e = erows[k]
        rep = _and(above(e["q"], e["lower"] + (e["upper"] - e["lower"]) * TARGET), near(e[f"d_{arm}"]))
        if rep is None or rep == bool(off[k]):
            continue
        if off[k] is True and k == last and q[k] >= L["threshold"] - LATCH_TOL_RAD:
            notes.append("success latched inside the last step")
            continue
        return "inconsistent_state", f"the success flag differs from the recomputed check at row {k}", notes
    if official_success and q[last] < L["threshold"] - LATCH_TOL_RAD:
        return "inconsistent_state", "official success with the lid below the joint criterion", notes
    return "ok", None, notes


def label(hdr, rows, ehdr, erows, official_success, instr_arm, models=None):
    """One official episode: the independent joint criterion, the evaluator state, the reported disagreement between the two,
    and the diagnostic class. Pure."""
    L, why = lid(hdr, variants() if models is None else models)
    if L is None:
        return {"label_ok": False, "why": why}
    q = [B.door_angle(r, L) for r in rows]
    if not rows or any(x is None for x in q):
        return {"label_ok": False, "why": "a row has no finite lid angle", "lid": L}
    J = [above(x, L["threshold"]) for x in q]
    state, swhy, notes = evaluator_state(L, hdr, rows, ehdr, erows or [], official_success, instr_arm)
    links = set(L["links"])
    con = [bool(B.contact_pairs(r, links)) for r in rows]
    ever = any(j is True for j in J)
    dis = None
    if ever and not official_success:
        dis = "joint_open_official_failure"
        if state == "ok":
            other = "right" if ehdr["arm"] == "left" else "left"
            dis = "joint_open_other_hand_at_lid" if any(j is True and near(e[f"d_{other}"]) is True for j, e in zip(J, erows)) else "joint_open_acting_hand_away"
    moved = max(q) - q[0]
    cls = "success" if official_success else ("opened_hand_away" if ever else ("no_contact" if not any(con) else ("contact_without_lid_movement" if moved < MOVE_RAD else "partial_opening")))
    return {"label_ok": True, "lid": L, "evaluator_state": state, "evaluator_why": swhy, "notes": notes, "arm": (ehdr or {}).get("arm") if state == "ok" else None,
            "joint_ever_open": ever, "first_open_row": next((k for k, j in enumerate(J) if j is True), None), "disagreement": dis,
            "angle_reset": round(q[0], 6), "angle_max": round(max(q), 6), "angle_end": round(q[-1], 6),
            "progress": round((max(q) - q[0]) / (L["threshold"] - q[0]), 4) if L["threshold"] > q[0] else None,
            "contact_rows": sum(con), "first_contact_row": next((k for k, c in enumerate(con) if c), None), "class": cls}


# ------------------------------------------------------------------ gates (T1_PROTOCOL.md section 6)
def gates(n_instr, eps):
    """eps: one row per planned seed with "status" and, for official episodes, the label and observation results. Pure."""
    off = [e for e in eps if e["status"] in ("official_success", "official_failure")]
    succ = sum(e["status"] == "official_success" for e in off)
    fail = len(off) - succ
    missing = {k: sum(e["status"] == k for e in eps) for k in ("no_instruction", "interrupted", "unstarted", "ambiguous", "not_run")}
    cls, arms, mods = {}, {}, {}
    for e in off:
        c = e.get("class", "unlabelled")
        cls[c] = cls.get(c, 0) + 1
        for d, k in ((arms, e.get("arm")), (mods, (e.get("lid") or {}).get("model"))):
            d.setdefault(str(k), {"success": 0, "failure": 0})["success" if e["status"] == "official_success" else "failure"] += 1
    at_object = sum(cls.get(c, 0) for c in AT_OBJECT)
    g1 = n_instr >= G1_MIN and len(off) >= G1_MIN and missing["ambiguous"] == 0
    g2 = bool(off) and all(e.get("label_ok") and e.get("evaluator_state") == "ok" for e in off)
    g3 = at_object >= G3_MIN_AT_OBJECT_FAILURES and succ >= G3_MIN_SUCCESSES
    g3b = 2 * cls.get("opened_hand_away", 0) <= at_object
    g5 = bool(off) and all(e.get("observations_missing") is None for e in off)
    unsuitable = [w for ok, w in ((fail >= G3_MIN_AT_OBJECT_FAILURES, "the policy leaves no gap (too few failures)"),
                                  (succ >= G3_MIN_SUCCESSES, "too few successes to check preservation"),
                                  (fail < G3_MIN_AT_OBJECT_FAILURES or at_object >= G3_MIN_AT_OBJECT_FAILURES, "the failures are not at the object"),
                                  (g3b, "most at-object failures opened the lid and failed only the hand-distance term")) if not ok]
    return {"G1_evaluator_compatibility": g1, "G2_evaluator_state_and_label": g2, "G3_acquisition_opportunity": g3, "G3b_gap_is_not_the_hand_term": g3b,
            "G5_observations": g5, "go": g1 and g2 and g3 and g3b and g5, "official": len(off), "official_successes": succ, "official_failures": fail,
            "at_object_failures": at_object, "missing_not_failures": missing, "instructions": n_instr, "unsuitable_because": unsuitable,
            "G4_diagnostic_failure_classes": cls, "by_acting_arm": arms, "by_laptop_model": mods,
            "disagreements": {k: sum(e.get("disagreement") == k for e in off) for k in ("joint_open_acting_hand_away", "joint_open_other_hand_at_lid", "joint_open_official_failure")},
            "evaluator_states": {k: sum(e.get("evaluator_state") == k for e in off) for k in ("ok", "missing_state", "inconsistent_state")},
            "latched_inside_last_step": sum("success latched inside the last step" in (e.get("notes") or []) for e in off)}


def manifest():
    m = _manifest()
    m.pop("door_label")
    m["lid_label"] = {"selected_by": "one joint whose name and limits are a known laptop model's", "models": sorted(variants()), "success_fraction_of_range": TARGET,
                      "hand_distance_m": NEAR_M, "limit_tolerance_rad": LIMIT_TOL_RAD, "boundary": BOUNDARY, "move_rad": MOVE_RAD, "latch_tolerance_rad": LATCH_TOL_RAD}
    m["evaluator"] = {"adapter": "m10_tr_serve.py", "acting_arm": "left if R(q)[0,0] > 0 else right, q the laptop's pose at reset", "frozen_launcher": str(FROZEN_LAUNCHER.relative_to(ROOT)),
                      "frozen_launcher_sha256": B.sha(FROZEN_LAUNCHER), "trusted_record": "privileged/evalcheck_<task>_seed<seed>_ep<NN>.jsonl"}
    m["gates"] = {"G1_min_instructions_and_official_outcomes": G1_MIN,
                  "G2": "in every official episode: lid label derivable and evaluator state ok (adapter record complete, arm constant and confirmed, records agree, flag equals the recomputed check)",
                  "G3_min_at_object_failures": G3_MIN_AT_OBJECT_FAILURES, "G3_min_successes": G3_MIN_SUCCESSES, "at_object_classes": list(AT_OBJECT),
                  "G3b": "at most half of the at-object failures are 'opened_hand_away'", "G4": "diagnostic only (failure classes, by arm, by model); never a gate",
                  "G5": "agent-visible records complete in every official episode"}
    return json.loads(json.dumps(m))


def refusal():
    why = _refusal()
    return why.replace("E0", "T1") if why else None


B.manifest, B.refusal = manifest, refusal


def instruction_arms():
    """{seed: 'left' | 'right' | None}: the arm in the frozen instruction generator's episode parameters."""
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
        ins, arms, plan, models = B.instructions(), instruction_arms(), B.plans(s["seeds"]), variants()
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
                        lab = label(hdr, body, erow[0] if erow else None, erow[1:], e["status"] == OC.OFFICIAL_SUCCESS, arms.get(seed), models)
                        steps, _ = snap.jsonl(snap.run / "record" / f"ep{e['index']:02d}_seed{seed}" / "steps.jsonl")
                        row.update(steps=e["steps"], **lab, observations_missing=B.observations_complete(snap.run, e["index"], seed, steps, hdr))
                    res["episodes"].append(row)
                res["gates"] = gates(sum(bool(v) for v in ins.values()), res["episodes"])
    res["resources"] = {"gpu_used_s": round(B.gpu_used_s(), 1), "gpu_cap_s": B.GPU_CAP_S, "storage_gb": round(B.used_storage_gb(), 4), "storage_cap_gb": B.STORAGE_CAP_GB}
    B.RESULT.write_text(json.dumps(res, indent=1, default=str) + "\n")
    return res


def launcher_diff():
    """The lines in which run_tr.sh differs from the frozen launcher: [(frozen, ours)]. Two are expected: the header line
    (absent from the frozen file) and the server mount."""
    a, b = FROZEN_LAUNCHER.read_text().split("\n"), LAUNCHER.read_text().split("\n")
    b = b[:1] + b[2:]                                          # our header is line 2
    return [(x, y) for x, y in zip(a, b) if x != y] + ([("length", f"{len(a)} != {len(b)}")] if len(a) != len(b) else [])


def check():
    res = B.check()
    d = launcher_diff()
    old, new = "-v $R/scale001_serve_m3.py:/m0/serve_m1b2.py:ro", "-v $R/m10_tr_serve.py:/m0/serve_m1b2.py:ro -v $R/scale001_serve_m3.py:/m0/scale001_serve_m3.py:ro"
    if not (len(d) == 1 and d[0][0].replace(old, new) == d[0][1] and d[0][0].count(old) == 1):
        res["bad"].append("run_tr.sh is not the frozen launcher with the one server mount changed")
    try:
        SV.body((ROOT / SV.FROZEN).read_text())
    except ValueError as e:
        res["bad"].append(str(e))
    res["bad"] = [b.replace("E0", "T1") for b in res["bad"]]
    res["ok"] = not res["bad"] and res["guard"] is None
    return res


if __name__ == "__main__":
    cmd = (sys.argv[1:] or [""])[0]
    f = {"check": check, "manifest": manifest, "run": B.run, "finish": finish}.get(cmd)
    print(json.dumps(f(), indent=1, default=str) if f else __doc__, file=sys.stderr if cmd == "run" else sys.stdout)
