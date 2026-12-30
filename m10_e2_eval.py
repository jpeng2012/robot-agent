#!/usr/bin/env python3
"""SCALE001-M10 E2 evaluation (CPU, TRUSTED SIDE): per pair and per task, from the two launch directories. Frozen with the
protocol (docs/scale001/m10/handover/compat/e2/E2_PROTOCOL.md, section P7). policy-venv (numpy for the stacking label).

  ../external/scale001/policy-venv/bin/python -B m10_e2.py finish   -> docs/scale001/m10/handover/compat/e2/result.json"""
import json
import math
from pathlib import Path

import m10_e2 as E2


def _rows(p):
    rows = E2.jl(p)
    return (rows[0] if rows else None), {r["step"]: r for r in rows[1:] if "step" in r}


def label_at(task, rows, hdr, s):
    labs = [E2.recovered(task, rows.get(k), hdr) for k in E2.gate_rows(task, s)]
    return None if None in labs or not labs else all(labs)


def quat_angle_deg(q1, q2):
    d = abs(sum(a * b for a, b in zip(q1, q2)))
    return math.degrees(2 * math.acos(min(1.0, d)))


def motion(r0, r1, objs):
    """Object and wrist-camera motion between two privileged rows (cm, degrees)."""
    if r0 is None or r1 is None:
        return None
    ob = {k: {"moved_cm": round(100 * math.dist(r0["objects"][k][:3], r1["objects"][k][:3]), 2), "rotated_deg": round(quat_angle_deg(r0["objects"][k][3:7], r1["objects"][k][3:7]), 1),
              "tilt_deg": [round(E2.tilt(r0["objects"][k][3:7]), 1), round(E2.tilt(r1["objects"][k][3:7]), 1)]} for k in objs}
    cams = {c: {"moved_cm": round(100 * math.dist(r0["wrist_cameras"][c][:3], r1["wrist_cameras"][c][:3]), 2),
                "rotated_deg": round(quat_angle_deg(r0["wrist_cameras"][c][3:7], r1["wrist_cameras"][c][3:7]), 1)} for c in (r0.get("wrist_cameras") or {}) if c in (r1.get("wrist_cameras") or {})}
    return {"objects": ob, "wrist_cameras": cams}


def episode(record, priv_dir, summ, log, task):
    """Trusted measures of one episode (one condition of one situation)."""
    sid, cond, T = summ["plan"]["situation"], summ["plan"]["e2"]["condition"], int(summ["plan"]["e2"]["handback_step"])
    d = Path(record) / f"ep{summ['episode']:02d}_seed{summ['seed']}"
    steps = {r["step"]: r for r in E2.jl(d / "steps.jsonl")}
    hdr, rows = _rows(Path(priv_dir) / f"priv_{task}_seed{summ['seed']}_ep{summ['episode']:02d}.jsonl")
    ev = [e for e in log if e.get("episode") == summ["episode"]]
    at_T = next((e for e in ev if e["kind"] == "at_T"), None)
    hb_ev = next((e for e in ev if e["kind"] in ("handback", "transition_stop")), None)
    inv = summ["capability"]["invocations"]
    hb = inv[-1]["end_step"] if inv else T
    tsteps = [e for e in ev if e["kind"] == "transition_step"]
    sup = E2.support(task)
    q_T, q_hb = (steps.get(T) or {}).get("state"), (steps.get(hb) or {}).get("state")
    before, after = (E2.transition_plan(q_T, sup) if q_T else None), (E2.transition_plan(q_hb, sup) if q_hb else None)
    objs = E2.movable(hdr or {})
    nxt = steps.get(hb + 1)
    fa = None
    if nxt and q_hb and nxt.get("source") == "policy":
        diffs = [abs(nxt["action"][j] - q_hb[j]) for j in E2.ARM]
        fa = {"max_rad": round(max(diffs), 3), "joint": E2.ARM[diffs.index(max(diffs))]}
    ref = E2.ref(sid)
    src_T = ref["priv_rows"].get(str(T))
    fid = E2.compare(rows.get(T), src_T, hdr or ref["header"], task)
    pairs_T = E2.contact_pairs(rows.get(T), objs)
    return {
        "situation": sid, "condition": cond, "episode": summ["episode"], "T": T, "handback_step": hb, "steps": summ["steps"], "closed_by": summ["closed_by"],
        "decision": {k: at_T.get(k) for k in ("action", "why", "moved", "planned_steps", "recovered_at_T")} if at_T else None,
        "fidelity_to_source": {"ok": fid[0], **fid[1]},
        "recovered_at_T": label_at(task, rows, hdr, T), "recovered_at_handback": label_at(task, rows, hdr, hb),
        "recovered_every_transition_step": (all(e.get("recovered") is True for e in tsteps) if tsteps else None),
        "joint_incompatible_before": before["moved"] if before else None, "joint_incompatible_after": after["moved"] if after else None,
        "joint_compatible_after": (not after["moved"] and not after["undetermined"]) if after else None,
        "transition": {"invocations": len(inv), "steps": sum(c.get("steps") or 0 for c in inv), "end": inv[-1].get("end") if inv else None,
                       "detail": (inv[-1].get("detail") or "")[:300] if inv else None, "stop_event": hb_ev.get("kind") if hb_ev else None},
        "contacts": {"at_T": pairs_T[0], "at_T_raw": pairs_T[1], "during_transition": sorted({e["contact_pair"] for e in tsteps}),
                     "during_transition_raw": sorted({tuple(c) for e in tsteps for c in e.get("contacts", [])}),
                     "at_handback": E2.contact_pairs(rows.get(hb), objs)[0]},
        "motion_T_to_handback": motion(rows.get(T), rows.get(hb), objs),
        "first_policy_action_after_handback": fa,
        "success": bool(summ["success_signal_seen"]), "first_success_step": next((s for s, r in sorted(steps.items()) if r.get("is_success")), None),
        "policy_steps_after_handback": summ["steps"] - hb}


def pair(a, b, rows_a, rows_b, hdr, task):
    comp = E2.compare(rows_a.get(a["T"]), rows_b.get(b["T"]), hdr, task)
    valid = comp[0] and a["recovered_at_T"] is True and b["recovered_at_T"] is True and a["joint_incompatible_before"] == b["joint_incompatible_before"] and bool(a["joint_incompatible_before"])
    out = "invalid" if not valid else ("gain" if b["success"] and not a["success"] else "loss" if a["success"] and not b["success"] else "both_success" if a["success"] else "both_failure")
    return {"comparable_at_T": {"ok": comp[0], **comp[1]}, "valid": valid, "paired": out}


def evaluate(runs=None):
    runs = Path(runs or E2.RUNS)
    res, tasks = {"claim_limit": E2.CLAIM, "pairs": {}, "tasks": {}}, {}
    for task in E2.ORDER:
        lab = runs / E2.LABELS[task]
        summs = E2.jl(lab / "record/episodes.jsonl")
        log = E2.jl(lab / "record/e2.jsonl")
        for s in [x for x in E2.SITUATIONS if x["task"] == task]:
            eps = {e["plan"]["e2"]["condition"]: e for e in summs if e["plan"].get("situation") == s["id"]}
            row = {"task": task, "source_outcome": E2.ref(s["id"])["source_outcome"], "conditions": {}}
            for c, e in eps.items():
                row["conditions"][c] = episode(lab / "record", lab / "privileged", e, log, task)
            if set(eps) == {"A", "B"}:
                ha, ra = _rows(lab / "privileged" / f"priv_{task}_seed{eps['A']['seed']}_ep{eps['A']['episode']:02d}.jsonl")
                _, rb = _rows(lab / "privileged" / f"priv_{task}_seed{eps['B']['seed']}_ep{eps['B']['episode']:02d}.jsonl")
                row.update(pair(row["conditions"]["A"], row["conditions"]["B"], ra, rb, ha, task))
            else:
                row.update({"valid": False, "paired": "missing", "missing": sorted({"A", "B"} - set(eps))})
            res["pairs"][s["id"]] = row
            tasks.setdefault(task, []).append(row)
    for task, rows in tasks.items():
        n = lambda f: sum(bool(f(r)) for r in rows)  # noqa: E731
        B = [r["conditions"].get("B") for r in rows if r["conditions"].get("B")]
        res["tasks"][task] = {
            "situations": len(rows), "valid_pairs": n(lambda r: r["valid"]), "invalid_or_missing": n(lambda r: not r["valid"]),
            **{k: n(lambda r, k=k: r["paired"] == k) for k in ("gain", "loss", "both_success", "both_failure")},
            "success_A": n(lambda r: (r["conditions"].get("A") or {}).get("success")), "success_B": n(lambda r: (r["conditions"].get("B") or {}).get("success")),
            "q1_transition_restored_joint_compatibility": sum(bool(b["joint_compatible_after"]) for b in B),
            "q2_physical_recovery_preserved_at_handback": sum(b["recovered_at_handback"] is True for b in B),
            "q3_pi05_completed_after_transition": sum(b["success"] for b in B), "B_episodes": len(B),
            "transition_ends": sorted(str(b["transition"]["end"]) for b in B)}
    return res


def finish():
    run = json.loads((E2.WORK / "run.json").read_text()) if (E2.WORK / "run.json").exists() else None
    res = {"run": run, **evaluate()}
    (E2.E2 / "result.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    return res
