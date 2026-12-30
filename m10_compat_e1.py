#!/usr/bin/env python3
"""SCALE001-M10 E1 (turn 76): offline capability-transition compatibility check, CPU only, existing records.
Rules: docs/scale001/m10/handover/compat/E1_RULES.md, frozen (sha in compat/freeze.json) before the support was fitted
and before any stacking hand-back was inspected. Nothing here is tuned against outcomes; no predictor is trained.

  ../external/scale001/policy-venv/bin/python -B m10_compat_e1.py fit       natural support per task and phase -> compat/support.json
  ../external/scale001/policy-venv/bin/python -B m10_compat_e1.py events    hand-back events with rule verdicts and labels -> compat/events.json
  ../external/scale001/policy-venv/bin/python -B m10_compat_e1.py evaluate  confusion tables -> compat/evaluation.json

Archived run folders are read from a restored copy (scale001_archive.py restore <unit> <root>; frames are not needed):
M10_E1_ROOT=<root>/m4r1 for the archived units; the live out/m4r1 for the rest."""
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "docs/scale001/m10/handover/compat"
LIVE = Path("/home/user/workspace/robot_policy/external/scale001/out/m4r1")
RESTORED = Path(os.environ.get("M10_E1_ROOT", "/tmp/claude-1000/s/557793888939/scratchpad/restore/m4r1"))
ARM = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
P_LO, P_HI, WIDEN, MIN_STEPS, CONTACT_MIN_FRAC, OPEN = 0.5, 99.5, 0.2, 200, 0.01, 0.5        # R2, R3, R5
UPRIGHT_MAX_DEG = 30                                                                          # R8 (handover)
TASKS = {
    "stack_blocks_three": {"natural": [f"v1_b{k:02d}" for k in range(6)] + [f"rcv1_p{k:02d}" for k in range(12)] + [f"e2e_s4_p{k}" for k in range(5)],
                           "programs": [f"v1_b{k:02d}" for k in range(6)] + [f"rcv1_p{k:02d}" for k in range(12)] + [f"e2e_s4_p{k}" for k in range(5)]},
    "handover_block": {"natural": ["ho_s1c_A", "ho_res_bA", "ho_v3c_sA"],
                       "programs": ["ho_s1c_F", "ho_res_score1_v1", "ho_res_score2_v2", "ho_res_score3_v3", "ho_res_score4_v4", "ho_v3c_F", "ho_v3c_sF"]},
}


def jl(p):
    return [json.loads(x) for x in open(p)]


def run_dir(label):
    for base in (RESTORED, LIVE):
        if (base / label / "record/episodes.jsonl").exists():
            return base / label
    raise FileNotFoundError(label)


def episodes(label):
    d = run_dir(label)
    for e in jl(d / "record/episodes.jsonl"):
        seed = e["plan"].get("env_seed", e.get("seed"))
        ep = d / "record" / f"ep{e['episode']:02d}_seed{seed}"
        if e.get("closed_by") == "derived_from_A" or not (ep / "steps.jsonl").exists():
            continue
        yield d, e, ep, seed


def priv(d, task, seed, epn):
    p = d / "privileged" / f"priv_{task}_seed{seed}_ep{epn:02d}.jsonl"
    if not p.exists():
        return None, {}
    rows = jl(p)
    return rows[0], {int(r["step"]): r for r in rows[1:] if "step" in r}


def movable(hdr):
    return {k for k, v in hdr.get("task_entities", {}).items() if "PhysxRigidDynamicComponent" in v}


def contact_pair(rec, objs):
    """R5: (left, right) category: none / fingers / arm."""
    cat = {"fl": set(), "fr": set()}
    for c in (rec or {}).get("contacts", []):
        a, b = c[0], c[1]
        for x, y in ((a, b), (b, a)):
            if y in objs and x[:2] in cat and x[2] == "_":
                cat[x[:2]].add("fingers" if x.endswith(("link7", "link8")) else "arm")
    f = lambda s: "arm" if "arm" in s else ("fingers" if s else "none")  # noqa: E731
    return f(cat["fl"]), f(cat["fr"])


def phase(state):
    return f"L{'open' if state[6] >= OPEN else 'closed'}_R{'open' if state[13] >= OPEN else 'closed'}"


def at_or_before(by, s):
    k = max((x for x in by if x <= s), default=None)
    return by.get(k) if k is not None else None


# ------------------------------------------------------------------ R1-R5: natural support
def fit():
    out = {"rules_sha256": frozen()["rules_sha256"], "parameters": {"percentiles": [P_LO, P_HI], "widen_rad": WIDEN, "min_steps": MIN_STEPS, "contact_min_frac": CONTACT_MIN_FRAC, "open": OPEN}, "tasks": {}}
    for task, cfg in TASKS.items():
        S, C, n_eps, sources = {}, {}, 0, {}
        for label in cfg["natural"]:
            for d, e, ep, seed in episodes(label):
                if e["plan"].get("arm") != "A":
                    continue
                hdr, by = priv(d, task, seed, e["episode"])
                objs = movable(hdr or {})
                n_eps += 1
                sources[label] = sources.get(label, 0) + 1
                for r in jl(ep / "steps.jsonl"):
                    if "state" not in r:
                        continue
                    ph = phase(r["state"])
                    S.setdefault(ph, []).append([r["state"][j] for j in ARM])
                    if hdr is not None and r["step"] in by:
                        C.setdefault(ph, []).append("|".join(contact_pair(by[r["step"]], objs)))
        t = {"episodes": n_eps, "episodes_by_run": sources, "phases": {}}
        for ph, xs in sorted(S.items()):
            X = np.array(xs)
            row = {"steps": len(X)}
            if len(X) >= MIN_STEPS:
                row["joint_support"] = [[round(float(np.percentile(X[:, j], P_LO)) - WIDEN, 4), round(float(np.percentile(X[:, j], P_HI)) + WIDEN, 4)] for j in range(12)]
                cs = C.get(ph, [])
                freq = {k: cs.count(k) / len(cs) for k in sorted(set(cs))} if cs else {}
                row["contact_steps"] = len(cs)
                row["contact_freq"] = {k: round(v, 4) for k, v in freq.items()}
                row["contact_support"] = sorted(k for k, v in freq.items() if v >= CONTACT_MIN_FRAC) if len(cs) >= MIN_STEPS else None
            t["phases"][ph] = row
        out["tasks"][task] = t
    DOCS.mkdir(parents=True, exist_ok=True)
    (DOCS / "support.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


# ------------------------------------------------------------------ R0, R4, R6, R7, R8, R9: events
def verdicts(task, state, pair, sup):
    ph = sup["tasks"][task]["phases"].get(phase(state)) or {}
    if "joint_support" not in ph:
        j = {"verdict": "undetermined", "why": f"phase {phase(state)} has {ph.get('steps', 0)} natural steps"}
    else:
        bad = [{"joint": ARM[k], "value": round(state[ARM[k]], 3), "support": ph["joint_support"][k]} for k in range(12)
               if not ph["joint_support"][k][0] <= state[ARM[k]] <= ph["joint_support"][k][1]]
        j = {"verdict": "incompatible" if bad else "compatible", "outside": bad}
    if pair is None or ph.get("contact_support") is None:
        c = {"verdict": "undetermined", "why": "no privileged record at hand-back" if pair is None else f"phase {phase(state)}: too few natural contact steps"}
    else:
        c = {"verdict": "compatible" if "|".join(pair) in ph["contact_support"] else "incompatible", "pair": "|".join(pair)}
    v = [j["verdict"], c["verdict"]]
    comb = "incompatible" if "incompatible" in v else ("compatible" if v == ["compatible", "compatible"] else "undetermined")
    return {"phase": phase(state), "joint": j, "contact": c, "combined": comb}


def tilt(q):
    r = Rot.from_quat([q[4], q[5], q[6], q[3]])
    return math.degrees(math.acos(min(1.0, abs(r.apply([0, 0, 1])[2]))))


def physical(task, ep, inv, by, hdr):
    if hdr is None:
        return None
    if task == "stack_blocks_three":
        import scale001_m4r1_cpu as CPU
        s0, s1 = int(inv["start_step"]), int(inv["end_step"])
        st = CPU._stacked_at([{"step": k, **v} for k, v in by.items()], hdr, range(max(s0, s1 - 4), s1 + 1))
        return None if None in st else all(st)
    rec = at_or_before(by, int(inv["end_step"]))
    return None if rec is None else tilt(rec["objects"]["box"]) < UPRIGHT_MAX_DEG


def events():
    sup = json.loads((DOCS / "support.json").read_text())
    assert sup["rules_sha256"] == frozen()["rules_sha256"], "support was not fitted under the frozen rules"
    rows = []
    for task, cfg in TASKS.items():
        for label in cfg["programs"]:
            for d, e, ep, seed in episodes(label):
                inv = [i for i in (e.get("capability") or {}).get("invocations", []) if i.get("steps")]
                if not inv:
                    continue
                last = inv[-1]
                hb = int(last["end_step"])
                steps = {r["step"]: r for r in jl(ep / "steps.jsonl")}
                first = next((s for s in sorted(steps) if steps[s].get("is_success")), None)
                if first is None and e.get("success_signal_seen"):
                    first = e["steps"]
                hdr, by = priv(d, task, seed, e["episode"])
                rec = at_or_before(by, hb) if hdr else None
                pair = contact_pair(rec, movable(hdr)) if rec is not None else None
                if first is not None and first <= hb:
                    role, outcome = "task_completion_by_program", "completed_by_program"
                elif e["steps"] <= hb:
                    role, outcome = "handback", "undetermined_no_steps_after_handback"
                else:
                    role, outcome = "handback", "success" if first is not None else "failure"
                state = steps[hb]["state"] if hb in steps and "state" in steps[hb] else None
                rows.append({"task": task, "run": label, "episode": e["episode"], "scene": seed, "arm": e["plan"].get("arm"), "program": Path(str(e["plan"].get("capability", ""))).name or None,
                             "executing_invocations": len(inv), "handback_step": hb, "episode_steps": e["steps"], "first_success_step": first, "role": role, "outcome": outcome,
                             "invocation_end": last.get("end"), "physically_recovered_at_handback": physical(task, ep, last, by, hdr),
                             "state_at_handback": [round(x, 4) for x in state] if state else None, "contact_pair": "|".join(pair) if pair else None,
                             **({"rules": verdicts(task, state, pair, sup)} if state else {"rules": None})})
    out = {"rules_sha256": frozen()["rules_sha256"], "support_sha256": sha(DOCS / "support.json"), "events": rows}
    (DOCS / "events.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


# ------------------------------------------------------------------ R11: evaluation
def table(evs, rule):
    t = {"n": len(evs), "success": 0, "failure": 0, "true_alarm": 0, "false_alarm": 0, "missed_failure": 0, "correct_accept": 0, "undetermined_success": 0, "undetermined_failure": 0}
    for x in evs:
        ok = x["outcome"] == "success"
        t["success" if ok else "failure"] += 1
        v = (x["rules"] or {}).get(rule) if rule == "combined" else ((x["rules"] or {}).get(rule) or {}).get("verdict")
        if v == "incompatible":
            t["false_alarm" if ok else "true_alarm"] += 1
        elif v == "compatible":
            t["correct_accept" if ok else "missed_failure"] += 1
        else:
            t["undetermined_success" if ok else "undetermined_failure"] += 1
    return t


def evaluate():
    E = json.loads((DOCS / "events.json").read_text())
    assert E["rules_sha256"] == frozen()["rules_sha256"] and E["support_sha256"] == sha(DOCS / "support.json")
    res = {"rules_sha256": E["rules_sha256"], "support_sha256": E["support_sha256"], "tasks": {}}
    for task in TASKS:
        ev = [x for x in E["events"] if x["task"] == task]
        hb = [x for x in ev if x["role"] == "handback" and x["outcome"] in ("success", "failure")]
        r = {"events": len(ev), "task_completion_by_program": sum(x["role"] == "task_completion_by_program" for x in ev),
             "handback_outcome_undetermined": sum(x["outcome"].startswith("undetermined") for x in ev),
             "multi_invocation_episodes": sum(x["executing_invocations"] > 1 for x in ev),
             "all_handbacks": {rule: table(hb, rule) for rule in ("joint", "contact", "combined")}}
        for name, sel in (("physically_recovered", True), ("not_physically_recovered", False), ("physical_label_undetermined", None)):
            sub = [x for x in hb if x["physically_recovered_at_handback"] is sel]
            r[name] = {rule: table(sub, rule) for rule in ("joint", "contact", "combined")}
        res["tasks"][task] = r
    (DOCS / "evaluation.json").write_text(json.dumps(res, indent=1) + "\n")
    return res


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def frozen():
    f = json.loads((DOCS / "freeze.json").read_text())
    if sha(DOCS / f["rules_file"]) != f["rules_sha256"]:
        sys.exit("the rules file changed after it was frozen; nothing was evaluated")
    return f


if __name__ == "__main__":
    cmd = (sys.argv[1:] or [""])[0]
    f = {"fit": fit, "events": events, "evaluate": evaluate}.get(cmd)
    if not f:
        sys.exit(__doc__)
    r = f()
    print(json.dumps(r if cmd != "events" else {"events": len(r["events"])}, indent=1)[:6000])
