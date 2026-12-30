#!/usr/bin/env python3
"""SCALE001-M10 turn_switch S2: CONTINUATION SCORING on the frozen development panel (TRUSTED SIDE). Turn 81; CPU-tested
only, never run in a simulator. Pure Python (no numpy): imported by the session (m10_ts2), the tool host (m10_ts2_toolhost)
and the panel builder (m10_ts2_panel). Protocol: docs/scale001/m10/turn_switch/s2/S2_PROTOCOL.md.

Reused unchanged: the continuation path of the handover experiments (m10_ho_cont: one full episode per situation through the
existing driver, recorded prefix to T, the program under the unchanged runtime and m10ho calling limits, pi0.5 after
hand-back, the official success signal), its outcome categories and agent-record shape, the calling rule's classification
and report texts (m10_ho_calling), the S1/S1b fidelity rule (m10_ts_s1.compare, frozen tolerances), and the export lists of
the resumed handover session (m10_ho_resume_panel: frame names, step / call / invocation / decision keys, index files).
New here: the turn_switch panel sets (F: the policy alone did not complete the recorded episode; S: it did), the pairing
against the panel's own baseline run, the termination analysis, the turn_switch leak words and the recommendation rule."""
import json
import re
import shutil
from pathlib import Path

import m10_ho_calling as CR
import m10_ho_resume_panel as RP
import m10_ts_s1 as TS

TASK, T, EPISODE_STEPS = TS.TASK, TS.REPLAY_UNTIL, TS.EPISODE_STEPS
BUDGET = EPISODE_STEPS - T                                       # 1,100: every arm gets the whole remaining episode
SETS = {"F": "the policy alone did not complete the recorded episode", "S": "the policy alone completed the recorded episode"}
NOTE = ("One run per version and situation, and one baseline run of the policy alone: the policy is not exactly repeatable, so one "
        "gained or lost situation can be its own variation.")
NOT_COMPARABLE = "not comparable (a run did not reach the trigger in the recorded state)"
BASELINE_VARIED = "not counted (the policy alone completed this situation in its baseline run)"
AGENT_KEYS = ("outcome", "calls", "steps_under_program", "policy_steps_after_handback", "budget_steps", "baseline", "paired", "grippers_open_at_handback", "grippers_open_at_end", "frames")
PRIVILEGED_KEYS = {"articulations", "robot_qpos_measured", "gripper_fingers_measured", "contacts", "qpos", "root", "pairs", "prefix_fidelity", "fidelity", "is_success", "reward",
                   "terminated", "truncated", "seed", "env_seed", "oracle", "oracle_status", "privileged", "success_signal_seen", "success_step", "success_source", "class",
                   "first_contact_step", "first_move_step", "termination", "executed", "expect", "set", "source_episode"}
LEAK_WORDS = ("qpos", "articulation", "056_switch", "privileged", "oracle", "contact", "actuation", "fidelity", "faithful", "simulator truth", "is_success",
              "no_approach", "partial_actuation", "seed", "lever", "press", "push", "flip", "toggle", "diagnos", "stall")
AGENT_OWN = ("continuation/",)                                  # exports of the agent's own runs: its programs' evidence strings are exempt from the word list
EVIDENCE_TYPES = (".jpg", ".json", ".jsonl", ".txt", ".py", ".npz")


def _jsonl(p):
    p = Path(p)
    return [json.loads(x) for x in open(p)] if p.exists() else []


# ------------------------------------------------------------------ plans
def plans(items, arm, prefix_dir, program, stage="S2"):
    """One plan per panel situation, in panel order. Every arm is arm F of the m10ho rule with a program: the baseline run's
    program is the do-nothing fixture (it declines at every call, so pi0.5 keeps its own chunk), a candidate run's program is
    the saved version. Same scene seed, same recorded prefix 1..T, same instruction, same policy seed, same budget."""
    if program is None:
        raise ValueError("every S2 plan names a program (the baseline's is the do-nothing fixture)")
    return [{"env_seed": int(i["seed"]), "policy_seed": 0, "rollout": n, "arm": arm, "calling": CR.RULE, "situation": i["opaque"],
             "replay": {"steps": str(Path(prefix_dir) / f"{i['opaque']}.jsonl"), "until": T}, "budget_after_trigger": BUDGET, "capability": str(program),
             "ts": {"stage": stage, "rule": "m10ts/1"}} for n, i in enumerate(items, 1)]


def steps_bound(items):
    """Worst-case simulator steps of one launch: every situation to the 1,200-step end."""
    return len(items) * EPISODE_STEPS


# ------------------------------------------------------------------ records (trusted)
def termination(inv, success, success_source):
    """Candidate-declared termination, the program's own evidence for it, trusted official success and automatic simulator
    termination, kept apart. inv: the episode's invocation log."""
    moved = [c for c in inv if c.get("kind") in (CR.PHYSICAL, CR.PARTIAL)]
    declared = [c for c in moved if c.get("end") == "completed"]
    last = declared[-1] if declared else None
    ev = ((last.get("decisions") or [{}])[-1].get("evidence") if last else None)
    cut = [c for c in moved if c.get("end") == "episode_end" and c.get("episode_end_reason") == "task_completed"]
    return {"declared_completed": bool(declared), "declared_statuses": [c.get("end") for c in moved],
            "evidence_with_declaration": ev,                                       # the program's own robot-side evidence string, verbatim; not judged
            "official_success": bool(success),
            "simulator_ended_during_call": bool(cut),                              # the environment terminated at success while the program had control
            "category": ("declared_and_official" if declared and success else "declared_without_official" if declared else
                         "official_by_simulator_end_during_call" if cut else "official_without_declaration" if success and moved else
                         "official_without_program_action" if success else "neither")}


def outcomes(run_dir, items):
    """Trusted record per situation from one launch directory (<RUNS>/<label>)."""
    run_dir, by = Path(run_dir), {i["opaque"]: i for i in items}
    calls = _jsonl(run_dir / "record/calling.jsonl")
    out = {}
    for s in _jsonl(run_dir / "record/episodes.jsonl"):
        i, ep = by[s["plan"]["situation"]], s["episode"]
        d = run_dir / "record" / f"ep{ep:02d}_seed{s['seed']}"
        steps = _jsonl(d / "steps.jsonl")
        first = next((r for r in steps if r.get("is_success")), None)
        inv = s["capability"]["invocations"]
        moved = [c for c in inv if c.get("kind") not in (None, CR.OBSERVATION) and c.get("steps")]
        hb = max((c["end_step"] for c in moved), default=None)
        hdr, rows = TS.priv(run_dir, s["seed"], ep)
        ok, fid = TS.compare(i["expect"]["hdr"], i["expect"]["row"], rows.get(T)) if hdr else (False, {"missing": "privileged record"})
        src = first.get("source") if first else None
        cat = ("completed_by_program" if first and src == "capability" else "completed_after_handback" if first and moved else
               "completed_by_policy" if first else "not_completed_within_budget")
        state = {r["step"]: r["state"] for r in steps if "state" in r}
        out[i["opaque"]] = {
            "situation": i["opaque"], "set": i["set"], "arm": s["plan"]["arm"], "program": s["plan"].get("capability"), "trigger_step": T, "budget_end_step": EPISODE_STEPS,
            "steps": s["steps"], "closed_by": s["closed_by"], "success": bool(s["success_signal_seen"]), "success_step": first["step"] if first else None, "success_source": src,
            "outcome": cat, "calls": {k: sum(c.get("kind") == k for c in inv) for k in (CR.OBSERVATION, *CR.ATTEMPTS)},
            "call_endings": {e: sum(CR.ending(c) == e for c in inv) for e in CR.ENDINGS}, "call_ends": [c.get("end") for c in inv],
            "rejected": any(c.get("end") == "rejected_action" for c in inv), "steps_under_program": s["capability"]["steps_under_capability"], "last_handback_step": hb,
            "policy_steps_after_handback": (s["steps"] - hb) if hb is not None else None, "fidelity": {"ok": ok, **fid},
            "termination": termination(inv, s["success_signal_seen"], src),
            "grippers_open_at_handback": _grippers(state.get(hb)), "grippers_open_at_end": _grippers(state.get(s["steps"])),
            "frames": sorted(p.name for p in (d / "frames").glob("*_handback_*.jpg")), "trigger_inputs": (d / "trigger_inputs").is_dir()}
    return out


def _grippers(state):
    return None if state is None else [state[6] >= 0.5, state[13] >= 0.5]


# ------------------------------------------------------------------ pairing (frozen rule)
def paired(item_set, base, cand):
    """F (not completed by the policy alone in the recorded episode): gained / not_gained, counted only if both runs reached
    the trigger faithfully and the baseline run did not complete; S (completed in the recorded episode): kept / lost. A loss
    is recorded for every S situation the candidate run does not complete, comparable or not (preservation is judged
    conservatively); it is marked comparable or not."""
    comp = bool(base["fidelity"]["ok"] and cand["fidelity"]["ok"])
    if item_set == "S":
        return {"paired": "kept" if cand["success"] else "lost", "comparable": comp, "counted": comp or not cand["success"]}
    if not comp:
        return {"paired": "not_comparable", "comparable": False, "counted": False}
    if base["success"]:
        return {"paired": "baseline_completed", "comparable": True, "counted": False}
    return {"paired": "gained" if cand["success"] else "not_gained", "comparable": True, "counted": True}


def totals(rec, base, items):
    rows = {i["opaque"]: paired(i["set"], base[i["opaque"]], rec[i["opaque"]]) for i in items if i["opaque"] in rec and i["opaque"] in base}
    f = [i["opaque"] for i in items if i["set"] == "F" and i["opaque"] in rows]
    s = [i["opaque"] for i in items if i["set"] == "S" and i["opaque"] in rows]
    n = lambda ks, p: sum(rows[k]["paired"] == p for k in ks)  # noqa: E731
    return {"F": {"situations": len(f), "counted": sum(rows[k]["counted"] for k in f), "gained": n(f, "gained"), "not_gained": n(f, "not_gained"),
                  "baseline_completed": n(f, "baseline_completed"), "not_comparable": n(f, "not_comparable")},
            "S": {"situations": len(s), "kept": n(s, "kept"), "lost": n(s, "lost"), "lost_comparable": sum(rows[k]["paired"] == "lost" and rows[k]["comparable"] for k in s)},
            "pairs": rows}


# ------------------------------------------------------------------ what the agent receives
def agent_record(cand, base, pair):
    """One situation: the official outcome category, calls, steps, the baseline run's outcome, the pair, the grippers the robot
    measured, and frame names. Nothing privileged (no fidelity detail, no switch state, no seed)."""
    p = pair["paired"]
    r = {"outcome": cand["outcome"], "calls": {**cand["calls"], "endings": cand["call_endings"]}, "steps_under_program": cand["steps_under_program"],
         "policy_steps_after_handback": cand["policy_steps_after_handback"], "budget_steps": BUDGET, "baseline": "completed" if base["success"] else "not_completed",
         "paired": NOT_COMPARABLE if p == "not_comparable" else BASELINE_VARIED if p == "baseline_completed" else p,
         "grippers_open_at_handback": cand["grippers_open_at_handback"], "grippers_open_at_end": cand["grippers_open_at_end"], "frames": cand["frames"]}
    assert tuple(r) == AGENT_KEYS
    return r


def line(r):
    c = r["calls"]
    return (f"{r['outcome']}; policy alone: {r['baseline']}; pair: {r['paired']}; calls: {c.get('observation', 0)} declined, {CR.moved_text(c)}, {c.get('failed', 0)} failed before moving; "
            f"your steps {r['steps_under_program']}; policy steps after your last actions {r['policy_steps_after_handback']}; grippers open (left, right) at hand-back "
            f"{r['grippers_open_at_handback']}, at the end {r['grippers_open_at_end']}")


def feedback(rows, tot, label):
    """The agent's continuation result: totals as text and one line per situation, by case name only (no set label: which
    situations the policy alone completes is visible only through each line's baseline outcome)."""
    f, s = tot["F"], tot["S"]
    crit = {"not_completed_by_the_policy_alone": f"{f['counted']} of {f['situations']} counted: gained {f['gained']}, not gained {f['not_gained']}; "
                                                 f"not counted: {f['baseline_completed']} completed by the policy alone in its baseline run, {f['not_comparable']} not comparable",
            "completed_by_the_policy_alone": f"kept {s['kept']}, lost {s['lost']} of {s['situations']}"}
    return {"criteria": crit, "outcomes": {"items": {k: line(rows[k]) for k in sorted(rows)}, "evidence": f"/evidence/continuation/{label}/", "note": NOTE}}


def export(run_dir, dest, rows, lines):
    """Robot-observable files of one launch from T on, by the resumed handover session's fixed lists (m10_ho_resume_panel):
    camera frames, the robot's steps after T (step, source, action, state), the runtime's call log and the program's own
    invocation records; plus the agent record and line already returned. Nothing before T, nothing privileged."""
    run_dir, dest = Path(run_dir), Path(dest)
    calling = _jsonl(run_dir / "record/calling.jsonl")
    n = 0
    for e in _jsonl(run_dir / "record/episodes.jsonl"):
        k = e["plan"]["situation"]
        out, ed = dest / k, run_dir / "record" / f"ep{e['episode']:02d}_seed{e['seed']}"
        for sub in ("frames", "frames_native"):
            (out / sub).mkdir(parents=True, exist_ok=True)
            for p in sorted((ed / sub).glob("*.jpg")):
                m = RP.FRAME.match(p.name)
                if m and int(m.group(1)) >= T:
                    shutil.copyfile(p, out / sub / p.name)
                    n += p.stat().st_size
        with open(out / "steps.jsonl", "w") as f:
            for r in _jsonl(ed / "steps.jsonl"):
                if r.get("step", 0) > T:
                    n += f.write(json.dumps({x: r[x] for x in RP.STEP_KEYS if x in r}) + "\n")
        with open(out / "calls.jsonl", "w") as f:
            for r in calling:
                if r.get("episode") == e["episode"] and r.get("step", 0) >= T and r.get("kind") != "trigger_inputs_saved":
                    n += f.write(json.dumps({"log": "runtime", **{x: r[x] for x in RP.CALL_KEYS if x in r}}) + "\n")
            for c in e["capability"]["invocations"]:
                n += f.write(json.dumps({"log": "your_program", **{x: c[x] for x in RP.INVOCATION_KEYS if x in c},
                                         "decisions": [{x: d[x] for x in RP.DECISION_KEYS if x in d} for d in c.get("decisions") or []]}) + "\n")
        n += (out / "outcome.json").write_text(json.dumps({"situation": k, "trigger_step": T, "steps_after_trigger": BUDGET, "result": rows.get(k), "line": lines.get(k)}, indent=1) + "\n")
    n += RP.write_index(dest)
    return n


def leak_refusals(folder, hidden, root=None, npz_keys=None):
    """Agent-side files (m10_ho_resume_panel.leak_refusals, with this task's keys and words): only allowed types; no privileged
    key in any JSON (or, with npz_keys, in any .npz); no hidden number (scene seeds, the reserved block) as a JSON value or as
    text; no harness-written text with a word that names a hidden state or suggests a remedy (exports of the agent's own runs
    are exempt from the word list only). npz_keys: a function path -> nested key names (policy environment)."""
    folder, bad = Path(folder), []
    root = Path(root or folder)
    hidden = {int(v) for v in hidden}
    as_text = re.compile(r"(?<![\d.])(" + "|".join(str(v) for v in sorted(hidden)) + r")(?!\d)") if hidden else None

    def walk(x, rel):
        if isinstance(x, dict):
            for k, v in x.items():
                if k in PRIVILEGED_KEYS:
                    bad.append(f"{rel}: key {k!r}")
                walk(v, rel)
        elif isinstance(x, list):
            for v in x:
                walk(v, rel)
        elif isinstance(x, (int, float)) and not isinstance(x, bool) and x in hidden:
            bad.append(f"{rel}: value {x}")
    for p in sorted(folder.rglob("*")):
        rel = str(p.relative_to(root))
        if p.is_symlink():
            bad.append(f"{rel}: link")
        if not p.is_file():
            continue
        if p.suffix not in EVIDENCE_TYPES:
            bad.append(f"{rel}: file type")
            continue
        if p.suffix == ".jpg":
            continue
        if p.suffix == ".npz":
            if npz_keys is None:
                bad.append(f"{rel}: .npz not inspected (needs the policy environment)")
            else:
                bad += [f"{rel}: key {k!r}" for k in npz_keys(p) if k in PRIVILEGED_KEYS]
            continue
        text = p.read_text()
        if p.suffix in (".json", ".jsonl"):
            for ln in (text.splitlines() if p.suffix == ".jsonl" else [text]):
                if ln.strip():
                    walk(json.loads(ln), rel)
        if p.suffix != ".py" and as_text and as_text.search(text):
            bad.append(f"{rel}: a scene number as text")
        if p.suffix in (".json", ".txt") and not rel.startswith(AGENT_OWN):
            bad += [f"{rel}: word {w!r}" for w in LEAK_WORDS if w in text.lower()]
    return bad


# ------------------------------------------------------------------ recommendation (frozen; trusted, after the session)
def recommendation(scored):
    """scored: [{"version", "complete": bool, "totals": totals(...)}] for every version with a continuation score. A version is
    eligible only if its score covers the whole panel, it lost no S situation (comparable or not) and it gained at least one
    counted F situation. Eligible versions are ordered by gains, then by version (earlier first). The result is a research
    candidate for review, not a promotion and not an S3 decision."""
    rows = []
    for v in scored:
        t = v.get("totals") or {}
        why = ("score incomplete" if not v.get("complete") else "an observed loss on a situation the policy alone completes" if t["S"]["lost"] else
               "no counted gain" if not t["F"]["gained"] else None)
        rows.append({"version": v["version"], "gained": t.get("F", {}).get("gained"), "lost": t.get("S", {}).get("lost"), "eligible": why is None, "why_not": why})
    ok = sorted((r for r in rows if r["eligible"]), key=lambda r: (-r["gained"], r["version"]))
    return {"versions": rows, "recommended": ok[0]["version"] if ok else None,
            "rule": "eligible: whole panel scored, 0 losses on S situations (comparable or not), >= 1 counted gain on F situations; order: gains, then earlier version",
            "limits": "6 F and 2 S development situations, one run each: limited evidence, above all for preservation (2 S situations)"}


# ------------------------------------------------------------------ AMENDMENT 1 (turn 83; docs/scale001/m10/turn_switch/s2/S2_AMENDMENT_1.md)
# Prospective, frozen before the expansion launch: pairs are defined by each situation's MATCHED do-nothing baseline run, not
# by the historical S1 episode. The original rules above stay as they were (paired, totals, recommendation) for the record.
INVALID_PAIR = "invalid_reconstruction"
CONSISTENCY = ("success_both", "failure_both", "variable")


def consistency(s1_success, baseline_success):
    """Descriptive only, from two pi0.5-alone observations of the same reconstructed state (the S1 episode and the matched
    baseline run). Two observations establish neither a deterministic outcome nor a success probability."""
    return "success_both" if s1_success and baseline_success else "failure_both" if not s1_success and not baseline_success else "variable"


def paired_x(base, cand):
    """Amended pair rule. Both runs faithful at step 100 (the S1b rule): matched baseline completed -> kept / lost; matched
    baseline did not complete -> gained / not_gained. Otherwise invalid_reconstruction: reported separately, never counted as
    preservation or improvement. (The row at step 100 is recorded before the program's first action, so a program cannot make
    its own run invalid.)"""
    if not (base["fidelity"]["ok"] and cand["fidelity"]["ok"]):
        return {"paired": INVALID_PAIR, "comparable": False, "counted": False}
    if base["success"]:
        return {"paired": "kept" if cand["success"] else "lost", "comparable": True, "counted": True}
    return {"paired": "gained" if cand["success"] else "not_gained", "comparable": True, "counted": True}


def totals_x(rec, base, items):
    """items carry "consistency" (trusted). Totals by matched-baseline outcome, gains and losses also by consistency class."""
    rows = {i["opaque"]: {**paired_x(base[i["opaque"]], rec[i["opaque"]]), "consistency": i["consistency"]} for i in items if i["opaque"] in rec and i["opaque"] in base}
    n = lambda p, c=None: sum(r["paired"] == p and (c is None or r["consistency"] == c) for r in rows.values())  # noqa: E731
    return {"matched_success": {"comparable": n("kept") + n("lost"), "kept": n("kept"), "lost": n("lost")},
            "matched_failure": {"comparable": n("gained") + n("not_gained"), "gained": n("gained"), "not_gained": n("not_gained")},
            "invalid_reconstruction": sorted(k for k, r in rows.items() if r["paired"] == INVALID_PAIR),
            "gained_by_consistency": {c: n("gained", c) for c in CONSISTENCY}, "lost_by_consistency": {c: n("lost", c) for c in CONSISTENCY},
            "situations": len(rows), "pairs": rows}


def agent_record_x(cand, base, pair):
    """agent_record with the amended pair names; the consistency class and the S1 outcome stay trusted-side."""
    p = pair["paired"]
    return agent_record(cand, base, {"paired": "not_comparable" if p == INVALID_PAIR else p})


def feedback_x(rows, tot, label):
    a, b = tot["matched_success"], tot["matched_failure"]
    crit = {"policy_alone_completed_in_its_baseline_run": f"kept {a['kept']}, lost {a['lost']} of {a['comparable']} comparable",
            "policy_alone_did_not_complete_in_its_baseline_run": f"gained {b['gained']}, not gained {b['not_gained']} of {b['comparable']} comparable",
            "not_comparable": f"{len(tot['invalid_reconstruction'])} (a run did not reach the trigger in the recorded state)"}
    return {"criteria": crit, "outcomes": {"items": {k: line(rows[k]) for k in sorted(rows)}, "evidence": f"/evidence/continuation/{label}/", "note": NOTE}}


def recommendation_x(scored):
    """Eligible: the score covers the whole scoring panel, 0 comparable losses, >= 1 comparable gain. Order: comparable gains,
    then gains on failure_both situations, then earlier version. Gains on failure_both and on variable situations are reported
    apart. A research candidate for review only."""
    rows = []
    for v in scored:
        t = v.get("totals") or {}
        why = ("score incomplete" if not v.get("complete") else "an observed comparable loss" if t["matched_success"]["lost"] else
               "no comparable gain" if not t["matched_failure"]["gained"] else None)
        rows.append({"version": v["version"], "gained": t.get("matched_failure", {}).get("gained"), "gained_by_consistency": t.get("gained_by_consistency"),
                     "lost": t.get("matched_success", {}).get("lost"), "invalid_reconstruction": t.get("invalid_reconstruction"), "eligible": why is None, "why_not": why})
    ok = sorted((r for r in rows if r["eligible"]), key=lambda r: (-r["gained"], -r["gained_by_consistency"]["failure_both"], r["version"]))
    return {"versions": rows, "recommended": ok[0]["version"] if ok else None,
            "rule": "amendment 1: eligible with the whole scoring panel scored, 0 comparable losses, >= 1 comparable gain (pairs against the matched baseline run); "
                    "order: gains, then gains on failure_both situations, then earlier version",
            "limits": "one run per version and situation; two baseline observations per situation establish neither determinism nor a success probability"}
