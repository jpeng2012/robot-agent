#!/usr/bin/env python3
"""SCALE001-M10 block handover: CONTINUATION SCORING (TRUSTED SIDE). Written 2026-12-11 (turn 61); never run in a simulator.

A program is judged by what the robot achieves with it and pi0.5 together, by the task's own check. Per situation, one full
episode through the EXISTING full-episode path, unchanged:
  scale001_m4rc_v1_driver.run_process (guards, one simulator, cleanup, GPU ledger) -> docs/scale001/m10/handover/run_ho.sh
  (the Stage 4 launcher with the handover client) -> scale001_eval_recorder_m10ho (calling rule, budget, hand-back frames)
  over the Stage 4 / M4-RC / frozen M4 recorders.
  1. reset with the recorded scene seed; the recorded actions of steps 1..T run as the frozen recorder's "replay" prefix
     (recorded pi0.5 actions: triggers before T are refused; the recorded opening triggers the call at T);
  2. the program runs under the unchanged trusted runtime and calling rule (declines keep pi0.5's chunk, at most 6 calls,
     2 that move the robot);
  3. it hands back and pi0.5 goes on;
  4. the episode ends at T + BUDGET steps (program steps included), at the official success, or at 1,200 steps;
  5. the official check_success (the recorder's success signal) decides.

COMPARABLE BASELINE: the same plan with arm A (pi0.5 alone from T): same scene, same recorded prefix, same instruction, same
policy seed (torch reseeded at reset by the frozen recorder), same budget from T. A program's steps come out of the budget, so
a gain cannot come from a longer episode. pi0.5 itself is not repeatable (M1-A: its actions differ from the first step
across runs with identical seeds), which is measured in Stage 1C and reported, not corrected.

Records. Trusted (never shown to an agent): success step and who acted then, calls by kind, steps under the program, the
privileged record at T (prefix fidelity) and at the last hand-back (immediate physical state). Agent-facing (agent_record):
the official outcome category, calls by kind, steps, the baseline's official outcome, the paired category, the gripper state
the robot measured at hand-back and at the end, and the names of the robot's camera frames. No object pose, tilt, contact,
privileged label, diagnosis or recovery idea."""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import m10_ho_calling as CR  # noqa: E402
import m10_ho_data as D  # noqa: E402
import m10_ho_fidelity as F  # noqa: E402

DOCS = ROOT / "docs/scale001/m10/handover"
TASK, BUDGET, EPISODE_STEPS = "handover_block", 600, 1200
CFG = {"task": TASK, "relation": "on_target", "release_index_n": CR.RELEASE_INDEX_N, "settle_window": D.SETTLE, "persist": 5, "max_interventions": CR.TOTAL_MAX,
       "episode_steps": EPISODE_STEPS}
INSTR, LAUNCHER = DOCS / "instructions_ho.json", DOCS / "run_ho.sh"
ABSTAIN = ROOT / "docs/scale001/m4r1/fixtures/abstain.py"
AGENT_KEYS = ("outcome", "calls", "steps_under_program", "policy_steps_after_handback", "budget_steps", "baseline", "paired", "grippers_open_at_handback", "grippers_open_at_end", "frames")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ------------------------------------------------------------------ inputs (CPU)
def instructions(root, out=INSTR):
    """The instruction each recorded scene ran with, in the generator's manifest format, from the recordings themselves."""
    pairs = {}
    for e in D.episodes(root):
        s = e["summary"]
        key = f"{TASK}|{s['seed']}"
        if pairs.get(key, {}).get("instruction", s["instruction"]) != s["instruction"]:
            raise SystemExit(f"{key}: two recorded instructions")
        pairs[key] = {"task": TASK, "seed": int(s["seed"]), "instruction": s["instruction"]}
    d = {"kind": "recorded instructions of the handover recordings (M1-B2, M1-B2b)", "pairs": dict(sorted(pairs.items()))}
    Path(out).write_text(json.dumps(d, indent=1) + "\n")
    return {"scenes": len(pairs), "sha256": sha(out)}


def prefix_files(items, d):
    """One file per situation with the recorded actions of steps 1..T, in the format the frozen recorder reads."""
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    for i in items:
        with open(d / f"{i['opaque']}.jsonl", "w") as f:
            for k, a in enumerate(i["prefix"], 1):
                f.write(json.dumps({"step": k, "action": a}) + "\n")
    return d


def plans(items, arm, prefix_dir, program=None, policy_seed=0):
    """One plan per situation. Arms A and F differ only in "arm" and "capability"."""
    if (arm == "F") != (program is not None):
        raise ValueError("arm F needs a program; arm A has none")
    return [{"env_seed": int(i["seed"]), "policy_seed": policy_seed, "rollout": n, "arm": arm, "calling": CR.RULE, "situation": i["opaque"],
             "replay": {"steps": str(Path(prefix_dir) / f"{i['opaque']}.jsonl"), "until": len(i["prefix"])}, "budget_after_trigger": BUDGET,
             **({"capability": str(program)} if program is not None else {})} for n, i in enumerate(items, 1)]


# ------------------------------------------------------------------ one launch (GPU; only under a written authorization)
def launch(label, plan, ledger, cap_s, kind):
    """The existing driver with the handover task, configuration, instructions and launcher. Returns (wall_s, rc, cleanup)."""
    import scale001_m4rc_v1_driver as V
    V.TASK, V.CFG, V.INSTR, V.LAUNCHER = TASK, CFG, str(INSTR), str(LAUNCHER)
    V.V3 = next((p["capability"] for p in plan if "capability" in p), str(ABSTAIN))   # the CFG default; every F plan names its program
    V.LEDGER = V.DRV.LEDGER = str(ledger)
    V.CAP_S = V.DRV.CAP_S = cap_s
    return V.run_process(label, plan, min(V.CLIENT_TIMEOUT_S, cap_s - V.DRV.gpu_used_s()), kind)


# ------------------------------------------------------------------ records (CPU)
def _jsonl(p):
    p = Path(p)
    return [json.loads(x) for x in open(p)] if p.exists() else []


def outcomes(run_dir, items):
    """Trusted record per situation from one launch directory (<OUT>/<label>)."""
    run_dir, by = Path(run_dir), {i["opaque"]: i for i in items}
    calls = _jsonl(run_dir / "record/calling.jsonl")
    out = {}
    for s in _jsonl(run_dir / "record/episodes.jsonl"):
        i, ep = by[s["plan"]["situation"]], s["episode"]
        T, d = int(s["plan"]["replay"]["until"]), run_dir / "record" / f"ep{ep:02d}_seed{s['seed']}"
        steps = _jsonl(d / "steps.jsonl")
        first = next((r for r in steps if r.get("is_success")), None)
        inv = s["capability"]["invocations"]
        moved = [c for c in inv if c.get("kind") not in (None, CR.OBSERVATION) and c.get("steps")]
        hb = max((c["end_step"] for c in moved), default=None)
        priv = {r["step"]: r for r in _jsonl(run_dir / "privileged" / f"priv_{TASK}_seed{s['seed']}_ep{ep:02d}.jsonl")[1:] if "step" in r}
        hdr = (_jsonl(run_dir / "privileged" / f"priv_{TASK}_seed{s['seed']}_ep{ep:02d}.jsonl")[:1] or [None])[0]
        fid = F.at_trigger(F.expect(priv[T], hdr), i["expect"]) if hdr and T in priv else (None, "no privileged record at T")
        src = first.get("source") if first else None
        if first and src == "capability":
            cat = "completed_by_program"
        elif first and moved:
            cat = "completed_after_handback"
        elif first:
            cat = "completed_by_policy"
        else:
            cat = "not_completed_within_budget"
        state = {r["step"]: r["state"] for r in steps}
        ends = [c for c in calls if c.get("episode") == ep and c.get("kind") == "call_end"]
        out[i["opaque"]] = {
            "situation": i["opaque"], "kind": i["item_kind"], "arm": s["plan"]["arm"], "trigger_step": T, "budget_end_step": T + BUDGET, "steps": s["steps"], "closed_by": s["closed_by"],
            "success": bool(s["success_signal_seen"]), "success_step": first["step"] if first else None, "success_source": src, "outcome": cat,
            "calls": {k: sum(c.get("kind") == k for c in inv) for k in (CR.OBSERVATION, *CR.ATTEMPTS)}, "call_ends": [c.get("end") for c in inv],
            "call_endings": {e: sum(CR.ending(c) == e for c in inv) for e in CR.ENDINGS},                    # turn 67 (audit F2)
            "rejected": any(c.get("end") == "rejected_action" for c in inv), "steps_under_program": s["capability"]["steps_under_capability"], "last_handback_step": hb,
            "policy_steps_after_handback": (s["steps"] - hb) if hb is not None else None, "first_chunk_sha256": s.get("first_chunk_sha256"), "rng_after_reseed": s.get("torch_rng_after_reseed"),
            "prefix_fidelity": {"ok": fid[0], "detail": fid[1]}, "immediate": _physical(priv.get(hb), hdr) if hb is not None else None, "final": _physical(priv.get(s["steps"]), hdr),
            "grippers_open_at_handback": _grippers(state.get(hb)), "grippers_open_at_end": _grippers(state.get(s["steps"])),
            "frames": sorted(p.name for p in (d / "frames").glob("*_handback_*.jpg")) + sorted(p.name for p in (d / "frames").glob("*_last_*.jpg")), "handback_states": [c.get("state") for c in ends if c.get("executed_steps")],
            "executed": [r["action"] for r in steps if r["step"] > T]}
    return out


def _grippers(state):
    return None if state is None else [state[6] >= 0.5, state[13] >= 0.5]


def _physical(rec, hdr):
    """Trusted only: the block's state in one privileged record row (the immediate physical result of a program)."""
    if rec is None or hdr is None:
        return None
    b = rec["objects"]["box"]
    return {"tilt_deg": round(F.tilt(b[3:7]), 1), "lying": F.lying(b), "upright": F.tilt(b[3:7]) < 20, "z_m": round(b[2], 3), "touching": F.expect(rec, hdr)["touching"], "is_success": rec.get("is_success")}


def paired(base, cand):
    """kept / gained / lost / not_gained by the official outcome; for a situation from a completed episode a loss is interference."""
    b, c = base["success"], cand["success"]
    return "kept" if b and c else "gained" if c else "lost" if b else "not_gained"


def divergence(a, b):
    """First step after T at which the executed actions of two runs differ (None if they never do): pi0.5's own variation
    when b is a do-nothing program."""
    for k, (x, y) in enumerate(zip(a["executed"], b["executed"])):
        if any(abs(u - v) > 1e-5 for u, v in zip(x, y)):
            return a["trigger_step"] + k + 1
    return None


def agent_record(cand, base):
    """What the agent may see for one situation: official outcomes and what the robot itself measured; nothing privileged."""
    r = {"outcome": cand["outcome"], "calls": {**cand["calls"], "endings": cand.get("call_endings")}, "steps_under_program": cand["steps_under_program"], "policy_steps_after_handback": cand["policy_steps_after_handback"],
         "budget_steps": BUDGET, "baseline": "completed" if base["success"] else "not_completed", "paired": paired(base, cand),
         "grippers_open_at_handback": cand["grippers_open_at_handback"], "grippers_open_at_end": cand["grippers_open_at_end"], "frames": cand["frames"]}
    assert tuple(r) == AGENT_KEYS
    return r


def summary(base, cand):
    """Trusted summary of one paired comparison. Interference = a situation from a completed episode that the baseline
    completes and the program run does not."""
    rows = {k: {"paired": paired(base[k], cand[k]), "kind": cand[k]["kind"], "outcome": cand[k]["outcome"], "immediate": cand[k]["immediate"],
                "pi05_divergence_step": divergence(base[k], cand[k])} for k in cand if k in base}
    n = lambda p, kind=None: sum(v["paired"] == p and (kind is None or v["kind"] == kind) for v in rows.values())  # noqa: E731
    return {"situations": rows, "gained": n("gained"), "lost": n("lost"), "kept": n("kept"), "not_gained": n("not_gained"), "interference": n("lost", "completed"),
            "immediate_not_lying": sum(bool(v["immediate"]) and not v["immediate"]["lying"] for v in rows.values() if v["kind"] == "fallen"),
            "completed_by_program": sum(v["outcome"] == "completed_by_program" for v in rows.values()),
            "completed_after_handback": sum(v["outcome"] == "completed_after_handback" for v in rows.values())}


def steps_bound(items, arms=2):
    """Worst-case simulator steps of one launch: every situation to its budget end (or the episode limit)."""
    return arms * sum(min(len(i["prefix"]) + BUDGET, EPISODE_STEPS) for i in items)


if __name__ == "__main__":
    cmd = (sys.argv[1:] or [""])[0]
    if cmd == "instructions":
        print(json.dumps(instructions(sys.argv[2]), indent=1))
    else:
        print(__doc__)
