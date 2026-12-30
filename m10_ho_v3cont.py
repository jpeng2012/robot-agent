#!/usr/bin/env python3
"""SCALE001-M10 block handover: STANDALONE CONTINUATION EVALUATION of the frozen Stage 2 version v3 (run m10ho_acquire2).
PREPARED 2026-12-12 (turn 69), NOT AUTHORIZED. No model call. TRUSTED SIDE; policy-venv. Plan: docs/scale001/m10/handover/V3_CONTINUATION.md.

  policy-venv/bin/python -B m10_ho_v3cont.py prepare     CPU: supplementary prefix files and the three plan lists
  policy-venv/bin/python -B m10_ho_v3cont.py manifest    what an authorization must repeat
  policy-venv/bin/python -B m10_ho_v3cont.py run         three launches through m10_ho_cont.launch (below), once
  policy-venv/bin/python -B m10_ho_v3cont.py finish      CPU: records, engineering checks, paired outcomes

WHAT RUNS. Everything is the Stage 2 continuation path, unchanged: m10_ho_cont.plans / launch / outcomes / paired / summary,
the handover client and calling rule, the trusted runtime and its action limits, pi0.5 (pi05_robotwin_m0a2), budget T + 600 steps
(program steps included), the official check. The program is the archived v3.py (sha256 pinned below), unmodified; it asks
for no stored program (m7_library_execution.asked_for is empty), so library composition leaves it byte for byte unchanged.
  1. ho_v3c_F   arm F (v3) on the 10 frozen continuation situations with the frozen prefix files: exactly the launch the
                Stage 2 tool host's continuation op would have made. Baseline: the frozen Stage 1C arm A records.
  2. ho_v3c_sA  arm A (pi0.5 alone) on the two situations where v3 stood the fallen block upright in its local score
                (ho/3116/03a3af, ho/3113/a08a2d). They are NOT in the frozen set: Stage 1R found their recorded prefix
                does not put the block back where it was recorded (1.85 and 5.20 cm at T), so Stage 2 rebuilt them by pose.
  3. ho_v3c_sF  arm F (v3) on the same two situations.
Launches 2 and 3 are a SUPPLEMENT, reported apart from the frozen result. Their pairing is valid only if both arms reach the
same state at T (checked: identical fidelity measurements at T in both arms); fidelity to the recording is reported, not
required. Arms A and F of one situation cannot share a launch: m10_ho_cont.outcomes keys a launch's records by situation.

RULES (frozen here). Engineering checks per launch: every situation has an episode; no call starts before T; in arm F the first
call starts at T; every episode ends by success, at T + 600, or at the 1,200-step episode limit when T + 600 reaches it;
frozen situations pass the fidelity rule at T. A launch that fails is not repeated; nothing is retried. Before every launch:
one simulator at a time (simguard), the GPU allowance, and the disk guard of the acquisition tool host. Every paired outcome
is ONE stochastic run per arm (pi0.5 is not repeatable across launches; Stage 1C): reported per situation, never as a causal
improvement."""
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import m10_ho_calling as CR  # noqa: E402
import m10_ho_cont as C  # noqa: E402

DOCS = ROOT / "docs/scale001/m10/handover"
EXT = ROOT.parent / "external/scale001/out"
FROZEN_ITEMS, FROZEN_PREFIX = EXT / "m10ho/stage2/trusted/items_cont.json", EXT / "m10ho_r/stage1c_prep/prefix"      # = m10_ho.CONT_ITEMS, .CONT_PREFIX
BASELINE_A, DECLINE_F = DOCS / "stage1c/records_A.json", DOCS / "stage1c/records_F.json"                            # = m10_ho.CONT_BASELINE; Stage 1C arm F
SUPP_SRC, SUPP_IDS = EXT / "m10ho_r/trusted/items.json", ("ho/3116/03a3af/fallen", "ho/3113/a08a2d/fallen")
PROGRAM, PROGRAM_SHA = DOCS / "stage2_acquire2/programs/v3.py", "6e576ed3bbc46e89c4fae6548dc390e08af99e5b669d99bdf188352886c28c9b"
PREP, WORK = EXT / "m10ho/v3cont_prep", EXT / "m10ho/v3cont"
AUTH, LEDGER = DOCS / "m10ho_v3cont_authorization.json", EXT / "m10ho/gpu_ledger_v3cont.jsonl"
LABELS = {"frozen_F": "ho_v3c_F", "supp_A": "ho_v3c_sA", "supp_F": "ho_v3c_sF"}
S_PER_STEP, START_S = 0.25, 300                                  # = m10_ho_toolhost.CONT_S_PER_STEP, CONT_START_S (Stage 1C: 0.235 s per step)
PEAK_GB, CEILING_GB, MARGIN_GB = 0.5, 45.0, 20.0                 # = scale001_m4r1_toolhost.PEAK_GB, PROJECT_CEILING_GB, DISK_MARGIN_GB
CLAIM = "one stochastic run per arm and situation: a paired difference is an observation, not a causal improvement"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def frozen_items():
    return json.loads(FROZEN_ITEMS.read_text())["items"]


def supp_items():
    its = {i["id"]: i for i in json.loads(SUPP_SRC.read_text())["items"]}
    return [its[k] for k in SUPP_IDS]


def worst_s(items):
    return C.steps_bound(items, 1) * S_PER_STEP + START_S


def caps():
    gpu_s = worst_s(frozen_items()) + 2 * worst_s(supp_items())
    return {"launches": 3, "gpu_h": round(gpu_s / 3600 + 0.005, 2), "api_usd": 0, "model_requests": 0, "extra_storage_gb": 0.2, "training": False, "downloads": 0}


def program_check():
    """The archived v3, unmodified, asks for no stored program (so composition is the identity) and passes the session's check."""
    import m7_library_execution as LX
    code = PROGRAM.read_text()
    return {"sha256_ok": sha(PROGRAM) == PROGRAM_SHA, "asks_for": sorted(LX.asked_for(code))}


def prepare(prep=PREP):
    prep = Path(prep)
    d = C.prefix_files(supp_items(), prep / "prefix")
    plans = {"frozen_F": C.plans(frozen_items(), "F", FROZEN_PREFIX, program=PROGRAM), "supp_A": C.plans(supp_items(), "A", d),
             "supp_F": C.plans(supp_items(), "F", d, program=PROGRAM)}
    for k, p in plans.items():
        (prep / f"plans_{k}.json").write_text(json.dumps(p, indent=1) + "\n")
    return {k: len(p) for k, p in plans.items()}


def manifest():
    mods = ["m10_ho_v3cont.py", "m10_ho_cont.py", "m10_ho_fidelity.py", "m10_ho_calling.py", "m10_ho_data.py", "m7_library_execution.py", "scale001_eval_recorder_m10ho.py",
            "scale001_eval_recorder_m4rc_e2e.py", "scale001_eval_recorder_m4rc.py", "scale001_eval_recorder_m4.py", "scale001_m4rc_provenance.py", "scale001_m4rc_v1_driver.py",
            "scale001_m4r1_driver.py", "scale001_m4_simguard.py", "scale001_m3_runtime.py", "scale001_m3_cap_child.py", "scale001_serve_m3.py", "scale001_m3_sidecar.py",
            "scale001_priv_recorder_b2b.py", "src/robot_agent/code_sandbox.py", "docs/scale001/m10/handover/run_ho.sh", "docs/scale001/m10/handover/instructions_ho.json"]
    return {"stage": "ho_v3cont", "caps": caps(), "labels": LABELS, "budget_after_trigger": C.BUDGET, "cfg": C.CFG, "modules_sha256": {m: sha(ROOT / m) for m in mods},
            "program": {"path": str(PROGRAM.relative_to(ROOT)), "sha256": sha(PROGRAM)}, "frozen_items_sha256": sha(FROZEN_ITEMS), "supp_source_sha256": sha(SUPP_SRC),
            "supp_ids": list(SUPP_IDS), "baseline_A_sha256": sha(BASELINE_A), "decline_F_sha256": sha(DECLINE_F),
            "frozen_prefix_sha256": {p.name: sha(p) for p in sorted(FROZEN_PREFIX.glob("*.jsonl"))}, "supp_prefix_sha256": {p.name: sha(p) for p in sorted((PREP / "prefix").glob("*.jsonl"))},
            "plans_sha256": {k: sha(PREP / f"plans_{k}.json") if (PREP / f"plans_{k}.json").exists() else "missing" for k in LABELS},
            "policy": {"checkpoint": str(ROOT.parent / "external/scale001/checkpoints/pi05_robotwin_m0a2")}}


def refusal():
    a = json.loads(AUTH.read_text()) if AUTH.exists() else {}
    if a.get("authorized") is not True or "user" not in str(a.get("authorized_by", "")):
        return "no V3 continuation authorization from the user"
    if a.get("manifest") != manifest():
        return "the authorization is for different files or limits"
    pc = program_check()
    if not pc["sha256_ok"] or pc["asks_for"]:
        return f"the program is not the archived v3 or asks for stored code: {pc}"
    if WORK.exists():
        return f"{WORK} exists; this evaluation runs once"
    return None


def guard(items, cap_h):
    """Before a launch: GPU allowance, disk guard (the acquisition tool host's rule), one simulator at a time."""
    import scale001_m4_simguard as SG
    import scale001_m4r1_driver as DRV
    need = worst_s(items)
    if DRV.gpu_used_s() + need > cap_h * 3600:
        return f"GPU limit ({DRV.gpu_used_s():.0f} s used, {need:.0f} s needed)"
    free = shutil.disk_usage(DRV.OUT).free / 1e9
    if DRV.footprint_gb() + PEAK_GB > CEILING_GB or free - PEAK_GB < MARGIN_GB:
        return f"disk guard: footprint {DRV.footprint_gb():.2f} GB (+{PEAK_GB}) vs {CEILING_GB} GB, free {free:.1f} GB vs {MARGIN_GB} GB"
    return SG.busy() or None


def run():
    why = refusal()
    if why:
        sys.exit(f"{why}; nothing was run")
    import scale001_m4r1_driver as DRV
    WORK.mkdir(parents=True)
    cap_h, log = caps()["gpu_h"], {"end": "complete", "launches": []}
    try:
        for key, its in (("frozen_F", frozen_items()), ("supp_A", supp_items()), ("supp_F", supp_items())):
            DRV.LEDGER = str(LEDGER)
            why = guard(its, cap_h)
            if why:
                log["end"] = f"stopped before {LABELS[key]}: {why}"
                return log
            wall, rc, cl = C.launch(LABELS[key], json.loads((PREP / f"plans_{key}.json").read_text()), LEDGER, cap_h * 3600, "ho_v3cont")
            log["launches"].append({"label": LABELS[key], "wall_s": wall, "rc": rc, "cleanup": cl})
            if rc != 0:
                log["end"] = f"stopped after {LABELS[key]}: rc {rc}"
                return log
    finally:
        (WORK / "run.json").write_text(json.dumps(log, indent=1) + "\n")
    return log


# ------------------------------------------------------------------ after the launches (CPU)
def checks(run_dir, rec, its, need_fidelity):
    eps = {e["plan"]["situation"]: e for e in C._jsonl(Path(run_dir) / "record/episodes.jsonl")}
    bad = []
    for i in its:
        k, T = i["opaque"], len(i["prefix"])
        e, r = eps.get(k), rec.get(k)
        if e is None:
            bad.append(f"{k}: no episode")
            continue
        inv = e["capability"]["invocations"]
        if any(c.get("start_step", T) < T for c in inv):
            bad.append(f"{k}: a call before T")
        if e["plan"]["arm"] == "F" and (not inv or inv[0].get("start_step") != T):
            bad.append(f"{k}: first call not at T")
        if not (e["closed_by"] == "terminated" and e["success_signal_seen"]) and not (e["closed_by"] == "budget_end" and e["steps"] == T + C.BUDGET) \
                and not (e["closed_by"] == "truncated" and e["steps"] == C.EPISODE_STEPS and T + C.BUDGET >= C.EPISODE_STEPS):
            bad.append(f"{k}: ended by {e['closed_by']} at {e['steps']}")
        if need_fidelity and not (r or {}).get("prefix_fidelity", {}).get("ok"):
            bad.append(f"{k}: prefix not faithful at T: {(r or {}).get('prefix_fidelity')}")
    return bad


def situation(base, cand):
    """Per situation: immediate physical result, completion after hand-back, paired outcome, what the program and pi0.5 did, how it ended."""
    return {"kind": cand["kind"], "paired": C.paired(base, cand), "baseline_outcome": base["outcome"], "outcome": cand["outcome"], "success_step": cand["success_step"],
            "success_source": cand["success_source"], "immediate": cand["immediate"], "final": cand["final"], "calls": cand["calls"], "call_endings": cand.get("call_endings"),
            "call_ends": cand["call_ends"], "rejected": cand["rejected"], "steps_under_program": cand["steps_under_program"],
            "policy_steps_after_handback": cand["policy_steps_after_handback"], "grippers_open_at_handback": cand["grippers_open_at_handback"],
            "grippers_open_at_end": cand["grippers_open_at_end"], "closed_by": cand["closed_by"], "steps": cand["steps"], "prefix_fidelity": cand["prefix_fidelity"]}


def totals(rows):
    n = lambda f: sum(bool(f(v)) for v in rows.values())  # noqa: E731
    return {"situations": len(rows), **{p: n(lambda v, p=p: v["paired"] == p) for p in ("kept", "gained", "lost", "not_gained")},
            "program_moved": n(lambda v: v["calls"].get(CR.PHYSICAL, 0) + v["calls"].get(CR.PARTIAL, 0)),
            "upright_at_handback_fallen": n(lambda v: v["kind"] == "fallen" and v["immediate"] and v["immediate"]["upright"]),
            "completed_after_handback": n(lambda v: v["outcome"] == "completed_after_handback"), "completed_by_program": n(lambda v: v["outcome"] == "completed_by_program"),
            "mid_handover_kept": n(lambda v: v["kind"] == "completed" and v["paired"] == "kept"), "mid_handover": n(lambda v: v["kind"] == "completed"),
            "interference": n(lambda v: v["kind"] == "completed" and v["paired"] == "lost"), "rejected": n(lambda v: v["rejected"])}


def evaluate(frozen, supp, base_a, decline_f, rec_f, rec_sa, rec_sf, bad):
    fz = {i["opaque"]: situation(base_a[i["opaque"]], rec_f[i["opaque"]]) for i in frozen if i["opaque"] in rec_f}
    sp = {i["opaque"]: {**situation(rec_sa[i["opaque"]], rec_sf[i["opaque"]]),
                        "same_state_at_T": rec_sa[i["opaque"]]["prefix_fidelity"]["detail"] == rec_sf[i["opaque"]]["prefix_fidelity"]["detail"]}
          for i in supp if i["opaque"] in rec_sa and i["opaque"] in rec_sf}
    return {"engineering_failures": bad, "claim_limit": CLAIM,
            "frozen": {"baseline": "Stage 1C arm A (pi0.5 alone)", "totals": totals(fz), "situations": fz,
                       "decline_only_reference": {k: decline_f[k]["outcome"] for k in fz if k in decline_f}},
            "supplement": {"note": "not in the frozen set; prefix not faithful to the recording (Stage 1R); paired only where both arms reach the same state at T",
                           "totals": totals(sp), "situations": sp, "pairing_valid": all(v["same_state_at_T"] for v in sp.values()) and len(sp) == len(supp)}}


def finish(out=None):
    import scale001_m4r1_driver as DRV
    out = Path(out or DRV.OUT)
    fi, si = frozen_items(), supp_items()
    rec = {"frozen_F": C.outcomes(out / LABELS["frozen_F"], fi), "supp_A": C.outcomes(out / LABELS["supp_A"], si), "supp_F": C.outcomes(out / LABELS["supp_F"], si)}
    bad = [f"{LABELS[k]} {b}" for k, its, fid in (("frozen_F", fi, True), ("supp_A", si, False), ("supp_F", si, False)) for b in checks(out / LABELS[k], rec[k], its, fid)]
    res = evaluate(fi, si, json.loads(BASELINE_A.read_text()), json.loads(DECLINE_F.read_text()), rec["frozen_F"], rec["supp_A"], rec["supp_F"], bad)
    WORK.mkdir(parents=True, exist_ok=True)
    for k, r in rec.items():
        (WORK / f"records_{k}.json").write_text(json.dumps({s: {x: y for x, y in v.items() if x != "executed"} for s, v in r.items()}, indent=1) + "\n")
    (WORK / "result.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    return res


if __name__ == "__main__":
    cmd = (sys.argv[1:] or [""])[0]
    f = {"prepare": prepare, "manifest": manifest, "run": run, "finish": finish, "check": program_check}.get(cmd)
    print(json.dumps(f(), indent=1) if f else __doc__, file=sys.stderr if cmd == "run" else sys.stdout)
