#!/usr/bin/env python3
"""SCALE001-M10 block handover, Stage 1C: continuation with pi0.5 alone and with a program that only declines, on the
situations Stage 1R rebuilt faithfully. PREPARED 2026-12-11 (turn 62), NOT AUTHORIZED. Two launches, no model call. TRUSTED SIDE;
policy-venv. Protocol: docs/scale001/m10/handover/STAGE1R.md §5 and STAGE1R_RESULTS.md.

  policy-venv/bin/python -B m10_ho_stage1c.py prepare     CPU: prefix files and the two plan lists (pinned by the manifest)
  policy-venv/bin/python -B m10_ho_stage1c.py manifest    what an authorization must repeat
  policy-venv/bin/python -B m10_ho_stage1c.py run         launch 1: arm A (pi0.5 alone from T); launch 2: arm F with the
                                                          do-nothing program; both through m10_ho_cont.launch, budget T + 600
  policy-venv/bin/python -B m10_ho_stage1c.py finish      CPU: records, engineering checks, stop rule, nondeterminism

THE RULES (frozen). Engineering checks, every one must hold: in every F run the first call starts at T; no call starts before T;
every F call is an observation that kept pi0.5's queue; every episode ends by success or at T + 600 (never later); the
episode's own privileged record at T passes the fidelity rule at the trigger (m10_ho_fidelity.at_trigger) in both arms.
Stop before Stage 2 if any check fails or fewer than 3 situations from completed episodes are completed by pi0.5 alone (arm A).
Policy nondeterminism is MATERIAL if any situation from a completed episode, or more than one situation in all, has a different
official outcome in A and F. A launch that fails is not repeated."""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import m10_ho_calling as CR  # noqa: E402
import m10_ho_cont as C  # noqa: E402

DOCS = ROOT / "docs/scale001/m10/handover"
DATA = ROOT.parent / "external/scale001/out/m10ho_r"
SRC, PREP, WORK = DATA / "stage1r/items_faithful.json", DATA / "stage1c_prep", DATA / "stage1c"
AUTH, LEDGER = DOCS / "m10ho_stage1c_authorization.json", DATA / "gpu_ledger_stage1c.jsonl"
LABELS = {"A": "ho_s1c_A", "F": "ho_s1c_F"}
CAPS = {"launches": 2, "gpu_h": 1.3, "api_usd": 0, "model_requests": 0, "training": False, "downloads": 0}
S_PER_STEP, START_S, NEED_COMPLETED = 0.25, 300, 3


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def items():
    return json.loads(SRC.read_text())["items"]


def prepare(prep=PREP):
    its = items()
    d = C.prefix_files(its, Path(prep) / "prefix")
    for arm in ("A", "F"):
        (Path(prep) / f"plans_{arm}.json").write_text(json.dumps(C.plans(its, arm, d, program=C.ABSTAIN if arm == "F" else None), indent=1) + "\n")
    return {"situations": len(its), "steps_bound_per_launch": C.steps_bound(its, 1)}


def manifest():
    mods = ["m10_ho_stage1c.py", "m10_ho_cont.py", "m10_ho_fidelity.py", "m10_ho_calling.py", "m10_ho_data.py", "scale001_eval_recorder_m10ho.py", "scale001_eval_recorder_m4rc_e2e.py",
            "scale001_eval_recorder_m4rc.py", "scale001_eval_recorder_m4.py", "scale001_m4rc_provenance.py", "scale001_m4rc_v1_driver.py", "scale001_m4r1_driver.py", "scale001_m4_simguard.py",
            "scale001_m3_runtime.py", "scale001_m3_cap_child.py", "scale001_serve_m3.py", "scale001_m3_sidecar.py", "scale001_priv_recorder_b2b.py", "src/robot_agent/code_sandbox.py",
            "docs/scale001/m10/handover/run_ho.sh", "docs/scale001/m10/handover/instructions_ho.json", "docs/scale001/m4r1/fixtures/abstain.py"]
    return {"stage": "ho_stage1c", "caps": CAPS, "labels": LABELS, "budget_after_trigger": C.BUDGET, "cfg": C.CFG, "modules_sha256": {m: sha(ROOT / m) for m in mods},
            "items_sha256": sha(SRC), "plans_sha256": {a: sha(PREP / f"plans_{a}.json") for a in LABELS}, "prefix_sha256": {p.name: sha(p) for p in sorted((PREP / "prefix").glob("*.jsonl"))},
            "policy": {"checkpoint": str(ROOT.parent / "external/scale001/checkpoints/pi05_robotwin_m0a2")}}


def refusal():
    a = json.loads(AUTH.read_text()) if AUTH.exists() else {}
    if a.get("authorized") is not True or "user" not in str(a.get("authorized_by", "")):
        return "no Stage 1C authorization from the user"
    if a.get("manifest") != manifest():
        return "the authorization is for different files or limits"
    if WORK.exists():
        return f"{WORK} exists; Stage 1C runs once"
    return None


def run():
    why = refusal()
    if why:
        sys.exit(f"{why}; nothing was run")
    import scale001_m4r1_driver as DRV
    WORK.mkdir(parents=True)
    log = {"end": "complete", "launches": []}
    try:
        for arm in ("A", "F"):
            plan = json.loads((PREP / f"plans_{arm}.json").read_text())
            DRV.LEDGER = str(LEDGER)
            need = C.steps_bound(items(), 1) * S_PER_STEP + START_S
            if DRV.gpu_used_s() + need > CAPS["gpu_h"] * 3600:
                log["end"] = f"stopped before {LABELS[arm]}: GPU limit ({DRV.gpu_used_s():.0f} s used, {need:.0f} s needed)"
                return log
            wall, rc, cl = C.launch(LABELS[arm], plan, LEDGER, CAPS["gpu_h"] * 3600, "ho_stage1c")
            log["launches"].append({"label": LABELS[arm], "wall_s": wall, "rc": rc, "cleanup": cl})
            if rc != 0:
                log["end"] = f"stopped after {LABELS[arm]}: rc {rc}"
                return log
    finally:
        (WORK / "run.json").write_text(json.dumps(log, indent=1) + "\n")
    return log


def checks(run_dir, rec, its):
    """The frozen engineering checks for one launch."""
    eps = {e["plan"]["situation"]: e for e in C._jsonl(Path(run_dir) / "record/episodes.jsonl")}
    calls = C._jsonl(Path(run_dir) / "record/calling.jsonl")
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
        if e["plan"]["arm"] == "F":
            if not inv or inv[0].get("start_step") != T:
                bad.append(f"{k}: first call not at T")
            if any(c.get("kind") != CR.OBSERVATION for c in inv):
                bad.append(f"{k}: a call that was not an observation")
            ends = [c for c in calls if c.get("episode") == e["episode"] and c.get("kind") == "call_end"]
            if not ends or not all(c.get("policy_queue_kept") for c in ends):
                bad.append(f"{k}: pi0.5's queue not kept")
        if not (e["closed_by"] == "terminated" and e["success_signal_seen"]) and not (e["closed_by"] == "budget_end" and e["steps"] == T + C.BUDGET) \
                and not (e["closed_by"] == "truncated" and e["steps"] == C.EPISODE_STEPS and T + C.BUDGET >= C.EPISODE_STEPS):
            bad.append(f"{k}: ended by {e['closed_by']} at {e['steps']}")
        if not (r or {}).get("prefix_fidelity", {}).get("ok"):
            bad.append(f"{k}: prefix not faithful at T in this run: {(r or {}).get('prefix_fidelity')}")
    return bad


def finish(out=None):
    """The frozen rules applied to what the two launches wrote. out: the launches' parent directory (the tests pass their own)."""
    import scale001_m4r1_driver as DRV
    out = Path(out or DRV.OUT)
    its = items()
    rec = {arm: C.outcomes(out / LABELS[arm], its) for arm in LABELS}
    bad = [f"{arm} {b}" for arm in LABELS for b in checks(out / LABELS[arm], rec[arm], its)]
    s = C.summary(rec["A"], rec["F"])
    a_done = sum(rec["A"][i["opaque"]]["success"] for i in its if i["item_kind"] == "completed" and i["opaque"] in rec["A"])
    differ = [k for k, v in s["situations"].items() if v["paired"] in ("gained", "lost")]
    material = any(s["situations"][k]["kind"] == "completed" for k in differ) or len(differ) > 1
    res = {"engineering_failures": bad, "completed_by_pi05_alone": a_done, "differing_outcomes": differ, "nondeterminism_material": material,
           "divergence_steps": {k: v["pi05_divergence_step"] for k, v in s["situations"].items()},
           "baseline": {k: {"kind": v["kind"], "outcome": v["outcome"], "steps": v["steps"]} for k, v in rec["A"].items()},
           "with_declines": {k: {"outcome": v["outcome"], "calls": v["calls"], "steps": v["steps"]} for k, v in rec["F"].items()}}
    res["go_on"] = not bad and a_done >= NEED_COMPLETED
    WORK.mkdir(parents=True, exist_ok=True)
    for arm in LABELS:
        (WORK / f"records_{arm}.json").write_text(json.dumps({k: {x: y for x, y in v.items() if x != "executed"} for k, v in rec[arm].items()}, indent=1) + "\n")
    (WORK / "result.json").write_text(json.dumps(res, indent=1) + "\n")
    return res


if __name__ == "__main__":
    cmd = (sys.argv[1:] or [""])[0]
    f = {"prepare": prepare, "manifest": manifest, "run": run, "finish": finish}.get(cmd)
    print(json.dumps(f(), indent=1) if f else __doc__, file=sys.stderr if cmd == "run" else sys.stdout)
