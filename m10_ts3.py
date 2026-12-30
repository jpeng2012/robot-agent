#!/usr/bin/env python3
"""SCALE001-M10 turn_switch S3: matched full-episode INDEPENDENT EVALUATION of the frozen S2 candidate V3 (TRUSTED SIDE).
Prepared 2026-12-13 (turn 86), CPU only; NOT AUTHORIZED: running needs the user's written record repeating manifest().
Protocol (frozen before any launch): docs/scale001/m10/turn_switch/s3/S3_PROTOCOL.md.

  ../external/scale001/policy-venv/bin/python -B m10_ts3.py freeze     CPU, once: the frozen V3 candidate folder + V3_FROZEN.json
  ../external/scale001/policy-venv/bin/python -B m10_ts3.py check      CPU: pre-launch validation (no simulator, no GPU)
  ../external/scale001/policy-venv/bin/python -B m10_ts3.py manifest   what the authorization must repeat
  ../external/scale001/policy-venv/bin/python -B m10_ts3.py run        instructions for the 40 seeds, then 8 launches; once
  ../external/scale001/policy-venv/bin/python -B m10_ts3.py finish     CPU: the result of the latest attempt (see below)

Attempt 2 (turn 90; s3/ATTEMPT1_RESULTS.md: attempt 1 stopped after ts3_A1 with 0 episodes, an infrastructure failure):
  ... m10_ts3.py prepare_attempt2    CPU, once: carries attempt 1's exact ledger seconds into the S3 ledger
  ... m10_ts3.py manifest_attempt2   what the attempt-2 authorization must repeat
  ... m10_ts3.py run_attempt2        the same 8 launches under labels ts3r2_*, attempt 1's instructions reused (no generator); once
Attempt 3 (turn 92; s3/ATTEMPT2_RESULTS.md: attempt 2 stopped after ts3r2_A1, an unexplained engineering timeout; s3/S3_AMENDMENT_1.md):
  ... m10_ts3.py manifest_attempt3   what the attempt-3 authorization must repeat
  ... m10_ts3.py run_attempt3        the same 8 launches under labels ts3r3_*, instructions reused; at most one recovery launch
                                     (<label>_x) after a verified infrastructure failure; once
  ... m10_ts3.py finish              CPU: s3/s3_result_attempt3.json (official episodes only; engineering failures listed apart)
  Turn 93 (remediation of the Codex and Neon audits of 40de819; S3_AMENDMENT_1.md revision 2): one shared outcome validator
  (m10_ts3_outcome.py) for launch classification, recovery eligibility and final collection; final analysis bound to the run
  record; the launches run through m10_ts3_launch.py (atomic claims, GPU teardown reserve, ledger charged whatever cleanup does,
  S1-S3 clients visible to the lifecycle guard) and run_ts3r3.sh (the evaluator's exit status kept).
  Turn 94 (Codex re-audit of e4e7bcf; S3_AMENDMENT_1.md revision 3): typed terminal evidence in the validator; every run-record
  step moves intent -> started -> ended -> classified and only a classified step whose identity equals the frozen plan is
  admitted; evidence files are bound by sha256 at classification and re-verified, with the classification itself, at final
  collection; the run starts "running" and execution_complete is set only with the terminal record; a result that needs review
  reports no statistical category; elapsed time is monotonic; the adapter runs only under the attempt claim's lock.
  Turn 95 (Codex re-audit of 33db085; S3_AMENDMENT_1.md revision 4), final collection only: the run record's steps and terminal
  record are validated by type and agreement before any conclusive result (step_problem, record_problem; malformed records
  fail closed, never raise); and each launch's evidence is read ONCE into a snapshot from which the hashes, the classification
  and every metric are taken (_verify), so verified and used bytes can never differ.

Seeds: all 40 reserved seeds 14100-14139, none left out. Arm A: pi0.5 with the do-nothing fixture (declines every call, so
pi0.5 keeps its own action chunk: pi0.5 alone, as S2's matched baselines). Arm B: pi0.5 with frozen V3. Both arms: the m10ho
rule fed by the m10ts/1 schedule (m10_ts2_client hook, stage "S3"), full episodes from reset (no replayed prefix) to success
or the environment's 1,200-step end, the same instructions, scenes, policy seed and rollout positions; the plans differ only in
the program file. 4 blocks of 10 seeds, launches in ABBA order, one simulator at a time.

Reused unchanged: the existing driver (scale001_m4rc_v1_driver.run_process / _generate with m10_ts_s1.configure's GPU-library
swap), the recorder stack through m10_ts2_client (the S3 stage is added in m10_ts3_client.py), the calling limits
(m10_ho_calling: 6 calls, 2 that move the robot), the runtime and sandbox, the S1 privileged-record helpers (m10_ts_s1) and
the S2 termination fields (m10_ts2_score.termination). New here: plans, guards, the frozen decision rule and the metrics."""
import hashlib
import json
import math
import re
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import m10_ho_calling as CR  # noqa: E402
import m10_ts2_score as SC  # noqa: E402
import m10_ts_s1 as TS  # noqa: E402

DOCS = TS.DOCS / "s3"
PROTOCOL, LAUNCHER, AUTH = DOCS / "S3_PROTOCOL.md", DOCS / "run_ts3.sh", DOCS / "s3_authorization.json"
RESULT = DOCS / "s3_result.json"
CAND = DOCS / "candidate"
V3, FROZEN = CAND / "v3.py", CAND / "V3_FROZEN.json"
V3_SHA256 = "53a352faecb148a904147a52eba349d172e4f04580c23253bc4f581081e3b823"
S2_SESSION = TS.DOCS / "s2/session"
ABSTAIN = TS.ABSTAIN
INSTR, INSTR_TAG = DOCS / "instructions_ts_s3.json", "ts_s3"
EXT, RUNS = TS.EXT, TS.RUNS
WORK = EXT / "out/m10ts3"
LEDGER, RUN_RECORD = WORK / "gpu_ledger_s3.jsonl", WORK / "run.json"
TASK, EPISODE_STEPS = TS.TASK, TS.EPISODE_STEPS

SEEDS = list(range(TS.RESERVED[0], TS.RESERVED[1] + 1))               # 14100..14139, all of them
BLOCK = 10
BLOCKS = [SEEDS[i:i + BLOCK] for i in range(0, len(SEEDS), BLOCK)]
ORDER = [("A", 0), ("B", 0), ("B", 1), ("A", 1), ("A", 2), ("B", 2), ("B", 3), ("A", 3)]   # ABBA: each block's two launches adjacent
PROGRAM = {"A": ABSTAIN, "B": V3}

# ------------------------------------------------------------------ resources (measured S1 / S2 rates; S3_PROTOCOL.md §6)
S_STEP_WORST, START_WORST_S = 0.25, 300                                # the S2 worst-case accounting
S_STEP = {"A": 0.186, "B": 0.222}                                      # S1 (pi0.5 alone); S2 scores v1-v3 (program runs)
START_S, INSTR_S, INSTR_WORST_S = 200, 707, 1500                       # S1 generator: 353.4 s for 20 seeds
GB_EP, GB_STEP, GB_MARGIN = 1.55e-3, 5.22e-6, 1.1                      # larger intercept (ts2_prep/prep2 fit) and slope (ts2_score fit); +10 %
EXPECTED_STEPS = {"A": 20260, "B": 19000}                              # S1's mean 506.5 steps per episode; B a little fewer
GPU_CAP_H, WALL_CAP_H, STORAGE_CAP_GB = 8.0, 9.0, 0.70
PEAK_GB, CEILING_GB, MARGIN_GB = TS.PEAK_GB, TS.CEILING_GB, TS.MARGIN_GB

# ------------------------------------------------------------------ attempt 2 (turn 90): same seeds, arms, plans, order, rule and caps
RUN_RECORD2, AUTH2 = WORK / "run_attempt2.json", DOCS / "s3_authorization_attempt2.json"
INSTR_SHA256 = "dc3dcde37efc1bec27e610da89f2d6638c48003bcaa5513bf29aaae23553b92b"   # generated once in attempt 1 (40/40); never regenerated
ATTEMPT1 = DOCS / "attempt1"
ATTEMPT1_LEDGER_FILE = ATTEMPT1 / "ledger_entries_written_to_s1_ledger.jsonl"            # attempt 1's exact ledger entries
ATTEMPT1_BYTES = 54692                                                                   # ts3_A1 + generator folder + out/m10ts3, measured turn 90
RUN_RECORD3, AUTH3, RESULT3 = WORK / "run_attempt3.json", DOCS / "s3_authorization_attempt3.json", DOCS / "s3_result_attempt3.json"
AMENDMENT1 = DOCS / "S3_AMENDMENT_1.md"                                                   # engineering-failure recovery, frozen before attempt 3
ATTEMPT2 = DOCS / "attempt2"
ATTEMPT2_LEDGER_FILE = ATTEMPT2 / "gpu_ledger_s3_after_attempt2.jsonl"                   # the S3 ledger after attempt 2 (attempt 1's 2 entries + ts3r2_A1)
ATTEMPT2_END = "stopped after ts3r2_A1: rc 0, 1 of 10 episodes recorded (no retry)"
PRIOR_BYTES = 381187                                                                     # S3 storage used by attempts 1 and 2 (used_storage_gb), measured turn 92
# turn 93 (remediation of the Codex and Neon audits of 40de819): attempt 3 only
LAUNCHER3 = DOCS / "run_ts3r3.sh"                                                         # run_ts3.sh with the evaluator's exit status kept (run_ts3.sh unchanged)
CLAIM3 = WORK / "attempt3.claim"                                                          # atomic run-once claim, created before any launch, never removed
OUTCOME_MODULES = ["m10_ts3_outcome.py", "m10_ts3_launch.py"]                             # the shared outcome validator; the S3 launch adapter


def launch_worst_s(n=BLOCK):
    return n * EPISODE_STEPS * S_STEP_WORST + START_WORST_S


def launch_worst_gb(n=BLOCK):
    return n * (GB_EP + EPISODE_STEPS * GB_STEP) * GB_MARGIN


def estimates():
    worst_s = len(ORDER) * launch_worst_s() + INSTR_WORST_S
    exp_s = sum(EXPECTED_STEPS[a] * S_STEP[a] for a in "AB") + len(ORDER) * START_S + INSTR_S
    return {"episodes": len(SEEDS) * 2, "launches": len(ORDER), "instruction_runs": 1,
            "gpu_h": {"expected": round(exp_s / 3600, 2), "worst": round(worst_s / 3600, 2), "per_launch_worst": round(launch_worst_s() / 3600, 3)},
            "storage_gb": {"expected": round(2 * len(SEEDS) * GB_EP + sum(EXPECTED_STEPS.values()) * GB_STEP, 3), "worst": round(len(ORDER) * launch_worst_gb(), 3),
                           "per_launch_worst": round(launch_worst_gb(), 4)},
            "wall_h": {"expected": round(exp_s / 3600 + 0.1, 2), "worst": round(worst_s / 3600 + 0.2, 2)},
            "steps": {"expected": sum(EXPECTED_STEPS.values()), "worst": 2 * len(SEEDS) * EPISODE_STEPS}}


def caps():
    return {"instruction_runs": 1, "launches": len(ORDER), "episodes": 2 * len(SEEDS), "gpu_h_cap": GPU_CAP_H, "wall_h_cap": WALL_CAP_H, "extra_storage_gb": STORAGE_CAP_GB,
            "api_usd": 0, "model_requests": 0, "simulation_only": True, "training": False, "downloads": 0, "reruns": 0, "replacement_seeds": 0}


# ------------------------------------------------------------------ plans
def label(arm, b, attempt=1):
    return f"ts3_{arm}{b + 1}" if attempt == 1 else f"ts3r{attempt}_{arm}{b + 1}"


def plans(arm, b):
    """One launch: the block's 10 seeds in seed order. Arms differ only in "capability" (and the arm tag)."""
    return [{"env_seed": s, "policy_seed": 0, "rollout": n, "arm": "F", "calling": CR.RULE, "situation": f"s3_{s}", "capability": str(PROGRAM[arm]),
             "ts": {"stage": "S3", "rule": "m10ts/1", "arm": arm}} for n, s in enumerate(BLOCKS[b], 1)]


# ------------------------------------------------------------------ frozen decision rule (S3_PROTOCOL.md §5)
ALPHA = 0.05
Z = 1.959963984540054


def wilson(k, n, z=Z):
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def mcnemar_exact(gains, losses):
    """Two-sided exact McNemar (binomial on the discordant pairs, p = 1/2)."""
    m = gains + losses
    if m == 0:
        return 1.0
    k = min(gains, losses)
    return min(1.0, 2 * sum(math.comb(m, i) for i in range(k + 1)) / 2 ** m)


def newcombe_paired(a, b, c, d, z=Z):
    """95 % CI of p_B - p_A for paired binary outcomes (Newcombe 1998, method 10). a: both succeed, b: A only (loss),
    c: B only (gain), d: neither."""
    n = a + b + c + d
    if n == 0:
        return (-1.0, 1.0)
    pa, pb = (a + b) / n, (a + c) / n
    l1, u1 = wilson(a + c, n, z)
    l2, u2 = wilson(a + b, n, z)
    den = (a + b) * (c + d) * (a + c) * (b + d)
    num = a * d - b * c
    if num > 0:
        num = max(num - n / 2, 0)
    phi = num / math.sqrt(den) if den else 0.0
    dl = math.sqrt(max((pb - l1) ** 2 - 2 * phi * (pb - l1) * (u2 - pa) + (u2 - pa) ** 2, 0))
    du = math.sqrt(max((u1 - pb) ** 2 - 2 * phi * (u1 - pb) * (pa - l2) + (pa - l2) ** 2, 0))
    t = pb - pa
    return (max(-1.0, t - dl), min(1.0, t + du))


def decision(pairs):
    """FROZEN before any S3 launch. pairs: [{"seed", "valid", "a", "b"}] with a / b the official successes of arms A and B.
    Only valid pairs are counted; fewer than 40 valid pairs makes the result "incomplete" (reported, no category claim)."""
    v = [p for p in pairs if p["valid"]]
    a = sum(p["a"] and p["b"] for p in v)
    loss = sum(p["a"] and not p["b"] for p in v)
    gain = sum(not p["a"] and p["b"] for p in v)
    d = sum(not p["a"] and not p["b"] for p in v)
    n = len(v)
    p = mcnemar_exact(gain, loss)
    if n < len(SEEDS):
        cat = "incomplete"
    elif gain > loss and p < ALPHA:
        cat = "improvement_supported"
    elif loss > gain and p < ALPHA:
        cat = "harm_supported"
    else:
        cat = "no_distinguishable_net_change"
    return {"valid_pairs": n, "invalid_pairs": sorted(x["seed"] for x in pairs if not x["valid"]), "kept": a, "lost": loss, "gained": gain, "persistent_failures": d,
            "success": {"A": a + loss, "B": a + gain}, "success_ci95": {"A": wilson(a + loss, n), "B": wilson(a + gain, n)},
            "net": gain - loss, "net_rate": (gain - loss) / n if n else None, "net_rate_ci95": newcombe_paired(a, loss, gain, d), "mcnemar_exact_p": p,
            "category": cat, "rule": "improvement_supported iff all 40 pairs valid, gains > losses and two-sided exact McNemar p < 0.05; harm_supported "
                                    "symmetrically; otherwise no_distinguishable_net_change; fewer than 40 valid pairs: incomplete"}


# ------------------------------------------------------------------ the frozen candidate (C)
def imports(path):
    import ast
    t = ast.parse(Path(path).read_text())
    return sorted({a.name.split(".")[0] for n in ast.walk(t) if isinstance(n, ast.Import) for a in n.names} |
                  {n.module.split(".")[0] for n in ast.walk(t) if isinstance(n, ast.ImportFrom) and n.module})


def freeze_v3():
    """CPU, once: copy the submitted V3, its base v2 and edits, and record hashes, dependencies and execution configuration."""
    src = S2_SESSION / "programs"
    if FROZEN.exists():
        sys.exit(f"{FROZEN} exists; the frozen record is written once")
    if sha(src / "v3.py") != V3_SHA256:
        sys.exit("the S2 record of v3.py does not have the submitted hash")
    CAND.mkdir(parents=True, exist_ok=True)
    for f in ("v3.py", "v2.py", "v3.edits.json"):
        shutil.copyfile(src / f, CAND / f)
    lineage = {r["version"]: {k: r[k] for k in ("sha256", "turn", "lines", "at_s")} for r in json.loads((S2_SESSION / "session_synthesis.json").read_text())["lineage"]}
    ed = json.loads((CAND / "v3.edits.json").read_text())
    V = TS.configure(TS.EP_WORST_S)
    rec = {"candidate": "turn_switch S2 V3", "status": "preferred unpromoted research candidate (frozen recommendation rule and agent submission agree); "
                                                         "experimental, not in the capability library, not promoted",
           "source": "candidate/v3.py", "sha256": sha(CAND / "v3.py"),
           "provenance": {"run": "m10ts2_acquire1", "session_turn": lineage[3]["turn"], "saved_at_s": lineage[3]["at_s"], "lines": lineage[3]["lines"],
                          "base": {"version": 2, "file": "candidate/v2.py", "sha256": sha(CAND / "v2.py")},
                          "edits": {"file": "candidate/v3.edits.json", "sha256": sha(CAND / "v3.edits.json"), "count": len(ed["edits"]), "edits_sha256": ed["edits_sha256"]},
                          "applied_with": "m10_acq.apply_edits (S2 session, base + edits)", "agent_submitted": True,
                          "s2_records": "docs/scale001/m10/turn_switch/s2/session/ (transcript, candidates, scores, evaluation.json)"},
           "dependencies": {"imports": imports(CAND / "v3.py"),
                            "files_sha256": {m: sha(ROOT / m) for m in ("scale001_m3_kin.py", "scale001_m3_runtime.py", "scale001_m3_cap_child.py", "src/robot_agent/code_sandbox.py")},
                            "sandbox_allowed_imports": "scale001_m3_cap_child.ALLOWED (scale001_m3_kin included)",
                            "robot_model": "history['robot']['urdf'] and base_pose provided by the runtime"},
           "execution": {"calling_rule": CR.RULE, "schedule": "m10ts/1 (a call opportunity after every 100th step while the episode is open, before success)",
                         "total_calls_max": CR.TOTAL_MAX, "physical_calls_max": CR.PHYSICAL_MAX, "episode_steps": EPISODE_STEPS,
                         "runtime_cfg": {k: V.CFG[k] for k in sorted(V.CFG) if isinstance(V.CFG[k], (int, float, str, bool))},
                         "s0_rule_sha256": json.loads(TS.FREEZE.read_text())["sha256"]},
           "not_to_be_changed": "V3 is not modified and its remaining development failures (case_05, 08, 09) are not addressed"}
    FROZEN.write_text(json.dumps(rec, indent=1) + "\n")
    return rec


# ------------------------------------------------------------------ guards, manifest, authorization, run
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def gpu_used_s():
    return sum(x["wall_s"] for x in TS.jl(LEDGER))


def used_storage_gb():
    ds = [WORK, *[RUNS / label(a, b, t) for a, b in ORDER for t in (1, 2, 3)], *[RUNS / recovery_label(label(a, b, 3)) for a, b in ORDER],
          RUNS / f"rcv1_instructions_{INSTR_TAG}"]
    return sum(p.stat().st_size for d in ds if d.exists() for p in d.rglob("*") if p.is_file() and not p.is_symlink()) / 1e9


def guard(used_s, need_s, footprint_gb, free_gb, storage_gb, need_gb, busy, libs_ok):
    """Before the generator run and before each launch (pure; inputs measured by the caller). None = may start."""
    if used_s + need_s > GPU_CAP_H * 3600:
        return f"GPU limit: {used_s:.0f} s used + {need_s:.0f} s worst > {GPU_CAP_H * 3600:.0f} s"
    if footprint_gb + PEAK_GB > CEILING_GB or free_gb - PEAK_GB < MARGIN_GB:
        return f"disk guard: footprint {footprint_gb:.3f} GB (+{PEAK_GB}) vs {CEILING_GB}, free {free_gb:.1f} GB vs {MARGIN_GB}"
    if storage_gb + need_gb > STORAGE_CAP_GB:
        return f"storage limit: {storage_gb:.3f} GB used + {need_gb:.3f} GB worst > {STORAGE_CAP_GB} GB"
    if not libs_ok:
        return "GPU libraries do not match the loaded driver"
    return busy or None


MODULES = ["m10_ts3.py", "m10_ts3_client.py", "m10_ts2_client.py", "m10_ts2_score.py", "m10_ts_client.py", "m10_ts_s1.py", "m10_ts2_panel.py", "scale001_eval_recorder_m10ho.py",
           "scale001_eval_recorder_m4rc_e2e.py", "scale001_eval_recorder_m4rc.py", "scale001_eval_recorder_m4.py", "m10_ho_calling.py", "m10_ho_cont.py",
           "scale001_m4rc_v1_driver.py", "scale001_m4r1_driver.py", "scale001_m4_simguard.py", "scale001_m3_runtime.py", "scale001_m3_cap_child.py", "scale001_m3_kin.py",
           "scale001_serve_m3.py", "scale001_m3_sidecar.py", "scale001_priv_recorder_b2b.py", "scale001_m1b_instructions.py", "src/robot_agent/code_sandbox.py"]


def manifest():
    files = [PROTOCOL, LAUNCHER, FROZEN, V3, CAND / "v2.py", CAND / "v3.edits.json", ABSTAIN, TS.RULE, TS.FREEZE]
    return json.loads(json.dumps({
        "stage": "m10_ts3", "task": TASK, "seeds": SEEDS, "blocks": BLOCKS, "order": [label(a, b) for a, b in ORDER], "instruction_tag": INSTR_TAG,
        "arms": {"A": {"program": str(ABSTAIN.relative_to(ROOT)), "sha256": sha(ABSTAIN), "meaning": "pi0.5 alone (the program declines every call)"},
                 "B": {"program": str(V3.relative_to(ROOT)), "sha256": V3_SHA256, "meaning": "pi0.5 with frozen V3"}},
        "plans": {label(a, b): plans(a, b) for a, b in ORDER}, "episode_steps": EPISODE_STEPS, "calling": {"rule": CR.RULE, "total_max": CR.TOTAL_MAX, "physical_max": CR.PHYSICAL_MAX},
        "policy": {"checkpoint": str(EXT / "checkpoints/pi05_robotwin_m0a2"), "policy_seed": 0, "launcher_args": "as run_ts2.sh (rename map, batch 1, cuda)"},
        "decision_rule": {"alpha": ALPHA, "text": decision([])["rule"]}, "caps": caps(), "estimates": estimates(),
        "modules_sha256": {m: sha(ROOT / m) for m in MODULES},
        "files_sha256": {str(Path(p).relative_to(ROOT)): sha(p) if Path(p).exists() else "missing" for p in files}}, default=str))


def refusal():
    a = json.loads(AUTH.read_text()) if AUTH.exists() else {}
    if a.get("authorized") is not True or "user" not in str(a.get("authorized_by", "")):
        return "no S3 authorization from the user"
    if a.get("manifest") != manifest():
        return "the authorization is for different files or limits"
    if RUN_RECORD.exists() or INSTR.exists() or (RUNS / f"rcv1_instructions_{INSTR_TAG}").exists() or any((RUNS / label(x, b)).exists() for x, b in ORDER):
        return "S3 has already run; it runs once"
    if sha(V3) != V3_SHA256:
        return "the frozen V3 file differs from its hash"
    return None


def configure(launcher=LAUNCHER):
    V = TS.configure(TS.EP_WORST_S)
    V.INSTR, V.LAUNCHER = str(INSTR), str(launcher)
    V.LEDGER = V.DRV.LEDGER = str(LEDGER)
    V.CAP_S = V.DRV.CAP_S = GPU_CAP_H * 3600
    return V


def _measure(launcher=LAUNCHER):
    import scale001_m4_simguard as SG
    import scale001_m4r1_driver as DRV
    import m10_ts2_panel as P
    lib = P.libraries(launcher)
    configure(launcher)   # turn 90: libraries() runs m10_ts_s1.configure(), which resets the shared driver to S1's instructions, launcher, ledger and cap (attempt 1)
    return gpu_used_s(), DRV.footprint_gb(), shutil.disk_usage(DRV.OUT).free / 1e9, used_storage_gb(), SG.busy(), lib["generator_match"] and lib["simulator_match"]


def run():
    why = refusal()
    if why:
        sys.exit(f"{why}; nothing was run")
    WORK.mkdir(parents=True, exist_ok=True)
    log = {"end": "complete", "steps": []}
    try:
        V = configure()
        used, fp, free, st, busy, ok = _measure()
        why = guard(used, INSTR_WORST_S, fp, free, st, 0.0, busy, ok)
        if why:
            log["end"] = f"stopped before instructions: {why}"
            return log
        d, wall = V._generate(SEEDS, INSTR_TAG)
        INSTR.write_text(json.dumps(d, indent=1) + "\n")
        missing = [s for s in SEEDS if not (d["pairs"].get(f"{TASK}|{s}") or {}).get("instruction")]
        log["steps"].append({"step": "instructions", "wall_s": wall, "instructions_sha256": sha(INSTR), "seeds_without": missing})
        if missing:
            log["end"] = "stopped: a seed has no instruction (no seed is left out or replaced)"
            return log
        _launches(V, log, 1)
    except SystemExit as e:
        log["end"] = f"stopped by the driver: {e}"
        return log
    except BaseException as e:                                   # e.g. the generator's timeout: recorded, never reported as complete
        log["end"] = f"stopped by an error: {type(e).__name__}: {e}"[:500]
        raise
    finally:
        RUN_RECORD.write_text(json.dumps({**log, "gpu_used_s": round(gpu_used_s(), 1), "storage_gb": round(used_storage_gb(), 4)}, indent=1, default=str) + "\n")
    return log


def _launch(V, lab, plan, arm, log):
    """One launch: V3 hash (arm B), guard for this plan's worst case, then the frozen driver. (rc, cleanup), or None after a stop."""
    if arm == "B" and sha(V3) != V3_SHA256:
        log["end"] = "stopped: the frozen V3 file changed"
        return None
    used, fp, free, st, busy, ok = _measure()
    why = guard(used, launch_worst_s(len(plan)), fp, free, st, launch_worst_gb(len(plan)), busy, ok)
    if why:
        log["end"] = f"stopped before {lab}: {why}"
        return None
    V.V3 = str(PROGRAM[arm])                                      # after _measure(): configure() re-sets the driver
    wall, rc, cl = V.run_process(lab, plan, min(V.CLIENT_TIMEOUT_S, GPU_CAP_H * 3600 - used), "ts3")
    log["steps"].append({"step": lab, "wall_s": wall, "rc": rc, "cleanup": cl, "episodes": len(TS.episodes(RUNS / lab)), "gpu_used_s": round(gpu_used_s(), 1),
                         "storage_gb": round(used_storage_gb(), 4)})
    return rc, cl


def _launches(V, log, attempt):
    """Attempts 1 and 2: the 8 launches in the frozen order under the protocol's no-retry rule; every stop is recorded in log["end"].
    (Attempt 3 runs _launches3.)"""
    for arm, b in ORDER:
        lab, plan = label(arm, b, attempt), plans(arm, b)
        r = _launch(V, lab, plan, arm, log)
        if r is None:
            return log
        rc, cl = r
        n = log["steps"][-1]["episodes"]
        if rc != 0 or n != len(plan):
            log["end"] = f"stopped after {lab}: rc {rc}, {n} of {len(plan)} episodes recorded (no retry)"
            return log
    return log


# ------------------------------------------------------------------ attempt 3: S3_AMENDMENT_1.md (revision 2, turn 93), engineering-failure recovery
def recovery_label(lab):
    return f"{lab}_x"


def instructions():
    """{seed: instruction} of the frozen instruction file (attempt 1's, reused)."""
    d = json.loads(INSTR.read_text())["pairs"]
    return {s: (d.get(f"{TASK}|{s}") or {}).get("instruction") for s in SEEDS}


def classify(lab, plan, result):
    """S3_AMENDMENT_1.md §2 through the shared outcome validator (m10_ts3_outcome.classify). result: {"rc", "cleanup"}."""
    import m10_ts3_outcome as OC
    return OC.classify(RUNS / lab, plan, instructions(), result)


def _save3(log):
    """The attempt-3 run record, rewritten atomically after every decision (a crash leaves the last decision on disk)."""
    tmp = RUN_RECORD3.with_suffix(".tmp")
    tmp.write_text(json.dumps({**log, "gpu_used_s": round(gpu_used_s(), 1), "storage_gb": round(used_storage_gb(), 4)}, indent=1, default=str) + "\n")
    tmp.replace(RUN_RECORD3)


def _launch3(V, lab, plan, arm, log, recovery_of=None):
    """One attempt-3 launch (ordinary or recovery, the same path): V3 hash (arm B), guard for this plan's worst case plus the teardown
    reserve, the S3 launch adapter, then the shared classifier. Returns the classification, or None after a stop.
    The step's record is committed at each phase (turn 94): "intent" before the adapter is called, "started" once the process
    exists, "ended" with the return code, cleanup and charge, "classified" with the classification and the sha256 of every
    evidence file. Only a "classified" step can ever be admitted to the analysis (admitted())."""
    import m10_ts3_launch as LA
    import m10_ts3_outcome as OC
    if arm == "B" and sha(V3) != V3_SHA256:
        log["end"] = "stopped: the frozen V3 file changed"
        return None
    used, fp, free, st, busy, ok = _measure(LAUNCHER3)
    why = guard(used, launch_worst_s(len(plan)) + LA.TEARDOWN_RESERVE_S, fp, free, st, launch_worst_gb(len(plan)), busy, ok)
    if why:
        log["end"] = f"stopped before {lab}: {why}"
        return None
    V.V3 = str(PROGRAM[arm])                                      # after _measure(): configure() re-sets the driver
    timeout = min(V.CLIENT_TIMEOUT_S, GPU_CAP_H * 3600 - used - LA.TEARDOWN_RESERVE_S)
    step = {"step": lab, "arm": arm, "seeds": [p["env_seed"] for p in plan], "recovery_of": recovery_of, "program": str(PROGRAM[arm]),
            "program_sha256": sha(PROGRAM[arm]), "phase": "intent", "timeout_s": timeout, "teardown_reserve_s": LA.TEARDOWN_RESERVE_S,
            "t_intent_wall": time.time()}
    log["steps"].append(step)
    _save3(log)                                                   # the intent is on record before the adapter is called

    def started(info):
        step.update(phase="started", **info)
        _save3(log)                                               # the process exists: on record before it is waited for

    r = LA.run_process(V, lab, plan, timeout, "ts3", claim=CLAIM3, on_start=started)
    if "refused" in r:
        step.update(phase="refused", refused=r["refused"])
        log["end"] = f"stopped before {lab}: {r['refused']}"
        _save3(log)
        return None
    step.update(phase="ended", wall_s=r["wall_s"], rc=r["rc"], cleanup=r["cleanup"], timeout_s=r["timeout_s"], t_start_wall=r.get("t_start_wall"),
                t_end_wall=r.get("t_end_wall"), gpu_used_s=round(gpu_used_s(), 1), storage_gb=round(used_storage_gb(), 4))
    _save3(log)
    snap = OC.Snapshot(RUNS / lab)                                # read once: the classification and the recorded hashes are of the same bytes
    c = OC.classify(snap, plan, instructions(), r)
    step.update(phase="classified", classification=json.loads(json.dumps({k: v for k, v in c.items() if k != "rerun"}, default=str)),
                evidence=snap.hashes())
    _save3(log)
    return c


def _launches3(V, log):
    """The 8 launches in the frozen order; at most one recovery launch for a verified infrastructure failure. Every stop is in
    log["end"]; "complete" is written only after the last launch was classified complete (the record starts "running")."""
    for arm, b in ORDER:
        lab, plan = label(arm, b, 3), plans(arm, b)
        c = _launch3(V, lab, plan, arm, log)
        if c is None:
            return log
        if c["state"] == "complete":
            continue
        if c["state"] != "engineering" or log["recoveries"]:
            log["end"] = f"stopped after {lab}: {c['why']}" + (" (the one recovery launch was already used)" if c["state"] == "engineering" else "")
            return log
        xlab = recovery_label(lab)
        log["recoveries"].append({"failed": lab, "recovery": xlab, "retried_seed": c["retry_seed"], "seeds": [p["env_seed"] for p in c["rerun"]]})
        c2 = _launch3(V, xlab, c["rerun"], arm, log, recovery_of=lab)
        if c2 is None:
            return log
        if c2["state"] != "complete":
            log["end"] = f"stopped after {xlab}: {c2['why']} (no further recovery)"
            return log
    log["end"] = "complete"
    return log


def _steps(run):
    """The run record's step and recovery rows that are objects (a malformed record yields none; never raises)."""
    run = run if isinstance(run, dict) else {}
    return ([s for s in run["steps"] if isinstance(s, dict)] if isinstance(run.get("steps"), list) else [],
            [r for r in run["recoveries"] if isinstance(r, dict)] if isinstance(run.get("recoveries"), list) else [])


_PHASES = ("intent", "started", "ended", "classified", "refused")
_HEX64 = re.compile(r"[0-9a-f]{64}")


def _num(v, low=None):
    """A real, finite JSON number (never a Boolean or a string), optionally with a lower bound."""
    return type(v) in (int, float) and math.isfinite(v) and (low is None or v >= low)


def step_problem(s):
    """Turn 95 (Codex re-audit of 33db085): why a run-record step is not a complete, correctly typed execution record for its
    phase, or None. Checks exactly the fields _launch3 commits at each phase; never raises. Wall-clock times are only required
    to be numbers (the wall clock may step backwards; the charge wall_s is monotonic and must be >= 0)."""
    if not isinstance(s, dict):
        return "not an object"
    ph = s.get("phase")
    if type(s.get("step")) is not str or not s["step"]:
        return "launch label is not a non-empty string"
    if type(ph) is not str or ph not in _PHASES:
        return "unknown phase"
    seeds = s.get("seeds")
    bad = [k for k, ok in (
        ("arm", type(s.get("arm")) is str and s.get("arm") in ("A", "B")),
        ("seeds", type(seeds) is list and bool(seeds) and all(type(x) is int for x in seeds)),
        ("recovery_of", s.get("recovery_of") is None or type(s.get("recovery_of")) is str),
        ("program", type(s.get("program")) is str),
        ("program_sha256", type(s.get("program_sha256")) is str and bool(_HEX64.fullmatch(s["program_sha256"]))),
        ("timeout_s", _num(s.get("timeout_s"), 0) and s["timeout_s"] > 0),
        ("teardown_reserve_s", _num(s.get("teardown_reserve_s"), 0)),
        ("t_intent_wall", _num(s.get("t_intent_wall")))) if not ok]
    if ph == "refused":
        bad += [] if type(s.get("refused")) is str else ["refused"]
    else:
        if ph != "intent":
            bad += [k for k, ok in (("pid", type(s.get("pid")) is int and s.get("pid") > 0), ("t_start_wall", _num(s.get("t_start_wall")))) if not ok]
        if ph in ("ended", "classified"):
            rc = s.get("rc")
            bad += [k for k, ok in (("wall_s", _num(s.get("wall_s"), 0)), ("rc", type(rc) is int or (type(rc) is str and bool(rc))),
                                    ("cleanup", type(s.get("cleanup")) is dict), ("t_end_wall", _num(s.get("t_end_wall"))),
                                    ("gpu_used_s", _num(s.get("gpu_used_s"), 0)), ("storage_gb", _num(s.get("storage_gb"), 0))) if not ok]
        if ph == "classified":
            c, ev = s.get("classification"), s.get("evidence")
            bad += [k for k, ok in (("classification", type(c) is dict and c.get("state") in ("complete", "engineering", "stop")),
                                    ("evidence", type(ev) is dict and bool(ev) and all(type(k) is str and type(v) is str and bool(_HEX64.fullmatch(v))
                                                                                         for k, v in ev.items()))) if not ok]
    return f"missing or incorrectly typed {', '.join(bad)}" if bad else None


def record_problem(run):
    """Turn 95: why the run record is not a valid TERMINAL execution record, or None; never raises. Every step and recovery row is
    an object with correctly typed fields for its phase (step_problem), labels are unique, and the terminal record written when
    run_attempt3 returned is complete (end, time) and agrees with the run's final state: terminal.end is the run's end, and
    execution_complete is a Boolean that equals what the committed steps show (completion())."""
    if not isinstance(run, dict):
        return "no run record"
    if type(run.get("end")) is not str:
        return "the run's end reason is not a string"
    for k in ("steps", "recoveries"):
        if type(run.get(k)) is not list or not all(isinstance(x, dict) for x in run[k]):
            return f"{k} is not a list of objects"
    for j, s in enumerate(run["steps"]):
        why = step_problem(s)
        if why:
            return f"step {j} ({str(s.get('step'))[:40]}): {why}"
    labs = [s["step"] for s in run["steps"]]
    if len(set(labs)) != len(labs):
        return "a launch label occurs more than once"
    if len(run["recoveries"]) > 1 or not all(type(r.get("failed")) is str and type(r.get("recovery")) is str and type(r.get("seeds")) is list
                                             and all(type(x) is int for x in r["seeds"]) for r in run["recoveries"]):
        return "the recovery record is malformed or names more than one recovery"
    t = run.get("terminal")
    if not isinstance(t, dict):
        return "the run record has no terminal execution record"
    if type(t.get("end")) is not str or not _num(t.get("t_wall")):
        return "the terminal execution record is incomplete (end reason and time required)"
    if t["end"] != run["end"]:
        return f"the terminal record's end reason {t['end'][:80]!r} contradicts the run's {run['end'][:80]!r}"
    if type(run.get("execution_complete")) is not bool:
        return "execution_complete is not a Boolean"
    if run["execution_complete"] != (completion(run) is None):
        return "execution_complete contradicts the end reason and the committed steps"
    return None


def completion(run):
    """None when the run record shows a COMPLETE execution, else why not: it ended "complete", and each of the 8 ordinary launches
    has a committed classification that is complete, or a verified infrastructure failure followed by the one recorded recovery
    classified complete."""
    if not isinstance(run, dict):
        return "no run record"
    if run.get("end") != "complete":
        return f"the run ended {run.get('end')!r}"
    steps, recs = _steps(run)
    by = {s["step"]: s for s in steps if type(s.get("step")) is str}
    state = lambda s: (s.get("classification") or {}).get("state") if isinstance(s, dict) and s.get("phase") == "classified" else None  # noqa: E731
    for a, b in ORDER:
        lab = label(a, b, 3)
        st = state(by.get(lab))
        if st == "complete":
            continue
        if st == "engineering" and len(recs) == 1 and recs[0].get("failed") == lab and state(by.get(recovery_label(lab))) == "complete":
            continue
        return f"{lab} has no committed complete outcome (state {st!r})"
    return None


def unrecorded_gpu_bound_s(run):
    """Upper bound of the GPU seconds missing from the ledger after a hard supervisor exit: a step left at "intent" or "started"
    has no ledger entry (the charge is written when the adapter returns), yet its process may have run up to its timeout plus the
    teardown allowance. Never assumed zero: any later authorization must count this bound as used (S3_AMENDMENT_1.md §3)."""
    import m10_ts3_launch as LA
    num = lambda v, d: v if type(v) in (int, float) and v >= 0 else d  # noqa: E731
    return round(sum(num(s.get("timeout_s"), LA.DRIVER_CLIENT_TIMEOUT_S) + num(s.get("teardown_reserve_s"), LA.TEARDOWN_RESERVE_S)
                     for s in _steps(run)[0] if s.get("phase") in ("intent", "started")), 1)


# ------------------------------------------------------------------ attempt 2 (turn 90)
def attempt1_ledger():
    return TS.jl(ATTEMPT1_LEDGER_FILE)


def instructions_check():
    """Attempt 1's instruction file: its recorded hash, exactly the 40 reserved seeds, each with an instruction."""
    if not INSTR.exists():
        return {"ok": False, "why": "missing"}
    d = json.loads(INSTR.read_text())
    keys = set(d.get("pairs", {}))
    want = {f"{TASK}|{s}" for s in SEEDS}
    ok = sha(INSTR) == INSTR_SHA256 and keys == want and all((d["pairs"][k] or {}).get("instruction") for k in want)
    return {"ok": ok, "sha256": sha(INSTR), "pairs": len(keys), "exactly_the_reserved_seeds": keys == want,
            "all_have_an_instruction": all((d["pairs"].get(k) or {}).get("instruction") for k in want)}


def attempt1_check():
    """Attempt 1 produced no policy step, program call, privileged row or outcome on the reserved seeds, and only ts3_A1 exists."""
    a1 = RUNS / label("A", 0)
    rec = a1 / "record"
    out = {"run_record_end": json.loads(RUN_RECORD.read_text())["end"] if RUN_RECORD.exists() else None,
           "episodes": len(TS.episodes(a1)), "privileged_files": sum(1 for _ in (a1 / "privileged").glob("*")) if (a1 / "privileged").is_dir() else 0,
           "calling_rows": len(TS.jl(rec / "calling.jsonl")), "schedule_rows": len(TS.jl(rec / "ts_schedule.jsonl")),
           "ownership_rows": len(TS.jl(rec / "ownership.jsonl")), "episode_folders": sorted(p.name for p in rec.glob("ep*")) if rec.is_dir() else [],
           "other_attempt1_labels": sorted(label(a, b) for a, b in ORDER[1:] if (RUNS / label(a, b)).exists())}
    out["ok"] = (out["run_record_end"] == "stopped after ts3_A1: rc 0, 0 of 10 episodes recorded (no retry)" and not any(
        out[k] for k in ("episodes", "privileged_files", "calling_rows", "schedule_rows", "ownership_rows", "episode_folders", "other_attempt1_labels")))
    return out


def prepare_attempt2():
    """CPU, once: the S3 ledger receives attempt 1's two entries verbatim (they went to S1's ledger), so the 8.0 h cap counts them."""
    want = attempt1_ledger()
    if LEDGER.exists():
        if TS.jl(LEDGER) == want:
            return {"ledger": str(LEDGER), "entries": want, "already": True}
        sys.exit(f"{LEDGER} exists with other content")
    WORK.mkdir(parents=True, exist_ok=True)
    LEDGER.write_text("".join(json.dumps(e) + "\n" for e in want))
    return {"ledger": str(LEDGER), "entries": want, "gpu_s": sum(e["wall_s"] for e in want)}


def manifest_attempt2():
    m = manifest()
    a1_s = sum(e["wall_s"] for e in attempt1_ledger())
    m.update({"stage": "m10_ts3_attempt2", "attempt": 2, "order": [label(a, b, 2) for a, b in ORDER], "plans": {label(a, b, 2): plans(a, b) for a, b in ORDER},
              "instructions": {"file": str(INSTR.relative_to(ROOT)), "sha256": INSTR_SHA256, "generated": "attempt 1 (turn 89), once; reused, never regenerated",
                               "generator_runs_in_attempt2": 0},
              "attempt1": {"labels_existing": [label("A", 0), f"rcv1_instructions_{INSTR_TAG}"], "ledger_entries": attempt1_ledger(), "gpu_s": a1_s,
                           "storage_bytes": ATTEMPT1_BYTES, "episodes": 0, "outcome": "none (infrastructure failure; ATTEMPT1_RESULTS.md)"},
              "remaining": {"gpu_s": GPU_CAP_H * 3600 - a1_s, "storage_gb": round(STORAGE_CAP_GB - ATTEMPT1_BYTES / 1e9, 6), "launches": len(ORDER), "generator_runs": 0},
              "run_record": str(RUN_RECORD2.relative_to(EXT))})
    m["caps"] = {**m["caps"], "instruction_runs": 0, "gpu_h_cap_total_including_attempt1": GPU_CAP_H, "extra_storage_gb_total_including_attempt1": STORAGE_CAP_GB}
    m["estimates"] = {**m["estimates"], "gpu_h": {**m["estimates"]["gpu_h"], "worst_attempt2": round(len(ORDER) * launch_worst_s() / 3600, 2)}}
    m["files_sha256"].update({str(p.relative_to(ROOT)): sha(p) for p in (ATTEMPT1_LEDGER_FILE, ATTEMPT1 / "run_record.json", INSTR)})
    return json.loads(json.dumps(m, default=str))


def refusal_attempt2():
    a = json.loads(AUTH2.read_text()) if AUTH2.exists() else {}
    if a.get("authorized") is not True or "user" not in str(a.get("authorized_by", "")):
        return "no S3 attempt-2 authorization from the user"
    if a.get("manifest") != manifest_attempt2():
        return "the authorization is for different files or limits"
    if RUN_RECORD2.exists() or any((RUNS / label(x, b, 2)).exists() for x, b in ORDER):
        return "S3 attempt 2 has already run; it runs once"
    if not instructions_check()["ok"]:
        return "attempt 1's instruction file is missing or differs from its recorded hash and seeds"
    if not attempt1_check()["ok"]:
        return "attempt 1 is not in its recorded state (no episode, call or privileged row)"
    if TS.jl(LEDGER) != attempt1_ledger():
        return "the S3 ledger does not hold exactly attempt 1's entries (run prepare_attempt2)"
    if sha(V3) != V3_SHA256:
        return "the frozen V3 file differs from its hash"
    return None


def run_attempt2():
    why = refusal_attempt2()
    if why:
        sys.exit(f"{why}; nothing was run")
    log = {"end": "complete", "attempt": 2, "instructions_sha256": sha(INSTR), "steps": []}
    try:
        _launches(configure(), log, 2)
    except SystemExit as e:
        log["end"] = f"stopped by the driver: {e}"
        return log
    except BaseException as e:
        log["end"] = f"stopped by an error: {type(e).__name__}: {e}"[:500]
        raise
    finally:
        RUN_RECORD2.write_text(json.dumps({**log, "gpu_used_s": round(gpu_used_s(), 1), "storage_gb": round(used_storage_gb(), 4)}, indent=1, default=str) + "\n")
    return log


def attempt2_check():
    """Attempt 2 is in its recorded state: stopped after ts3r2_A1 (1 engineering-terminated episode, no outcome), no other attempt-2
    label, the S3 ledger exactly attempt 1's two entries plus ts3r2_A1."""
    a2 = RUNS / label("A", 0, 2)
    eps = TS.episodes(a2)
    out = {"run_record_end": json.loads(RUN_RECORD2.read_text())["end"] if RUN_RECORD2.exists() else None,
           "episodes": [(e["seed"], e["closed_by"], e["steps"], e["success_signal_seen"]) for e in eps],
           "calling_rows": len(TS.jl(a2 / "record/calling.jsonl")), "ownership_rows": len(TS.jl(a2 / "record/ownership.jsonl")),
           "other_attempt2_labels": sorted(label(a, b, 2) for a, b in ORDER[1:] if (RUNS / label(a, b, 2)).exists()),
           "ledger_is_attempts_1_and_2": TS.jl(LEDGER) == TS.jl(ATTEMPT2_LEDGER_FILE), "gpu_used_s": gpu_used_s(),
           "storage_bytes": round(used_storage_gb() * 1e9)}
    out["ok"] = (out["run_record_end"] == ATTEMPT2_END and out["episodes"] == [(14100, "evaluator exit", 23, False)] and not out["calling_rows"]
                 and not out["ownership_rows"] and not out["other_attempt2_labels"] and out["ledger_is_attempts_1_and_2"]
                 and out["storage_bytes"] == PRIOR_BYTES)
    return out


def manifest_attempt3():
    import m10_ts3_launch as LA
    import m10_ts3_outcome as OC
    m = manifest_attempt2()
    prior = TS.jl(ATTEMPT2_LEDGER_FILE)
    used = round(sum(e["wall_s"] for e in prior), 1)
    x_worst_s, x_worst_gb = launch_worst_s(), launch_worst_gb()
    reserve = LA.TEARDOWN_RESERVE_S
    m.update({"stage": "m10_ts3_attempt3", "attempt": 3, "order": [label(a, b, 3) for a, b in ORDER], "plans": {label(a, b, 3): plans(a, b) for a, b in ORDER},
              "instructions": {**m["instructions"], "generator_runs_in_attempt2": 0, "generator_runs_in_attempt3": 0},
              "attempt2": {"labels_existing": [label("A", 0, 2)], "end": ATTEMPT2_END, "gpu_s": round(used - m["attempt1"]["gpu_s"], 1),
                           "outcome": "none (unexplained engineering timeout; ATTEMPT2_RESULTS.md)",
                           "seed_14100_arm_A": "23-step engineering-terminated trajectory, trusted side only, retained in the 40-seed block"},
              "prior_ledger_entries": prior,
              "remaining": {"gpu_s": round(GPU_CAP_H * 3600 - used, 1), "storage_gb": round(STORAGE_CAP_GB - PRIOR_BYTES / 1e9, 6), "launches": len(ORDER),
                            "recovery_launches": 1, "generator_runs": 0},
              "recovery": {"amendment": str(AMENDMENT1.relative_to(ROOT)), "amendment_sha256": sha(AMENDMENT1), "amendment_revision": 4,
                           "max_conditional_infrastructure_recovery_launches": 1, "official_outcome_reruns": 0,
                           "label": "<failed label>_x", "validator": "m10_ts3_outcome.py (launch classification, recovery eligibility, final collection)",
                           "episode_statuses": [*OC.OFFICIAL, OC.INTERRUPTED, OC.UNSTARTED, OC.AMBIGUOUS],
                           "infrastructure_errors": list(OC.INFRA_ERRORS), "transport_frames": list(OC.TRANSPORT_FRAMES),
                           "evaluator_status_required": OC.UNCAUGHT_EXCEPTION_RC, "watchdog_timeouts_recovered": False,
                           "typed_evidence": "flags are actual Booleans and present; step indices integers; reset plan equals the plan; trailer recorder_errors 0",
                           "interrupted_requires": "N + 1 < 1200",
                           "worst_recovery_launch_s": x_worst_s, "worst_recovery_launch_gb": round(x_worst_gb, 4)},
              "launch": {"launcher": str(LAUNCHER3.relative_to(ROOT)), "adapter": "m10_ts3_launch.run_process (the frozen driver's run_process, corrected)",
                         "teardown_reserve_s": reserve, "process_timeout_s": f"min({LA.DRIVER_CLIENT_TIMEOUT_S}, cap - used - {reserve})",
                         "admission": f"used + worst + {reserve} <= cap", "attempt_claim": str(CLAIM3.relative_to(EXT)), "label_claim": "os.mkdir of the label folder",
                         "client_markers_added": list(LA.S3_CLIENT_MARKERS), "elapsed_clock": "time.monotonic (wall-clock timestamps kept apart)",
                         "attempt_context": "run_process only under the attempt claim created by this process, with an exclusive flock for the launch"},
              "execution_record": {"step_phases": ["intent", "started", "ended", "classified"], "admitted_phase": "classified",
                                   "identity_checked": ["arm", "seeds", "recovery_of", "program", "program_sha256"], "initial_end": "running",
                                   "execution_complete": "terminal record committed, end complete, every ordinary launch complete or recovered",
                                   "evidence_sha256_globs": list(OC.EVIDENCE_GLOBS),
                                   "collection": "evidence hashes equal and the classification reproduced by the shared classifier",
                                   "record_validation": "every step typed and complete for its phase (label, identity, pid, timeout, start and end times, "
                                                        "charge, return code, cleanup, classification, evidence map); terminal record {end, t_wall} with end "
                                                        "equal to the run's and execution_complete a Boolean agreeing with the committed steps; never raises",
                                   "evidence_snapshot": "per launch, every evidence file read once (m10_ts3_outcome.Snapshot); hashes, classification and "
                                                        "metrics all from those bytes; no evidence file reopened",
                                   "verdict_withheld_when": ["run record problem", "invalid terminal or step record", "execution not complete", "rejected launch or record",
                                                             "launch stopped for review", "unadmitted output folder"],
                                   "hard_exit_gpu_bound": "timeout_s + teardown_reserve_s per step left at intent or started (never zero)"},
              "run_record": str(RUN_RECORD3.relative_to(EXT)), "result": str(RESULT3.relative_to(ROOT))})
    m["caps"] = {**{k: v for k, v in m["caps"].items() if k != "reruns"}, "official_outcome_reruns": 0, "conditional_infrastructure_recovery_launches_max": 1,
                 "gpu_h_cap_total_including_attempts_1_2": GPU_CAP_H, "extra_storage_gb_total_including_attempts_1_2": STORAGE_CAP_GB}
    m["estimates"] = {**m["estimates"], "gpu_h": {**m["estimates"]["gpu_h"], "worst_attempt3": round(len(ORDER) * launch_worst_s() / 3600, 2),
                                                  "worst_attempt3_with_recovery": round((len(ORDER) * launch_worst_s() + x_worst_s) / 3600, 2),
                                                  "admission_need_per_launch_s": launch_worst_s() + reserve},
                      "storage_gb": {**m["estimates"]["storage_gb"], "worst_attempt3_with_recovery": round((len(ORDER) + 1) * x_worst_gb, 4)}}
    m["modules_sha256"].update({x: sha(ROOT / x) for x in OUTCOME_MODULES})
    m["files_sha256"].pop(str(LAUNCHER.relative_to(ROOT)))                 # attempts 1-2's launcher; attempt 3 runs LAUNCHER3
    m["files_sha256"].update({str(p.relative_to(ROOT)): sha(p) for p in (AMENDMENT1, ATTEMPT2_LEDGER_FILE, ATTEMPT2 / "run_record.json", LAUNCHER3)})
    return json.loads(json.dumps(m, default=str))


def refusal_attempt3():
    a = json.loads(AUTH3.read_text()) if AUTH3.exists() else {}
    if a.get("authorized") is not True or "user" not in str(a.get("authorized_by", "")):
        return "no S3 attempt-3 authorization from the user"
    if a.get("manifest") != manifest_attempt3():
        return "the authorization is for different files or limits"
    if CLAIM3.exists() or RUN_RECORD3.exists() or any((RUNS / x).exists() for a_, b in ORDER for x in (label(a_, b, 3), recovery_label(label(a_, b, 3)))):
        return "S3 attempt 3 has already run; it runs once"
    if not instructions_check()["ok"]:
        return "attempt 1's instruction file is missing or differs from its recorded hash and seeds"
    if not attempt1_check()["ok"]:
        return "attempt 1 is not in its recorded state"
    if not attempt2_check()["ok"]:
        return "attempt 2 is not in its recorded state (run record, one engineering-terminated episode, ledger, storage)"
    if sha(V3) != V3_SHA256:
        return "the frozen V3 file differs from its hash"
    return None


def run_attempt3():
    import m10_ts3_launch as LA
    why = refusal_attempt3()
    if why:
        sys.exit(f"{why}; nothing was run")
    if not LA.claim(CLAIM3):                                       # atomic: two concurrent invocations cannot both pass this line
        sys.exit("S3 attempt 3 was claimed by another invocation; it runs once; nothing was run")
    log = {"end": "running", "execution_complete": False, "attempt": 3, "instructions_sha256": sha(INSTR), "amendment_sha256": sha(AMENDMENT1),
           "recoveries": [], "steps": []}
    _save3(log)                                                    # committed as running: a hard exit can never leave "complete"
    try:
        _launches3(configure(LAUNCHER3), log)
    except SystemExit as e:
        log["end"] = f"stopped by the driver: {e}"
        return log
    except BaseException as e:
        log["end"] = f"stopped by an error: {type(e).__name__}: {e}"[:500]
        raise
    finally:
        log["terminal"] = {"end": log["end"], "t_wall": time.time()}       # the terminal execution record
        log["execution_complete"] = completion(log) is None
        _save3(log)
    return log


# ------------------------------------------------------------------ metrics (CPU, after the run; S3_PROTOCOL.md §4)
PROBE = re.compile(r"(-?\d+)/(-?\d+):([Cn])(\d+)")


def probes(evidence):
    """V3's own per-probe log in its evidence string: offset and whether its lag test reported contact (C) or not (n)."""
    return [{"offset_cm": (int(x), int(y)), "contact_reported": c == "C", "advance_cm": int(a)} for x, y, c, a in PROBE.findall(evidence or "")]


def _robot(name, sw):
    return name not in sw and name not in ("table", "ground") and not name.startswith("ground")


def episode(run_dir, s, steps=None, priv=None):
    """Trusted record of one episode (full episode from reset). Attempt 3 passes the client step rows and the privileged
    (header, {step: row}) parsed from the launch's verified evidence snapshot (_verify); nothing is read from the folder then."""
    ep, seed = s["episode"], s["seed"]
    d = Path(run_dir) / "record" / f"ep{ep:02d}_seed{seed}"
    steps = TS.jl(d / "steps.jsonl") if steps is None else steps
    first = next((r for r in steps if r.get("is_success")), None)
    inv = s["capability"]["invocations"]
    moved = [c for c in inv if c.get("kind") not in (None, CR.OBSERVATION) and c.get("steps")]
    hdr, rows = TS.priv(run_dir, seed, ep) if priv is None else priv
    out = {"seed": seed, "episode": ep, "steps": s["steps"], "closed_by": s["closed_by"], "success": bool(s["success_signal_seen"]), "success_step": first["step"] if first else None,
           "success_source": first.get("source") if first else None, "instruction": s.get("instruction"), "first_chunk_sha256": s.get("first_chunk_sha256"),
           "torch_rng_after_reseed": s.get("torch_rng_after_reseed"),
           "calls": {k: sum(c.get("kind") == k for c in inv) for k in (CR.OBSERVATION, *CR.ATTEMPTS)}, "call_ends": [c.get("end") for c in inv],
           "rejected": sum(c.get("end") == "rejected_action" for c in inv), "failed": sum(c.get("end") == "failed" for c in inv),
           "opportunities_refused": {}, "steps_under_program": s["capability"]["steps_under_capability"],
           "termination": SC.termination(inv, s["success_signal_seen"], first.get("source") if first else None), "privileged": hdr is not None}
    for t in s.get("trigger_candidates", []):
        if not t.get("acted"):
            k = t.get("not_acted_because") or "not acted"
            out["opportunities_refused"][k] = out["opportunities_refused"].get(k, 0) + 1
    out["opportunities"] = len(s.get("trigger_candidates", []))
    if hdr is None:
        return out
    sw, name = TS.switch_links(hdr)
    ks = sorted(rows)
    r0, rN = rows[ks[0]], rows[ks[-1]]
    out["initial_row"] = {"step": ks[0], **TS.at_step(hdr, r0)}
    root0 = r0["articulations"][name]["root"][:3]
    out["switch"] = {"qpos_start": r0["articulations"][name]["qpos"][0], "qpos_end": rN["articulations"][name]["qpos"][0],
                     "qpos_max": max(rows[k]["articulations"][name]["qpos"][0] for k in ks),
                     "root_max_displacement_m": round(max(math.dist(root0, rows[k]["articulations"][name]["root"][:3]) for k in ks), 5)}
    under = set()
    for c in moved:
        under.update(range(c["start_step"] + 1, c["end_step"] + 1))
    other = {"program": 0, "policy": 0}
    for k in ks:
        bad = [p for p in rows[k].get("contacts", []) if (_robot(p[0], sw) and p[1] in ("table",)) or (_robot(p[1], sw) and p[0] in ("table",))]
        if bad:
            other["program" if k in under else "policy"] += 1
    out["robot_table_contact_steps"] = other
    out["program_calls"] = []
    for c in moved:
        rng = [k for k in ks if c["start_step"] < k <= c["end_step"]]
        q = [rows[k]["articulations"][name]["qpos"][0] for k in rng]
        con = [bool(TS.robot_switch_pairs(rows[k], sw)) for k in rng]
        pr = probes((c.get("decisions") or [{}])[-1].get("evidence") or c.get("detail"))
        out["program_calls"].append({"start_step": c["start_step"], "end_step": c["end_step"], "end": c.get("end"), "steps": c.get("steps"), "probes": len(pr),
                                     "probes_contact_reported": sum(p["contact_reported"] for p in pr), "robot_switch_contact_steps": sum(con),
                                     "switch_qpos_gain": round((max(q) - q[0]) if q else 0.0, 5), "success_in_call": bool(first and c["start_step"] < first["step"] <= c["end_step"])})
    return out


_METRIC_ERRORS = (KeyError, IndexError, TypeError, ValueError, AttributeError, ZeroDivisionError)


def _verify(L):
    """Why an identified launch's recorded outcome cannot be used now, or None. Turn 95: ONE evidence snapshot (the bytes of every
    evidence file, read once; m10_ts3_outcome.Snapshot) serves all three uses, so they can never see different content:
    (1) integrity: the sha256 of the snapshot's bytes equals the map recorded at classification (nothing changed, missing or added);
    (2) the shared classifier, run on the snapshot with the recorded return code and cleanup, reproduces the recorded
        classification exactly (state, reason, statuses, per-episode detail, final exception, marker). Sets L["fresh"];
    (3) the metrics of every official episode are extracted from the snapshot's parsed rows. Sets L["records"]: {episode index:
        record, or the name of the error that prevented it}.
    The snapshot is released on return; no evidence file is opened again for this launch."""
    import m10_ts3_outcome as OC
    s, d = L["step"], RUNS / L["label"]
    snap = OC.Snapshot(d)
    was, now = s.get("evidence"), snap.hashes()
    if not isinstance(was, dict) or not was:
        return "no evidence hashes were recorded at classification"
    if now != was:
        ch = sorted(set(now) ^ set(was)) + sorted(k for k in set(now) & set(was) if now[k] != was[k])
        return f"evidence changed, missing or added after classification ({', '.join(ch[:3])}{' ...' if len(ch) > 3 else ''})"
    c = OC.classify(snap, L["plan"], instructions(), {"rc": s.get("rc"), "cleanup": s.get("cleanup")})
    L["fresh"] = c
    if json.loads(json.dumps({k: v for k, v in c.items() if k != "rerun"}, default=str)) != s.get("classification"):
        return "the recorded classification is not reproduced from the recorded evidence, return code and cleanup"
    L["records"] = {}
    if not c["problems"]:
        summ = {e.get("episode"): e for e in OC.load(snap)["episodes"]}
        for e in c["episodes"]:
            if e["status"] in OC.OFFICIAL:
                i, seed = e["index"], e["seed"]
                try:
                    prow = snap.jsonl(TS.priv_file(d, seed, i))[0]
                    L["records"][i] = episode(d, summ[i], steps=snap.jsonl(d / "record" / f"ep{i:02d}_seed{seed}" / "steps.jsonl")[0],
                                              priv=(prow[0], {r["step"]: r for r in prow[1:] if "step" in r}) if prow else (None, {}))
                except _METRIC_ERRORS as x:
                    L["records"][i] = type(x).__name__
    return None


def admitted(run):
    """Turn 94 (Codex re-audit): the launches final analysis may read, from the attempt-3 run record only, never from folder names
    or a pre-launch flag. A step is admitted only if ALL hold:
      - its label occurs once, and its phase is "classified" with return code, cleanup, charge, classification and evidence hashes,
        every field of the step correctly typed and present (step_problem(), turn 95: label, identity, process id, timeout, start
        and end times, charge, return code, cleanup, classification, evidence map);
      - its recorded arm, seeds, recovery parent, program and program hash equal the frozen plan's (an ordinary launch: the plan of
        its label; a recovery: THE one recorded recovery of an admitted ordinary launch that the classifier, re-run now, still
        finds a verified infrastructure failure, with the validated remainder as its plan);
      - _verify(): evidence integrity and an identically reproduced classification.
    Returns (admitted [{"label", "arm", "plan", "step", "fresh"}], rejected [{"label", "why"}]). Never raises on bad content."""
    ordinary = {label(a, b, 3): (a, plans(a, b)) for a, b in ORDER}
    steps, recs = _steps(run)
    labs = [s.get("step") for s in steps]
    out, rejected = [], []
    for s in steps:
        lab = s.get("step")
        L = None
        try:
            if labs.count(lab) > 1:
                why = "more than one step with this label in the run record"
            elif s.get("phase") == "refused":
                continue                                               # the adapter refused before any process: nothing to admit
            elif s.get("phase") != "classified" or any(s.get(k) is None for k in ("rc", "cleanup", "wall_s", "classification", "evidence")):
                missing = [k for k in ("rc", "cleanup", "wall_s", "classification", "evidence") if s.get(k) is None]
                why = f"no committed process outcome (phase {s.get('phase')!r}; missing {missing})"
            elif step_problem(s):
                why = f"execution record invalid: {step_problem(s)}"
            else:
                why, parent = None, None
                if lab in ordinary:
                    arm, plan = ordinary[lab]
                else:
                    r = [x for x in recs if x.get("recovery") == lab]
                    f = next((x for x in out if r and x["label"] == r[0].get("failed") and x["label"] in ordinary), None)
                    if len(recs) != 1 or len(r) != 1 or f is None or lab != recovery_label(f["label"]):
                        why = "not the one recorded recovery of an admitted, verified launch"
                    elif f["fresh"].get("state") != "engineering":
                        why = f"the failed launch is not a verified infrastructure failure ({f['fresh'].get('state')}: {f['fresh'].get('why')})"
                    elif [p["env_seed"] for p in f["fresh"]["rerun"]] != r[0].get("seeds"):
                        why = "recovery seeds differ from the failed launch's validated remainder"
                    else:
                        arm, plan, parent = f["arm"], f["fresh"]["rerun"], f["label"]
                if why is None:
                    ident = {"arm": arm, "seeds": [p["env_seed"] for p in plan], "recovery_of": parent, "program": str(PROGRAM[arm]),
                             "program_sha256": V3_SHA256 if arm == "B" else sha(PROGRAM[arm])}
                    bad = [k for k, v in ident.items() if s.get(k) != v]
                    L = {"label": lab, "arm": arm, "plan": plan, "step": s}
                    why = f"recorded {', '.join(bad)} differ from the frozen plan" if bad else _verify(L)
        except (TypeError, ValueError, KeyError, AttributeError, IndexError, OSError) as e:
            why = f"run-record step could not be validated ({type(e).__name__})"
        if why:
            rejected.append({"label": lab if type(lab) is str else str(lab)[:40], "why": why})
        else:
            out.append(L)
    return out, rejected


def collect(run):
    """Official records per arm from admitted launches only (admitted(): identity, evidence integrity and the re-run shared
    classifier, so classification and collection apply the same validation). A launch whose records are malformed or outside the
    plan contributes nothing. A launch the classifier stops for review keeps its independently validated official episodes and is
    listed under "review". Episodes without an official outcome, rejected launches or records, duplicates (both excluded) and
    unadmitted ts3r3_* folders are reported apart and never paired. Never raises on bad content.
    Turn 95: no evidence file is read here. Each launch's statuses (L["fresh"]) and metrics (L["records"]) were both produced by
    _verify() from the one snapshot whose hashes it checked."""
    import m10_ts3_outcome as OC
    launches, rejected = admitted(run)
    recs, dup, not_official, review = {"A": {}, "B": {}}, {"A": set(), "B": set()}, [], []
    for L in launches:
        c = L["fresh"]
        if c["problems"]:
            rejected.append({"label": L["label"], "why": f"launch records malformed or outside the plan ({'; '.join(c['problems'])})"})
            continue
        if c["state"] == "stop":
            review.append({"label": L["label"], "why": c["why"]})
        for e in c["episodes"]:
            arm, seed = L["arm"], e["seed"]
            if e["status"] not in OC.OFFICIAL:
                not_official.append({"arm": arm, "label": L["label"], **{k: e.get(k) for k in ("seed", "index", "status", "reason", "steps")}})
                continue
            if seed in recs[arm] or seed in dup[arm]:
                dup[arm].add(seed)
                recs[arm].pop(seed, None)
                continue
            m = L["records"].get(e["index"])
            if isinstance(m, dict):
                recs[arm][seed] = {**m, "label": L["label"], "status": e["status"]}
            else:
                rejected.append({"label": L["label"], "seed": seed, "why": f"metrics could not be computed from the record ({m})"})
    rejected += [{"arm": arm, "seed": s, "why": "more than one official record (never retried); both excluded"} for arm in "AB" for s in sorted(dup[arm])]
    names = {L["label"] for L in launches}
    unadmitted = sorted(p.name for p in RUNS.glob("ts3r3_*") if p.name not in names)
    return recs, {"admitted": sorted(names), "rejected": rejected, "review": review, "not_official": not_official, "unadmitted_outputs": unadmitted}


def pair_valid(a, b):
    """Both episodes recorded with privileged records, same instruction, and the same initial scene (switch pose and joint,
    robot arms and fingers, contact pairs) within the S1b tolerances at the first recorded row."""
    if a is None or b is None or not (a.get("privileged") and b.get("privileged")):
        return False, "missing record"
    if a["instruction"] != b["instruction"]:
        return False, "instruction differs"
    x, y = a["initial_row"], b["initial_row"]
    d = {"qpos_rad": abs(x["qpos"] - y["qpos"]), "root_m": math.dist(x["root"], y["root"]), "arm_rad": max(abs(u - v) for u, v in zip(x["arm"], y["arm"])),
         "finger_m": max((abs(x["fingers"][j] - y["fingers"].get(j, math.inf)) for j in x["fingers"]), default=0.0)}
    ok = all(d[k] <= TS.TOL[k] for k in TS.TOL) and x["pairs"] == y["pairs"] and x["step"] == y["step"]
    return ok, None if ok else f"initial scene differs {({k: round(v, 6) for k, v in d.items()})}"


def summarize(A, B):
    pairs, rows = [], []
    for s in SEEDS:
        a, b = A.get(s), B.get(s)
        ok, why = pair_valid(a, b)
        pairs.append({"seed": s, "valid": ok, "a": bool(a and a["success"]), "b": bool(b and b["success"])})
        if not ok:
            rows.append({"seed": s, "valid": False, "why": why})
            continue
        kind = ("kept" if a["success"] and b["success"] else "lost" if a["success"] else "gained" if b["success"] else "persistent_failure")
        moved = bool(b["calls"].get("physical") or b["calls"].get("partial"))
        rows.append({"seed": s, "valid": True, "pair": kind, "a_step": a["success_step"], "b_step": b["success_step"], "b_success_source": b["success_source"],
                     "b_program_moved": moved, "same_first_chunk": a["first_chunk_sha256"] == b["first_chunk_sha256"],
                     "evidence": ("program_completed" if kind == "gained" and b["success_source"] == "capability" else
                                  "no_program_action" if kind in ("gained", "lost") and not moved else
                                  "program_acted" if kind in ("gained", "lost") else None)})
    dec = decision(pairs)

    def eff(R):
        st = [R[s]["steps"] for s in SEEDS if s in R]
        return {"episodes": len(st), "total_steps": sum(st), "mean_steps_all_episodes": round(sum(st) / len(st), 1) if st else None,
                "success_by_step": {t: sum(1 for s in R if R[s]["success"] and R[s]["success_step"] <= t) for t in range(200, EPISODE_STEPS + 1, 200)},
                "restricted_mean_time_to_success": round(sum(min(R[s]["success_step"] or EPISODE_STEPS, EPISODE_STEPS) for s in R) / len(R), 1) if R else None}

    valid = [r for r in rows if r["valid"]]
    slow = [r for r in valid if r["a_step"] and r["a_step"] > 200]
    B_calls = [c for s in B for c in B[s].get("program_calls", [])]
    return {"decision": dec, "pairs": rows,
            "efficiency": {"A": eff(A), "B": eff(B), "paired_step_difference_mean": round(sum(B[r["seed"]]["steps"] - A[r["seed"]]["steps"] for r in valid) / len(valid), 1) if valid else None,
                           "note": "all episodes counted; failures at 1,200; success steps among successes are reported apart, never alone"},
            "evidence_strength": {k: sum(r.get("evidence") == k for r in valid) for k in ("program_completed", "program_acted", "no_program_action")},
            "completion_source_B": {k: sum(1 for s in B if B[s]["success"] and B[s]["success_source"] == k) for k in ("capability", "policy")},
            "slow_baseline_successes": {"n": len(slow), "kept": sum(r["pair"] == "kept" for r in slow), "lost": sum(r["pair"] == "lost" for r in slow)},
            "calls": {arm: {k: sum(R[s]["calls"].get(k, 0) for s in R) for k in (CR.OBSERVATION, *CR.ATTEMPTS)} for arm, R in (("A", A), ("B", B))},
            "opportunities": {arm: sum(R[s]["opportunities"] for s in R) for arm, R in (("A", A), ("B", B))},
            "opportunities_refused": {arm: _merge([R[s]["opportunities_refused"] for s in R]) for arm, R in (("A", A), ("B", B))},
            "contact_estimation_B": {"physical_calls": len(B_calls), "probes": sum(c["probes"] for c in B_calls), "probes_contact_reported": sum(c["probes_contact_reported"] for c in B_calls),
                                     "calls_with_robot_switch_contact": sum(c["robot_switch_contact_steps"] > 0 for c in B_calls),
                                     "calls_reporting_contact_with_contact": sum(c["probes_contact_reported"] > 0 and c["robot_switch_contact_steps"] > 0 for c in B_calls),
                                     "calls_reporting_contact_without_contact": sum(c["probes_contact_reported"] > 0 and c["robot_switch_contact_steps"] == 0 for c in B_calls),
                                     "calls_with_switch_motion": sum(c["switch_qpos_gain"] >= TS.MOVE_RAD for c in B_calls), "calls_ending_in_success": sum(c["success_in_call"] for c in B_calls),
                                     "note": "V3's contact flag estimates arm resistance (commanded vs measured); it is compared with simulator contacts here, trusted side only; "
                                             "it is not an estimate of the switch's completion state"},
            "limits": {arm: {"rejected_actions": sum(R[s]["rejected"] for s in R), "failed_calls": sum(R[s]["failed"] for s in R),
                             "over_physical_limit": sum((R[s]["calls"].get("physical", 0) + R[s]["calls"].get("partial", 0) + R[s]["calls"].get("failed", 0)) > CR.PHYSICAL_MAX for s in R),
                             "over_total_limit": sum(len(R[s]["call_ends"]) > CR.TOTAL_MAX for s in R), "missing_privileged": sum(not R[s]["privileged"] for s in R)}
                       for arm, R in (("A", A), ("B", B))},
            "side_effects": {arm: {"switch_root_max_displacement_m": max((R[s].get("switch", {}).get("root_max_displacement_m", 0) for s in R), default=None),
                                   "episodes_root_moved_over_1mm": sum(R[s].get("switch", {}).get("root_max_displacement_m", 0) > TS.TOL["root_m"] for s in R),
                                   "robot_table_contact_steps": _merge([R[s].get("robot_table_contact_steps", {}) for s in R])} for arm, R in (("A", A), ("B", B))},
            "verification": {"declared_completed": sum(B[s]["termination"]["declared_completed"] for s in B),
                             "categories": _merge([{B[s]["termination"]["category"]: 1} for s in B]),
                             "note": "simulator termination at success is not credited as the program's own verification"}}


def _merge(ds):
    out = {}
    for d in ds:
        for k, v in d.items():
            out[k] = out.get(k, 0) + v
    return out


def finish():
    """Attempt 3 (attempt 2's result is s3_result.json, written in turn 91 and kept). Bound to the run record (collect()).
    execution_complete is True only when the run record is a valid terminal execution record (record_problem(), turn 95: typed
    steps, a complete terminal record agreeing with the end reason), says so itself, completion() confirms it from the committed steps, and every launch it relies on is admitted (identity, evidence and classification verified now). The frozen decision() is computed unchanged; its statistical category is REPORTED only when the
    execution is complete and nothing needs review (no run-record problem, no rejected launch or record, no launch stopped for
    review, no unadmitted output). Otherwise the category is "incomplete" with the reasons under "verdict_withheld": a
    review-required execution never yields a conclusive verdict, even with 40 apparent pairs."""
    run, problem = None, None
    try:
        run = json.loads(RUN_RECORD3.read_text()) if RUN_RECORD3.exists() else None
        problem = None if isinstance(run, dict) else "no run record" if run is None else "run record is not an object"
    except ValueError:
        problem = "run record malformed"
    run = run if isinstance(run, dict) else None
    recs, rep = collect(run)
    summary = summarize(recs["A"], recs["B"])
    incomplete = "no usable run record" if run is None else record_problem(run) or (
        "the run record does not state execution_complete" if run.get("execution_complete") is not True else completion(run))
    if incomplete is None:                                         # the record says complete: every launch it relies on must also verify now
        need = [label(a, b, 3) for a, b in ORDER] + [r["recovery"] for r in run["recoveries"]]
        lost = [x for x in need if x not in rep["admitted"]]
        incomplete = f"launches the record relies on are not verified at collection: {lost}" if lost else None
    withheld = ([f"run record: {problem}"] if problem else []) + ([f"execution not complete: {incomplete}"] if incomplete else []) \
        + [f"rejected: {x.get('label') or x.get('seed')}: {x['why']}" for x in rep["rejected"]] \
        + [f"stopped for review: {x['label']}: {x['why']}" for x in rep["review"]] \
        + [f"unadmitted output folder: {x}" for x in rep["unadmitted_outputs"]]
    if withheld:
        summary["decision"] = {**summary["decision"], "category": "incomplete", "verdict_withheld": withheld}
    res = {"run": run, "attempt": 3, "run_record_problem": problem, "execution_complete": incomplete is None, "execution_incomplete_because": incomplete,
           "gpu_unrecorded_upper_bound_s": unrecorded_gpu_bound_s(run), "summary": summary, **rep, "A": recs["A"], "B": recs["B"]}
    RESULT3.write_text(json.dumps(res, indent=1, default=str) + "\n")
    return {**summary, **{k: res[k] for k in ("run_record_problem", "execution_complete", "execution_incomplete_because", "gpu_unrecorded_upper_bound_s", *rep)}}


# ------------------------------------------------------------------ CPU pre-launch check
def check():
    import scale001_m4r1_driver as DRV
    import m10_ts2_panel as P
    import scale001_m4_simguard as SG
    lib = P.libraries(LAUNCHER)
    fp = DRV.footprint_gb()
    est = estimates()
    pl = [p for a, b in ORDER for p in plans(a, b)]
    return {"v3_sha256_ok": sha(V3) == V3_SHA256 if V3.exists() else False, "frozen_record": FROZEN.exists(),
            "seeds": {"n": len(SEEDS), "first": SEEDS[0], "last": SEEDS[-1], "each_once_per_arm": all(sorted(p["env_seed"] for p in pl if p["ts"]["arm"] == a) == SEEDS for a in "AB")},
            "arms_differ_only_in_program": all({k: v for k, v in x.items() if k not in ("capability", "ts")} == {k: v for k, v in y.items() if k not in ("capability", "ts")}
                                               for b in range(len(BLOCKS)) for x, y in zip(plans("A", b), plans("B", b))),
            "libraries": lib, "simulator_busy": SG.busy(), "footprint_gb": round(fp, 3), "headroom_to_guard_gb": round(CEILING_GB - PEAK_GB - fp, 3),
            "worst_storage_fits_headroom": est["storage_gb"]["worst"] <= CEILING_GB - PEAK_GB - fp, "estimates": est,
            "not_yet_run": not (RUN_RECORD.exists() or INSTR.exists() or any((RUNS / label(a, b)).exists() for a, b in ORDER)),
            "authorization_present": AUTH.exists(),
            "attempt2": {"instructions": instructions_check(), "attempt1": attempt1_check(), "ledger_holds_attempt1": TS.jl(LEDGER) == attempt1_ledger(),
                         "gpu_used_s": gpu_used_s(), "gpu_remaining_s": GPU_CAP_H * 3600 - gpu_used_s(), "storage_used_gb": round(used_storage_gb(), 6),
                         "storage_remaining_gb": round(STORAGE_CAP_GB - used_storage_gb(), 6),
                         "worst_fits": {"gpu": gpu_used_s() + len(ORDER) * launch_worst_s() <= GPU_CAP_H * 3600,
                                        "s3_storage": used_storage_gb() + len(ORDER) * launch_worst_gb() <= STORAGE_CAP_GB,
                                        "disk_guard": len(ORDER) * launch_worst_gb() <= CEILING_GB - PEAK_GB - fp},
                         "not_yet_run": not (RUN_RECORD2.exists() or any((RUNS / label(a, b, 2)).exists() for a, b in ORDER)),
                         "authorization_present": AUTH2.exists()},
            "attempt3": {"attempt2": attempt2_check(), "gpu_remaining_s": round(GPU_CAP_H * 3600 - gpu_used_s(), 1),
                         "storage_remaining_gb": round(STORAGE_CAP_GB - used_storage_gb(), 6), "launcher": P.libraries(LAUNCHER3),
                         "worst_fits": {"gpu_8": gpu_used_s() + len(ORDER) * launch_worst_s() <= GPU_CAP_H * 3600,
                                        "gpu_8_last_admission_with_reserve": gpu_used_s() + len(ORDER) * launch_worst_s() + _reserve() <= GPU_CAP_H * 3600,
                                        "gpu_8_plus_recovery": gpu_used_s() + (len(ORDER) + 1) * launch_worst_s() + _reserve() <= GPU_CAP_H * 3600,
                                        "storage_8": used_storage_gb() + len(ORDER) * launch_worst_gb() <= STORAGE_CAP_GB,
                                        "storage_8_plus_recovery": used_storage_gb() + (len(ORDER) + 1) * launch_worst_gb() <= STORAGE_CAP_GB},
                         "not_yet_run": not (CLAIM3.exists() or RUN_RECORD3.exists() or any((RUNS / x).exists() for a, b in ORDER for x in (label(a, b, 3), recovery_label(label(a, b, 3))))),
                         "authorization_present": AUTH3.exists()}}


def _reserve():
    import m10_ts3_launch as LA
    return LA.TEARDOWN_RESERVE_S


if __name__ == "__main__":
    cmd = (sys.argv[1:] or [""])[0]
    f = {"freeze": freeze_v3, "check": check, "manifest": manifest, "run": run, "finish": finish, "prepare_attempt2": prepare_attempt2,
         "manifest_attempt2": manifest_attempt2, "run_attempt2": run_attempt2, "manifest_attempt3": manifest_attempt3, "run_attempt3": run_attempt3}.get(cmd)
    r = f() if f else __doc__
    print(r if isinstance(r, str) else json.dumps(r, indent=1, default=str))
