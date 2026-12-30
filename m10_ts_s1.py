#!/usr/bin/env python3
"""SCALE001-M10 turn_switch S1 (fresh pi0.5 baseline, schedule of the frozen rule m10ts/1 logged only) and conditional S1b
(prefix-replay fidelity at step 100). TRUSTED SIDE. $0, no model request. Protocol (frozen before any launch):
docs/scale001/m10/turn_switch/S1_PROTOCOL.md.

  ../external/scale001/policy-venv/bin/python -B m10_ts_s1.py check      CPU: pre-launch validation (no simulator)
  ../external/scale001/policy-venv/bin/python -B m10_ts_s1.py manifest   what the authorization must repeat
  ../external/scale001/policy-venv/bin/python -B m10_ts_s1.py run        instructions, S1, then S1b only if S1 passes the frozen
                                                                         go/no-go; once, under the written authorization
  ../external/scale001/policy-venv/bin/python -B m10_ts_s1.py finish     CPU: docs/scale001/m10/turn_switch/s1_result.json

Reused unchanged: the existing driver (scale001_m4rc_v1_driver.run_process and _generate: one simulator, simguard, disk
guard, deadline, ledger, cleanup), the frozen recorder stack through m10_ts_client.py, the calling rule's limits
(m10_ho_calling), and the S0 feature code (docs/scale001/m10/turn_switch/s0_analysis.py). Nothing here acts on the robot."""
import hashlib
import json
import math
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import m10_ho_calling as CR  # noqa: E402

DOCS = ROOT / "docs/scale001/m10/turn_switch"
PROTOCOL, RULE, FREEZE = DOCS / "S1_PROTOCOL.md", DOCS / "S0_CALLING_RULE.md", DOCS / "freeze.json"
EXT = ROOT.parent / "external/scale001"
RUNS = EXT / "out/m4r1"
WORK = EXT / "out/m10ts"
LEDGER = WORK / "gpu_ledger_ts.jsonl"
AUTH = DOCS / "s1_authorization.json"
LAUNCHER = DOCS / "run_ts.sh"
INSTR = DOCS / "instructions_ts_s1.json"
ABSTAIN = ROOT / "docs/scale001/m4r1/fixtures/abstain.py"
TASK = "turn_switch"
SEEDS = list(range(14000, 14020))
RESERVED = (14100, 14139)                                  # independent block: never used here, never in an agent file
S1, S1B = "ts_s1", "ts_s1b"
# attempt 1 (turn 80) stopped in its generator run (record out/m10ts/run.json, authorization archived; both kept unchanged).
# Attempt 2 (user's follow-up turn 80 instruction): one more generator run under its own tag and record, then S1 and conditional S1b.
ATTEMPT, INSTR_TAG = 2, "ts_s1_r2"
PRIOR_RECORD, RUN_RECORD = WORK / "run.json", WORK / "run_r2.json"

# ------------------------------------------------------------------ the frozen rule m10ts/1 (S0_CALLING_RULE.md): schedule only
SCHEDULE_EVERY, EPISODE_STEPS, CALL_STEPS = 100, 1200, 300


def opportunity(s):
    """The call point of m10ts/1 after step s of a still-running episode, or None. Step count only."""
    if s <= 0 or s % SCHEDULE_EVERY or s >= EPISODE_STEPS:
        return None
    k = s // SCHEDULE_EVERY
    return {"step": s, "index": k, "within_call_limit": k <= CR.TOTAL_MAX, "remaining_steps": EPISODE_STEPS - s,
            "executable_steps": min(EPISODE_STEPS - s, CR.PHYSICAL_MAX * CALL_STEPS)}


# ------------------------------------------------------------------ limits (S1_PROTOCOL.md §2, §4)
GPU_S1_S, GPU_S1B_S, GPU_TOTAL_S = 1.6 * 3600, 0.2 * 3600, 1.8 * 3600
WALL_S1_S = 2.0 * 3600
STORAGE_CAP_GB = 0.25
EP_WORST_S, START_S, S1B_EP_WORST_S, INSTR_WORST_S = 300, 300, 60, 900
PEAK_GB, CEILING_GB, MARGIN_GB = 0.5, 45.0, 20.0           # = the acquisition tool host's disk guard (as E2)
PER_STEP_GB = 8e-6                                         # 8 KB per simulated step before any measurement (E2's prior)

# ------------------------------------------------------------------ go / no-go and S1b (S1_PROTOCOL.md §3, §4)
MIN_FAILURES, MOVE_RAD = 3, 0.01
REPLAY_UNTIL, MAX_FAIL, MAX_SUCC = 100, 9, 3
TOL = {"qpos_rad": 0.005, "root_m": 0.001, "arm_rad": 0.01, "finger_m": 0.002}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def jl(p):
    return [json.loads(x) for x in open(p)] if Path(p).exists() else []


def caps():
    return {"instruction_runs": 1, "launches": {"S1": 1, "S1b": "at most 1, only if S1 passes the frozen go/no-go"}, "episodes": {"S1": len(SEEDS), "S1b": MAX_FAIL + MAX_SUCC},
            "gpu_h": {"S1_including_instructions": 1.6, "S1b": 0.2, "combined": 1.8}, "wall_h_S1": 2.0, "api_usd": 0, "model_requests": 0,
            "extra_storage_gb": STORAGE_CAP_GB, "simulation_only": True, "training": False, "downloads": 0, "reruns": 0}


# ------------------------------------------------------------------ privileged record helpers (trusted side)
def priv_file(run, seed, ep):
    return Path(run) / "privileged" / f"priv_{TASK}_seed{seed}_ep{ep:02d}.jsonl"


def priv(run, seed, ep):
    rows = jl(priv_file(run, seed, ep))
    if not rows:
        return None, {}
    return rows[0], {r["step"]: r for r in rows[1:] if "step" in r}


def switch_links(hdr):
    return set(hdr["articulations"][0]["links"]), hdr["articulations"][0]["name"]


def robot_switch_pairs(row, links):
    return sorted({(c[0], c[1]) if c[1] in links else (c[1], c[0]) for c in row.get("contacts", [])
                   if ((c[0] in links) != (c[1] in links)) and "table" not in (c[0], c[1])})


def classify(hdr, rows, success):
    """S1_PROTOCOL.md §3. Returns the class and the trusted timing facts."""
    links, name = switch_links(hdr)
    steps = sorted(rows)
    q = [rows[s]["articulations"][name]["qpos"][0] for s in steps]
    con = [bool(robot_switch_pairs(rows[s], links)) for s in steps]
    fc = next((s for s, c in zip(steps, con) if c), None)
    fm = next((s for s, v in zip(steps, q) if v > q[0] + MOVE_RAD), None)
    facts = {"contact_steps": sum(con), "first_contact_step": fc, "first_move_step": fm, "qpos_reset": round(q[0], 4), "qpos_max": round(max(q), 4)}
    if success:
        return "success", facts
    if not any(con):
        return "no_approach", facts
    return ("partial_actuation" if max(q) - q[0] >= MOVE_RAD else "contact_no_actuation"), facts


def expected_opportunities(steps):
    """Call points of m10ts/1 in an episode of this length: after step k the episode is still open iff k < steps."""
    return sum(1 for k in range(SCHEDULE_EVERY, EPISODE_STEPS, SCHEDULE_EVERY) if k < steps)


def episodes(run):
    return jl(Path(run) / "record/episodes.jsonl")


def go_no_go(classes):
    """classes: list of the §3 classes of S1's episodes. Returns (go, detail)."""
    fails = [c for c in classes if c != "success"]
    na = sum(c == "no_approach" for c in fails)
    ok1, ok2 = len(fails) >= MIN_FAILURES, 2 * na <= len(fails)
    return ok1 and ok2, {"failures": len(fails), "no_approach": na, "at_least_3_failures": ok1, "no_approach_at_most_half": ok2}


def sample(eps):
    """eps: [{"seed", "episode", "steps", "success"}] of S1. Frozen §4 rule: still running after step 100; failures in seed order
    (at most 9), then successes in seed order (at most 3)."""
    run = sorted([e for e in eps if e["steps"] > REPLAY_UNTIL], key=lambda e: e["seed"])
    return [e for e in run if not e["success"]][:MAX_FAIL] + [e for e in run if e["success"]][:MAX_SUCC]


def at_step(hdr, row):
    links, name = switch_links(hdr)
    names = hdr["robot_active_joints"]
    m = row["robot_qpos_measured"]["left"]
    arm = [m[names.index(f"f{s}_joint{i}")] for s in "lr" for i in range(1, 7)]
    fingers = {f["joint"]: f["qpos"] for side in ("left", "right") for f in row["gripper_fingers_measured"][side]}
    a = row["articulations"][name]
    return {"qpos": a["qpos"][0], "root": a["root"][:3], "arm": arm, "fingers": fingers, "pairs": robot_switch_pairs(row, links)}


def compare(hdr, rec, rep):
    """Recorded (S1) vs replayed (S1b) rows at the same step. Returns (faithful, detail)."""
    if rec is None or rep is None:
        return False, {"missing": "recorded" if rec is None else "replayed"}
    a, b = at_step(hdr, rec), at_step(hdr, rep)
    d = {"qpos_rad": abs(a["qpos"] - b["qpos"]), "root_m": math.dist(a["root"], b["root"]), "arm_rad": max(abs(x - y) for x, y in zip(a["arm"], b["arm"])),
         "finger_m": max((abs(a["fingers"][j] - b["fingers"].get(j, math.inf)) for j in a["fingers"]), default=0.0)}
    same = [list(p) for p in a["pairs"]] == [list(p) for p in b["pairs"]]
    ok = all(d[k] <= TOL[k] for k in TOL) and same
    return ok, {**{k: round(v, 6) for k, v in d.items()}, "contact_pairs_same": same, "pairs_recorded": a["pairs"], "pairs_replayed": b["pairs"]}


# ------------------------------------------------------------------ plans
def instructions_ok():
    d = json.loads(INSTR.read_text()) if INSTR.exists() else None
    return d, ([s for s in SEEDS if (d["pairs"].get(f"{TASK}|{s}") or {}).get("instruction")] if d else [])


def plans_s1(seeds):
    return [{"env_seed": s, "policy_seed": 0, "rollout": i + 1, "arm": "A", "ts": {"stage": "S1", "rule": "m10ts/1"}} for i, s in enumerate(seeds)]


def plans_s1b(sel):
    return [{"env_seed": e["seed"], "policy_seed": 0, "rollout": i + 1, "arm": "A", "replay": {"steps": str(RUNS / S1 / "record" / f"ep{e['episode']:02d}_seed{e['seed']}" / "steps.jsonl"),
                                                                                           "until": REPLAY_UNTIL},
             "ts": {"stage": "S1b", "end_at": REPLAY_UNTIL, "source_episode": e["episode"], "source_success": e["success"]}} for i, e in enumerate(sel)]


# ------------------------------------------------------------------ resources and guards
def gpu_used_s():
    return sum(x["wall_s"] for x in jl(LEDGER))


def used_storage_gb():
    tot = sum(p.stat().st_size for p in WORK.rglob("*") if p.is_file()) if WORK.exists() else 0
    for d in [RUNS / S1, RUNS / S1B, *sorted(RUNS.glob("rcv1_instructions_ts_s1*"))]:
        if d.exists():
            tot += sum(p.stat().st_size for p in d.rglob("*") if p.is_file() and not p.is_symlink())
    return tot / 1e9


def guard(stage, used_s, footprint_gb, free_gb, storage_gb, busy, projected_gb, need_s):
    """Before a run (pure; inputs measured by the caller). None = may start."""
    cap = {"instructions": GPU_S1_S, "S1": GPU_S1_S, "S1b": GPU_TOTAL_S}[stage]
    if used_s + need_s > cap:
        return f"GPU limit: {used_s:.0f} s used + {need_s:.0f} s needed > {cap:.0f} s"
    if footprint_gb + PEAK_GB > CEILING_GB or free_gb - PEAK_GB < MARGIN_GB:
        return f"disk guard: footprint {footprint_gb:.3f} GB (+{PEAK_GB}) vs {CEILING_GB}, free {free_gb:.1f} GB vs {MARGIN_GB}"
    if storage_gb + projected_gb > STORAGE_CAP_GB:
        return f"storage limit: {storage_gb:.3f} GB used + {projected_gb:.3f} GB projected > {STORAGE_CAP_GB} GB"
    return busy or None


def per_step_gb():
    eps = episodes(RUNS / S1)
    st = sum(e["steps"] for e in eps)
    if not st:
        return PER_STEP_GB
    return sum(p.stat().st_size for p in (RUNS / S1).rglob("*") if p.is_file()) / 1e9 / st


# ------------------------------------------------------------------ manifest, authorization, run
MODULES = ["m10_ts_s1.py", "m10_ts_client.py", "scale001_eval_recorder_m10ho.py", "scale001_eval_recorder_m4rc_e2e.py", "scale001_eval_recorder_m4rc.py",
           "scale001_eval_recorder_m4.py", "scale001_m4rc_provenance.py", "m10_ho_calling.py", "m10_ho_cont.py", "scale001_m4rc_v1_driver.py", "scale001_m4r1_driver.py",
           "scale001_m4_simguard.py", "scale001_m3_runtime.py", "scale001_m3_cap_child.py", "scale001_serve_m3.py", "scale001_m3_sidecar.py",
           "scale001_priv_recorder_b2b.py", "scale001_m1b2_labels.py", "scale001_m1b_instructions.py", "src/robot_agent/code_sandbox.py",
           "docs/scale001/m10/turn_switch/s0_analysis.py"]


def manifest():
    files = [PROTOCOL, RULE, FREEZE, LAUNCHER, ABSTAIN]
    return {"stage": "m10_ts_s1", "attempt": ATTEMPT, "instruction_tag": INSTR_TAG, "run_record": str(RUN_RECORD.relative_to(EXT)),
            "prior_record_sha256": sha(PRIOR_RECORD) if PRIOR_RECORD.exists() else "missing", "task": TASK, "caps": caps(), "seeds": SEEDS, "reserved_never_used": list(RESERVED), "labels": {"S1": S1, "S1b": S1B},
            "rule": {"name": "m10ts/1", "every": SCHEDULE_EVERY, "logged_only": True, "rule_sha256": json.loads(FREEZE.read_text())["sha256"]},
            "go_no_go": {"min_failures": MIN_FAILURES, "no_approach_at_most_half": True, "move_rad": MOVE_RAD},
            "s1b": {"replay_until": REPLAY_UNTIL, "max_failures": MAX_FAIL, "max_successes": MAX_SUCC, "tolerances": TOL},
            "modules_sha256": {m: sha(ROOT / m) for m in MODULES},
            "files_sha256": {str(Path(p).relative_to(ROOT)): sha(p) if Path(p).exists() else "missing" for p in files},
            "policy": {"checkpoint": str(EXT / "checkpoints/pi05_robotwin_m0a2")}}


def refusal():
    a = json.loads(AUTH.read_text()) if AUTH.exists() else {}
    if a.get("authorized") is not True or "user" not in str(a.get("authorized_by", "")):
        return "no S1 authorization from the user"
    if a.get("manifest") != manifest():
        return "the authorization is for different files or limits"
    if RUN_RECORD.exists() or (RUNS / f"rcv1_instructions_{INSTR_TAG}").exists() or any((RUNS / lab).exists() for lab in (S1, S1B)) or INSTR.exists():
        return "S1 has already run; it runs once"
    return None


OLD_NVL, NEW_NVL = f"{EXT}/nvlibs:/nvlibs:ro", f"{EXT}/nvlibs-595.112.07:/nvlibs:ro"


def loaded_driver():
    import re
    return re.search(r"Kernel Module[^\n]*?\s(\d+\.\d+(?:\.\d+)?)\s", open("/proc/driver/nvidia/version").read()).group(1)


def libs_match(lib_dir, version):
    """The mounted user-space CUDA/NVML libraries are those of the loaded kernel driver."""
    d = Path(lib_dir)
    return all((d / f"{lib}.so.{version}").exists() for lib in ("libcuda", "libnvidia-ml", "libnvidia-ptxjitcompiler"))


def configure(worst_s):
    """The existing driver with turn_switch's configuration, instructions and launcher, and this experiment's ledger."""
    import m10_ho_cont as HC
    import scale001_m4rc_v1_driver as V
    V.TASK, V.CFG = TASK, {**HC.CFG, "task": TASK, "relation": "switched"}
    V.INSTR, V.LAUNCHER, V.V3 = str(INSTR), str(LAUNCHER), str(ABSTAIN)
    V.LEDGER = V.DRV.LEDGER = str(LEDGER)
    V.CAP_S = V.DRV.CAP_S = GPU_TOTAL_S
    V.EP_WORST_S = worst_s
    if OLD_NVL in V.DRV.GPU_DOCKER:                                # GPU libraries matching driver 595.112.07, as m10_e2e_stage4.py
        V.DRV.GPU_DOCKER[V.DRV.GPU_DOCKER.index(OLD_NVL)] = NEW_NVL
    return V


def _measure():
    import scale001_m4_simguard as SG
    import scale001_m4r1_driver as DRV
    return gpu_used_s(), DRV.footprint_gb(), shutil.disk_usage(DRV.OUT).free / 1e9, used_storage_gb(), SG.busy()


def s1_summary():
    """Per S1 episode: seed, episode, steps, success, class and trusted facts."""
    out = []
    for e in episodes(RUNS / S1):
        hdr, rows = priv(RUNS / S1, e["seed"], e["episode"])
        cls, facts = classify(hdr, rows, bool(e["success_signal_seen"])) if hdr else ("success" if e["success_signal_seen"] else "undetermined", {})
        out.append({"seed": e["seed"], "episode": e["episode"], "steps": e["steps"], "success": bool(e["success_signal_seen"]), "closed_by": e["closed_by"], "class": cls, **facts})
    return out


def run():
    why = refusal()
    if why:
        sys.exit(f"{why}; nothing was run")
    WORK.mkdir(parents=True, exist_ok=True)
    log = {"end": "complete", "steps": []}
    try:
        # 1. instructions (one generator container run; counted in S1's GPU)
        V = configure(EP_WORST_S)
        used, fp, free, st, busy = _measure()
        why = guard("instructions", used, fp, free, st, busy, 0.0, INSTR_WORST_S)
        if why:
            log["end"] = f"stopped before instructions: {why}"
            return log
        d, wall = V._generate(SEEDS, INSTR_TAG)
        INSTR.write_text(json.dumps(d, indent=1) + "\n")
        _, seeds = instructions_ok()
        log["steps"].append({"step": "instructions", "wall_s": wall, "instructions_sha256": sha(INSTR), "seeds_with_instruction": seeds,
                             "seeds_without": [s for s in SEEDS if s not in seeds]})
        if not seeds:
            log["end"] = "no instruction generated"
            return log
        # 2. S1
        plan = plans_s1(seeds)
        (WORK / "plans_s1.json").write_text(json.dumps(plan, indent=1) + "\n")
        used, fp, free, st, busy = _measure()
        why = guard("S1", used, fp, free, st, busy, PER_STEP_GB * EPISODE_STEPS * len(plan), START_S + EP_WORST_S)
        if why:
            log["end"] = f"stopped before S1: {why}"
            return log
        timeout = min(GPU_S1_S - used, WALL_S1_S - used)            # ledger walls of both attempts' generator runs count against both
        V.CAP_S = V.DRV.CAP_S = used + timeout                      # the driver's deadline: no episode starts past S1's own limit
        wall, rc, cl = V.run_process(S1, plan, timeout, "m10_ts_s1")
        log["steps"].append({"step": "S1", "label": S1, "wall_s": wall, "rc": rc, "cleanup": cl, "gpu_used_s": gpu_used_s(), "storage_gb": round(used_storage_gb(), 4),
                             "episodes": len(episodes(RUNS / S1))})
        if rc != 0:
            log["end"] = f"stopped after S1: rc {rc}; S1b not run"
            return log
        # 3. go / no-go (frozen) and S1b
        summ = s1_summary()
        go, det = go_no_go([e["class"] for e in summ])
        sel = sample(summ)
        log["go_no_go"] = {"go": go, **det, "sample": [(e["seed"], e["episode"], e["success"]) for e in sel]}
        if not go or not sel:
            log["end"] = "S1 complete; S1b not run: " + ("frozen go/no-go failed" if not go else "no episode ran past step 100")
            return log
        V = configure(S1B_EP_WORST_S)
        p1b = plans_s1b(sel)
        (WORK / "plans_s1b.json").write_text(json.dumps(p1b, indent=1) + "\n")
        used, fp, free, st, busy = _measure()
        need = START_S + S1B_EP_WORST_S * len(p1b)
        why = guard("S1b", used, fp, free, st, busy, per_step_gb() * REPLAY_UNTIL * len(p1b), min(need, GPU_S1B_S))
        if why:
            log["end"] = f"S1 complete; stopped before S1b: {why}"
            return log
        timeout = min(GPU_S1B_S, GPU_TOTAL_S - used)
        V.CAP_S = V.DRV.CAP_S = used + timeout
        wall, rc, cl = V.run_process(S1B, p1b, timeout, "m10_ts_s1b")
        log["steps"].append({"step": "S1b", "label": S1B, "wall_s": wall, "rc": rc, "cleanup": cl, "gpu_used_s": gpu_used_s(), "storage_gb": round(used_storage_gb(), 4),
                             "episodes": len(episodes(RUNS / S1B))})
    except SystemExit as e:                                         # the driver stops with sys.exit (e.g. a failed generator)
        log["end"] = f"stopped by the driver: {str(e)[-1500:]}"
    finally:
        log["gpu_used_s"], log["storage_gb"] = gpu_used_s(), round(used_storage_gb(), 4)
        RUN_RECORD.write_text(json.dumps(log, indent=1) + "\n")
    return log


# ------------------------------------------------------------------ after the launches (CPU)
def fidelity():
    if not (RUNS / S1B).exists():
        return None
    plans = json.loads((WORK / "plans_s1b.json").read_text())
    out = []
    for e in episodes(RUNS / S1B):
        p = plans[e["episode"]] if e["episode"] < len(plans) and plans[e["episode"]]["env_seed"] == e["seed"] else None   # episode k runs plan k
        src = p["ts"]["source_episode"] if p else None
        hdr, rec = priv(RUNS / S1, e["seed"], src) if src is not None else (None, {})
        _, rep = priv(RUNS / S1B, e["seed"], e["episode"])
        ok, det = compare(hdr, rec.get(REPLAY_UNTIL), rep.get(REPLAY_UNTIL)) if hdr else (False, {"missing": "header"})
        _, det50 = compare(hdr, rec.get(50), rep.get(50)) if hdr else (False, {})
        out.append({"seed": e["seed"], "source_episode": src, "source_success": p["ts"]["source_success"] if p else None, "replay_steps": e["steps"],
                    "closed_by": e["closed_by"], "faithful_at_100": ok, "at_100": det, "at_50_description_only": det50})
    planned = {(p["env_seed"], p["ts"]["source_episode"]) for p in plans}
    done = {(x["seed"], x["source_episode"]) for x in out}
    return {"episodes": out, "faithful": sum(x["faithful_at_100"] for x in out), "replayed": len(out), "planned": len(planned),
            "not_reconstructed": sorted(planned - done)}


def finish():
    sys.path.insert(0, str(DOCS))
    import s0_analysis as A
    import scale001_m3_kin as KIN
    kin = KIN.Kinematics(str(A.URDF), [0, 0, 0, 1, 0, 0, 0])
    summ = s1_summary()
    sched = [x for x in jl(RUNS / S1 / "record/ts_schedule.jsonl") if x["kind"] == "scheduled_opportunity"]
    feats = []
    for e in episodes(RUNS / S1):
        f = A.episode(RUNS / S1, e, kin, 1)
        f["pool"] = "S1"
        feats.append(f)
    A.POOLS["S1"] = [S1]
    track = A.tracking(RUNS, DOCS / "s1_tracking.json", pools=("S1",))
    go, det = go_no_go([e["class"] for e in summ])
    rows = []
    for e in summ:
        ops = [x for x in sched if x["episode"] == e["episode"]]
        rows.append({**e, "opportunities": len(ops), "within_call_limit": sum(o["within_call_limit"] for o in ops),
                     "first_opportunity": ops[0]["step"] if ops else None, "remaining_at_first": ops[0]["remaining_steps"] if ops else None,
                     "executable_at_first": ops[0]["executable_steps"] if ops else None,
                     "first_opportunity_minus_first_contact": (ops[0]["step"] - e["first_contact_step"]) if ops and e.get("first_contact_step") is not None else None})
    fails, succ = [r for r in rows if not r["success"]], [r for r in rows if r["success"]]
    crit = {"failures": len(fails), "failures_with_opportunity": sum(r["opportunities"] > 0 for r in fails), "successes": len(succ),
            "successes_with_opportunity": sum(r["opportunities"] > 0 for r in succ), "undetermined": sum(r["class"] == "undetermined" for r in rows),
            "schedule_consistent_with_lengths": all(r["opportunities"] == expected_opportunities(r["steps"]) for r in rows)}
    run = json.loads(RUN_RECORD.read_text()) if RUN_RECORD.exists() else None
    res = {"run": run, "attempt_1": json.loads(PRIOR_RECORD.read_text()) if PRIOR_RECORD.exists() else None, "status": "S1 prospective: rule m10ts/1 frozen before these seeds were run; schedule logged only",
           "episodes": rows, "classes": {c: sum(r["class"] == c for r in rows) for c in ("success", "contact_no_actuation", "partial_actuation", "no_approach", "undetermined")},
           "criteria": crit, "go_no_go": {"go": go, **det}, "observable": [{k: f[k] for k in ("seed", "episode", "success", "steps", "arm", "obs")} for f in feats],
           "tracking": [{k: t[k] for k in ("seed", "episode", "success", "steps", "err_no_contact_p99_rad", "err_contact_median_rad", "first_step_err_gt")} for t in track],
           "s1b": fidelity()}
    (DOCS / "s1_result.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    return res


# ------------------------------------------------------------------ pre-launch validation (CPU)
def check():
    import scale001_m4_simguard as SG
    import scale001_m4r1_driver as DRV
    bad = []
    if sha(RULE) != json.loads(FREEZE.read_text())["sha256"]:
        bad.append("calling rule changed after its freeze")
    if any(RESERVED[0] <= s <= RESERVED[1] for s in SEEDS):
        bad.append("a reserved seed is planned")
    if not LAUNCHER.exists() or "m10_ts_client.py" not in LAUNCHER.read_text():
        bad.append("launcher missing or not using the ts client")
    for lab in (S1, S1B):
        if (RUNS / lab).exists():
            bad.append(f"{lab} exists")
    if INSTR.exists():
        bad.append("instructions already generated")
    V = configure(EP_WORST_S)
    drv = loaded_driver()
    gen = [x.split(":")[0] for x in V.DRV.GPU_DOCKER if x.endswith(":/nvlibs:ro")]
    sim = [x.split("NVL=")[1].split()[0].replace("$S", str(EXT)) for x in LAUNCHER.read_text().splitlines() if "NVL=" in x]
    libs = {"loaded_driver": drv, "generator_mount": gen, "simulator_mount": sim,
            "generator_match": len(gen) == 1 and libs_match(gen[0], drv), "simulator_match": len(sim) == 1 and libs_match(sim[0], drv)}
    if not (libs["generator_match"] and libs["simulator_match"]):
        bad.append("mounted GPU libraries do not match the loaded driver")
    if not PRIOR_RECORD.exists():
        bad.append("attempt 1 record missing")
    if RUN_RECORD.exists() or (RUNS / f"rcv1_instructions_{INSTR_TAG}").exists():
        bad.append("attempt 2 has already run")
    if [opportunity(s)["step"] for s in range(1, EPISODE_STEPS + 1) if opportunity(s)] != list(range(100, 1200, 100)):
        bad.append("schedule differs from m10ts/1")
    fp, free = DRV.footprint_gb(), shutil.disk_usage(DRV.OUT).free / 1e9
    res = {"libraries": libs, "resources": {"footprint_gb": round(fp, 3), "headroom_to_44_5_gb": round(44.5 - fp, 3), "free_gb": round(free, 1), "simulator_busy": SG.busy(),
                         "gpu_used_s": gpu_used_s(), "remaining_s1_incl_generator_h": round((GPU_S1_S - gpu_used_s()) / 3600, 4),
                         "remaining_total_h": round((GPU_TOTAL_S - gpu_used_s()) / 3600, 4), "remaining_s1b_h": GPU_S1B_S / 3600,
                         "storage_used_gb": round(used_storage_gb(), 4), "projected_s1_gb": round(PER_STEP_GB * EPISODE_STEPS * len(SEEDS), 3),
                         "worst_s1_s": START_S + EP_WORST_S * len(SEEDS)},
           "guard_instructions": guard("instructions", gpu_used_s(), fp, free, used_storage_gb(), SG.busy(), 0.0, INSTR_WORST_S),
           "guard_s1": guard("S1", gpu_used_s() + INSTR_WORST_S, fp, free, used_storage_gb(), SG.busy(), PER_STEP_GB * EPISODE_STEPS * len(SEEDS), START_S + EP_WORST_S),
           "bad": bad}
    res["ok"] = not bad and res["guard_instructions"] is None and res["guard_s1"] is None
    return res


if __name__ == "__main__":
    cmd = (sys.argv[1:] or [""])[0]
    f = {"check": check, "manifest": manifest, "run": run, "finish": finish}.get(cmd)
    print(json.dumps(f(), indent=1, default=str) if f else __doc__, file=sys.stderr if cmd == "run" else sys.stdout)
