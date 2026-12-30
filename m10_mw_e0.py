#!/usr/bin/env python3
"""SCALE001-M10 external skill reuse, stage E0: pi0.5 baseline feasibility of RoboTwin open_microwave. TRUSTED SIDE. $0, no model
request. Protocol (frozen before any launch): docs/scale001/m10/external_skills/e0/E0_PROTOCOL.md.

  ../external/scale001/policy-venv/bin/python -B m10_mw_e0.py check      CPU: pre-launch validation (no simulator)
  ../external/scale001/policy-venv/bin/python -B m10_mw_e0.py manifest   what the written authorization must repeat
  ../external/scale001/policy-venv/bin/python -B m10_mw_e0.py run        one generator run, one baseline launch, at most one
                                                                         conditional engineering retry; once, under the authorization
  ../external/scale001/policy-venv/bin/python -B m10_mw_e0.py finish     CPU: e0_result.json (labels, diagnostics, G1-G3, G5)

This file is a TASK ADAPTER and a DOOR-STATE LABEL, nothing else. Reused unchanged:
  - the frozen driver (scale001_m4rc_v1_driver: generator, disk guard) and lifecycle guard (scale001_m4_simguard);
  - the frozen launcher docs/scale001/m10/turn_switch/s3/run_ts3r3.sh and its client chain (plans here carry no "calling" and no
    "ts" entry, so the clients add nothing: arm A of the frozen recorder, pi0.5 alone, nothing intervenes);
  - the S3 launch adapter (m10_ts3_launch: atomic claims, monotonic GPU charge, teardown reserve, cleanup);
  - the shared outcome validator (m10_ts3_outcome: episode status, launch classification, one evidence snapshot);
  - the S3 run-record step validation (m10_ts3.step_problem) and the S1 library check (m10_ts_s1.libs_match / loaded_driver).
The privileged door state never leaves the trusted side: nothing here writes an agent file, and the task's scripted expert is
neither read nor used."""
import contextlib
import hashlib
import json
import math
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import m10_ts_s1 as TS  # noqa: E402

STAGE, TASK, EPISODE_STEPS = "m10_mw_e0", "open_microwave", TS.EPISODE_STEPS
SEEDS = list(range(15000, 15020))
RESERVED = (15100, 15139)                                  # held-out block: never run, never inspected, never in an agent file
LABEL, RETRY_LABEL, INSTR_TAG = "mw_e0", "mw_e0_x", "mw_e0"
DOCS = ROOT / "docs/scale001/m10/external_skills/e0"
PROTOCOL, VARIANTS, AUTH = DOCS / "E0_PROTOCOL.md", DOCS / "microwave_variants.json", DOCS / "e0_authorization.json"
INSTR, RESULT = DOCS / "instructions_mw_e0.json", DOCS / "e0_result.json"
EXT, RUNS = TS.EXT, TS.RUNS
WORK = EXT / "out/m10mw"
LEDGER, RUN_RECORD, CLAIM = WORK / "gpu_ledger_e0.jsonl", WORK / "run_e0.json", WORK / "e0.claim"
LAUNCHER = TS.DOCS / "s3/run_ts3r3.sh"                     # frozen (S3 attempt 3): the evaluator's exit status and docker removal are recorded
LAUNCHER_SHA256 = "a951ac48713fd72347117cc034f1877cd34b99c374ab336c15ddeae2ebb34038"
ABSTAIN = TS.ABSTAIN                                       # the driver's program slot; never called (the plans have no calling rule)

# ------------------------------------------------------------------ limits (E0_PROTOCOL.md §3)
GPU_CAP_S, WALL_CAP_S, STORAGE_CAP_GB = 1.6 * 3600, 2.0 * 3600, 0.25
EP_WORST_S, START_S, INSTR_WORST_S = TS.EP_WORST_S, TS.START_S, TS.INSTR_WORST_S
EP_RETRY_S = 150                                           # a retry must fit the whole plan at this rate (S1 measured 104 s per episode on average)
PEAK_GB, CEILING_GB, MARGIN_GB, PER_STEP_GB = TS.PEAK_GB, TS.CEILING_GB, TS.MARGIN_GB, TS.PER_STEP_GB
OLD_NVL, NEW_NVL = TS.OLD_NVL, TS.NEW_NVL

# ------------------------------------------------------------------ door label and gates (E0_PROTOCOL.md §4, §5)
DOOR_JOINT, SUCCESS_FRACTION = "joint_0", 0.6             # official check: qpos[0] >= 0.6 * upper limit (envs/open_microwave.py)
DOOR_UPPER_RAD, LIMIT_TOL_RAD = math.pi / 2, 1e-3          # both object variants: revolute, 0 .. pi/2
BOUNDARY_RAD = 1e-6                                        # the recorder rounds to 6 decimals: closer than this is undecidable
MOVE_RAD = TS.MOVE_RAD                                     # 0.01 rad: the door moved
G1_MIN, G3_MIN_FAILURES, G3_MIN_SUCCESSES = 18, 4, 2
CAMERAS = ("head_camera", "left_camera", "right_camera")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _num(v):
    return type(v) in (int, float) and math.isfinite(v)


@contextlib.contextmanager
def task_records():
    """The shared outcome validator names privileged files through m10_ts_s1.priv_file, which reads m10_ts_s1.TASK. Inside this
    block (this process only; no file is edited) that name is open_microwave; it is restored on exit."""
    old, TS.TASK = TS.TASK, TASK
    try:
        yield
    finally:
        TS.TASK = old


# ------------------------------------------------------------------ the trusted door-state label
def door(hdr):
    """The door joint of a privileged header, selected BY NAME: ({articulation, index, lower, upper, threshold, links,
    official_index_is_door}, None), or (None, why). Fails closed: no joint, two candidates, a repeated name, a missing, unbounded
    or unexpected limit all give a reason and no label. Other joints (the knobs of one variant) may be unbounded."""
    arts = hdr.get("articulations") if isinstance(hdr, dict) else None
    if not isinstance(arts, list) or not all(isinstance(a, dict) and isinstance(a.get("joints"), list) for a in arts):
        return None, "the header has no well-formed articulation list"
    cand = [a for a in arts if DOOR_JOINT in a["joints"]]
    if not cand:
        return None, f"no articulation has a joint named {DOOR_JOINT}"
    if len(cand) > 1:
        return None, f"{len(cand)} articulations have a joint named {DOOR_JOINT} (ambiguous)"
    a = cand[0]
    if a["joints"].count(DOOR_JOINT) != 1:
        return None, f"the joint name {DOOR_JOINT} is repeated (ambiguous)"
    i, lim = a["joints"].index(DOOR_JOINT), a.get("limits")
    if type(a.get("name")) is not str or not a["name"] or not isinstance(lim, list) or len(lim) != len(a["joints"]):
        return None, "the articulation has no name or its limits do not match its joints"
    lo_hi = lim[i]
    if not (isinstance(lo_hi, list) and len(lo_hi) == 2 and all(_num(x) for x in lo_hi)):
        return None, "the door joint has no finite lower and upper limit"
    lo, hi = lo_hi
    if abs(lo) > LIMIT_TOL_RAD or abs(hi - DOOR_UPPER_RAD) > LIMIT_TOL_RAD:
        return None, f"door limits [{lo}, {hi}] are not the expected [0, {DOOR_UPPER_RAD:.6f}] rad"
    return {"articulation": a["name"], "index": i, "lower": lo, "upper": hi, "threshold": SUCCESS_FRACTION * hi,
            "links": sorted(x for x in a.get("links") or [] if type(x) is str), "dof": len(a["joints"]), "official_index_is_door": i == 0}, None


def door_angle(row, d):
    """The door angle of one privileged row, or None when the row does not hold it as a finite number."""
    try:
        q = row["articulations"][d["articulation"]]["qpos"]
        return q[d["index"]] if isinstance(q, list) and _num(q[d["index"]]) else None
    except (KeyError, IndexError, TypeError):
        return None


def open_state(q, threshold):
    """True (open by the official rule), False, or None when q is closer to the threshold than the recorder's rounding."""
    if q is None or abs(q - threshold) < BOUNDARY_RAD:
        return None
    return q > threshold


def contact_pairs(row, links):
    """Robot-microwave contact pairs of a row: exactly one side among the microwave's links, neither side the table (as S1)."""
    out = set()
    for c in row.get("contacts") or []:
        if isinstance(c, list) and len(c) >= 2 and ((c[0] in links) != (c[1] in links)) and "table" not in (c[0], c[1]):
            out.add((c[0], c[1]) if c[1] in links else (c[1], c[0]))
    return sorted(out)


def label(hdr, rows, official_success):
    """One official episode against its privileged record. rows: the server rows 0..M in order. Returns the trusted facts, the
    agreement of the re-derived label with the official outcome (G2), and the diagnostic failure class (never a gate)."""
    d, why = door(hdr)
    if d is None:
        return {"label_ok": False, "why": why}
    q = [door_angle(r, d) for r in rows]
    if not rows or any(x is None for x in q):
        return {"label_ok": False, "why": "a row has no finite door angle", "door": d}
    st = [open_state(x, d["threshold"]) for x in q]
    first = next((k for k, s in enumerate(st) if s is True), None)
    boundary = [k for k, s in enumerate(st) if s is None]
    ever = first is not None
    # the evaluator ends the episode at the first step the official rule holds: a success is open first and only at the last row
    agrees = (ever and first == len(rows) - 1) if official_success else not ever
    if boundary and not agrees:                               # an undecidable row can never prove a disagreement
        agrees = None
    links = set(d["links"])
    con = [bool(contact_pairs(r, links)) for r in rows]
    moved = max(q) - q[0]
    cls = "success" if official_success else ("no_contact" if not any(con) else ("contact_without_door_movement" if moved < MOVE_RAD else "partial_opening"))
    return {"label_ok": True, "door": d, "agrees_with_official": agrees, "boundary_rows": boundary[:5], "first_open_row": first,
            "angle_reset": round(q[0], 6), "angle_max": round(max(q), 6), "angle_end": round(q[-1], 6), "fraction_of_threshold": round(max(q) / d["threshold"], 4),
            "contact_rows": sum(con), "first_contact_row": next((k for k, c in enumerate(con) if c), None),
            "first_move_row": next((k for k, x in enumerate(q) if x - q[0] >= MOVE_RAD), None), "class": cls}


def variant(d):
    """Which of the two known object variants a selected door belongs to, by its joint count (microwave_variants.json), or None."""
    known = json.loads(VARIANTS.read_text())["variants"]
    hit = [k for k, v in known.items() if v["active_joints"] == d["dof"]]
    return hit[0] if len(hit) == 1 else None


# ------------------------------------------------------------------ plans, instructions, resources
def plans(seeds):
    return [{"env_seed": s, "policy_seed": 0, "rollout": i + 1, "arm": "A"} for i, s in enumerate(seeds)]


def instructions():
    """{seed: instruction or None} from the generated file (absent before the generator ran)."""
    d = json.loads(INSTR.read_text())["pairs"] if INSTR.exists() else {}
    out = {s: (d.get(f"{TASK}|{s}") or {}).get("instruction") for s in SEEDS}
    return {s: (v if type(v) is str and v.strip() else None) for s, v in out.items()}


def gpu_used_s():
    return sum(x["wall_s"] for x in TS.jl(LEDGER))


def used_storage_gb():
    ds = [WORK, RUNS / LABEL, RUNS / RETRY_LABEL, RUNS / f"rcv1_instructions_{INSTR_TAG}"]
    return sum(p.stat().st_size for d in ds if d.exists() for p in d.rglob("*") if p.is_file() and not p.is_symlink()) / 1e9


def caps():
    return {"instruction_generator_runs": 1, "baseline_launches": 1, "engineering_retries_max": 1, "episodes_max": len(SEEDS), "episode_steps": EPISODE_STEPS,
            "gpu_h_aggregate": GPU_CAP_S / 3600, "wall_h_aggregate": WALL_CAP_S / 3600, "extra_storage_gb": STORAGE_CAP_GB, "api_usd": 0, "model_requests": 0,
            "official_outcome_reruns": 0, "generator_retries": 0, "retry_needs_s": START_S + EP_RETRY_S * len(SEEDS), "simulation_only": True, "training": False, "downloads": 0}


def guard(used_s, need_s, wall_s, footprint_gb, free_gb, storage_gb, need_gb, busy, libs_ok):
    """Before the generator run and before each launch (pure; inputs measured by the caller). None = may start. need_s includes
    the adapter's teardown reserve; the aggregate caps cover the generator, the launch and the retry together."""
    if used_s + need_s > GPU_CAP_S:
        return f"GPU limit: {used_s:.0f} s used + {need_s:.0f} s needed > {GPU_CAP_S:.0f} s"
    if wall_s + need_s > WALL_CAP_S:
        return f"wall limit: {wall_s:.0f} s elapsed + {need_s:.0f} s needed > {WALL_CAP_S:.0f} s"
    if footprint_gb + PEAK_GB > CEILING_GB or free_gb - PEAK_GB < MARGIN_GB:
        return f"disk guard: footprint {footprint_gb:.3f} GB (+{PEAK_GB}) vs {CEILING_GB}, free {free_gb:.1f} GB vs {MARGIN_GB}"
    if storage_gb + need_gb > STORAGE_CAP_GB:
        return f"storage limit: {storage_gb:.3f} GB used + {need_gb:.3f} GB projected > {STORAGE_CAP_GB} GB"
    if not libs_ok:
        return "GPU libraries do not match the loaded driver"
    return busy or None


def configure():
    """The frozen driver with this task's configuration. Every attribute is set here, each time, so no other module's configure()
    (m10_ts_s1, m10_ts3) can leave its instructions, launcher, ledger or cap in effect (the S3 attempt-1 fault)."""
    import m10_ho_cont as HC
    import scale001_m4rc_v1_driver as V
    V.TASK, V.CFG = TASK, {**HC.CFG, "task": TASK, "relation": "unused_arm_A_only"}
    V.INSTR, V.LAUNCHER, V.V3 = str(INSTR), str(LAUNCHER), str(ABSTAIN)
    V.LEDGER = V.DRV.LEDGER = str(LEDGER)
    V.CAP_S = V.DRV.CAP_S = GPU_CAP_S
    V.EP_WORST_S = EP_WORST_S
    if OLD_NVL in V.DRV.GPU_DOCKER:                                # GPU libraries matching driver 595.112.07, as m10_ts_s1.configure
        V.DRV.GPU_DOCKER[V.DRV.GPU_DOCKER.index(OLD_NVL)] = NEW_NVL
    return V


def effective(V):
    """The configuration the driver would launch with right now (checked before every start and by the CPU tests)."""
    return {"task": V.TASK, "cfg_task": V.CFG.get("task"), "episode_steps": V.CFG.get("episode_steps"), "instructions": str(V.INSTR), "launcher": str(V.LAUNCHER),
            "program": str(V.V3), "ledger": str(V.LEDGER), "driver_ledger": str(V.DRV.LEDGER), "cap_s": V.CAP_S, "driver_cap_s": V.DRV.CAP_S,
            "gpu_libraries": [x for x in V.DRV.GPU_DOCKER if str(x).endswith(":/nvlibs:ro")]}


def expected():
    return {"task": TASK, "cfg_task": TASK, "episode_steps": EPISODE_STEPS, "instructions": str(INSTR), "launcher": str(LAUNCHER), "program": str(ABSTAIN),
            "ledger": str(LEDGER), "driver_ledger": str(LEDGER), "cap_s": GPU_CAP_S, "driver_cap_s": GPU_CAP_S, "gpu_libraries": [NEW_NVL]}


def libraries():
    """The generator's and the launcher's GPU library folders against the loaded kernel driver (no driver reconfiguration)."""
    V = configure()
    drv = TS.loaded_driver()
    gen = [x.split(":")[0] for x in V.DRV.GPU_DOCKER if x.endswith(":/nvlibs:ro")]
    sim = [x.split("NVL=")[1].split()[0].replace("$S", str(EXT)) for x in LAUNCHER.read_text().splitlines() if "NVL=" in x]
    return {"loaded_driver": drv, "generator_mount": gen, "simulator_mount": sim, "generator_match": len(gen) == 1 and TS.libs_match(gen[0], drv),
            "simulator_match": len(sim) == 1 and TS.libs_match(sim[0], drv)}


def _measure():
    import scale001_m4_simguard as SG
    import scale001_m4r1_driver as DRV
    lib = libraries()
    return {"used_s": gpu_used_s(), "footprint_gb": DRV.footprint_gb(), "free_gb": shutil.disk_usage(DRV.OUT).free / 1e9, "storage_gb": used_storage_gb(),
            "busy": SG.busy(), "libs_ok": lib["generator_match"] and lib["simulator_match"]}


# ------------------------------------------------------------------ manifest, authorization, run once
MODULES = ["m10_mw_e0.py", "m10_ts3_launch.py", "m10_ts3_outcome.py", "m10_ts3.py", "m10_ts3_client.py", "m10_ts2_client.py", "m10_ts_client.py", "m10_ts_s1.py",
           "scale001_eval_recorder_m10ho.py", "scale001_eval_recorder_m4rc_e2e.py", "scale001_eval_recorder_m4rc.py", "scale001_eval_recorder_m4.py",
           "scale001_m4rc_provenance.py", "m10_ho_calling.py", "m10_ho_cont.py", "scale001_m4rc_v1_driver.py", "scale001_m4r1_driver.py", "scale001_m4_simguard.py",
           "scale001_m3_runtime.py", "scale001_m3_cap_child.py", "scale001_serve_m3.py", "scale001_m3_sidecar.py", "scale001_priv_recorder_b2b.py",
           "scale001_m1b_instructions.py", "src/robot_agent/code_sandbox.py"]


def manifest():
    files = [PROTOCOL, VARIANTS, LAUNCHER, ABSTAIN]
    return json.loads(json.dumps({
        "stage": STAGE, "task": TASK, "seeds": SEEDS, "reserved_never_used": list(RESERVED), "labels": {"baseline": LABEL, "engineering_retry": RETRY_LABEL},
        "instruction_tag": INSTR_TAG, "plans": plans(SEEDS), "arm": "A: pi0.5 alone, no calling rule, no program call", "caps": caps(),
        "door_label": {"joint": DOOR_JOINT, "selected_by": "name", "success_fraction": SUCCESS_FRACTION, "upper_rad": DOOR_UPPER_RAD, "limit_tolerance_rad": LIMIT_TOL_RAD,
                       "boundary_rad": BOUNDARY_RAD, "move_rad": MOVE_RAD},
        "gates": {"G1_min_instructions_and_official_outcomes": G1_MIN, "G2": "re-derived door label equals the official outcome in every official episode",
                  "G3_min_failures": G3_MIN_FAILURES, "G3_min_successes": G3_MIN_SUCCESSES, "G4": "diagnostic only (failure classes); never a gate",
                  "G5": "agent-visible records complete in every official episode"},
        "retry": "at most one; only the baseline launch; only when the shared classifier returns 'engineering' with zero official outcomes; the generator is never retried",
        "run_record": str(RUN_RECORD.relative_to(EXT)), "claim": str(CLAIM.relative_to(EXT)), "ledger": str(LEDGER.relative_to(EXT)),
        "policy": {"checkpoint": str(EXT / "checkpoints/pi05_robotwin_m0a2"), "policy_seed": 0},
        "modules_sha256": {m: sha(ROOT / m) for m in MODULES},
        "files_sha256": {str(Path(p).relative_to(ROOT)): sha(p) if Path(p).exists() else "missing" for p in files}}))


def traces():
    """Everything that shows E0 ran (any one is enough to refuse a second execution)."""
    t = {"claim": CLAIM, "run record": RUN_RECORD, "instruction file": INSTR, "generator folder": RUNS / f"rcv1_instructions_{INSTR_TAG}",
         "baseline folder": RUNS / LABEL, "retry folder": RUNS / RETRY_LABEL}
    return [k for k, p in t.items() if p.exists()]


def refusal():
    a = json.loads(AUTH.read_text()) if AUTH.exists() else {}
    if a.get("authorized") is not True or "user" not in str(a.get("authorized_by", "")):
        return "no E0 authorization from the user"
    if a.get("manifest") != manifest():
        return "the authorization is for different files or limits"
    if traces():
        return "E0 has already run; it runs once"
    if sha(LAUNCHER) != LAUNCHER_SHA256:
        return "the frozen launcher differs from its hash"
    return None


def _save(log):
    """The run record, rewritten atomically after every decision (a crash leaves the last decision on disk)."""
    tmp = RUN_RECORD.with_suffix(".tmp")
    tmp.write_text(json.dumps({**log, "gpu_used_s": round(gpu_used_s(), 1), "storage_gb": round(used_storage_gb(), 4)}, indent=1, default=str) + "\n")
    tmp.replace(RUN_RECORD)


def _admit(log, m0, need_s, need_gb, what):
    """configure(), the effective-configuration check and the resource guard before anything starts. Returns V, or None."""
    import m10_ts3_launch as LA
    m = _measure()
    V = configure()                                               # after _measure(): the last word on the driver's settings
    if effective(V) != expected():
        log["end"] = f"stopped before {what}: the driver's effective configuration is not E0's"
        return None
    why = guard(m["used_s"], need_s + LA.TEARDOWN_RESERVE_S, time.monotonic() - m0, m["footprint_gb"], m["free_gb"], m["storage_gb"], need_gb, m["busy"], m["libs_ok"])
    if why:
        log["end"] = f"stopped before {what}: {why}"
        return None
    return V


def _instructions(log, m0):
    """The one generator run. A failure stops E0: it is never retried automatically (no established classification shows that a
    generator failure is an infrastructure failure rather than a task incompatibility)."""
    V = _admit(log, m0, INSTR_WORST_S + START_S + EP_WORST_S, 0.0, "the generator")
    if V is None:
        return []
    rec = log["instructions"] = {"tag": INSTR_TAG, "phase": "intent", "t_intent_wall": time.time()}
    _save(log)
    try:
        d, wall = V._generate(SEEDS, INSTR_TAG)
    except SystemExit as e:                                       # the frozen driver stops with sys.exit on a failed generator
        rec.update(phase="failed", error=str(e)[-1500:])
        log["end"] = "stopped: the instruction generator failed (never retried automatically)"
        return []
    INSTR.write_text(json.dumps(d, indent=1) + "\n")
    ins = instructions()
    seeds = [s for s in SEEDS if ins[s]]
    rec.update(phase="done", wall_s=wall, instructions_sha256=sha(INSTR), seeds_with_instruction=seeds, seeds_without=[s for s in SEEDS if s not in seeds])
    if not seeds:
        log["end"] = "stopped: no instruction generated"
    return seeds


def _launch(log, lab, plan, m0, recovery_of, need_s):
    """One launch through the S3 launch adapter, then the shared classifier on one evidence snapshot. The step is committed at
    each phase (intent, started, ended, classified), as m10_ts3._launch3 does. Returns the classification, or None after a stop."""
    import m10_ts3_launch as LA
    import m10_ts3_outcome as OC
    V = _admit(log, m0, need_s, PER_STEP_GB * EPISODE_STEPS * len(plan), lab)
    if V is None:
        return None
    left = min(GPU_CAP_S - gpu_used_s(), WALL_CAP_S - (time.monotonic() - m0))
    timeout = min(V.CLIENT_TIMEOUT_S, left - LA.TEARDOWN_RESERVE_S)
    step = {"step": lab, "arm": "A", "seeds": [p["env_seed"] for p in plan], "recovery_of": recovery_of, "program": str(ABSTAIN), "program_sha256": sha(ABSTAIN),
            "phase": "intent", "timeout_s": timeout, "teardown_reserve_s": LA.TEARDOWN_RESERVE_S, "t_intent_wall": time.time()}
    log["steps"].append(step)
    _save(log)

    def started(info):
        step.update(phase="started", **info)
        _save(log)

    r = LA.run_process(V, lab, plan, timeout, STAGE, claim=CLAIM, on_start=started)
    if "refused" in r:
        step.update(phase="refused", refused=r["refused"])
        log["end"] = f"stopped before {lab}: {r['refused']}"
        _save(log)
        return None
    step.update(phase="ended", wall_s=r["wall_s"], rc=r["rc"], cleanup=r["cleanup"], timeout_s=r["timeout_s"], t_start_wall=r.get("t_start_wall"),
                t_end_wall=r.get("t_end_wall"), gpu_used_s=round(gpu_used_s(), 1), storage_gb=round(used_storage_gb(), 4))
    _save(log)
    with task_records():
        snap = OC.Snapshot(RUNS / lab)                            # read once: the classification and the recorded hashes are of the same bytes
        c = OC.classify(snap, plan, instructions(), r)
    step.update(phase="classified", classification=json.loads(json.dumps({k: v for k, v in c.items() if k != "rerun"}, default=str)), evidence=snap.hashes())
    _save(log)
    return c


def retry_refusal(c, log):
    """Why the one engineering retry may NOT run after classification c, or None. The shared classifier has already required a
    complete cleanup, no malformed record, no ambiguous episode and a verified transport failure for 'engineering'."""
    if log.get("retry") is not None:
        return "the one engineering retry has been used"
    if c.get("state") != "engineering":
        return "no verified infrastructure failure"
    if c.get("official") != 0:
        return f"{c.get('official')} official outcomes exist; an official outcome is never rerun"
    if any(s not in ("interrupted", "unstarted") for s in c.get("statuses") or ["?"]):
        return "an episode has an official or ambiguous terminal outcome"
    return None


def _baseline(log, seeds, m0):
    plan = plans(seeds)
    c = _launch(log, LABEL, plan, m0, None, START_S + EP_WORST_S)   # the recorder's deadline stops new episodes when time runs short
    if c is None:
        return
    if c["state"] == "complete":
        log["end"] = "complete"
        return
    why = retry_refusal(c, log)
    if why:
        log["end"] = f"stopped after {LABEL}: {c['why']}; no retry: {why}"
        return
    log["retry"] = {"failed": LABEL, "retry": RETRY_LABEL, "seeds": [p["env_seed"] for p in plan], "why": c["why"]}
    _save(log)
    c2 = _launch(log, RETRY_LABEL, plan, m0, LABEL, START_S + EP_RETRY_S * len(plan))   # sufficient remaining aggregate resources, or no retry
    if c2 is not None:
        log["end"] = "complete" if c2["state"] == "complete" else f"stopped after {RETRY_LABEL}: {c2['why']} (no further retry)"


def run():
    import m10_ts3_launch as LA
    why = refusal()
    if why:
        sys.exit(f"{why}; nothing was run")
    WORK.mkdir(parents=True, exist_ok=True)
    if not LA.claim(CLAIM):                                       # atomic: a second process stops here
        sys.exit("E0 has already run; it runs once; nothing was run")
    log = {"stage": STAGE, "end": "running", "retry": None, "instructions": None, "steps": [], "t_claim_wall": time.time()}
    m0 = time.monotonic()
    _save(log)
    try:
        seeds = _instructions(log, m0)
        if seeds:
            _baseline(log, seeds, m0)
    except Exception as e:  # noqa: BLE001
        log["end"] = f"stopped: {type(e).__name__}: {str(e)[:300]}"
    except BaseException as e:
        log["end"] = f"stopped: {type(e).__name__}"
        raise
    finally:
        if log["end"] == "running":
            log["end"] = "stopped: no end reason was recorded"
        log["terminal"] = {"end": log["end"], "t_wall": time.time()}
        log["execution_complete"] = completion(log) is None
        _save(log)
    return log


# ------------------------------------------------------------------ after the run (CPU)
def final_step(run):
    """The committed step whose records are E0's evidence: the retry when one ran, else the baseline launch; or None."""
    steps = [s for s in run.get("steps") or [] if isinstance(s, dict)] if isinstance(run, dict) else []
    want = RETRY_LABEL if any(s.get("step") == RETRY_LABEL for s in steps) else LABEL   # a retry that was refused before starting left no step
    hit = [s for s in steps if s.get("step") == want]
    return hit[0] if len(hit) == 1 else None


def completion(run):
    """None when the run record shows a COMPLETE execution (generator done, the evidence launch classified complete), else why."""
    if not isinstance(run, dict):
        return "no run record"
    if run.get("end") != "complete":
        return f"the run ended {run.get('end')!r}"
    if (run.get("instructions") or {}).get("phase") != "done":
        return "the generator step is not committed as done"
    s = final_step(run)
    if s is None or s.get("phase") != "classified" or (s.get("classification") or {}).get("state") != "complete":
        return "the evidence launch has no committed complete classification"
    return None


def record_problem(run):
    """Why the run record is not a valid terminal record, or None. Steps are validated by m10_ts3.step_problem (unchanged)."""
    import m10_ts3 as S3
    if not isinstance(run, dict) or type(run.get("end")) is not str or type(run.get("steps")) is not list:
        return "no run record, or its end reason or steps are malformed"
    for j, s in enumerate(run["steps"]):
        why = S3.step_problem(s)
        if why:
            return f"step {j}: {why}"
    labs = [s["step"] for s in run["steps"]]
    if len(set(labs)) != len(labs) or not set(labs) <= {LABEL, RETRY_LABEL} or len(labs) > 2:
        return "launch labels are repeated or not E0's"
    if RETRY_LABEL in labs and not (isinstance(run.get("retry"), dict) and run["retry"].get("failed") == LABEL and labs == [LABEL, RETRY_LABEL]):
        return "a retry launch without its retry record, or out of order"
    t = run.get("terminal")
    if not isinstance(t, dict) or t.get("end") != run["end"] or not _num(t.get("t_wall")):
        return "the terminal record is missing or contradicts the end reason"
    if type(run.get("execution_complete")) is not bool or run["execution_complete"] != (completion(run) is None):
        return "execution_complete contradicts the committed steps"
    return None


def observations_complete(run_dir, i, seed, steps, hdr):
    """G5 for one episode: every client row has the 14-value joint state of the declared interface, every executed row a 14-value action, camera
    frames were written, and the header lists the three calibrated cameras. Returns None, or what is missing."""
    ok14 = lambda v: isinstance(v, list) and len(v) == 14 and all(_num(x) for x in v)  # noqa: E731
    if not steps or not all(ok14(r.get("state")) for r in steps):
        return "a client row has no 14-value joint state"
    if not all(ok14(r.get("action")) for r in steps[1:]):
        return "an executed row has no 14-value action"
    d = Path(run_dir) / "record" / f"ep{i:02d}_seed{seed}" / "frames"
    if not d.is_dir() or not any(d.iterdir()):
        return "no camera frames were written"
    cams = hdr.get("cameras") if isinstance(hdr, dict) else None
    if not isinstance(cams, dict) or not all(isinstance(cams.get(c), dict) and cams[c].get("intrinsic") for c in CAMERAS):
        return "the three calibrated cameras are not all in the record"
    return None


def gates(n_instr, eps):
    """eps: one row per planned seed with "status" and, for official episodes, the label and observation results. Pure."""
    off = [e for e in eps if e["status"] in ("official_success", "official_failure")]
    succ = sum(e["status"] == "official_success" for e in off)
    fail = len(off) - succ
    missing = {k: sum(e["status"] == k for e in eps) for k in ("no_instruction", "interrupted", "unstarted", "ambiguous", "not_run")}
    g1 = n_instr >= G1_MIN and len(off) >= G1_MIN and missing["ambiguous"] == 0
    g2 = bool(off) and all(e.get("label_ok") and e.get("agrees_with_official") is not False for e in off)   # None: undecidable at the rounding boundary, reported
    g3 = fail >= G3_MIN_FAILURES and succ >= G3_MIN_SUCCESSES
    g5 = bool(off) and all(e.get("observations_missing") is None for e in off)
    classes = {}
    for e in off:
        classes[e.get("class", "unlabelled")] = classes.get(e.get("class", "unlabelled"), 0) + 1
    return {"G1_evaluator_compatibility": g1, "G2_reliable_labels": g2, "G3_acquisition_opportunity": g3, "G5_observations": g5,
            "go": g1 and g2 and g3 and g5, "official": len(off), "official_successes": succ, "official_failures": fail,
            "missing_not_failures": missing, "instructions": n_instr, "boundary_episodes": sum(bool(e.get("boundary_rows")) for e in off),
            "G4_diagnostic_failure_classes": classes}


def finish():
    """CPU only. Re-verifies the evidence launch against the hashes committed at classification, then labels and gates. A run
    record that is not valid, or evidence that changed, yields no gate result."""
    import m10_ts3_outcome as OC
    run = json.loads(RUN_RECORD.read_text()) if RUN_RECORD.exists() else None
    res = {"stage": STAGE, "task": TASK, "run": run, "record_problem": record_problem(run), "gates": None, "episodes": []}
    s = final_step(run) if run else None
    if res["record_problem"] is None and s is not None and s.get("phase") == "classified":
        ins, plan = instructions(), plans(s["seeds"])
        with task_records():
            snap = OC.Snapshot(RUNS / s["step"])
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
                        lab = label(hdr, body, e["status"] == OC.OFFICIAL_SUCCESS)
                        steps, _ = snap.jsonl(snap.run / "record" / f"ep{e['index']:02d}_seed{seed}" / "steps.jsonl")
                        row.update(steps=e["steps"], **{k: v for k, v in lab.items() if k != "door"}, door=lab.get("door"),
                                   variant=variant(lab["door"]) if lab.get("door") else None,
                                   observations_missing=observations_complete(snap.run, e["index"], seed, steps, hdr))
                    res["episodes"].append(row)
                res["gates"] = gates(sum(bool(v) for v in ins.values()), res["episodes"])
    res["resources"] = {"gpu_used_s": round(gpu_used_s(), 1), "gpu_cap_s": GPU_CAP_S, "storage_gb": round(used_storage_gb(), 4), "storage_cap_gb": STORAGE_CAP_GB}
    RESULT.write_text(json.dumps(res, indent=1, default=str) + "\n")
    return res


# ------------------------------------------------------------------ pre-launch validation (CPU)
def check():
    V = configure()
    bad = []
    if any(RESERVED[0] <= s <= RESERVED[1] for s in SEEDS):
        bad.append("a reserved seed is planned")
    if sha(LAUNCHER) != LAUNCHER_SHA256:
        bad.append("the frozen launcher differs from its hash")
    if any("calling" in p or "ts" in p or "replay" in p or p["arm"] != "A" for p in plans(SEEDS)):
        bad.append("a plan is not plain arm A")
    if effective(V) != expected():
        bad.append("the driver's effective configuration is not E0's")
    if traces():
        bad.append(f"E0 has already run ({', '.join(traces())})")
    m = _measure()
    import m10_ts3_launch as LA
    g = guard(m["used_s"], INSTR_WORST_S + START_S + EP_WORST_S + LA.TEARDOWN_RESERVE_S, 0.0, m["footprint_gb"], m["free_gb"], m["storage_gb"],
              PER_STEP_GB * EPISODE_STEPS * len(SEEDS), m["busy"], m["libs_ok"])
    res = {"effective": effective(configure()), "libraries": libraries(), "resources": {k: (round(v, 4) if type(v) is float else v) for k, v in m.items()},
           "authorization": refusal(), "guard": g, "bad": bad}
    res["ok"] = not bad and g is None
    return res


if __name__ == "__main__":
    cmd = (sys.argv[1:] or [""])[0]
    f = {"check": check, "manifest": manifest, "run": run, "finish": finish}.get(cmd)
    print(json.dumps(f(), indent=1, default=str) if f else __doc__, file=sys.stderr if cmd == "run" else sys.stdout)
