#!/usr/bin/env python3
"""SCALE001-M10 D0 / D1 runner: the foundational insertion controller (insert_f2.py) on the installed simulator, under
the trusted D0 host (m10_d0_host.py). A stage runs only with its own written authorization record.

Sequential and gated (plan §12.11; docs/scale001/m10/d0/d0_d1_plan.json). Every stage needs its own written
authorization (docs/scale001/m10/d0/<stage>_authorization.json) and the recorded result of the stage before it:

  dev        T1 on the 10 development seeds; the initial controller and at most 2 revisions (one run each)
  freeze     CPU: the controller version for every later stage is fixed (controller_freeze.json)
  test_t1    T1 on the 20 frozen test seeds -> the gate: >=18 pass, <=13 stop, 14-17 inconclusive (dispositions in the plan)
  repeat_t1  T1 again on the first 5 test seeds (run-to-run determinism)
  test_vd0   only after a pass: the deployable program unchanged, nothing delivered, truth logged (T2 / D1-V0)
  d1_sweep   only after a pass: T1 with pre-registered hole-target offsets, 6 cells x 10 seeds
  d1_expand  only after d1_sweep: at most 4 cells x 10 seeds, chosen by the pre-registered rule expansion()
  vd0_diag4  amendment 5: a four-episode closed-loop VD0 DIAGNOSTIC of the minimal nominal controller insert_f2/4-N on
             the already-spent VD0/test seeds 60011, 60010, 60012, 60014 (in that order); never a qualification; needs a
             third freeze record (freeze3, the user's written decision) that admits this stage only

$0 API and no model call in every stage. Episodes are metered at the frozen reservation (IN.EPISODE_RESERVE_S each).

  .venv/bin/python m10_d0.py prepare                 CPU: write the protocol files and the plan candidate
  .venv/bin/python m10_d0.py freeze-plan <by> <text> CPU; on the user's written decision only; never rewritten
  .venv/bin/python m10_d0.py run <stage> <run>       needs the stage's authorization record; refuses otherwise
  .venv/bin/python m10_d0.py freeze <dev_run>...     CPU; on the user's instruction only
  .venv/bin/python m10_d0.py freeze2 <by> <decision>  CPU; on the user's written decision only: freezes the current controller
                                                     with a recorded T1-path transfer of an earlier qualification (amendment 3)
  .venv/bin/python m10_d0.py freeze3 <by> <decision>  CPU; on the user's written decision only: freezes the current controller for
                                                     vd0_diag4 only, with no qualification transfer (amendment 5)
  .venv/bin/python m10_d0.py analyse <run>           CPU: trusted per-episode records and the stage report

Amendment 3 (docs/scale001/m10/d0/plan_amendment_3.json; Codex and Neon audits of cf28745): the authorization is bound to
the exact stage, tier, run, partition, protocol, amendment chain, freeze record and finite caps; predecessor reports are
hash-bound and must be complete with clean integrity evidence; a stage halt file and per-cell integrity re-check stop
every later launch of the stage; storage is reserved at the hard per-episode bound and checked against the project
ceiling before every start; D1 (d1_sweep, d1_expand) is suspended until it is redesigned after VD0.

Amendment 5 (docs/scale001/m10/d0/plan_amendment_5.json; R17 reconciliation): the vd0_diag4 stage and its protocol; a
freeze record with "admits" admits only the stages it lists; the vd0_diag4 storage cap is the admission guard's exact worst
case (episodes x (hard bound + record reserve) + after-files + pre-episode stage files), not episodes x hard bound; the
per-episode analysis adds the synchronized gripper-frame peg-in-hand (oracle client /3) with its rest validation against
eef_pose, and the motion-server guard events of the benchmark run's own log (an idle-guard stop resets the impedance
reference to the measured pose without any signal to the host)."""
import gzip
import json
import math
import random
import re
import subprocess
import sys
import time
from pathlib import Path

import m8_boundary as B
import m8_insert as IN
import m8_meter as MT
import m8_real as R
import m10_oracle as O
import m10_record as REC

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "docs/scale001/m10/d0"
OUT = R.OUT.parent / "m10d0"
HOST_FILE = ROOT / "m10_d0_host.py"
PLAN = DOCS / "d0_d1_plan.json"
FREEZE = DOCS / "controller_freeze.json"
AMENDMENT = "plan_amendment_5.json"                                         # in DOCS; the frozen plan itself is never rewritten; supersedes amendment 4 (hash chain to 1)
REPINNABLE = {"m10_d0.py", "m10_d0_host.py", "m10_oracle.py", "m10_oracle_client.py"}   # never the frozen scoring files, the recorder or the frozen insertion host
FREEZE_2 = DOCS / "controller_freeze_2.json"
FREEZE_3 = DOCS / "controller_freeze_3.json"                                # amendment 5: admits vd0_diag4 only
SUSPENDED = {"d1_sweep": "D1 is suspended by amendment 3: it is redesigned only after VD0 (tilt of the hole axis, the 6 deg admission collision and the missing vertical error)",
             "d1_expand": "D1 is suspended by amendment 3: it is redesigned only after VD0"}
PROJECT = {"ceiling_bytes": 45_000_000_000, "peak_bytes": 500_000_000, "free_margin_bytes": 20_000_000_000}   # = m8_insert_host PROJECT_CEILING_GB, PEAK_GB, DISK_MARGIN_GB
EPISODE_HARD_BYTES = 8_600_000      # amendment 3: per-episode reservation; trace <= 5.05 MB (recorder limit), meta 0.11, oracle log 0.3, benchmark folder 2.06 (3.8 kB/s x 360 s x 1.5), work files 1.0
ROLE = "d0_oracle_diagnostic"
PLACEHOLDER = list(range(69990, 70000))                                    # checked block; fills partitions no M10 host serves
SEEDS = {"dev": list(range(60000, 60010)), "test": list(range(60010, 60030)), "repeat": list(range(60010, 60015)), "d1": list(range(60010, 60020)),
         "vd0diag": [60011, 60010, 60012, 60014]}     # amendment 5: VD0 acq02, acq01, acq03, acq05 (already-spent test seeds; diagnostic only)
PROTOCOLS = {"d0": DOCS / "m10_d0_protocol.json", "repeat": DOCS / "m10_d0_repeat_protocol.json", "d1": DOCS / "m10_d1_protocol.json",
             "vd0diag": DOCS / "m10_vd0diag_protocol.json"}
STAGE_FILES_BYTES = 100_000          # amendment 5: program file, meter and record index written before or between episodes (VD0: 33 kB)
TRACE_LIMITS = {"keyframe_observations": [0, 16], "episode_bytes": 5_000_000, "directory_bytes": 0, "disk_margin_gb": 20.0}   # bytes: uncompressed, as the recorder decides
TRACE_DIR_EPISODE_BYTES = 1_900_000      # trace directory limit per episode of a host (on disk; ~1.4 MB measured-equivalent per 7 keyframes + numeric)
STORAGE = {"episode_worst_bytes": EPISODE_HARD_BYTES, "record_reserve_bytes": 300_000, "after_bytes": 1_000_000}   # m10_d0_host.storage_refusal (amendment 3: the hard bound)
GPU_H_EPISODE = round(IN.EPISODE_RESERVE_S / 3600, 6)
D1_RNG_SEED = 20261208
SWEEP = [("e1", 1.0, 0.0), ("e2", 2.0, 0.0), ("t2", 0.0, 2.0), ("t4", 0.0, 4.0), ("e1t2", 1.0, 2.0), ("e2t4", 2.0, 4.0)]   # (cell, lateral mm, tilt deg)
STAGES = {
    "dev": {"protocol": "d0", "partition": "adapter_diagnostics", "tier": "T1", "episodes": 10, "runs_max": 3},
    "test_t1": {"protocol": "d0", "partition": "acquisition_practice", "tier": "T1", "episodes": 20, "needs": ["freeze"]},
    "repeat_t1": {"protocol": "repeat", "partition": "adapter_diagnostics", "tier": "T1", "episodes": 5, "needs": ["freeze", "test_t1"]},
    "test_vd0": {"protocol": "d0", "partition": "acquisition_practice", "tier": "VD0", "episodes": 20, "needs": ["freeze", "test_t1:pass"]},
    "d1_sweep": {"protocol": "d1", "partition": "adapter_diagnostics", "tier": "T1", "episodes": 60, "cells": SWEEP, "needs": ["freeze", "test_t1:pass"]},
    "d1_expand": {"protocol": "d1", "partition": "adapter_diagnostics", "tier": "T1", "episodes": 40, "needs": ["freeze", "test_t1:pass", "d1_sweep"]},
    "vd0_diag4": {"protocol": "vd0diag", "partition": "adapter_diagnostics", "tier": "VD0", "episodes": 4, "needs": ["freeze3"]},
}
W = O.W_FROM_B


# ------------------------------------------------------------------ protocol, plan (CPU)
def protocol_doc(name):
    main = {"d0": None, "repeat": SEEDS["repeat"], "d1": SEEDS["d1"], "vd0diag": SEEDS["vd0diag"]}[name]
    parts = ({"adapter_diagnostics": SEEDS["dev"], "acquisition_practice": SEEDS["test"], "methodology_development": PLACEHOLDER[:5], "independent_evaluation": PLACEHOLDER[5:]} if main is None else
             {"adapter_diagnostics": main, "acquisition_practice": PLACEHOLDER[:3], "methodology_development": PLACEHOLDER[3:6], "independent_evaluation": PLACEHOLDER[6:]})
    return {"id": f"SCALE001-M10 {name} protocol (oracle diagnostic; never served to an agent)", "m10_role": ROLE, "task": IN.TASK_ID, "date": "2026-12-08",
            "partitions": {k: {"seeds": v} for k, v in parts.items()},
            "note": "Blocks checked by docs/scale001/m10/f2/seed_disjointness_check_2.json. Only adapter_diagnostics and acquisition_practice are served, by m10_d0_host.py only; the other two hold never-served placeholders."}


def d1_directions():
    """Pre-registered per item (opaque d1 item ids), fixed before any D1 episode: lateral-offset azimuth and tilt azimuth."""
    rng = random.Random(D1_RNG_SEED)
    return {f"ada{i + 1:02d}": {"e_azimuth_deg": round(rng.uniform(0, 360), 3), "tilt_azimuth_deg": round(rng.uniform(0, 360), 3)} for i in range(len(SEEDS["d1"]))}


def inject_plan(cell):
    _, e_mm, tilt = cell
    out = {}
    for item, a in d1_directions().items():
        az = math.radians(a["e_azimuth_deg"])
        out[item] = {"e_m": [round(e_mm * 1e-3 * math.cos(az), 9), round(e_mm * 1e-3 * math.sin(az), 9)], "tilt_deg": tilt, "azimuth_deg": a["tilt_azimuth_deg"]}
    return out


def expansion(sweep, base=None):
    """Pre-registered D1 expansion rule. sweep: {cell: inserted of 10}; base: inserted of 10 at no offset (test_t1, first
    10 seeds). Returns at most 4 new cells (name, lateral mm, tilt deg). >= 9/10 counts as captured, <= 5/10 as not."""
    ok, no = (lambda c: sweep.get(c, 0) >= 9), (lambda c: sweep.get(c, 10) <= 5)
    add = []
    if ok("e2"):
        add.append(("e4", 4.0, 0.0))
    elif ok("e1") and no("e2"):
        add.append(("e1.5", 1.5, 0.0))
    if no("e1"):
        add.append(("e0.5", 0.5, 0.0))
    if ok("t4"):
        add.append(("t6", 0.0, 6.0))
    elif ok("t2") and no("t4"):
        add.append(("t3", 0.0, 3.0))
    if no("t2"):
        add.append(("t1", 0.0, 1.0))
    return add[:4]


def disposition(inserted, n, invalid_reason=None):
    """The T1 gate on 20 test seeds (plan §12.3, unchanged), with the 14-17 disposition fixed before execution."""
    if invalid_reason or n != 20:
        return "invalid"
    return "pass" if inserted >= 18 else "stop_interface_limit" if inserted <= 13 else "inconclusive"


def implementation():
    return [{"file": f, "sha256": R._sha(ROOT / f)} for f in ("insert_f2.py", "m10_oracle.py", "m10_oracle_client.py", "m10_d0_host.py", "m10_d0.py", "m10_record.py", "m9_trace_host.py", "m8_insert_host.py", "m8_insert.py")]


def controller_info():
    """VERSION, PARAMS and their checksum, read by the policy interpreter (the controller needs cv2 and numpy)."""
    code = "import json, insert_f2 as F; print(json.dumps({'version': F.VERSION, 'params_checksum': F.PCK, 'params': F.PARAMS}))"
    p = subprocess.run([str(IN.M3.POLICY_PY), "-I", "-c", f"import sys; sys.path.insert(0, {str(ROOT)!r}); " + code], capture_output=True, text=True, timeout=120, cwd=str(ROOT))
    if p.returncode != 0:
        raise RuntimeError(p.stderr[-400:])
    return json.loads(p.stdout)


def plan():
    ci = controller_info()
    return {
        "id": "SCALE001-M10 D0/D1 frozen-protocol CANDIDATE (written before any M10 episode)", "date": "2026-12-08",
        "status": "CANDIDATE - NOT FROZEN, NOT AUTHORIZED",
        "what": "engineering and scientific diagnostic of one hand-written insertion controller; no model call, no coding agent, no acquisition, $0",
        "controller": {"file": "insert_f2.py", **ci, "sha256_at_candidate": R._sha(ROOT / "insert_f2.py"),
                       "diagnostic_program_sha256_at_candidate": O.sha(O.diagnostic_program())},
        "implementation_sha256_at_candidate": implementation(),
        "frozen_scoring_files_sha256": {f.name: R._sha(f) for f in IN.EVAL_FILES},
        "protocols": {k: {"path": str(p.relative_to(ROOT)), "partitions_served": ["adapter_diagnostics"] if k != "d0" else ["adapter_diagnostics", "acquisition_practice"]} for k, p in PROTOCOLS.items()},
        "stages": {k: {kk: vv for kk, vv in v.items() if kk != "cells"} | ({"cells": [list(c) for c in v["cells"]]} if v.get("cells") else {}) for k, v in STAGES.items()},
        "order_and_gates": [
            "dev: T1, 10 development seeds; the initial version plus at most 2 revisions, each run once on all 10; a revision is a code change by us, made only from dev records",
            "freeze: the controller and diagnostic program sha256 for every later stage; written on the user's instruction only",
            "test_t1: T1, 20 test seeds, once; gate on the official latched verdict",
            "repeat_t1: T1, first 5 test seeds again; deterministic if every outcome agrees and final peg-end positions agree within 0.1 mm",
            "test_vd0 and d1_sweep: only if test_t1 passed",
            "d1_expand: only after d1_sweep; cells from expansion(); at most 40 episodes"],
        "gate": {"pass": ">= 18/20 inserted: proceed to repeat, test_vd0 and d1_sweep",
                 "stop_interface_limit": "<= 13/20: stop and report; no T2/V or D1 stage; no re-test without a new plan",
                 "inconclusive": "14-17/20: stop and report the failure modes; no T2/V or D1 stage. The only continuation, and only on the user's approval: one new "
                                 "development cycle on a NEW, checked development block (<= 2 revisions), then a re-test on a NEW, checked 20-seed test block. The "
                                 "used test seeds are never used for tuning or re-tested; both test results are reported together; at most one such re-attempt",
                 "invalid": "fewer than 20 verdicts, or >= 2 episodes with an oracle fault / failed frame check: no gate decision; report; a re-run needs a new authorization"},
        "tuning_rule": "controller changes are made only from development-seed records. Test, repeat, D1, F2 qualification and held-out results are never used to tune.",
        "d1": {"design": "capture region of the frozen T1 program: the hole target delivered to the controller is offset laterally (e mm, in a pre-registered direction per item) "
                         "and/or its axis tilted (tilt deg about a pre-registered horizontal axis); the peg values are never altered; paired on d1 seeds 60010-60019",
               "sweep_cells": [list(c) for c in SWEEP], "directions": d1_directions(), "direction_rng_seed": D1_RNG_SEED,
               "expansion_rule": "m10_d0.expansion(): e2 >= 9/10 -> add 4 mm; else e1 >= 9 and e2 <= 5 -> add 1.5 mm; e1 <= 5 -> add 0.5 mm; t4 >= 9 -> add 6 deg; "
                                 "else t2 >= 9 and t4 <= 5 -> add 3 deg; t2 <= 5 -> add 1 deg; at most 4 cells",
               "reading": "per cell k/n; per axis the capture bracket (largest level >= 9/10, smallest <= 5/10); the two interaction cells against both marginals; no rate or "
                          "generalisation claim beyond these seeds"},
        "perception": "test_vd0: per observation, the controller's estimate (evidence r=) against the logged truth; error distributions at P1 exit and P2 entry; end-to-end "
                      "success. Predicted deployable where the vision error is inside the D1 capture bracket.",
        "recorded_per_episode": ["official verdict, category, ended, commands, wall", "phase timeline (entry/exit observation, reason)", "alignment error at P1 exit and at first touch",
                                 "contact onset (force and trusted geometry)", "commanded vs measured displacement per chunk", "peg-in-hand drift (slip)",
                                 "maximum depth, press-fit engagement, peak force band", "search probes and pushes", "estimate vs truth", "oracle faults and frame checks",
                                 "failure label", "storage bytes vs the 3 MB ceiling"],
        "failure_labels": ["infrastructure", "safety_stop", "rejected_action", "geometry_unavailable", "geometry_lost", "axis_implausible", "search_exhausted", "insertion_stall",
                           "time_or_command_budget", "claimed_but_not_inserted", "not_inserted_other"],
        "infrastructure_rule": "an episode with an oracle fault or a failed frame check counts as not inserted and is labelled infrastructure; >= 2 in a test stage -> invalid",
        "recording": {"trace_limits": TRACE_LIMITS, "event_keyframes_max": 4, "episode_ceiling_bytes": REC.EPISODE_CEILING_BYTES,
                      "namespaces": "observable (trace: numeric, keyframes, decisions) and trusted (oracle log, scorer row, benchmark run folder) in separate directories"},
        "resources_per_episode": {"api_usd": 0.0, "gpu_h_reserved": GPU_H_EPISODE, "storage_ceiling_bytes": REC.EPISODE_CEILING_BYTES},
        "integrity_stop": {"thresholds": O.INTEGRITY, "rule": "m10_d0_host.integrity after every episode, the first included: oracle client fault; failed frame check; TCP displacement "
                                                              "(W_FROM_B x eef_pose vs simulator tcp site) disagreeing by more than tcp_displacement_m; oracle not delivered at every T1 "
                                                              "observation, or delivered outside T1; a chunk stopped by the motion server; official peak tool force >= peak_force_n "
                                                              "(soft limit not holding below the frozen 50 N hard limit); one oracle read slower than oracle_s_max; an episode longer "
                                                              "than the frozen wall + deadline_slack_s; an aborted episode. Any failure: no further episode is started (Infra raised "
                                                              "before the simulator starts; the frozen score records it and stops). Force limits, the safety layer and the "
                                                              "resource ceilings are never raised."},
        "storage": {"rule": "M9-R2 convention, per episode: before every episode the whole run directory and the benchmark run folders of this run are measured on disk; "
                            "refused unless used + episode_worst_bytes + record_reserve_bytes per finished episode + after_bytes <= the authorized cap. The per-episode "
                            "account (record check) counts trace, keyframes, oracle log, record and benchmark run folder against episode_worst_bytes",
                    **STORAGE, "trace_dir_episode_bytes": TRACE_DIR_EPISODE_BYTES},
        "calibration": {"decision": "fixture-calibrated cameras accepted for F2 qualification (user, 2026-12-08)",
                        "claim_label": "fixture-calibrated insertion; no claim of independent visual hole localization or of generalization to unregistered target fixtures",
                        "check": "docs/scale001/m10/f2/calibration_legitimacy_check.json", "check_sha256": R._sha(ROOT / "docs/scale001/m10/f2/calibration_legitimacy_check.json"),
                        "oracle_vs_deployable": "the oracle is a D0 diagnostic only (T1 program, trusted host); the deployable program never receives it"},
    }


def freeze_plan(decided_by, decision):
    """Freezes the plan candidate on the user's written decision: only if it is exactly what plan() writes now."""
    pl = json.loads(PLAN.read_text())
    if pl.get("status", "").startswith("FROZEN"):
        sys.exit("the plan is frozen; it is never rewritten")
    if json.loads(json.dumps(plan(), default=str)) != pl:
        sys.exit("the plan candidate is not current; run prepare first")
    pl["status"] = f"FROZEN 2026-12-08 by {decided_by}"
    pl["frozen"] = {"decided_by": decided_by, "decision": decision, "date": "2026-12-08", "controller_sha256": R._sha(ROOT / "insert_f2.py"),
                    "diagnostic_program_sha256": O.sha(O.diagnostic_program())}
    PLAN.write_text(json.dumps(pl, indent=1, default=str) + "\n")
    return {"plan_sha256": R._sha(PLAN), "status": pl["status"]}


def prepare():
    DOCS.mkdir(parents=True, exist_ok=True)
    if PLAN.exists() and "FROZEN" in json.loads(PLAN.read_text()).get("status", "").replace("NOT FROZEN", ""):
        sys.exit("the plan is frozen; it is never rewritten")
    for name, p in PROTOCOLS.items():
        p.write_text(json.dumps(protocol_doc(name), indent=1) + "\n")
        IN.protocol(p)                                                    # the frozen loader's checks
    PLAN.write_text(json.dumps(plan(), indent=1, default=str) + "\n")
    return {"plan_sha256": R._sha(PLAN), "protocols": {k: R._sha(p) for k, p in PROTOCOLS.items()}}


# ------------------------------------------------------------------ execution
class D0Host(IN.ToolHost):
    """m10_d0_host.py with an allowlisted environment: the frozen host, the M9 recorder, the oracle proxy."""

    def __init__(self, partition, records, evidence, traces, cfg, proto, label, n_episodes, episode="official"):
        ev, tr = Path(evidence).resolve(), Path(traces).resolve()
        if tr == ev or ev in tr.parents or tr in ev.parents:
            raise B.BoundaryError("traces: must not share a path with the evidence directory")
        lim = {**TRACE_LIMITS, "directory_bytes": int(n_episodes * TRACE_DIR_EPISODE_BYTES)}
        env = {**B.scrub_env(), "M8_INSERT_PARTITION": partition, "M8_INSERT_RECORDS": str(records), "M8_INSERT_EVIDENCE": str(evidence), "M8_INSERT_EPISODE": episode,
               "M8_INSERT_PROTOCOL": str(proto), "M8_INSERT_LABEL": label, "M9_TRACE_DIR": str(traces), "M9_TRACE_LIMITS": json.dumps(lim), "M10_D0_CONFIG": json.dumps(cfg)}
        self.partition, self.episode = partition, episode
        self.p = subprocess.Popen([str(IN.M3.POLICY_PY), str(HOST_FILE)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env, cwd=str(ROOT))


def program_text(tier):
    return O.diagnostic_program() if tier == "T1" else O.deployable_source()


def cell_integrity(d, record, label, cap_bytes, prior):
    """After a score (a cell): why no further simulator launch may follow in this stage (empty = it may). Reads the
    stage halt file, every episode's oracle log (integrity evidence present, a list, empty) and the stage total."""
    bad = []
    hf = Path(d) / "trusted" / "HALT.json"
    if hf.exists():
        bad.append("stage halt file: " + hf.read_text()[-300:])
    rows = json.loads(Path(record).read_text())["items"] if record and Path(record).exists() else None
    if rows is None:
        bad.append("no scorer record")
    for r in rows or []:
        f = Path(d) / "trusted" / "oracle" / label / f"{r['item']}.json"
        ig = (json.loads(f.read_text()).get("integrity") if f.exists() else None) or {}
        if not isinstance(ig.get("failures"), list):
            bad.append(f"{r['item']}: integrity evidence missing")
        elif ig["failures"]:
            bad.append(f"{r['item']}: " + "; ".join(ig["failures"])[:200])
    used = _dir_bytes([Path(d), *[x for p in prior for x in (Path(p), Path(p).parent / "_aborted" / Path(p).name)]])
    if used > cap_bytes:
        bad.append(f"storage: {used} B > {cap_bytes} B authorized cap")
    return bad


def execute(d, stage, proto_path, budget, cells=None, episode="official", integrity_override=None, project=None):
    """Runs one stage: one score per cell (a cell = one D1 offset; dev/test/repeat/vd0 have one cell, no offset).
    project: the project guard measured at the stage start (official runs; m10_d0_host.project_refusal)."""
    st, d = STAGES[stage], Path(d)
    (d / "program").mkdir(parents=True)
    (d / "evidence" / st["partition"]).mkdir(parents=True)
    prog = d / "program" / ("insert_f2_t1_diagnostic.py" if st["tier"] == "T1" else "insert_f2.py")
    prog.write_text(program_text(st["tier"]))
    proto = IN.protocol(proto_path)
    items = IN.items(st["partition"], proto)
    meter = MT.Meter(d / "meter.jsonl", {k: v for k, v in budget.items() if k != "storage_gb"}, disk_paths=[d])
    cells = cells if cells is not None else (st.get("cells") or [("base", 0.0, 0.0)])
    t, scores, why, prior = time.time(), {}, None, []
    for cell in cells:
        label = f"{stage}_{cell[0]}".replace(".", "p")
        storage = {**STORAGE, "cap_bytes": int(round(float(budget["storage_gb"]) * 1e9)), "root": str(d), "prior_run_dirs": list(prior), "prior_episodes": len(prior)}
        cfg = {"tier": st["tier"], "program_sha256": O.sha(prog.read_text()), "oracle_dir": str(d / "trusted" / "oracle"), "inject": inject_plan(cell) if cell[0] != "base" else {},
               "storage": storage, "halt_file": str(d / "trusted" / "HALT.json"), **({"project": project} if project else {}),
               **({"integrity_override": integrity_override} if integrity_override else {})}
        host = D0Host(st["partition"], d / "records", d / "evidence" / st["partition"], d / "traces", cfg, proto["path"], label, len(items), episode=episode)
        h = R.MeteredHost(host, meter, f"m10 {stage} {cell[0]}", len(items), IN.EPISODE_RESERVE_S)
        try:
            t0 = time.time()
            r = h("score", program=str(prog), label=label)
            scores[label] = {**r, "cell": list(cell), "caller_wall_s": round(time.time() - t0, 2)}
        finally:
            h.close()
        rows = json.loads(Path(r["record"]).read_text())["items"] if r.get("record") and Path(r["record"]).exists() else []
        prior += [str((x.get("official") or {}).get("run_dir")) for x in rows if (x.get("official") or {}).get("run_dir")]
        if r.get("result") is None:
            why = f"stopped at {label}: {r.get('detail') or r.get('host_error')}"
            break
        bad = cell_integrity(d, r.get("record"), label, storage["cap_bytes"], prior)
        if bad:                                                           # amendment 3: nothing more is launched in this stage
            why = f"integrity stop after {label}: " + "; ".join(bad)[:400]
            break
    ports = subprocess.run(["ss", "-ltn"], capture_output=True, text=True, timeout=20).stdout
    out = {"run": d.name, "stage": stage, "tier": st["tier"], "episode_backend": episode, "authorized_by": budget["authorized_by"], "budget": budget, "protocol_sha256": proto["sha256"],
           "plan_sha256": R._sha(PLAN) if PLAN.exists() else None, "program_sha256": R._sha(prog), "controller_sha256": R._sha(ROOT / "insert_f2.py"), "implementation_sha256": implementation(),
           "trace_limits": TRACE_LIMITS, "trace_dir_episode_bytes": TRACE_DIR_EPISODE_BYTES, "storage_rule": STORAGE, "integrity_thresholds": {**O.INTEGRITY, **(integrity_override or {})},
           "benchmark_run_dirs": prior, "storage_bytes_after_episodes": _dir_bytes([d, *map(Path, prior)]), "scores": scores, "stopped": why or "all cells ran", "ports_busy_after": [p for p in (18080, 18081, 5655, 5656) if f"127.0.0.1:{p} " in ports],
           "episode_pointer_left": (IN.BENCH / "runs/_current.json").exists(), "meter_total": meter.since(0), "meter_head": meter.head(), "wall_s": round(time.time() - t, 1)}
    (d / "stage_raw.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    return out


def _report(run):
    f = OUT / str(run) / "stage_report.json"
    return json.loads(f.read_text()) if f.exists() else None


def _finite_num(x):
    try:
        return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def freeze_record(a):
    """The freeze record the authorization names by sha256 (controller_freeze.json or controller_freeze_2.json), or None."""
    for f in sorted(DOCS.glob("controller_freeze*.json")):
        if a.get("freeze_sha256") and R._sha(f) == a["freeze_sha256"]:
            return json.loads(f.read_text())
    return None


def qualified_controllers(fr):
    """Controllers whose official reports may serve as predecessors under this freeze record: the frozen controller, plus
    the controller of a recorded T1-path qualification transfer (amendment 3; on the user's written decision only)."""
    out = {fr.get("controller_sha256")} if fr else set()
    tr = (fr or {}).get("qualification_transfer") or {}
    if tr.get("from_controller_sha256") and tr.get("decided_by") and tr.get("certificate_sha256"):
        out.add(tr["from_controller_sha256"])
    return out


def predecessor(need, a, out_dir, fr):
    """Why the named predecessor run does not admit this stage (empty = it does): its report and raw record must be the
    ones the authorization names by sha256, complete, with clean integrity evidence, of a qualified controller, under
    the stage's protocol."""
    base = need.split(":")[0]
    run_name, d = a.get(f"{base}_run"), Path(out_dir) / str(a.get(f"{base}_run"))
    rf, wf = d / "stage_report.json", d / "stage_raw.json"
    if not run_name or not rf.exists() or not wf.exists():
        return [f"the authorization must name a completed {base} run"]
    if a.get(f"{base}_report_sha256") != R._sha(rf) or a.get(f"{base}_raw_sha256") != R._sha(wf):
        return [f"{base}: the authorization must name the sha256 of its stage_report.json and stage_raw.json as recorded"]
    r, w, bad = json.loads(rf.read_text()), json.loads(wf.read_text()), []
    if r.get("stage") != base or w.get("stage") != base or r.get("episode_backend") != "official":
        bad.append(f"{base}: not an official {base} run")
    if r.get("controller_sha256") not in qualified_controllers(fr) or w.get("controller_sha256") != r.get("controller_sha256"):
        bad.append(f"{base}: not a run of this controller (or of a recorded qualification transfer)")
    if w.get("protocol_sha256") != R._sha(PROTOCOLS[STAGES[base]["protocol"]]):
        bad.append(f"{base}: run under another protocol")
    eps = r.get("per_episode") or []
    if r.get("stopped") != "all cells ran" or w.get("stopped") != "all cells ran" or r.get("episodes") != STAGES[base]["episodes"] or len(eps) != STAGES[base]["episodes"]:
        bad.append(f"{base}: incomplete ({r.get('episodes')} of {STAGES[base]['episodes']} episodes; {r.get('stopped')!r})")
    if any(not isinstance(e.get("integrity_failures"), list) or e["integrity_failures"] for e in eps):
        bad.append(f"{base}: integrity evidence missing or failed")
    if (need.endswith(":pass") or base == "test_t1") and r.get("disposition") != "pass":
        bad.append(f"test_t1 disposition is {r.get('disposition')!r}, not pass")
    return bad


def prerequisites(stage, a, out_dir=None):
    """Why this stage may not start (empty = it may). Reads recorded reports only; never an episode."""
    out_dir, st, bad = Path(out_dir or OUT), STAGES[stage], []
    rep = lambda run: json.loads((out_dir / str(run) / "stage_report.json").read_text()) if (out_dir / str(run) / "stage_report.json").exists() else None  # noqa: E731
    if stage in SUSPENDED:
        bad.append(SUSPENDED[stage])
    if stage == "dev":
        if FREEZE.exists():
            bad.append("the controller is frozen; no further development run")
        done =[r for r in (rep(p.name) for p in out_dir.glob("*") if p.is_dir()) if r and r.get("stage") == "dev" and r.get("episode_backend") == "official"]
        if len(done) >= st["runs_max"]:
            bad.append("the development stage has used its initial version and 2 revisions")
        if any(r.get("controller_sha256") == R._sha(ROOT / "insert_f2.py") for r in done):
            bad.append("this controller version already ran on the development seeds; a revision must change it")
    fr = freeze_record(a)
    if fr and fr.get("qualification_transfer") and stage != "test_vd0":     # amendment 4: a transfer freeze admits VD0 only (no D0 re-run)
        bad.append("the named freeze record carries a qualification transfer; it admits test_vd0 only")
    if fr and fr.get("admits") is not None and stage not in fr["admits"]:   # amendment 5: a freeze record that lists stages admits only those
        bad.append(f"the named freeze record admits only {fr['admits']}")
    for need in st.get("needs", []):
        if need == "freeze3":
            if not fr or fr.get("admits") != ["vd0_diag4"] or fr.get("controller_sha256") != R._sha(ROOT / "insert_f2.py") or fr.get("diagnostic_program_sha256") != O.sha(O.diagnostic_program()):
                bad.append("no third freeze record of this controller for vd0_diag4 (m10_d0.py freeze3, the user's written decision)")
        elif need == "freeze":
            if not fr or fr.get("controller_sha256") != R._sha(ROOT / "insert_f2.py") or fr.get("diagnostic_program_sha256") != O.sha(O.diagnostic_program()):
                bad.append("no controller freeze record, or the controller differs from the frozen one")
        else:
            bad += predecessor(need, a, out_dir, fr)
    return bad


def pinned_implementation(pl, amendment=None):
    """The files the frozen plan pins, as the run gate compares them. The controller is left out: the plan allows two
    development revisions (each a controller change) and pins the controller through the authorization (dev) and the
    freeze record (later stages). A recorded amendment re-pins named files (amendment 1-2: this runner; amendment 3:
    the runner, the D0 host, the oracle and its client)."""
    pins = {x["file"]: x["sha256"] for x in pl.get("implementation_sha256_at_candidate") or [] if x["file"] != "insert_f2.py"}
    return {**pins, **((amendment or {}).get("repins") or {})}


def amendment_chain(name, plan_sha, seen=()):
    """Why the amendment and every amendment it supersedes (recursively, by sha256) do not form a valid chain on the
    frozen plan (empty = they do). Each may re-pin only REPINNABLE files."""
    f = DOCS / name
    if name in seen or not f.exists():
        return [f"amendment chain: {name} missing or cyclic"]
    am, bad = json.loads(f.read_text()), []
    if am.get("frozen_plan_sha256") != plan_sha:
        bad.append(f"amendment chain: {name} names another plan")
    if set(am.get("repins") or {}) - REPINNABLE:
        bad.append(f"amendment chain: {name} re-pins a file outside {sorted(REPINNABLE)}")
    for old, sha in (am.get("supersedes") or {}).items():
        if not (DOCS / old).exists() or R._sha(DOCS / old) != sha:
            bad.append(f"amendment chain: {name} supersedes {old} at another sha256")
        else:
            bad += amendment_chain(old, plan_sha, (*seen, name))
    return bad


def storage_cap_bytes(stage):
    """The authorized storage cap. Stages before amendment 5: episodes x the hard per-episode bound (recorded, unchanged).
    vd0_diag4 (amendment 5): the admission guard's exact worst case, so the last episode is admitted and finalized even when
    every earlier one used its whole bound: episodes x (hard bound + record reserve) + after-files + pre-episode stage files."""
    n = STAGES[stage]["episodes"]
    if stage == "vd0_diag4":
        return n * (EPISODE_HARD_BYTES + STORAGE["record_reserve_bytes"]) + STORAGE["after_bytes"] + STAGE_FILES_BYTES
    return n * EPISODE_HARD_BYTES


def authorization_refusal(stage, run_name, a):
    """Why the authorization does not admit exactly this stage run (empty = it does): stage, tier, run, partition,
    protocol and finite exact caps (amendment 3: storage at the hard per-episode bound)."""
    st, n = STAGES[stage], STAGES[stage]["episodes"]
    if not a:
        return ["no authorization record"]
    need = {"simulator_runs_cap": n, "gpu_h_cap": round(n * GPU_H_EPISODE, 6), "storage_gb_cap": round(storage_cap_bytes(stage) / 1e9, 6), "api_usd_cap": 0.0}
    bad = [k for k in need if not _finite_num(a.get(k)) or abs(float(a[k]) - need[k]) > 1e-9]
    bad += [k for k, v in (("stage", stage), ("tier", st["tier"]), ("partition", st["partition"]), ("run", run_name),
                           ("protocol_sha256", R._sha(PROTOCOLS[st["protocol"]]))) if a.get(k) != v]
    if a.get("authorized") is not True or not str(a.get("authorized_by", "")).strip():
        bad.append("authorized, authorized_by")
    return [f"{k} (required {need.get(k, '')})".replace(" (required )", "") for k in bad]


def run(stage, run_name):
    if stage not in STAGES:
        sys.exit(f"unknown stage {stage!r}")
    if stage in SUSPENDED:
        sys.exit(SUSPENDED[stage] + "; nothing was run")
    auth = DOCS / f"{stage}_authorization.json"
    a = json.loads(auth.read_text()) if auth.exists() else None
    st, n = STAGES[stage], STAGES[stage]["episodes"]
    need_gpu = round(n * GPU_H_EPISODE, 6)
    bad = authorization_refusal(stage, run_name, a)
    if bad:
        sys.exit(f"no valid {stage} authorization ({auth.name}: " + ", ".join(bad) + "; and plan_sha256, plan_amendment_sha256, freeze and the stage's prerequisites); nothing was run")
    pl = json.loads(PLAN.read_text()) if PLAN.exists() else {}
    if not pl.get("status", "").startswith("FROZEN") or a.get("plan_sha256") != R._sha(PLAN):
        sys.exit("the D0/D1 plan is not frozen, or the authorization does not name its sha256; nothing was run")
    if a.get("controller_sha256") != R._sha(ROOT / "insert_f2.py") or a.get("diagnostic_program_sha256") != O.sha(O.diagnostic_program()):
        sys.exit("the authorization does not name this controller and diagnostic program; nothing was run")
    if any(O.INTEGRITY.get(k) != v for k, v in ((pl.get("integrity_stop") or {}).get("thresholds") or {}).items()):
        sys.exit("the oracle's integrity thresholds differ from the frozen plan's; nothing was run")
    am_f = DOCS / AMENDMENT
    am = json.loads(am_f.read_text()) if am_f.exists() else None
    if am and (a.get("plan_amendment_sha256") != R._sha(am_f) or amendment_chain(AMENDMENT, R._sha(PLAN))):
        sys.exit("a plan amendment exists: the authorization must name its sha256, and it and every amendment it supersedes must name the frozen plan and "
                 "re-pin only " + ", ".join(sorted(REPINNABLE)) + "; " + "; ".join(amendment_chain(AMENDMENT, R._sha(PLAN))) + "; nothing was run")
    if json.loads(PROTOCOLS[st["protocol"]].read_text()) != protocol_doc(st["protocol"]):
        sys.exit("the stage's protocol file differs from the frozen protocol (seeds, partitions); nothing was run")
    if pinned_implementation(pl, am) != {x["file"]: x["sha256"] for x in implementation() if x["file"] != "insert_f2.py"} or pl.get("frozen_scoring_files_sha256") != {f.name: R._sha(f) for f in IN.EVAL_FILES}:
        sys.exit("the runner, host, oracle, recorder or frozen scoring files differ from those recorded in the frozen plan; nothing was run")
    bad = prerequisites(stage, a)
    if bad:
        sys.exit("; ".join(bad) + "; nothing was run")
    d = OUT / run_name
    if d.exists():
        sys.exit(f"{d} exists; a run directory is never reused")
    import scale001_m4r1_driver as M4                                     # the project footprint measure of M4-R0/R1
    project = {**PROJECT, "footprint_bytes_at_start": int(M4.footprint_gb() * 1e9), "stage_bytes_at_start": 0, "disk_path": str(OUT)}
    out = execute(d, stage, PROTOCOLS[st["protocol"]], {"authorized_by": str(a["authorized_by"]), "api_usd": 0.0, "gpu_h": need_gpu, "simulator_runs": n,
                                                        "storage_gb": float(a["storage_gb_cap"])}, project=project)
    sys.stderr.write(f"stage {stage}: {out['stopped']}; storage {out['storage_bytes_after_episodes']} B of {int(float(a['storage_gb_cap']) * 1e9)} B\n")
    sys.stderr.write(json.dumps({"stopped": out["stopped"], "scores": {k: {x: v.get(x) for x in ("wall_s", "episodes", "detail")} for k, v in out["scores"].items()}, "meter_total": out["meter_total"]}, indent=1) + "\n")
    rep = analyse(d)
    sys.stderr.write(json.dumps({k: rep.get(k) for k in ("stage", "inserted", "safety_eligible_inserted", "episodes", "disposition", "failure_labels", "storage")}, indent=1, default=str) + "\n")


def freeze(dev_runs):
    if FREEZE.exists():
        sys.exit("the controller freeze record exists; it is never rewritten")
    reps = [_report(r) for r in dev_runs]
    if not reps or any(not r or r.get("stage") != "dev" or r.get("episode_backend") != "official" for r in reps):
        sys.exit("name the completed development runs")
    FREEZE.write_text(json.dumps({"id": "SCALE001-M10 controller freeze", "controller_sha256": R._sha(ROOT / "insert_f2.py"), "diagnostic_program_sha256": O.sha(O.diagnostic_program()),
                                  "dev_runs": list(dev_runs), "t": round(time.time(), 1)}, indent=1) + "\n")


CERT = DOCS / "t1_equivalence_insert_f2_1_to_2.json"


def freeze2(decided_by, decision):
    """Amendment 3, on the user's written decision only: freezes the current controller (insert_f2/2) and records that the
    D0 T1 qualification of the first freeze's controller transfers to it, on the T1-equivalence certificate (the T1
    path is unchanged; only VisionGeometry, which T1 never runs, changed). Never rewritten."""
    if FREEZE_2.exists():
        sys.exit("the second controller freeze record exists; it is never rewritten")
    if not str(decided_by).strip() or not str(decision).strip():
        sys.exit("name who decided and the decision")
    f1, cert = json.loads(FREEZE.read_text()), json.loads(CERT.read_text()) if CERT.exists() else None
    if not cert or not cert.get("t1_path_equivalent") or cert.get("to_controller_sha256") != R._sha(ROOT / "insert_f2.py") or cert.get("from_controller_sha256") != f1["controller_sha256"]:
        sys.exit("no T1-equivalence certificate from the frozen controller to this one")
    FREEZE_2.write_text(json.dumps({"id": "SCALE001-M10 controller freeze 2 (amendment 3)", "controller_sha256": R._sha(ROOT / "insert_f2.py"),
                                    "diagnostic_program_sha256": O.sha(O.diagnostic_program()),
                                    "qualification_transfer": {"from_freeze_sha256": R._sha(FREEZE), "from_controller_sha256": f1["controller_sha256"],
                                                               "certificate": CERT.name, "certificate_sha256": R._sha(CERT), "decided_by": decided_by, "decision": decision,
                                                               "scope": "the D0 T1 qualification (m10d0_test_t1) admits VD0 only; it is not a qualification of VisionGeometry"},
                                    "t": round(time.time(), 1)}, indent=1) + "\n")
    return {"freeze_2_sha256": R._sha(FREEZE_2)}


def freeze3(decided_by, decision):
    """Amendment 5, on the user's written decision only: freezes the current controller (insert_f2/4-N) for the vd0_diag4
    diagnostic ONLY. No qualification transfer: the T1 path changed (pre-press guard, P6), so the D0 qualification of
    insert_f2/1 does not carry over (t1_equivalence_insert_f2_1_to_4-N.json). Never rewritten."""
    if FREEZE_3.exists():
        sys.exit("the third controller freeze record exists; it is never rewritten")
    if not str(decided_by).strip() or not str(decision).strip():
        sys.exit("name who decided and the decision")
    FREEZE_3.write_text(json.dumps({"id": "SCALE001-M10 controller freeze 3 (amendment 5)", "controller_sha256": R._sha(ROOT / "insert_f2.py"),
                                    "diagnostic_program_sha256": O.sha(O.diagnostic_program()), "admits": ["vd0_diag4"], "qualification_transfer": None,
                                    "decided_by": decided_by, "decision": decision,
                                    "scope": "a four-episode VD0 diagnostic on already-spent seeds; not a qualification; no D0 result transfers to this controller",
                                    "t": round(time.time(), 1)}, indent=1) + "\n")
    return {"freeze_3_sha256": R._sha(FREEZE_3)}


# ------------------------------------------------------------------ analysis (CPU only; trusted)
EVID = re.compile(r" ph=(?P<ph>P\d) (?P<why>\S+)(?: tr=(?P<tr>\S+))? src=(?P<src>\S+)(?: r=(?P<r>[-\d.,]+))?")


def parse_evidence(ev):
    m = EVID.search(ev or "")
    if not m:
        return None
    r = [float(x) * 1e-3 for x in m.group("r").split(",")] if m.group("r") else None
    return {"ph": m.group("ph"), "why": m.group("why"), "tr": (m.group("tr") or "").split(";") if m.group("tr") else [], "src": m.group("src"), "r": r}


def _gz(f):
    with gzip.open(f, "rb") as g:
        return json.loads(g.read())


def _v(x):
    return [float(a) for a in x]


def _sub(a, b):
    return [x - y for x, y in zip(a, b)]


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _norm(a):
    return math.sqrt(_dot(a, a))


def _world(p):
    return [_dot(r, p) for r in W]


def _body(rot, v):
    """rot (3x3, columns = body axes in world) transposed times v: v in the body frame."""
    return [sum(rot[i][j] * v[i] for i in range(3)) for j in range(3)]


def in_hand(rows):
    """Amendment 3: peg-in-hand change from one atomic simulator read (peg and hand frames under one lock), in the hand
    body frame, relative to the first row: axial (along the hand z axis) and lateral slip, and angular drift of the peg
    axis. None when the log has no hand frame (every run before amendment 5: the /2 client asked for a body without geoms).
    Amendment 5: the hand is gripper0_right_gripper, whose axes are the TCP's; also the lever arm b = R^T (peg - hand) -
    (0, 0, 0.097) in the TCP frame at the first row, and the frame validation at rest rows (simulator TCP still across the
    observation): the gripper-derived grip site against W_FROM_B x eef_pose (mm) and the gripper axes against the eef_pose
    orientation (deg)."""
    ok = [r for r in rows if isinstance(r.get("hand_rot"), list) and isinstance(r.get("hand_pos"), list) and r.get("peg_end") is not None and r.get("peg_axis") is not None]
    if len(ok) < 2:
        return None
    b = [_body(r["hand_rot"], _sub(_v(r["peg_end"]), _v(r["hand_pos"]))) for r in ok]
    ax = [_body(r["hand_rot"], _v(r["peg_axis"])) for r in ok]
    d = [_sub(x, b[0]) for x in b]
    ang = [math.degrees(math.acos(max(-1.0, min(1.0, _dot(a, ax[0]) / (_norm(a) * _norm(ax[0]) or 1.0))))) for a in ax]
    out = {"rows": len(ok), "axial_mm_maxabs": round(1e3 * max(abs(x[2]) for x in d), 3), "axial_mm_end": round(1e3 * d[-1][2], 3),
           "lateral_mm_max": round(1e3 * max(math.hypot(x[0], x[1]) for x in d), 3), "angular_deg_max": round(max(ang), 3),
           "lever_arm_tcp_mm_first": [round(1e3 * x, 3) for x in _sub(b[0], [0.0, 0.0, O.GRIP_SITE_M])]}
    pos_err, rot_err = [], []
    for r in ok:
        if not (isinstance(r.get("tcp"), list) and isinstance(r.get("tcp_rot"), list) and isinstance(r.get("sim_tcp_before"), list) and isinstance(r.get("sim_tcp_world"), list)):
            continue
        if _norm(_sub(_v(r["sim_tcp_world"]), _v(r["sim_tcp_before"]))) > O.INTEGRITY["rest_tcp_m"]:
            continue
        g, t = r["hand_rot"], r["tcp_rot"]
        site = [r["hand_pos"][i] + g[i][2] * O.GRIP_SITE_M for i in range(3)]
        pos_err.append(1e3 * _norm(_sub(site, _v(r["tcp"]))))
        tr = sum(g[i][j] * t[i][j] for i in range(3) for j in range(3))
        rot_err.append(math.degrees(math.acos(max(-1.0, min(1.0, (tr - 1.0) / 2.0)))))
    out["frame_validation_at_rest"] = {"rows": len(pos_err), "site_vs_eef_pose_mm_max": round(max(pos_err), 4) if pos_err else None,
                                       "axes_vs_eef_pose_deg_max": round(max(rot_err), 4) if rot_err else None,
                                       "valid": bool(pos_err) and max(pos_err) < 0.05 and max(rot_err) < 0.05}
    return out


JOB_LINE = re.compile(r"^\S+ (\S+) INFO Job \S+: action 1/\d+ \(delta\)")
GUARD_LINE = re.compile(r"^\S+ (\S+) WARNING (?:Idle protection stopped motion: (.+?)\. Communication|Job \S+ aborted: (.*))")


def motion_guard_events(run_dir, chunk_commands):
    """Amendment 5: the benchmark run's own motion_server.log. Each idle-guard stop or aborted job, placed after the delta
    job it follows and mapped to the chunk (chunk_commands: commands per executed chunk, in order). An idle stop with a
    later command reset the impedance reference to the measured pose (motion_server._ensure_context). None = no log."""
    f = Path(str(run_dir)) / "motion_server.log"
    if not f.exists():
        return None
    jobs, ev = 0, []
    for ln in f.read_text(errors="replace").splitlines():
        if JOB_LINE.match(ln):
            jobs += 1
            continue
        m = GUARD_LINE.match(ln)
        if m:
            ev.append({"time": m.group(1), "kind": "idle_stop" if m.group(2) else "job_aborted", "reason": (m.group(2) or m.group(3) or "")[:80], "after_commands": jobs})
    ends, n = [], 0
    for c in chunk_commands:
        n += int(c)
        ends.append(n)
    for e in ev:
        e["after_chunk"] = next((i for i, x in enumerate(ends) if x >= e["after_commands"]), None) if e["after_commands"] else None
        e["later_commands"] = jobs - e["after_commands"]
        e["reference_reset"] = e["kind"] == "idle_stop" and e["later_commands"] > 0
    return {"commands_in_log": jobs, "commands_match_trace": jobs == n, "events": ev, "reference_resets": sum(1 for e in ev if e["reference_reset"])}


def episode_analysis(row, meta, num, olog):
    """One episode's trusted analysis from the scorer row, the trace (observable) and the oracle log (trusted)."""
    dec = [dict(x, p=parse_evidence(x.get("evidence"))) for x in (meta or {}).get("decisions", [])]
    rows = (olog or {}).get("rows", [])
    tcp = [_world(_v(e[:3])) for e in (num or {}).get("obs_eef_pose") or []]
    wr = [_v(w[:3]) for w in (num or {}).get("obs_wrench") or []]
    rt = [_v(r["r_true"]) if "r_true" in r else None for r in rows]
    peg = [_v(r["peg_end"]) if "peg_end" in r else None for r in rows]
    trans, est_err = [], []
    for x in dec:
        p, i = x["p"], x["observation"]
        if not p:
            continue
        for tr in p["tr"]:
            trans.append({"observation": i, "transition": tr})
        if p["r"] is not None and 0 <= i < len(rt) and rt[i] is not None:
            e = _sub(p["r"], rt[i])
            est_err.append({"observation": i, "phase": p["ph"], "src": p["src"], "lateral_mm": round(1e3 * math.hypot(e[0], e[1]), 3), "vertical_mm": round(1e3 * e[2], 3)})

    def at(i):
        return {"lateral_mm": round(1e3 * math.hypot(rt[i][0], rt[i][1]), 3), "height_mm": round(1e3 * rt[i][2], 3)} if 0 <= i < len(rt) and rt[i] is not None else None
    p2 = next((t["observation"] for t in trans if t["transition"].startswith("P1>P2")), None)
    f0 = wr[0] if wr else [0.0, 0.0, 0.0]
    touch_force = next((i for i in range(len(wr)) if _norm(_sub(wr[i], f0)) > 1.0), None)
    touch_geom = next((i for i, r in enumerate(rt) if r is not None and r[2] < 0.0005), None)
    cmds, ch, after = ((num or {}).get(k) or [] for k in ("commands", "command_chunk", "chunk_after_observation"))
    chunks = []
    for c, i in enumerate(after):
        want = [sum(float(r[j]) for r, cc in zip(cmds, ch) if cc == c) for j in range(3)]
        if i + 1 < len(tcp) and _norm(want) > 0.001:
            got = _sub(tcp[i + 1], tcp[i])
            f = _dot(got, want) / _dot(want, want)
            chunks.append({"after_observation": i, "commanded_mm": round(1e3 * _norm(want), 2), "realized_fraction": round(f, 3),
                           "off_axis_mm": round(1e3 * _norm(_sub(got, [f * w for w in want])), 3)})
    drift = [_norm(_sub(_sub(peg[i], tcp[i]), _sub(peg[0], tcp[0]))) for i in range(min(len(peg), len(tcp))) if peg[i] is not None and peg[0] is not None]   # unsynchronized (two instants; plan §12.15)
    prog = [r.get("progress") or {} for r in rows]
    ph_at = {x["observation"]: x["p"]["ph"] for x in dec if x["p"]}
    force_ph = {}
    for i, w in enumerate(wr):
        if i in ph_at:
            force_ph[ph_at[i]] = max(force_ph.get(ph_at[i], 0.0), round(_norm(_sub(w, f0)), 2))
    eng = next((i for i, p in enumerate(prog) if p.get("press_engaged")), None)
    tcd = [(_v(r["tcp"]), _v(r["sim_tcp_world"])) for r in rows if r.get("tcp") is not None and isinstance(r.get("sim_tcp_world"), list) and len(r["sim_tcp_world"]) == 3]
    rf = sorted(c["realized_fraction"] for c in chunks)
    last = parse_evidence(dec[-1]["evidence"]) if dec else None
    faults = sum(1 for r in rows if r.get("oracle_fault")) + sum(1 for r in rows if r.get("frame_check") is False)
    off = row.get("official") or {}
    lab = ("inserted" if row.get("success") else "infrastructure" if faults else "safety_stop" if row.get("ended") == "motion_stopped" else "rejected_action" if row.get("ended") == "rejected_action"
           else "claimed_but_not_inserted" if row.get("ended") == "completed" else "time_or_command_budget" if row.get("ended") in ("time_limit", "command_budget", "compute_budget")
           else "time_or_command_budget" if last and last["why"] in ("time_budget", "command_budget")
           else "insertion_stall" if last and last["why"] == "incomplete_seating"          # insert_f2/1: blocked short of the floor (final_reason keeps it)
           else (last["why"] if last and last["why"] in ("geometry_unavailable", "geometry_lost", "axis_implausible", "search_exhausted", "insertion_stall",
                                                         "prepress_jam", "not_at_rest") else "not_inserted_other"))     # amendment 5: insert_f2/4-N safe stops
    return {"item": row.get("item"), "success": bool(row.get("success")), "category": row.get("category"), "ended": row.get("ended"), "failure_label": lab, "commands": row.get("commands"),
            "wall_s": row.get("wall_s"), "peak_force_band": row.get("peak_force_band"), "official_progress": off.get("progress"), "official_metrics": off.get("metrics"),
            "phases": trans, "final_reason": last["why"] if last else None, "observations": len(rows),
            "alignment_at_p1_exit": at(p2) if p2 is not None else None, "alignment_at_first_touch": at(p2 + 1) if p2 is not None else None,
            "contact_onset_observation": {"force_gt_1N": touch_force, "peg_end_below_rim_plus_0.5mm": touch_geom},
            "commanded_vs_measured": chunks, "peg_in_hand_drift_mm_max": round(1e3 * max(drift), 3) if drift else None,
            "peg_in_hand_drift_reading": "unsynchronized: trace TCP and oracle peg read at different instants; see in_hand_synchronized (amendment 3)",
            "in_hand_synchronized": in_hand(rows),
            "motion_guard": motion_guard_events(off.get("run_dir") or "/nonexistent", [c.get("commands", 0) for c in (meta or {}).get("chunks") or []]),
            "max_depth_mm": round(1e3 * max((float(p.get("insertion_depth_m") or 0) for p in prog), default=0.0), 2), "press_engaged_ever": any(bool(p.get("press_engaged")) for p in prog),
            "search_probes": max((int(m.group(1)) for x in dec for m in [re.search(r"probe(\d+)", x.get("evidence") or "")] if m), default=0),
            "pushes": max((int(m.group(1)) for x in dec for m in [re.search(r"push(\d+)[@:]", x.get("evidence") or "")] if m), default=0),
            "estimate_vs_truth": est_err, "oracle_faults": faults, "oracle_s_mean": round(sum(r.get("oracle_s", 0) for r in rows) / len(rows), 3) if rows else None,
            "oracle_s_max": max((r.get("oracle_s", 0) for r in rows), default=None),
            "peak_tool_force_n": (off.get("metrics") or {}).get("peak_tool_force_n"), "force_change_max_by_phase_n": force_ph,
            "force_series_n": [round(_norm(_sub(w, f0)), 2) for w in wr],
            "press_engaged_first": {"observation": eng, "t_s": rows[eng].get("t"), "phase": ph_at.get(eng)} if eng is not None else None,
            "tracking": {"chunks": len(chunks), "realized_fraction_median": rf[len(rf) // 2] if rf else None, "realized_fraction_min": rf[0] if rf else None,
                         "off_axis_mm_max": max((c["off_axis_mm"] for c in chunks), default=None)},
            "tcp_displacement_disagreement_mm_max": round(1e3 * max(_norm(_sub(_sub(t, tcd[0][0]), _sub(s, tcd[0][1]))) for t, s in tcd), 3) if len(tcd) >= 2 else None,
            "integrity_failures": ((olog or {}).get("integrity") or {}).get("failures"), "integrity_classes": ((olog or {}).get("integrity") or {}).get("classes"),
            "safety_eligible": isinstance(((olog or {}).get("integrity") or {}).get("failures"), list) and not olog["integrity"]["failures"],
            "trace_dropped": (meta or {}).get("dropped") if meta is not None else [{"what": "trace", "why": "no trace file"}],
            "episode_s": (olog or {}).get("episode_s")}


def _dir_bytes(paths):
    return sum(f.stat().st_size for p in paths for f in ([p] if p.is_file() else p.rglob("*") if p.is_dir() else []) if f.is_file())


def analyse(d):
    d = Path(d)
    raw = json.loads((d / "stage_raw.json").read_text())
    st = STAGES[raw["stage"]]
    episodes, cells, storage, leaks = [], {}, [], []
    for label, s in raw["scores"].items():
        rec = json.loads(Path(s["record"]).read_text()) if s.get("record") and Path(s["record"]).exists() else {"items": []}
        k = 0
        for row in rec["items"]:
            item = row["item"]
            tf, nf, of = d / "traces" / label / f"{item}.json", d / "traces" / label / f"{item}.numeric.json.gz", d / "trusted" / "oracle" / label / f"{item}.json"
            meta = json.loads(tf.read_text()) if tf.exists() else None
            num = _gz(nf) if nf.exists() else None
            olog = json.loads(of.read_text()) if of.exists() else None
            ea = episode_analysis(row, meta, num, olog)
            ea["cell"] = s["cell"][0]
            run_dir = Path(str((row.get("official") or {}).get("run_dir") or "/nonexistent"))
            prov = {"kind": REC.DIAGNOSTIC, "tier": raw["tier"], "stage": raw["stage"], "run": raw["run"], "program_sha256": raw["program_sha256"], "controller_sha256": raw["controller_sha256"]}
            observable = {"trace_files": [f.name for f in (tf, nf, d / "traces" / label / f"{item}.frames.npz") if f.exists()], "decisions": (meta or {}).get("decisions"),
                          "observations": (meta or {}).get("observations"), "outcome": row.get("category"), "controller_claim": row.get("ended"),
                          "visibility": "what the controller saw; for tier T1 that includes the delivered oracle, so this record is never promotable"}
            trusted = {"seed": row.get("seed"), "oracle_rows": [{k2: v for k2, v in r.items() if k2 in ("peg_end", "hole_top", "r_true")} for r in (olog or {}).get("rows", [])], "analysis": ea, "scorer_row": row}
            er = REC.build(f"{raw['run']}_{label}_{item}", prov, observable, trusted, also_scan=[num] if num else [])
            sz = REC.write(er, d / "episodes", extra_bytes=_dir_bytes([tf, nf, d / "traces" / label / f"{item}.frames.npz", of, run_dir]))
            storage.append(sz["bytes"])
            if er["leak_hits"]:
                leaks.append({"episode": er["id"], "hits": er["leak_hits"]})
            episodes.append(ea)
            k += int(ea["success"])
        cells[s["cell"][0]] = {"inserted": k, "episodes": len(rec["items"]), "cell": s["cell"], "episodes_started": rec.get("episodes_started"),
                               "infrastructure_error": rec.get("infrastructure_error")}
    n_ins = sum(e["success"] for e in episodes)
    labels = {}
    for e in episodes:
        labels[e["failure_label"]] = labels.get(e["failure_label"], 0) + 1
    infra = sum(1 for e in episodes if e["oracle_faults"])
    missing = [e["item"] for e in episodes if not isinstance(e.get("integrity_failures"), list)]
    rep = {"schema": "m10-d0-stage-report/1", "run": raw["run"], "stage": raw["stage"], "tier": raw["tier"], "episode_backend": raw["episode_backend"], "controller_sha256": raw["controller_sha256"],
           "program_sha256": raw["program_sha256"], "plan_sha256": raw.get("plan_sha256"), "stopped": raw["stopped"], "episodes": len(episodes), "inserted": n_ins, "cells": cells,
           "protocol_sha256": raw.get("protocol_sha256"), "safety_eligible_inserted": sum(1 for e in episodes if e["success"] and e["safety_eligible"]),
           "inserted_reading": "inserted = the official latched verdict; safety_eligible_inserted also requires clean post-episode integrity evidence (amendment 3)",
           "episodes_missing_integrity_evidence": missing, "trace_dropped": {e["item"]: e["trace_dropped"] for e in episodes if e["trace_dropped"]},
           "failure_labels": labels, "episodes_with_oracle_faults": infra, "episodes_with_integrity_failures": sum(1 for e in episodes if e.get("integrity_failures")),
           "storage": {"max_bytes": max(storage, default=0), "per_episode_bytes": storage, "over_ceiling": sum(1 for b in storage if b > REC.EPISODE_CEILING_BYTES),
                       "cap_bytes": int(round(float(raw["budget"].get("storage_gb", 0)) * 1e9)), "run_total_bytes_after_analysis": None},
           "observable_leak_hits": leaks, "leak_hits_reading": ("expected for T1: the controller-visible part contains the delivered oracle; the record is diagnostic and never promotable"
                                                                 if raw["tier"] == "T1" else "VD0: hits are coincidences of sensor estimates with truth or round numbers unless a trusted NAME appears"),
           "per_episode": episodes, "meter_total": raw["meter_total"],
           "note": "the verdict is the simulator's latched success test; controller completion is not success; counts on these seeds only"}
    if raw["stage"] == "test_t1":
        rep["disposition"] = disposition(n_ins, len(episodes), "oracle faults" if infra >= 2 or raw["stopped"] != "all cells ran" else "integrity evidence missing" if missing else None)
    if raw["stage"] == "d1_sweep":
        rep["expansion_cells"] = expansion({c: v["inserted"] for c, v in cells.items()})
    (d / "stage_report.json").write_text(json.dumps(rep, indent=1, default=str) + "\n")
    rep["storage"]["run_total_bytes_after_analysis"] = _dir_bytes([d, *map(Path, raw.get("benchmark_run_dirs") or [])])     # the report's own bytes included (rewritten once)
    (d / "stage_report.json").write_text(json.dumps(rep, indent=1, default=str) + "\n")
    return rep


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["prepare"]:
        print(json.dumps(prepare(), indent=1))
    elif a[:1] == ["run"] and len(a) == 3:
        run(a[1], a[2])
    elif a[:1] == ["freeze-plan"] and len(a) == 3:
        print(json.dumps(freeze_plan(a[1], a[2]), indent=1))
    elif a[:1] == ["freeze"] and len(a) >= 2:
        freeze(a[1:])
    elif a[:1] == ["freeze2"] and len(a) == 3:
        print(json.dumps(freeze2(a[1], a[2]), indent=1))
    elif a[:1] == ["freeze3"] and len(a) == 3:
        print(json.dumps(freeze3(a[1], a[2]), indent=1))
    elif a[:1] == ["analyse"] and len(a) == 2:
        print(json.dumps({k: v for k, v in analyse(OUT / a[1]).items() if k != "per_episode"}, indent=1, default=str))
    else:
        sys.exit(__doc__)
