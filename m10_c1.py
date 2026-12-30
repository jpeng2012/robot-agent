#!/usr/bin/env python3
"""SCALE001-M10 C1 runner (plan section 12.20; user turn 15): deployable experience collection and nominal qualification of
the frozen baseline controller insert_f2/5-N under the C1 deployable host (m10_c1_host.py). PREPARED; NOTHING IS RUN
without a stage's own written authorization record.

  c1_collect12  12 episodes on fresh practice seeds (70000-70999): 6 nominal + 6 moderately nonideal, pre-registered by
                parameter region and seed order (c1/c1_seed_regions.json). Produces m10-experience/1 records (deployable
                provenance) for agent consumption. Stop rule: if the 12 do not contain both a successful insertion and
                a safe failure, the stage reports and stops; it is never extended automatically.
  c1_collect8   (user turn 17) 8 episodes on the prospectively defined challenge region of the practice block
                (c1/c1_challenge_region.json) under the supervised host (m10_c1_supervise.py); its own freeze record
                (c1_collect8_freeze.json); same stop rule; never extended. Qualification is not transferred to this host.
  c1_requal20   (user turn 18 C) nominal requalification of the same baseline under the supervised host: 20 prospective
                nominal seeds of the fresh block 73000-73999 (c1/c1_requal_seeds.json), own freeze record, the same gate.
                It does not validate the backstops' motion paths, which a nominal run normally never exercises.
  c1_qual20     the independent nominal qualification: 20 nominal seeds of 71000-71999, run once, gate >= 18/20 inserted
                with no safety failure (plan section 12.5, unchanged). Its records are never experiences.
  c1_acq1       (plan section 12.21) the paid acquisition session (m10_acq.Session): each admitted candidate runs the same
                6 adaptation seeds (c1_adaptation_seeds_v2.json, turn 18 B) as its own sub-run under the C1 host; its episodes
                become experiences with the candidate's provenance. Needs c1_acq1_authorization.json (run-acq).
  c1_eval12     baseline vs one adapted candidate on 6 generalization seeds, ABBA over two 3-seed blocks; counts only
                (exploratory). Needs c1_eval12_authorization.json naming the candidate (run-eval).

The D0 runner (m10_d0.py), its frozen plan and amendments are not used or changed. $0 API, no model call.

  .venv/bin/python m10_c1.py prepare                          CPU: write the C1 protocol files from c1_seed_regions.json
  .venv/bin/python m10_c1.py freeze-baseline <by> <decision>  CPU; on the user's written decision only; never rewritten
  .venv/bin/python m10_c1.py stage-freeze <stage> <by> <decision>  CPU; on the user's written instruction only; never rewritten
  .venv/bin/python m10_c1.py request <stage>                  CPU: the exact resource request of a stage
  .venv/bin/python m10_c1.py run <stage> <run>                needs the stage's authorization record; refuses otherwise
  .venv/bin/python m10_c1.py build <run>                      CPU: experiences + validation + the stop rule (collection)
  .venv/bin/python m10_c1.py export-check <run>               CPU: trusted re-check before anything is shown to an agent
  .venv/bin/python m10_c1.py adapt-seeds <collection> <by>    CPU, once: the c1_acq1 adaptation seeds by the pre-registered rule
  .venv/bin/python m10_c1.py adapt-seeds-v2 <c1>,<c2> <by>   CPU, once: freeze the approved v2 set after its eligibility check
  .venv/bin/python m10_c1.py acq-request                      CPU: the exact c1_acq1 request
  .venv/bin/python m10_c1.py launch-manifest <c1>,<c2>        CPU: every hash a c1_acq1 authorization must carry
  .venv/bin/python m10_c1.py accept-certificate <by> <decision>  CPU, once; on the user's written acceptance only
  .venv/bin/python m10_c1.py run-acq <run> <collection>       PAID; needs c1_acq1_authorization.json; launch only via the key wrapper
  .venv/bin/python m10_c1.py run-eval <run> <candidate.py>    needs c1_eval12_authorization.json naming the candidate sha"""
import json
import subprocess
import sys
import time
from pathlib import Path

import m8_boundary as B
import m8_insert as IN
import m8_meter as MT
import m8_real as R
import m10_acq_admit as AD
import m10_experience as X
import m10_export_policy as P

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "docs/scale001/m10/c1"
OUT = R.OUT.parent / "m10c1"
HOST_FILE = ROOT / "m10_c1_host.py"
SUPERVISE_FILE = ROOT / "m10_c1_supervise.py"                              # trusted host backstops (stall termination, safe unloading)
CONTROLLER = ROOT / "insert_f2.py"
REGIONS = DOCS / "c1_seed_regions.json"
FREEZE = DOCS / "baseline_freeze.json"
CHALLENGE = DOCS / "c1_challenge_region.json"
REQUAL_SEEDS = DOCS / "c1_requal_seeds.json"
STAGE_FREEZES = {"c1_collect8": DOCS / "c1_collect8_freeze.json", "c1_requal20": DOCS / "c1_requal20_freeze.json"}   # stages after the baseline freeze
SEED_RECORDS = {"c1_collect8": ("challenge_record_sha256", CHALLENGE), "c1_requal20": ("seed_record_sha256", REQUAL_SEEDS)}
ROLE = "c1_deployable"
PLACEHOLDER = list(range(69990, 70000))                                    # checked, spent block; fills partitions no C1 host serves
ADAPT_SEEDS = DOCS / "c1_adaptation_seeds.json"                            # v1 (turn 16 rule), kept as history
ADAPT_SEEDS_V2 = DOCS / "c1_adaptation_seeds_v2.json"                      # user turn 18 B: the approved set, used by c1_acq1
ADAPT_V2 = [70014, 70031, 70035, 70041, 70058, 70082]
PROTOCOLS = {"collect": DOCS / "m10_c1_collect_protocol.json", "qual": DOCS / "m10_c1_qual_protocol.json", "acq": DOCS / "m10_c1_acq_protocol.json",
             "eval_a": DOCS / "m10_c1_eval_a_protocol.json", "eval_b": DOCS / "m10_c1_eval_b_protocol.json", "collect8": DOCS / "m10_c1_collect8_protocol.json",
             "requal": DOCS / "m10_c1_requal_protocol.json", "acq_v2": DOCS / "m10_c1_acq_v2_protocol.json"}
PROTOCOL_DATES = {"collect": "2026-12-08", "qual": "2026-12-08"}                # later protocols: 2026-12-09
STAGES = {
    "c1_collect12": {"protocol": "collect", "partition": "acquisition_practice", "episodes": 12, "experience": True, "stop_rule": True},
    "c1_collect8": {"protocol": "collect8", "partition": "acquisition_practice", "episodes": 8, "experience": True, "stop_rule": True},
    "c1_qual20": {"protocol": "qual", "partition": "independent_evaluation", "episodes": 20, "experience": False, "gate": 18},
    "c1_requal20": {"protocol": "requal", "partition": "independent_evaluation", "episodes": 20, "experience": False, "gate": 18},
    # c1_acq1: up to 4 admitted candidates x 6 adaptation episodes, each candidate its own sub-run (m10_acq.Session drives it)
    "c1_acq1": {"protocol": "acq_v2", "partition": "acquisition_practice", "episodes": 24, "per_candidate": 6, "candidates": 4, "experience": True},
    # c1_eval12: baseline A and adapted B, ABBA over two pre-registered 3-seed blocks: A on block a, B on a, B on b, A on b
    "c1_eval12": {"protocol": "eval_a", "blocks": ("eval_a", "eval_b"), "partition": "independent_evaluation", "episodes": 12, "experience": False},
}
PLANNED_STAGES = ["c1_collect12", "c1_qual20", "c1_acq1", "c1_eval12"]    # the baseline freeze admits these
# storage (bytes): the D0 per-episode hard bound (m10_d0.EPISODE_HARD_BYTES 8.6 MB) without its 0.3 MB oracle log, plus a
# 0.05 MB C1 episode log; per finished episode a 0.3 MB record reserve; 1.0 MB finalization; 0.1 MB stage files; and for
# the collection the experience build after the episodes (frames copy at most the trace's 5.05 MB bound + 0.3 MB record).
EPISODE_HARD_BYTES = 8_350_000
STORAGE = {"episode_worst_bytes": EPISODE_HARD_BYTES, "record_reserve_bytes": 300_000, "after_bytes": 1_000_000}
STAGE_FILES_BYTES = 100_000
EXPERIENCE_EPISODE_BYTES = 5_350_000
TRACE_LIMITS = {"keyframe_observations": [0, 16], "episode_bytes": 5_000_000, "disk_margin_gb": 20.0}    # + up to 4 phase-event keyframes and the last observation
TRACE_DIR_EPISODE_BYTES = 2_000_000
GPU_H_EPISODE = round(IN.EPISODE_RESERVE_S / 3600, 6)
SOFT_FORCE_CAP_N = 18.0                                                   # the baseline's highest soft-force request; enforced by the C1 host
PROJECT = {"ceiling_bytes": 45_000_000_000, "peak_bytes": 500_000_000, "free_margin_bytes": 20_000_000_000}


def _sha(p):
    return R._sha(Path(p))


# ------------------------------------------------------------------ protocols (CPU)
def protocol_doc(name):
    lists = json.loads(REGIONS.read_text())["lists"]
    ev = sorted(lists["evaluation_moderate"] + lists["evaluation_nominal"])       # s1..s6 in seed order; block a = s1-s3, block b = s4-s6
    main = {"collect": lambda: sorted(lists["collection_nominal"] + lists["collection_moderate"]), "qual": lambda: list(lists["qualification"]),
            "acq": lambda: json.loads(ADAPT_SEEDS.read_text())["seeds"], "acq_v2": lambda: json.loads(ADAPT_SEEDS_V2.read_text())["seeds"], "eval_a": lambda: ev[:3], "eval_b": lambda: ev[3:],
            "collect8": lambda: json.loads(CHALLENGE.read_text())["seeds"], "requal": lambda: json.loads(REQUAL_SEEDS.read_text())["seeds"]}[name]()
    served = "acquisition_practice" if name in ("collect", "acq", "acq_v2", "collect8") else "independent_evaluation"
    rest = [p for p in IN.PARTITIONS if p != served]
    parts = {served: main, **{p: PLACEHOLDER[i * 3:(i + 1) * 3] for i, p in enumerate(rest)}}
    return {"id": f"SCALE001-M10 C1 {name} protocol (deployable; seeds never served to an agent)", "m10_role": ROLE, "task": IN.TASK_ID, "date": PROTOCOL_DATES.get(name, "2026-12-09"),
            "partitions": {p: {"seeds": parts[p]} for p in IN.PARTITIONS},
            "regions_record_sha256": _sha(REGIONS), **({"challenge_record_sha256": _sha(CHALLENGE)} if name == "collect8" else {}),
            **({"seed_record_sha256": _sha(REQUAL_SEEDS), "block_check": "docs/scale001/m10/f2/seed_disjointness_check_4.json"} if name == "requal" else {}),
            "note": "c1 blocks checked by docs/scale001/m10/f2/seed_disjointness_check_3.json; selection by parameter region and seed order only (c1_seed_regions.py); "
                    "only the served partition is used; the others hold never-served placeholders"}


def prepare():
    for name, p in PROTOCOLS.items():
        if (name == "acq" and not ADAPT_SEEDS.exists()) or (name == "acq_v2" and not ADAPT_SEEDS_V2.exists()):
            continue                                                       # written after the collection review (adapt-seeds)
        doc = protocol_doc(name)
        if p.exists() and json.loads(p.read_text()) != doc:
            sys.exit(f"{p.name} exists with other content; a protocol is never rewritten")
        p.write_text(json.dumps(doc, indent=1) + "\n")
        IN.protocol(p)
    return {k: _sha(p) for k, p in PROTOCOLS.items() if p.exists()}


# ------------------------------------------------------------------ baseline freeze (the user's written decision)
def freeze_baseline(decided_by, decision):
    if FREEZE.exists():
        sys.exit("the C1 baseline freeze record exists; it is never rewritten")
    if "user" not in str(decided_by) or not str(decision).strip():
        sys.exit("name the user's decision")
    FREEZE.write_text(json.dumps({"id": "SCALE001-M10 C1 baseline freeze", "controller_sha256": _sha(CONTROLLER), "controller_version": controller_version(),
                                  "admits": PLANNED_STAGES, "qualification_transfer": None, "decided_by": decided_by, "decision": decision,
                                  "modification_boundaries": "docs/scale001/m10/c1/modification_boundaries.json",
                                  "t": round(time.time(), 1)}, indent=1) + "\n")
    return {"baseline_freeze_sha256": _sha(FREEZE)}


def controller_version(path=CONTROLLER):
    import re
    m = re.search(r'^VERSION = "([^"]+)"', Path(path).read_text(), re.M)
    return m.group(1) if m else None


# ------------------------------------------------------------------ resources and gate (CPU)
ACQ_SESSION_BYTES = 5_000_000                                               # journal, candidate sources, admission work (about 42 kB per check)


def _calls(stage):
    """Host sessions of a stage: one; one per candidate (c1_acq1); controller x block (c1_eval12)."""
    st = STAGES[stage]
    return 2 * len(st["blocks"]) if st.get("blocks") else st.get("candidates", 1)


def storage_cap_bytes(stage):
    st, n = STAGES[stage], STAGES[stage]["episodes"]
    return (n * (EPISODE_HARD_BYTES + STORAGE["record_reserve_bytes"]) + _calls(stage) * (STORAGE["after_bytes"] + STAGE_FILES_BYTES)
            + (n * EXPERIENCE_EPISODE_BYTES if st["experience"] else 0) + (ACQ_SESSION_BYTES if stage == "c1_acq1" else 0))


def request(stage):
    st, n = STAGES[stage], STAGES[stage]["episodes"]
    cap = storage_cap_bytes(stage)
    return {"stage": stage, "simulator_runs_cap": n, "gpu_h_cap": round(n * GPU_H_EPISODE, 6), "storage_gb_cap": round(cap / 1e9, 6), "storage_cap_bytes": cap, "api_usd_cap": 0.0,
            "model_calls": 0, "training": False, **({"blocks": list(st["blocks"])} if st.get("blocks") else {}),
            "storage_breakdown_bytes": {"episodes_at_hard_bound": n * EPISODE_HARD_BYTES, "record_reserve": n * STORAGE["record_reserve_bytes"],
                                        "finalization": _calls(stage) * STORAGE["after_bytes"], "stage_files": _calls(stage) * STAGE_FILES_BYTES,
                                        "experience_build": n * EXPERIENCE_EPISODE_BYTES if st["experience"] else 0,
                                        **({"acquisition_session_files": ACQ_SESSION_BYTES} if stage == "c1_acq1" else {})},
            "per_episode_hard_bound_bytes": {"trace_uncompressed_limit": 5_050_000, "trace_meta": 110_000, "benchmark_run_folder": 2_060_000, "work_files": 1_000_000,
                                             "c1_episode_log": 50_000, "slack": EPISODE_HARD_BYTES - 8_270_000},
            "gpu_rule": f"{n} x the frozen per-episode reservation {GPU_H_EPISODE} GPU-h (wall limit + start + calibration + stop ceilings)",
            "expected_use": {"gpu_h": round(n * 0.0197, 3), "storage_mb": round(n * (1.8 + 0.42 + (1.5 if st["experience"] else 0)), 1),
                             "basis": "m10d0_vd0diag4: 0.0789 GPU-h and 1.3-1.8 MB per 4 episodes' traces; 0.42 MB benchmark run folder per episode"}}


def authorization_refusal(stage, run_name, a):
    st, need = STAGES[stage], request(stage)
    if not a:
        return ["no authorization record"]
    bad = [k for k in ("simulator_runs_cap", "gpu_h_cap", "storage_gb_cap", "api_usd_cap") if not isinstance(a.get(k), (int, float)) or abs(float(a[k]) - need[k]) > 1e-9]
    bad += [k for k, v in (("stage", stage), ("partition", st["partition"]), ("run", run_name), ("protocol_sha256", protocol_shas(stage)),
                           ("freeze_sha256", _sha(FREEZE) if FREEZE.exists() else None), ("controller_sha256", _sha(CONTROLLER)), ("host_sha256", _sha(HOST_FILE)),
                           ("experience_module_sha256", _sha(ROOT / "m10_experience.py")), ("supervise_module_sha256", _sha(SUPERVISE_FILE)),
                           *((("stage_freeze_sha256", _sha(STAGE_FREEZES[stage]) if STAGE_FREEZES[stage].exists() else None),) if stage in STAGE_FREEZES else ())) if a.get(k) != v]
    if a.get("authorized") is not True or "user" not in str(a.get("authorized_by", "")) or a.get("model_calls") != 0 or a.get("training") is not False:
        bad.append("authorized, authorized_by, model_calls, training")
    return bad


def protocol_shas(stage):
    """The protocol hash a stage's authorization names: one file, or {block: sha} for a blocked stage."""
    st = STAGES[stage]
    if st.get("blocks"):
        return {b: _sha(PROTOCOLS[b]) if PROTOCOLS[b].exists() else None for b in st["blocks"]}
    return _sha(PROTOCOLS[st["protocol"]]) if PROTOCOLS[st["protocol"]].exists() else None


def prerequisites(stage):
    bad = []
    fr = json.loads(FREEZE.read_text()) if FREEZE.exists() else None
    if not fr or fr.get("controller_sha256") != _sha(CONTROLLER) or fr.get("qualification_transfer") is not None:
        bad.append("no C1 baseline freeze of this controller")
    elif stage not in (fr.get("admits") or []) and (stage not in STAGE_FREEZES or stage_freeze_refusal(stage)):
        bad.append("no C1 baseline freeze of this controller that admits this stage" + (f" ({'; '.join(stage_freeze_refusal(stage))})" if stage in STAGE_FREEZES else ""))
    need = STAGES[stage].get("blocks") or (STAGES[stage]["protocol"],)
    for k in need:
        if not PROTOCOLS[k].exists():
            bad.append(f"{PROTOCOLS[k].name} missing (m10_c1.py prepare)")
    if any(PROTOCOLS[k].exists() and json.loads(PROTOCOLS[k].read_text()) != protocol_doc(k) for k in PROTOCOLS
           if (k != "acq" or ADAPT_SEEDS.exists()) and (k != "acq_v2" or ADAPT_SEEDS_V2.exists()) and (k != "collect8" or CHALLENGE.exists()) and (k != "requal" or REQUAL_SEEDS.exists())):
        bad.append("a C1 protocol file differs from the regions record")
    return bad


def stage_freeze(stage, decided_by, decision):
    """CPU, once, on the user's written instruction (turn 17): freezes a post-baseline stage before it launches: the exact
    seed list, parameter region, controller, host and supervise module, resource reservation and the qualification status."""
    f = STAGE_FREEZES[stage]
    if f.exists():
        sys.exit(f"{f.name} exists; it is never rewritten")
    if "user" not in str(decided_by) or not str(decision).strip():
        sys.exit("name the user's decision")
    st = STAGES[stage]
    key, rf = SEED_RECORDS[stage]
    ch = json.loads(rf.read_text())
    f.write_text(json.dumps({"id": f"SCALE001-M10 C1 {stage} freeze", "stage": stage, "seeds": json.loads(PROTOCOLS[st["protocol"]].read_text())["partitions"][st["partition"]]["seeds"],
                             "parameter_region": ch["regions"] if stage == "c1_collect8" else ch["region"], key: _sha(rf), "protocol_sha256": protocol_shas(stage),
                             "controller_sha256": _sha(CONTROLLER), "controller_version": controller_version(), "baseline_freeze_sha256": _sha(FREEZE),
                             "host_sha256": _sha(HOST_FILE), "supervise_module_sha256": _sha(SUPERVISE_FILE), "experience_module_sha256": _sha(ROOT / "m10_experience.py"),
                             "reservation": request(stage),
                             "qualification_transfer": None,
                             "qualification_note": QUAL_NOTES[stage],
                             "decided_by": decided_by, "decision": decision, "t": round(time.time(), 1)}, indent=1) + "\n")
    return {"stage_freeze_sha256": _sha(f)}


QUAL_NOTES = {
    "c1_collect8": "c1_qual20 (PASS 20/20) qualified insert_f2/5-N under host a26d54778b2eb5d485977356e00b1febd96fc58c25cffe69e17ec21b0d93c7e6 only. "
                   "This host adds trusted stall termination and safe unloading (replay-compatible: host_backstop_compatibility.json); the qualification is not transferred.",
    "c1_requal20": "Requalification of insert_f2/5-N under the supervised host (stall termination, safe unloading) on 20 fresh nominal seeds; c1_qual20 (old host) is not "
                   "reused as evidence. A pass qualifies the baseline under this host only; it does not validate the backstops' motion paths, which nominal episodes "
                   "normally never exercise (they stay validated on the CPU plant and by replay only)."}


def stage_freeze_refusal(stage):
    f = STAGE_FREEZES[stage]
    if not f.exists():
        return [f"{f.name} missing"]
    fr, st = json.loads(f.read_text()), STAGES[stage]
    key, rf = SEED_RECORDS[stage]
    want = {"stage": stage, "controller_sha256": _sha(CONTROLLER), "baseline_freeze_sha256": _sha(FREEZE) if FREEZE.exists() else None, "host_sha256": _sha(HOST_FILE),
            "supervise_module_sha256": _sha(SUPERVISE_FILE), "experience_module_sha256": _sha(ROOT / "m10_experience.py"), "protocol_sha256": protocol_shas(stage),
            key: _sha(rf), "reservation": request(stage), "qualification_transfer": None,
            "seeds": json.loads(PROTOCOLS[st["protocol"]].read_text())["partitions"][st["partition"]]["seeds"] if PROTOCOLS[st["protocol"]].exists() else None}
    return [f"stage freeze {k} differs" for k, v in want.items() if fr.get(k) != v] + ([] if "user" in str(fr.get("decided_by", "")) else ["stage freeze decided_by"])


# ------------------------------------------------------------------ execution
class C1Host(IN.ToolHost):
    """m10_c1_host.py with an allowlisted environment: the frozen host, the M9 recorder, the safety proxy; no oracle."""

    def __init__(self, partition, records, evidence, traces, cfg, proto, label, n_episodes, episode="official"):
        ev, tr = Path(evidence).resolve(), Path(traces).resolve()
        if tr == ev or ev in tr.parents or tr in ev.parents:
            raise B.BoundaryError("traces: must not share a path with the evidence directory")
        lim = {**TRACE_LIMITS, "directory_bytes": int(n_episodes * TRACE_DIR_EPISODE_BYTES + TRACE_LIMITS["episode_bytes"])}
        env = {**B.scrub_env(), "M8_INSERT_PARTITION": partition, "M8_INSERT_RECORDS": str(records), "M8_INSERT_EVIDENCE": str(evidence), "M8_INSERT_EPISODE": episode,
               "M8_INSERT_PROTOCOL": str(proto), "M8_INSERT_LABEL": label, "M9_TRACE_DIR": str(traces), "M9_TRACE_LIMITS": json.dumps(lim), "M10_C1_CONFIG": json.dumps(cfg)}
        self.partition, self.episode = partition, episode
        self.p = subprocess.Popen([str(IN.M3.POLICY_PY), str(HOST_FILE)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env, cwd=str(ROOT))


def _dir_bytes(paths):
    return sum(f.stat().st_size for p in paths for f in ([p] if p.is_file() else p.rglob("*") if p.is_dir() else []) if f.is_file())


def execute(d, stage, budget, proto_path=None, episode="official", integrity_override=None, project=None, program_src=None, label=None):
    """program_src: the source to run (an admitted candidate, VERSION already renamed); default the frozen baseline."""
    st, d = STAGES[stage], Path(d)
    (d / "program").mkdir(parents=True)
    (d / "evidence" / st["partition"]).mkdir(parents=True)
    prog = d / "program" / "insert_f2.py"
    prog.write_bytes(CONTROLLER.read_bytes() if program_src is None else program_src.encode())
    proto = IN.protocol(proto_path or PROTOCOLS[st["protocol"]])
    items = IN.items(st["partition"], proto)
    meter = MT.Meter(d / "meter.jsonl", {k: v for k, v in budget.items() if k != "storage_gb"}, disk_paths=[d])
    label = label or f"{stage}_base"
    storage = {**STORAGE, "cap_bytes": int(round(float(budget["storage_gb"]) * 1e9)) - (len(items) * EXPERIENCE_EPISODE_BYTES if st["experience"] else 0),
               "root": str(d), "prior_run_dirs": [], "prior_episodes": 0}
    cfg = {"partition": st["partition"], "program_sha256": _sha(prog), "soft_force_cap_n": SOFT_FORCE_CAP_N, "episode_log_dir": str(d / "trusted" / "episodes"), "halt_file": str(d / "trusted" / "HALT.json"),
           "storage": storage, **({"project": project} if project else {}), **({"integrity_override": integrity_override} if integrity_override else {})}
    t = time.time()
    host = C1Host(st["partition"], d / "records", d / "evidence" / st["partition"], d / "traces", cfg, proto["path"], label, len(items), episode=episode)
    h = R.MeteredHost(host, meter, f"m10 c1 {stage}", len(items), IN.EPISODE_RESERVE_S)
    try:
        r = h("score", program=str(prog), label=label)
    finally:
        h.close()
    rows = json.loads(Path(r["record"]).read_text())["items"] if r.get("record") and Path(r["record"]).exists() else []
    hf = d / "trusted" / "HALT.json"
    out = {"run": d.name, "stage": stage, "episode_backend": episode, "authorized_by": budget["authorized_by"], "budget": budget, "protocol_sha256": proto["sha256"],
           "controller_sha256": _sha(prog), "baseline_controller_sha256": _sha(CONTROLLER), "controller_version": controller_version(prog), "program_sha256": _sha(prog), "host_sha256": _sha(HOST_FILE), "experience_module_sha256": _sha(ROOT / "m10_experience.py"),
           "supervise_module_sha256": _sha(SUPERVISE_FILE), "label": label, "score": r, "episodes_scored": len(rows), "halt": hf.read_text() if hf.exists() else None,
           "stopped": ("halt: " + hf.read_text()[-300:]) if hf.exists() else (f"stopped: {r.get('detail') or r.get('host_error')}" if r.get("result") is None else "all episodes ran"),
           "benchmark_run_dirs": [str((x.get("official") or {}).get("run_dir")) for x in rows if (x.get("official") or {}).get("run_dir")],
           "trace_limits": TRACE_LIMITS, "storage_rule": STORAGE, "meter_total": meter.since(0), "wall_s": round(time.time() - t, 1)}
    (d / "stage_raw.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    return out


def build(d):
    """After a collection stage (CPU, trusted): one experience per scored episode, checked by the provenance export
    policy (m10_export_policy); the hash manifest; the stop rule. Qualification runs are never built."""
    d = Path(d)
    raw = json.loads((d / "stage_raw.json").read_text())
    st = STAGES[raw["stage"]]
    if not st["experience"]:
        sys.exit("only a collection stage produces experiences")
    rows = json.loads(Path(raw["score"]["record"]).read_text())["items"]
    prov = P.provenance_of(d, raw)
    root = d / "experience"
    root.mkdir()
    eps, ik, vals = [], ik_validity(rows), {}
    for r in rows:
        log_f = d / "trusted" / "episodes" / raw["label"] / f"{r['item']}.json"
        elog = json.loads(log_f.read_text()) if log_f.exists() else None
        eid = X.build(raw["run"], raw["label"], r["item"], d / "traces" / raw["label"], r, elog, prov, root)
        off = r.get("official") or {}
        tf = Path(str(off.get("run_dir") or "/nonexistent")) / "task.json"
        task = json.loads(tf.read_text()) if tf.is_file() else None
        vals[eid] = X.trusted_values(r.get("seed"), task, off)
        region_valid = ik.get(r["item"]) is None                            # the seed's region label assumed the first IK attempt
        rec = json.loads((root / eid / "record.json").read_text())
        eps.append({"id": eid, "item": r["item"], "inserted": rec["outcome"]["inserted"], "end_reason": rec["outcome"]["end_reason"], "safety_eligible": rec["outcome"]["safety_eligible"],
                    "trusted_values_checked": task is not None, "region_label_valid": region_valid})
    man = X.write_manifest(root)
    # provenance policy (m10_export_policy, user turn 18 A): the run's own stage and controller; allowlisting is export_check's
    chk = P.check_run(d, export_requirements(), stages=[raw["stage"]], controllers=[raw["controller_sha256"]], values=vals, experiences=eps)
    for e in eps:
        e.update(exportable=e["id"] in chk["exportable"], refusals=chk["records"][e["id"]],
                 value_warnings=chk["warnings"].get(e["id"], []) + ([] if e["trusted_values_checked"] else ["value diagnostic incomplete: trusted task parameters unavailable"]))
    ok = [e for e in eps if e["exportable"] and e["safety_eligible"]]
    succ, safe_fail = [e for e in ok if e["inserted"]], [e for e in ok if not e["inserted"]]
    rule = ("not applicable (adaptation episodes)" if not st.get("stop_rule") else "both present: collection complete" if succ and safe_fail
            else "STOP AND REPORT: the collection lacks " + ("successful" if not succ else "safely failed") + " experiences; it is not extended")
    rep = {"schema": "m10-c1-collection-report/1", "export_policy": P.VERSION, "stage_refusals": chk["stage"], "run": raw["run"], "stage": raw["stage"], "stopped": raw["stopped"],
           "episodes": len(rows), "experiences": eps,
           "exportable_safe": len(ok), "successful": len(succ), "safe_failures": len(safe_fail), "end_reasons": {e["end_reason"]: sum(1 for x in safe_fail if x["end_reason"] == e["end_reason"]) for e in safe_fail},
           "stop_rule": rule, "manifest_sha256": man, "storage_bytes_after_build": _dir_bytes([d])}
    (d / "collection_report.json").write_text(json.dumps(rep, indent=1) + "\n")
    return rep


BENCH_PY = ROOT.parent / "external/scale001/m5/Contact-Harness/contact4/.venv/bin/python"


def ik_validity(rows):
    """Trusted, CPU (plan section 12.5): {item: None if the seed's offline parameters held (first IK attempt accepted),
    else the reason}. Runs docs/scale001/m10/c1/c1_ik_check.py with the benchmark interpreter."""
    args = [[r["item"], r.get("seed"), str(Path(str((r.get("official") or {}).get("run_dir") or "/nonexistent")) / "task.json")] for r in rows]
    p = subprocess.run([str(BENCH_PY), "-I", str(DOCS / "c1_ik_check.py"), json.dumps(args)], capture_output=True, text=True, timeout=300)
    got = json.loads(p.stdout) if p.returncode == 0 else {}
    return {r["item"]: got.get(r["item"], "IK check did not run") for r in rows}


def qualification(d):
    """After c1_qual20 (CPU, trusted): the frozen gate (plan section 12.5): pass >= 18/20 inserted with no safety failure
    and no refused chunk; <= 13 fail; 14-17 inconclusive; fewer than 20 valid episodes (IK exclusions, halt) inconclusive,
    never replaced. A safety failure is a fail whatever the count."""
    d = Path(d)
    raw = json.loads((d / "stage_raw.json").read_text())
    if raw["stage"] not in ("c1_qual20", "c1_requal20"):
        sys.exit("only c1_qual20 and c1_requal20 have a qualification disposition")
    rows = json.loads(Path(raw["score"]["record"]).read_text())["items"]
    ik = ik_validity(rows)
    eps = []
    for r in rows:
        log_f = d / "trusted" / "episodes" / raw["label"] / f"{r['item']}.json"
        elog = json.loads(log_f.read_text()) if log_f.exists() else None
        meta_f = d / "traces" / raw["label"] / f"{r['item']}.json"
        chunks = (json.loads(meta_f.read_text()).get("chunks") or []) if meta_f.exists() else []
        refused = sum(1 for c in chunks if (X.sanitize_chunk(c.get("status"), c.get("reason")) or {}).get("type") == "command_refused")
        safety = elog is None or "safety" in elog["integrity"]["classes"]
        hs = (elog or {}).get("host_supervision") or {}                    # supervised host only: reported, the gate is unchanged
        eps.append({"item": r["item"], "inserted": bool(r.get("success")), "ik_invalid": ik[r["item"]], "safety_failure": safety, "refused_chunks": refused,
                    "host_stall_termination": hs.get("stall_termination") is not None, "host_unload_performed": bool((hs.get("unload") or {}).get("performed"))})
    valid = [e for e in eps if not e["ik_invalid"]]
    ins = sum(e["inserted"] for e in valid)
    if any(e["safety_failure"] or e["refused_chunks"] for e in eps):
        disp = "fail (safety failure or refused chunk)"
    elif len(valid) < 20:
        disp = f"inconclusive ({len(valid)} valid episodes; no replacement)"
    else:
        disp = "pass" if ins >= 18 else "fail" if ins <= 13 else "inconclusive"
    rep = {"schema": "m10-c1-qualification/1", "run": raw["run"], "stage": raw["stage"], "controller_sha256": raw["controller_sha256"], "host_sha256": raw["host_sha256"],
           "supervise_module_sha256": raw.get("supervise_module_sha256"), "stopped": raw["stopped"], "episodes": eps,
           "valid": len(valid), "inserted_valid": ins, "disposition": disp, "region": "nominal only (hand_xy, yaw, peg_x, peg_z <= 0.5)"}
    (d / "qualification_report.json").write_text(json.dumps(rep, indent=1) + "\n")
    return rep


EXPORT_REQ = DOCS / "agent_export_requirements.json"
# ------------------------------------------------------------------ host compatibility certificate (user turn 20 E)
REQUAL_RUN = "m10c1_requal20"
REQUAL_RESULTS = DOCS / "c1_requal20_results.json"
CERT_EVIDENCE = DOCS / "host_safety_compatibility_v2.json"
CERT_PROPOSAL = DOCS / "c1_host_compatibility_certificate_proposal.json"
CERT = DOCS / "c1_host_compatibility_certificate.json"                    # exists only after the user's written acceptance


def requalification():
    """The supervised-host qualification on record: (report dict or None, sha256 of the report file or None)."""
    f = OUT / REQUAL_RUN / "qualification_report.json"
    return (json.loads(f.read_text()), _sha(f)) if f.is_file() else (None, None)


def certificate_fields():
    """What a certificate must state for the current files: the qualified pair it starts from, the pair it certifies, and
    the evidence. A qualification is never transferred silently: without an accepted certificate with exactly these
    fields the changed host is not an approved host and c1_acq1 cannot launch."""
    q, qs = requalification()
    return {"qualified": {"run": REQUAL_RUN, "report_sha256": qs, "host_sha256": (q or {}).get("host_sha256"), "supervise_module_sha256": (q or {}).get("supervise_module_sha256"),
                          "controller_sha256": (q or {}).get("controller_sha256"), "disposition": (q or {}).get("disposition")},
            "certified": {"host_sha256": _sha(HOST_FILE), "supervise_module_sha256": _sha(SUPERVISE_FILE)},
            "evidence": {"replay_sha256": _sha(CERT_EVIDENCE) if CERT_EVIDENCE.exists() else None, "proposal_sha256": _sha(CERT_PROPOSAL) if CERT_PROPOSAL.exists() else None}}


def certificate_refusal():
    """[] when the current host and supervisor are the qualified pair itself, or an accepted certificate covers them."""
    want = certificate_fields()
    q = want["qualified"]
    if q["disposition"] != "pass" or q["controller_sha256"] != _sha(CONTROLLER):
        return ["no passed supervised-host qualification of this controller on record"]
    if (q["host_sha256"], q["supervise_module_sha256"]) == (want["certified"]["host_sha256"], want["certified"]["supervise_module_sha256"]):
        return []
    c = json.loads(CERT.read_text()) if CERT.exists() else None
    if not c:
        return [f"the host or supervisor differs from the qualified pair and {CERT.name} does not exist (proposal: {CERT_PROPOSAL.name}; the user's written acceptance is required)"]
    bad = [f"compatibility certificate {k} differs" for k in want if c.get(k) != want[k]]
    if c.get("accepted") is not True or "user" not in str(c.get("accepted_by", "")):
        bad.append("compatibility certificate accepted, accepted_by")
    return bad


def export_requirements():
    """The export requirements; the certified host is an approved deployable host only under an accepted certificate."""
    req = json.loads(EXPORT_REQ.read_text())
    if _sha(HOST_FILE) not in req["deployable_host_sha256_allowed"] and not certificate_refusal():
        req["deployable_host_sha256_allowed"] = [*req["deployable_host_sha256_allowed"], _sha(HOST_FILE)]
    return req


def accept_certificate(accepted_by, decision):
    """CPU, once, on the user's written acceptance only: writes the certificate from the proposal's exact fields."""
    if CERT.exists():
        sys.exit(f"{CERT.name} exists; it is never rewritten")
    if "user" not in str(accepted_by) or not str(decision).strip() or not CERT_PROPOSAL.exists():
        sys.exit("name the user's acceptance; the proposal must exist")
    prop = json.loads(CERT_PROPOSAL.read_text())
    want = certificate_fields()
    if any(prop.get(k) != want[k] for k in ("qualified", "certified")) or prop.get("evidence", {}).get("replay_sha256") != want["evidence"]["replay_sha256"]:
        sys.exit("the proposal does not describe the current host, supervisor and replay evidence; nothing was written")
    CERT.write_text(json.dumps({"id": "SCALE001-M10 C1 host compatibility certificate", **want, "scope": prop.get("scope"), "limitations": prop.get("limitations"),
                                "accepted": True, "accepted_by": accepted_by, "decision": decision, "t": round(time.time(), 1)}, indent=1) + "\n")
    return {"certificate_sha256": _sha(CERT)}



def export_check(d, prompt_text):
    """Trusted side, CPU, before anything is shown to an acquisition agent: the provenance export policy
    (m10_export_policy, user turn 18 A) over a built collection, plus the manifest, the seeds against the practice block
    and the collection list, the stop rule and the task statement. A stage-level refusal exports nothing; a record-level
    refusal withholds that record only. Trusted-value coincidences are returned as warnings (trusted side only)."""
    import hashlib
    import re
    req, d = export_requirements(), Path(d)
    raw = json.loads((d / "stage_raw.json").read_text())
    rep = json.loads((d / "collection_report.json").read_text())
    root, bad = d / "experience", []
    if not rep["stop_rule"].startswith("both present"):
        bad.append(f"stop rule: {rep['stop_rule']}")
    names = {p.name for p in root.iterdir()}
    man = json.loads((root / "manifest.json").read_text())["experiences"]
    if names != {"manifest.json", *man} or any(p.is_symlink() for p in root.iterdir()) or set(man) != {e["id"] for e in rep["experiences"]}:
        bad.append("experience root differs from its manifest or the collection report")
    for eid, files in man.items():
        got = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted((root / eid).iterdir())} if (root / eid).is_dir() else {}
        if got != files:
            bad.append(f"{eid}: files differ from the manifest")
    seeds = {r["item"]: r.get("seed") for r in json.loads(Path(raw["score"]["record"]).read_text())["items"]}
    lo, hi = req["practice_seed_block"]
    listed = set(json.loads(PROTOCOLS[STAGES[raw["stage"]]["protocol"]].read_text())["partitions"]["acquisition_practice"]["seeds"]) if raw["stage"] in STAGES else set()
    for e in rep["experiences"]:
        s = seeds.get(e["item"])
        if s is None or not lo <= s <= hi or s not in listed or any(a <= s <= b for a, b in req["excluded_seed_blocks"]):
            bad.append(f"{e['id']}: seed outside the practice block or the collection list")
    chk = P.check_run(d, req, values=collection_trusted_values(d))
    bad += chk["stage"]
    per = [f"{eid}: {w}" for eid, ws in chk["records"].items() for w in ws if not w.startswith(P.STAGE_LEVEL)]
    ids = [e["id"] for e in rep["experiences"] if not chk["records"][e["id"]]]
    ins = {i: json.loads((root / i / "record.json").read_text())["outcome"]["inserted"] for i in ids}
    if ids and not (any(ins.values()) and not all(ins.values())):                # the stop rule again, on what would be exported
        bad.append("stop rule on the exportable set: it lacks a successful or a safely failed experience")
    low = prompt_text.lower()
    bad += [f"task statement prescribes a method: {w!r}" for w in req["prompt_method_denylist"] if re.search(r"\b" + re.escape(w) + r"\b", low)]
    bad += [f"task statement names trusted field {n!r}" for n in X.NAMES if re.search(r"(?<![a-z0-9])" + re.escape(n) + r"(?![a-z0-9])", low)]
    return {"policy": P.VERSION, "exportable": ids if not bad else [], "candidates_passing": ids, "refusals": bad + per, "stage_refusals": bad,
            "excluded": sorted(eid for eid, ws in chk["records"].items() if ws), "warnings": {k: v for k, v in chk["warnings"].items() if v},
            "manifest_sha256": hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest()}


# ------------------------------------------------------------------ acquisition (c1_acq1) and paired evaluation (c1_eval12)
def collection_trusted_values(d):
    """Trusted side: {experience id: trusted values} of a built run, for the agent-facing store's outbound gate."""
    d = Path(d)
    raw = json.loads((d / "stage_raw.json").read_text())
    rows = {r["item"]: r for r in json.loads(Path(raw["score"]["record"]).read_text())["items"]}
    out = {}
    for e in json.loads((d / "collection_report.json").read_text())["experiences"]:
        r = rows[e["item"]]
        off = r.get("official") or {}
        tf = Path(str(off.get("run_dir") or "/nonexistent")) / "task.json"
        out[e["id"]] = X.trusted_values(r.get("seed"), json.loads(tf.read_text()) if tf.is_file() else None, off)
    return out


def adaptation_seeds(collection_run, decided_by):
    """CPU, once, after the collection review. The pre-registered rule (c1_acq1_and_eval12_proposal.json): up to 4 collection
    seeds whose baseline episode ended in prepress_jam, filled to 6 with baseline insertions (at least 2), the same 6 for
    every candidate. Tie-break stated 2026-12-09: exported experiences only (each adaptation seed has a visible baseline
    reference); jams in seed order; insertions moderate region first, then nominal, each in seed order. Never rewritten."""
    if ADAPT_SEEDS.exists():
        sys.exit(f"{ADAPT_SEEDS.name} exists; it is never rewritten")
    d = OUT / collection_run
    raw = json.loads((d / "stage_raw.json").read_text())
    rep = json.loads((d / "collection_report.json").read_text())
    ex = export_check(d, json.loads(EXPORT_REQ.read_text())["task_statement_template"])
    if ex["stage_refusals"]:
        sys.exit(f"the collection does not pass its export check: {ex['stage_refusals']}")
    seed = {r["item"]: r.get("seed") for r in json.loads(Path(raw["score"]["record"]).read_text())["items"]}
    eps = [e for e in rep["experiences"] if e["id"] in ex["exportable"]]
    mod = set(json.loads(REGIONS.read_text())["lists"]["collection_moderate"])
    jams = sorted(seed[e["item"]] for e in eps if not e["inserted"] and e["end_reason"] == "prepress_jam")[:4]
    ins = sorted((seed[e["item"]] for e in eps if e["inserted"]), key=lambda s: (s not in mod, s))
    chosen = jams + ins[:6 - len(jams)]
    if len(chosen) != 6 or len(chosen) - len(jams) < 2 or not jams:
        sys.exit(f"the rule cannot be met ({len(jams)} jams, {len(ins)} insertions); stop and report")
    doc = {"id": "SCALE001-M10 C1 adaptation seeds (c1_acq1; practice block; same 6 for every candidate)", "collection": collection_run, "decided_by": decided_by,
           "rule": adaptation_seeds.__doc__.split("CPU, once, after the collection review. ")[1], "prepress_jam_seeds": jams, "insertion_seeds": chosen[len(jams):], "seeds": chosen,
           "collection_manifest_sha256": ex["manifest_sha256"], "regions_record_sha256": _sha(REGIONS)}
    ADAPT_SEEDS.write_text(json.dumps(doc, indent=1) + "\n")
    return {"seeds": chosen, "sha256": _sha(ADAPT_SEEDS)}


def adaptation_seeds_v2(collections, decided_by):
    """CPU, once, on the user's written decision (turn 18 B): freezes the approved set ADAPT_V2 (4 baseline insertions, 2 safe
    pre-press failures) after verifying that each seed has an exported baseline experience under the provenance export
    policy in one of the named collections. Stops and reports otherwise. Never rewritten; v1 stays as history."""
    if ADAPT_SEEDS_V2.exists():
        sys.exit(f"{ADAPT_SEEDS_V2.name} exists; it is never rewritten")
    if "user" not in str(decided_by):
        sys.exit("name the user's decision")
    elig, mans = {}, {}
    for c in collections:
        d = OUT / c
        ex = export_check(d, json.loads(EXPORT_REQ.read_text())["task_statement_template"])
        if ex["stage_refusals"]:
            sys.exit(f"{c} does not pass its export check: {ex['stage_refusals']}")
        mans[c] = ex["manifest_sha256"]
        seed = {r["item"]: r.get("seed") for r in json.loads(Path(json.loads((d / "stage_raw.json").read_text())["score"]["record"]).read_text())["items"]}
        for e in json.loads((d / "collection_report.json").read_text())["experiences"]:
            if e["id"] in ex["exportable"]:
                elig[seed[e["item"]]] = {"collection": c, "inserted": e["inserted"], "end_reason": e["end_reason"]}
    if any(s not in elig for s in ADAPT_V2):
        sys.exit(f"not every approved seed has an exported baseline experience ({[s for s in ADAPT_V2 if s not in elig]}); stop and report")
    jams = [s for s in ADAPT_V2 if not elig[s]["inserted"] and elig[s]["end_reason"] == "prepress_jam"]
    doc = {"id": "SCALE001-M10 C1 adaptation seeds v2 (c1_acq1; practice block; same 6 for every candidate)", "decided_by": decided_by,
           "rule": "the set proposed in c1_adaptation_set_v2_proposal.json, approved by the user subject to verified experience eligibility; generalization seeds unchanged",
           "seeds": ADAPT_V2, "prepress_jam_seeds": jams, "insertion_seeds": [s for s in ADAPT_V2 if elig[s]["inserted"]], "eligibility": {str(s): elig[s] for s in ADAPT_V2},
           "collections_manifest_sha256": mans, "export_policy": P.VERSION, "export_policy_sha256": _sha(ROOT / "m10_export_policy.py"),
           "export_requirements_sha256": _sha(EXPORT_REQ), "regions_record_sha256": _sha(REGIONS), "replaces": "c1_adaptation_seeds.json (v1, kept unchanged as history)"}
    ADAPT_SEEDS_V2.write_text(json.dumps(doc, indent=1) + "\n")
    return {"seeds": ADAPT_V2, "sha256": _sha(ADAPT_SEEDS_V2)}


def _rename_version(src, k):
    return AD.rename_version(src, k)


REASON_CODES = ("run_withheld", "not_safety_eligible", "evidence_format", "source_unverifiable", "policy_refusal")


def feedback_line(e, released, run_withheld, outcome=None):
    """One episode of a candidate's score feedback, in a fixed form (user turn 20 D). A released experience: its id, the
    trusted scorer labels and, separately, what the candidate itself reported. A withheld one: the two approved trusted
    outcome fields, a flag and a fixed reason code - never its id, the candidate's evidence or end reason, or a refusal text."""
    trusted = {"inserted": bool(e["inserted"]), "safety_eligible": bool(e["safety_eligible"])}
    if released:
        o = outcome or {}
        return {"id": e["id"], "trusted_scorer": {**trusted, "peak_force_band": o.get("peak_force_band")},
                "skill_reported": {"claim": o.get("controller_claim"), "end_reason": o.get("end_reason")}}
    why = e.get("refusals") or []
    code = ("run_withheld" if run_withheld else "not_safety_eligible" if not e["safety_eligible"] else "evidence_format" if any(w.startswith("unverifiable: decisions") for w in why)
            else "source_unverifiable" if any(w.startswith("unverifiable") for w in why) else "policy_refusal")
    return {"withheld": True, "reason_code": code, "trusted_scorer": trusted}


def halt_class(halt_text, stopped):
    """"safety" or "infrastructure" from the trusted halt file (JSON lines with the failure classes); anything unreadable
    is a safety halt. None when the stage neither halted nor stopped early."""
    if not halt_text:
        return None if stopped == "all episodes ran" else "infrastructure"
    try:
        cls = {c for ln in halt_text.splitlines() if ln.strip() for c in json.loads(ln)["classes"]}
    except (ValueError, KeyError, TypeError):
        return "safety"
    return "safety" if "safety" in cls or not cls else "infrastructure"


def _project():
    import scale001_m4r1_driver as M4
    return {"footprint_bytes_at_start": int(M4.footprint_gb() * 1e9), "stage_bytes_at_start": 0, **PROJECT, "disk_path": str(OUT)}


def acq_score(session_dir, k, src, authorized_by, episode="official", stage="c1_acq1"):
    """Trusted scoring of one admitted candidate (c1_acq1): its VERSION renamed (insert_f2/5-N+c<k>), the 6 adaptation
    seeds under the unchanged C1 host, experiences built with the candidate's provenance, each validated and leak-scanned.
    Returns what m10_acq.Session needs: the experience root, the exportable ids, the trusted values (for the gate, never
    shown), a per-episode outcome line, and a halt reason (safety halt, or any stage stop before all 6 ran)."""
    st = STAGES[stage]
    n = st["per_candidate"]
    d = Path(session_dir) / f"c{k}"
    prog = _rename_version(src, k)
    cap = n * (EPISODE_HARD_BYTES + STORAGE["record_reserve_bytes"]) + STORAGE["after_bytes"] + STAGE_FILES_BYTES + n * EXPERIENCE_EPISODE_BYTES
    budget = {"authorized_by": authorized_by, "api_usd": 0.0, "gpu_h": round(n * GPU_H_EPISODE, 6), "simulator_runs": n, "storage_gb": round(cap / 1e9, 6)}
    out = execute(d, stage, budget, project=_project(), program_src=prog, label=f"{stage}_c{k}", episode=episode)
    halt = out["halt"] or (None if out["stopped"] == "all episodes ran" else out["stopped"])
    hc = halt_class(out["halt"], out["stopped"])
    if not out["episodes_scored"]:
        return {"root": None, "exportable": [], "values": {}, "episodes": [], "halt": halt or "no episode was scored", "halt_class": hc or "infrastructure",
                "controller_sha256": out["controller_sha256"]}
    rep = build(d)                                                              # the provenance export policy, this run's stage and controller
    ok = [] if rep["stage_refusals"] else [e for e in rep["experiences"] if e["exportable"] and e["safety_eligible"]]
    vals = collection_trusted_values(d)
    outc = {e["id"]: json.loads((d / "experience" / e["id"] / "record.json").read_text())["outcome"] for e in ok}
    eps = [feedback_line(e, e in ok, bool(rep["stage_refusals"]), outc.get(e["id"])) for e in rep["experiences"]]
    return {"root": str(d / "experience"), "exportable": {e["id"] for e in ok}, "values": vals, "episodes": eps, "halt": halt, "halt_class": hc,
            "controller_sha256": out["controller_sha256"], "manifest_sha256": rep["manifest_sha256"]}


ACQ_AUTH = DOCS / "c1_acq1_authorization.json"
ACQ_MODULES = ("m10_acq.py", "m10_acq_admit.py", "m10_acq_store.py", "acquisition_budget_v2.py", "acquisition_harness_v2.py", "m10_export_policy.py")
# the runner, the meter and the frozen code a session executes (user turn 20 F); every file must exist
ACQ_DEPENDENCIES = ("m10_c1.py", "m8_meter.py", "m8_insert.py", "m8_insert_host.py", "m8_real.py", "m8_boundary.py", "m9_trace_host.py", "m10_experience.py",
                    "scale001_m3_runtime.py", "scale001_m3_cap_child.py", "src/robot_agent/code_sandbox.py", "scale001_m4r1_driver.py", "tests/m10_plant_check.py",
                    "docs/scale001/m10/c1/c1_ik_check.py", "docs/scale001/m10/c1/modification_boundaries.json",
                    # directly imported on the run_acq / host / admission path (Neon R24 F3)
                    "ag001_coder.py", "scale001_m4_simguard.py", "scale001_m3_toolhost.py", "scale001_m3_kin.py", "src/robot_agent/coding_agent.py", "m10_oracle.py")
ACQ_COLLECTIONS = ("m10c1_collect12", "m10c1_collect8")                    # both approved inventories are required
REVALIDATION = DOCS / "c1_export_revalidation_v3.json"                      # the approved inventories under the current policy module


def acq_request():
    """The exact c1_acq1 resource request (CPU)."""
    import m10_acq as A
    r = request("c1_acq1")
    c = A.CFG
    r.update({"api_usd_cap": c["max_cost_usd"], "model": c["model"], "effort": c["effort"], "max_tokens": c["max_tokens"], "prompt_cache_ttl": c["ttl"],
              "model_requests_cap": c["max_requests"], "candidate_revisions_cap": c["max_candidates"], "adaptation_episodes_cap": c["max_episodes"],
              "episodes_per_candidate": c["episodes_per_candidate"], "keep_cycles": c["keep_cycles"], "model_calls": f"<= {c['max_requests']}"})
    return r


def acq_inputs(collection_run):
    """CPU, trusted, creates nothing: the export check of each named collection, the agent-facing store over exactly the
    approved records, the first user message, and every launch refusal about them (user turn 20 F): both approved
    inventories complete and equal to the revalidation record, and an exported baseline experience for each of the six
    adaptation seeds."""
    import m10_acq as A
    import m10_acq_store as ST
    names, bad = collection_run.split(","), []
    if tuple(names) != ACQ_COLLECTIONS:
        return None, [f"collections must be exactly {','.join(ACQ_COLLECTIONS)}"]
    appr = (json.loads(REVALIDATION.read_text()) if REVALIDATION.exists() else {}).get("collections") or {}
    colls = [OUT / c for c in names]
    if not all((c / "stage_raw.json").is_file() and (c / "experience" / "manifest.json").is_file() for c in colls):
        return None, ["a collection run or its experience root is missing"]
    ex = {c.name: export_check(c, A.TASK + "\n" + A.SYSTEM) for c in colls}
    for c in colls:
        e, want = ex[c.name], appr.get(c.name) or {}
        if e["stage_refusals"]:
            bad.append(f"{c.name}: not exportable ({e['stage_refusals'][:2]})")
        if sorted(e["exportable"]) != sorted(want.get("exportable_ids") or ["<no approved inventory>"]) or e["manifest_sha256"] != want.get("manifest_sha256"):
            bad.append(f"{c.name}: the exportable inventory or manifest differs from the approved one ({REVALIDATION.name})")
    seeds = {}
    for c in colls:
        rows = {r["item"]: r.get("seed") for r in json.loads(Path(json.loads((c / "stage_raw.json").read_text())["score"]["record"]).read_text())["items"]}
        for e in json.loads((c / "collection_report.json").read_text())["experiences"]:
            if e["id"] in ex[c.name]["exportable"]:
                seeds[rows[e["item"]]] = (c, e["id"])
    adapt = json.loads(ADAPT_SEEDS_V2.read_text())["seeds"] if ADAPT_SEEDS_V2.exists() else []
    if adapt != ADAPT_V2 or any(x not in seeds for x in adapt):
        bad.append(f"not every adaptation seed has an exported baseline experience ({len([x for x in adapt if x in seeds])} of {len(ADAPT_V2)})")
    if bad:
        return None, bad
    vals = {k: v for c in colls for k, v in collection_trusted_values(c).items()}   # every collection's, withheld records included (store gate)
    roots = [(f"baseline collection {i + 1}", c / "experience") for i, c in enumerate(colls)]
    store = ST.Store(roots, vals, {e for c in colls for e in ex[c.name]["exportable"]}, manifests={str(c / "experience"): ex[c.name]["manifest_sha256"] for c in colls})
    kick = A.kickoff(store)
    pairs = {str(x): {"collection": seeds[x][0].name, "experience": seeds[x][1], "record_sha256": _sha(seeds[x][0] / "experience" / seeds[x][1] / "record.json")} for x in adapt}
    return {"export_check": ex, "store": store, "kickoff": kick, "adaptation_pairs": pairs}, []


def import_closure():
    """Every repository .py file reachable through import statements (anywhere in a file, so a superset of what runs)
    from the pinned runner, dependencies, acquisition modules, controller, host and supervisor: {relative path: sha256}.
    ACQ_DEPENDENCIES names the files a session uses directly; this closes the list over what those files import
    (Neon R24 F3 found six direct imports missing; the closure cannot miss one)."""
    import ast
    bases = (ROOT, ROOT / "src", ROOT / "tests", DOCS)

    def local(name):
        for b in bases:
            for p in (b / (name.replace(".", "/") + ".py"), b / name.replace(".", "/") / "__init__.py"):
                if p.is_file():
                    return p
        return None
    seen, todo = set(), [ROOT / m for m in (*ACQ_DEPENDENCIES, *ACQ_MODULES, CONTROLLER.name, HOST_FILE.name, SUPERVISE_FILE.name) if m.endswith(".py")]
    while todo:
        p = todo.pop()
        if p in seen or not p.is_file():
            continue
        seen.add(p)
        for n in ast.walk(ast.parse(p.read_text())):
            names = [a.name for a in n.names] if isinstance(n, ast.Import) else \
                    [n.module, *(n.module + "." + a.name for a in n.names)] if isinstance(n, ast.ImportFrom) and n.module and n.level == 0 else []
            todo += [q for q in map(local, names) if q is not None and q not in seen]
    return {str(p.relative_to(ROOT)): _sha(p) for p in sorted(seen)}


def launch_manifest(collection_run, inputs=None):
    """Everything one c1_acq1 session depends on, by hash (user turn 20 F). The authorization record must carry exactly
    this manifest; any difference refuses the launch."""
    import hashlib
    import m10_acq as A
    h = lambda b: hashlib.sha256(b if isinstance(b, bytes) else b.encode()).hexdigest()
    inp = inputs if inputs is not None else acq_inputs(collection_run)[0]
    q, qs = requalification()
    f = lambda p: _sha(p) if Path(p).exists() else None
    closure = import_closure()
    return {"runner_and_dependencies_sha256": {m: f(ROOT / m) for m in ACQ_DEPENDENCIES},
            "import_closure": {"files": len(closure), "sha256": h(json.dumps(closure, sort_keys=True))},
            "acquisition_modules_sha256": {m: f(ROOT / m) for m in ACQ_MODULES},
            "controller_sha256": _sha(CONTROLLER), "host_sha256": _sha(HOST_FILE), "supervise_module_sha256": _sha(SUPERVISE_FILE),
            "export": {"policy": P.VERSION, "requirements_sha256": f(EXPORT_REQ), "revalidation_sha256": f(REVALIDATION),
                       "collection_manifests_sha256": {k: v["manifest_sha256"] for k, v in inp["export_check"].items()} if inp else None,
                       "exportable_ids_sha256": {k: h(json.dumps(sorted(v["exportable"]))) for k, v in inp["export_check"].items()} if inp else None},
            "adaptation": {"seeds_sha256": f(ADAPT_SEEDS_V2), "protocol_sha256": protocol_shas("c1_acq1"), "baseline_experiences": inp["adaptation_pairs"] if inp else None},
            "qualification": {"run": REQUAL_RUN, "report_sha256": qs, "results_sha256": f(REQUAL_RESULTS), "stage_freeze_sha256": f(STAGE_FREEZES["c1_requal20"]),
                              "authorization_sha256": f(DOCS / "authorizations" / "c1_requal20_m10c1_requal20.json"), "disposition": (q or {}).get("disposition"),
                              "qualified_host_sha256": (q or {}).get("host_sha256"), "qualified_supervise_module_sha256": (q or {}).get("supervise_module_sha256"),
                              "compatibility_certificate_sha256": f(CERT), "compatibility_evidence_sha256": f(CERT_EVIDENCE)},
            "prompt": {"system_sha256": h(A.SYSTEM), "tools_sha256": h(json.dumps(A.TOOLS, sort_keys=True)), "first_message_sha256": h(inp["kickoff"]) if inp else None,
                       "session_version": A.VERSION, "protocol": "docs/scale001/m10/c1/m10_c1_acq_v2_protocol.json"},
            "budget": {"cfg": A.CFG, "batch_chars": A.BATCH_CHARS, "feedback_chars": A.FEEDBACK_CHARS, "assistant_turn_estimate": A.ASSISTANT_TOKENS, "budget_version": A.BV.VERSION,
                       "prices_usd_per_mtok": A.BV.PRICES_V2[A.CFG["model"]]}}


def acq_authorization_refusal(run_name, a, collection_run, inputs=None):
    import m10_acq as A
    need = acq_request()
    if not a:
        return ["no c1_acq1 authorization record"]
    bad = [k for k in ("simulator_runs_cap", "gpu_h_cap", "storage_gb_cap", "api_usd_cap", "model_requests_cap", "candidate_revisions_cap", "adaptation_episodes_cap")
           if not isinstance(a.get(k), (int, float)) or abs(float(a[k]) - float(need[k])) > 1e-9]
    bad += [k for k, v in (("stage", "c1_acq1"), ("partition", "acquisition_practice"), ("run", run_name), ("collection_run", collection_run),
                           ("protocol_sha256", protocol_shas("c1_acq1")), ("adaptation_seeds_sha256", _sha(ADAPT_SEEDS_V2) if ADAPT_SEEDS_V2.exists() else None),
                           ("freeze_sha256", _sha(FREEZE) if FREEZE.exists() else None), ("controller_sha256", _sha(CONTROLLER)), ("host_sha256", _sha(HOST_FILE)),
                           ("experience_module_sha256", _sha(ROOT / "m10_experience.py")), ("supervise_module_sha256", _sha(SUPERVISE_FILE)),
                           ("modules_sha256", {m: _sha(ROOT / m) for m in ACQ_MODULES}),
                           ("launch_manifest", json.loads(json.dumps(launch_manifest(collection_run, inputs)))),
                           ("model", A.CFG["model"]), ("prompt_cache_ttl", A.CFG["ttl"]), ("effort", A.CFG["effort"]), ("max_tokens", A.CFG["max_tokens"])) if a.get(k) != v]
    if a.get("authorized") is not True or "user" not in str(a.get("authorized_by", "")) or a.get("training") is not False or not a.get("prices_verified_on"):
        bad.append("authorized, authorized_by, training, prices_verified_on")
    man = a.get("launch_manifest") if isinstance(a.get("launch_manifest"), dict) else {}
    if any(v is None for v in (man.get("runner_and_dependencies_sha256") or {}).values()):
        bad.append("launch_manifest: a pinned dependency file is missing")
    q = man.get("qualification") or {}
    if (q.get("qualified_host_sha256"), q.get("qualified_supervise_module_sha256")) != (man.get("host_sha256"), man.get("supervise_module_sha256")) and not q.get("compatibility_certificate_sha256"):
        bad.append("launch_manifest: the compatibility certificate hash is absent (regenerate the manifest after the certificate is issued)")
    return bad


ACQ_WHO = "m10 c1 acquisition agent"
ACQ_RUN_ROOT = None                                                        # CPU tests only: where run_acq creates its run directory (default OUT)


def acq_step(meter, cfg, transport):
    """The production model step: the request ceiling and the dollar ceiling are enforced by the meter BEFORE dispatch
    (m8_meter.Refused: nothing is sent), then acquisition_harness_v2.metered_step reserves the request's cold bound,
    sends it and settles from the provider's usage report (a failure or unpriced usage: the bound). One call = one
    logical request = one model call in the ledger, whatever HTTP attempts the transport makes."""
    import acquisition_harness_v2 as H
    inner = H.metered_step(meter, ACQ_WHO, cfg["model"], transport)

    def step(system, messages, tools, plan):
        done = meter.since(0)["model_calls"]
        if done + 1 > cfg["max_requests"]:
            raise MT.Refused(f"{ACQ_WHO}: {done} model requests are settled; the ceiling is {cfg['max_requests']}")
        return inner(system, messages, tools, plan)
    return step


def run_acq(run_name, collection_run, transport=None, score=None):
    """The paid acquisition session. Refuses without the user's written c1_acq1 authorization record (exact caps, module
    hashes, model, cache lifetime, the launch manifest). Every authorization, prerequisite, certificate, export and
    inventory check runs BEFORE the run directory is created: a refusal creates nothing. Reads no credential itself: the
    provider client takes its key from the environment the user's wrapper sets. transport and score are for the CPU test
    of this exact path with a mocked provider and a stub scorer; the CLI passes neither."""
    import acquisition_harness_v2 as H
    import m10_acq as A
    a = json.loads(ACQ_AUTH.read_text()) if ACQ_AUTH.exists() else None
    d = (ACQ_RUN_ROOT or OUT) / run_name
    if a is None:
        sys.exit("no valid c1_acq1 authorization or prerequisite (no c1_acq1 authorization record); nothing was run")
    inp, bad = acq_inputs(collection_run)
    bad = bad + prerequisites("c1_acq1") + certificate_refusal() + acq_authorization_refusal(run_name, a, collection_run, inp)
    if bad:
        sys.exit(f"no valid c1_acq1 authorization or prerequisite ({'; '.join(bad)}); nothing was run")
    if d.exists():
        sys.exit(f"{d} exists; a run directory is never reused")
    budget = {"authorized_by": a["authorized_by"], "api_usd": float(a["api_usd_cap"]), "gpu_h": 0.0, "simulator_runs": 0}   # the API ledger: simulator use is metered per candidate (execute)
    d.mkdir(parents=True)
    (d / "export_check.json").write_text(json.dumps(inp["export_check"], indent=1) + "\n")
    (d / "launch_manifest.json").write_text(json.dumps(a["launch_manifest"], indent=1) + "\n")
    meter = MT.Meter(d / "api_meter.jsonl", budget, disk_paths=[d])
    step = acq_step(meter, A.CFG, transport or H.claude_step_v2(A.CFG, d / "provider_log.jsonl"))
    sess = A.Session(d / "session", inp["store"], score or (lambda k, src: acq_score(d, k, src, a["authorized_by"])), step)
    try:
        rec = sess.run(inp["kickoff"])
    finally:                                                               # the session wrote its own record; the meter totals are added whatever happened
        f = d / "session" / "session_record.json"
        rec2 = json.loads(f.read_text()) if f.exists() else {"end": "no session record"}
        rec2["api_meter_total"] = meter.since(0)
        rec2["api_meter_head"] = meter.head()
        rec2["store_value_warnings"] = inp["store"].warnings               # diagnostic coincidences, trusted side only
        f.write_text(json.dumps(rec2, indent=1, default=str) + "\n")
    return rec2


QUARANTINE = OUT.parent / "m10c1_orc"                                       # oracle-assisted runs (m10_orc.py, user turn 30): never a source for promotion or a primary store


def source_fingerprint(src):
    """Hash of a program's syntax tree without docstrings and with VERSION blanked: equal for copies that differ only in
    comments, layout or the version name."""
    import ast
    import hashlib
    t = ast.parse(src)
    for n in ast.walk(t):
        if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef)) and n.body and isinstance(n.body[0], ast.Expr) and isinstance(getattr(n.body[0], "value", None), ast.Constant):
            n.body = n.body[1:] or [ast.Pass()]
        if isinstance(n, ast.Assign) and any(isinstance(x, ast.Name) and x.id == "VERSION" for x in n.targets):
            n.value = ast.Constant("")
    return hashlib.sha256(ast.dump(t).encode()).hexdigest()


def promotion_refusal(candidate_path):
    """Why a candidate may not be evaluated for promotion (user turn 30 B). Positive provenance is required: the bytes are
    a candidate that a primary c1_acq1 run submitted and scored; and no oracle-assisted candidate has the same program."""
    p = Path(candidate_path).resolve()
    if QUARANTINE.resolve() in p.parents:
        return ["promotion: an oracle-assisted candidate is never eligible"]
    bad = []
    f = source_fingerprint(p.read_text())
    if any(source_fingerprint(q.read_text()) == f for q in QUARANTINE.rglob("session/candidates/c*.py")):
        bad.append("promotion: the program equals an oracle-assisted candidate")

    def primary(q):
        raw = q.parents[2] / q.stem / "stage_raw.json"
        return _sha(q) == _sha(p) and raw.is_file() and json.loads(raw.read_text())["stage"] == "c1_acq1"
    if not any(primary(q) for q in OUT.glob("*/session/candidates/c*.py")):
        bad.append("promotion: not a scored candidate of a primary c1_acq1 run")
    return bad


def run_eval(run_name, candidate_path):
    """c1_eval12 (needs its own written authorization naming the candidate's sha): baseline A and candidate B, ABBA over
    the two 3-seed blocks (A on a, B on a, B on b, A on b), each controller once per seed; then the paired report."""
    st = STAGES["c1_eval12"]
    auth = DOCS / "c1_eval12_authorization.json"
    a = json.loads(auth.read_text()) if auth.exists() else None
    src = Path(candidate_path).read_text()
    bad = authorization_refusal("c1_eval12", run_name, a) + prerequisites("c1_eval12")
    if a and a.get("candidate_sha256") != _sha(candidate_path):
        bad.append("candidate_sha256")
    bad += promotion_refusal(candidate_path)
    if bad:
        sys.exit(f"no valid c1_eval12 authorization or prerequisite ({'; '.join(bad)}); nothing was run")
    d = OUT / run_name
    if d.exists():
        sys.exit(f"{d} exists; a run directory is never reused")
    d.mkdir(parents=True)
    per = 3 * (EPISODE_HARD_BYTES + STORAGE["record_reserve_bytes"]) + STORAGE["after_bytes"] + STAGE_FILES_BYTES
    budget = {"authorized_by": a["authorized_by"], "api_usd": 0.0, "gpu_h": round(3 * GPU_H_EPISODE, 6), "simulator_runs": 3, "storage_gb": round(per / 1e9, 6)}
    order = [("A", "eval_a"), ("B", "eval_a"), ("B", "eval_b"), ("A", "eval_b")]
    runs = []
    for i, (arm, blk) in enumerate(order, 1):
        o = execute(d / f"{i}_{arm}_{blk}", "c1_eval12", budget, proto_path=PROTOCOLS[blk], project=_project(), program_src=None if arm == "A" else src,
                    label=f"c1_eval12_{arm}_{blk}")
        runs.append({"arm": arm, "block": blk, "dir": str(d / f"{i}_{arm}_{blk}"), "stopped": o["stopped"], "halt": o["halt"], "controller_sha256": o["controller_sha256"]})
        if o["halt"] or o["stopped"] != "all episodes ran":
            break
    return paired_report(d, runs)


def paired_report(d, runs):
    """Counts only (exploratory, 6 pairs): per controller insertions, conversions and regressions by seed position, safety
    failures, end reasons and peak-force bands. Incomplete pairs are listed, never imputed."""
    res = {}
    for r in runs:
        raw = json.loads((Path(r["dir"]) / "stage_raw.json").read_text())
        rows = json.loads(Path(raw["score"]["record"]).read_text())["items"] if raw["score"].get("record") else []
        for j, row in enumerate(rows):
            log_f = Path(r["dir"]) / "trusted" / "episodes" / raw["label"] / f"{row['item']}.json"
            elog = json.loads(log_f.read_text()) if log_f.exists() else None
            pos = (0 if r["block"] == "eval_a" else 3) + j + 1
            res.setdefault(pos, {})[r["arm"]] = {"inserted": bool(row.get("success")), "end": (elog or {}).get("end"), "peak_force_band": row.get("peak_force_band"),
                                                 "safety_failure": elog is None or "safety" in elog["integrity"]["classes"]}
    pairs = {p: v for p, v in res.items() if "A" in v and "B" in v}
    rep = {"schema": "m10-c1-paired-evaluation/1", "status": "exploratory: 6 paired seeds; counts only; no rate or generalization claim", "order": [(r["arm"], r["block"]) for r in runs],
           "runs": runs, "by_seed_position": res, "complete_pairs": len(pairs), "incomplete_positions": sorted(set(res) - set(pairs)),
           "inserted": {arm: sum(v[arm]["inserted"] for v in pairs.values()) for arm in ("A", "B")},
           "conversions": sum(not v["A"]["inserted"] and v["B"]["inserted"] for v in pairs.values()),
           "regressions": sum(v["A"]["inserted"] and not v["B"]["inserted"] for v in pairs.values()),
           "safety_failures": {arm: sum(v.get(arm, {}).get("safety_failure", False) for v in res.values()) for arm in ("A", "B")},
           "promotion": "not by this report: the nominal regression requirement (c1_nominal_regression_requirement.json) and a written user decision"}
    (Path(d) / "paired_report.json").write_text(json.dumps(rep, indent=1) + "\n")
    return rep


def run(stage, run_name):
    if stage not in STAGES or stage in ("c1_acq1", "c1_eval12"):
        sys.exit(f"unknown stage {stage!r} (c1_acq1: run-acq; c1_eval12: run-eval)")
    auth = DOCS / f"{stage}_authorization.json"
    a = json.loads(auth.read_text()) if auth.exists() else None
    bad = authorization_refusal(stage, run_name, a) + prerequisites(stage)
    if bad:
        sys.exit(f"no valid {stage} authorization or prerequisite ({'; '.join(bad)}); nothing was run")
    d = OUT / run_name
    if d.exists():
        sys.exit(f"{d} exists; a run directory is never reused")
    import scale001_m4r1_driver as M4
    project = {"footprint_bytes_at_start": int(M4.footprint_gb() * 1e9), "stage_bytes_at_start": 0, **PROJECT, "disk_path": str(OUT)}
    budget = {"authorized_by": a["authorized_by"], "api_usd": 0.0, "gpu_h": a["gpu_h_cap"], "simulator_runs": a["simulator_runs_cap"], "storage_gb": a["storage_gb_cap"]}
    d.mkdir(parents=True)
    out = execute(d, stage, budget, project=project)
    if STAGES[stage]["experience"] and out["episodes_scored"]:
        out["collection"] = build(d)
    elif out["episodes_scored"]:
        out["qualification"] = qualification(d)
    return out


if __name__ == "__main__":
    cmd = sys.argv[1:] or ["help"]
    if cmd[0] == "prepare":
        print(json.dumps(prepare(), indent=1))
    elif cmd[0] == "freeze-baseline" and len(cmd) == 3:
        print(json.dumps(freeze_baseline(cmd[1], cmd[2]), indent=1))
    elif cmd[0] == "stage-freeze" and len(cmd) == 4:
        print(json.dumps(stage_freeze(cmd[1], cmd[2], cmd[3]), indent=1))
    elif cmd[0] == "request" and len(cmd) == 2:
        print(json.dumps(request(cmd[1]), indent=1))
    elif cmd[0] == "run" and len(cmd) == 3:
        print(json.dumps(run(cmd[1], cmd[2]), indent=1, default=str))
    elif cmd[0] == "build" and len(cmd) == 2:
        print(json.dumps(build(OUT / cmd[1]), indent=1))
    elif cmd[0] == "adapt-seeds" and len(cmd) == 3:
        print(json.dumps(adaptation_seeds(cmd[1], cmd[2]), indent=1))
    elif cmd[0] == "adapt-seeds-v2" and len(cmd) == 3:
        print(json.dumps(adaptation_seeds_v2(cmd[1].split(","), cmd[2]), indent=1))
    elif cmd[0] == "launch-manifest" and len(cmd) == 2:
        print(json.dumps(launch_manifest(cmd[1]), indent=1))
    elif cmd[0] == "accept-certificate" and len(cmd) == 3:
        print(json.dumps(accept_certificate(cmd[1], cmd[2]), indent=1))
    elif cmd[0] == "acq-request":
        print(json.dumps(acq_request(), indent=1))
    elif cmd[0] == "run-acq" and len(cmd) == 3:
        print(json.dumps(run_acq(cmd[1], cmd[2]), indent=1, default=str))
    elif cmd[0] == "run-eval" and len(cmd) == 3:
        print(json.dumps(run_eval(cmd[1], cmd[2]), indent=1, default=str))
    elif cmd[0] == "export-check" and len(cmd) == 2:
        print(json.dumps(export_check(OUT / cmd[1], json.loads(EXPORT_REQ.read_text())["task_statement_template"]), indent=1))
    else:
        print(__doc__)
