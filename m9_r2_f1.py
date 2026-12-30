#!/usr/bin/env python3
"""SCALE001-M9-R2-F1: a separately authorized F1-only ENGINEERING follow-up linked to the M9-R2 pilot m9r2_run1.
PREPARED, NOT AUTHORIZED: `run` refuses without docs/scale001/m9r2/f1/m9r2f1_authorization.json (written only on the
user's instruction) and the frozen amendment docs/scale001/m9r2/f1/m9r2_amendment_2_f1.json.

It is NOT part of m9r2_run1: that pilot keeps its failed engineering outcome (both sessions ran: false), its F0 results
and its F1 infrastructure failure (a false negative of the frozen first-paid-call checkpoint). F0 is not repeated.

One F1 session with M9-R2's frozen methodology (m9r2_protocol.json 4d4a6eef: the F1 feedback content, the working-order
paragraph, 16k output limit, $2.20 per session, the cold-cache cost guard and reservation, L1/L2/L3, selection and
development evaluation; storage formulas of amendment 1). Two differences only, both recorded in the amendment:
  1. the first-paid-call checkpoint is acquisition_checkpoint_v2_1 (the frozen check with one comparison quantized);
  2. the ceilings are those of ONE complete session under the frozen reservation formulas.
The initial cache condition differs from the original F1 (see CACHE_CONDITIONS); no request is sent to warm a cache.

  .venv/bin/python m9_r2_f1.py reservation      ceilings and storage walk (nothing is started)
  .venv/bin/python m9_r2_f1.py freeze           write the frozen amendment (once; never rewritten)
  .venv/bin/python m9_r2_f1.py run <run_name>   the follow-up; needs the authorization record"""
import json
import sys
import time
from pathlib import Path

import acquisition_checkpoint_v2_1 as CK
import m8_meter as MT
import m9_r2 as M2

ROOT = M2.ROOT
DOCS = M2.DOCS / "f1"
AMENDMENT = DOCS / "m9r2_amendment_2_f1.json"
AUTH = DOCS / "m9r2f1_authorization.json"
OUT = M2.OUT.parent / "m9r2f1"
STAGE = "SCALE001-M9-R2-F1"
ARM = "f1"
ORDER = [{"position": 1, "arm": ARM, "original_pilot_position": 2}]
LIMIT = M2.LIMIT                                                  # the frozen 16k output limit
PILOT_REPORT = M2.DOCS / "m9r2_run1/m9r2_report.json"
BASE_SHA = "4d4a6eef2022a7920e718e05d37b6c39e7615defa31f6a6c8ea67fa601029714"
AMENDMENT_1_SHA = "fb352af330742a2e59dc1075ba45eb5db8bc3022a6bb6b65dae72a16a65018ec"
CACHE_CONDITIONS = {
    "original_pilot_f1": "F1 started about 36 minutes after F0's first request, within the 1-hour cache lifetime; the system prompt is identical in both arms, so F1's first request READ "
                         "4,728 cached prompt tokens written by F0 (cost $0.0056816)",
    "this_follow_up": "F1 runs alone with no earlier session in the cache lifetime: its first request is expected to WRITE the prompt cache (as F0's did in the pilot: $0.0436); "
                      "later requests read the cache F1 itself writes, as in every session",
    "not_done": "no request is sent to warm the cache",
    "unaffected": "reservations and the cost guard price every request cold (the whole estimated prompt as a 1-hour cache write), so the cache condition changes no bound or ceiling, "
                  "only the realized cost of the first request(s)"}
CHECKPOINT_CHANGE = {"module": "acquisition_checkpoint_v2_1.py", "version": CK.VERSION, "replaces_for_this_stage": "acquisition_harness_v2.first_call_check_v2 (unchanged, still frozen for M9-R2 and M6-A0)",
                     "change": "ledger_charge_equals_recomputed_cost: the meter's six-decimal total and the recomputed cost are compared after the same canonical quantization (round(x, 6), "
                               "as whole micro-dollars); the ledger row's unrounded charge is still compared exactly; every other check unchanged",
                     "defect": "docs/scale001/m9r2/m9r2_run1/checkpoint_rounding_repro.json"}


def one_session_ceilings(proto=None):
    """One complete F1 session under the frozen formulas (m9_r1.reservation / m8_real.p1_reservation, M9-R2 storage).
    GPU and episodes: the worst-case charge (inputs at their bound + the session's and the evaluation's reservations),
    which covers every case in which the session can complete; the start rule alone (needed free) guarantees completion
    only if the input recording charges at most the 0.2 GPU-h input margin. Storage: the smallest cap at which the
    storage walk of one session runs every operation."""
    per = M2.M9.reservation(proto)["per_session"]
    worst, need = per["worst_case_charge"], per["needed_free_to_start_a_session"]
    cap = next(c / 100 for c in range(1, 101) if storage_walk(c / 100, proto)["complete_session_guaranteed"])
    return {"api_usd": M2.session_cfg()["max_cost_usd"], "gpu_h": worst["gpu_h"], "simulator_runs": worst["simulator_runs"], "storage_gb": cap}, {"worst_case_charge": worst, "needed_free_to_start": need}


def storage_walk(cap_gb, proto=None):
    """m9_r2.storage_walk's rule for this stage's one session: margin first, then input recording, every allowed score and
    the development evaluation, each at its bound, each only if StorageGuard's check admits it."""
    b, scores = M2.storage_bounds(proto), M2.session_cfg()["max_score_calls"]
    used, ops = 0.0, []
    if b["start_session"] <= cap_gb + 1e-12:
        used += M2.NON_SIMULATOR_STORAGE_GB
        for op, after in [("collect", b["development"])] + [("score", b["development"])] * scores + [("development", 0.0)]:
            if used + b[op] + after + M2.NON_SIMULATOR_STORAGE_GB > cap_gb + 1e-12:
                if op == "collect":
                    break
                continue
            used += b[op]
            ops.append(op)
    return {"cap_gb": cap_gb, "runs": ops, "complete_session_guaranteed": ops == ["collect"] + ["score"] * scores + ["development"], "worst_case_total_gb": round(used, 6)}


CEILINGS = {"api_usd": 2.2, "gpu_h": 7.2, "simulator_runs": 32, "storage_gb": 0.36}     # = one_session_ceilings() (checked by the gate and the tests)


def reservation(proto=None):
    c, f = one_session_ceilings(proto)
    return {"ceilings": c, "formulas": f, "storage_walk_at_the_ceiling": storage_walk(c["storage_gb"], proto), "storage_walk_below_it": storage_walk(round(c["storage_gb"] - 0.01, 2), proto),
            "storage_bounds_gb": M2.storage_bounds(proto),
            "gpu_reading": f"worst case {f['worst_case_charge']['gpu_h']} GPU-h = input recording at its bound {M2.M9.reservation(proto)['per_session']['practice_inputs_reservation']['gpu_h']} + "
                           f"session and evaluation reserved together {M2.M9.reservation(proto)['per_session']['session_and_evaluation_reserved_together']['gpu_h']}; "
                           f"the start rule needs {f['needed_free_to_start']['gpu_h']} (pilot: inputs charged 0.0175 and 0.0166 GPU-h)",
            "storage_reading": "a session's worst case is 0.34 GB, but every guard re-reserves the 0.02 GB margin, so its last score and its development evaluation need 0.36 GB",
            "api_reading": "one session's cap; the cold-cache cost guard inside the session is unchanged"}


def implementation():
    return M2.implementation() + [{"file": f, "sha256": M2.R._sha(ROOT / f)} for f in ("acquisition_checkpoint_v2_1.py", "m9_r2_f1.py")]


SCIENTIFIC = ("methodology", "working_order_text_both_arms", "acceptance_criteria_fixed_in_advance", "feedback_content", "insertion_protocol_sha256", "output_limit_decision", "storage_bounds_gb")
STATUS = ("FROZEN 2026-12-08 before any F1-only session, on the user's approval of a prospective checkpoint fix and an F1-only follow-up linked to M9-R2 m9r2_run1 (not part of it). "
          "NOT AUTHORIZED: no request may be sent without docs/scale001/m9r2/f1/m9r2f1_authorization.json written on the user's instruction.")


def amendment_record():
    base, now, proto = json.loads(M2.PROTOCOL.read_text()), M2.protocol_record(frozen=True), M2.IN.protocol()
    rep = json.loads(PILOT_REPORT.read_text())
    return {"id": f"{STAGE} amendment 2 (F1-only follow-up; checkpoint 2.1)", "version": "m9r2-amendment/2-f1", "date": "2026-12-08", "status": STATUS,
            "base_protocol": str(M2.PROTOCOL.relative_to(ROOT)), "base_protocol_sha256": M2.R._sha(M2.PROTOCOL), "storage_amendment_1_sha256": M2.R._sha(M2.AMENDMENT),
            "linked_to": {"stage": M2.STAGE, "run": "m9r2_run1", "report": str(PILOT_REPORT.relative_to(ROOT)), "report_sha256": M2.R._sha(PILOT_REPORT),
                          "outcome_kept": {"stopped": rep["stopped"], "stage": rep["acceptance"]["stage"], "sessions": rep["acceptance"]["sessions"]},
                          "relation": "a separate follow-up; its result is reported on its own and never merged into m9r2_run1's outcome; F0 is not repeated"},
            "arm": {ARM: base["arms"][ARM]}, "order": ORDER,
            "unchanged_from_the_base_protocol": {k: now[k] == base[k] for k in SCIENTIFIC} | {"arm_f1": now["arms"][ARM] == base["arms"][ARM], "system_prompt_sha256": base["methodology"]["system_prompt_sha256_both_arms"] == M2.system_sha256(proto)},
            "differences": {"checkpoint": CHECKPOINT_CHANGE, "ceilings": "one complete session (below) instead of two", "sessions": "F1 only", "cache_conditions": CACHE_CONDITIONS,
                            "stage_criteria": ["the session ran", "the rules equal M9-R2's (system prompt hash, session configuration)", "API, GPU, episode and storage use within the ceilings"]},
            "ceilings": CEILINGS, "reservation": reservation(proto),
            "acceptance": "M9-R2's per-session acceptance for F1, unchanged (m9_r2.acceptance): L1 the gate, L2 the target, L3 exploratory; delivery is not effectiveness",
            "not_a_question": "whether F1's feedback helps; one session says nothing about a treatment effect, and F0 and F1 from different runs are not compared as arms",
            "implementation_sha256": implementation()}


def _gate(run_name):
    d = OUT / run_name
    try:
        factory, a = M2.AH.paid_step_v2(AUTH, d / "provider_usage.jsonl")
    except PermissionError:
        sys.exit(f"no paid authorization record ({AUTH.name}); nothing was run")
    proto = M2.IN.protocol()
    am = json.loads(AMENDMENT.read_text()) if AMENDMENT.exists() else {}
    if (a.get("protocol_sha256") != proto["sha256"] or "NOT FROZEN" in proto.get("status", "") or a.get("m9r2_protocol_sha256") != BASE_SHA or M2.R._sha(M2.PROTOCOL) != BASE_SHA
            or a.get("m9r2_amendment_2_sha256") != (M2.R._sha(AMENDMENT) if AMENDMENT.exists() else None) or a.get("run") != run_name):
        sys.exit("the authorization must name this run, the frozen insertion protocol, the M9-R2 protocol and the F1-only amendment; nothing was run")
    if (am.get("status") != STATUS or am["base_protocol_sha256"] != BASE_SHA or am["storage_amendment_1_sha256"] != AMENDMENT_1_SHA or M2.R._sha(M2.AMENDMENT) != AMENDMENT_1_SHA
            or am["implementation_sha256"] != implementation() or am["ceilings"] != CEILINGS or CEILINGS != one_session_ceilings(proto)[0] or not all(am["unchanged_from_the_base_protocol"].values())):
        sys.exit("the F1-only amendment is not frozen, or the implementation, ceilings or methodology differ from the ones it records; nothing was run")
    caps = {"api_usd": float(a["api_usd_cap"]), "gpu_h": float(a["gpu_h_cap"]), "simulator_runs": int(a["simulator_runs_cap"]), "storage_gb": float(a.get("storage_gb_cap", -1))}
    if any(caps[k] > CEILINGS[k] + 1e-9 for k in CEILINGS) or caps["storage_gb"] <= 0:
        sys.exit(f"the F1-only follow-up is capped at {CEILINGS}; nothing was run")
    if Path(AUTH).resolve() != (ROOT / "docs/scale001/m9r2/f1/m9r2f1_authorization.json").resolve() or d.exists():
        sys.exit("only docs/scale001/m9r2/f1/m9r2f1_authorization.json can start it, and a run directory is never reused; nothing was run")
    budget = {"authorized_by": a["authorized_by"], "api_usd": caps["api_usd"], "gpu_h": caps["gpu_h"], "simulator_runs": caps["simulator_runs"]}
    return d, proto, budget, factory, caps["storage_gb"]


def run(run_name):
    out = _stage(*_gate(run_name))
    sys.stderr.write(json.dumps({k: out[k] for k in ("stage", "stopped", "acceptance", "meter_total")}, indent=1, default=str)[:4000] + "\n")


def _stage(d, proto, budget, factory, storage_cap_gb, episode="official"):
    """m9_r2._stage for the one F1 session, with checkpoint 2.1. `episode="fake"` (tests only) uses CPU stand-ins."""
    import m8_loop as L
    need = M2.M9.reservation(proto)["needed_free_to_start_a_session"]
    if any(need[k] > budget[k] + 1e-9 for k in MT.LIMITED):
        sys.exit(f"one session needs {need} free, the authorization gives {({k: budget[k] for k in MT.LIMITED})}; nothing was run")
    d = Path(d)
    meter = M2.R.CheckpointMeter(d / "meter.jsonl", budget, disk_paths=[d])
    log = d / "provider_usage.jsonl"
    sealed = {str(f): M2.R._sha(f) for f in [*M2.IN.EVAL_FILES, Path(proto["path"]), AUTH, AMENDMENT, M2.PROTOCOL, M2.AMENDMENT, Path(__file__).resolve(), ROOT / "acquisition_checkpoint_v2_1.py", ROOT / "m9_r2.py",
                                             ROOT / "acquisition_harness_v2.py", ROOT / "acquisition_budget_v2.py", ROOT / "m9_r1.py", M2.M9.TRACE_HOST, ROOT / "acquisition_autoscore.py", ROOT / "m8_p2.py", ROOT / "m8_real.py",
                                             ROOT / "m8_meter.py", ROOT / "m8_loop.py", ROOT / "m8_harness.py", ROOT / "m8_boundary.py", ROOT / "m8_sandbox.py", M2.IN.DOCS / "insert_h0_config_manifest.json", M2.H.EXP.OUT] if Path(f).exists()}
    sys_sha, cfg, items = M2.system_sha256(proto), M2.session_cfg(), M2.IN.items("acquisition_practice", proto)
    sb, n_dev = M2.storage_bounds(proto), len(M2.IN.items("methodology_development", proto))
    t, why, row = time.time(), None, None
    sd = d / f"s1_{ARM}"
    if M2.storage_gb(d) + sb["start_session"] > storage_cap_gb + 1e-12:
        why = f"stopped before the session: {sb['start_session']} GB needed to start > {storage_cap_gb} GB"
    else:
        text, crec = M2.H.build_context(M2.H.H0, M2.IN.LINEAGE)
        sd.mkdir(parents=True)
        (sd / "retrieved_context.txt").write_text(text)
        (sd / "retrieved_context.json").write_text(json.dumps(crec, indent=1) + "\n")
        acq0, dev0 = M2.M9.hosts(ARM, sd, proto, items, episode)
        refusals = []
        acq = lambda cid: M2.StorageGuard(acq0(cid), d, storage_cap_gb, len(items), after_gb=sb["development"], log=refusals)  # noqa: E731
        dev = lambda cid: M2.StorageGuard(dev0(cid), d, storage_cap_gb, n_dev, log=refusals)  # noqa: E731
        mark, seen0 = meter.mark(), 0
        meter.armed_at, meter.checkpoint = mark, None
        meter.check = CK.first_call_check_v2_1(meter, log, budget["api_usd"], sealed, mark, seen0, f"{sd.name}/first_call_checkpoint.json", system_sha256=sys_sha, max_tokens=LIMIT)
        row = {"position": 1, "arm": ARM, "original_pilot_position": 2, "feedback": M2.M9.ARMS[ARM]["feedback"], "directory": sd.name, "request": M2.REQUEST, "harness_version": M2.AH.VERSION,
               "checkpoint_version": CK.VERSION, "context_chars": len(text), "context": crec}
        h = M2.R.MeteredHost(acq("_collect"), meter, "s1 practice inputs", len(items), M2.IN.EPISODE_RESERVE_S)
        got = h("collect")
        h.close()
        if got.get("items") != items:
            row["status"] = f"practice inputs could not be recorded ({got.get('detail') or got.get('host_error')})"
        else:
            ex = M2.SafeExecutorV2("insert", meter, factory, acq, sd / "sessions", items, items, cfg=cfg, records=lambda cid: sd / "records/acquisition" / cid, proto=proto, allow_fake=episode != "official")
            ev = M2.R.ScorerRecordEvaluator(meter, dev, sd / "sessions", proto["path"], allow_fake=episode != "official")
            lr = L.Run(sd / "archive", sd / "workspace", ex, ev, budget, seed=0, meter=meter, backend="insert")
            try:
                lr.baseline([(ARM, M2.H.H0)])
                cid = lr.ids()[0]
                e, res = lr.record(cid, "evaluation.json"), lr.record(cid, "resources.json")
                row.update({"status": res["execution_status"], "candidate": cid, "execution_record": res["execution_record"], "eligibility": e["eligibility"],
                            "finalized": lr.finalize()["status"], "integrity_problems": lr.verify(), "frontier_reconstructs": lr.reconstruct_frontier()["stored_equals_reconstruction"]})
            except L.Stop as x:
                row["status"] = f"not started: {x}"
        if meter.checkpoint is None:
            try:
                meter.gate()
            except M2.R.CheckpointFailed:
                pass
        row["first_call_checkpoint"] = meter.checkpoint
        u = meter.since(mark)
        cdir = sd / "sessions" / str(row.get("candidate"))
        v2 = json.loads((cdir / "v2_record.json").read_text()) if (cdir / "v2_record.json").exists() else {}
        provider = [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []
        jf = sd / "feedback" / f"{row.get('candidate')}.jsonl"
        journal = [json.loads(x) for x in jf.read_text().splitlines()] if jf.exists() else []
        rec = M2.AH.reconcile(meter, log, v2, mark, seen0, max_tokens=LIMIT)
        row.update({"api_usd": u["api_usd"], "gpu_h": u["gpu_h"], "simulator_runs": u["simulator_runs"], "model_calls": u["model_calls"], "charged_at_bound": u["charged_at_bound"],
                    "storage_gb_after": round(M2.storage_gb(d), 4), "refused_by_the_disk_guard": refusals, "outputs_cut_at_the_limit": sum(x.get("stop_reason") == "max_tokens" for x in provider),
                    "first_request_cache": provider[0]["usage"] if provider else None, "traces": M2.M9.trace_manifest(sd), "added_feedback": journal, "reconciliation": rec,
                    "acceptance": M2.acceptance(row, v2, rec, provider, journal, ARM)})
        if meter.checkpoint is not None and meter.checkpoint.get("pass") is not True:
            why = "stopped: the first-paid-call checkpoint failed; no further paid request"
    total = meter.since(0)
    lim = (row or {}).get("execution_record", {})
    pilot_limits = json.loads(PILOT_REPORT.read_text())["sessions"][0]["execution_record"]["limits"]       # the pilot's F0 configuration, as run
    stage = {"the_session_ran": row is not None and why is None, "rules_equal_m9r2": bool(row) and lim.get("system_prompt_sha256") == sys_sha and lim.get("limits") == pilot_limits,
             "within_the_ceilings": all(total[k] <= budget[k] + 1e-9 for k in MT.LIMITED) and M2.storage_gb(d) <= storage_cap_gb + 1e-12}
    acc = (row or {}).get("acceptance") or {}
    out = {"run": d.name, "stage": STAGE, "linked_to": "SCALE001-M9-R2 m9r2_run1 (separate; that run's outcome is unchanged)", "planned": ORDER, "authorized_by": budget["authorized_by"],
           "protocol_sha256": proto["sha256"], "m9r2_protocol_sha256": M2.R._sha(M2.PROTOCOL), "m9r2_amendment_2_sha256": M2.R._sha(AMENDMENT) if AMENDMENT.exists() else None,
           "harness_version": M2.AH.VERSION, "checkpoint_version": CK.VERSION, "request": M2.REQUEST, "episode_backend": episode, "budget": budget, "storage_cap_gb": storage_cap_gb,
           "stopped": why or "the planned session ran", "session": row, "meter_total": total, "meter_head": meter.head(), "storage_gb": round(M2.storage_gb(d), 4),
           "acceptance": {"stage": stage, "L1_pass": acc.get("pass", False), "L2_target_met": acc.get("target_met", False), "pass": all(stage.values()) and acc.get("pass", False),
                          "target_met": all(stage.values()) and acc.get("target_met", False),
                          "reading": "engineering only; delivery is not effectiveness; one F1 session says nothing about a treatment effect and is not compared with the pilot's F0 as an arm"},
           "wall_s": round(time.time() - t, 1)}
    (d / "m9r2f1_report.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    return out


if __name__ == "__main__":
    if sys.argv[1:] == ["reservation"]:
        sys.stderr.write(json.dumps(reservation(), indent=1) + "\n")
    elif sys.argv[1:] == ["freeze"]:
        if AMENDMENT.exists():
            sys.exit("the F1-only amendment is frozen; it is never rewritten")
        rec = amendment_record()
        if not all(rec["unchanged_from_the_base_protocol"].values()) or rec["ceilings"] != rec["reservation"]["ceilings"]:
            sys.exit(f"not frozen: {rec['unchanged_from_the_base_protocol']} {rec['ceilings']} {rec['reservation']['ceilings']}")
        DOCS.mkdir(parents=True, exist_ok=True)
        AMENDMENT.write_text(json.dumps(rec, indent=1) + "\n")
        sys.stderr.write(f"wrote {AMENDMENT.relative_to(ROOT)} {M2.R._sha(AMENDMENT)}\n")
    elif len(sys.argv) == 3 and sys.argv[1] == "run":
        run(sys.argv[2])
    else:
        sys.exit(__doc__)
