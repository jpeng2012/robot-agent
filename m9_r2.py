#!/usr/bin/env python3
"""SCALE001-M9-R2: ENGINEERING pilot of the version-2 acquisition harness (docs/scale001/m9r2/m9r2_protocol.json).
PREPARED, NOT AUTHORIZED: `run` refuses without docs/scale001/m9r2/m9r2_authorization.json (written only by the user)
and a frozen protocol whose implementation hashes match. Not pooled with M9-R1-A; M9-R1-B stays unauthorized.

Question (engineering, not scientific): under acquisition_harness_v2 (cold cost guard, 1-hour cache, one frozen
output limit, post-score reservation, shared analysis allowance), does each of two fresh sessions, F0 and F1,
complete at least two model requests carrying feedback from two distinct valid score attempts, with identical rules
in both arms, request-level evidence of exposure, reconciled accounting and no authorization, isolation or integrity
violation? The feedback content is M9-R1's, unchanged: F0 the original score feedback, F1 the same plus M9-R1's
trusted-measurement block (m9_r1.RichFeedbackHost). Too few valid score attempts is a failed ENGINEERING criterion,
not evidence that richer feedback is ineffective. Nothing here compares F0 with F1.

Everything else is M9-R1-A's: items, hosts, trace retention, development evaluation, safety selection, $2.20 and four
scores per session. Frozen files are imported and unchanged.

  .venv/bin/python m9_r2.py reservation      reservation and feasibility arithmetic (nothing is started)
  .venv/bin/python m9_r2.py protocol         (re)write the PREPARED protocol; refused once it is frozen
  .venv/bin/python m9_r2.py freeze           write the FROZEN protocol (once; never rewritten)
  .venv/bin/python m9_r2.py freeze-amendment write the frozen storage amendment 1 (0.70 GB; once; never rewritten)
  .venv/bin/python m9_r2.py run <run_name>   the pilot; needs the authorization record naming the protocol and the amendment"""
import hashlib
import json
import sys
import tempfile
import time
from pathlib import Path

import acquisition_budget_v2 as BV
import acquisition_harness_v2 as AH
import m8_harness as H
import m8_meter as MT
import m8_p2 as P2
import m8_real as R
import m9_r1 as M9

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "docs/scale001/m9r2"
PROTOCOL = DOCS / "m9r2_protocol.json"
AUTH = DOCS / "m9r2_authorization.json"
OUT = M9.OUT.parent / "m9r2"
IN = M9.IN
STAGE = "SCALE001-M9-R2"
ORDER = [{"position": 1, "arm": "f0"}, {"position": 2, "arm": "f1"}]
LIMIT = 16000                                                     # frozen for both arms; justification in docs/scale001/m9r2/replay_v2.json
REQUEST = {"max_output_tokens": LIMIT}
CEILINGS = {"api_usd": 4.4, "gpu_h": 13.7, "simulator_runs": 64, "storage_gb": 0.7}    # G1 and the 0.70 GB storage amendment (user, 2026-12-08)
S1_CEILINGS = {"api_usd": 4.4, "gpu_h": 13.7, "simulator_runs": 64, "storage_gb": 0.34}  # as frozen in m9r2_protocol.json 4d4a6eef (history)
AMENDMENT = DOCS / "m9r2_protocol_amendment_1.json"
STORAGE_AMENDMENT = {"storage_gb": 0.7, "supersedes_storage_gb": 0.34, "decided_by": "the user", "date": "2026-12-08",
                     "formulas": "unchanged: storage_bounds, StorageGuard and the start-of-session and end-of-stage checks as frozen in 4d4a6eef; only the cap changes"}
PREPARED_CEILINGS = {"api_usd": 4.4, "gpu_h": 9.5, "simulator_runs": 64, "storage_gb": 0.1}   # as proposed at 37ce15a, before that decision (history)
RESOURCE_DECISION = {"gpu": "G1", "storage": "S1", "api_usd": 4.4, "per_session_api_usd": 2.2, "simulator_runs": 64, "output_limit": 16000, "decided_by": "the user", "date": "2026-12-08"}
# Storage (S1, 0.34 GB for the whole run directory: both sessions, ledger, provider log, records, evidence, traces and
# whatever a failed operation leaves). Every session writes TWO trace directories (acquisition and development), each
# limited to 160 MB by the frozen trace host, so one worst-case session alone could fill the ceiling: it is enforced
# BEFORE EVERY OPERATION THAT STARTS EPISODES (StorageGuard), not only at session boundaries. Per episode at most
# 8 MB of numeric trace and keyframes (decided by the trace host before writing) + 2 MB for its trace text, scorer record
# and evidence (M9-R1-A maxima: 8 KB, 23 KB, 0.7 MB); plus 20 MB for what no episode writes (transcripts, programs,
# ledgers; M9-R1-A: at most 9.4 MB for a whole session).
EPISODE_STORAGE_GB = round((M9.TRACE_LIMITS["episode_bytes"] + 2_000_000) / 1e9, 6)
NON_SIMULATOR_STORAGE_GB = 0.02
MIN_FEEDBACK_REQUESTS = 2                                               # L2 (target); L1 (minimum) is one
SESSION_LABEL = "m9r2"
# The same paragraph after the task text in BOTH arms (user decision of 2026-12-08); it says nothing about feedback content.
BASELINE_TEXT = """

WORKING ORDER (the same in every session). Save a simple executable program early: one that loads, resets and returns
valid decisions on the practice items, so that its score comes back to you while budget remains. Then improve it step by
step: read the score feedback of each saved version and use it to decide the next revision."""


def session_cfg():
    return {**P2.session_cfg(REQUEST), "label_prefix": SESSION_LABEL}


class BaselineFirst:
    """In front of the insertion harness class: the working-order paragraph after the task text (both arms)."""
    def system(self):
        return super().system() + BASELINE_TEXT


def harness_class(backend="insert"):
    return AH.harness_v2(type("InsertAutoScoreR2", (BaselineFirst, H.harness_class(backend)), {}))


def system_sha256(proto):
    """The system prompt every request of either arm must carry (built from a dry instance: no host, no model)."""
    with tempfile.TemporaryDirectory() as t:
        items = IN.items("acquisition_practice", proto)
        cfg = {**H.A1.DEFAULTS, "precheck_cases": list(items)[:2], **session_cfg()}
        h = harness_class()(Path(t) / "s", H.H0, model_step=lambda *a: None, host=IN.FakeHost(), items=items, cases=items, **cfg)
        return hashlib.sha256(h.system().encode()).hexdigest()


class _ExecutorV2(R.AcquisitionExecutor):
    def execute(self, cid, config, work):
        """m8_real.AcquisitionExecutor.execute with the version-2 harness class (and its working-order paragraph) and metered step."""
        run_dir = self.sessions / cid
        if run_dir.exists():
            raise FileExistsError("a session directory is never reused")
        host = R.MeteredHost(self.host_factory(cid), self.meter, cid, len(self.items), self.wall, self.simulated)
        h = harness_class(self.backend)(run_dir, config, model_step=AH.metered_step(self.meter, cid, self.cfg["model"], self.step_factory(self.cfg)), host=host,
                                                         items=self.items, cases=self.cases, **self.cfg)
        end, fault = None, None
        try:
            end = h.autonomous().get("end")
        except MT.Refused as e:
            end, fault = f"budget: {e}", None
            h.host.close()
        except Exception as e:  # noqa: BLE001  (a harness fault is a failed execution, recorded by type)
            fault = type(e).__name__
            try:
                h.host.close()
            except Exception:  # noqa: BLE001
                pass
        sel = R.select(run_dir) if fault is None and (run_dir / "synthesis.json").exists() else None
        ev = Path(work) / "evidence"
        ev.mkdir(parents=True, exist_ok=True)
        with open(ev / "session.jsonl", "w") as f:
            for line in (run_dir / "transcript.jsonl").read_text().splitlines() if (run_dir / "transcript.jsonl").exists() else []:
                row = json.loads(line)
                if row.get("kind") in R.KINDS:
                    f.write(json.dumps({"kind": R.KINDS[row["kind"]], "record": R.TP.project(R.KINDS[row["kind"]], row)[0]}) + "\n")
        ok = fault is None and end is not None and (end.startswith(R.NORMAL_ENDS) or end.startswith("budget"))
        return {"status": "ok" if ok else "failed", "resources": {}, "evidence_dir": str(ev), "human_interventions": 0,
                "record": {"end": end, "fault": fault, "turns": h.turns, "versions_saved": len(h.versions), "score_calls": h.score_calls, "selected": sel and {k: sel[k] for k in ("version", "sha256", "selection_D")},
                           "session": cid, "system_prompt_sha256": hashlib.sha256(h.system().encode()).hexdigest(), "context": {k: h.context_record.get(k) for k in ("failures", "lessons", "library", "chars", "transferred_from")},
                           "limits": {k: h.cfg[k] for k in H.LIMIT_KEYS + ("max_cost_usd", "max_tokens")}, "model": h.cfg["model"], "backend": self.backend,
                           "episode_backend": getattr(getattr(host, "host", None), "episode", None), "harness_version": AH.VERSION}}


class SafeExecutorV2(P2.SafeExecutor, _ExecutorV2):
    """m8_p2.SafeExecutor (the common safety-selection rule) over the version-2 execution above."""


def storage_bounds(proto=None):
    """Worst-case storage (GB) of each operation that starts episodes, and what a session needs free to start: its
    input recording, one practice score, its development evaluation and the non-simulator margin (the smallest session
    that can deliver feedback; not a guarantee of L1, since every guard reserves the margin again)."""
    proto = proto or IN.protocol()
    n_p, n_d = len(IN.items("acquisition_practice", proto)), len(IN.items("methodology_development", proto))
    b = {"episode_gb": EPISODE_STORAGE_GB, "non_simulator_gb": NON_SIMULATOR_STORAGE_GB, "collect": round(n_p * EPISODE_STORAGE_GB, 6), "score": round(n_p * EPISODE_STORAGE_GB, 6),
         "development": round(n_d * EPISODE_STORAGE_GB, 6)}
    b["start_session"] = round(b["collect"] + b["score"] + b["development"] + NON_SIMULATOR_STORAGE_GB, 6)
    return b


def storage_walk(cap_gb, proto=None):
    """Both planned sessions at their worst case under the formulas as implemented (nothing is measured): each session
    writes its whole non-simulator margin first (the worst order for the guards), then its input recording, every
    allowed score and its development evaluation, each at its bound, each only if its guard (StorageGuard's rule) lets it
    start. A refused recording ends the session; a refused score ends the scoring, the development evaluation is still
    tried. Returns the operations each session runs and the total."""
    b, scores = storage_bounds(proto), session_cfg()["max_score_calls"]
    used, runs = 0.0, {}
    for s in ORDER:
        ops = runs.setdefault(s["arm"], [])
        if used + b["start_session"] > cap_gb + 1e-12:
            continue
        used += NON_SIMULATOR_STORAGE_GB
        for op, after in [("collect", b["development"])] + [("score", b["development"])] * scores + [("development", 0.0)]:
            if used + b[op] + after + NON_SIMULATOR_STORAGE_GB > cap_gb + 1e-12:
                if op == "collect":
                    break
                continue
            used += b[op]
            ops.append(op)
    full = ["collect"] + ["score"] * scores + ["development"]
    return {"cap_gb": cap_gb, "runs": runs, "both_complete_sessions_guaranteed": all(runs[s["arm"]] == full for s in ORDER),
            "worst_case_total_gb": round(used, 6), "end_of_stage_check_holds": used <= cap_gb + 1e-12}


class StorageGuard:
    """Between a tool host and its metered caller: an operation that starts episodes is refused before anything starts
    unless the run directory leaves room under the storage cap for that operation's worst case, the development
    evaluation still to come (`after_gb`, acquisition side) and the non-simulator margin. The refusal says 'disk guard',
    which ends the session like an exhausted GPU allowance (scale001_m4a1_coder.STOPS); the meter settles it with no
    episode and no GPU charged."""
    def __init__(self, host, root, cap_gb, episodes, after_gb=0.0, log=None):
        self.host, self.root, self.cap_gb, self.episodes, self.after_gb, self.log = host, Path(root), float(cap_gb), int(episodes), float(after_gb), log

    def __call__(self, op, **kw):
        if op in ("score", "collect", "smoke"):
            used, need = storage_gb(self.root), self.episodes * EPISODE_STORAGE_GB + self.after_gb + NON_SIMULATOR_STORAGE_GB
            if used + need > self.cap_gb + 1e-12:
                why = f"disk guard: {used:.4f} GB used + {need:.4f} GB worst case of this {op} and what must follow > {self.cap_gb} GB storage cap"
                if self.log is not None:
                    self.log.append({"op": op, "used_gb": round(used, 6), "need_gb": round(need, 6), "cap_gb": self.cap_gb})
                return {"result": None, "items": None, "checks": None, "detail": why}
        return self.host(op, **kw)

    def close(self):
        return self.host.close()

    def __getattr__(self, k):
        return getattr(self.__dict__["host"], k)


def reservation(proto=None):
    """Reservation arithmetic (M9-R1-A's per-session objects; the output limit does not change it) and the cold-cache
    feasibility of one request at the archived prompt sizes."""
    r = M9.reservation(proto)
    need, stage = r["needed_free_to_start_a_session"], r["m9r1a"]
    big = BV.request_bound_usd("claude-opus-5-5", 94_510, LIMIT)
    sb = storage_bounds(proto)
    walk = storage_walk(CEILINGS["storage_gb"], proto)
    return {"per_session_needed_free": {**need, "storage_gb": sb["start_session"]}, "ceilings": CEILINGS, "resource_decision": RESOURCE_DECISION,
            "every_session_guaranteed_by_the_ceilings": {k: stage["guarantees_every_session_in_every_case"][k] <= CEILINGS[k] + 1e-9 for k in MT.LIMITED},
            "worst_case_for_both_sessions": stage["guarantees_every_session_in_every_case"],
            "second_session_starts_when": f"the first charged at most {round(CEILINGS['gpu_h'] - need['gpu_h'], 3)} GPU-h (M9-R1-A measured 0.64 GPU-h for both sessions together)",
            "cold_bound_of_one_request_at_the_largest_archived_prompt_usd": {"est_prompt_tokens": 94_510, "output_limit": LIMIT, "bound": round(big, 4), "share_of_the_session_cap": round(big / 2.2, 3)},
            "storage": {"bounds_gb": sb, "rule": "the whole run directory (both sessions, ledger, provider log, records, evidence, traces and failure-path leftovers) is measured before every operation that starts episodes; "
                                                 "the operation is refused (no episode, nothing charged; the session ends as at an exhausted allowance) unless its worst case, the development evaluation still to come and the "
                                                 "non-simulator margin fit under the cap; a session starts only with start_session free; the end of the stage checks the measured total against the cap",
                        "correction": "the S1 option text of 37ce15a/a5292c6 assumed one 160 MB trace directory per session; each session has two (acquisition and development), so a session's worst case "
                                      "under the frozen trace limits is about 0.34 GB and the ceiling is enforced per operation, not per session",
                        "measured_m9r1a_gb": 0.056,
                        "amendment": STORAGE_AMENDMENT,
                        "worst_case_walk": walk,
                        "second_session_guaranteed": walk["both_complete_sessions_guaranteed"],
                        "one_session_worst_case_gb": round(sb["collect"] + session_cfg()["max_score_calls"] * sb["score"] + sb["development"] + NON_SIMULATOR_STORAGE_GB, 6),
                        "within_the_formulas": "every planned operation of both sessions (input recordings, four scores each, both development evaluations) at its bound of 10 MB per episode "
                                               "(8 MB of trace decided by the frozen trace host before writing + 2 MB for trace text, scorer record, evidence and what a failed episode leaves) "
                                               "and 20 MB per session for transcripts, programs, ledgers and provider log",
                        "outside_the_formulas": "leftovers of a killed host (records/_work) beyond an episode's 2 MB allowance are not bounded in advance: they are measured by the next guard "
                                                "(which then refuses, fail closed) and by the end-of-stage check"},
            "resource_options": resource_options(proto)}


def resource_options(proto=None):
    """The two resource inconsistencies and the feasible ways out as presented before the decision, from the prepared
    ceilings (history; the user chose G1 and S1 on 2026-12-08: RESOURCE_DECISION, CEILINGS)."""
    CEILINGS = PREPARED_CEILINGS  # noqa: N806  (the options are stated against the ceilings they were offered against)
    r = M9.reservation(proto)
    need, worst, ev = r["needed_free_to_start_a_session"], r["per_session"]["worst_case_charge"], r["per_session"]["evaluation_reservation"]
    both = round(worst["gpu_h"] + need["gpu_h"], 3)
    no_ev = round(worst["gpu_h"] - ev["gpu_h"] + need["gpu_h"] - ev["gpu_h"], 3)
    trace_gb = M9.TRACE_LIMITS["directory_bytes"] / 1e9
    per_s = round(trace_gb + 0.01, 3)                                   # the trace host's own per-directory limit + records and workspace (M9-R1-A: 55 MB for two sessions)
    return {"gpu": {"inconsistency": f"a session needs {need['gpu_h']} GPU-h free to start and may charge {worst['gpu_h']}; both sessions are guaranteed only under {both} GPU-h, the proposed ceiling is {CEILINGS['gpu_h']}",
                    "options": [{"id": "G1", "gpu_h_ceiling": both, "recommended": True, "effect": "both sessions guaranteed in every case; a reservation, not a forecast (M9-R1-A charged 0.64 GPU-h for two sessions)"},
                                {"id": "G2", "gpu_h_ceiling": CEILINGS["gpu_h"], "effect": f"unchanged; F1 starts only if F0 charged at most {round(CEILINGS['gpu_h'] - need['gpu_h'], 3)} GPU-h, otherwise the stage stops before F1 and fails 'both sessions ran' (reported)"},
                                {"id": "G3", "gpu_h_ceiling": CEILINGS["gpu_h"], "both_sessions_worst_case_gpu_h": no_ev,
                                 "effect": f"no development evaluation in the pilot (it reserves {ev['gpu_h']} GPU-h and {ev['simulator_runs']} runs per session and answers no L1/L2 question): both guaranteed, but the run loop changes and the pilot stops mirroring M9-R1-A"}]},
            "storage": {"inconsistency": f"the frozen trace host may write {trace_gb} GB per session trace directory (m9_r1.TRACE_LIMITS), more than the proposed {CEILINGS['storage_gb']} GB stage ceiling; the ceiling is checked only at session boundaries",
                        "options": [{"id": "S1", "storage_gb_ceiling": round(2 * per_s, 3), "session_storage_reserve_gb": per_s, "recommended": True,
                                     "effect": "every session's worst case under the frozen trace limit fits; a session starts only with that much left (M9-R1-A used 0.055 GB for two sessions)"},
                                    {"id": "S2", "storage_gb_ceiling": CEILINGS["storage_gb"], "effect": "unchanged; needs a smaller trace-directory limit, i.e. a different constant than the frozen m9_r1.TRACE_LIMITS (not proposed)"}]},
            "unchanged_in_every_option": {"api_usd": CEILINGS["api_usd"], "simulator_runs": CEILINGS["simulator_runs"], "per_session_api_cap_usd": 2.2, "output_limit": LIMIT},
            "decision": RESOURCE_DECISION}


def implementation():
    return [{"file": f, "sha256": R._sha(ROOT / f)} for f in ("m9_r2.py", "acquisition_harness_v2.py", "acquisition_budget_v2.py")] + M9.implementation()


FROZEN_STATUS = ("FROZEN 2026-12-08 before any M9-R2 session, on the user's decisions of 2026-12-08 (G1, S1, $4.40 total and $2.20 per session, 64 episodes, 16k output limit, the same "
                 "working-order paragraph in both arms, F0/F1 feedback unchanged, L1 the gate, L2 the target, L3 exploratory). Independent review (Codex, Neon) deferred by the user and not a "
                 "prerequisite. NOT AUTHORIZED: no request may be sent without docs/scale001/m9r2/m9r2_authorization.json written on the user's instruction.")


def protocol_record(frozen=False):
    proto = IN.protocol()
    return {"id": STAGE, "version": "m9r2-protocol/1", "date": "2026-12-08",
            "status": FROZEN_STATUS if frozen else "PREPARED, NOT FROZEN: awaiting the final self-review and a separate authorization",
            "question": "engineering only: does the version-2 harness deliver valid score feedback to the model (L1: at least once; L2: from two distinct valid scores) in both arms, with reconciled accounting",
            "not_a_question": "whether F1's feedback improves acquisition (one session per arm cannot show that; nothing compares the arms)",
            "not_pooled_with": "M9-R1-A (different harness version, output limit and cache); M9-R1-B remains unauthorized",
            "arms": {a: M9.ARMS[a] for a in ("f0", "f1")}, "order": ORDER, "feedback_content": "M9-R1's, unchanged (m9_r1.RichFeedbackHost for F1)",
            "methodology": {"name": M9.METHODOLOGY, "version": M9.METHODOLOGY_VERSION, "harness": H.H0, "harness_version": AH.VERSION, "budget_version": BV.VERSION, "request": REQUEST,
                            "session_cfg": session_cfg(), "selection_rule": P2.SAFE_RULE, "cache_ttl": AH.TTL, "validation_checks_per_cycle": AH.VALIDATION_CHECKS,
                            "prices_usd_per_mtok": BV.PRICES_V2["claude-opus-5-5"], "system_prompt_sha256_both_arms": system_sha256(proto)},
            "working_order_text_both_arms": BASELINE_TEXT.strip(),
            "identical_in_both_arms": ["model, effort, thinking", "system prompt (one hash), including the working-order paragraph", "tools", "output limit", "cost guard and reservation rules", "$2.20 and four scores per session",
                                       "items, hosts, trace retention, development evaluation, selection"],
            "acceptance_criteria_fixed_in_advance": {
                "levels": {"L1": "minimum engineering criterion (the gate): at least one returned model request carrying the feedback of a valid score attempt (request number, feedback ids, response id in the provider log)",
                           "L2": f"target engineering criterion: the feedback of at least {MIN_FEEDBACK_REQUESTS} distinct valid score attempts delivered in returned requests; reported separately from L1",
                           "L3": "exploratory outcome, never a gate: valid scores of versions saved after valid feedback was first read (counted); any improvement is analysed separately and not claimed from one session per arm",
                           "delivery_is_not_effectiveness": "meeting L1 or L2 shows that feedback was delivered, not that it was used or helped"},
                "per_session": ["L1 (pass) and L2 (target) as above, each together with every check below",
                                "F1 only: every trusted-measurement block in the trusted journal has status ok, and there are at least as many as valid scores (stricter than 'every valid score': "
                                "an unavailable block of an invalid score also fails it)",
                                "every request used the frozen output limit and the 1-hour cache (provider log)", "reconciliation (acquisition_harness_v2.reconcile) ok: no unpriced usage, ledger = provider = harness, every reservation settled",
                                "first-call checkpoint passed with the frozen system prompt", "no integrity problem, run finalized, engineering integrity of the evaluation"],
                "stage": ["both sessions ran", "both arms used identical rules (one system prompt hash, one session configuration)", "API, GPU, episode and storage use within the ceilings"],
                "failure_reading": "too few valid score attempts or feedback requests is a failed ENGINEERING criterion; it is not evidence about feedback content"},
            "replay_feasibility": {"evidence": "docs/scale001/m9r2/replay_v2.json (levels_by_cap, decomposition, prompt_growth, save_timing)",
                                   "at_16000_and_2_20": "L1 14/17, L2 8/17 archived sessions",
                                   "ceiling_of_the_archive": "L1 15/17, L2 10/17 with no budget at all: the plateau is the archive, not the cap",
                                   "status": "descriptive feasibility evidence only: not calibrated probabilities and not guaranteed lower bounds (the archived sessions ran under the version-1 harness, "
                                             "guard, cache and instructions, without the working-order paragraph, on other tasks; the pilot can do better or worse). Where replay_v2.json calls its L1/L2 counts lower bounds, "
                                             "this reading supersedes it; the file itself is kept unchanged as evidence"},
            "reporting_notes": ["a disk-guard refusal is settled as a failed reservation charged 0 (no episode); the meter's charged_at_bound counts it anyway, so each refusal is also listed "
                                "in refused_by_the_disk_guard", "the agent is told that a refused automatic score was 'charged'; it was not (score_calls are restored by the frozen coder)"],
            "ceilings": CEILINGS, "resource_decision": RESOURCE_DECISION, "storage_bounds_gb": storage_bounds(proto), "reservation": reservation(proto),
            "output_limit_decision": {"value": LIMIT, "evidence": "docs/scale001/m9r2/replay_v2.json (output_limit_evidence, summary)"},
            "insertion_protocol_sha256": proto["sha256"], "implementation_sha256": implementation()}


SCIENTIFIC_KEYS = ("id", "version", "question", "not_a_question", "not_pooled_with", "arms", "order", "feedback_content", "methodology", "working_order_text_both_arms",
                   "identical_in_both_arms", "acceptance_criteria_fixed_in_advance", "replay_feasibility", "reporting_notes", "resource_decision", "storage_bounds_gb",
                   "output_limit_decision", "insertion_protocol_sha256")
AMENDMENT_STATUS = ("FROZEN 2026-12-08 before any M9-R2 session, on the user's approval of the 0.70 GB storage ceiling (formulas unchanged). Supersedes only the storage ceiling, "
                    "the reservation and the implementation hashes of m9r2_protocol.json 4d4a6eef, which is kept unchanged. NOT AUTHORIZED by itself.")


def amendment_record():
    """Storage amendment 1: what the base protocol said, what changes, and the check that nothing scientific does."""
    base, now = json.loads(PROTOCOL.read_text()), protocol_record(frozen=True)
    return {"id": f"{STAGE} protocol amendment 1 (storage)", "version": "m9r2-amendment/1", "date": "2026-12-08", "status": AMENDMENT_STATUS,
            "base_protocol": str(PROTOCOL.relative_to(ROOT)), "base_protocol_sha256": R._sha(PROTOCOL), "storage_amendment": STORAGE_AMENDMENT,
            "ceilings": CEILINGS, "superseded_ceilings": base["ceilings"], "reservation": now["reservation"],
            "storage_walk_at_the_ceiling": storage_walk(CEILINGS["storage_gb"], IN.protocol()), "storage_walk_at_the_superseded_ceiling": storage_walk(base["ceilings"]["storage_gb"], IN.protocol()),
            "unchanged_from_the_base_protocol": {k: now[k] == base[k] for k in SCIENTIFIC_KEYS},
            "changed_from_the_base_protocol": sorted(k for k in now if now[k] != base[k]),
            "implementation_sha256": implementation()}


def storage_gb(d):
    return sum(f.stat().st_size for f in Path(d).rglob("*") if f.is_file() and not f.is_symlink()) / 1e9 if Path(d).exists() else 0.0


def acceptance(row, v2, rec, provider, journal, arm):
    """Engineering acceptance of one session from its records only. No score, insertion or safety result is read.
    L1 (minimum, the gate): at least one returned request carrying the feedback of a valid score. L2 (target): the
    feedback of at least two distinct valid scores delivered in returned requests. Both need every integrity check.
    L3 (exploratory, never a gate): scores of versions saved after valid feedback was first read, counted only.
    Delivery is not effectiveness: nothing here says whether the feedback helped."""
    fb = {f["id"]: f for f in v2.get("feedback") or []}
    ids = {r.get("id") for r in provider}
    carrying = [q for q in v2.get("requests") or [] if q["response"] is not None and q["response"].get("id") in ids and any(fb[i]["valid_score"] for i in q["feedback_ids"])]
    distinct = {i for q in carrying for i in q["feedback_ids"] if fb[i]["valid_score"]}
    c = {"every_request_used_the_frozen_limit_and_the_1h_cache": bool(provider) and all(p.get("max_tokens") == LIMIT and p.get("ttl") == AH.TTL for p in provider),
         "accounting_reconciles": rec["ok"], "first_call_checkpoint_passed": (row.get("first_call_checkpoint") or {}).get("pass") is True,
         "no_integrity_problem": row.get("status") == "ok" and not row.get("integrity_problems") and row.get("finalized") == "complete" and bool((row.get("eligibility") or {}).get("engineering_integrity"))}
    if arm == "f1":
        valid = sum(f["valid_score"] for f in fb.values())
        c["f1_block_ok_for_every_valid_score"] = valid > 0 and len(journal) >= valid and all(j.get("status") == "ok" for j in journal)
    levels = {"L1_one_request_with_valid_score_feedback": len(carrying) >= 1, "L2_feedback_of_two_distinct_valid_scores": len(distinct) >= MIN_FEEDBACK_REQUESTS}
    first_read = min((q["n"] for q in carrying), default=None)
    after = [f["id"] for f in fb.values() if f["valid_score"] and first_read is not None and f["turn"] >= first_read]
    return {"checks": c, "levels": levels, "pass": all(c.values()) and levels["L1_one_request_with_valid_score_feedback"],
            "target_met": all(c.values()) and levels["L2_feedback_of_two_distinct_valid_scores"],
            "L3_exploratory": {"gate": False, "first_request_carrying_valid_feedback": first_read, "valid_scores_of_versions_saved_after_it": after,
                               "reading": "revision after feedback is counted only; improvement is analysed separately from the trusted scorer records and is not an acceptance criterion"},
            "feedback_requests": [{"request": q["n"], "feedback_ids": q["feedback_ids"], "response_id": q["response"]["id"]} for q in carrying],
            "distinct_valid_scores_exposed": sorted(distinct), "exposure": v2.get("exposure")}


def _gate(run_name):
    d = OUT / run_name
    try:
        factory, a = AH.paid_step_v2(AUTH, d / "provider_usage.jsonl")
    except PermissionError:
        sys.exit(f"no paid authorization record ({AUTH.name}: authorized, authorized_by, api_usd_cap, gpu_h_cap, simulator_runs_cap, storage_gb_cap, protocol_sha256, m9r2_protocol_sha256, run); nothing was run")
    proto = IN.protocol()
    if a.get("protocol_sha256") != proto["sha256"] or "NOT FROZEN" in proto.get("status", ""):
        sys.exit("M9-R2 needs the frozen insertion protocol whose sha256 the authorization names; nothing was run")
    if not PROTOCOL.exists() or a.get("m9r2_protocol_sha256") != R._sha(PROTOCOL) or a.get("run") != run_name:
        sys.exit("the M9-R2 authorization must name this run and the sha256 of the M9-R2 protocol; nothing was run")
    plan = json.loads(PROTOCOL.read_text())
    if not AMENDMENT.exists() or a.get("m9r2_amendment_sha256") != R._sha(AMENDMENT):
        sys.exit("the M9-R2 authorization must name the sha256 of the storage amendment; nothing was run")
    am = json.loads(AMENDMENT.read_text())
    if ("NOT FROZEN" in plan.get("status", "") or am.get("status") != AMENDMENT_STATUS or am["base_protocol_sha256"] != R._sha(PROTOCOL) or am["implementation_sha256"] != implementation()
            or am["ceilings"] != CEILINGS or not all(am["unchanged_from_the_base_protocol"].values()) or plan["methodology"]["system_prompt_sha256_both_arms"] != system_sha256(proto)):
        sys.exit("the M9-R2 protocol or its storage amendment is not frozen, or the implementation, ceilings or system prompt differ from the ones they record; nothing was run")
    caps = {"api_usd": float(a["api_usd_cap"]), "gpu_h": float(a["gpu_h_cap"]), "simulator_runs": int(a["simulator_runs_cap"]), "storage_gb": float(a.get("storage_gb_cap", -1))}
    if any(caps[k] > CEILINGS[k] + 1e-9 for k in CEILINGS) or caps["storage_gb"] <= 0:
        sys.exit(f"M9-R2 is capped at {CEILINGS} and needs a storage cap; nothing was run")
    if Path(AUTH).resolve() != (ROOT / "docs/scale001/m9r2/m9r2_authorization.json").resolve():
        sys.exit("only the authorization record at docs/scale001/m9r2/m9r2_authorization.json can start the installed simulator; nothing was run")
    if d.exists():
        sys.exit(f"{d} exists; a run directory is never reused")
    budget = {"authorized_by": a["authorized_by"], "api_usd": caps["api_usd"], "gpu_h": caps["gpu_h"], "simulator_runs": caps["simulator_runs"]}
    return d, proto, budget, factory, caps["storage_gb"]


def run(run_name):
    d, proto, budget, factory, storage = _gate(run_name)
    out = _stage(d, proto, budget, factory, storage)
    sys.stderr.write(json.dumps({k: out[k] for k in ("stage", "stopped", "acceptance", "meter_total")}, indent=1, default=str)[:4000] + "\n")


def _stage(d, proto, budget, factory, storage_cap_gb, episode="official"):
    """The pilot. `episode="fake"` (tests only) runs the same path on CPU stand-in episodes with a scripted model."""
    import m8_loop as L
    need = M9.reservation(proto)["needed_free_to_start_a_session"]
    if any(need[k] > budget[k] + 1e-9 for k in MT.LIMITED):
        sys.exit(f"one session needs {need} free, the authorization gives {({k: budget[k] for k in MT.LIMITED})}; nothing was run")
    d = Path(d)
    meter = R.CheckpointMeter(d / "meter.jsonl", budget, disk_paths=[d])
    log = d / "provider_usage.jsonl"
    sealed = {str(f): R._sha(f) for f in [*IN.EVAL_FILES, Path(proto["path"]), AUTH, PROTOCOL, Path(__file__).resolve(), ROOT / "acquisition_harness_v2.py", ROOT / "acquisition_budget_v2.py", ROOT / "m9_r1.py", M9.TRACE_HOST,
                                          ROOT / "acquisition_autoscore.py", ROOT / "m8_p2.py", ROOT / "m8_real.py", ROOT / "m8_meter.py", ROOT / "m8_loop.py", ROOT / "m8_harness.py", ROOT / "m8_boundary.py", ROOT / "m8_sandbox.py",
                                          IN.DOCS / "insert_h0_config_manifest.json", H.EXP.OUT, AMENDMENT] if Path(f).exists()}
    sys_sha, cfg = system_sha256(proto), session_cfg()
    t, why, rows = time.time(), None, []
    items = IN.items("acquisition_practice", proto)
    sb = storage_bounds(proto)
    n_dev = len(IN.items("methodology_development", proto))
    for s in ORDER:
        arm, pos = s["arm"], s["position"]
        sd = d / f"s{pos}_{arm}"
        c = meter.committed()
        if any(c[k] + need[k] > budget[k] + 1e-9 for k in MT.LIMITED):
            why = f"stopped before session {pos} ({arm}): it needs {need} free, committed {c}"
            break
        if storage_gb(d) + sb["start_session"] > storage_cap_gb + 1e-12:
            why = f"stopped before session {pos} ({arm}): storage {storage_gb(d):.3f} GB + {sb['start_session']} GB needed to start a session > {storage_cap_gb} GB"
            break
        text, crec = H.build_context(H.H0, IN.LINEAGE)
        sd.mkdir(parents=True)
        (sd / "retrieved_context.txt").write_text(text)
        (sd / "retrieved_context.json").write_text(json.dumps(crec, indent=1) + "\n")
        acq0, dev0 = M9.hosts(arm, sd, proto, items, episode)
        refusals = []
        acq = lambda cid, acq0=acq0, refusals=refusals: StorageGuard(acq0(cid), d, storage_cap_gb, len(items), after_gb=sb["development"], log=refusals)  # noqa: E731
        dev = lambda cid, dev0=dev0, refusals=refusals: StorageGuard(dev0(cid), d, storage_cap_gb, n_dev, log=refusals)  # noqa: E731
        mark, seen0 = meter.mark(), len(log.read_text().splitlines()) if log.exists() else 0
        meter.armed_at, meter.checkpoint = mark, None
        meter.check = AH.first_call_check_v2(meter, log, budget["api_usd"], sealed, mark, seen0, f"{sd.name}/first_call_checkpoint.json", system_sha256=sys_sha, max_tokens=LIMIT)
        row = {"position": pos, "arm": arm, "feedback": M9.ARMS[arm]["feedback"], "directory": sd.name, "request": REQUEST, "harness_version": AH.VERSION, "context_chars": len(text), "context": crec}
        h = R.MeteredHost(acq("_collect"), meter, f"s{pos} practice inputs", len(items), IN.EPISODE_RESERVE_S)
        got = h("collect")
        h.close()
        if got.get("items") != items:
            row["status"] = f"practice inputs could not be recorded ({got.get('detail') or got.get('host_error')})"
        else:
            ex = SafeExecutorV2("insert", meter, factory, acq, sd / "sessions", items, items, cfg=cfg, records=lambda cid, sd=sd: sd / "records/acquisition" / cid, proto=proto, allow_fake=episode != "official")
            ev = R.ScorerRecordEvaluator(meter, dev, sd / "sessions", proto["path"], allow_fake=episode != "official")
            lr = L.Run(sd / "archive", sd / "workspace", ex, ev, budget, seed=0, meter=meter, backend="insert")
            try:
                lr.baseline([(arm, H.H0)])
                cid = lr.ids()[0]
                e, res = lr.record(cid, "evaluation.json"), lr.record(cid, "resources.json")
                row.update({"status": res["execution_status"], "candidate": cid, "execution_record": res["execution_record"], "eligibility": e["eligibility"],
                            "finalized": lr.finalize()["status"], "integrity_problems": lr.verify(), "frontier_reconstructs": lr.reconstruct_frontier()["stored_equals_reconstruction"]})
            except L.Stop as x:
                row["status"] = f"not started: {x}"
        if meter.checkpoint is None:
            try:
                meter.gate()
            except R.CheckpointFailed:
                pass
        row["first_call_checkpoint"] = meter.checkpoint
        u = meter.since(mark)
        cdir = sd / "sessions" / str(row.get("candidate"))
        v2 = json.loads((cdir / "v2_record.json").read_text()) if (cdir / "v2_record.json").exists() else {}
        provider = [json.loads(l) for l in log.read_text().splitlines()][seen0:] if log.exists() else []
        journal_f = sd / "feedback" / f"{row.get('candidate')}.jsonl"
        journal = [json.loads(l) for l in journal_f.read_text().splitlines()] if journal_f.exists() else []
        rec = AH.reconcile(meter, log, v2, mark, seen0, max_tokens=LIMIT)
        row.update({"api_usd": u["api_usd"], "gpu_h": u["gpu_h"], "simulator_runs": u["simulator_runs"], "model_calls": u["model_calls"], "charged_at_bound": u["charged_at_bound"], "storage_gb_after": round(storage_gb(d), 4), "refused_by_the_disk_guard": refusals,
                    "outputs_cut_at_the_limit": sum(x.get("stop_reason") == "max_tokens" for x in provider), "traces": M9.trace_manifest(sd), "added_feedback": journal, "reconciliation": rec,
                    "acceptance": acceptance(row, v2, rec, provider, journal, arm)})
        rows.append(row)
        if meter.checkpoint is not None and meter.checkpoint.get("pass") is not True:
            why = f"stopped: the first-paid-call checkpoint of session {pos} ({arm}) failed; no further paid request"
            break
    total = meter.since(0)
    cfgs = {json.dumps(r.get("execution_record", {}).get("limits"), sort_keys=True) for r in rows}
    shas = {r.get("execution_record", {}).get("system_prompt_sha256") for r in rows}
    stage = {"both_sessions_ran": len(rows) == len(ORDER) and why is None, "identical_rules_in_both_arms": len(cfgs) == 1 and shas == {sys_sha},
             "within_the_ceilings": all(total[k] <= budget[k] + 1e-9 for k in MT.LIMITED) and storage_gb(d) <= storage_cap_gb + 1e-12}
    out = {"run": d.name, "stage": STAGE, "planned": ORDER, "authorized_by": budget["authorized_by"], "protocol_sha256": proto["sha256"], "m9r2_protocol_sha256": R._sha(PROTOCOL) if PROTOCOL.exists() else None,
           "m9r2_amendment_sha256": R._sha(AMENDMENT) if AMENDMENT.exists() else None,
           "harness_version": AH.VERSION, "budget_version": BV.VERSION, "request": REQUEST, "episode_backend": episode, "budget": budget, "storage_cap_gb": storage_cap_gb,
           "stopped": why or "all planned sessions ran", "sessions": rows, "meter_total": total, "meter_head": meter.head(), "storage_gb": round(storage_gb(d), 4),
           "acceptance": {"stage": stage, "sessions": {r["arm"]: {"L1_pass": r["acceptance"]["pass"], "L2_target_met": r["acceptance"]["target_met"]} for r in rows},
                          "pass": all(stage.values()) and all(r["acceptance"]["pass"] for r in rows), "target_met": all(stage.values()) and all(r["acceptance"]["target_met"] for r in rows),
                          "reading": "engineering only, L1 (minimum) and L2 (target) reported separately; a failure says the harness or the session did not deliver valid score feedback, "
                                     "not that feedback is ineffective; a success says feedback was delivered, not that it was effective"},
           "wall_s": round(time.time() - t, 1)}
    (d / "m9r2_report.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    return out


if __name__ == "__main__":
    if sys.argv[1:] == ["reservation"]:
        sys.stderr.write(json.dumps(reservation(), indent=1) + "\n")
    elif sys.argv[1:] in (["protocol"], ["freeze"]):
        if PROTOCOL.exists() and "NOT FROZEN" not in json.loads(PROTOCOL.read_text()).get("status", ""):
            sys.exit("the M9-R2 protocol is frozen; it is never rewritten")
        DOCS.mkdir(parents=True, exist_ok=True)
        PROTOCOL.write_text(json.dumps(protocol_record(frozen=sys.argv[1] == "freeze"), indent=1) + "\n")
        sys.stderr.write(f"wrote {PROTOCOL.relative_to(ROOT)} {R._sha(PROTOCOL)}\n")
    elif sys.argv[1:] == ["freeze-amendment"]:
        if AMENDMENT.exists():
            sys.exit("the M9-R2 storage amendment is frozen; it is never rewritten")
        rec = amendment_record()
        if not all(rec["unchanged_from_the_base_protocol"].values()) or not rec["storage_walk_at_the_ceiling"]["both_complete_sessions_guaranteed"]:
            sys.exit(f"not frozen: {rec['changed_from_the_base_protocol']}, walk {rec['storage_walk_at_the_ceiling']}")
        AMENDMENT.write_text(json.dumps(rec, indent=1) + "\n")
        sys.stderr.write(f"wrote {AMENDMENT.relative_to(ROOT)} {R._sha(AMENDMENT)}\n")
    elif len(sys.argv) == 3 and sys.argv[1] == "run":
        run(sys.argv[2])
    else:
        sys.exit(__doc__)
